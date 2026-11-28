"""Derived cost of living: the couple's budget, its coverage and price trends."""

from __future__ import annotations

import re

import pandas as pd

from econdata.config import COUNTRIES, LOCAL_CURRENCY
from econdata.derive.context import DeriveContext
from econdata.sources.spending import (
    COICOP_CATS,
    HICP_CODES,
    HOUSEHOLD_COUPLE,
    HOUSEHOLD_EXCLUDE,
    LEVEL2,
    US_CPI_PARTS,
)

# ---------- Couple budget ------------------------------------------------
BUDGET_LABELS = {
    "groceries": "Groceries",
    "alcohol_tobacco": "Alcohol & tobacco",
    "clothing": "Clothing",
    "rent_actual": "Rent (survey avg over ALL households - see housing rows)",
    "home_maintenance": "Home maintenance",
    "water_refuse": "Water & refuse",
    "energy_home": "Electricity, gas, heating",
    "furnishings_household": "Furnishings & household",
    "health_out_of_pocket": "Healthcare out of pocket",
    "vehicle_purchase": "Vehicle purchase",
    "fuel_vehicle": "Vehicle fuel",
    "vehicle_maintenance": "Vehicle maintenance & parts",
    "vehicle_other": "Other vehicle services (parking, tolls)",
    "transport_services": "Public transport & other transport services",
    "phone_internet": "Phone & internet",
    "recreation": "Recreation & culture",
    "education": "Education",
    "restaurants_hotels": "Restaurants & hotels",
    "insurance_home": "Home insurance",
    "insurance_health": "Health insurance (private)",
    "insurance_vehicle": "Vehicle insurance",
    "insurance_other": "Other insurance",
    "personal_misc": "Personal care & misc",
    "council_tax": "Council tax",
    "health_insurance_mandatory": "Mandatory health insurance premiums",
    "household_operations": "Household operations (incl. phone, services)",
    "utilities_phone": "Utilities & phone",
    "vehicle_all": "Private transport (all)",
    "transport_all": "Transport (all)",
    "housing_net_fuel_power": "Housing (net), fuel & power",
    "vehicle_running": "Vehicle running costs (fuel, insurance, repairs)",
}


CONSUMER_EXPENDITURE_TO_LINE = {
    "FOODHOME": "groceries",
    "FOODAWAY": "restaurants_hotels",
    "ALCBEVG": "alcohol_tobacco",
    "RNTDWELL": "rent_actual",
    "OWNDWELL": "owner_costs_mortgage_tax_maint",
    "UTILS": "utilities_phone",
    "HHOPER": "household_operations",
    "HKPGSUPP": "furnishings_household",
    "HHFURNSH": "furnishings_household",
    "APPAREL": "clothing",
    "VEHPURCH": "vehicle_purchase",
    "GASOIL": "fuel_vehicle",
    "VEHINSUR": "insurance_vehicle",
    "PUBTRANS": "transport_services",
    "HLTHINSR": "insurance_health",
    "ENTRTAIN": "recreation",
    "PERSCARE": "personal_misc",
    "EDUCATN": "education",
    "MISC": "personal_misc",
}


# Rent/owner costs come from the housing rows (rent vs mortgage is the user's switch),
# so they are excluded from the baseline total. UK CP04 mixes rent and energy (noted).
HOUSING_TENURE_CATS = [
    "rent_actual",
    "rent_imputed_owners",
    "owner_costs_mortgage_tax_maint",
    "other_items_incl_mortgage_interest",
    "housing_net_fuel_power",
    "TOTAL",
]


def derive_couple_budget(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    eu = pd.DataFrame(_budget_eu(long, context))
    uk = pd.DataFrame(_budget_uk(long, context))
    if not uk.empty and not eu.empty:  # national survey (FYE2025) beats HBS (2015/2020)
        eu = eu[eu["iso3"] != "GBR"]
    df = pd.concat(
        [
            eu,
            uk,
            pd.DataFrame(_budget_us(long, context)),
            pd.DataFrame(_budget_canada(long, context)),
        ],
        ignore_index=True,
    )
    if df.empty:
        return df
    df = pd.concat([df, pd.DataFrame(_budget_proxy(df, context))], ignore_index=True)
    df = pd.concat([df, pd.DataFrame(_mandatory_health(df, context))], ignore_index=True)
    df["category_label"] = df["category"].map(BUDGET_LABELS).fillna(df["category"])
    return df


def _match_household(series: pd.Series, patterns: list[str]) -> str | None:
    labels = series.astype(str)
    for pattern in patterns:
        matches = labels[
            labels.str.contains(pattern, case=False, regex=True)
            & ~labels.str.contains(HOUSEHOLD_EXCLUDE, case=False, regex=True)
        ]
        if not matches.empty:
            return matches.iloc[0]
    return None


def _per_household(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Prefer per-household units; if only per-adult-equivalent exists, return it with
    the modified-OECD factor for a couple (1.5) so values become per couple household."""
    units = df["unit"].astype(str)
    per_household = df[units.str.contains("HH", case=False)]
    if not per_household.empty:
        return per_household, 1.0
    per_adult_equivalent = df[units.str.contains("AE", case=False)]
    if not per_adult_equivalent.empty:
        return per_adult_equivalent, 1.5
    return df, 1.0


# Non-rent parts of COICOP 04 (housing, water, electricity, gas): maintenance, water and
# refuse, energy. Rents (CP041 actual, CP042 imputed) are covered by the rent / purchase.
CP04_NON_RENT = ("CP043", "CP044", "CP045")


def _budget_eu(long, context):
    hbs = long[long["measure"] == "household_spending_raw"]
    out = []
    cp04_split: dict[str, list[float]] = {coicop: [] for coicop in CP04_NON_RENT}  # share of CP04
    for iso3, country_rows in hbs.groupby("iso3"):
        totals = country_rows[country_rows["statistic"] == "total_by_hhtype"]
        if totals.empty:
            continue
        year = int(totals["year"].max())
        total, adult_equivalent_factor = _per_household(totals[totals["year"] == year])
        couple_label = _match_household(total["household_type"], HOUSEHOLD_COUPLE)
        if couple_label is None:
            continue
        total_pps = (
            total[total["household_type"] == couple_label]["value"].iloc[0]
            * adult_equivalent_factor
        )
        national_total = total[
            total["household_type"].astype(str).str.contains("^total", case=False)
        ]
        # --- towns & suburbs factor on the total ---------------------------------
        by_urbanisation, _ = _per_household(
            country_rows[
                (country_rows["statistic"] == "total_by_urb") & (country_rows["year"] == year)
            ]
        )
        towns = by_urbanisation[
            by_urbanisation["area_type"].astype(str).str.contains("towns and suburbs", case=False)
        ]
        all_areas = by_urbanisation[
            by_urbanisation["area_type"].astype(str).str.contains("^total|all areas", case=False)
        ]
        denominator = (
            all_areas["value"].iloc[0]
            if not all_areas.empty
            else (
                national_total["value"].iloc[0] / (1.5 if adult_equivalent_factor == 1.5 else 1)
                if not national_total.empty and adult_equivalent_factor == 1.0
                else None
            )
        )
        towns_factor = (
            towns["value"].iloc[0] / denominator if (not towns.empty and denominator) else 1.0
        )
        # --- level-2 structure of the couple type, tilted towards towns & suburbs --
        shares_by_type = country_rows[
            (country_rows["statistic"] == "share_by_hhtype") & (country_rows["year"] == year)
        ]
        shares = {
            row.category: row.value / 1000
            for row in shares_by_type[
                shares_by_type["household_type"] == couple_label
            ].itertuples()
            if row.category in LEVEL2
        }
        national = {
            row.category: row.value / 1000
            for row in shares_by_type[
                shares_by_type["household_type"].astype(str).str.contains("^total", case=False)
            ].itertuples()
            if row.category in LEVEL2
        }
        levels = country_rows[
            (country_rows["statistic"] == "level_by_coicop") & (country_rows["year"] == year)
        ]
        levels, _ = _per_household(levels) if not levels.empty else (levels, 1.0)
        level_by_coicop = {row.category: row.value for row in levels.itertuples()}
        if level_by_coicop.get("CP04") and all(
            level_by_coicop.get(coicop) for coicop in CP04_NON_RENT
        ):
            for coicop in CP04_NON_RENT:
                cp04_split[coicop].append(level_by_coicop[coicop] / level_by_coicop["CP04"])
        if not national and level_by_coicop.get("CP00"):
            national = {
                coicop: level_by_coicop[coicop] / level_by_coicop["CP00"]
                for coicop in LEVEL2
                if coicop in level_by_coicop
            }
        if not shares:
            shares = dict(national)
        if not shares:
            continue
        shares_by_urbanisation = country_rows[
            (country_rows["statistic"] == "share_by_urb") & (country_rows["year"] == year)
        ]
        towns_shares = {
            row.category: row.value / 1000
            for row in shares_by_urbanisation[
                shares_by_urbanisation["area_type"]
                .astype(str)
                .str.contains("towns and suburbs", case=False)
            ].itertuples()
        }
        adjusted = {
            coicop: share
            * (
                towns_shares[coicop] / national[coicop]
                if towns_shares.get(coicop) and national.get(coicop)
                else 1.0
            )
            for coicop, share in shares.items()
        }
        total_share = sum(adjusted.values()) or 1.0
        adjusted = {coicop: share / total_share for coicop, share in adjusted.items()}
        # --- split into budget categories using national detailed structure -------
        cat_share: dict[str, tuple[float, str]] = {}
        for parent in LEVEL2:
            if parent not in adjusted:
                continue
            kids = [
                coicop for coicop in COICOP_CATS if coicop.startswith(parent) and len(coicop) > 4
            ]
            used = 0.0
            if level_by_coicop.get(parent):
                for coicop in kids:
                    if coicop not in level_by_coicop:
                        continue
                    subcategory_level = level_by_coicop[coicop]
                    if coicop == "CP125":  # 'other insurance' = CP125 minus listed subtypes
                        subcategory_level = max(
                            level_by_coicop[coicop]
                            - sum(
                                level_by_coicop.get(k, 0) for k in ("CP1252", "CP1253", "CP1254")
                            ),
                            0,
                        )
                    coicop_share = adjusted[parent] * subcategory_level / level_by_coicop[parent]
                    cat_share[coicop] = (coicop_share, COICOP_CATS[coicop])
                    used += coicop_share
            if parent in COICOP_CATS:  # remainder (or all of it) to the parent category
                cat_share[parent] = (max(adjusted[parent] - used, 0), COICOP_CATS[parent])
            elif used == 0:
                cat_share[parent] = (adjusted[parent], parent.lower() + "_unsplit")
        local_per_pps = context.local_per_pps(iso3, year)
        if not local_per_pps:
            continue
        couple_pps = total_pps * towns_factor
        for code, (share, cat) in cat_share.items():
            annual_local = couple_pps * share * local_per_pps
            factor, price_year, index_used = context.hicp_factor(iso3, code, year)
            annual_local *= factor
            intl, _ = context.to_intl_dollars(annual_local, iso3, price_year)
            out.append(
                {
                    "iso3": iso3,
                    "country": COUNTRIES[iso3][2],
                    "category": cat,
                    "coicop": code,
                    "monthly_local": annual_local / 12,
                    "currency": LOCAL_CURRENCY.get(iso3, "EUR"),
                    "monthly_intl_dollars": intl / 12 if intl else None,
                    "survey_year": year,
                    "price_year": price_year,
                    "household_type": couple_label,
                    "area_type": "towns and suburbs" if towns_factor != 1.0 else "all areas",
                    "method": f"HBS couple total x share; urb factor {towns_factor:.3f}; "
                    f"HICP {index_used or 'none'} x{factor:.3f}"
                    + ("; per-adult-equivalent x1.5" if adult_equivalent_factor != 1 else ""),
                    "source": "Eurostat HBS",
                    "estimated": True,
                }
            )
    return _split_unsplit_cp04(out, cp04_split)


def _split_unsplit_cp04(out: list[dict], cp04_split: dict[str, list[float]]) -> list[dict]:
    """A country without HBS detail for COICOP 04 got the whole group as 'cp04_unsplit',
    and that group is mostly actual + imputed RENT, which the rent / house purchase already
    pays. Keep only its utilities and maintenance, using the median structure of the
    countries that publish the detail."""
    median_split = {
        coicop: float(pd.Series(shares).median())
        for coicop, shares in cp04_split.items()
        if shares
    }
    rows_out = []
    for row in out:
        if row["category"] != "cp04_unsplit":
            rows_out.append(row)
            continue
        if len(median_split) < len(CP04_NON_RENT):
            continue  # no structure to borrow: drop it rather than double-count rent
        for coicop in CP04_NON_RENT:
            k = dict(row)
            k.update(
                category=COICOP_CATS[coicop],
                coicop=coicop,
                monthly_local=row["monthly_local"] * median_split[coicop],
                monthly_intl_dollars=(row["monthly_intl_dollars"] or 0) * median_split[coicop]
                or None,
                method=row["method"]
                + f"; no CP04 detail: x{median_split[coicop]:.3f} = median {coicop} share "
                "of CP04 in countries with detail",
            )
            rows_out.append(k)
    return rows_out


def _budget_us(long, context):
    consumer_expenditure = long[
        (long["source"] == "BLS CE (via FRED)") & (long["household_type"] == "married couple only")
    ]
    if consumer_expenditure.empty:
        return []
    year = int(consumer_expenditure["year"].max())
    consumer_expenditure = consumer_expenditure[consumer_expenditure["year"] == year]
    out = []
    values = consumer_expenditure.set_index("category")["value"]
    # Residual categories: FRED only carries the CE aggregates for these groups
    derived = []
    if {"TRANS", "VEHPURCH", "PUBTRANS"} <= set(values.index):
        derived.append(
            (
                "CE:TRANS-VEHPURCH-PUBTRANS",
                "vehicle_running",
                values["TRANS"] - values["VEHPURCH"] - values["PUBTRANS"],
            )
        )
    if {"HEALTH", "HLTHINSR"} <= set(values.index):
        derived.append(
            ("CE:HEALTH-HLTHINSR", "health_out_of_pocket", values["HEALTH"] - values["HLTHINSR"])
        )
    for code, cat, value in derived:
        intl, _ = context.to_intl_dollars(value, "USA", year)
        out.append(
            {
                "iso3": "USA",
                "country": "United States",
                "category": cat,
                "coicop": code,
                "monthly_local": value / 12,
                "currency": "USD",
                "monthly_intl_dollars": intl / 12 if intl else None,
                "survey_year": year,
                "price_year": year,
                "household_type": "married couple only",
                "area_type": "all areas",
                "method": f"CE mean, residual {code.split(':')[1]} / 12",
                "source": "BLS CE",
                "estimated": True,
            }
        )
    for row in consumer_expenditure.itertuples():
        cat = CONSUMER_EXPENDITURE_TO_LINE.get(row.category)
        if cat is None:
            continue
        intl, _ = context.to_intl_dollars(row.value, "USA", year)
        out.append(
            {
                "iso3": "USA",
                "country": "United States",
                "category": cat,
                "coicop": row.category,
                "monthly_local": row.value / 12,
                "currency": "USD",
                "monthly_intl_dollars": intl / 12 if intl else None,
                "survey_year": year,
                "price_year": year,
                "household_type": "married couple only",
                "area_type": "all areas",
                "method": "CE mean annual spend / 12",
                "source": "BLS CE",
                "estimated": False,
            }
        )
    return out


# Anchored to ONE level of the SHS hierarchy: unanchored matching ("rent" also hit
# "Rented living quarters", "Parking at rented ...") double-counted sub-items.
SHS_TO_LINE = [
    (r"^food purchased from stores$", "groceries"),
    (r"^food purchased from restaurants$", "restaurants_hotels"),
    (r"^rent$", "rent_actual"),
    (r"^owned living quarters$", "owner_costs_mortgage_tax_maint"),
    (r"^water, fuel and electricity for principal accommodation$", "energy_home"),
    (r"^other accommodation$", "restaurants_hotels"),
    (r"^household operations$", "household_operations"),
    (r"^household furnishings and equipment$", "furnishings_household"),
    (r"^clothing and accessories$", "clothing"),
    (r"^private transportation$", "vehicle_all"),
    (r"^public transportation$", "transport_services"),
    (r"^health care$", "health_out_of_pocket"),
    (r"^personal care$", "personal_misc"),
    (r"^recreation$", "recreation"),
    (r"^education$", "education"),
    (r"^reading materials", "recreation"),
    (r"^games of chance", "recreation"),
    (r"^tobacco products", "alcohol_tobacco"),
    (r"^miscellaneous expenditures$", "personal_misc"),
    (r"^total current consumption$", "TOTAL"),
]


SHS_COUPLE = r"^couples? without children"


SHS_WITH_CHILDREN = r"^couples? with children"


def _shs_by_line(long, pattern):
    shs_rows = long[
        (long["source"] == "StatCan SHS")
        & long["household_type"]
        .astype(str)
        .str.contains(pattern, case=False, na=False, regex=True)
    ]
    if shs_rows.empty:
        return None, {}
    year = int(shs_rows["year"].max())
    by_line: dict[str, float] = {}
    for row in shs_rows[shs_rows["year"] == year].itertuples():
        cat = next(
            (
                line
                for pattern, line in SHS_TO_LINE
                if re.search(pattern, str(row.category).strip(), re.I)
            ),
            None,
        )
        if cat:
            by_line[cat] = by_line.get(cat, 0.0) + row.value
    return year, by_line


def _budget_canada(long, context):
    year, by_line = _shs_by_line(long, SHS_COUPLE)
    out = []
    for cat, amount in by_line.items():
        intl, _ = context.to_intl_dollars(amount, "CAN", year)
        out.append(
            {
                "iso3": "CAN",
                "country": "Canada",
                "category": cat,
                "coicop": "SHS",
                "monthly_local": amount / 12,
                "currency": "CAD",
                "monthly_intl_dollars": intl / 12 if intl else None,
                "survey_year": year,
                "price_year": year,
                "household_type": "Couples without children",
                "area_type": "all areas",
                "method": "SHS mean / 12",
                "source": "StatCan SHS",
                "estimated": False,
            }
        )
    return out


UK_FAMILY_SPENDING_LINES = {
    "CP01": "groceries",
    "CP02": "alcohol_tobacco",
    "CP03": "clothing",
    "CP041": "rent_actual",
    "CP043": "home_maintenance",
    "CP044": "water_refuse",
    "CP045": "energy_home",
    "CP05": "furnishings_household",
    "CP06": "health_out_of_pocket",
    "CP07": "transport_all",
    "CP08": "phone_internet",
    "CP09": "recreation",
    "CP10": "education",
    "CP11": "restaurants_hotels",
    "CP12": "personal_misc",
    "CP13": "other_items_incl_mortgage_interest",
    "TOTAL": "TOTAL",
}


def _budget_uk(long, context):
    family_spending = long[
        (long["source"].astype(str).str.startswith("ONS Family Spending"))
        & (long["household_type"] == "two adults")
    ]
    out = []
    has_split = (family_spending["category"] == "CP045").any()
    for row in family_spending.itertuples():
        cat = UK_FAMILY_SPENDING_LINES.get(row.category)
        if row.category == "CP04" and not has_split:
            cat = "housing_net_fuel_power"
        if cat is None:
            continue
        monthly = row.value * 52 / 12
        price_factor, price_year, _ = context.hicp_factor(
            "GBR", "CP00", int(row.year)
        )  # UK HICP ends 2020 -> ~1
        intl, _ = context.to_intl_dollars(monthly * 12, "GBR", int(row.year))
        out.append(
            {
                "iso3": "GBR",
                "country": "United Kingdom",
                "category": cat,
                "coicop": row.category,
                "monthly_local": monthly,
                "currency": "GBP",
                "monthly_intl_dollars": intl / 12 if intl else None,
                "survey_year": int(row.year),
                "price_year": int(row.year),
                "household_type": "two adults (non-retired)",
                "area_type": "all areas",
                "method": "weekly x 52/12"
                + (f"; {row.method}" if isinstance(row.method, str) else ""),
                "source": row.source,
                "estimated": bool(row.estimated),
            }
        )
    council_tax = context.reference("GBR", "council_tax_annual")
    if out and council_tax is not None:
        out.append(
            {
                "iso3": "GBR",
                "country": "United Kingdom",
                "category": "council_tax",
                "coicop": "ref",
                "monthly_local": council_tax["value"] / 12,
                "currency": "GBP",
                "monthly_intl_dollars": None,
                "survey_year": council_tax["as_of"],
                "price_year": council_tax["as_of"],
                "household_type": "Band D",
                "area_type": "England average",
                "method": "annual / 12",
                "source": council_tax["source"],
                "estimated": False,
            }
        )
    return out


# Countries with no household budget survey in the data: same real consumption as a
# neighbour, re-priced with Eurostat category PPPs. ESTIMATE (quality C).
BUDGET_PROXY = {"CHE": "AUT", "LIE": "AUT", "ISL": "NOR"}


def _budget_proxy(budget: pd.DataFrame, context: DeriveContext) -> list[dict]:
    out = []
    have = set(budget["iso3"]) if not budget.empty else set()
    for iso3, neighbour in BUDGET_PROXY.items():
        if iso3 in have or neighbour not in have:
            continue
        neighbour_budget = budget[budget["iso3"] == neighbour]
        for row in neighbour_budget.to_dict("records"):
            year = (
                int(row["survey_year"])
                if str(row["survey_year"]).isdigit()
                else context.latest_year
            )
            code = str(row["coicop"])[:4] if str(row["coicop"]).startswith("CP") else "A01"
            ppp_neighbour, ppp_country = (
                context.ppp_category(neighbour, code, year),
                context.ppp_category(iso3, code, year),
            )
            if iso3 == "LIE" and ppp_country is None:
                ppp_country = context.ppp_category("CHE", code, year)
            if not ppp_neighbour or not ppp_country:
                continue
            local = row["monthly_local"] / ppp_neighbour * ppp_country
            intl, _ = context.to_intl_dollars(local * 12, iso3, context.latest_year)
            out.append(
                {
                    **row,
                    "iso3": iso3,
                    "country": COUNTRIES[iso3][2],
                    "monthly_local": local,
                    "currency": LOCAL_CURRENCY.get(iso3, "EUR"),
                    "monthly_intl_dollars": intl / 12 if intl else None,
                    "method": f"ESTIMATE: {neighbour} couple quantities x {iso3}/{neighbour} PPP "
                    f"for {code} ({ppp_country / ppp_neighbour:.2f})",
                    "source": f"proxy: {row['source']} ({neighbour}) + Eurostat PPP",
                    "estimated": True,
                }
            )
    return out


def _mandatory_health(budget: pd.DataFrame, context: DeriveContext) -> list[dict]:
    out = []
    for _, reference in context.references[
        context.references["item"] == "mandatory_health_premium_adult_monthly"
    ].iterrows():
        if budget.empty or reference["iso3"] not in set(budget["iso3"]):
            continue
        # Some surveys (e.g. Dutch HBS) already record the basic premium under health
        # insurance: only add the reference premium when the survey line is clearly
        # missing it (Swiss/Liechtenstein proxy budgets come from Austria).
        health_insurance = budget[
            (budget["iso3"] == reference["iso3"]) & (budget["category"] == "insurance_health")
        ]["monthly_local"].sum()
        if health_insurance >= 0.5 * 2 * reference["value"] and not str(
            budget[budget["iso3"] == reference["iso3"]]["source"].iloc[0]
        ).startswith("proxy"):
            continue
        out.append(
            {
                "iso3": reference["iso3"],
                "country": COUNTRIES[reference["iso3"]][2],
                "category": "health_insurance_mandatory",
                "coicop": "ref",
                "monthly_local": 2 * reference["value"],
                "currency": str(reference["unit"]).split("/")[0],
                "monthly_intl_dollars": None,
                "survey_year": reference["as_of"],
                "price_year": reference["as_of"],
                "household_type": "2 adults",
                "area_type": "national average",
                "method": "2 x adult premium",
                "source": reference["source"],
                "estimated": reference["quality"] == "C",
            }
        )
    return out


COVERAGE_CATS = {  # budget category -> COICOP division whose HBS/NA ratio applies
    "groceries": "CP01",
    "alcohol_tobacco": "CP02",
    "clothing": "CP03",
    "furnishings_household": "CP05",
    "transport_services": "CP07",
    "phone_internet": "CP08",
    "recreation": "CP09",
    "education": "CP10",
    "restaurants_hotels": "CP11",
}


COVERAGE_CAP = {"CP11": 1.5}  # domestic concept: tourists' restaurant/hotel spending


def derive_budget_coverage(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """National-accounts household consumption per household / HBS mean per household, by
    COICOP division and HBS wave (2010, 2015, 2020), averaged. Rents (own model), health
    (own module) and CP12 (financial services, insurance, social protection: conceptual
    differences) are not corrected. Clipped to [1, 2] (restaurants & hotels 1.5). The
    engine applies ratio ** survey_correction (default 0.5). Non-EU countries: EU median."""
    coverage_rows = long[long["measure"] == "hbs_coverage"].dropna(subset=["year", "value"])
    if coverage_rows.empty:
        return pd.DataFrame()
    hbs_per_household = coverage_rows[
        coverage_rows.statistic == "hbs_eur_per_household"
    ].set_index(["iso3", "year", "category"])["value"]
    national_accounts = coverage_rows[coverage_rows.statistic == "na_meur"].set_index(
        ["iso3", "year", "category"]
    )["value"]
    households_thousands = coverage_rows[coverage_rows.statistic == "households_ths"].set_index(
        ["iso3", "year"]
    )["value"]
    rows = []
    for (iso3, year, coicop), survey_value in hbs_per_household.items():
        if (
            (iso3, year, coicop) in national_accounts.index
            and (iso3, year) in households_thousands.index
            and survey_value > 0
        ):
            rows.append(
                {
                    "iso3": iso3,
                    "year": int(year),
                    "coicop": coicop,
                    "ratio": national_accounts[(iso3, year, coicop)]
                    * 1e6
                    / (households_thousands[(iso3, year)] * 1e3)
                    / survey_value,
                }
            )
    ratios = pd.DataFrame(rows)
    if ratios.empty:
        return ratios
    ratios = ratios.groupby(["iso3", "coicop"], as_index=False).agg(
        ratio=("ratio", "mean"), year=("year", "max")
    )
    out = []
    eu_median = (
        ratios[ratios["iso3"].map(lambda iso3: COUNTRIES.get(iso3, ("", "", "", ""))[3] == "EU")]
        .groupby("coicop")["ratio"]
        .median()
    )
    for iso3 in COUNTRIES:
        for cat, coicop in COVERAGE_CATS.items():
            matching = ratios[
                (ratios.iso3 == ("CHE" if iso3 == "LIE" else iso3)) & (ratios.coicop == coicop)
            ]
            estimated = matching.empty
            raw = (
                float(eu_median.get(coicop, 1.0))
                if estimated
                else float(matching["ratio"].iloc[0])
            )
            out.append(
                {
                    "iso3": iso3,
                    "category": cat,
                    "coicop": coicop,
                    "raw_ratio": round(raw, 3),
                    "ratio": round(min(max(raw, 1.0), COVERAGE_CAP.get(coicop, 2.0)), 3),
                    "year": None if estimated else int(matching["year"].iloc[0]),
                    "estimated": estimated,
                    "source": (
                        "BEA personal consumption / BLS Consumer Expenditure Survey, per household"
                        if iso3 == "USA" and not estimated
                        else "Eurostat national accounts (nama_10_co3_p3) / HBS "
                        "(hbs_exp_t121) per household"
                        + (
                            " - EU median (no survey comparison for this country)"
                            if estimated
                            else ""
                        )
                    ),
                }
            )
    return pd.DataFrame(out)


PRICE_TREND_YEARS = 10


def hicp_budget_codes() -> dict[str, str]:
    """Budget line -> the HICP (COICOP) price index that tracks it."""
    code_for = {}
    for code, key in COICOP_CATS.items():  # most specific code wins
        if code in HICP_CODES and len(code) >= len(code_for.get(key, "")):
            code_for[key] = code
    code_for.update(
        {
            "childcare": "CP124",
            "phone_internet": "CP08",
            "vehicle_running": "CP0723",
            "rent": "CP041",
        }
    )
    return code_for


def derive_price_outlook(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Current price trends: how much faster (or slower) each budget line's prices rose than
    prices in general over the last 10 complete years (HICP by COICOP in Europe, CPI
    components in the US), and US market inflation expectations."""
    rows = []
    prices = long[long["measure"] == "price_level"].dropna(subset=["year", "value"])
    hicp = prices[prices["statistic"] == "hicp_index"]
    code_for = hicp_budget_codes()
    sources = []
    for iso3, country_rows in hicp.groupby("iso3"):
        sources.append(
            (
                iso3,
                country_rows.pivot_table(index="year", columns="category", values="value"),
                "CP00",
                code_for,
                "Eurostat HICP",
            )
        )
    us = prices[(prices["statistic"] == "cpi_component") & (prices["iso3"] == "USA")]
    if not us.empty:
        sources.append(
            (
                "USA",
                us.pivot_table(index="year", columns="category", values="value"),
                "all",
                {k: k for k in US_CPI_PARTS if k != "all"},
                "BLS CPI (FRED)",
            )
        )
    for iso3, index_table, all_code, line_codes, source in sources:
        if all_code not in index_table:
            continue
        index_table = index_table.dropna(subset=[all_code])
        if index_table.empty:
            continue
        year_to = int(index_table.index.max())
        year_from = year_to - PRICE_TREND_YEARS
        if year_from not in index_table.index:
            continue
        base = (index_table.loc[year_to, all_code] / index_table.loc[year_from, all_code]) ** (
            1 / PRICE_TREND_YEARS
        )
        for key, code in line_codes.items():
            if (
                code not in index_table
                or pd.isna(index_table.loc[year_from, code])
                or pd.isna(index_table.loc[year_to, code])
            ):
                continue
            country_rows = (index_table.loc[year_to, code] / index_table.loc[year_from, code]) ** (
                1 / PRICE_TREND_YEARS
            )
            rows.append(
                {
                    "iso3": iso3,
                    "item": f"rel:{key}",
                    "value": round(100 * (country_rows / base - 1), 3),
                    "period": f"{year_from}-{year_to}",
                    "source": f"{source} {code} vs all items",
                }
            )
    outlook = long[long["measure"] == "inflation_outlook"].dropna(subset=["value"])
    for statistic, item in (("breakeven_5y", "inflation_5y"), ("forward_5y5y", "inflation_5y5y")):
        latest = outlook[outlook["statistic"] == statistic].sort_values("period").tail(3)
        if not latest.empty:
            rows.append(
                {
                    "iso3": "USA",
                    "item": item,
                    "value": round(float(latest["value"].mean()), 3),
                    "period": str(latest["period"].iloc[-1]),
                    "source": f"{latest['series'].iloc[-1]} (last 3 months)",
                }
            )
    household_costs = long[
        (long["measure"] == "price_level") & (long["statistic"] == "household_cost")
    ].dropna(subset=["value"])
    for row in household_costs.itertuples(index=False):  # items hci_12m, cpi_5y, ...
        rows.append(
            {
                "iso3": row.iso3,
                "item": row.category,
                "value": round(float(row.value), 3),
                "period": str(row.period),
                "source": str(row.method),
            }
        )
    return pd.DataFrame(rows)
