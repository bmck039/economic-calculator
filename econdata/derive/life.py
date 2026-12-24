"""Derived life events: home purchase, children, family, pensions, university."""

from __future__ import annotations

import math
from datetime import datetime

import pandas as pd

from econdata.config import COUNTRIES, EURO_DATA, EUROPE, LOCAL_CURRENCY
from econdata.derive.budget import (
    SHS_COUPLE,
    SHS_WITH_CHILDREN,
    _match_household,
    _per_household,
    _shs_by_line,
)
from econdata.derive.context import DeriveContext
from econdata.sources.spending import (
    CE_AVERAGE_CHILDREN,
    HBS_AVERAGE_CHILDREN,
    HOUSEHOLD_ANY_CHILDREN,
    HOUSEHOLD_COUPLE,
    HOUSEHOLD_ONE_CHILD,
    SHS_AVERAGE_CHILDREN,
)
from econdata.tidy import latest


# ---------- Life events ----------------------------------------------------
def mortgage_payment(principal: float, rate_pct: float, years: int) -> float:
    monthly_rate = rate_pct / 100 / 12
    n = years * 12
    if monthly_rate == 0:
        return principal / n
    return principal * monthly_rate / (1 - (1 + monthly_rate) ** -n)


def derive_life_events(
    long: pd.DataFrame, context: DeriveContext, home_size_square_metres: float
) -> pd.DataFrame:
    """life_events.csv: wedding, children, house purchase, rents, emergencies and the
    survey households' income, one row per item."""
    rows = _Rows()
    _wedding_costs(rows, context)
    _child_costs(rows, long, context)
    _house_purchase(rows, context, home_size_square_metres)
    _rents(rows, context)
    _emergencies(rows, long, context)
    _survey_households(rows, long, context)
    return pd.DataFrame(rows)


class _Rows(list):
    """The rows of life_events.csv; `add` skips missing values."""

    def add(self, iso3, event, item, value, unit, year=None, source="", method="", quality=""):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return
        self.append(
            {
                "iso3": iso3,
                "country": COUNTRIES.get(iso3, ("", "", iso3))[2],
                "event": event,
                "item": item,
                "value": value,
                "unit": unit,
                "year": year,
                "source": source,
                "method": method,
                "quality": quality,
            }
        )


def _wedding_costs(rows: _Rows, context: DeriveContext) -> None:
    """Average wedding cost: the reference value, else the US mean scaled by price levels."""
    latest_year = context.latest_year
    us_cost = context.reference("USA", "average_wedding_cost")
    for iso3 in COUNTRIES:
        reference = context.reference(iso3, "average_wedding_cost")
        if reference is not None and reference["iso3"] == iso3:
            rows.add(
                iso3,
                "wedding",
                "average_cost",
                reference["value"],
                reference["unit"],
                reference["as_of"],
                reference["source"],
                "reference (mean)",
                reference["quality"],
            )
        elif us_cost is not None:
            # scale the US mean by relative price levels (PPP/FX), in local currency
            price_level_us, _ = context.world_bank_value("price_level_ratio", "USA", latest_year)
            price_level, _ = context.world_bank_value("price_level_ratio", iso3, latest_year)
            fx, _ = context.world_bank_value("exchange_rate", iso3, latest_year)
            if price_level and price_level_us and fx:
                rows.add(
                    iso3,
                    "wedding",
                    "average_cost",
                    us_cost["value"] * (price_level / price_level_us) * fx,
                    LOCAL_CURRENCY.get(iso3, "EUR"),
                    latest_year,
                    "derived from The Knot (US)",
                    "US mean x relative price level x FX: VERY rough",
                    "C",
                )


def _child_costs(rows: _Rows, long: pd.DataFrame, context: DeriveContext) -> None:
    """Net childcare costs and the extra spending of couples with children."""
    net_childcare = long[(long["measure"] == "childcare_net_cost")]
    for iso3, country_rows in net_childcare.groupby("iso3"):
        country_rows = latest(country_rows, ["household_type", "statistic", "unit", "category"])
        for row in country_rows.itertuples():
            rows.add(
                iso3,
                "children",
                f"childcare_net_cost [{row.statistic}|{row.category}]",
                row.value,
                row.unit,
                row.year,
                "OECD TaxBEN",
                row.household_type,
                "A",
            )
    consumer_expenditure = long[
        (long["source"] == "BLS CE (via FRED)") & (long["category"] == "TOTALEXP")
    ]
    if not consumer_expenditure.empty:
        y = int(consumer_expenditure["year"].max())
        by_type = consumer_expenditure[consumer_expenditure["year"] == y].set_index(
            "household_type"
        )["value"]
        base = by_type.get("married couple only")
        for group in ("married couple, oldest child under 6", "married couple, oldest child 6-17"):
            if base is not None and group in by_type:
                rows.add(
                    "USA",
                    "children",
                    f"extra_spending_vs_couple ({group})",
                    (by_type[group] - base) / 12,
                    "USD/month",
                    y,
                    "BLS CE",
                    "household with children minus couple-only (all children, ~1.9 avg)",
                    "B",
                )
    # HBS publishes only "two adults with dependent children" (no 1/2-child split): the
    # per-child figure divides by the EU-average number of children in such households.
    household_spending = context.measure("household_spending_raw")
    household_spending = household_spending[household_spending["statistic"] == "total_by_hhtype"]
    for iso3, country_rows in household_spending.groupby("iso3"):
        y = int(country_rows["year"].max())
        country_rows, _ = _per_household(country_rows[country_rows["year"] == y])
        if country_rows["unit"].astype(str).str.contains("AE", case=False).all():
            continue  # per-adult-equivalent units cannot give a child's extra cost

        def first(patterns):
            label = _match_household(country_rows["household_type"], patterns)
            return (
                None
                if label is None
                else country_rows[country_rows["household_type"] == label]["value"].iloc[0]
            )

        base, one, any_children = (
            first(HOUSEHOLD_COUPLE),
            first(HOUSEHOLD_ONE_CHILD),
            first(HOUSEHOLD_ANY_CHILDREN),
        )
        local_per_pps = context.local_per_pps(iso3, y)
        if not (base and local_per_pps):
            continue
        price_factor, price_year, _ = context.hicp_factor(iso3, "CP00", y)
        unit = LOCAL_CURRENCY.get(iso3, "EUR") + "/month"
        if one:
            rows.add(
                iso3,
                "children",
                "extra_spending_per_child",
                (one - base) * local_per_pps * price_factor / 12,
                unit,
                price_year,
                "Eurostat HBS",
                f"HBS {y}: 2 adults+1 child minus 2 adults, HICP",
                "B",
            )
        elif any_children:
            rows.add(
                iso3,
                "children",
                "extra_spending_per_child",
                (any_children - base) / HBS_AVERAGE_CHILDREN * local_per_pps * price_factor / 12,
                unit,
                price_year,
                "Eurostat HBS",
                f"ESTIMATE: HBS {y} (2 adults with dependent children - 2 adults) / "
                f"{HBS_AVERAGE_CHILDREN} avg children, rolled by HICP",
                "C",
            )
    family_spending = long[
        long["source"].astype(str).str.startswith("ONS Family Spending")
        & (long["category"] == "TOTAL")
    ]
    if not family_spending.empty:
        t = family_spending.set_index("household_type")["value"]
        if "two adults" in t and "two adults, one child" in t:
            rows.add(
                "GBR",
                "children",
                "extra_spending_per_child",
                (t["two adults, one child"] - t["two adults"]) * 52 / 12,
                "GBP/month",
                int(family_spending["year"].iloc[0]),
                "ONS Family Spending",
                "2 adults+1 child minus 2 non-retired adults (total incl. 'other items')",
                "B",
            )
    year_with_children, with_children = _shs_by_line(long, SHS_WITH_CHILDREN)
    _, couples = _shs_by_line(long, SHS_COUPLE)
    if with_children.get("TOTAL") and couples.get("TOTAL"):
        rows.add(
            "CAN",
            "children",
            "extra_spending_per_child",
            (with_children["TOTAL"] - couples["TOTAL"]) / SHS_AVERAGE_CHILDREN / 12,
            "CAD/month",
            year_with_children,
            "StatCan SHS",
            f"ESTIMATE: (couples with children - without) / {SHS_AVERAGE_CHILDREN} "
            "avg children; current consumption",
            "C",
        )
    if "USA" in COUNTRIES:
        for row in [x for x in rows if x["iso3"] == "USA" and "oldest child under 6" in x["item"]]:
            rows.add(
                "USA",
                "children",
                "extra_spending_per_child",
                row["value"] / CE_AVERAGE_CHILDREN,
                "USD/month",
                row["year"],
                "BLS CE",
                "ESTIMATE: (married couple, oldest child <6 - couple only) / "
                f"{CE_AVERAGE_CHILDREN}",
                "C",
            )


def _house_purchase(rows: _Rows, context: DeriveContext, home_size_square_metres: float) -> None:
    """Home price, down payment, transfer tax, mortgage rate and payments."""
    housing = context.measure("housing")
    housing = housing[housing["statistic"] == "house_price_index"]
    rates = context.measure("housing")
    rates = rates[rates["statistic"].astype(str).str.startswith("mortgage_rate")]
    rate_preference = [
        "mortgage_rate_new_loans",
        "mortgage_rate_10y_fixed_median",
        "mortgage_rate_30y_fixed",
        "mortgage_rate_2y_fixed_75ltv",
        "mortgage_rate_5y_posted",
    ]
    prices: dict[str, tuple] = {}
    for iso3 in COUNTRIES:
        price, unit, source, year, quality = None, LOCAL_CURRENCY.get(iso3, "EUR"), "", None, "B"
        price_per_square_metre = context.reference(iso3, "new_dwelling_price_per_m2")
        if iso3 == "USA":
            us_housing = context.measure_for("housing", "USA")
            us_housing = us_housing[
                us_housing["statistic"] == "median_existing_single_family_price"
            ]
            if not us_housing.empty:
                us_housing = us_housing.sort_values("period").iloc[-1]
                price, source, year = (
                    us_housing["value"],
                    "NAR via FRED (median existing single-family)",
                    us_housing["period"],
                )
        elif iso3 in ("CAN", "GBR"):
            reference = context.reference(iso3, "average_home_price")
            if reference is not None:
                price, source, year = (
                    reference["value"],
                    reference["source"] + " (mean)",
                    reference["as_of"],
                )
        elif price_per_square_metre is not None and price_per_square_metre["iso3"] == iso3:
            price_from_size = price_per_square_metre["value"] * home_size_square_metres
            price_index = housing[housing["iso3"] == iso3].sort_values("year")
            if not price_index.empty and (price_index["year"] == 2025).any():
                price_from_size *= (
                    price_index["value"].iloc[-1]
                    / price_index[price_index["year"] == 2025]["value"].iloc[0]
                )
                year = int(price_index["year"].iloc[-1])
            else:
                year = 2025
            price = (
                context.to_local(price_from_size, "EUR", iso3, year)
                if iso3 not in EURO_DATA
                else price_from_size
            )
            source = (
                f"Deloitte new-dwelling EUR/m2 x {home_size_square_metres:g} m2 x Eurostat HPI"
            )
        if price is not None:
            prices[iso3] = (price, unit, source, year, quality)
    # Countries without a price: median price-to-income ratio of the others (Europe)
    # x local median couple disposable income. ESTIMATE, quality C.
    income_by_country = {}
    household_income = context.measure("household_income")
    household_income = household_income[
        (household_income["statistic"] == "median")
        & household_income["unit"].astype(str).str.startswith("NAC")
        & household_income["household_type"].astype(str).str.fullmatch("Two adults", case=False)
    ]
    for iso3, country_rows in household_income.groupby("iso3"):
        income_by_country[iso3] = (
            country_rows.sort_values("year")["value"].iloc[-1] * 1.5
        )  # equivalised -> couple
    ratios = [
        prices[iso3][0] / income_by_country[iso3]
        for iso3 in prices
        if iso3 in income_by_country and iso3 in EUROPE
    ]
    if ratios:
        price_to_income = float(pd.Series(ratios).median())
        for iso3 in EUROPE:
            if iso3 not in prices and iso3 in income_by_country:
                prices[iso3] = (
                    price_to_income * income_by_country[iso3],
                    LOCAL_CURRENCY.get(iso3, "EUR"),
                    f"ESTIMATE: median European price-to-income ratio "
                    f"({price_to_income:.1f}x couple disposable income, {len(ratios)} countries)"
                    " x local EU-SILC median",
                    context.latest_year,
                    "C",
                )
    for iso3, (price, unit, source, year, quality) in prices.items():
        rows.add(
            iso3,
            "house",
            "home_price",
            price,
            unit,
            year,
            source,
            "national level; suburban resale homes are often cheaper",
            quality,
        )
        down_payment = context.reference(iso3, "down_payment_pct_first_time")
        if iso3 == "CAN":
            down_payment_amount = (
                0.05 * min(price, 500000) + 0.10 * max(min(price, 1.5e6) - 500000, 0)
                if price < 1.5e6
                else 0.2 * price
            )
            down_payment_pct = down_payment_amount / price * 100
            down_payment_source = "Canadian minimum down payment rules"
        elif down_payment is not None:
            down_payment_pct, down_payment_source = down_payment["value"], down_payment["source"]
        else:
            down_payment_pct, down_payment_source = 20, "assumption"
        rows.add(
            iso3,
            "house",
            "down_payment_pct",
            down_payment_pct,
            "%",
            None,
            down_payment_source,
            "",
            "B",
        )
        rows.add(
            iso3,
            "house",
            "down_payment_amount",
            price * down_payment_pct / 100,
            unit,
            year,
            down_payment_source,
            "",
            "B",
        )
        transfer_tax = context.reference(iso3, "transfer_tax_pct")
        if transfer_tax is not None and pd.notna(transfer_tax["value"]):
            rows.add(
                iso3,
                "house",
                "transfer_tax_pct",
                transfer_tax["value"],
                "%",
                transfer_tax["as_of"],
                transfer_tax["source"],
                str(transfer_tax["note"]),
                "B",
            )
            rows.add(
                iso3,
                "house",
                "transfer_tax_amount",
                price * transfer_tax["value"] / 100,
                unit,
                year,
                transfer_tax["source"],
                f"{transfer_tax['value']}% ({transfer_tax['note']})",
                "B",
            )
    for iso3 in COUNTRIES:
        rate_rows = rates[rates["iso3"] == iso3]
        rate = None
        for st in rate_preference:
            us_housing = rate_rows[rate_rows["statistic"] == st].sort_values("period")
            if not us_housing.empty:
                rate, per, rate_source, rate_estimated = (
                    float(us_housing["value"].iloc[-1]),
                    us_housing["period"].iloc[-1],
                    us_housing["source"].iloc[-1],
                    st,
                )
                quality = "A"
                break
        if rate is None:
            mortgage_reference = context.reference(iso3, "mortgage_rate")
            if mortgage_reference is not None and mortgage_reference["iso3"] == iso3:
                rate, per, rate_source, rate_estimated, quality = (
                    float(mortgage_reference["value"]),
                    mortgage_reference["as_of"],
                    mortgage_reference["source"],
                    "reference",
                    mortgage_reference["quality"],
                )
        if rate is None:
            continue
        rows.add(
            iso3, "house", "mortgage_rate", rate, "%", per, rate_source, rate_estimated, quality
        )
        if iso3 in prices:
            price, unit = prices[iso3][0], prices[iso3][1]
            down_payment_pct = next(
                x["value"] for x in rows if x["iso3"] == iso3 and x["item"] == "down_payment_pct"
            )
            for term_years in (25, 30):
                rows.add(
                    iso3,
                    "house",
                    f"mortgage_payment_{term_years}y",
                    mortgage_payment(price * (1 - down_payment_pct / 100), rate, term_years),
                    unit + "/month",
                    None,
                    "derived",
                    f"annuity on price x (1-down payment) at {rate:.2f}%",
                    "B",
                )


def _rents(rows: _Rows, context: DeriveContext) -> None:
    """Rents. (What children add is in econsim/params/renting.csv: tools/rent_research.py.)"""
    # EU-SILC total housing cost of TENANTS (tenure=RENT; includes reduced-rent
    # tenants) for TWO-ADULT households, incl. utilities.
    silc = context.measure("housing")
    silc = silc[silc["statistic"] == "mean_total_housing_cost"]
    tenant = silc[silc["category"].astype(str).str.contains("tenant|market price", case=False)]
    for iso3, tenant_rows in tenant.groupby("iso3"):
        y = int(tenant_rows["year"].max())
        tenant_rows = tenant_rows[tenant_rows["year"] == y]
        by_household_type = tenant_rows.set_index(
            tenant_rows["household_type"].astype(str).str.lower()
        )["value"]
        base = by_household_type.get("two adults")
        label = "two adults"
        if base is None:
            base, label = by_household_type.get("total"), "all households"
        local_per_pps = context.local_per_pps(iso3, y)
        if base is None or not local_per_pps or "PPS" not in str(tenant_rows["unit"].iloc[0]):
            continue
        rows.add(
            iso3,
            "rent",
            "tenant_total_housing_cost",
            base * local_per_pps,
            LOCAL_CURRENCY.get(iso3, "EUR") + "/month",
            y,
            "Eurostat EU-SILC",
            f"MEAN total housing cost of tenants ({label}) incl. utilities; "
            "includes reduced-rent tenants",
            "A",
        )
    acs = context.measure_for("housing", "USA")
    acs = acs[acs["statistic"] == "median_gross_rent"].sort_values("year")
    if not acs.empty:
        rows.add(
            "USA",
            "rent",
            "median_gross_rent",
            acs["value"].iloc[-1],
            "USD/month",
            int(acs["year"].iloc[-1]),
            "Census ACS",
            "contract rent + utilities",
            "A",
        )
    else:
        reference = context.reference("USA", "median_gross_rent")
        if reference is not None:
            rows.add(
                "USA",
                "rent",
                "median_gross_rent",
                reference["value"],
                "USD/month",
                reference["as_of"],
                reference["source"],
                "contract rent + utilities (reference fallback)",
                reference["quality"],
            )
    canada_rents = context.measure_for("housing", "CAN")
    canada_rents = canada_rents[canada_rents["statistic"] == "average_rent_2br"]
    if not canada_rents.empty:
        y = int(canada_rents["year"].max())
        rows.add(
            "CAN",
            "rent",
            "median_of_centres_avg_rent_2br",
            canada_rents[canada_rents["year"] == y]["value"].median(),
            "CAD/month",
            y,
            "CMHC",
            "median across all centres 10k+ (unweighted; smaller centres count equally)",
            "B",
        )
    uk = context.reference("GBR", "average_monthly_rent")
    if uk is not None:
        rows.add(
            "GBR",
            "rent",
            "average_private_rent",
            uk["value"],
            "GBP/month",
            uk["as_of"],
            uk["source"],
            "mean",
            "A",
        )


def _emergencies(rows: _Rows, long: pd.DataFrame, context: DeriveContext) -> None:
    """Unexpected expenses, job-loss replacement rates and health-spending risk."""
    emergency = long[long["measure"] == "emergency"]
    for iso3, country_rows in emergency.groupby("iso3"):
        for statistic in ("share_cannot_cover_unexpected_expense", "unexpected_expense_size"):
            statistic_rows = country_rows[country_rows["statistic"] == statistic]
            if statistic.startswith("share"):
                pick = statistic_rows[
                    statistic_rows["household_type"]
                    .astype(str)
                    .str.contains("two adults", case=False)
                    & ~statistic_rows["household_type"]
                    .astype(str)
                    .str.contains("child|65 years or over|at least one", case=False)
                ]
                statistic_rows = (
                    pick
                    if not pick.empty
                    else statistic_rows[
                        statistic_rows["household_type"]
                        .astype(str)
                        .str.contains("total", case=False)
                    ]
                )
            if statistic_rows.empty:
                continue
            latest = statistic_rows.sort_values("year").iloc[-1]
            rows.add(
                iso3,
                "emergency",
                statistic,
                latest["value"],
                latest["unit"],
                int(latest["year"]),
                latest["source"],
                str(latest["household_type"]),
                "A",
            )
        nrr = country_rows[
            country_rows["statistic"].astype(str).str.startswith("net_replacement_rate")
        ]
        for (statistic, household_type), statistic_rows in nrr.groupby(
            ["statistic", "household_type"]
        ):
            latest = statistic_rows.sort_values("year").iloc[-1]
            rows.add(
                iso3,
                "emergency",
                f"{statistic} ({household_type})",
                latest["value"],
                latest["unit"],
                int(latest["year"]),
                "OECD TaxBEN",
                "job loss: household net income kept",
                "A",
            )
    health = long[
        (long["measure"] == "health")
        & long["statistic"].isin(
            [
                "share_oop_over_10pct_income",
                "share_oop_over_25pct_income",
                "out_of_pocket_per_capita",
            ]
        )
    ]
    for (iso3, statistic), statistic_rows in health.groupby(["iso3", "statistic"]):
        latest = statistic_rows.sort_values("year").iloc[-1]
        rows.add(
            iso3,
            "emergency",
            statistic,
            latest["value"],
            latest["unit"],
            int(latest["year"]),
            "WHO/World Bank",
            "catastrophic health spending risk",
            "A",
        )
    for _, latest in context.references[context.references["topic"] == "emergency"].iterrows():
        rows.add(
            latest["iso3"],
            "emergency",
            latest["item"],
            latest["value"],
            latest["unit"],
            latest["as_of"],
            latest["source"],
            latest["note"],
            latest["quality"],
        )


def _survey_households(rows: _Rows, long: pd.DataFrame, context: DeriveContext) -> None:
    """Income and housing costs of the households behind the survey budget."""
    # ---- income of the households behind the survey budget (all years; the app picks
    # the one matching the HBS survey year and scales the budget with the simulated
    # couple's income relative to it)
    survey_income = long[
        (long["measure"] == "household_income")
        & (long["series"].astype(str) == "ilc_di04:A2_2LT65")
        & long["unit"].astype(str).str.startswith("NAC")
    ]
    for (iso3, year), year_rows in survey_income.groupby(["iso3", "year"]):
        rows.add(
            iso3,
            "budget",
            "silc_median_equivalised_A2_lt65",
            float(year_rows["value"].iloc[0]),
            LOCAL_CURRENCY.get(iso3, "EUR") + "/year (equivalised)",
            int(year),
            "Eurostat EU-SILC ilc_di04 (two adults younger than 65)",
            "median equivalised net income; SILC year = income year + 1",
            "A",
        )
    # housing costs of the same (two-adult, all tenures) households: the budget scaling
    # works on income AFTER housing, so renters are not given owners' spending power
    housing_costs = long[
        (long["statistic"] == "mean_total_housing_cost")
        & (long["category"].astype(str) == "Total")
        & (long["household_type"].astype(str) == "Two adults")
    ]
    for (iso3, year), year_rows in housing_costs.groupby(["iso3", "year"]):
        local_per_pps = context.local_per_pps(iso3, int(year))
        if local_per_pps:
            rows.add(
                iso3,
                "budget",
                "silc_A2_mean_housing_cost",
                float(year_rows["value"].iloc[0]) * local_per_pps,
                LOCAL_CURRENCY.get(iso3, "EUR") + "/month",
                int(year),
                "Eurostat EU-SILC ilc_mded03 (two adults, all tenures)",
                "mean total housing cost incl. utilities, net of allowances; PPS x PPP",
                "A",
            )


# ---------- Families, survey coverage, pensions -------------------------------------
FAMILY_EDUCATION = {
    "all": "all",
    "below_upper_secondary": "below_upper_secondary",
    "upper_secondary": "upper_secondary",
    "tertiary": "tertiary",
}


def _latest_by(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.sort_values("year").groupby(keys, dropna=False).tail(1)


def derive_family(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Child penalty in employment and hours for the primary parent, and the age children
    leave home. earnings_factor = (employment rate x mean hours of employed) of women
    25-49 with n children and the youngest in a band / the same for women without
    children (Europe: mean hours = FT hours x (1 - PT share) + PT hours x PT share)."""
    rows = []
    family_work = long[long["measure"] == "family_work"].dropna(subset=["year", "value"])
    for iso3, country_rows in family_work.groupby("iso3"):
        country_rows = _latest_by(country_rows, ["statistic", "category", "household_type"])

        def values_for(statistic, household_type, category="all"):
            return country_rows.loc[
                (country_rows.statistic == statistic)
                & (country_rows.household_type == household_type)
                & (country_rows.category == category),
                "value",
            ]

        source = str(country_rows["source"].iloc[0])
        year = int(country_rows["year"].max())
        hours_full_time, hours_part_time = (
            values_for("hours_ft", "any"),
            values_for("hours_pt", "any"),
        )

        def hours(household_type):
            mean_hours = values_for("mean_hours", household_type)
            if not mean_hours.empty:
                return float(mean_hours.iloc[0])
            part_time = values_for("part_time_share", household_type)
            if part_time.empty:
                return None
            full_time_hours = float(hours_full_time.iloc[0]) if not hours_full_time.empty else 40.0
            part_time_hours = (
                float(hours_part_time.iloc[0])
                if not hours_part_time.empty
                else 0.55 * full_time_hours
            )
            return (
                full_time_hours * (1 - part_time.iloc[0] / 100)
                + part_time_hours * part_time.iloc[0] / 100
            )

        hours_without_children = hours("0|none")
        for household_type in sorted(set(country_rows["household_type"]) - {"0|none", "any"}):
            n_children, youngest_band = household_type.split("|")
            hours_with_children = hours(household_type)
            for cat in FAMILY_EDUCATION:
                employment_without, employment_with = (
                    values_for("employment_rate", "0|none", cat),
                    values_for("employment_rate", household_type, cat),
                )
                if (
                    employment_without.empty
                    or employment_with.empty
                    or not employment_without.iloc[0]
                ):
                    continue
                employment_ratio = float(employment_with.iloc[0] / employment_without.iloc[0])
                hours_ratio = (
                    (hours_with_children / hours_without_children)
                    if hours_with_children and hours_without_children
                    else 1.0
                )
                for item, value in (
                    ("employment_ratio", employment_ratio),
                    ("hours_ratio", hours_ratio),
                    ("earnings_factor", employment_ratio * hours_ratio),
                ):
                    rows.append(
                        {
                            "iso3": iso3,
                            "item": item,
                            "n_children": n_children,
                            "youngest": youngest_band,
                            "education": cat,
                            "value": round(min(value, 1.1), 3),
                            "year": year,
                            "source": source,
                            "estimated": True,
                            "method": "women 25-49 with children vs without",
                        }
                    )
    leave_home = long[long["measure"] == "age_leave_home"].dropna(subset=["year", "value"])
    for iso3, country_rows in leave_home.groupby("iso3"):
        latest = country_rows.sort_values("year").iloc[-1]
        rows.append(
            {
                "iso3": iso3,
                "item": "age_leave_home",
                "n_children": "",
                "youngest": "",
                "education": "all",
                "value": round(float(latest["value"]), 1),
                "year": int(latest["year"]),
                "source": str(latest["source"]),
                "estimated": int(latest["year"]) < datetime.now().year - 3,
                "method": "" if pd.isna(latest["method"]) else str(latest["method"]),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # countries with no data of their own: LIE <- CHE; otherwise nothing (engine default)
    if "LIE" not in set(df["iso3"]) and "CHE" in set(df["iso3"]):
        df = pd.concat(
            [
                df,
                df[df["iso3"] == "CHE"].assign(
                    iso3="LIE", estimated=True, method="proxy: Switzerland"
                ),
            ]
        )
    return df


def derive_pensions(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """One row per (country, item): net replacement rates at 0.5 / 1 / 2 x the average wage
    (mandatory), the retirement age for today's labour-market entrants, and life
    expectancy at 65 now and projected for 2065, by sex."""
    rows = []
    replacement = long[long["measure"] == "pension_replacement"].dropna(subset=["year", "value"])
    if not replacement.empty:
        replacement = _latest_by(replacement, ["iso3", "statistic", "category"])
        item = {
            "net_rate_half_average": "nrr50",
            "net_rate_average_earner": "nrr100",
            "net_rate_double_average": "nrr200",
        }
        for row in replacement.itertuples(index=False):
            if row.statistic in item:
                rows.append(
                    {
                        "iso3": row.iso3,
                        "item": item[row.statistic]
                        + ("" if row.category == "mandatory" else "_voluntary"),
                        "value": float(row.value),
                        "year": int(row.year),
                        "source": str(row.source),
                    }
                )
    retirement = long[long["measure"] == "retirement"].dropna(subset=["year", "value"])
    for (iso3, statistic), statistic_rows in retirement.groupby(["iso3", "statistic"]):
        if statistic == "life_expectancy_at_65":
            now = (
                int(
                    statistic_rows.loc[statistic_rows["year"] <= datetime.now().year, "year"].max()
                )
                if (statistic_rows["year"] <= datetime.now().year).any()
                else None
            )
            for (year, sex), year_rows in statistic_rows.groupby(["year", "category"]):
                tag = "now" if now is not None and int(year) == now else str(int(year))
                if tag == "now" or int(year) > datetime.now().year:
                    rows.append(
                        {
                            "iso3": iso3,
                            "item": f"le65_{sex}_{tag}",
                            "value": float(year_rows["value"].mean()),
                            "year": int(year),
                            "source": "OECD Pensions at a Glance (UN WPP)",
                        }
                    )
        elif statistic == "effective_exit_age":  # every year (men and women averaged)
            for year, year_rows in statistic_rows.groupby("year"):
                if int(year) <= datetime.now().year:
                    rows.append(
                        {
                            "iso3": iso3,
                            "item": "exit_age",
                            "value": round(float(year_rows["value"].mean()), 2),
                            "year": int(year),
                            "source": "OECD Pensions at a Glance: effective age of "
                            "labour market exit",
                        }
                    )
        else:
            statistic_rows = statistic_rows[statistic_rows["year"] == statistic_rows["year"].max()]
            rows.append(
                {
                    "iso3": iso3,
                    "item": {
                        "normal_age_future_entrant": "retirement_age",
                        "normal_age_current": "retirement_age_now",
                    }[statistic],
                    "value": round(float(statistic_rows["value"].mean()), 1),  # men/women average
                    "year": int(statistic_rows["year"].iloc[0]),
                    "source": str(statistic_rows["source"].iloc[0]),
                }
            )
    return pd.DataFrame(rows)


def derive_university(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Latest household payment to tertiary institutions per FTE student (local money)."""
    costs = long[long["measure"] == "tertiary_private_cost"].dropna(subset=["year", "value"])
    rows = []
    for iso3, country_rows in costs.groupby("iso3"):
        for statistic in ("households", "all_private"):
            statistic_rows = country_rows[country_rows["statistic"] == statistic]
            if not statistic_rows.empty:
                statistic_rows = statistic_rows.sort_values("year").iloc[-1]
                rows.append(
                    {
                        "iso3": iso3,
                        "per_student_year": float(statistic_rows["value"]),
                        "year": int(statistic_rows["year"]),
                        "basis": statistic,
                        "source": str(statistic_rows["source"]),
                        "estimated": statistic != "households",
                    }
                )
                break
    return pd.DataFrame(rows)
