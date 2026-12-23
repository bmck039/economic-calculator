"""Derived earnings tables: nowcasts, PPP, real wages, profiles, pay by
degree, mobility, US careers."""

from __future__ import annotations

import math
import re

import pandas as pd

from econdata.config import COUNTRIES, EUROPE, LOCAL_CURRENCY, NOTES
from econdata.derive.context import PER_YEAR, DeriveContext
from econdata.derive.cost_of_living import cost_of_living_by_country
from econdata.derive.labour import _LabourLookup
from econdata.tidy import TIDY_COLUMNS

# Bulgaria joined 1 Jan 2026; World Bank may still report BGN for earlier years, so
# it is handled through the exchange-rate ratio rather than assumed to be 1.


# ---------- SES nowcast ---------------------------------------------------
def derive_ses_nowcast(long: pd.DataFrame) -> pd.DataFrame:
    ses = long[(long["source"] == "Eurostat SES") & (long["unit"] == "EUR/month")]
    if ses.empty:
        return pd.DataFrame(columns=TIDY_COLUMNS)
    national_accounts_wages = long[
        (long["series"] == "nama_10_fte") & (long["unit"] == "EUR/year")
    ]
    eurostat_wage = {
        (row.iso3, int(row.year)): row.value for row in national_accounts_wages.itertuples()
    }
    oecd_wages = long[(long["measure"] == "avg_wage") & (long["source"] == "OECD average wages")]
    oecd_wages = oecd_wages[oecd_wages["unit"].astype(str).str.match(r"^[A-Z]{3}\|V$", na=False)]
    oecd_wage = {(row.iso3, int(row.year)): row.value for row in oecd_wages.itertuples()}
    out = []
    for iso3, country_rows in ses.groupby("iso3"):
        base_year = int(country_rows["year"].max())
        base = country_rows[country_rows["year"] == base_year]
        years = sorted(
            {year for (iso3_seen, year) in eurostat_wage if iso3_seen == iso3 and year > base_year}
        )
        growth_source = "nama_10_fte (EUR)"
        table = eurostat_wage
        if not years:
            years = sorted(
                {year for (iso3_seen, year) in oecd_wage if iso3_seen == iso3 and year > base_year}
            )
            growth_source, table = "OECD average wage (national currency, current)", oecd_wage
        if not years or (iso3, base_year) not in table:
            continue
        for y in years:
            factor = table[(iso3, y)] / table[(iso3, base_year)]
            rows = base.copy()
            rows["value"] = rows["value"] * factor
            rows["period"] = str(y)
            rows["year"] = y
            rows["estimated"] = True
            rows["method"] = (
                f"SES {base_year} x growth of {growth_source} {base_year}->{y} ({factor:.3f})"
            )
            rows["source"] = "Eurostat SES (nowcast)"
            rows["comparability_note"] = NOTES["ses_nowcast"]
            out.append(rows)
    return pd.concat(out)[TIDY_COLUMNS] if out else pd.DataFrame(columns=TIDY_COLUMNS)


# ---------- Earnings in international $ -----------------------------------
def derive_earnings_ppp(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    earnings = long[
        (long["measure"] == "earnings_by_age") & ~long["unit"].astype(str).str.startswith("PPS")
    ]
    out = []
    for row in earnings.itertuples():
        y = int(row.year)
        currency, per = str(row.unit).split("/")
        local = context.to_local(row.value * PER_YEAR[per], row.unit, row.iso3, y)
        if local is None:
            continue
        intl, ppp_year = context.to_intl_dollars(local, row.iso3, y)
        if intl is None:
            continue
        out.append(
            {
                **{column: getattr(row, column) for column in TIDY_COLUMNS},
                "annual_local": local,
                "ppp_year_used": ppp_year,
                "annual_intl_dollars": intl,
            }
        )
    return pd.DataFrame(out)


# ---------- Real wage history (stagnation) --------------------------------
def derive_real_wages(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Nominal -> real (latest-year prices) with CPI, indexed to the first year, CAGR.
    Vectorised: the old per-group loop over ~8k groups took most of a minute."""
    units = long["unit"].astype(str)
    selected = long[
        (
            (long["measure"] == "earnings_by_age")
            & (long["statistic"] == "median")
            & ~units.str.startswith("PPS")
        )
        | (
            (long["measure"] == "household_income")
            & (long["statistic"] == "median")
            & units.str.startswith(("NAC", "XDC", "EUR"))
        )
        |
        # OECD units are ISO codes: 'USD|V' = current prices (|Q = constant,
        # USD_PPP = converted); Eurostat 'NAC/year' or 'EUR/year'
        ((long["measure"] == "avg_wage") & units.str.match(r"^([A-Z]{3}\|V|NAC/|EUR/)", na=False))
    ]
    keys = ["iso3", "measure", "source", "age_band", "household_type", "area_type", "unit"]
    rows = selected[keys + ["year", "value", "estimated"]].dropna(subset=["year"]).copy()
    for k in keys:  # pandas 3: astype(str) keeps <NA>, and groupby would DROP those rows
        rows[k] = rows[k].fillna("").astype(str)
    rows["year"] = rows["year"].astype(int)
    rows = rows.sort_values(keys + ["year"]).drop_duplicates(keys + ["year"], keep="last")
    rows = rows[rows["iso3"] != "_"]
    eur = rows["unit"].str.split("/").str[0].str.split(" ").str[0] == "EUR"
    fx = [
        context.lcu_per_eur(iso3, year) if in_eur else 1.0
        for iso3, year, in_eur in zip(rows["iso3"], rows["year"], eur)
    ]
    rows["local"] = rows["value"] * pd.to_numeric(pd.Series(fx, index=rows.index), errors="coerce")
    rows["cpi"] = [context.cpi(iso3, year) for iso3, year in zip(rows["iso3"], rows["year"])]
    base = {
        iso3: context.world_bank_value("cpi_index", iso3, context.latest_year)
        for iso3 in rows["iso3"].unique()
    }
    rows["cpi_ref"] = rows["iso3"].map(lambda iso3: base[iso3][0])
    rows["price_base_year"] = rows["iso3"].map(lambda iso3: base[iso3][1])
    rows = rows.dropna(subset=["local", "cpi", "cpi_ref"])
    rows["real_local"] = rows["local"] * rows["cpi_ref"] / rows["cpi"]
    ppp = {
        iso3: context.to_intl_dollars(1.0, iso3, base[iso3][1])[0]
        for iso3 in rows["iso3"].unique()
        if base[iso3][1]
    }
    rows["real_intl_dollars"] = rows["real_local"] * pd.to_numeric(
        rows["iso3"].map(ppp), errors="coerce"
    )
    groups = rows.groupby(keys, sort=False)
    rows["_n"] = groups["year"].transform("size")
    rows = rows[rows["_n"] >= 2]
    groups = rows.groupby(keys, sort=False)
    first_real, first_year = (
        groups["real_local"].transform("first"),
        groups["year"].transform("first"),
    )
    rows["index_first_year_100"] = rows["real_local"] / first_real * 100
    # the same wages deflated by the cost of living at what households pay for the costs
    # they cannot squeeze (derive/cost_of_living.py), in the same price-base year
    cost_by_country = cost_of_living_by_country(long, context)
    cost_index = pd.to_numeric(
        pd.Series(
            [
                cost_by_country.get("CHE" if iso3 == "LIE" else iso3, {}).get(year)
                for iso3, year in zip(rows["iso3"], rows["year"])
            ],
            index=rows.index,
        ),
        errors="coerce",
    )
    cost_index_base = pd.to_numeric(
        pd.Series(
            [
                cost_by_country.get("CHE" if iso3 == "LIE" else iso3, {}).get(base_year)
                for iso3, base_year in zip(rows["iso3"], rows["price_base_year"])
            ],
            index=rows.index,
        ),
        errors="coerce",
    )
    rows["real_local_cost_of_living"] = rows["local"] * cost_index_base / cost_index
    # "first" skips missing values: the first year the cost-of-living index covers
    first_real_cost_of_living = rows.groupby(keys, sort=False)[
        "real_local_cost_of_living"
    ].transform("first")
    rows["index_cost_of_living_first_year_100"] = (
        rows["real_local_cost_of_living"] / first_real_cost_of_living * 100
    )
    last = groups.tail(1).copy()
    span = last["year"] - first_year.loc[last.index]
    last["real_cagr_pct_since_first_year"] = (
        (last["real_local"] / first_real.loc[last.index]) ** (1 / span.where(span > 0)) - 1
    ) * 100
    # 10-year CAGR: latest point vs the last point at least 10 years earlier
    growth_10_years = {}
    for position, row in last.iterrows():
        k = tuple(row[keys])
        history = rows.loc[groups.groups[k]]
        old = history[history["year"] <= row["year"] - 10]
        if not old.empty:
            older = old.iloc[-1]
            growth_10_years[position] = (
                (row["real_local"] / older["real_local"]) ** (1 / (row["year"] - older["year"]))
                - 1
            ) * 100
    last["real_cagr_pct_last_10y"] = pd.Series(growth_10_years)
    rows = rows.join(last[["real_cagr_pct_since_first_year", "real_cagr_pct_last_10y"]])
    out = rows.rename(columns={"unit": "unit_nominal", "value": "nominal"})
    out["country"] = out["iso3"].map(lambda iso3: COUNTRIES.get(iso3, ("", "", iso3))[2])
    columns = [
        "iso3",
        "country",
        "measure",
        "source",
        "age_band",
        "household_type",
        "area_type",
        "unit_nominal",
        "year",
        "nominal",
        "price_base_year",
        "real_local",
        "real_intl_dollars",
        "index_first_year_100",
        "real_local_cost_of_living",
        "index_cost_of_living_first_year_100",
        "estimated",
        "real_cagr_pct_since_first_year",
        "real_cagr_pct_last_10y",
    ]
    return out[columns].reset_index(drop=True)


# ---------- Mobility summary -------------------------------------------------
def derive_mobility(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    out = []
    earnings = long[
        (long["measure"] == "earnings_by_age")
        & (long["statistic"] == "median")
        & ~long["estimated"].fillna(False).astype(bool)
    ]
    # (1) cross-sectional age-earnings profile: each band / earliest band, same year
    for (iso3, source, unit, year), rows in earnings.groupby(["iso3", "source", "unit", "year"]):
        rows = rows[rows["career_stage"].isin(["early", "mid", "late"])]
        if rows["career_stage"].nunique() < 2:
            continue
        early = rows[rows["career_stage"] == "early"]["value"].max()
        for row in rows.itertuples():
            out.append(
                {
                    "iso3": iso3,
                    "metric": "age_profile_vs_youngest",
                    "detail": f"{row.age_band} / youngest band",
                    "year": year,
                    "value": row.value / early if early else None,
                    "source": source,
                    "note": "cross-section: today's older workers vs today's young",
                }
            )
    # (2) pseudo-cohort real growth across SES waves: <30 in wave t -> 30-39 in t+8
    ses = earnings[(earnings["source"] == "Eurostat SES") & (earnings["unit"] == "EUR/month")]
    for iso3, rows in ses.groupby("iso3"):
        for year in sorted(rows["year"].unique()):
            young = rows[(rows["year"] == year) & (rows["age_band"] == "Y_LT30")]
            older = rows[(rows["year"] == year + 8) & (rows["age_band"] == "Y30-39")]
            if young.empty or older.empty:
                continue
            young_pay = context.to_local(young["value"].iloc[0], "EUR", iso3, int(year))
            older_pay = context.to_local(older["value"].iloc[0], "EUR", iso3, int(year) + 8)
            cpi_then, cpi_later = context.cpi(iso3, int(year)), context.cpi(iso3, int(year) + 8)
            if young_pay and older_pay and cpi_then and cpi_later:
                real_growth = (older_pay / cpi_later) / (young_pay / cpi_then)
                out.append(
                    {
                        "iso3": iso3,
                        "metric": "pseudo_cohort_real_growth_8y",
                        "detail": f"median <30 in {year} -> median 30-39 in {year + 8}",
                        "year": int(year) + 8,
                        "value": real_growth,
                        "source": "Eurostat SES + World Bank CPI",
                        "note": "x-fold real growth of a cohort's median; "
                        f"annualised {(real_growth ** (1 / 8) - 1) * 100:.1f}%/yr",
                    }
                )
    # (3) Atlanta Fed: stayer vs switcher premium (annual means)
    wage_growth = long[long["measure"] == "wage_growth_individual"]
    if not wage_growth.empty:
        by_year = wage_growth.groupby(["statistic", "year"])["value"].mean().unstack(0)
        for year, row in by_year.iterrows():
            for column in by_year.columns:
                out.append(
                    {
                        "iso3": "USA",
                        "metric": "wage_growth_same_person",
                        "detail": column,
                        "year": int(year),
                        "value": row[column],
                        "source": "Atlanta Fed WGT",
                        "note": "% per year, median",
                    }
                )
    # (4) EU-SILC: share moving up >= 1 pay decile per year
    table = long[long["measure"] == "income_transitions"]
    table = table[table["category"].astype(str).str.contains("total", case=False, na=False)]
    for (iso3, statistic), rows in table.groupby(["iso3", "statistic"]):
        row = rows.sort_values("year").iloc[-1]
        out.append(
            {
                "iso3": iso3,
                "metric": "pay_decile_transition",
                "detail": statistic,
                "year": int(row["year"]),
                "value": row["value"],
                "source": row["source"],
                "note": "% of employees, year to year",
            }
        )
    return pd.DataFrame(out)


# ---------- Simulation inputs ------------------------------------------------
# Compact tables the simulator/UI read, so it never has to load econ_long.
NORMAL_QUANTILE = {"p10": -1.2816, "p25": -0.6745, "p75": 0.6745, "p90": 1.2816}


EARNINGS_SOURCE_PREFERRED = {"GBR": "ONS ASHE", "USA": "BLS CPS (via FRED)", "CAN": "StatCan LFS"}


def age_span(band: str) -> tuple[float, float] | None:
    """(low, high) working ages covered by an earnings band; None for all-ages totals.
    Open-ended bands are capped at 64; '<30' starts at 20 (full-time workers)."""
    label = str(band).strip()
    if label.upper() == "TOTAL" or label.lower() == "total":
        return None
    if (
        match := re.fullmatch(r"Y(\d{2})-(\d{2})", label)
        or re.fullmatch(r"(\d{2})-(\d{2})", label)
        or re.fullmatch(r"(\d{2}) to (\d{2}) years", label)
    ):
        return float(match.group(1)), float(match.group(2))
    if match := re.fullmatch(r"Y_LT(\d{2})", label):
        return 20.0, float(match.group(1)) - 1
    if (
        match := re.fullmatch(r"Y_GE(\d{2})", label)
        or re.fullmatch(r"(\d{2})\+", label)
        or re.fullmatch(r"(\d{2}) years and over", label)
    ):
        youngest = float(match.group(1))
        return None if youngest <= 16 else (youngest, max(youngest + 4, 64.0))
    return None


def age_midpoint(band: str) -> float | None:
    span = age_span(band)
    return None if span is None else (span[0] + span[1]) / 2


def derive_earnings_profile(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Annual gross full-time earnings by age band and percentile (p10..p90), local
    currency, latest year, one source per country. Missing percentiles are ESTIMATED:
    SES has p10/p90 -> p25/p75 by log-normal interpolation; CPS has p25/p75 only for
    all ages -> that ratio applied to each age median; LFS (Canada) has medians only ->
    US ratios. LIE has no survey -> Swiss profile (estimate)."""
    earnings = context.measure("earnings_by_age")
    earnings = earnings[~earnings["unit"].astype(str).str.startswith("PPS")]
    out = []
    for iso3 in COUNTRIES:
        country_rows = earnings[earnings["iso3"] == iso3]
        preferred = EARNINGS_SOURCE_PREFERRED.get(iso3)
        if preferred:
            country_rows = country_rows[country_rows["source"] == preferred]
        else:
            country_rows = country_rows[
                country_rows["source"].astype(str).str.startswith("Eurostat SES")
            ]
        if country_rows.empty:
            continue
        year = int(country_rows["year"].max())
        full = country_rows
        country_rows = country_rows[country_rows["year"] == year]
        source = country_rows["source"].iloc[0]
        estimated_all = bool(country_rows["estimated"].any())
        if not preferred and country_rows["age_band"].map(age_span).notna().sum() == 0:
            # SES 2022 (and its nowcast) has only the TOTAL for most countries in
            # earn_ses_monthly: take the AGE SHAPE (band / total, per statistic) from the
            # latest wave with >= 4 age bands and apply it to the latest level.
            ses = full[full["source"] == "Eurostat SES"]

            def n_age_bands(wave):
                bands = ses[ses["year"] == wave]["age_band"]
                return bands[bands.map(age_span).notna()].nunique()

            waves = [
                wave
                for wave in sorted(ses["year"].unique(), reverse=True)
                if n_age_bands(wave) >= 4
            ]
            if waves:
                wave = int(waves[0])
                wave_rows = ses[ses["year"] == wave]
                wave_total = wave_rows[wave_rows["age_band"] == "TOTAL"].set_index(
                    ["statistic", "unit"]
                )["value"]
                year_total = country_rows[country_rows["age_band"] == "TOTAL"].set_index(
                    ["statistic", "unit"]
                )["value"]
                rows = []
                for row in wave_rows[wave_rows["age_band"] != "TOTAL"].itertuples():
                    k = (row.statistic, row.unit)
                    if k in wave_total.index and k in year_total.index and wave_total[k]:
                        rows.append(
                            {
                                **{
                                    column: getattr(row, column)
                                    for column in country_rows.columns
                                    if hasattr(row, column)
                                },
                                "value": row.value / wave_total[k] * year_total[k],
                                "year": year,
                                "estimated": True,
                            }
                        )
                if rows:
                    country_rows = pd.concat([country_rows, pd.DataFrame(rows)], ignore_index=True)
                    source = f"{source}; age shape from SES {wave}"
                    estimated_all = True
        for band, band_rows in country_rows.groupby("age_band"):
            by_statistic = {row.statistic: row for row in band_rows.itertuples()}
            if "median" not in by_statistic:
                continue
            unit = str(by_statistic["median"].unit)
            currency, per = unit.split("/")
            to_local_annual = lambda value: context.to_local(
                value * PER_YEAR[per], unit, iso3, year
            )  # noqa: E731
            median = to_local_annual(by_statistic["median"].value)
            if median is None:
                continue
            by_percentile = {"median": (median, estimated_all, "")}
            for percentile in ("p10", "p25", "p75", "p90"):
                if percentile in by_statistic:
                    by_percentile[percentile] = (
                        to_local_annual(by_statistic[percentile].value),
                        estimated_all,
                        "",
                    )
            if "p25" not in by_percentile and "p10" in by_percentile:
                sigma = (math.log(median) - math.log(by_percentile["p10"][0])) / -NORMAL_QUANTILE[
                    "p10"
                ]
                by_percentile["p25"] = (
                    median * math.exp(NORMAL_QUANTILE["p25"] * sigma),
                    True,
                    "log-normal interpolation from p10/median",
                )
            if "p75" not in by_percentile and "p90" in by_percentile:
                sigma = (math.log(by_percentile["p90"][0]) - math.log(median)) / NORMAL_QUANTILE[
                    "p90"
                ]
                by_percentile["p75"] = (
                    median * math.exp(NORMAL_QUANTILE["p75"] * sigma),
                    True,
                    "log-normal interpolation from median/p90",
                )
            bonus_factor = _ses_bonus_factor(context, iso3) if not preferred else {}
            for percentile, (value, estimated, how) in by_percentile.items():
                if percentile in bonus_factor or "median" in bonus_factor:
                    k = bonus_factor.get(percentile, bonus_factor.get("median"))
                    value = value * k[0]
                    how = (
                        how + "; " if how else f"{per}ly x {PER_YEAR[per]}; "
                    ) + f"x {k[0]:.3f} annual/(Oct monthly x 12) bonus factor, SES {k[1]}"
                span = age_span(band)
                out.append(
                    {
                        "iso3": iso3,
                        "age_band": band,
                        "age_mid": age_midpoint(band),
                        "age_width": None if span is None else span[1] - span[0],
                        "statistic": percentile,
                        "annual_gross_local": value,
                        "currency": LOCAL_CURRENCY.get(iso3, "EUR"),
                        "year": year,
                        "source": source,
                        "estimated": estimated,
                        "method": how
                        or f"{per}ly x {PER_YEAR[per]}"
                        + (" (SES nowcast)" if estimated_all else ""),
                        "quality": "C" if estimated and how else ("B" if estimated else "A"),
                    }
                )
    df = pd.DataFrame(out)
    if df.empty:
        return df
    # fill p25/p75 where only medians exist, using an all-ages ratio
    ratio_source = {}
    for iso3, country_rows in df.groupby("iso3"):
        totals = country_rows[country_rows["age_mid"].isna()].set_index("statistic")[
            "annual_gross_local"
        ]
        if {"p25", "median", "p75"} <= set(totals.index):
            ratio_source[iso3] = (
                totals["p25"] / totals["median"],
                totals["p75"] / totals["median"],
            )
    extra = []
    for iso3, country_rows in df.groupby("iso3"):
        row = ratio_source.get(iso3) or ratio_source.get("USA")
        if row is None:
            continue
        donor = iso3 if iso3 in ratio_source else "USA"
        for band, band_rows in country_rows.groupby("age_band"):
            have = set(band_rows["statistic"])
            median = band_rows[band_rows["statistic"] == "median"].iloc[0]
            for percentile, k in (("p25", 0), ("p75", 1)):
                if percentile not in have:
                    extra.append(
                        {
                            **median.to_dict(),
                            "statistic": percentile,
                            "annual_gross_local": median["annual_gross_local"] * row[k],
                            "estimated": True,
                            "quality": "C",
                            "method": f"ESTIMATE: age median x all-ages {percentile}/median "
                            f"ratio of {donor} ({row[k]:.2f})",
                        }
                    )
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    if "LIE" not in set(df["iso3"]) and "CHE" in set(df["iso3"]):
        liechtenstein = df[df["iso3"] == "CHE"].copy()
        liechtenstein["iso3"], liechtenstein["estimated"], liechtenstein["quality"] = (
            "LIE",
            True,
            "C",
        )
        liechtenstein["method"] = "ESTIMATE: Swiss earnings profile used for Liechtenstein"
        liechtenstein["currency"] = "CHF"
        df = pd.concat([df, liechtenstein], ignore_index=True)
    df["country"] = df["iso3"].map(lambda iso3: COUNTRIES[iso3][2])
    return df


def _ses_bonus_factor(context: DeriveContext, iso3: str) -> dict[str, tuple[float, int]]:
    """statistic -> (annual / (monthly x 12), wave) for all ages, latest common wave."""
    annual = context.measure_for("earnings_annual_ses", iso3)
    monthly_by_age = context.measure_for("earnings_by_age", iso3)
    monthly_by_age = monthly_by_age[
        (monthly_by_age["source"] == "Eurostat SES")
        & (monthly_by_age["unit"] == "EUR/month")
        & (monthly_by_age["age_band"] == "TOTAL")
    ]
    annual = annual[annual["age_band"] == "TOTAL"]
    out = {}
    for statistic in ("median", "p10", "p90"):
        annual_by_year = {
            int(row.year): row.value
            for row in annual[annual["statistic"] == statistic].itertuples()
        }
        monthly_by_year = {
            int(row.year): row.value
            for row in monthly_by_age[monthly_by_age["statistic"] == statistic].itertuples()
        }
        common = sorted(set(annual_by_year) & set(monthly_by_year))
        if common:
            wave = common[-1]
            k = annual_by_year[wave] / (monthly_by_year[wave] * 12)
            if 0.9 < k < 1.6:  # guard against unit / coverage mismatches
                out[statistic] = (k, wave)
    if "median" in out:  # interpolated percentiles use the neighbouring factor
        out.setdefault(
            "p25", ((out["median"][0] + out.get("p10", out["median"])[0]) / 2, out["median"][1])
        )
        out.setdefault(
            "p75", ((out["median"][0] + out.get("p90", out["median"])[0]) / 2, out["median"][1])
        )
    return out


PAY_BANDS = ["25-34", "35-44", "45-54", "55-64"]


PAY_LEVELS = [
    "below_upper_secondary",
    "upper_secondary",
    "short_tertiary",
    "bachelor",
    "master_plus",
]


def derive_education_pay(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Full-time earnings by education relative to all education levels, by age band:
    OECD EAG relative earnings (upper secondary = 100), averaged over the latest 3 years,
    divided by their employment-weighted mean (attainment share x employment rate)."""
    labour = _LabourLookup(long)
    rows = []
    for iso3 in COUNTRIES:
        for band in PAY_BANDS:
            relative_pay, weights = {}, {}
            for e in PAY_LEVELS + ["tertiary"]:
                years = labour.years(
                    iso3, "DF_LSO_EARN_REL_UPPER", "index_upper_secondary_100", band, e
                )
                if not years:
                    continue
                values = [
                    labour.get(
                        iso3, "DF_LSO_EARN_REL_UPPER", "index_upper_secondary_100", band, e, y
                    )[0]
                    for y in years[-3:]
                ]
                relative_pay[e] = (sum(values) / len(values), years[-1])
                share = labour.get(iso3, "DF_LSO_NEAC_DISTR_EA", "share", band, e)[0]
                employment = labour.get(iso3, "DF_LSO_NEAC_EMP", "rate", band, e)[0]
                if share is not None and employment is not None:
                    weights[e] = share * employment / 100
            for e in ("short_tertiary", "bachelor", "master_plus"):
                if e not in relative_pay and "tertiary" in relative_pay:
                    relative_pay[e] = relative_pay["tertiary"]
            levels = [e for e in PAY_LEVELS if e in relative_pay and e in weights]
            if len(levels) < 3 or sum(weights[e] for e in levels) <= 0:
                continue
            mean = sum(relative_pay[e][0] * weights[e] for e in levels) / sum(
                weights[e] for e in levels
            )
            for e, (value, y) in relative_pay.items():
                rows.append(
                    {
                        "iso3": iso3,
                        "education": e,
                        "age_band": band,
                        "factor": round(value / mean, 3),
                        "year": y,
                        "source": "OECD Education at a Glance (relative earnings, "
                        "full-time full-year)",
                        "estimated": False,
                        "method": "3-year average / employment-weighted mean of all levels",
                    }
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    eu = df[df["iso3"].isin([iso3 for iso3 in EUROPE if iso3 != "GBR"])]
    eu_median = eu.groupby(["education", "age_band"], as_index=False)["factor"].median()
    extra = []
    for iso3 in COUNTRIES:
        if iso3 in set(df["iso3"]):
            continue
        base = df[df["iso3"] == "CHE"] if iso3 == "LIE" else eu_median
        note = (
            "proxy: Switzerland"
            if iso3 == "LIE"
            else "ESTIMATE: median of European countries (no OECD data)"
        )
        for row in base.itertuples(index=False):
            extra.append(
                {
                    "iso3": iso3,
                    "education": row.education,
                    "age_band": row.age_band,
                    "factor": row.factor,
                    "year": getattr(row, "year", None),
                    "source": "OECD Education at a Glance",
                    "estimated": True,
                    "method": note,
                }
            )
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


def derive_us_career(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """us_career.csv: one row per number - kind (share / earn / trans / growth / cpi),
    window (current = last 12 months, prior = the 12 before), age band, education,
    situation (and the situation a year later, for moves), pay quantile."""
    career_rows = long[long["measure"] == "us_career"].dropna(subset=["value"])
    rows = []
    for row in career_rows.itertuples(index=False):
        statistic = str(row.statistic)
        window = "current"
        if statistic.startswith("prior:"):
            window, statistic = "prior", statistic[6:]
        name, _, st = statistic.partition("|")
        kind, quantile, state_from, state_to = name, None, st or None, None
        if name.startswith("earn_q"):
            kind, quantile = "earn", int(name[6:])
        elif name == "trans":
            state_from, state_to = st.split(">")
        elif name == "pay_growth_median":
            kind = "growth"
        elif name == "cpi_yoy":
            kind = "cpi"
        elif name == "agg_wage_yoy":
            kind = "agg_growth"
        match = re.search(r"n=(\d+); (\S+)\.\.(\S+)", str(row.method))
        rows.append(
            {
                "kind": kind,
                "window": window,
                "age_band": row.age_band,
                "education": row.category,
                "state": state_from,
                "to_state": state_to,
                "q": quantile,
                "value": float(row.value),
                "n": int(match.group(1)) if match else None,
                "from": match.group(2) if match else None,
                "to": match.group(3) if match else None,
            }
        )
    return pd.DataFrame(rows)
