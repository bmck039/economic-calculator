"""Derived macro tables: FX/PPP, context series, rates, markets, US states."""

from __future__ import annotations

import statistics
from datetime import datetime

import pandas as pd

from econdata.config import COUNTRIES, EURO_AREA
from econdata.derive.context import DeriveContext
from econdata.derive.labour import job_market_tightness


def derive_fx_ppp(context: DeriveContext) -> pd.DataFrame:
    rows = []
    keys = sorted({k for t in context._world_bank.values() for k in t})
    for iso3, y in keys:
        if iso3 not in COUNTRIES and iso3 != "EMU":
            continue
        rows.append(
            {
                "iso3": iso3,
                "year": y,
                "lcu_per_usd": context._world_bank["exchange_rate"].get((iso3, y)),
                "lcu_per_intl_dollar": context._world_bank["ppp_private_consumption"].get(
                    (iso3, y)
                ),
                "price_level_ratio": context._world_bank["price_level_ratio"].get((iso3, y)),
                "cpi_index": context._world_bank["cpi_index"].get((iso3, y)),
                "source": "World Bank WDI (PA.NUS.FCRF, PA.NUS.PRVT.PP, FP.CPI.TOTL)",
            }
        )
    return pd.DataFrame(rows)


CONTEXT = [  # (indicator, measure, statistic regex, age_band regex or None)
    ("unemployment_rate", "unemployment_rate", "rate", r"^(Y15-74|Y_GE15)$"),
    ("youth_unemployment_rate", "unemployment_rate", "rate", r"^(Y15-24|Y15T24)$"),
    ("job_vacancy_rate", "job_vacancy_rate", "rate", None),
    ("saving_rate_net", "saving_rate_net", "rate", None),
    ("saving_rate_gross", "saving_rate_gross", "rate", None),
    ("world_uncertainty_index", "uncertainty", "^wui", None),
    ("political_stability", "uncertainty", "political_stability", None),
    ("house_price_index", "housing", "house_price_index", None),
    ("life_evaluation", "wellbeing", "^life_evaluation$", None),
    ("poverty_cost_of_living", "wellbeing", "^poverty_cost_of_living$", None),
    ("depression", "wellbeing", "^depression$", None),
    ("addiction_deaths", "wellbeing", "^addiction_deaths$", None),
    ("suicide_rate", "wellbeing", "^suicide_rate$", None),
    ("gross_debt", "public_finance", "^gross_debt$", None),
    ("net_debt", "public_finance", "^net_debt$", None),
]


# Nominal GDP growth averaged over this many years, centred on the year (IMF projections
# for the years ahead), when asking what deficit would hold debt steady: one year's growth
# swings with recessions and inflation spikes, and a debt ratio follows growth over years.
# Centred rather than trailing, as debt sustainability analyses look ahead: a trailing
# average would carry the 2021-2022 inflation boom, which eroded debt once, into later years.
GROWTH_TREND_YEARS = 5


DEBT_BURDEN_SOURCE = "IMF Fiscal Monitor; growth: IMF World Economic Outlook"


def public_debt_burden(context: DeriveContext) -> pd.DataFrame:
    """How heavy government debt is, beyond its size, for the context charts (% per year):

    * interest_share_of_revenue: net interest paid (primary balance less overall balance)
      as % of government revenue: how much of each unit of tax goes to carrying the debt.
    * fiscal_gap: the deficit less the deficit that would hold debt steady relative to
      GDP, in % of GDP. Debt grows with the deficit and GDP with nominal growth g, so the
      ratio d stays put when the deficit is d x g / (1 + g) (the debt-stabilising balance,
      as in IMF debt sustainability analyses). Positive: debt is on course to keep rising
      faster than the economy unless taxes rise or spending falls by that much a year.
      Debt is net of the government's financial assets (gross where net is not reported),
      matching net interest; g is the average over the GROWTH_TREND_YEARS years centred on
      the year (IMF projections included).

    IMF projection years are flagged estimated."""
    rows = context.measure("public_finance").dropna(subset=["year", "value"])
    if rows.empty:
        return pd.DataFrame()
    out = []
    for iso3, country_rows in rows.groupby("iso3"):
        by_statistic = {
            statistic: statistic_rows.set_index(statistic_rows["year"].astype(int))
            for statistic, statistic_rows in country_rows.groupby("statistic")
        }

        def series(statistic: str) -> pd.Series:
            frame = by_statistic.get(statistic)
            return frame["value"].astype(float) if frame is not None else pd.Series(dtype=float)

        def projected(statistic: str) -> pd.Series:
            frame = by_statistic.get(statistic)
            return frame["estimated"].astype(bool) if frame is not None else pd.Series(dtype=bool)

        primary, overall, revenue = (
            series("primary_balance"),
            series("overall_balance"),
            series("revenue"),
        )
        debt_statistic = "net_debt" if not series("net_debt").empty else "gross_debt"
        debt = series(debt_statistic)
        nominal_growth = (1 + series("real_gdp_growth") / 100) * (
            1 + series("inflation") / 100
        ) - 1
        growth_trend = (
            nominal_growth.sort_index()
            .rolling(GROWTH_TREND_YEARS, min_periods=GROWTH_TREND_YEARS - 2, center=True)
            .mean()
        )
        interest = primary - overall
        for year in interest.dropna().index:
            is_projection = bool(
                projected("primary_balance").get(year, False)
                or projected("overall_balance").get(year, False)
            )
            if year in revenue.index and revenue[year] > 0:
                out.append(
                    {
                        "iso3": iso3,
                        "year": year,
                        "indicator": "interest_share_of_revenue",
                        "value": 100 * interest[year] / revenue[year],
                        "unit": "% of revenue",
                        "estimated": is_projection,
                    }
                )
            growth = growth_trend.get(year)
            if year - 1 in debt.index and growth is not None and growth == growth:
                stabilising_deficit = debt[year - 1] * growth / (1 + growth)
                out.append(
                    {
                        "iso3": iso3,
                        "year": year,
                        "indicator": "fiscal_gap",
                        "value": -overall[year] - stabilising_deficit,
                        "unit": "% of GDP",
                        # growth around the year includes the years ahead: projections
                        "estimated": is_projection
                        or bool(projected("real_gdp_growth").get(year + 2, False)),
                    }
                )
    return pd.DataFrame(out).assign(source=DEBT_BURDEN_SOURCE, n=1)


def derive_context(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Small annual panel for the UI context charts."""
    parts = []
    for indicator, measure, statistic, age in CONTEXT:
        rows = context.measure(measure)
        rows = rows[rows["statistic"].astype(str).str.contains(statistic, regex=True)]
        if age:
            rows = rows[rows["age_band"].astype(str).str.contains(age, regex=True)]
        if rows.empty:
            continue
        yearly = rows.groupby(["iso3", "year"], as_index=False).agg(
            value=("value", "mean"),
            unit=("unit", "first"),
            source=("source", "first"),
            estimated=("estimated", "any"),
            n=("value", "size"),
        )
        parts.append(yearly.assign(indicator=indicator))
    cpi = pd.DataFrame(
        [
            {"iso3": iso3, "year": year, "value": index}
            for (iso3, year), index in context._world_bank["cpi_index"].items()
        ],
        columns=["iso3", "year", "value"],  # empty when the World Bank was unreachable
    ).sort_values(["iso3", "year"])
    if not cpi.empty:
        cpi["value"] = cpi.groupby("iso3")["value"].pct_change() * 100
        parts.append(
            cpi.dropna().assign(
                indicator="inflation_cpi",
                unit="% y/y",
                source="World Bank WDI",
                estimated=False,
                n=1,
            )
        )
    parts.append(public_debt_burden(context))
    parts.append(job_market_tightness(context))
    df = pd.concat(parts, ignore_index=True)
    return df[df["iso3"].isin(COUNTRIES)]


# central-bank inflation targets (statutory; the mid-point where a range is set). Denmark
# pegs to the euro; Switzerland's "price stability" is 0-2%.
INFLATION_TARGET = {
    "USA": 2.0,
    "GBR": 2.0,
    "CAN": 2.0,
    "CHE": 1.0,
    "LIE": 1.0,
    "NOR": 2.0,
    "SWE": 2.0,
    "DNK": 2.0,
    "ISL": 2.5,
    "CZE": 2.0,
    "POL": 2.5,
    "HUN": 3.0,
    "ROU": 2.5,
    **{iso3: 2.0 for iso3 in EURO_AREA},
}


TERM_PREMIUM = 0.5  # 10-year yield over the expected average short rate (pp); recent


#                      ACM / Kim-Wright estimates for US Treasuries are ~0.3-0.8


def derive_rates(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Forward-looking interest rates per country. The 10-year government yield, less a
    term premium, is the average short rate markets expect over the next decade; a fixed
    mortgage period resets to today's mortgage rate moved by that expected change in
    short rates, instead of to the historical average. (The usual mortgage spread over
    the 10-year yield is kept for reference.)"""
    interest_rates = long[(long["measure"] == "interest_rate")].dropna(subset=["year", "value"])
    preference = {
        "mortgage_rate_new_loans": 0,
        "mortgage_rate_10y_fixed_median": 1,
        "mortgage_rate_2y_fixed_75ltv": 1,
        "mortgage_rate_30y_fixed": 1,
    }
    mortgage_rows = long[long["statistic"].isin(preference)].dropna(subset=["year", "value"])
    last_full = datetime.now().year - 1
    rows = []
    for iso3 in COUNTRIES:
        source_iso3 = "CHE" if iso3 == "LIE" else iso3
        row = {"iso3": iso3, "inflation_target": INFLATION_TARGET.get(iso3, 2.0)}
        rates = interest_rates[interest_rates["iso3"] == source_iso3]
        for statistic, column in (
            ("govt_bond_10y", "y10"),
            ("interbank_3m", "short_rate"),
            ("deposit_overnight", "deposit_overnight"),
            ("deposit_term", "deposit_term"),
        ):
            series = rates[rates["statistic"] == statistic].sort_values("period")
            if series.empty:
                continue
            last = pd.Period(str(series["period"].iloc[-1])[:7], "M")
            if (pd.Period(datetime.now(), "M") - last).n > 18:
                continue  # discontinued (e.g. Iceland in the OECD table): not current
            tail = series.tail(3)  # last 3 months: smooths one-off moves
            row[column] = round(float(tail["value"].mean()), 3)
            row[f"{column}_period"] = str(tail["period"].iloc[-1])
            row[f"{column}_source"] = str(series["source"].iloc[-1])
        yield_10_year = (
            rates[rates["statistic"] == "govt_bond_10y"].groupby("year")["value"].mean()
        )
        country_mortgage = mortgage_rows[mortgage_rows["iso3"] == source_iso3]
        if not country_mortgage.empty and not yield_10_year.empty:
            country_mortgage = country_mortgage[
                country_mortgage["statistic"].map(preference)
                == country_mortgage["statistic"].map(preference).min()
            ]
            my = country_mortgage.groupby("year")["value"].mean()
            both = pd.concat([my.rename("m"), yield_10_year.rename("y")], axis=1).dropna()
            # last 10 years: spreads moved a lot as e.g. Bulgaria and the Baltics converged
            both = both[(both.index >= last_full - 9) & (both.index <= last_full)]
            if len(both) >= 5:
                row["mortgage_spread"] = round(float((both["m"] - both["y"]).median()), 3)
                row["spread_years"] = f"{int(both.index.min())}-{int(both.index.max())}"
                row["mortgage_series"] = str(country_mortgage["statistic"].iloc[0])
        if not country_mortgage.empty:
            preferred_mortgage = country_mortgage[
                country_mortgage["statistic"].map(preference)
                == country_mortgage["statistic"].map(preference).min()
            ]
            per = preferred_mortgage.sort_values("period")
            row["mortgage_rate_now"] = round(float(per.tail(3)["value"].mean()), 3)
            row["mortgage_rate_now_period"] = str(per["period"].iloc[-1])
        if "y10" in row and "short_rate" in row and "mortgage_rate_now" in row:
            # expectations hypothesis: 10-year yield - term premium = the average short
            # rate markets expect over the next decade; mortgage rates move with it
            expected_short_rate = row["y10"] - TERM_PREMIUM
            row["expected_short_rate"] = round(expected_short_rate, 3)
            row["mortgage_rate_future"] = round(
                max(row["mortgage_rate_now"] + expected_short_rate - row["short_rate"], 0.5), 2
            )
        rows.append(row)
    # deposit rates where no central source publishes them: the 3-month rate times the
    # median pass-through (deposit rate / 3-month rate) of the euro area and the US
    for column in ("deposit_overnight", "deposit_term"):
        ratios = [
            row[column] / row["short_rate"]
            for row in rows
            if column in row and row.get("short_rate", 0) > 0.5
        ]
        if not ratios:
            continue
        k = float(statistics.median(ratios))
        for row in rows:
            if column not in row and "short_rate" in row:
                row[column] = round(max(row["short_rate"] * k, 0.0), 3)
                row[f"{column}_period"] = row["short_rate_period"]
                row[f"{column}_source"] = (
                    f"estimate: 3-month rate x {k:.2f}, the median pass-"
                    f"through in the {len(ratios)} countries with ECB/FDIC "
                    "household deposit rates"
                )
                row[f"{column}_estimated"] = True
    return pd.DataFrame(rows)


def derive_market_index(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Yearly home-price and rent indices per country (current year = months so far), used
    to move curated price/rent levels from their survey year to the latest data."""
    housing = long[long["measure"] == "housing"].dropna(subset=["year", "value"])
    rows = []
    for statistic, index in (
        ("house_price_index", "home_price"),
        ("rent_index", "rent"),
        ("median_existing_single_family_price", "home_price"),
    ):
        statistic_rows = housing[housing["statistic"] == statistic]
        for (iso3, year), year_rows in statistic_rows.groupby(["iso3", "year"]):
            chosen = (
                year_rows[year_rows["frequency"].isin(["M", "Q"])]
                if year_rows["frequency"].isin(["M", "Q"]).any()
                else year_rows
            )
            rows.append(
                {
                    "iso3": iso3,
                    "index": index,
                    "year": int(year),
                    "value": float(chosen["value"].mean()),
                    "n": int(len(chosen)),
                    "source": str(year_rows["source"].iloc[0]),
                    "estimated": bool(year_rows["estimated"].any())
                    or (year_rows["frequency"].iloc[0] == "M" and len(chosen) < 12),
                }
            )
    # fuel: HICP fuels and lubricants (CP0722) in Europe, EIA gasoline price (US)
    prices = long[
        (long["measure"] == "price_level")
        & (long["statistic"] == "hicp_index")
        & (long["category"].astype(str) == "CP0722")
    ].dropna(subset=["year", "value"])
    for (iso3, year), year_rows in prices.groupby(["iso3", "year"]):
        rows.append(
            {
                "iso3": iso3,
                "index": "fuel",
                "year": int(year),
                "value": float(year_rows["value"].mean()),
                "n": int(len(year_rows)),
                "source": "Eurostat HICP (fuels, CP0722)",
                "estimated": False,
            }
        )
    gas = long[(long["statistic"] == "gasoline_price")].dropna(subset=["year", "value"])
    for (iso3, year), year_rows in gas.groupby(["iso3", "year"]):
        rows.append(
            {
                "iso3": iso3,
                "index": "fuel",
                "year": int(year),
                "value": float(year_rows["value"].mean()),
                "n": int(len(year_rows)),
                "source": str(year_rows["source"].iloc[0]) + " (gasoline)",
                "estimated": len(year_rows) < 50,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # one source per country and index: the most recent one (Eurostat stops for the UK in
    # 2019), Eurostat on a tie
    last = df.groupby(["iso3", "index", "source"])["year"].transform("max")
    count = df.groupby(["iso3", "index", "source"])["year"].transform("count")
    # newest first, then Eurostat, then the longest series (US: BIS index over NAR medians)
    df["rank"] = (
        -last * 10_000 + df["source"].map(lambda x: 0 if "Eurostat" in x else 5_000) - count
    )
    best = df.groupby(["iso3", "index"])["rank"].transform("min")
    return df[df["rank"] == best].drop(columns="rank").sort_values(["iso3", "index", "year"])


def derive_us_states(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    rows = long[long["measure"] == "us_state"].dropna(subset=["value"])
    if rows.empty:
        return pd.DataFrame()
    t = rows.pivot_table(index="category", columns="statistic", values="value", aggfunc="last")
    latest_years = rows.groupby("statistic")["year"].max()
    t["acs_year"] = int(latest_years.drop("rpp", errors="ignore").max())
    if "rpp" in latest_years:
        t["rpp_year"] = int(latest_years["rpp"])
    return t.reset_index().rename(columns={"category": "name"})


def derive_mortgage_longrun(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Average new-loan mortgage rate over the last 20 complete years (the rate a fixed
    period resets to), from the same series as the current-rate defaults."""
    preference = {
        "mortgage_rate_new_loans": 0,
        "mortgage_rate_10y_fixed_median": 1,
        "mortgage_rate_2y_fixed_75ltv": 1,
        "mortgage_rate_30y_fixed": 1,
    }
    rates = long[long["statistic"].isin(preference)].dropna(subset=["year", "value"])
    last = datetime.now().year - 1
    rates = rates[rates["year"].between(last - 19, last)]
    rows = []
    for iso3, country_rows in rates.groupby("iso3"):
        country_rows = country_rows[
            country_rows["statistic"].map(preference)
            == country_rows["statistic"].map(preference).min()
        ]
        y = country_rows.groupby("year")["value"].mean()
        rows.append(
            {
                "iso3": iso3,
                "rate_longrun": round(float(y.mean()), 2),
                "years": int(len(y)),
                "from": int(y.index.min()),
                "to": int(y.index.max()),
                "source": str(country_rows["source"].iloc[0]),
                "series": str(country_rows["statistic"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)
