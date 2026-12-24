"""Derived history tables for the backtests (US, Europe, HFCS, part-time)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from econdata.config import EUROPE, LOCAL_CURRENCY
from econdata.derive.budget import hicp_budget_codes
from econdata.derive.context import DeriveContext
from econdata.sources.cohorts import HFCS_MONEY, HFCS_TABLES

log = logging.getLogger("econ")


def derive_part_time(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """part_time.csv: part-time share of employment by age band and education, latest
    year (Eurostat LFS)."""
    rows = long[long["measure"] == "part_time_share"].dropna(subset=["value", "year"])
    rows = rows.sort_values("year").groupby(["iso3", "age_band", "category"]).tail(1)
    return pd.DataFrame(
        {
            "iso3": rows["iso3"],
            "age_band": rows["age_band"],
            "education": rows["category"],
            "year": rows["year"].astype(int),
            "value": rows["value"],
            "source": rows["source"],
        }
    ).reset_index(drop=True)


def splice(recent: pd.Series, older: pd.Series) -> pd.Series:
    """An index carried back before its first year by an older index's changes."""
    recent, older = recent.dropna(), older.dropna()
    if recent.empty:
        return older
    first = int(recent.index.min())
    if first not in older.index or not older[first] > 0:
        return recent
    earlier = older[older.index < first] * recent[first] / older[first]
    return pd.concat([earlier, recent]).sort_index()


def prepend(recent: pd.Series, older: pd.Series) -> pd.Series:
    """A rate carried back before its first year by an older series' values."""
    recent, older = recent.dropna(), older.dropna()
    if recent.empty:
        return older
    return pd.concat([older[older.index < recent.index.min()], recent]).sort_index()


def macrohistory_series(long: pd.DataFrame, iso3: str) -> dict[str, pd.Series]:
    """The Macrohistory Database's series for one country (statistic -> by year)."""
    rows = long[(long["measure"] == "macrohistory") & (long["iso3"] == iso3)].dropna(
        subset=["value", "year"]
    )
    return {
        statistic: group.set_index(group["year"].astype(int))["value"].astype(float)
        for statistic, group in rows.groupby("statistic")
    }


US_SPLICES = (  # series <- the older series that carries it back
    ("wage", "wage_manufacturing", "AHEMAN (manufacturing production workers)"),
    ("hpi", "hpi_fhfa", "FHFA all-transactions index"),
    ("rent", "rent_unadjusted", "CPI rent, not seasonally adjusted"),
    ("cpi:rent", "rent_unadjusted", "CPI rent, not seasonally adjusted"),
)
US_TAX_RATES = (  # how heavily pay was taxed: % (average over all households)
    (
        "income_tax_rate",
        "federal_personal_taxes",
        "personal_income",
        "BEA via FRED: federal personal current taxes / personal income",
    ),
    (
        "payroll_tax_rate",
        "social_insurance",
        "wages_and_salaries",
        "BEA via FRED: contributions for government social insurance / wages and salaries",
    ),
)
MORTGAGE_SPREAD_YEARS = (1972, 1990)  # years whose mortgage-over-10-year spread carries
#                                       the mortgage rate back before 1971


def derive_us_history(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """us_history.csv: what US prices, rates, returns and wages did, year by year - each
    series carried back with older ones where it starts late (FRED's older series, then
    the Macrohistory Database), so backtests can start in the 1960s."""
    rows = long[long["measure"] == "history"].dropna(subset=["value", "year"])
    series = {
        statistic: group.set_index(group["year"].astype(int))["value"].astype(float)
        for statistic, group in rows.groupby("statistic")
    }
    sources = {
        statistic: str(group["series"].iloc[0]) for statistic, group in rows.groupby("statistic")
    }
    older = macrohistory_series(long, "USA")
    for name, helper, label in US_SPLICES:
        if name in series and helper in series:
            series[name] = splice(series[name], series[helper])
            sources[name] += f"; earlier: {label}"
    for name, statistic, function in (
        ("hpi", "hpi", splice),
        ("cpi", "cpi", splice),
        ("y10", "y10", prepend),
        ("unemployment", "unemployment", prepend),
    ):
        if name in series and statistic in older:
            series[name] = function(series[name], older[statistic])
            sources[name] += "; earlier: Macrohistory Database"
    if "mortgage30" in series and "y10" in series:
        mortgage_rates, yield_10_year = series["mortgage30"], series["y10"]
        both = [
            year
            for year in range(MORTGAGE_SPREAD_YEARS[0], MORTGAGE_SPREAD_YEARS[1] + 1)
            if year in mortgage_rates.index and year in yield_10_year.index
        ]
        if both:
            spread = float(np.mean([mortgage_rates[y] - yield_10_year[y] for y in both]))
            series["mortgage30"] = prepend(mortgage_rates, yield_10_year + spread)
            sources["mortgage30"] += f"; earlier: 10-year yield + {spread:.2f} pp"
    for name, numerator, denominator, label in US_TAX_RATES:
        if numerator in series and denominator in series:
            series[name] = (100 * series[numerator] / series[denominator]).dropna()
            sources[name] = label
    helpers = {helper for _, helper, _ in US_SPLICES} | {
        part for _, numerator, denominator, _ in US_TAX_RATES for part in (numerator, denominator)
    }
    table = [
        pd.DataFrame(
            {
                "series": name,
                "year": values.index,
                "value": values.to_numpy(),
                "source": sources[name],
            }
        )
        for name, values in series.items()
        if name not in helpers
    ]
    return (
        pd.concat(table, ignore_index=True)
        .dropna(subset=["value"])
        .sort_values(["series", "year"])
        .reset_index(drop=True)
    )


def _yearly(monthly: pd.DataFrame, min_months: int = 10) -> pd.Series:
    """Rows with a period -> calendar-year means (monthly rows: years with enough months)."""
    monthly = monthly.dropna(subset=["value", "year"])
    if monthly.empty:
        return pd.Series(dtype=float)
    if (monthly["period"].str.len() > 4).any():
        n = monthly.groupby("year")["value"].size()
        annual = monthly.groupby("year")["value"].mean()
        return annual[n >= min_months].astype(float)
    return monthly.groupby("year")["value"].mean().astype(float)


def derive_eu_history(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """eu_history.csv: what each European country's prices, wages, home prices, rents,
    rates, returns and unemployment did, year by year (for backtests against the HFCS):
    HICP (all items and each budget line's index), OECD average wages (current prices;
    else Eurostat full-time-adjusted salaries), Eurostat house prices (else BIS), HICP
    actual rentals, ECB rates on new mortgages, 10-year government bond yields, 3-month
    interbank rates, ECB household term-deposit rates, Eurostat unemployment, and the
    European stock market (Kenneth French) in the country's currency (World Bank rates)."""
    complete = long.dropna(subset=["value", "year"])
    equity = complete[
        (complete["measure"] == "history_eu") & (complete["statistic"] == "equity_return_usd")
    ]
    equity = equity.set_index("year")["value"].astype(float)
    codes = hicp_budget_codes()
    rows = []
    for iso3 in EUROPE:
        country_rows = complete[complete["iso3"] == iso3]
        if country_rows.empty:
            continue
        out: dict[str, tuple[pd.Series, str]] = {}
        hicp_rows = country_rows[
            (country_rows["measure"] == "price_level")
            & (country_rows["statistic"] == "hicp_index")
        ]
        hicp_by_category = hicp_rows.pivot_table(index="year", columns="category", values="value")
        if "CP00" in hicp_by_category:
            out["cpi"] = (hicp_by_category["CP00"].dropna(), "Eurostat HICP CP00")
            for k, coicop in codes.items():
                if coicop in hicp_by_category:
                    out[f"cpi:{k}"] = (
                        hicp_by_category[coicop].dropna(),
                        f"Eurostat HICP {coicop}",
                    )
            if "CP041" in hicp_by_category:
                out["rent"] = (hicp_by_category["CP041"].dropna(), "Eurostat HICP CP041")
        wages = country_rows[
            (country_rows["measure"] == "avg_wage") & (country_rows["statistic"] == "mean")
        ]
        wages_oecd = wages[
            wages["unit"].astype(str).str.endswith("|V")
            & ~wages["unit"].astype(str).str.startswith("USD")
        ]
        wages_eurostat = wages[wages["series"] == "nama_10_fte"]
        wages_eurostat = (
            wages_eurostat[wages_eurostat["unit"] == "NAC/year"]
            if (wages_eurostat["unit"] == "NAC/year").any()
            else wages_eurostat
        )
        for wage_rows, source in (
            (wages_oecd, "OECD average wages (current prices)"),
            (wages_eurostat, "Eurostat nama_10_fte"),
        ):
            if len(wage_rows) >= 5:
                out["wage"] = (_yearly(wage_rows), source)
                break
        house_prices = country_rows[
            (country_rows["measure"] == "housing")
            & (country_rows["statistic"] == "house_price_index")
        ]
        for series, source in (("prc_hpi_a", "Eurostat HPI"), (None, "BIS (via FRED)")):
            wage_rows = (
                house_prices[house_prices["series"] == series]
                if series
                else house_prices[
                    house_prices["series"].astype(str).str.contains("628BIS", na=False)
                ]
            )
            if len(wage_rows) >= 5:
                out["hpi"] = (_yearly(wage_rows), source)
                break
        for key, measure, statistic, source in (
            ("mortgage30", "housing", "mortgage_rate_new_loans", "ECB MIR new mortgages"),
            ("y10", "interest_rate", "govt_bond_10y", "Eurostat 10-year yields"),
            ("tbill3m", "interest_rate", "interbank_3m", "Eurostat 3-month rates"),
            ("deposit_savings", "interest_rate", "deposit_term", "ECB MIR deposits"),
            ("unemployment", "unemployment_rate", "rate", "Eurostat une_rt"),
        ):
            wage_rows = country_rows[
                (country_rows["measure"] == measure) & (country_rows["statistic"] == statistic)
            ]
            if measure == "unemployment_rate" and (wage_rows["series"] == "une_rt_a").any():
                wage_rows = wage_rows[wage_rows["series"] == "une_rt_a"]
            annual = _yearly(wage_rows)
            if len(annual):
                out[key] = (annual, source)
        if "tbill3m" in out:
            out["tbill_return"] = out["tbill3m"]
        _carry_back(out, macrohistory_series(long, iso3))
        # mortgage rates before the series starts (outside the euro: 2018-): the 10-year
        # yield plus the country's own median spread where both exist
        if "mortgage30" in out and "y10" in out:
            mortgage_rates, yield_10_year = out["mortgage30"][0], out["y10"][0]
            both = mortgage_rates.index.intersection(yield_10_year.index)
            if len(both) >= 3:
                spread = float((mortgage_rates[both] - yield_10_year[both]).median())
                early = yield_10_year[yield_10_year.index < mortgage_rates.index.min()] + spread
                out["mortgage30"] = (
                    pd.concat([early, mortgage_rates]).sort_index(),
                    out["mortgage30"][1] + f"; earlier: 10-year yield + "
                    f"{spread:.2f} pp (median spread)",
                )
        fx = country_rows[
            (country_rows["measure"] == "price_level")
            & (country_rows["statistic"] == "exchange_rate")
        ]
        fx = fx.set_index("year")["value"].astype(float).sort_index()
        if len(equity) and len(fx) >= 2:
            row = {}
            for yield_10_year in equity.index:
                if (
                    yield_10_year in fx.index
                    and yield_10_year - 1 in fx.index
                    and fx[yield_10_year - 1] > 0
                ):
                    mortgage_rates = fx[yield_10_year] / fx[yield_10_year - 1]
                    if 0.5 < mortgage_rates < 1.5:  # not a currency changeover
                        row[yield_10_year] = 100 * (
                            (1 + equity[yield_10_year] / 100) * mortgage_rates - 1
                        )
            if row:
                out["equity_return"] = (
                    pd.Series(row),
                    "Kenneth French Europe market, in local currency (World Bank exchange rates)",
                )
        _carry_equity_back(out, macrohistory_series(long, iso3))
        out.update(_tax_rates(complete, iso3))
        for key, (series, source) in out.items():
            rows += [
                {
                    "iso3": iso3,
                    "series": key,
                    "year": int(year),
                    "value": float(value),
                    "source": source,
                }
                for year, value in series.items()
                if value == value
            ]
    return (
        pd.DataFrame(rows).sort_values(["iso3", "series", "year"]).reset_index(drop=True)
        if rows
        else pd.DataFrame()
    )


EU_INDEX_SPLICES = (("cpi", "cpi"), ("wage", "wage"), ("hpi", "hpi"))
EU_RATE_PREPENDS = (
    ("y10", "y10"),
    ("tbill3m", "tbill3m"),
    ("tbill_return", "tbill_return"),
    ("unemployment", "unemployment"),
)


def _carry_back(out: dict, older: dict[str, pd.Series]) -> None:
    """Carry a European country's series back with the Macrohistory Database (the
    countries it covers): indices by their changes, rates as they were. Rents: its rent
    index, else rental yield x home prices. Stock returns: its total returns before the
    European market series starts (_carry_equity_back). Builder: changes `out`."""
    if not older:
        return
    label = "; earlier: Macrohistory Database"
    for name, statistic in EU_INDEX_SPLICES:
        if statistic in older and name in out:
            out[name] = (splice(out[name][0], older[statistic]), out[name][1] + label)
    rents = older.get("rent", pd.Series(dtype=float))
    if rents.empty and "rent_yield" in older and "hpi" in older:
        rents = (older["rent_yield"] * older["hpi"]).dropna()
    for name in ("rent", "cpi:rent"):
        if name in out and not rents.empty:
            out[name] = (splice(out[name][0], rents), out[name][1] + label)
    for name, statistic in EU_RATE_PREPENDS:
        if statistic in older:
            recent, source = out.get(name, (pd.Series(dtype=float), "Macrohistory Database"))
            out[name] = (prepend(recent, older[statistic]), source + label)


def _tax_rates(complete: pd.DataFrame, iso3: str) -> dict:
    """How heavily pay was taxed, year by year: households' taxes on income and social
    contributions paid, % of the compensation of employees (Eurostat national accounts)."""
    rows = complete[(complete["measure"] == "tax_history_eu") & (complete["iso3"] == iso3)]
    by_statistic = {
        statistic: group.groupby(group["year"].astype(int))["value"].sum()
        for statistic, group in rows.groupby("statistic")
    }
    pay = by_statistic.get("compensation_of_employees")
    if pay is None:
        return {}
    out = {}
    for name, statistic in (
        ("income_tax_rate", "income_taxes"),
        ("payroll_tax_rate", "social_contributions"),
    ):
        if statistic in by_statistic:
            rate = (100 * by_statistic[statistic] / pay).dropna()
            if len(rate):
                out[name] = (
                    rate,
                    f"Eurostat nasa_10_nf_tr: {statistic} / compensation of employees",
                )
    return out


def _carry_equity_back(out: dict, older: dict[str, pd.Series]) -> None:
    """Stock-market total returns before the European market series starts (Macrohistory
    Database). Builder: changes `out`."""
    if "equity_return" in older:
        recent, source = out.get("equity_return", (pd.Series(dtype=float), ""))
        out["equity_return"] = (
            prepend(recent, older["equity_return"]),
            (source + "; earlier: " if source else "") + "Macrohistory Database",
        )


def hfcs_tables(long: pd.DataFrame | None = None) -> pd.DataFrame:
    """hfcs_tables.csv: the ECB HFCS statistical tables (waves 2010-2021) by age of the
    reference person and other breakdowns, as compiled from the ECB's PDFs by
    tools/hfcs_tables.py (committed in reference/; there is no API for them). Amounts in
    thousands of the country's own currency (the tables state all in euro: non-euro
    countries at the fieldwork year's exchange rate, World Bank)."""
    if not HFCS_TABLES.exists():
        return pd.DataFrame()
    tables = pd.read_csv(HFCS_TABLES)
    tables["currency"] = "EUR"
    if long is None:
        return tables
    fx = long[(long["measure"] == "price_level") & (long["statistic"] == "exchange_rate")]
    fx = fx.dropna(subset=["year"]).groupby(["iso3", "year"])["value"].mean()
    fieldwork = tables[
        (tables["table"] == "REF") & (tables["indicator"] == "fieldwork_mid")
    ].set_index(["iso3", "wave"])["value"]
    for iso3 in set(tables["iso3"]):
        currency = LOCAL_CURRENCY.get(iso3, "EUR")
        if currency == "EUR":
            continue
        for wave in set(tables.loc[tables["iso3"] == iso3, "wave"]):
            year = int(np.floor(fieldwork.get((iso3, wave), wave)))
            try:
                k = float(fx[(iso3, year)] / fx[("DEU", year)])
            except KeyError:
                log.warning("HFCS %s %s: no exchange rate; left out", iso3, wave)
                tables = tables[~((tables["iso3"] == iso3) & (tables["wave"] == wave))]
                continue
            money_rows = (
                (tables["iso3"] == iso3)
                & (tables["wave"] == wave)
                & tables["table"].isin(HFCS_MONEY)
            )
            tables.loc[money_rows, "value"] *= k
            tables.loc[money_rows, "se"] *= k
            tables.loc[(tables["iso3"] == iso3) & (tables["wave"] == wave), "currency"] = currency
    return tables.reset_index(drop=True)
