"""Derived wealth tables: starting wealth, cohorts, portfolios."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from econdata.config import COUNTRIES
from econdata.derive.context import DeriveContext
from econdata.derive.history import hfcs_tables
from econdata.sources.cohorts import COHORT_HALF_WINDOW, SCF_HALF_WINDOW
from econdata.sources.saving import LIFE_INSURANCE_IS_PENSION
from econsim.backtest_eu import Tables

SES_BAND_MIDPOINT_AGE = {
    "Y_LT30": 25.0,
    "Y30-39": 34.5,
    "Y40-49": 44.5,
    "Y50-59": 54.5,
    "Y_GE60": 62.0,
}


START_STATISTICS = (
    "renter_fin",
    "renter_retirement",
    "owner_fin",
    "owner_retirement",
    "owner_home",
    "owner_mortgage",
    "student_debt_share",
    "student_debt_holders",
    "networth",
    "fin_assets",
    "scf_own",
)


def start_wealth_hfcs(long: pd.DataFrame) -> pd.DataFrame:
    """What households of each age hold in each euro-area country (latest HFCS wave), in
    the layout of the SCF rows: medians by age of the reference person, interpolated
    between the 10-year age bands; owners' and renters' financial assets from the median
    of holders and the owner / renter ratio; owners' debt = median debt of debtors x the
    share of owners in debt. Non-euro currencies at that year's exchange rates."""
    table = hfcs_tables(long)
    if table.empty:
        return pd.DataFrame()
    rows = []
    for iso3 in sorted(set(table["iso3"]) - {"EA"}):
        if iso3 not in COUNTRIES:
            continue
        tables = Tables(table, iso3)
        if not tables.waves:
            continue
        wave = tables.waves[-1]
        fieldwork_year = int(np.floor(tables.fieldwork[wave]))
        thousand = 1000.0  # own currency (hfcs_tables)
        owner_ratio, renter_ratio = tables.tenure_ratio(wave)
        source = f"ECB HFCS {wave} (fieldwork {fieldwork_year})"
        for age in range(20, 86):
            own = tables.at("B3", wave, age, log=False) / 100
            financial = tables.at("C4", wave, age) * thousand
            debt = tables.at("E6", wave, age) * thousand
            debt_share = tables.at("E5", wave, age, log=False) / 100
            values = {
                "networth": tables.at("A3", wave, age) * thousand,
                "scf_own": own,
                "owner_home": tables.at("B5", wave, age) * thousand,
                "owner_mortgage": (
                    debt * min(1.0, debt_share / own)
                    if own > 0 and debt == debt and debt_share == debt_share
                    else 0.0
                ),
                "owner_fin": financial * owner_ratio,
                "renter_fin": financial * renter_ratio,
                "owner_retirement": 0.0,
                "renter_retirement": 0.0,
            }
            rows += [
                {
                    "iso3": iso3,
                    "statistic": statistic,
                    "education": "all",
                    "household_type": "all",
                    "age": age,
                    "year": fieldwork_year,
                    "value": value,
                    "n": None,
                    "source": source,
                }
                for statistic, value in values.items()
                if value == value
            ]
    return pd.DataFrame(rows)


def derive_start_wealth(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """start_wealth.csv: what families of each age hold now - US: latest SCF, by
    education and couple / all families; euro area: latest HFCS wave, all households -
    the default starting point of a simulation at that age."""
    rows = long[
        (long["measure"] == "cohort")
        & long["statistic"].isin(START_STATISTICS)
        & (long["source"].astype(str).str.contains("Consumer Finances"))
    ]
    rows = rows.dropna(subset=["value", "year"])
    rows = rows[
        (rows["year"] == rows["year"].max()) & rows["age_band"].astype(str).str.fullmatch(r"\d+")
    ]
    us = pd.DataFrame(
        {
            "iso3": rows["iso3"],
            "statistic": rows["statistic"],
            "education": rows["category"],
            "household_type": rows["household_type"].fillna("all"),
            "age": rows["age_band"].astype(int),
            "year": rows["year"].astype(int),
            "value": rows["value"],
            "n": pd.to_numeric(
                rows["method"].astype(str).str.extract(r"n=(\d+)")[0], errors="coerce"
            ),
            "source": rows["source"],
        }
    )
    return pd.concat([us, start_wealth_hfcs(long)], ignore_index=True)


def derive_cohort(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """cohort.csv: each statistic by age, education and survey year with that year's
    all-ages reference (25-64; SES: all ages), for following cohorts over time.
    US: CPS ASEC (every year since 2003) and the SCF (every 3 years since 1989).
    Europe: LFS unemployment by 5-year band (since 2000) and SES median earnings by age
    band (2006-2022, every 4 years)."""
    rows = long[long["measure"] == "cohort"].dropna(subset=["value", "year"]).copy()
    rows["household_type"] = rows["household_type"].fillna("all").astype(str)
    rows = rows[
        (rows["household_type"] == "all")
        & ~rows["statistic"].isin(
            [
                statistic
                for statistic in START_STATISTICS
                if statistic not in ("networth", "fin_assets", "scf_own")
            ]
        )
    ]
    out = []
    for (iso3, source), group_rows in rows.groupby(["iso3", "source"]):
        reference = group_rows[group_rows["age_band"] == "ref"].set_index(["statistic", "year"])[
            "value"
        ]
        by_age = group_rows[group_rows["age_band"] != "ref"].copy()
        age_band = by_age["age_band"].astype(str)
        single = age_band.str.fullmatch(r"\d+")
        by_age["age"] = np.where(
            single,
            pd.to_numeric(age_band.where(single), errors="coerce"),
            age_band.str.extract(r"(\d+)-(\d+)").astype(float).mean(axis=1),
        )
        by_age["ref"] = [
            reference.get((statistic, year), np.nan)
            for statistic, year in zip(by_age["statistic"], by_age["year"])
        ]
        by_age["n"] = pd.to_numeric(
            by_age["method"].astype(str).str.extract(r"n=(\d+)")[0], errors="coerce"
        )
        out.append(
            pd.DataFrame(
                {
                    "iso3": iso3,
                    "measure": by_age["statistic"],
                    "education": by_age["category"],
                    "household_type": by_age["household_type"],
                    "age": by_age["age"],
                    "year": by_age["year"].astype(int),
                    "value": by_age["value"],
                    "ref": by_age["ref"],
                    "n": by_age["n"],
                    "source": source,
                    "span": np.where(
                        single,
                        2 * (SCF_HALF_WINDOW if "Consumer" in source else COHORT_HALF_WINDOW) + 1,
                        10,
                    ),
                }
            )
        )
    ses = long[
        (long["measure"] == "earnings_by_age")
        & (long["source"] == "Eurostat SES")
        & (long["statistic"] == "median")
        & (long["unit"] == "EUR/month")
    ]
    ses = ses.dropna(subset=["value", "year"])
    if not ses.empty:
        total = ses[ses["age_band"] == "TOTAL"].set_index(["iso3", "year"])["value"]
        banded = ses[ses["age_band"].isin(SES_BAND_MIDPOINT_AGE)]
        out.append(
            pd.DataFrame(
                {
                    "iso3": banded["iso3"],
                    "measure": "earn_ses",
                    "education": "all",
                    "household_type": "all",
                    "age": banded["age_band"].map(SES_BAND_MIDPOINT_AGE),
                    "year": banded["year"].astype(int),
                    "value": banded["value"],
                    "ref": [
                        total.get((i, year), np.nan)
                        for i, year in zip(banded["iso3"], banded["year"])
                    ],
                    "n": np.nan,
                    "source": "Eurostat SES (median, full and part time)",
                    "span": 20,
                }
            )
        )
    if not out:
        return pd.DataFrame()
    t = pd.concat(out, ignore_index=True).dropna(subset=["value", "ref", "age"])
    return t.sort_values(
        ["iso3", "measure", "education", "household_type", "year", "age"]
    ).reset_index(drop=True)


def _logit(share):
    share = min(max(float(share), 1e-3), 1 - 1e-3)
    return math.log(share / (1 - share))


def _inverse_logit(log_odds):
    return 1 / (1 + math.exp(-log_odds))


def derive_portfolio(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """How households hold their free financial savings (deposits, bonds, listed shares,
    funds, life insurance; not pensions or unlisted business equity), latest year with
    deposits and funds reported. Funds count as shares, life insurance as bonds."""
    assets = long[long["measure"] == "household_assets"].dropna(subset=["year", "value"])
    rows = []
    for iso3 in COUNTRIES:
        source_iso3 = "CHE" if iso3 == "LIE" else iso3
        country_assets = assets[assets["iso3"] == source_iso3]
        best = None
        for year in sorted(country_assets["year"].unique(), reverse=True):
            by_statistic = (
                country_assets[country_assets["year"] == year]
                .groupby("statistic")["value"]
                .sum(min_count=1)
            )
            if pd.notna(by_statistic.get("deposits")) and pd.notna(
                by_statistic.get("fund_shares")
            ):
                best = (int(year), by_statistic)
                break
        if best is None:
            rows.append({"iso3": iso3})
            continue
        year, by_statistic = best
        amount = lambda k: float(by_statistic.get(k)) if pd.notna(by_statistic.get(k)) else 0.0  # noqa: E731
        life = 0.0 if iso3 in LIFE_INSURANCE_IS_PENSION else amount("life_insurance")
        deposits, shares = amount("deposits"), amount("listed_shares") + amount("fund_shares")
        financial = deposits + amount("debt_securities") + shares + life
        transferable, other_deposits = amount("deposits_transferable"), amount("deposits_other")
        rows.append(
            {
                "iso3": iso3,
                "year": year,
                "deposit_share": round(deposits / financial, 3),
                "equity_share": round(shares / (financial - deposits), 3)
                if financial > deposits
                else None,
                "overnight_share": round(transferable / (transferable + other_deposits), 3)
                if transferable + other_deposits > 0
                else None,
                "source": "OECD financial balance sheets, households and NPISH"
                + (" (Swiss data)" if iso3 == "LIE" else ""),
                "estimated": False,
            }
        )
    df = pd.DataFrame(rows)
    have = df.dropna(subset=["deposit_share"])
    eu = have[have["iso3"].map(lambda iso3: COUNTRIES[iso3][3] == "EU")]
    for column in ("deposit_share", "equity_share", "overnight_share"):
        miss = df[column].isna() if column in df else pd.Series(True, index=df.index)
        df.loc[miss, column] = round(float(eu[column].median()), 3)
    gap = df["source"].isna()
    df.loc[gap, "source"] = "EU median (no national balance sheet with deposits and funds)"
    df.loc[gap, "estimated"] = True
    df.loc[gap, "year"] = int(eu["year"].max()) if not eu.empty else None
    # typical households (bottom 70% by wealth): ECB DWA, US SCF; elsewhere the sector's
    # shares moved by the median gap (log-odds) between typical and sector where both exist
    table = long[long["measure"] == "household_assets_typical"].dropna(subset=["value"])
    typical = {
        (row.iso3, row.statistic): (float(row.value), str(row.source))
        for row in table.itertuples()
    }
    for column in ("deposit_share", "equity_share"):
        gaps = [
            _logit(typical[(i, column + "_typical")][0]) - _logit(x)
            for i, x in zip(df["iso3"], df[column])
            if (i, column + "_typical") in typical and x == x
        ]
        shift = float(np.median(gaps)) if gaps else 0.0
        values, sources = [], []
        for i, x in zip(df["iso3"], df[column]):
            k = ("CHE" if i == "LIE" else i, column + "_typical")
            if k in typical:
                values.append(round(typical[k][0], 3))
                sources.append(typical[k][1])
            else:
                values.append(round(_inverse_logit(_logit(x) + shift), 3) if x == x else None)
                sources.append(
                    f"household sector (OECD) moved by the median gap of typical "
                    f"households in {len(gaps)} countries ({shift:+.2f} log-odds)"
                )
        df[column + "_typical"] = values
        df[column + "_typical_source"] = sources
    return df
