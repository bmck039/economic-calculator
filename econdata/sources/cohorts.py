"""Cohorts: the same birth years followed across many years of surveys."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

from econdata.clients import EU_EUROSTAT_CODES, _annual, eurostat, fred, statcan
from econdata.config import NOTES, ROOT
from econdata.fetch import CachedFetcher, FetchError, is_json, is_zip
from econdata.sources.history import US_HISTORY
from econdata.sources.labour import EDUCATION_EUROSTAT, _age, _weighted_quantiles
from econdata.sources.spending import cpi_series
from econdata.tidy import frame

log = logging.getLogger("econ")


# Each statistic is computed by single year of age (a 5-year window centred on it, so
# small cells are not noise) and education, for every survey year, plus the all-ages
# reference (25-64) of that year. econsim/cohort.py turns these into how each cohort
# compares with the cohorts before it at the same age, and how much of that gap has
# lasted historically.
ASEC = "https://api.census.gov/data/{y}/cps/asec/mar"


ASEC_VARIABLES = (
    "A_AGE,A_HGA,MARSUPWT,PEARNVAL,WKSWORK,HRSWK,A_LFSR,A_ENRLW,A_FTPT,H_TENURE,HTOTVAL,A_EXPRRP"
)


ASEC_FIRST = 2003  # earliest March supplement on the Census API


COHORT_AGES = (18, 79)


# A_HGA: 31-38 below high school, 39 high school, 40 some college, 41-42 associate,
# 43 bachelor's, 44-46 master's / professional / doctorate
ASEC_EDUCATION = {
    "all": None,
    "degree": (43, 46),
    "no_degree": (31, 40),
    "below_upper_secondary": (31, 38),
    "upper_secondary": (39, 40),
    "short_tertiary": (41, 42),
    "bachelor": (43, 43),
    "master_plus": (44, 46),
}


COHORT_HALF_WINDOW = 2


def _split_by_age(age: np.ndarray, *columns) -> dict:
    """age -> tuple of column arrays for that age (for fast moving windows)."""
    order = np.argsort(age, kind="stable")
    sorted_ages = age[order]
    by_age = {}
    for age_value in np.unique(sorted_ages):
        start, end = (
            np.searchsorted(sorted_ages, age_value),
            np.searchsorted(sorted_ages, age_value, side="right"),
        )
        by_age[int(age_value)] = tuple(column[order][start:end] for column in columns)
    return by_age


def _age_window(groups: dict, age: int, half_width: int) -> tuple:
    parts = [groups[x] for x in range(age - half_width, age + half_width + 1) if x in groups]
    if not parts:
        return None
    return tuple(np.concatenate([part[i] for part in parts]) for i in range(len(parts[0])))


def _weighted_median(x: np.ndarray, weights: np.ndarray) -> float:
    if len(x) == 0 or weights.sum() <= 0:
        return float("nan")
    order = np.argsort(x)
    cumulative = np.cumsum(weights[order])
    return float(x[order][min(np.searchsorted(cumulative, cumulative[-1] / 2), len(x) - 1)])


def _trimmed_geometric_mean(
    x: np.ndarray, weights: np.ndarray, lower: float = 0.1, upper: float = 0.9
) -> float:
    """Geometric mean of the middle 80% (weighted): a typical level that, unlike the
    median, does not jump between the round numbers people report."""
    positive = x > 0
    x, weights = x[positive], weights[positive]
    if len(x) < 10 or weights.sum() <= 0:
        return float("nan")
    order = np.argsort(x)
    x, weights = x[order], weights[order]
    cumulative = np.cumsum(weights) / weights.sum()
    middle = (cumulative >= lower) & (cumulative <= upper)
    if middle.sum() < 5:
        return float("nan")
    return float(np.exp(np.average(np.log(x[middle]), weights=weights[middle])))


def _weighted_share(mask: np.ndarray, weights: np.ndarray) -> float:
    return float((weights * mask).sum() / weights.sum()) if weights.sum() > 0 else float("nan")


def _asec_year(fetcher: CachedFetcher, year: int) -> pd.DataFrame | None:
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        raise FetchError("CPS ASEC needs CENSUS_API_KEY")
    try:
        people = census_table(
            fetcher.get(
                ASEC.format(y=year),
                {"get": ASEC_VARIABLES, "A_AGE": "18:79", "key": key},
                label=f"census:asec:{year}",
                validate=is_json,
                timeout=300,
            )
        )
    except FetchError as e:
        if any(marker in str(e) for marker in ("HTTP 404", "HTTP 204", "unexpected response")):
            return None
        raise
    return people


def census_table(body: bytes) -> pd.DataFrame:
    """Census API JSON (an array of arrays of strings) -> numeric DataFrame, through the
    C CSV parser (json.loads + to_numeric takes ~10x longer on 100k-row files)."""
    t = body.replace(b"[", b"").replace(b"]", b"").replace(b'"', b"")
    table = pd.read_csv(
        io.BytesIO(t), na_values=["null"], skipinitialspace=True, skip_blank_lines=True
    )
    table = table.loc[
        :, [column for column in table.columns if not str(column).startswith("Unnamed")]
    ]
    table.columns = [re.sub(r"\.\d+$", "", str(column)) for column in table.columns]
    return table.loc[:, ~table.columns.duplicated()].apply(pd.to_numeric, errors="coerce")


ASEC_OWN_CHILD = 5  # A_EXPRRP: the reference person's own child
YOUNG_AGES = (18, 40)  # young adults kept (living with their parents or not)


def asec_edcl(grade: np.ndarray) -> np.ndarray:
    """A_HGA -> the SCF's EDCL: 1 no high school, 2 high school, 3 some college or an
    associate degree, 4 a bachelor's or more."""
    return np.select([grade < 39, grade == 39, grade < 43], [1, 2, 3], 4)


def us_young_adults(fetcher: CachedFetcher) -> pd.DataFrame:
    """us_young_adults.csv: every CPS ASEC person aged 18-40 since 2003: weight, age,
    education (EDCL as in the SCF), whether they live with their parents (the reference
    person's own child), whether they study full time, and their own earnings (the
    calendar year before)."""
    frames = []
    for year in range(ASEC_FIRST, datetime.now().year + 1):
        people = _asec_year(fetcher, year)
        if people is None or people.empty:
            continue
        people = people[people["A_AGE"].between(*YOUNG_AGES)]
        frames.append(
            pd.DataFrame(
                {
                    "year": year,
                    "wgt": people["MARSUPWT"].fillna(0).to_numpy(float),
                    "age": people["A_AGE"].astype(int).to_numpy(),
                    "edcl": asec_edcl(people["A_HGA"].to_numpy(int)),
                    "at_parents": (people["A_EXPRRP"] == ASEC_OWN_CHILD).to_numpy(),
                    "student": ((people["A_ENRLW"] == 1) & (people["A_FTPT"] == 1)).to_numpy(),
                    "wages": people["PEARNVAL"].fillna(0).clip(lower=0).to_numpy(float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def cohort_us_asec(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """CPS Annual Social and Economic Supplement (March), every year since 2003, by single
    year of age and education: typical earnings of earners (last calendar year; geometric
    mean of the middle 80%), the same for full-time year-round workers, share working full
    time year-round, the unemployment rate in March, householders' home-ownership rate and
    household income."""
    rows = []
    for year in range(ASEC_FIRST, datetime.now().year + 1):
        people = _asec_year(fetcher, year)
        if people is None or people.empty:
            continue
        age = people["A_AGE"].to_numpy(int)
        weights = people["MARSUPWT"].fillna(0).to_numpy(float)
        earn = people["PEARNVAL"].fillna(0).to_numpy(float)
        full_time_student = ((people["A_ENRLW"] == 1) & (people["A_FTPT"] == 1)).to_numpy()
        full_time_year_round = ((people["WKSWORK"] >= 50) & (people["HRSWK"] >= 35)).to_numpy()
        in_labour_force = people["A_LFSR"].isin([1, 2, 3, 4]).to_numpy()
        unemployed = people["A_LFSR"].isin([3, 4]).to_numpy()
        head = people["A_EXPRRP"].isin([1, 2]).to_numpy()
        own = (people["H_TENURE"] == 1).to_numpy()
        household_income = people["HTOTVAL"].fillna(0).to_numpy(float)
        grade = people["A_HGA"].to_numpy(int)

        def statistics_for(members: np.ndarray) -> dict:
            member_weights = weights[members]
            ok = ~full_time_student[members]
            member_earnings, full_time = earn[members], full_time_year_round[members]
            has_earnings, full_time_earning = (
                ok & (member_earnings > 0),
                full_time & (member_earnings > 0),
            )
            in_force, is_head = in_labour_force[members] & ok, head[members]
            return {
                "earn": (
                    _trimmed_geometric_mean(
                        member_earnings[has_earnings], member_weights[has_earnings]
                    ),
                    int(has_earnings.sum()),
                ),
                "earn_ftyr": (
                    _trimmed_geometric_mean(
                        member_earnings[full_time_earning], member_weights[full_time_earning]
                    ),
                    int(full_time_earning.sum()),
                ),
                "ftyr_share": (_weighted_share(full_time[ok], member_weights[ok]), int(ok.sum())),
                "unemp": (
                    _weighted_share(unemployed[members][in_force], member_weights[in_force]),
                    int(in_force.sum()),
                ),
                "own": (
                    _weighted_share(own[members][is_head], member_weights[is_head]),
                    int(is_head.sum()),
                ),
                "hh_income": (
                    _trimmed_geometric_mean(
                        household_income[members][is_head], member_weights[is_head]
                    ),
                    int(is_head.sum()),
                ),
            }

        reference = statistics_for(np.flatnonzero((age >= 25) & (age <= 64)))
        for k, (value, n) in reference.items():
            rows.append(
                {
                    "period": str(year),
                    "statistic": k,
                    "age_band": "ref",
                    "category": "all",
                    "value": value,
                    "method": f"n={n}",
                }
            )
        positions = np.arange(len(people))
        for education, grade_range in ASEC_EDUCATION.items():
            selected = (
                np.ones(len(people), bool)
                if grade_range is None
                else (grade >= grade_range[0]) & (grade <= grade_range[1])
            )
            by_age = _split_by_age(age[selected], positions[selected])
            for cohort_age in range(COHORT_AGES[0], COHORT_AGES[1] + 1):
                win = _age_window(by_age, cohort_age, COHORT_HALF_WINDOW)
                if win is None:
                    continue
                for k, (value, n) in statistics_for(win[0]).items():
                    if n >= 30 and value == value:
                        rows.append(
                            {
                                "period": str(year),
                                "statistic": k,
                                "age_band": str(cohort_age),
                                "category": education,
                                "value": value,
                                "method": f"n={n}",
                            }
                        )
    if not rows:
        raise FetchError("CPS ASEC: no years fetched")
    out = pd.DataFrame(rows).assign(iso3="USA", series="CPS ASEC")
    return frame(
        out,
        measure="cohort",
        frequency="A",
        unit="USD / share",
        source="Census CPS ASEC microdata (Census API)",
        comparability_note="Earnings refer to the previous calendar year; status "
        "(unemployment, home ownership) to March. 5-year age windows.",
    )


SCF_ZIP = "https://www.federalreserve.gov/econres/files/scfp{y}excel.zip"


SCF_COLUMNS = [
    "YY1",
    "XX1",
    "Y1",
    "WGT",
    "AGE",
    "EDCL",
    "MARRIED",
    "KIDS",
    "LF",
    "NETWORTH",
    "FIN",
    "LIQ",
    "RETQLIQ",
    "HOUSES",
    "MRTHEL",
    "EDN_INST",
    "INCOME",
    "WAGEINC",
    "BUSSEFARMINC",  # business, self-employment and farm income (pay of the self-employed)
    "TRANSFOTHINC",  # unemployment, welfare, disability and other transfers
    "VEHIC",  # vehicles: durables, which the model does not hold as wealth
    "VEH_INST",  # loans on them
    "OTHNFIN",  # other non-financial assets (art, jewellery, collectibles)
    "EQUITY",
    "DEBT",
    "HDEBT",
]


SCF_EDUCATION = {"all": None, "degree": (4, 4), "no_degree": (1, 3)}


SCF_HALF_WINDOW = 3
SCF_FIRST_AGE = 18  # heads of households kept in scf_households


def cohort_us_scf(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Survey of Consumer Finances summary extract (every 3 years since 1989), by age of
    the family head and education: median net worth, financial assets, home ownership;
    and for the latest survey, what families of each age hold now (renters' financial
    assets and retirement accounts, owners' home value and mortgage, student debt)."""
    rows = []
    first, last = 1989, datetime.now().year
    years = [y for y in range(first, last + 1, 3)]
    got = []
    for y in years:
        try:
            body = fetcher.get(
                SCF_ZIP.format(y=y), label=f"fed:scf:{y}", validate=is_zip, timeout=300
            )
        except FetchError as e:
            if "HTTP 404" in str(e):
                continue
            raise
        archive = zipfile.ZipFile(io.BytesIO(body))
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        households = pd.read_csv(
            archive.open(name), usecols=lambda column: column.upper() in SCF_COLUMNS
        )
        households.columns = [column.upper() for column in households.columns]
        got.append((y, households))
    if not got:
        raise FetchError("SCF: no surveys fetched")
    latest_year = got[-1][0]
    for y, households in got:
        age = households["AGE"].to_numpy(int)
        weights = households["WGT"].to_numpy(float)
        education_class = households["EDCL"].to_numpy(int)
        couple = (households["MARRIED"] == 1).to_numpy()
        net_worth, financial = (
            households["NETWORTH"].to_numpy(float),
            households["FIN"].to_numpy(float),
        )
        houses = households["HOUSES"].to_numpy(float)
        owner = houses > 0
        retirement = (
            households["RETQLIQ"].to_numpy(float)
            if "RETQLIQ" in households
            else np.zeros(len(households))
        )
        mortgage = (
            households["MRTHEL"].to_numpy(float)
            if "MRTHEL" in households
            else np.zeros(len(households))
        )
        student_debt = (
            households["EDN_INST"].to_numpy(float)
            if "EDN_INST" in households
            else np.zeros(len(households))
        )

        def statistics_for(members: np.ndarray, detail: bool) -> dict:
            member_weights = weights[members]
            n = len(members) // 5
            statistics = {
                "networth": (_weighted_median(net_worth[members], member_weights), n),
                "fin_assets": (_weighted_median(financial[members], member_weights), n),
                "scf_own": (_weighted_share(owner[members], member_weights), n),
            }
            if detail:
                renters, owners = members[~owner[members]], members[owner[members]]
                debt_holders = members[student_debt[members] > 0]
                statistics.update(
                    {
                        "renter_fin": (
                            _weighted_median(financial[renters], weights[renters]),
                            len(renters) // 5,
                        ),
                        "renter_retirement": (
                            _weighted_median(retirement[renters], weights[renters]),
                            len(renters) // 5,
                        ),
                        "owner_fin": (
                            _weighted_median(financial[owners], weights[owners]),
                            len(owners) // 5,
                        ),
                        "owner_retirement": (
                            _weighted_median(retirement[owners], weights[owners]),
                            len(owners) // 5,
                        ),
                        "owner_home": (
                            _weighted_median(houses[owners], weights[owners]),
                            len(owners) // 5,
                        ),
                        "owner_mortgage": (
                            _weighted_median(mortgage[owners], weights[owners]),
                            len(owners) // 5,
                        ),
                        "student_debt_share": (
                            _weighted_share(student_debt[members] > 0, member_weights),
                            n,
                        ),
                        "student_debt_holders": (
                            _weighted_median(student_debt[debt_holders], weights[debt_holders]),
                            len(debt_holders) // 5,
                        ),
                    }
                )
            return statistics

        for k, (value, n) in statistics_for(
            np.flatnonzero((age >= 25) & (age <= 64)), False
        ).items():
            rows.append(
                {
                    "period": str(y),
                    "statistic": k,
                    "age_band": "ref",
                    "category": "all",
                    "household_type": "all",
                    "value": value,
                    "method": f"n={n}",
                }
            )
        positions = np.arange(len(households))
        for education, class_range in SCF_EDUCATION.items():
            education_mask = (
                np.ones(len(households), bool)
                if class_range is None
                else (education_class >= class_range[0]) & (education_class <= class_range[1])
            )
            for household_type, household_mask in (
                ("all", np.ones(len(households), bool)),
                ("couple", couple),
            ):
                if household_type == "couple" and y != latest_year:
                    continue
                selected = education_mask & household_mask
                by_age = _split_by_age(age[selected], positions[selected])
                for cohort_age in range(20, 86):
                    win = _age_window(by_age, cohort_age, SCF_HALF_WINDOW)
                    if win is None:
                        continue
                    for k, (value, n) in statistics_for(win[0], y == latest_year).items():
                        if n >= 30 and value == value:
                            rows.append(
                                {
                                    "period": str(y),
                                    "statistic": k,
                                    "age_band": str(cohort_age),
                                    "category": education,
                                    "household_type": household_type,
                                    "value": value,
                                    "method": f"n={n}",
                                }
                            )
    # how typical families (bottom 70% by net worth) hold their savings, latest survey
    y, households = got[-1]
    if {"LIQ", "EQUITY", "FIN", "NETWORTH"} <= set(households.columns):
        selected = households[
            households["NETWORTH"]
            <= _weighted_quantiles(households["NETWORTH"], households["WGT"], [70])[0]
        ]
        weights = selected["WGT"]
        deposit_share = float(
            (selected["LIQ"] * weights).sum() / (selected["FIN"] * weights).sum()
        )
        equity_share = float(
            (selected["EQUITY"] * weights).sum()
            / ((selected["FIN"] - selected["LIQ"]) * weights).sum()
        )
        typical = pd.DataFrame(
            [
                {"period": str(y), "statistic": statistic, "value": value, "method": f"SCF {y}"}
                for statistic, value in (
                    ("deposit_share_typical", deposit_share),
                    ("equity_share_typical", equity_share),
                )
            ]
        )
        typical = frame(
            typical.assign(iso3="USA", series="SCF bottom 70%"),
            measure="household_assets_typical",
            frequency="3-yearly",
            unit="share",
            source="Federal Reserve SCF (families in the bottom 70% by net worth)",
        )
    else:
        typical = None
    out = pd.DataFrame(rows).assign(iso3="USA", series="SCF summary extract")
    result = frame(
        out,
        measure="cohort",
        frequency="3-yearly",
        unit="USD (survey year)",
        source="Federal Reserve Survey of Consumer Finances",
        comparability_note="Families by age of the head; 7-year age windows; 5 "
        "implicates, weighted. Net worth incl. homes and retirement accounts.",
    )
    return pd.concat([result, typical], ignore_index=True) if typical is not None else result


def _scf_waves(fetcher: CachedFetcher):
    for y in range(1989, datetime.now().year + 1, 3):
        try:
            body = fetcher.get(
                SCF_ZIP.format(y=y), label=f"fed:scf:{y}", validate=is_zip, timeout=300
            )
        except FetchError as e:
            if "HTTP 404" in str(e):
                continue
            raise
        archive = zipfile.ZipFile(io.BytesIO(body))
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        households = pd.read_csv(
            archive.open(name), usecols=lambda column: column.upper() in SCF_COLUMNS
        )
        households.columns = [column.upper() for column in households.columns]
        yield y, households


SCF_DOLLARS = [
    "NETWORTH",
    "FIN",
    "LIQ",
    "RETQLIQ",
    "HOUSES",
    "MRTHEL",
    "EDN_INST",
    "INCOME",
    "WAGEINC",
    "BUSSEFARMINC",
    "TRANSFOTHINC",
    "VEHIC",
    "VEH_INST",
    "OTHNFIN",
    "EQUITY",
    "DEBT",
    "HDEBT",
]


def scf_nominal(fetcher: CachedFetcher):
    """The SCF summary extracts state every wave in dollars of the latest survey (the Fed
    adjusts them with the CPI-U-RS): yield each wave back in its own year's dollars."""
    waves = list(_scf_waves(fetcher))
    if not waves:
        return
    base = max(y for y, _ in waves)
    cpi = _annual(cpi_series(fetcher, US_HISTORY["cpi"]))
    for year, households in waves:
        if year in cpi.index and base in cpi.index:
            k = float(cpi[year] / cpi[base])
            households = households.copy()
            for column in SCF_DOLLARS:
                if column in households:
                    households[column] = households[column] * k
        else:
            log.warning("SCF %s: no CPI to state it in its own dollars", year)
        yield year, households


def scf_households(fetcher: CachedFetcher) -> pd.DataFrame:
    """scf_households.csv: every SCF family (married or living together: married = 1;
    single: 2), heads of every age, first implicate, every wave since 1989 - and the
    Fed's earlier surveys (1962 SFCC, 1983 SCF: econdata.sources.past) - in that year's
    dollars: the starting points for backtesting the simulation against what the same
    birth years held in later waves."""
    from econdata.sources.past import early_us_households

    out = []
    for year, households in scf_nominal(fetcher):
        household_id_column = (
            "YY1" if "YY1" in households else "XX1" if "XX1" in households else None
        )
        households = (
            households.drop_duplicates(household_id_column) if household_id_column else households
        )  # first implicate
        households = households[households["AGE"] >= SCF_FIRST_AGE]
        keep = {
            column.lower(): households[column]
            for column in SCF_COLUMNS
            if column in households and column not in ("YY1", "XX1", "Y1")
        }
        out.append(pd.DataFrame(keep).assign(year=year))
    if not out:
        raise FetchError("SCF: no waves")
    t = pd.concat(out, ignore_index=True)
    t["wgt"] = t["wgt"] * 5  # the first implicate alone carries a fifth
    early = early_us_households(fetcher)
    if not early.empty:
        early = early[early["age"] >= SCF_FIRST_AGE]
        t = pd.concat(
            [early[[column for column in t.columns if column in early]], t], ignore_index=True
        )
    return t


HFCS_BANDS = {
    "16-34": (16, 34),
    "35-44": (35, 44),
    "45-54": (45, 54),
    "55-64": (55, 64),
    "65-74": (65, 74),
    "75+": (75, 200),
}


def scf_hfcs_tables(fetcher: CachedFetcher) -> pd.DataFrame:
    """scf_tables.csv: the SCF (all families, all implicates) in the layout of the ECB's
    HFCS statistical tables - the same statistics by the same age bands of the reference
    person, USD thousands - so US and euro-area households are measured alike, and the
    backtest built on those tables (econsim.backtest_eu) can be checked on the US, where
    the households themselves are known too."""

    def weighted_quantile(x, weights, quantile=0.5):
        order = np.argsort(x)
        cumulative = np.cumsum(weights[order])
        return (
            float(x[order][np.searchsorted(cumulative, quantile * cumulative[-1])])
            if len(x)
            else np.nan
        )

    rows = []
    for year, households in scf_nominal(fetcher):
        if year < 1995:
            continue
        weights = households["WGT"].to_numpy(float)
        net_worth, income = (
            households["NETWORTH"].to_numpy(float),
            households["INCOME"].to_numpy(float),
        )
        houses, financial, debt = (
            households[column].to_numpy(float) for column in ("HOUSES", "FIN", "DEBT")
        )
        for band, (youngest, oldest) in HFCS_BANDS.items():
            in_band = households["AGE"].between(youngest, oldest).to_numpy()
            if in_band.sum() < 50:
                continue
            band_weights = weights[in_band]
            own, has_financial, has_debt = (
                houses[in_band] > 0,
                financial[in_band] > 0,
                debt[in_band] > 0,
            )
            for t, indicator, value in (
                (
                    "A3",
                    "networth_median",
                    weighted_quantile(net_worth[in_band], band_weights) / 1000,
                ),
                ("B3", "own_hmr_pct", 100 * np.average(own, weights=band_weights)),
                (
                    "B5",
                    "realestate_median",
                    weighted_quantile(houses[in_band][own], band_weights[own]) / 1000,
                ),
                (
                    "C4",
                    "financial_median",
                    weighted_quantile(
                        financial[in_band][has_financial], band_weights[has_financial]
                    )
                    / 1000,
                ),
                ("E5", "has_debt_pct", 100 * np.average(has_debt, weights=band_weights)),
                (
                    "E6",
                    "debt_median",
                    weighted_quantile(debt[in_band][has_debt], band_weights[has_debt]) / 1000,
                ),
                ("I1", "income_median", weighted_quantile(income[in_band], band_weights) / 1000),
            ):
                rows.append(
                    {
                        "wave": year,
                        "iso3": "USA",
                        "table": t,
                        "indicator": indicator,
                        "group": "Age of RP",
                        "row": band,
                        "value": round(value, 2),
                        "se": None,
                    }
                )
        by_tenure = {
            "Owners - outright": (houses > 0) & (households["MRTHEL"].to_numpy(float) <= 0),
            "Owners - with mortgage": (houses > 0) & (households["MRTHEL"].to_numpy(float) > 0),
            "Renters / other": houses <= 0,
        }
        all_financial = financial > 0
        for row, in_band in list(by_tenure.items()) + [("All", np.ones(len(households), bool))]:
            band_financial = in_band & all_financial
            rows.append(
                {
                    "wave": year,
                    "iso3": "USA",
                    "table": "C4",
                    "indicator": "financial_median",
                    "group": "Housing status" if row != "All" else "Total population",
                    "row": row,
                    "value": round(
                        weighted_quantile(financial[band_financial], weights[band_financial])
                        / 1000,
                        2,
                    ),
                    "se": None,
                }
            )
        # fieldwork May-December of the survey year; income: the calendar year before
        rows += [
            {
                "wave": year,
                "iso3": "USA",
                "table": "REF",
                "indicator": indicator,
                "group": "",
                "row": "",
                "value": value,
                "se": None,
            }
            for indicator, value in (
                ("fieldwork_mid", year + 0.7),
                ("income_year_mid", year - 0.5),
            )
        ]
    if not rows:
        raise FetchError("SCF: no waves")
    return pd.DataFrame(rows)


HFCS_TABLES = ROOT / "reference" / "hfcs_tables.csv"


HFCS_MONEY = ("A3", "B5", "C4", "E6", "I1")  # tables in EUR thousands


def part_time_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Part-time share of employment by age and education (Eurostat LFS lfsa_epgaed: all
    part-timers, as the US CPS < 35 usual hours, not only those who want more hours)."""
    df = eurostat(
        fetcher,
        "lfsa_epgaed",
        required={"unit": ["THS_PER"], "sex": ["T"]},
        optional={
            "age": ["Y15-24", "Y25-49", "Y50-64"],
            "worktime": ["TOTAL", "PT"],
            "isced11": list(EDUCATION_EUROSTAT),
        },
        since=max(since or 2015, 2015),
        countries=EU_EUROSTAT_CODES,
    )
    df = df[df["isced11"].isin(EDUCATION_EUROSTAT)]
    wide = df.pivot_table(
        index=["iso3", "time", "age", "isced11"],
        columns="worktime",
        values="value",
        aggfunc="first",
    ).reset_index()
    wide = wide.dropna(subset=["TOTAL", "PT"])
    wide = wide[wide["TOTAL"] > 0]
    out = pd.DataFrame(
        {
            "iso3": wide["iso3"],
            "period": wide["time"],
            "value": 100 * wide["PT"] / wide["TOTAL"],
            "age_band": wide["age"].map(_age),
            "category": wide["isced11"].map(EDUCATION_EUROSTAT),
            "series": "lfsa_epgaed",
        }
    )
    return frame(
        out,
        measure="part_time_share",
        statistic="share",
        frequency="A",
        unit="% of employment",
        source="Eurostat LFS (lfsa_epgaed)",
    )


def cohort_eu_lfs(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Eurostat LFS unemployment by 5-year age band and education, every year since
    2000 (for following cohorts; the latest year feeds the job market too)."""
    bands = [f"Y{age}-{age + 4}" for age in range(20, 65, 5)]
    df = eurostat(
        fetcher,
        "lfsa_urgaed",
        required={"unit": ["PC"], "sex": ["T"]},
        optional={"age": bands + ["Y25-64"], "isced11": list(EDUCATION_EUROSTAT)},
        since=2000,
        countries=EU_EUROSTAT_CODES,
    )
    df = df[df["isced11"].isin(EDUCATION_EUROSTAT)]
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"],
            "value": df["value"],
            "age_band": df["age"].map(_age).replace({"25-64": "ref"}),
            "category": df["isced11"].map(EDUCATION_EUROSTAT),
            "statistic": "unemp",
            "series": "lfsa_urgaed",
        }
    )
    out = out[(out["age_band"] != "ref") | (out["category"] == "all")]
    return frame(
        out,
        measure="cohort",
        frequency="A",
        unit="% of labour force",
        source="Eurostat LFS (lfsa_urgaed)",
    )


def vacancies_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    # The rate code was renamed JOBRATE -> JVR. The query used to "succeed" with 0 rows.
    df = eurostat(
        fetcher,
        "jvs_q_nace2",
        optional={
            "nace_r2": ["B-S"],
            "indic_em": ["JVR"],
            "s_adj": ["NSA"],
            "sizeclas": ["TOTAL", "GE10"],
        },
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    if "indic_em" in df:
        df = df[df["indic_em"].isin(["JVR", "JOBRATE"])]
    if df.empty:  # rate-only headline table as a fallback
        df = eurostat(
            fetcher,
            "ei_lmjv_q_r2",
            optional={"nace_r2": ["B-S"], "s_adj": ["NSA"], "sizeclas": ["TOTAL", "GE10"]},
            since=since,
            countries=EU_EUROSTAT_CODES,
        )
    if df.empty:
        raise FetchError("jvs_q_nace2 / ei_lmjv_q_r2: no job-vacancy-rate rows")
    if "sizeclas" in df:
        df["_r"] = df["sizeclas"].map({"TOTAL": 0, "GE10": 1}).fillna(2)
        df = df.sort_values("_r").drop_duplicates(["geo", "time"])
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"],
            "value": df["value"],
            "series": "jvs_q_nace2:JVR",
        }
    )
    return frame(
        out,
        measure="job_vacancy_rate",
        statistic="rate",
        frequency="Q",
        unit="%",
        source="Eurostat JVS",
        comparability_note=NOTES["jvr_eu"],
    )


def vacancies_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    rows = fred(fetcher, "JTSJOR")
    out = pd.DataFrame(
        {"iso3": "USA", "period": rows["date"].str[:7], "value": rows["value"], "series": "JTSJOR"}
    )
    if since:
        out = out[out["period"].str[:4].astype(int) >= since]
    return frame(
        out,
        measure="job_vacancy_rate",
        statistic="rate",
        frequency="M",
        unit="%",
        source="BLS JOLTS (via FRED)",
        comparability_note=NOTES["jvr_us"],
    )


def vacancies_canada(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Job vacancy rate, monthly, unadjusted (StatCan 14-10-0371-01, 2015-04 on; the
    quarterly 14-10-0325-01 was archived after 2023 Q3)."""
    rows = statcan(fetcher, "14100371", "Canada", {"statistic": "job vacancy rate"})
    out = pd.DataFrame(
        {
            "iso3": "CAN",
            "period": rows["REF_DATE"],
            "value": rows["VALUE"],
            "series": "14-10-0371-01",
        }
    )
    if since:
        out = out[out["period"].str[:4].astype(int) >= since]
    return frame(
        out,
        measure="job_vacancy_rate",
        statistic="rate",
        frequency="M",
        unit="%",
        source="StatCan JVWS",
        comparability_note=NOTES["jvr_ca"],
    )


ONS_VACANCY_SERIES = (
    "https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/"
    "employmentandemployeetypes/timeseries/ap2z/lms/data"
)


def vacancies_uk(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    document = json.loads(fetcher.get(ONS_VACANCY_SERIES, label="ons:AP2Z"))
    points = document.get("quarters") or document.get("months") or []
    rows = []
    for point in points:
        try:
            value = float(point["value"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append(
            {
                "iso3": "GBR",
                "period": point.get("date", "").replace(" ", "-"),
                "value": value / (100 + value) * 100,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        raise FetchError("ONS AP2Z: no observations")
    if since:
        out = out[out["period"].str[:4].astype(int) >= since]
    out["series"] = "ONS AP2Z (converted)"
    return frame(
        out,
        measure="job_vacancy_rate",
        statistic="rate",
        frequency="Q" if document.get("quarters") else "M",
        unit="%",
        source="ONS Vacancy Survey",
        comparability_note=NOTES["jvr_uk"],
    )
