"""Backtest against published wealth-survey tables (euro area: ECB HFCS; check: US SCF).

Europe's wealth survey (HFCS, waves 2010, 2014, 2017, 2021) publishes, per country and
10-year age band of the household's reference person, median net wealth, the share owning
their home, median home value (owners), financial assets and debt (holders), and gross
income - but no household records. Two countries' own surveys reach further back and
replace their HFCS rows, in the same layout: Spain's EFF (Bank of Spain, waves 2002-2024)
and Finland's household wealth survey (Statistics Finland, 1987-2023; disposable income,
grossed up with the model's tax curve at that year's tax level). So each backtest cell
starts a small synthetic population of couples where a survey found people of one age
(30, 40 or 50) in one wave:

  * five income levels (deciles 1, 3, 5, 7, 9 of a lognormal with sigma 0.6) around the
    median household income of that age;
  * at each, owners and renters: the share owning rises with income (logit slope 1 per
    log income) and averages the survey's share; owners hold the median home value and the
    median debt (scaled by the share in debt), both rising with income^0.5; financial
    assets follow income and tenure (the survey's owner / renter ratio);
  * financial assets scaled so the population's median net wealth is the survey's;
  * renters decide for themselves whether and when to buy (econsim.tenure: once owning
    costs less than renting the same home and the plan expects to live better for it,
    and lenders and savings allow), in a year they move; where savings alone cannot
    bring the median down to the survey's, owners owe more (up to 125% of the home's
    value).

Those couples then live through what actually happened in their country (econsim.history:
prices, wages, home prices, rents, rates, returns, unemployment), earning what their
cohort's households earned in the later waves (the survey's median income at the age they
had reached), with each couple's distance from the median fading as ranks do. They are
compared with the SAME birth years in each later wave: median net wealth (in years of the
cohort's median income) and the share owning. Never with another generation.

Couples may part on the way (a death or a divorce, at their country's rates:
econsim.partners), as the survey's households did. Two simplifications - medians of all
households (singles too) stand for couples, and households are rebuilt from medians - are
checked by running the same method on the US
(scf_tables.csv: the SCF in the HFCS layout), where the household-level backtest
(econsim.backtest) gives the answer the table method should reproduce.

    python -m econsim.backtest_eu [--countries DEU ESP ...] [--us] [--out cells.csv]
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .backtest import _report_failed, gross_from_net_table, past_tax_factors
from .career import RANK_PERSISTENCE
from .data import DataStore
from .engine import simulate
from .history import from_table
from .inheritance import average_wage, estate_scales, inheritances_drawn
from .model import Earner, Plan
from .partners import parting_drawn

CENTRES = {
    "16-34": 29.0,
    "35-44": 39.5,
    "45-54": 49.5,
    "55-64": 59.5,
    "65-74": 69.5,
    "75+": 80.0,
}  # typical age of reference persons in each band
START_AGES = (30, 40, 50)
# countries' own surveys, in the HFCS layout, in place of their HFCS rows: Spain's EFF
# (2002 on) and Finland's wealth survey (1987 on) - each country's HFCS waves are among
# their waves
NATIONAL_SURVEYS = ("eff_tables.csv", "finland_wealth_tables.csv")
DECILE_NORMAL_SCORES = np.array([-1.2816, -0.5244, 0.0, 0.5244, 1.2816])  # deciles 1, 3, 5, 7, 9
SIGMA = 0.6  # spread of household income within an age
GOLDEN_RATIO_FRACTION = 0.618034  # spreads the renters' move phases evenly over 0-1
OWN_SLOPE = 1.0  # logit of owning per log income
SPLIT = 0.6
MIN_YEARS_BETWEEN_WAVES = 2  # years between waves to compare
INHERITANCE_DRAWS = 10  # lives drawn per synthetic couple (most inherit nothing)


def _weighted_median(x, weights) -> float:
    """Weighted median, interpolated between households (a few dozen synthetic ones stand
    for a whole age group)."""
    x, weights = np.asarray(x, float), np.asarray(weights, float)
    order = np.argsort(x)
    x, weights = x[order], weights[order]
    midpoints = np.cumsum(weights) - weights / 2
    return float(np.interp(weights.sum() / 2, midpoints, x)) if len(x) else float("nan")


class Tables:
    """One country's survey tables: statistic by age of the reference person, by wave."""

    def __init__(self, tables: pd.DataFrame, iso3: str):
        tables = tables[tables["iso3"] == iso3]
        self.iso3 = iso3
        reference = tables[tables["table"] == "REF"].pivot_table(
            index="wave", columns="indicator", values="value"
        )
        self.fieldwork = (
            reference["fieldwork_mid"].to_dict() if "fieldwork_mid" in reference else {}
        )
        self.income_year = (
            reference["income_year_mid"].to_dict() if "income_year_mid" in reference else {}
        )
        by_age = tables[(tables["group"] == "Age of RP") & tables["row"].isin(CENTRES)]
        self.age = {
            k: rows.assign(c=rows["row"].map(CENTRES)).sort_values("c")
            for k, rows in by_age.groupby(["table", "wave"])
        }
        financial = tables[
            (tables["table"] == "C4")
            & (tables["group"].isin(["Housing status", "Total population"]))
        ]
        self.financial_by_tenure = {
            wave: rows.set_index("row")["value"].to_dict()
            for wave, rows in financial.groupby("wave")
        }
        self.waves = sorted(wave for wave in self.fieldwork if ("A3", wave) in self.age)

    def at(self, table: str, wave: int, age: float, log: bool = True) -> float:
        rows = self.age.get((table, wave))
        if rows is None:
            return float("nan")
        rows = rows.dropna(subset=["value"])
        rows = rows[rows["value"] > 0] if log else rows
        if len(rows) < 2:
            return float("nan")
        x, y = rows["c"].to_numpy(float), rows["value"].to_numpy(float)
        if log:
            return float(np.exp(np.interp(age, x, np.log(y))))
        return float(np.interp(age, x, y))

    def tenure_ratio(self, wave: int) -> tuple[float, float]:
        """Financial assets of owners and of renters vs all households (holders)."""
        by_status = self.financial_by_tenure.get(wave, {})
        everyone = by_status.get("All")
        owners = [
            by_status.get(k)
            for k in ("Owners - outright", "Owners - with mortgage")
            if by_status.get(k) == by_status.get(k) and by_status.get(k) is not None
        ] or [by_status[k] for k in ("Owners -",) if by_status.get(k) == by_status.get(k)]
        renters = by_status.get("Renters / other")
        if not everyone or not owners or renters is None or renters != renters:
            return 1.3, 0.4
        return float(np.mean(owners) / everyone), float(renters / everyone)


def income_path(tables: Tables, wave0: int, age0: float, year0: int, years: int) -> np.ndarray:
    """The cohort's median household income (nominal, thousands) in calendar years
    y0 .. y0+years-1: the survey's median income at the age the cohort had reached in each
    wave from w0 on, log-linear between the years incomes refer to."""
    fieldwork0 = tables.fieldwork[wave0]
    points = []
    for wave in tables.waves:
        if wave < wave0:
            continue
        income = tables.at("I1", wave, age0 + (tables.fieldwork[wave] - fieldwork0))
        if income == income and income > 0:
            points.append(
                (tables.income_year.get(wave, tables.fieldwork[wave] - 1), np.log(income))
            )
    if not points:
        return np.full(years, np.nan)
    x = np.array([point[0] for point in points])
    y = np.array([point[1] for point in points])
    years_midpoint = np.arange(year0, year0 + years) + 0.5
    if len(points) == 1:
        return np.exp(np.full(years, y[0]))
    log_income = np.interp(years_midpoint, x, y)
    before, after = (
        years_midpoint < x[0],
        years_midpoint > x[-1],
    )  # beyond the surveys: the nearest trend
    log_income[before] = y[0] + (years_midpoint[before] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
    log_income[after] = y[-1] + (years_midpoint[after] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
    return np.exp(log_income)


def population(tables: Tables, wave0: int, age0: float) -> Optional[pd.DataFrame]:
    """Synthetic couples where the survey found households of age a0 in wave w0."""
    thousand = 1000.0
    net_worth = tables.at("A3", wave0, age0) * thousand
    income = tables.at("I1", wave0, age0) * thousand
    own = tables.at("B3", wave0, age0, log=False) / 100
    home = tables.at("B5", wave0, age0) * thousand
    financial = tables.at("C4", wave0, age0) * thousand
    debt_share = tables.at("E5", wave0, age0, log=False) / 100
    debt = tables.at("E6", wave0, age0) * thousand
    if not all(value == value for value in (net_worth, income, own, financial)):
        return None
    if own > 0 and home != home:
        return None
    debt = 0.0 if debt != debt or debt_share != debt_share else debt
    mortgage_factor = min(1.0, debt_share / own) if own > 0 else 0.0
    owner_ratio, renter_ratio = tables.tenure_ratio(wave0)
    income_levels = np.exp(SIGMA * DECILE_NORMAL_SCORES)
    # P(own | income): logistic in log income, averaging the survey's share
    lower, upper = -20.0, 20.0
    for _ in range(60):
        intercept = (lower + upper) / 2
        own_chance = 1 / (1 + np.exp(-(intercept + OWN_SLOPE * np.log(income_levels))))
        lower, upper = (intercept, upper) if own_chance.mean() < own else (lower, intercept)
    rows = []
    for income_level, own_level in zip(income_levels, own_chance):
        # renters decide for themselves whether and when to buy (econsim.tenure)
        kinds = [(True, int(round(age0)), own_level), (False, None, 1 - own_level)]
        for owner, buy_age, weight in kinds:
            if weight <= 1e-9:
                continue
            home_value = home * income_level**0.5 if owner else 0.0
            mortgage = debt * income_level**0.5 * mortgage_factor if owner else 0.0
            financial_assets = financial * income_level * (owner_ratio if owner else renter_ratio)
            rows.append(
                {
                    "k": income_level,
                    "own": owner,
                    "buy_age": buy_age,
                    "w": weight / len(income_levels),
                    "home": home_value,
                    "mort": min(mortgage, 0.9 * home_value),
                    "mort_cap": 1.25 * home_value,
                    "fin0": financial_assets,
                }
            )
    couples = pd.DataFrame(rows)

    def median_net_worth(financial_scale, mortgage_scale=1.0):
        mortgage = np.minimum(
            couples["mort"] * mortgage_scale, np.maximum(couples["mort_cap"], couples["mort"])
        )
        return _weighted_median(
            couples["fin0"] * financial_scale + couples["home"] - mortgage, couples["w"]
        )

    lower, upper = 0.02, 50.0  # scale financial assets: the median matches
    for _ in range(60):
        financial_scale = np.sqrt(lower * upper)
        lower, upper = (
            (financial_scale, upper)
            if median_net_worth(financial_scale) < net_worth
            else (lower, financial_scale)
        )
    mortgage_scale = 1.0
    if (
        median_net_worth(financial_scale) > net_worth * 1.05 + 1000
    ):  # still too rich: owners owe more (up to
        lower, upper = 1.0, 4.0  # 125% of the home's value)
        for _ in range(40):
            mortgage_scale = (lower + upper) / 2
            lower, upper = (
                (mortgage_scale, upper)
                if median_net_worth(financial_scale, mortgage_scale) > net_worth
                else (lower, mortgage_scale)
            )
    couples["mort"] = np.minimum(
        couples["mort"] * mortgage_scale, np.maximum(couples["mort_cap"], couples["mort"])
    )
    couples["fin"] = couples["fin0"] * financial_scale
    couples.attrs.update(
        nw=net_worth,
        inc=income,
        own=own,
        start_nw_fit=median_net_worth(financial_scale, mortgage_scale),
    )
    return couples


class Inheritances:
    """Inheritances drawn for a country's synthetic couples (econsim.inheritance: the SCF's
    chances and amounts, scaled to what the country's elderly hold), in the start year's
    money: years of the average wage then, moved with real wages to the year received."""

    def __init__(self, store, iso3: str, scale: float):
        self.table = pd.read_csv(store.folder / "inheritances.csv")
        history = pd.read_csv(
            store.folder / ("us_history.csv" if iso3 == "USA" else "eu_history.csv")
        )
        if "iso3" in history:
            history = history[history["iso3"] == iso3]
        self.history, self.country_data, self.scale = history, store.country(iso3), scale
        self.wage = history[history["series"] == "wage"].set_index("year")["value"]
        self.cpi = history[history["series"] == "cpi"].set_index("year")["value"]
        self.start_wages = {}  # year -> the average wage then

    def real_wage_change(self, year0: int, year: int) -> float:
        if not {year0, year} <= set(self.wage.index) & set(self.cpi.index):
            return 1.0
        return (self.wage[year] / self.wage[year0]) / (self.cpi[year] / self.cpi[year0])

    def drawn(self, random, degree: int, age0: int, year0: int, years: int) -> tuple:
        if year0 not in self.start_wages:
            self.start_wages[year0] = average_wage(self.history, self.country_data, year0)
        start_wage = self.start_wages[year0]
        return tuple(
            (age, years_of_wages * start_wage * self.real_wage_change(year0, year0 + age - age0))
            for age, years_of_wages in inheritances_drawn(
                random, self.table, degree, np.arange(age0 + 1, age0 + years), self.scale
            )
        )


def inheritance_histories(
    inheritances: Optional[Inheritances],
    seed: tuple,
    degree: int,
    age0: int,
    year0: int,
    years: int,
) -> list[tuple[tuple, float]]:
    """INHERITANCE_DRAWS lives' inheritances for one couple, as (inheritances, share of the
    draws): the draws without any merge into one."""
    if inheritances is None:
        return [((), 1.0)]
    random = np.random.default_rng(list(seed))
    lives = [
        inheritances.drawn(random, degree, age0, year0, years) for _ in range(INHERITANCE_DRAWS)
    ]
    none = sum(1 for life in lives if not life) / INHERITANCE_DRAWS
    return ([((), none)] if none else []) + [
        (life, 1 / INHERITANCE_DRAWS) for life in lives if life
    ]


def cells_for(
    tables: Tables,
    data_year: int,
    plan_options: Optional[dict] = None,
    inheritances: Optional[Inheritances] = None,
) -> list[dict]:
    jobs = []
    for wave0 in tables.waves:
        later = [
            wave
            for wave in tables.waves
            if wave > wave0
            and tables.fieldwork[wave] - tables.fieldwork[wave0] >= MIN_YEARS_BETWEEN_WAVES
        ]
        if not later:
            continue
        year0 = int(np.floor(tables.fieldwork[wave0] + 0.5))
        years = int(np.floor(tables.fieldwork[later[-1]] - tables.fieldwork[wave0] + 0.5)) + 1
        for age0 in START_AGES:
            couples = population(tables, wave0, age0)
            if couples is None:
                continue
            path = income_path(tables, wave0, age0, year0, years) * 1000
            if not np.isfinite(path).all():
                continue
            for i, couple in enumerate(couples.itertuples(index=False)):
                pay_path = path * np.exp(np.log(couple.k) * RANK_PERSISTENCE ** np.arange(years))
                # the better-paid stand for those with a degree (SCF chances by degree)
                degree = int(couple.k > 1)
                seed = (wave0, age0, i, sum(map(ord, tables.iso3)))
                for received, share in inheritance_histories(
                    inheritances, seed, degree, int(round(age0)), year0, years
                ):
                    jobs.append(
                        {
                            "iso3": tables.iso3,
                            "w0": wave0,
                            "a0": age0,
                            "y0": year0,
                            "years": years,
                            "hh": i,
                            "w": couple.w * share,
                            "own": couple.own,
                            "buy_age": couple.buy_age,
                            "home": couple.home,
                            "mort": couple.mort,
                            "fin": couple.fin,
                            "pay": tuple(pay_path),
                            "inherited": received,
                            "data_year": data_year,
                            "kw": plan_options or {},
                        }
                    )
    return jobs


# ------------------------------------------------------------ simulation (workers)
_STORE = None


def _start_worker(data_folder):
    global _STORE
    warnings.simplefilter("ignore")
    _STORE = DataStore(data_folder)
    _STORE._countries, _STORE._histories = {}, {}
    _STORE._eu_history = (
        pd.read_csv(Path(data_folder) / "eu_history.csv")
        if (Path(data_folder) / "eu_history.csv").exists()
        else pd.DataFrame()
    )
    _STORE._us_history = pd.read_csv(Path(data_folder) / "us_history.csv")


def _one(job):
    iso3 = job["iso3"]
    if iso3 not in _STORE._countries:
        _STORE._countries[iso3] = _STORE.country(iso3)
    country_data = _STORE._countries[iso3]
    key = (iso3, job["y0"])
    if key not in _STORE._histories:
        _STORE._histories[key] = (
            from_table(_STORE._us_history, job["y0"], country_data.data_year)
            if iso3 == "USA"
            else from_table(_STORE._eu_history, job["y0"], country_data.data_year, iso3=iso3)
        )
    age = int(round(job["a0"]))
    # a couple may part (a death or a divorce): drawn from the household's own seed
    parting = parting_drawn(
        np.random.default_rng((int(job["hh"]), int(job["y0"]), age)),
        iso3,
        job["y0"],
        age,
        job["years"],
    )
    earners = [
        Earner(age, pay_path=tuple(pay * split for pay in job["pay"]))
        for split in (SPLIT, 1 - SPLIT)
    ]
    plan = Plan(
        iso3,
        (earners[0], earners[1]),
        start_year=job["y0"],
        horizon_age=age + job["years"] - 1,
        marriage_age=age,
        buy_house_age=age,
        home_buying="when_it_pays",
        # the renters of a cell wait different times for their next move
        renter_move_phase=(job["hh"] * GOLDEN_RATIO_FRACTION) % 1.0,
        owner_exits=True,  # owners sell and rent as often as owners do
        owner_exit_phase=(job["hh"] * GOLDEN_RATIO_FRACTION + 0.5) % 1.0,
        own_home=job["own"],
        home_value_now=job["home"] if job["own"] else None,
        mortgage_now=job["mort"] if job["own"] else None,
        starting_savings=job["fin"],
        starting_retirement=0.0,
        career_model=False,
        cohort_effects="off",
        typical_student_debt=False,
        inheritances_received=job.get("inherited", ()),
        **(
            {
                "partner_leaves_age": parting.age,
                "partner_leaving": parting.leaving,
                "partner_leaves_by": parting.by,
                "divorce_keeps_home": parting.keeps_home,
            }
            if parting is not None
            else {}
        ),
        **({} if iso3 == "USA" else {"us_citizens": False}),
        **job.get("kw", {}),
    )
    try:
        years = simulate(
            plan,
            country_data,
            _STORE.us_params() if iso3 == "USA" else None,
            history=_STORE._histories[key],
        ).years
    except Exception:  # noqa: BLE001 - a failed household is left out (and counted)
        return None
    # HFCS net wealth leaves out occupational pensions; the SCF's includes retirement
    # accounts: the model's retirement account counts only in the US
    retirement = years["retirement_account"] if iso3 == "USA" else 0.0
    net_worth = (
        years["liquid"]
        + retirement
        + years["home_value"]
        - years["mortgage_balance"]
        - years.get("student_loan_balance", 0.0)
    )
    return [
        {
            "iso3": iso3,
            "w0": job["w0"],
            "a0": job["a0"],
            "hh": job["hh"],
            "w": job["w"],
            "t": int(t),
            "nw": float(net_worth.iloc[t]),
            "owned": bool(years["owned"].iloc[t]),
        }
        for t in range(len(years))
    ]


def run(
    store,
    tables: pd.DataFrame,
    countries,
    workers: int = 16,
    inherit: bool = True,
    **plan_options,
) -> tuple[pd.DataFrame, dict]:
    tables_by_country = {iso3: Tables(tables, iso3) for iso3 in countries}
    jobs = []
    simulated = []
    for iso3 in tables_by_country:
        try:
            store.country(iso3)
            simulated.append(iso3)
        except Exception:  # noqa: BLE001 - not a simulated country
            continue
    scales = estate_scales(store, simulated) if inherit else {}
    for iso3 in simulated:
        inheritances = Inheritances(store, iso3, scales[iso3]) if inherit else None
        jobs += cells_for(
            tables_by_country[iso3], store.country(iso3).data_year, plan_options, inheritances
        )
    if workers and workers > 1:
        with ProcessPoolExecutor(
            workers, initializer=_start_worker, initargs=(str(store.folder),)
        ) as pool:
            results = list(pool.map(_one, jobs, chunksize=4))
    else:
        _start_worker(str(store.folder))
        results = [_one(j) for j in jobs]
    _report_failed(results, "survey-table backtest")
    return (
        pd.DataFrame([row for result in results if result for row in result]),
        tables_by_country,
    )


def compare(simulated: pd.DataFrame, tables_by_country: dict) -> pd.DataFrame:
    rows_out = []
    for (iso3, wave0, age0), rows in simulated.groupby(["iso3", "w0", "a0"]):
        tables = tables_by_country[iso3]
        fieldwork0 = tables.fieldwork[wave0]
        start_rows = rows[rows["t"] == 0]
        for wave1 in tables.waves:
            if wave1 <= wave0 or tables.fieldwork[wave1] - fieldwork0 < MIN_YEARS_BETWEEN_WAVES:
                continue
            years_on = tables.fieldwork[wave1] - fieldwork0
            t = int(np.floor(years_on + 0.5))
            model_rows = rows[rows["t"] == t]
            if len(model_rows) < 4:
                continue
            age = age0 + years_on
            net_worth_survey = tables.at("A3", wave1, age) * 1000
            income_survey = tables.at("I1", wave1, age) * 1000
            owners_survey = tables.at("B3", wave1, age, log=False) / 100
            if not (net_worth_survey == net_worth_survey and income_survey == income_survey):
                continue
            rows_out.append(
                {
                    "iso3": iso3,
                    "w0": wave0,
                    "w1": wave1,
                    "h": round(years_on, 1),
                    "a0": age0,
                    "age": round(age, 1),
                    "start_model": _weighted_median(start_rows["nw"], start_rows["w"]),
                    "start_survey": tables.at("A3", wave0, age0) * 1000,
                    "wealth_model": _weighted_median(model_rows["nw"], model_rows["w"]),
                    "wealth_survey": net_worth_survey,
                    "income": income_survey,
                    "own_model": float(np.average(model_rows["owned"], weights=model_rows["w"])),
                    "own_survey": owners_survey,
                }
            )
    cells = pd.DataFrame(rows_out)
    if not cells.empty:
        cells["wealth_err"] = (cells["wealth_model"] - cells["wealth_survey"]) / cells["income"]
        cells["own_err"] = cells["own_model"] - cells["own_survey"]
    return cells


def score(cells: pd.DataFrame) -> dict:
    return {
        "cells": len(cells),
        "countries": int(cells["iso3"].nunique()),
        "wealth_bias": float(cells["wealth_err"].mean()),
        "wealth_mae": float(cells["wealth_err"].abs().mean()),
        "own_bias_pp": float(100 * cells["own_err"].mean()),
        "own_mae_pp": float(100 * cells["own_err"].abs().mean()),
    }


def load_tables(store, us: bool = False) -> pd.DataFrame:
    """The survey tables: the HFCS - with Spain's and Finland's own surveys (the EFF,
    2002 on, whose 2011-2020 waves are Spain's HFCS waves; Statistics Finland's, 1987 on)
    in place of their HFCS rows - or (us) the SCF in the same layout."""
    path = store.folder / ("scf_tables.csv" if us else "hfcs_tables.csv")
    if not path.exists() and not us:
        path = Path(__file__).resolve().parents[1] / "reference" / "hfcs_tables.csv"
    tables = pd.read_csv(path)
    if us:
        return tables
    for name in NATIONAL_SURVEYS:
        national = store.folder / name
        if national.exists():
            survey = pd.read_csv(national)
            tables = pd.concat(
                [tables[~tables["iso3"].isin(set(survey["iso3"]))], survey], ignore_index=True
            )
    return with_gross_income(store, tables)


def with_gross_income(store, tables: pd.DataFrame) -> pd.DataFrame:
    """Gross household income (table I1) where a survey publishes only disposable
    income (I1N): grossed up with the model's own tax curve for the country at the
    income year's average wage (the data year's, moved by the wage index) and that
    year's tax level, as the household backtest does Italy's net pay (econsim.backtest)."""
    net = tables[tables["table"] == "I1N"]
    if net.empty:
        return tables
    history = pd.read_csv(store.folder / "eu_history.csv")
    reference = tables[(tables["table"] == "REF") & (tables["indicator"] == "income_year_mid")]
    income_year = reference.set_index(["iso3", "wave"])["value"]
    gross_rows = []
    for iso3, rows in net.groupby("iso3"):
        country_data = store.country(iso3)
        wages = history[(history["iso3"] == iso3) & (history["series"] == "wage")]
        wages = wages.set_index("year")["value"]
        base_year = int(str(country_data.average_wage.year or country_data.data_year)[:4])
        base_year = base_year if base_year in wages.index else int(wages.index.max())
        for wave, wave_rows in rows.groupby("wave"):
            year = int(income_year.get((iso3, wave), wave))
            year = min(max(year, int(wages.index.min())), int(wages.index.max()))
            average_wage = country_data.average_wage.value * wages[year] / wages[base_year]
            to_gross = gross_from_net_table(
                average_wage,
                country_data,
                past_tax_factors(history, iso3, year, country_data.data_year),
            )
            # a household's income split over two earners as the backtest's couples
            thousand = 1000.0
            net_income = wave_rows["value"].to_numpy(float) * thousand
            gross = to_gross(net_income * SPLIT) + to_gross(net_income * (1 - SPLIT))
            gross_rows.append(
                wave_rows.assign(table="I1", indicator="income_median", value=gross / thousand)
            )
    return pd.concat([tables, *gross_rows], ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--countries", nargs="*")
    parser.add_argument("--us", action="store_true", help="the same method on the SCF tables")
    parser.add_argument("--out")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-inheritances", action="store_true")
    args = parser.parse_args()
    store = DataStore()
    tables = load_tables(store, args.us)
    countries = ["USA"] if args.us else (args.countries or sorted(set(tables["iso3"]) - {"EA"}))
    simulated, tables_by_country = run(
        store, tables, countries, args.workers, inherit=not args.no_inheritances
    )
    cells = compare(simulated, tables_by_country)
    print(score(cells))
    pd.set_option("display.width", 200)
    print(cells.groupby("a0")[["wealth_err", "own_err"]].mean().round(3))
    print(cells.groupby("iso3")[["wealth_err", "own_err"]].mean().round(3).to_string())
    if args.out:
        cells.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
