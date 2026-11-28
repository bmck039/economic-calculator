"""Backtest the simulation against what actually happened.

Start real households in a past survey (every couple in the Fed's SCF with the head aged
25-60, waves 2004-2022): their own ages, degree, children, wages, savings, retirement
accounts, home, mortgage and student debt. Run them through what actually happened
(econsim.history: prices of each cost, rents, home prices, mortgage rates, market returns,
deposit rates, unemployment) with their own generation's pay path (CPS ASEC: full-time pay
of their birth years and degree, year by year). Then compare with the SAME birth years in
the later waves: median wealth (financial assets + home equity - student debt) and the
share who own, by start wave x birth cohort (5 years) x degree.

Nothing here is compared with people of other generations: each cell is one cohort, as
the model predicted it from its starting point, against the same cohort surveyed later.

    python -m econsim.backtest [--sample 400] [--out report.md] [--calibrate]
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np
import pandas as pd

from .career import RANK_PERSISTENCE
from .data import DataStore
from .engine import simulate
from .history import from_table
from .model import Earner, Plan

WAVES = (2004, 2007, 2010, 2013, 2016, 2019, 2022)
AGES = (25, 60)
EDUCATION_OF_SCF = {
    1: "below_upper_secondary",
    2: "upper_secondary",
    3: "upper_secondary",
    4: "bachelor",
}
DEGREE_GROUP_OF_SCF = {1: "no_degree", 2: "no_degree", 3: "no_degree", 4: "degree"}
SPLIT = 0.6  # head's share of the couple's wages
MIN_CELL = 40  # households in a cell (model and survey) to compare it


def wealth(financial, retirement, home, mortgage, student_loans):
    """Financial assets (incl. retirement accounts) + home equity - student debt."""
    return financial + retirement + home - mortgage - student_loans


def survey_wealth(households: pd.DataFrame) -> pd.Series:
    return wealth(
        households["fin"], 0.0, households["houses"], households["mrthel"], households["edn_inst"]
    )


def _weighted_quantile(x, weights, quantile: float) -> float:
    x, weights = np.asarray(x, float), np.asarray(weights, float)
    if len(x) == 0:
        return float("nan")
    order = np.argsort(x)
    cumulative = np.cumsum(weights[order])
    return float(x[order][min(np.searchsorted(cumulative, cumulative[-1] * quantile), len(x) - 1)])


def _weighted_median(x, weights) -> float:
    return _weighted_quantile(x, weights, 0.5)


def _by_earnings(wealth, wage, weights) -> tuple[float, float]:
    """Median wealth of the bottom and top third by wages (weighted ranks)."""
    wealth, wage, weights = (np.asarray(values, float) for values in (wealth, wage, weights))
    order = np.argsort(wage, kind="stable")
    cumulative = np.cumsum(weights[order]) / weights.sum()
    bottom, top = order[cumulative <= 1 / 3], order[cumulative > 2 / 3]
    return _weighted_median(wealth[bottom], weights[bottom]), _weighted_median(
        wealth[top], weights[top]
    )


def _children_share(households: pd.DataFrame, n_children: int) -> dict:
    """age -> share of couples with at least k children (that wave, 7-year window)."""
    share_by_age = {}
    for age in range(20, 70):
        near_age = households["age"].between(age - 3, age + 3)
        share_by_age[age] = (
            float(
                np.average(
                    households.loc[near_age, "kids"] >= n_children,
                    weights=households.loc[near_age, "wgt"],
                )
            )
            if near_age.any()
            else 0.0
        )
    return share_by_age


class Backtest:
    def __init__(self, store, iso3: str = "USA"):
        self.store = store
        self.country_data = store.country(iso3)
        self.us = store.us_params()
        self.scf = pd.read_csv(store.folder / "scf_households.csv")
        self.cohort = self.country_data.cohort
        self.last = int(self.scf["year"].max())
        self._pay_growth_cache: dict = {}

    # ------------------------------------------------------------ cohort pay
    def pay_growth(self, group: str, age: int, wave: int, years: int) -> np.ndarray:
        """Nominal wage income of this cohort's couples (same birth years +-2, same degree
        group), wave by wave in the SCF (incl. those who stopped working), year t vs 0;
        log-linear between waves (every 3 years)."""
        key = (group, age, wave)
        if key in self._pay_growth_cache:
            growth = self._pay_growth_cache[key]
            return growth[:years]
        scf = self.scf
        birth_year = wave - age
        pay_by_wave = {}
        for survey_wave in sorted(scf["year"].unique()):
            if survey_wave < wave:
                continue
            cohort_rows = scf[
                (scf["year"] == survey_wave)
                & (scf["edcl"].map(DEGREE_GROUP_OF_SCF) == group)
                & (scf["year"] - scf["age"]).between(birth_year - 2, birth_year + 2)
            ]
            if len(cohort_rows) >= 30:
                pay_by_wave[survey_wave] = _weighted_median(
                    cohort_rows["wageinc"], cohort_rows["wgt"]
                )
        waves = sorted(pay_by_wave)
        out = []
        for t in range(years):
            year = wave + t
            before = max(
                [survey_wave for survey_wave in waves if survey_wave <= year], default=None
            )
            after = min(
                [survey_wave for survey_wave in waves if survey_wave >= year], default=None
            )
            if before is None or pay_by_wave.get(before, 0) <= 0:
                out.append(out[-1] if out else 1.0)
                continue
            if after is None or after == before or pay_by_wave[after] <= 0:
                pay = pay_by_wave[before]
            else:
                pay = np.exp(
                    np.log(pay_by_wave[before])
                    + (np.log(pay_by_wave[after]) - np.log(pay_by_wave[before]))
                    * (year - before)
                    / (after - before)
                )
            out.append(pay)
        growth = np.array(out) / out[0] if out and out[0] > 0 else np.ones(years)
        # SCF incomes are for the year before the survey: shift by one year
        growth = (
            np.concatenate([[1.0], growth[:-1] * (growth[1] if len(growth) > 1 else 1.0)])
            if len(growth) > 1
            else growth
        )
        self._pay_growth_cache[key] = growth
        return growth[:years]

    def households(self, wave: int, sample: Optional[int], seed: int = 0) -> pd.DataFrame:
        households = self.scf[(self.scf["year"] == wave) & self.scf["age"].between(*AGES)].copy()
        if sample and len(households) > sample:  # a random subset, keeping the survey weights
            households = households.sample(sample, random_state=seed)
        return households

    def plan_for(
        self,
        household,
        wave: int,
        share_one_child: dict,
        share_two_children: dict,
        cell_median: float,
        random: np.random.Generator,
        **plan_options,
    ) -> tuple[Plan, int]:
        age = int(household.age)
        education = EDUCATION_OF_SCF[int(household.edcl)]
        years = self.last - wave + 1
        growth = self.pay_growth(DEGREE_GROUP_OF_SCF[int(household.edcl)], age, wave, years)
        # this couple's wages (last calendar year, moved to the wave year by the cohort's
        # growth) - their distance from the typical couple fades as ranks do
        wages0 = float(household.wageinc) * (growth[1] if len(growth) > 1 else 1.0) ** 0.5
        log_distance = (
            np.log(max(wages0, 1.0) / cell_median) if wages0 > 0 and cell_median > 0 else 0.0
        )
        path = [
            cell_median * growth[t] * np.exp(log_distance * RANK_PERSISTENCE**t)
            if wages0 > 0
            else 0.0
            for t in range(years)
        ]
        # children: those they have (ages spread), and births at the rate couples of
        # their age have them
        kids = int(min(household.kids, 2))
        births = [age - min(max(age - 28 - 3 * i, 0), 17) for i in range(kids)]
        for n_children in (1, 2):
            if kids < n_children and age < 40:
                children_share = share_one_child if n_children == 1 else share_two_children
                birth_chance = max(
                    children_share.get(age + 5, 0) - children_share.get(age, 0), 0
                ) / max(1 - children_share.get(age, 0), 1e-6)
                if random.random() < birth_chance:
                    births.append(age + 2 + 3 * (n_children - 1 - kids))
                    kids += 1
        births = sorted(births)[:2] + [None] * (2 - min(len(births), 2))
        own = float(household.houses) > 0
        earners = [
            Earner(age, education=education, pay_path=tuple(pay * split for pay in path))
            for split in (SPLIT, 1 - SPLIT)
        ]
        birth_chance = Plan(
            self.country_data.iso3,
            (earners[0], earners[1]),
            start_year=wave,
            horizon_age=age + years - 1,
            marriage_age=age,
            child_ages=tuple(births),
            buy_house_age=age,
            own_home=own,
            home_value_now=float(household.houses) if own else None,
            mortgage_now=float(household.mrthel) if own else None,
            starting_savings=max(float(household.fin) - float(household.retqliq), 0.0),
            starting_retirement=float(household.retqliq),
            student_loan=float(household.edn_inst),
            student_loan_rate=6.8,
            career_model=False,
            cohort_effects="off",
            typical_student_debt=False,
            **plan_options,
        )
        return birth_chance, years

    def run(
        self, sample: Optional[int] = 400, waves=WAVES, workers: int = 16, **plan_options
    ) -> pd.DataFrame:
        """One row per household x later wave: model wealth and ownership."""
        jobs = []
        for wave in waves:
            if wave >= self.last:
                continue
            households = self.households(wave, sample, seed=wave)
            wave_households = self.scf[self.scf["year"] == wave]
            share_one_child, share_two_children = (
                _children_share(wave_households, 1),
                _children_share(wave_households, 2),
            )
            random = np.random.default_rng(wave)
            for household in households.itertuples(index=False):
                cell = wave_households[
                    (wave_households["age"].between(household.age - 3, household.age + 3))
                    & (
                        wave_households["edcl"].map(DEGREE_GROUP_OF_SCF)
                        == DEGREE_GROUP_OF_SCF[int(household.edcl)]
                    )
                    & (wave_households["wageinc"] > 0)
                ]
                cell_median = (
                    _weighted_median(cell["wageinc"], cell["wgt"])
                    if len(cell)
                    else float(household.wageinc)
                )
                plan, years = self.plan_for(
                    household,
                    wave,
                    share_one_child,
                    share_two_children,
                    cell_median,
                    random,
                    **plan_options,
                )
                jobs.append(
                    (plan, wave, int(household.age), int(household.edcl), float(household.wgt))
                )
        if workers and workers > 1:
            with ProcessPoolExecutor(
                workers, initializer=_start_worker, initargs=(self.store.folder,)
            ) as pool:
                results = list(pool.map(_one, jobs, chunksize=8))
        else:
            _start_worker(self.store.folder)
            results = [_one(j) for j in jobs]
        return pd.DataFrame([row for result in results for row in result])

    # ------------------------------------------------------------ compare
    def compare(self, simulated: pd.DataFrame, min_model: int = MIN_CELL) -> pd.DataFrame:
        """Cells: start wave x 5-year birth cohort x degree group, at each later wave."""
        scf = self.scf.copy()
        scf["birth"] = scf["year"] - scf["age"]
        scf["group"] = scf["edcl"].map(DEGREE_GROUP_OF_SCF)
        scf["w"] = survey_wealth(scf)
        simulated = simulated.copy()
        simulated["birth"] = simulated["wave"] - simulated["age0"]
        rows_out = []
        for (start_wave, survey_year, group), rows in simulated.groupby(["wave", "year", "group"]):
            for birth_from in range(
                int(rows["birth"].min()) // 5 * 5, int(rows["birth"].max()) + 1, 5
            ):
                model_cell = rows[rows["birth"].between(birth_from, birth_from + 4)]
                survey_cell = scf[
                    (scf["year"] == survey_year)
                    & (scf["group"] == group)
                    & scf["birth"].between(birth_from, birth_from + 4)
                ]
                if len(model_cell) < min_model or len(survey_cell) < MIN_CELL:
                    continue
                wage_income = _weighted_median(
                    survey_cell.loc[survey_cell["wageinc"] > 0, "wageinc"],
                    survey_cell.loc[survey_cell["wageinc"] > 0, "wgt"],
                )
                rows_out.append(
                    {
                        "wave": start_wave,
                        "year": survey_year,
                        "h": survey_year - start_wave,
                        "group": group,
                        "income": wage_income,
                        "birth": birth_from,
                        "age": survey_year - birth_from - 2,
                        "n_model": len(model_cell),
                        "n_survey": len(survey_cell),
                        "wealth_model": _weighted_median(model_cell["wealth"], model_cell["wgt"]),
                        "wealth_survey": _weighted_median(survey_cell["w"], survey_cell["wgt"]),
                        "fin_model": _weighted_median(model_cell["fin"], model_cell["wgt"]),
                        "fin_survey": _weighted_median(survey_cell["fin"], survey_cell["wgt"]),
                        "heq_model": _weighted_median(model_cell["home_eq"], model_cell["wgt"]),
                        "heq_survey": _weighted_median(
                            survey_cell["houses"] - survey_cell["mrthel"], survey_cell["wgt"]
                        ),
                        "own_model": float(
                            np.average(model_cell["owned"], weights=model_cell["wgt"])
                        ),
                        "own_survey": float(
                            np.average(survey_cell["houses"] > 0, weights=survey_cell["wgt"])
                        ),
                        "p25_model": _weighted_quantile(
                            model_cell["wealth"], model_cell["wgt"], 0.25
                        ),
                        "p25_survey": _weighted_quantile(
                            survey_cell["w"], survey_cell["wgt"], 0.25
                        ),
                        "p75_model": _weighted_quantile(
                            model_cell["wealth"], model_cell["wgt"], 0.75
                        ),
                        "p75_survey": _weighted_quantile(
                            survey_cell["w"], survey_cell["wgt"], 0.75
                        ),
                        **dict(
                            zip(
                                ("low_model", "high_model"),
                                _by_earnings(
                                    model_cell["wealth"], model_cell["wage"], model_cell["wgt"]
                                ),
                            )
                        ),
                        **dict(
                            zip(
                                ("low_survey", "high_survey"),
                                _by_earnings(
                                    survey_cell["w"], survey_cell["wageinc"], survey_cell["wgt"]
                                ),
                            )
                        ),
                    }
                )
        cells = pd.DataFrame(rows_out)
        if not cells.empty:
            # in years of the cohort's median wages (log errors explode near zero)
            cells["wealth_err"] = (cells["wealth_model"] - cells["wealth_survey"]) / cells[
                "income"
            ]
            cells["own_err"] = cells["own_model"] - cells["own_survey"]
            for k in ("p25", "p75", "low", "high"):
                cells[f"{k}_err"] = (cells[f"{k}_model"] - cells[f"{k}_survey"]) / cells["income"]
        return cells


_STORE = None


def _start_worker(data_folder):
    global _STORE
    warnings.simplefilter("ignore")
    _STORE = DataStore(data_folder)
    _STORE._backtest_country = _STORE.country("USA")
    _STORE._backtest_history_table = pd.read_csv(_STORE.folder / "us_history.csv")
    _STORE._backtest_history = {}


def _one(job):
    plan, wave, age0, education_class, weight = job
    country_data = _STORE._backtest_country
    if wave not in _STORE._backtest_history:
        _STORE._backtest_history[wave] = from_table(
            _STORE._backtest_history_table, wave, country_data.data_year
        )
    history = _STORE._backtest_history[wave]
    try:
        result = simulate(plan, country_data, _STORE.us_params(), history=history)
    except Exception:  # noqa: BLE001 - a failed household is reported as missing
        return []
    years = result.years
    out = []
    for survey_wave in range(wave + 3, int(years["year"].max()) + 1, 3):
        row = years[years["year"] == survey_wave]
        if row.empty:
            continue
        x = row.iloc[0]
        out.append(
            {
                "wave": wave,
                "year": survey_wave,
                "age0": age0,
                "group": DEGREE_GROUP_OF_SCF[education_class],
                "wgt": weight,
                "owned": bool(x["owned"]),
                "wage": x["gross"],
                "fin": x["liquid"] + x["retirement_account"],
                "home_eq": x["home_value"] - x["mortgage_balance"],
                "wealth": wealth(
                    x["liquid"],
                    x["retirement_account"],
                    x["home_value"],
                    x["mortgage_balance"],
                    x["student_loan_balance"],
                ),
            }
        )
    return out


def score(cells: pd.DataFrame) -> dict:
    """Errors over all cells: wealth in years of the cohort's median wages, ownership
    in percentage points; weighted by the smaller cell size."""
    weights = np.minimum(cells["n_model"], cells["n_survey"])
    return {
        "cells": len(cells),
        "wealth_bias": float(np.average(cells["wealth_err"], weights=weights)),
        "wealth_mae": float(np.average(cells["wealth_err"].abs(), weights=weights)),
        "own_bias_pp": float(100 * np.average(cells["own_err"], weights=weights)),
        "own_mae_pp": float(100 * np.average(cells["own_err"].abs(), weights=weights)),
        **{
            f"{k}_bias": float(np.average(cells[f"{k}_err"], weights=weights))
            for k in ("p25", "p75", "low", "high")
            if f"{k}_err" in cells
        },
        # the spread within cells: 25th and 75th percentiles, bottom and top third
        # by wages
        "spread_mae": float(
            np.mean(
                [
                    np.average(cells[f"{k}_err"].abs(), weights=weights)
                    for k in ("p25", "p75", "low", "high")
                    if f"{k}_err" in cells
                ]
                or [np.nan]
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=400)
    parser.add_argument("--out")
    args = parser.parse_args()
    backtest = Backtest(DataStore())
    cells = backtest.compare(backtest.run(args.sample))
    print(score(cells))
    print(cells.groupby(["group", "h"])[["wealth_err", "own_err"]].mean().round(3))
    if args.out:
        cells.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
