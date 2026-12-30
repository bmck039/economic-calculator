"""Backtest leaving home against what actually happened, person by person.

Young adults a survey found living with their parents - aged 24-26, in work - start where
it found them: their age, degree and pay. They live through what actually happened in
their country (econsim.history), planning with what they could expect at the time, and
each year weigh moving out (econsim.engine: the rent they save at home against a home of
their own, Plan.independence_value). Some pair up first, as often as their cohort's
singles did (econsim.backtest.CohortCoupling), and leave with their partner. The share of
the cohort still at home is compared with the SAME birth years in every later survey:
the share the survey found at home at the start, times the share of those followed who
have not left.

Surveys
  USA: CPS ASEC 2003-2025 (us_young_adults: the reference person's own children), started
       in the SCF's waves (the coupling chances are the SCF's)
  ITA: Bank of Italy SHIW 1989-2022 (shiw_young_adults: the head's children); net pay
       grossed up with the model's Italian tax curve

Pay: each one's later pay is the median of its cohort's young adults in work (same birth
years, degree group; log-linear between surveys) times its own distance from that median,
fading as ranks do, and its own luck (as econsim.backtest).

    python -m econsim.leaving [--countries USA ITA] [--sample 200]
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from typing import Optional

import numpy as np
import pandas as pd

from .backtest import (
    _FORKING,
    _WORKER,
    DEGREE_GROUP_OF_EDCL,
    EDUCATION_OF_EDCL,
    OLDEST_AGE,
    RANK_PERSISTENCE,
    YOUNG_ADULTS,
    Backtest,
    CohortPay,
    _prepared,
    _report_failed,
    _standing_for,
    _start_worker,
    luck,
)
from .data import DataStore
from .engine import simulate_columns
from .history import from_table
from .model import Earner, Plan

START_AGES = (24, 26)  # ages at which those living with their parents are followed
YEARS_FOLLOWED = 12  # compared with the surveys up to this many years later
MIN_STARTERS = 20  # people followed in a cell to compare it
MIN_SURVEYED = 40  # people surveyed in a cell to compare it
BIRTH_BAND = 3  # birth years in a cell


class LeavingHome:
    def __init__(self, store: DataStore, iso3: str = "USA"):
        self.store, self.iso3 = store, iso3
        self.backtest = Backtest(store, iso3)
        self.young = YOUNG_ADULTS[iso3](store)
        self.survey_years = sorted(int(year) for year in self.young["year"].unique())
        # the waves it starts in: the household survey's (whose singles' coupling it
        # uses) that the young adults' survey covers
        self.waves = [
            int(wave)
            for wave in self.backtest.waves
            if wave in self.survey_years and wave < self.survey_years[-1]
        ]
        # pay: the median of a cohort's young adults (all, as one "type")
        self.cohort_pay = CohortPay(self.young.assign(type="single"))
        self._drawn_jobs: dict = {}

    def start_people(self, wave: int, sample: Optional[int], seed: int) -> pd.DataFrame:
        young = self.young
        people = young[
            (young["year"] == wave)
            & young["age"].between(*START_AGES)
            & young["at_parents"].astype(bool)
            & (young["wages"] > 0)
        ]
        if sample and len(people) > sample:
            people = _standing_for(people.sample(sample, random_state=seed), people)
        return people

    def plan_for(self, person, wave: int, random: np.random.Generator) -> Plan:
        backtest = self.backtest
        age, edcl = int(person.age), int(person.edcl)
        group, education = DEGREE_GROUP_OF_EDCL[edcl], EDUCATION_OF_EDCL[edcl]
        n_years = min(YEARS_FOLLOWED, self.survey_years[-1] - wave) + 1
        birth = wave - age
        # pay is for the calendar year before the survey: the start year is the wave's
        cohort = self.cohort_pay.path(
            group, "single", birth, wave - 1, n_years + 1, working_only=True
        )[1:]
        relative = backtest.unemployment_relative.get(edcl)
        unemployment = np.array(
            [
                backtest.unemployment_by_year.get(wave + t, 0.05)
                * (relative[min(age + t, OLDEST_AGE)] if relative is not None else 1.0)
                for t in range(n_years)
            ]
        ).clip(0.0, 1.0)
        wages0 = float(person.wages)
        distance = np.log(wages0 / cohort[0]) if cohort[0] > 0 else 0.0
        fading = np.exp(distance * RANK_PERSISTENCE ** np.arange(n_years))
        pay = cohort * fading * luck(random, unemployment, backtest.replacement)
        seen = self.cohort_pay.seen_rise(group, "single", birth, wave - 1, n_years)
        expected = (
            seen
            * np.exp(distance * (RANK_PERSISTENCE ** np.arange(n_years) - 1))
            * backtest.wage_trend(wave) ** np.arange(n_years)
        )
        joins = backtest.cohort_coupling.joins_drawn(random, group, wave, age, n_years, education)
        # a home family lends it to go to, or hands it (where measured)
        home_options, _ = backtest.homes_from_family(
            person, random, False, True, (), wave, n_years
        )
        return Plan(
            self.iso3,
            (
                Earner(
                    age,
                    education=education,
                    pay_path=tuple(pay),
                    expected_pay_path=tuple(expected),
                ),
                Earner(
                    age,
                    education=education,
                    pay_path=tuple(pay),
                    expected_pay_path=tuple(expected),
                ),
            ),
            start_year=wave,
            horizon_age=age + n_years - 1,
            marriage_age=None if joins is None else age + joins,
            single=joins is None,
            partner_joins_age=None if joins is None else age + joins,
            primary_parent=0,
            child_ages=(None, None),
            with_parents=True,
            own_home=False,
            starting_savings=0.0,
            starting_retirement=0.0,
            student_loan=0.0,
            career_model=False,
            cohort_effects="off",
            unemployment_risk=False,  # the years out of work are drawn
            typical_student_debt=False,
            price_outlook="cpi",
            home_buying="when_it_pays",
            buy_house_age=age,
            renter_move_phase=float(random.random()),
            **home_options,
            **backtest.family_expected(group, wave, age, education, 0),
        )

    def _jobs(self, sample: Optional[int], waves: tuple) -> list:
        key = (sample, waves)
        if key not in self._drawn_jobs:
            jobs = []
            for wave in waves:
                random = np.random.default_rng(int(wave) + 1)
                for person in self.start_people(wave, sample, seed=int(wave)).itertuples(
                    index=False
                ):
                    jobs.append(
                        (
                            self.plan_for(person, wave, random),
                            wave,
                            int(person.age),
                            DEGREE_GROUP_OF_EDCL[int(person.edcl)],
                            float(person.wgt),
                        )
                    )
            self._drawn_jobs[key] = jobs
        return self._drawn_jobs[key]

    def run(
        self, sample: Optional[int] = 200, waves=None, workers: int = 16, **plan_options
    ) -> pd.DataFrame:
        """One row per person x later survey year: whether it still lives at home."""
        jobs = self._jobs(sample, tuple(waves or self.waves))
        follow = partial(_one, plan_options=plan_options, survey_years=self.survey_years)
        initargs = (str(self.store.folder), self.iso3)
        _prepared(self.store, self.iso3, sorted({job[1] for job in jobs}))
        if workers and workers > 1:
            with ProcessPoolExecutor(
                workers, mp_context=_FORKING, initializer=_start_worker, initargs=initargs
            ) as pool:
                results = list(pool.map(follow, jobs, chunksize=4))
        else:
            _start_worker(*initargs)
            results = [follow(job) for job in jobs]
        _report_failed(results, f"{self.iso3} leaving home")
        return pd.DataFrame([row for result in results if result for row in result])

    def compare(self, followed: pd.DataFrame) -> pd.DataFrame:
        """Cells: start wave x later survey year x birth years (BIRTH_BAND) x degree
        group: the share living with their parents, in the model (the share the survey
        found at home at the start, times the share of those followed still at home)
        and in the survey."""
        young = self.young.assign(
            birth=self.young["year"] - self.young["age"],
            group=self.young["edcl"].map(DEGREE_GROUP_OF_EDCL),
        )
        followed = followed.assign(birth=followed["wave"] - followed["age0"])
        rows = []
        for (wave, year, group), people in followed.groupby(["wave", "year", "group"]):
            for birth_from in range(
                int(people["birth"].min()), int(people["birth"].max()) + 1, BIRTH_BAND
            ):
                cell = people[people["birth"].between(birth_from, birth_from + BIRTH_BAND - 1)]
                if len(cell) < MIN_STARTERS:
                    continue
                cohort = young[
                    (young["group"] == group)
                    & young["birth"].between(birth_from, birth_from + BIRTH_BAND - 1)
                ]
                then, later = cohort[cohort["year"] == wave], cohort[cohort["year"] == year]
                if len(then) < MIN_SURVEYED or len(later) < MIN_SURVEYED:
                    continue
                home_then = float(np.average(then["at_parents"], weights=then["wgt"]))
                staying = float(np.average(cell["at_parents"], weights=cell["wgt"]))
                rows.append(
                    {
                        "country": self.iso3,
                        "wave": wave,
                        "year": year,
                        "h": year - wave,
                        "group": group,
                        "birth": birth_from,
                        "age": year - birth_from - (BIRTH_BAND - 1) / 2,
                        "n_model": len(cell),
                        "n_survey": len(later),
                        "home_then": home_then,
                        "home_model": home_then * staying,
                        "home_survey": float(
                            np.average(later["at_parents"], weights=later["wgt"])
                        ),
                    }
                )
        cells = pd.DataFrame(rows)
        if not cells.empty:
            cells["home_err"] = cells["home_model"] - cells["home_survey"]
        return cells


def score(cells: pd.DataFrame) -> dict:
    """The share living at home: bias and mean absolute error (percentage points),
    weighted by the smaller cell size."""
    weights = np.minimum(cells["n_model"], cells["n_survey"])
    return {
        "cells": len(cells),
        "home_bias_pp": float(100 * np.average(cells["home_err"], weights=weights)),
        "home_mae_pp": float(100 * np.average(cells["home_err"].abs(), weights=weights)),
    }


def _one(job, plan_options: dict | None = None, survey_years=()) -> list[dict]:
    plan, wave, age0, group, weight = job
    if plan_options:
        plan = replace(plan, **plan_options)
    country_data, histories = _WORKER["country"], _WORKER["histories"]
    if wave not in histories:
        histories[wave] = from_table(
            _WORKER["table"],
            wave,
            country_data.data_year,
            iso3=None if _WORKER["iso3"] == "USA" else _WORKER["iso3"],
        )
    try:
        years = simulate_columns(
            plan, country_data, ("year", "at_parents"), _WORKER["us"], history=histories[wave]
        ).set_index("year")
    except Exception:  # noqa: BLE001 - a failed person is reported as missing
        return None
    return [
        {
            "wave": wave,
            "year": year,
            "age0": age0,
            "group": group,
            "wgt": weight,
            # at home at the survey (fieldwork early in the year): through the year before
            "at_parents": bool(years.loc[year - 1, "at_parents"]),
        }
        for year in survey_years
        if year > wave and year - 1 in years.index
    ]


def main():
    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--countries", nargs="+", default=["USA", "ITA"])
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--out")
    args = parser.parse_args()
    store = DataStore()
    all_cells = []
    for iso3 in args.countries:
        leaving = LeavingHome(store, iso3)
        cells = leaving.compare(leaving.run(args.sample))
        all_cells.append(cells)
        print(iso3, {name: round(value, 2) for name, value in score(cells).items()})
        print(
            cells.groupby(pd.cut(cells["age"], [24, 27, 30, 33, 40]), observed=True)[
                ["home_model", "home_survey"]
            ]
            .mean()
            .round(3)
        )
    if args.out:
        pd.concat(all_cells).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
