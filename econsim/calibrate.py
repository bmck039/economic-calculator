"""How much a country's households save, in the model and in the national accounts.

A synthetic population of couples - heads aged 25-64, pay percentiles 25-75, with and
without children - is simulated for its first two years under today's conditions; its
aggregate saving rate (saving incl. mortgage principal and employer pension
contributions, over disposable income incl. those contributions) is compared with the
national accounts' household net saving rate. The fit uses what households PLAN to spend
(no cuts when money runs short): with the cuts, saving cannot fall much below zero, so a
level far too high still "fits" - every couple's spending is then cut instead. The same
model and behavioural parameters run everywhere (fitted in econsim.backtest on what US
couples actually accumulated); each country's spending is its own survey basket raised
to its own national accounts totals. This checks that the countries are comparable: a
model that saved far more in one country than its households do would make that country
look better.

    python -m econsim.calibrate [--countries USA DEU ...]
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from .data import DATA_FOLDER, DataStore
from .engine import simulate
from .model import Earner, Plan

AGES = (28, 38, 48, 58)
PERCENTILE_WEIGHTS = (("p25", 0.3), ("median", 0.4), ("p75", 0.3))
KIDS = ((None, None), "two")  # no children / two (born at 30 and 33)


def population_saving(country_data, us=None, **plan_options) -> dict:
    saving_total = income_total = 0.0
    rows = []
    for age in AGES:
        for pct, weight in PERCENTILE_WEIGHTS:
            if pct not in country_data.earnings and pct != "median":
                continue
            for kids in KIDS:
                child_ages = (None, None) if kids != "two" else (30, 33)
                plan = Plan(
                    country_data.iso3,
                    (Earner(age, pct), Earner(age, pct)),
                    horizon_age=age + 2,
                    child_ages=child_ages,
                    marriage_age=age,
                    buy_house_age=None,
                    **plan_options,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    years = simulate(plan, country_data, us).years
                year2 = years.iloc[1]
                saving = year2["saving"] + year2.get("employer_pension", 0.0)
                income = year2["net_income"] + year2.get("employer_pension", 0.0)
                saving_total += weight * saving
                income_total += weight * income
                rows.append((age, pct, kids, saving / income if income else np.nan))
    return {
        "rate": 100 * saving_total / income_total if income_total else float("nan"),
        "cells": rows,
    }


def fit_level(
    country_data,
    national: float,
    us=None,
    lowest: float = 0.7,
    highest: float = 2.0,
    tolerance: float = 0.25,
    **plan_options,
) -> tuple[float, float]:
    """Spending level (x the survey basket raised to national accounts) at which the
    population saves the national rate: secant on [lo, hi]."""

    def gap_to_national(level):
        return (
            population_saving(
                country_data, us, spending_level=level, budget_constraint=False, **plan_options
            )["rate"]
            - national
        )

    level_before, level_now = 1.0, 1.4
    gap_before, gap_now = gap_to_national(level_before), gap_to_national(level_now)
    for _ in range(6):
        if abs(gap_now) < tolerance or gap_now == gap_before:
            break
        level_next = min(
            max(level_now - gap_now * (level_now - level_before) / (gap_now - gap_before), lowest),
            highest,
        )
        level_before, gap_before, level_now, gap_now = (
            level_now,
            gap_now,
            level_next,
            gap_to_national(level_next),
        )
    return round(level_now, 3), round(gap_now + national, 2)


def _fit_one(args):
    data_folder, iso3, plan_options = args
    global _GROSS_FOLDER
    _GROSS_FOLDER = data_folder
    warnings.simplefilter("ignore")
    store = DataStore(data_folder)
    national = target(store, iso3)
    if national is None:
        return None
    country_data = store.country(iso3)
    level, saving_model = fit_level(
        country_data,
        national,
        store.us_params() if iso3 == "USA" else None,
        spending_fit=False,
        **plan_options,
    )
    return {
        "iso3": iso3,
        "spending_level": level,
        "saving_model": saving_model,
        "saving_national": national,
        "source": "fitted: a population of couples (25-64, pay percentiles 25-75, with "
        "and without children) saves the national accounts' household net saving rate "
        "(OECD; else Eurostat gross less the usual depreciation; at least 0%), on planned "
        "spending (before any cuts when money runs short); shared "
        "behaviour from the US backtest",
    }


def write_levels(data_folder, workers: int = 16, **plan_options) -> pd.DataFrame:
    """spending_level.csv for every country (run after the data build). kw: plan settings
    (for trying other behaviour)."""
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    Path(f"{data_folder}/spending_level.csv").unlink(missing_ok=True)  # fit from scratch
    countries = [i for i, _ in DataStore(data_folder).countries()]
    with ProcessPoolExecutor(workers) as pool:
        rows = [
            row
            for row in pool.map(_fit_one, [(data_folder, i, plan_options) for i in countries])
            if row
        ]
    levels = pd.DataFrame(rows)
    # each country as fitted (the 0% floor already tames national accounts that miss
    # informal income); countries without any saving rate take the median
    median_level = float(np.exp(np.log(levels["spending_level"]).median()))
    levels["level_fit"] = levels["spending_level"]
    have = set(levels["iso3"])
    extra = [
        {
            "iso3": i,
            "spending_level": round(median_level, 3),
            "level_fit": None,
            "saving_model": None,
            "saving_national": None,
            "source": "median of the countries with a national household saving rate",
        }
        for i in countries
        if i not in have
    ]
    levels = pd.concat([levels, pd.DataFrame(extra)], ignore_index=True)
    levels.to_csv(f"{data_folder}/spending_level.csv", index=False)
    return levels


SAVING_FLOOR = 0.0  # national accounts where households "dissave" (Greece, Bulgaria,
#                      Romania, Latvia) mostly miss informal and cross-border income: a
#                      working-age couple cannot run down savings for decades


def target(store, iso3: str):
    """Household net saving rate (%), latest year: OECD national accounts; else Eurostat's
    gross rate less the median gross-net gap of countries with both. Floored at 0."""
    snap = (
        store.snapshot[store.snapshot["iso3"] == iso3]
        if not store.snapshot.empty
        else store.snapshot
    )
    rate = None
    if "household_net_saving_rate" in snap and snap["household_net_saving_rate"].notna().any():
        rate = float(snap["household_net_saving_rate"].iloc[0])
    else:
        gross = _gross().get("CHE" if iso3 == "LIE" else iso3)
        gap = _gross().get("_gap")
        if gross is not None and gap is not None:
            rate = gross - gap
    return None if rate is None else max(rate, SAVING_FLOOR)


_GROSS: dict = {}


def _gross() -> dict:
    """Eurostat gross household saving rates (econ_long) and the median gross - net gap."""
    if not _GROSS:
        from pathlib import Path

        path = Path(_GROSS_FOLDER or DATA_FOLDER) / "econ_long.parquet"
        if path.exists():
            long = pd.read_parquet(path, columns=["iso3", "measure", "year", "value"])
            gross = (
                long[long["measure"] == "saving_rate_gross"]
                .dropna()
                .sort_values("year")
                .groupby("iso3")
                .tail(1)
                .set_index("iso3")["value"]
            )
            net = (
                long[long["measure"] == "saving_rate_net"]
                .dropna()
                .sort_values("year")
                .groupby("iso3")
                .tail(1)
                .set_index("iso3")["value"]
            )
            both = [i for i in gross.index if i in net.index]
            _GROSS.update({k: float(rate) for k, rate in gross.items()})
            if both:
                _GROSS["_gap"] = float(np.median([gross[i] - net[i] for i in both]))
        _GROSS.setdefault("_none", 0)
    return _GROSS


_GROSS_FOLDER = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--countries", nargs="*")
    args = parser.parse_args()
    store = DataStore()
    us = store.us_params()
    out = []
    for iso3, name in store.countries():
        if args.countries and iso3 not in args.countries:
            continue
        country_data = store.country(iso3)
        result = population_saving(country_data, us if iso3 == "USA" else None)
        out.append(
            {"iso3": iso3, "model": round(result["rate"], 1), "national": target(store, iso3)}
        )
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv("saving_check.csv", index=False)


if __name__ == "__main__":
    main()
