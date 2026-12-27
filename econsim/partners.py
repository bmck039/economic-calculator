"""How often couples part: a partner's death or a divorce (the backtests draw them).

Death: the UN's life tables (params/mortality.csv, by country, sex, 5-year age group and
year; linear between the years kept). Divorce: divorces per 1,000 married couples by
country and year (params/divorce.csv), spread over ages as in the US (assumptions.
DIVORCE_BY_AGE: young couples part far more often, less so than they did).
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

from .assumptions import DIVORCE_BY_AGE, DIVORCE_BY_AGE_YEARS
from .params import PARAMS_FOLDER


class Parting(NamedTuple):
    age: int  # P1's age the year it happens
    leaving: int  # the earner who dies or leaves (0 or 1)
    by: str  # "death" or "divorce"
    keeps_home: bool  # after a divorce, the one followed keeps the home


@lru_cache(maxsize=1)
def _mortality() -> dict:
    table = pd.read_csv(PARAMS_FOLDER / "mortality.csv", comment="#")
    return {
        key: (
            np.sort(group["year"].unique()),
            np.sort(group["age_from"].unique()),
            group.pivot(index="year", columns="age_from", values="mx").sort_index().to_numpy(),
        )
        for key, group in table.groupby(["iso3", "sex"])
    }


@lru_cache(maxsize=1)
def _divorces() -> dict:
    table = pd.read_csv(PARAMS_FOLDER / "divorce.csv", comment="#")
    return {
        iso3: (group["year"].to_numpy(), group["rate"].to_numpy() / 1000)
        for iso3, group in table.groupby("iso3")
    }


@lru_cache(maxsize=None)  # drawn for every couple and year: the same few thousand values
def death_chance(iso3: str, sex: str, year: int, age: int) -> float:
    """The chance of dying within the year at this age (0 where the tables have no data)."""
    tables = _mortality().get((iso3, sex))
    if tables is None:
        return 0.0
    years, ages, rates = tables
    column = int(np.clip(np.searchsorted(ages, age, side="right") - 1, 0, len(ages) - 1))
    death_rate = np.interp(year, years, rates[:, column])
    return float(1 - np.exp(-death_rate))


@lru_cache(maxsize=None)
def divorce_chance(iso3: str, year: int, age: int) -> float:
    """The chance a married couple divorces within the year (heads of this age; the
    nearest year with data; 0 for a country without)."""
    series = _divorces().get(iso3)
    if series is None:
        return 0.0
    years, rates = series
    rate = float(np.interp(year, years, rates))
    weight = np.clip(
        (year - DIVORCE_BY_AGE_YEARS[0]) / (DIVORCE_BY_AGE_YEARS[1] - DIVORCE_BY_AGE_YEARS[0]),
        0.0,
        1.0,
    )
    for age_limit, then, now in DIVORCE_BY_AGE:
        if age < age_limit:
            return float(min(rate * ((1 - weight) * then + weight * now), 1.0))
    return 0.0


def parting_drawn(
    random: np.random.Generator, iso3: str, year0: int, age0: int, n_years: int
) -> Optional[Parting]:
    """When a couple (both age0 in year0; earner 0 a man, earner 1 a woman) parts within
    n_years, if it does: each year either may die, or they may divorce. After a divorce
    the one followed keeps the home half the time."""
    for t in range(1, n_years):
        year, age = year0 + t, age0 + t
        man, woman, divorce = (
            death_chance(iso3, "male", year, age),
            death_chance(iso3, "female", year, age),
            divorce_chance(iso3, year, age),
        )
        draw = random.random()
        if draw < man:
            return Parting(age, 0, "death", False)
        if draw < man + woman:
            return Parting(age, 1, "death", False)
        if draw < man + woman + divorce:
            return Parting(age, 1, "divorce", bool(random.random() < 0.5))
    return None
