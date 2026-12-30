"""How often couples part: a partner's death or a divorce (the backtests draw them).

Death: the UN's life tables (params/mortality.csv, by country, sex, 5-year age group and
year; linear between the years kept), scaled for an adult's education where life
expectancy by education is measured (params/mortality_education.csv): each level's death
rates are the table's times one factor, the one with which the table gives that level's
life expectancy (relative to the country's total, where that is published too).
Divorce: divorces per 1,000 married couples by country and year (params/divorce.csv),
spread over ages as in the US (assumptions.DIVORCE_BY_AGE: young couples part far more
often, less so than they did), and scaled for a couple's education where how often
marriages part by education is measured (params/divorce_education.csv: each level's
hazard over the married average of its birth cohort, so the national rate stays).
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


@lru_cache(maxsize=1)
def _divorce_factors() -> dict:
    table = pd.read_csv(PARAMS_FOLDER / "divorce_education.csv", comment="#")
    return {
        key: (group["birth_year"].to_numpy(), group["factor"].to_numpy())
        for key, group in table.sort_values("birth_year").groupby(["iso3", "education"])
    }


@lru_cache(maxsize=None)
def divorce_factor(iso3: str, education: str | None, birth_year: int) -> float:
    """How much more (or less) often a couple of this education (model.EDUCATION; a
    degree is tertiary) parts than the married couples of its birth cohort on average:
    the measured cohorts' factors, linear between them and held beyond (1 where not
    measured)."""
    if education is None:
        return 1.0
    group = (
        "tertiary"
        if education in DEGREE
        else "below_upper_secondary"
        if education == "below_upper_secondary"
        else "upper_secondary"
    )
    measured = _divorce_factors().get((iso3, group))
    if measured is None:
        return 1.0
    return float(np.interp(birth_year, *measured))


@lru_cache(maxsize=None)  # drawn for every couple and year: the same few thousand values
def death_chance(iso3: str, sex: str, year: int, age: int, education: str | None = None) -> float:
    """The chance of dying within the year at this age (0 where the tables have no data),
    for an adult of this education (model.EDUCATION; None: everyone)."""
    death_rate = _death_rate(iso3, sex, year, age)
    if education is not None:
        death_rate *= mortality_factor(iso3, sex, education, year)
    return float(1 - np.exp(-death_rate))


def _death_rate(iso3: str, sex: str, year: int, age: int) -> float:
    tables = _mortality().get((iso3, sex))
    if tables is None:
        return 0.0
    years, ages, rates = tables
    column = int(np.clip(np.searchsorted(ages, age, side="right") - 1, 0, len(ages) - 1))
    return float(np.interp(year, years, rates[:, column]))


@lru_cache(maxsize=1)
def _by_education() -> dict:
    table = pd.read_csv(PARAMS_FOLDER / "mortality_education.csv", comment="#")
    return {
        key: (
            group["year"].to_numpy(float),
            group["value"].to_numpy(float),
            group["measure"].iloc[0],
        )
        for key, group in table.sort_values("year").groupby(["iso3", "sex", "education"])
    }


FIRST_AGE, LAST_AGE = 25, 110  # life expectancy at 25 (to the oldest age)
DEGREE = {"bachelor", "master_plus"}  # a BA or more (the US figures' split)


def _group(iso3: str, sex: str, education: str) -> str | None:
    """The measured group an education falls in: with or without a BA (US), or its
    ISCED level (Eurostat); None where the country has no figures."""
    groups = {key[2] for key in _by_education() if key[:2] == (iso3, sex)}
    if "degree" in groups:
        return "degree" if education in DEGREE else "no_degree"
    if education == "below_upper_secondary":
        return "below_upper_secondary" if "below_upper_secondary" in groups else None
    if education == "upper_secondary":
        return "upper_secondary" if "upper_secondary" in groups else None
    return "tertiary" if "tertiary" in groups else None


@lru_cache(maxsize=None)  # the bisection weighs the same year's rates sixty times
def _death_rates_from(iso3: str, sex: str, year: int) -> tuple[float, ...]:
    """The table's death rates in the year, at each age from FIRST_AGE to LAST_AGE."""
    return tuple(_death_rate(iso3, sex, year, age) for age in range(FIRST_AGE, LAST_AGE))


def _years_lived(iso3: str, sex: str, year: int, factor: float, to_age: int) -> float:
    """Years a 25-year-old lives to `to_age`, with the table's death rates x factor."""
    alive, years = 1.0, 0.0
    rates = _death_rates_from(iso3, sex, year)
    for age in range(FIRST_AGE, to_age):
        dying = 1 - np.exp(-factor * rates[age - FIRST_AGE])
        years += alive * (1 - dying / 2)
        alive *= 1 - dying
    return years


def _factor_for(iso3: str, sex: str, year: int, target: float, measure: str) -> float:
    """The death-rate factor with which the table gives `target` years (bisection)."""
    to_age = 85 if measure == "e25_85" else LAST_AGE
    low, high = 0.05, 20.0
    for _ in range(60):
        middle = (low * high) ** 0.5
        if _years_lived(iso3, sex, year, middle, to_age) > target:
            low = middle
        else:
            high = middle
    return (low * high) ** 0.5


@lru_cache(maxsize=None)
def mortality_factor(iso3: str, sex: str, education: str, year: int) -> float:
    """How much more (or less) often an adult of this education dies than the life table
    says, in this year (1 where unmeasured): solved in each year measured, against that
    year's table, and linear between them (outside them: the nearest)."""
    group = _group(iso3, sex, education)
    if group is None or not _mortality().get((iso3, sex)):
        return 1.0
    years, factors = _measured_factors(iso3, sex, group)
    return float(np.interp(year, years, factors))


def warm_mortality_factors(countries) -> None:
    """Solve the death-rate factors of every education measured in these countries once,
    before worker processes fork from this one (each would solve them again)."""
    for key in _by_education():
        if key[0] in countries and key[2] != "total":
            _measured_factors(*key)


@lru_cache(maxsize=None)
def _measured_factors(iso3: str, sex: str, group: str) -> tuple[np.ndarray, np.ndarray]:
    years, values, measure = _by_education()[(iso3, sex, group)]
    factors = np.array(
        [_factor_for(iso3, sex, int(y), value, measure) for y, value in zip(years, values)]
    )
    total = _by_education().get((iso3, sex, "total"))
    if total is not None:  # relative to the country's own total: its average stays the UN's
        total_years, total_values, total_measure = total
        factors /= np.array(
            [
                _factor_for(
                    iso3,
                    sex,
                    int(y),
                    float(np.interp(y, total_years, total_values)),
                    total_measure,
                )
                for y in years
            ]
        )
    return years, factors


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
    random: np.random.Generator,
    iso3: str,
    year0: int,
    age0: int,
    n_years: int,
    education: str | None = None,
    quantile: Optional[float] = None,
) -> Optional[Parting]:
    """When a couple (both age0 in year0, of this education; earner 0 a man, earner 1 a
    woman) parts within n_years, if it does: each year either may die, or they may
    divorce (as often as couples of their education and cohort: divorce_factor). After
    a divorce the one followed keeps the home half the time. Given a quantile (0-1), the
    couple parts in the year the chance of having parted passes it - for a group of
    couples given quantiles spread evenly, as many part as the chances say."""
    factor = divorce_factor(iso3, education, year0 - age0)
    together = 1.0  # the chance of being together still, for a quantile
    for t in range(1, n_years):
        year, age = year0 + t, age0 + t
        man, woman, divorce = (
            death_chance(iso3, "male", year, age, education),
            death_chance(iso3, "female", year, age, education),
            divorce_chance(iso3, year, age) * factor,
        )
        if quantile is not None:
            parting = man + woman + divorce
            if quantile >= 1 - together * (1 - parting):
                together *= 1 - parting
                continue
            # where in this year's chances the quantile falls: which way they part
            within = (quantile - (1 - together)) / together
            if within < man:
                return Parting(age, 0, "death", False)
            if within < man + woman:
                return Parting(age, 1, "death", False)
            return Parting(age, 1, "divorce", bool(within - man - woman < 0.5 * divorce))
        draw = random.random()
        if draw < man:
            return Parting(age, 0, "death", False)
        if draw < man + woman:
            return Parting(age, 1, "death", False)
        if draw < man + woman + divorce:
            return Parting(age, 1, "divorce", bool(random.random() < 0.5))
    return None
