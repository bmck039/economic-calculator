"""Backtest the simulation against what actually happened, household by household.

Real households from a past wealth survey - couples and people living alone, heads aged
25-60 - start where the survey found them: their ages, degree, children, wages, savings,
retirement accounts, home, mortgage and student debt. They then live through what actually
happened in their country (econsim.history: prices of each cost, wages, rents, home prices,
mortgage rates, market returns, deposit rates, unemployment), planning their spending with
what they could expect at the time (econsim.consumption), and are compared with the SAME
birth years in every later wave of the survey: median wealth (financial assets + home
equity - debts) in years of the cohort's median wages, the 25th and 75th percentiles, the
bottom and top third by wages, and the share owning their home - by start wave x 5-year
birth cohort x degree x household type. Nothing is compared with another generation.

Surveys
  USA: Federal Reserve - 1962 SFCC (as "1963"), 1983 SCF, SCF 1989-2025 (every 3 years)
  ITA: Bank of Italy SHIW, 1989-2022 (every 2-4 years); net pay grossed up with the
       model's own Italian tax curve

Pay (variant "actual"): each household's later pay is its cohort's median in the later
waves (same birth years, degree, household type; log-linear between waves) times its own
distance from that median - which fades as the persistent part of earnings does
(econsim.career.RANK_PERSISTENCE) - and its own random luck: lasting and passing shocks and
years out of work at the national unemployment rate of the time, scaled by how often
their education level is out of work (econsim.assumptions; one
fixed seed per household). Variant "model": the model projects pay itself from the
household's pay at the start, as the app does - a test of the earnings model as well.

    python -m econsim.backtest [--countries USA ITA] [--sample 400] [--variant actual]
                               [--out cells.csv]
"""

from __future__ import annotations

import argparse
import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from typing import Optional

import numpy as np
import pandas as pd

from .assumptions import (
    LAST_BIRTH_AGE,
    PERMANENT_SHOCK_DEVIATION,
    TRANSITORY_SHOCK_DEVIATION,
    UNION_TO_FIRST_BIRTH,
)
from .career import RANK_PERSISTENCE
from .data import DataStore
from .engine import partner_age_expected, simulate_columns
from .history import _relative_rates, from_table
from .inheritance import (
    down_payment_help_drawn,
    estate_scales,
    home_transfers_for,
    inheritance_chance,
    inheritances_drawn,
)
from .model import Earner, Plan
from .money import zero_if_missing
from .partners import death_chance, divorce_chance, parting_drawn, warm_mortality_factors
from .tax import local_rates

AGES = (25, 60)  # heads' ages at the start
EDUCATION_OF_EDCL = {
    1: "below_upper_secondary",
    2: "upper_secondary",
    3: "upper_secondary",
    4: "bachelor",
}
DEGREE_GROUP_OF_EDCL = {1: "no_degree", 2: "no_degree", 3: "no_degree", 4: "degree"}
TYPE_OF_MARRIED = {1: "couple", 2: "single"}
ENTRANT = "entrant"  # a young adult at its parents' at the start (Backtest.entrants)
SPLIT = 0.6  # a couple's wages: the head's share
WAGE_TREND_YEARS = 10  # the years of real wage growth households expect to go on, as
#                        they expect the last 10 years' inflation (econsim.history)
EXPECTED_PARTNER_TO_AGE = 60  # the oldest age a single looks to for a partner moving in
AGES_SMOOTHED = 2  # a cross-section's shares by age: the mean of those within 2 years
SECOND_CHILD_GAP = 3  # years between a first and a second child drawn: the median
#                       interpregnancy interval, 24-29 months (CDC NCHS Data Brief 240,
#                       2014), plus a pregnancy
MIN_CELL = 40  # households in a cell (model and survey) to compare it
MIN_SIDE = 15  # households with, and without, children in a cell to compare their owning
MIN_COHORT = 30  # households behind a cohort's median pay in a wave
UNEMPLOYED_MONTHS = 6  # a drawn year out of work: months without pay (US median spell
#                        ~ 2-5 months, longer in Europe)
COUNTRIES = ("USA", "ITA")


# ---------------------------------------------------------------- surveys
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


def us_households(store: DataStore) -> pd.DataFrame:
    """The SCF (and earlier Fed surveys) in the common layout: year, wgt, age, type,
    edcl, kids, wages (gross), savings (the rest, net of other debts), retirement, home,
    mortgage, other debt (student loans), wealth, owner."""
    scf = pd.read_csv(store.folder / "scf_households.csv")
    if "married" not in scf:  # a build before singles were kept
        scf["married"] = 1

    def column(name: str) -> pd.Series:
        return scf.get(name, pd.Series(0.0, index=scf.index)).fillna(0)

    # wealth the model can hold: net worth (financial assets, homes, other real estate,
    # businesses, less every debt) without durables - vehicles net of their loans, and
    # collectibles - which the model counts as spending
    wealth = scf["networth"] - (column("vehic") - column("veh_inst")) - column("othnfin")
    home_equity = scf["houses"].clip(lower=0) - scf["mrthel"].clip(lower=0)
    retirement = scf["retqliq"].clip(lower=0)
    student_loans = column("edn_inst").clip(lower=0)
    return pd.DataFrame(
        {
            "year": scf["year"].astype(int),
            "wgt": scf["wgt"],
            "age": scf["age"].astype(int),
            "type": scf["married"].map(TYPE_OF_MARRIED).fillna("single"),
            "edcl": scf["edcl"].fillna(2).astype(int),
            "kids": scf["kids"].fillna(0).astype(int),
            # pay: wages and the self-employed's business and farm income
            "wages": (
                scf["wageinc"].clip(lower=0)
                + scf.get("bussefarminc", pd.Series(0.0, index=scf.index)).fillna(0).clip(lower=0)
            ),
            # the rest of it (other property and businesses held as investments; net of
            # the other debts, so it may be below zero)
            "savings": wealth - home_equity - retirement + student_loans,
            "retirement": retirement,
            "home": scf["houses"].clip(lower=0),
            "mortgage": scf["mrthel"].clip(lower=0),
            "other_debt": student_loans,
            "wealth": wealth,
            "owner": scf["houses"] > 0,
        }
    )


def gross_from_net(net: float, average_wage: float, country_data) -> float:
    """Gross pay that leaves `net` after the country's income tax and employee social
    contributions (its tax curve at that year's average wage)."""
    if net <= 0:
        return 0.0
    gross = net * 1.3
    for _ in range(30):  # fixed point: gross = net + tax(gross)
        income_tax, ssc = local_rates(
            gross, average_wage, country_data.tax_points, country_data.marginal_rate_top
        )
        gross = net + income_tax + ssc
    return gross


def past_tax_factors(history: pd.DataFrame, iso3: str, year: int, data_year: int):
    """How heavily pay was taxed in a past year vs today's rules - income tax and social
    contributions - as the simulation scales them (econsim.history)."""
    country = history[history["iso3"] == iso3]
    return tuple(
        _relative_rates(
            country[country["series"] == series].set_index("year")["value"], [year], data_year
        )[0]
        for series in ("income_tax_rate", "payroll_tax_rate")
    )


def gross_from_net_table(average_wage: float, country_data, tax_factors=(1.0, 1.0)):
    """gross_from_net for many earners at once: the tax curve on a grid of gross pay
    (0-20 average wages), inverted by interpolation; tax_factors scale income tax and
    social contributions to a past year's level (past_tax_factors)."""
    income_tax_factor, payroll_tax_factor = tax_factors
    grid = np.concatenate([[0.0], np.geomspace(0.01, 20, 400)]) * average_wage
    nets = []
    for gross in grid:
        income_tax, contributions = local_rates(
            gross, average_wage, country_data.tax_points, country_data.marginal_rate_top
        )
        nets.append(gross - income_tax * income_tax_factor - contributions * payroll_tax_factor)
    nets = np.array(nets)
    nets = np.maximum.accumulate(nets)  # net pay never falls as gross rises

    def to_gross(net: np.ndarray) -> np.ndarray:
        return np.where(net > 0, np.interp(net, nets, grid), 0.0)

    return to_gross


def italy_households(store: DataStore) -> pd.DataFrame:
    """The SHIW in the common layout; net pay grossed up per earner (a couple's split
    SPLIT) with the model's Italian tax curve at that year's average wage (the data
    year's, moved by the wage index)."""
    shiw = pd.read_csv(store.folder / "shiw_households.csv")
    country_data = store.country("ITA")
    history = pd.read_csv(store.folder / "eu_history.csv")
    wages = history[(history["iso3"] == "ITA") & (history["series"] == "wage")].set_index("year")[
        "value"
    ]
    base_year = country_data.average_wage.year or country_data.data_year
    base_year = int(str(base_year)[:4])
    if base_year not in wages.index:
        base_year = int(wages.index.max())

    def average_wage(year: int) -> float:
        year = min(max(year, int(wages.index.min())), int(wages.index.max()))
        return country_data.average_wage.value * wages[year] / wages[base_year]

    couple = (shiw["married"] == 1).to_numpy()
    net = shiw["wageinc_net"].to_numpy(float)
    gross = np.zeros(len(shiw))
    for year in shiw["year"].unique():
        to_gross = gross_from_net_table(
            average_wage(int(year)),
            country_data,
            past_tax_factors(history, "ITA", int(year), country_data.data_year),
        )
        rows = (shiw["year"] == year).to_numpy()
        gross[rows & ~couple] = to_gross(net[rows & ~couple])
        gross[rows & couple] = to_gross(net[rows & couple] * SPLIT) + to_gross(
            net[rows & couple] * (1 - SPLIT)
        )
    # wealth the model can hold: net wealth (real estate, businesses, financial assets,
    # less debts) without valuables, which the model counts as spending
    valuables = shiw.get("valuables", pd.Series(0.0, index=shiw.index)).fillna(0)
    wealth = shiw["networth"] - valuables
    home_equity = shiw["houses"].clip(lower=0) - shiw["mrthel"].clip(lower=0)
    return pd.DataFrame(
        {
            "year": shiw["year"].astype(int),
            "wgt": shiw["wgt"],
            "age": shiw["age"].astype(int),
            "type": shiw["married"].map(TYPE_OF_MARRIED).fillna("single"),
            "edcl": shiw["edcl"].astype(int),
            "kids": shiw["kids"].astype(int),
            "wages": gross,
            # the rest of it: other property and businesses, held as investments, net of
            # other debts (so it may be below zero)
            "savings": wealth - home_equity,
            "retirement": 0.0,
            "home": shiw["houses"].clip(lower=0),
            "mortgage": shiw["mrthel"].clip(lower=0),
            "other_debt": shiw["otherdebt"].clip(lower=0),
            "wealth": wealth,
            "owner": shiw["owner"].astype(bool),
            "rent_free": shiw.get("rent_free", pd.Series(False, index=shiw.index)).astype(bool),
        }
    )


HOUSEHOLDS = {"USA": us_households, "ITA": italy_households}


def us_young_adults(store: DataStore) -> pd.DataFrame:
    """The CPS young adults in the common layout (full-time students left out)."""
    young = pd.read_csv(store.folder / "us_young_adults.csv")
    young = young[~young["student"].astype(bool)]
    return young[["year", "wgt", "age", "edcl", "at_parents", "wages"]].reset_index(drop=True)


def italy_young_adults(store: DataStore) -> pd.DataFrame:
    """The SHIW young adults in the common layout; net pay grossed up with the model's
    Italian tax curve at that year's average wage (as italy_households)."""
    young = pd.read_csv(store.folder / "shiw_young_adults.csv")
    country_data = store.country("ITA")
    history = pd.read_csv(store.folder / "eu_history.csv")
    wages = history[(history["iso3"] == "ITA") & (history["series"] == "wage")].set_index("year")[
        "value"
    ]
    base_year = int(str(country_data.average_wage.year or country_data.data_year)[:4])
    if base_year not in wages.index:
        base_year = int(wages.index.max())
    gross = np.zeros(len(young))
    net = young["wages_net"].to_numpy(float)
    for year in young["year"].unique():
        clipped = min(max(int(year), int(wages.index.min())), int(wages.index.max()))
        to_gross = gross_from_net_table(
            country_data.average_wage.value * wages[clipped] / wages[base_year],
            country_data,
            past_tax_factors(history, "ITA", int(year), country_data.data_year),
        )
        rows = (young["year"] == year).to_numpy()
        gross[rows] = to_gross(net[rows])
    return young.assign(wages=gross)[["year", "wgt", "age", "edcl", "at_parents", "wages"]]


YOUNG_ADULTS = {"USA": us_young_adults, "ITA": italy_young_adults}
ENTRANT_AGES = (AGES[0], 34)  # those living with their parents at the start who are
#                               followed (until they head a household of their own)
ENTRANT_SAMPLE = 150  # of them, per start wave


# ---------------------------------------------------------------- pay
class CohortPay:
    """A cohort's median wages (same birth years, degree group and household type) in
    each wave, log-linear between waves; wages are for the year before the survey."""

    def __init__(self, households: pd.DataFrame):
        self.waves = sorted(households["year"].unique())
        self._points: dict = {}
        # (wave, degree group, type) -> birth years, wages, weights
        groups = households["edcl"].map(DEGREE_GROUP_OF_EDCL)
        self._cells = {
            (int(wave), group, kind): (
                (wave - rows["age"]).to_numpy(),
                rows["wages"].to_numpy(float),
                rows["wgt"].to_numpy(float),
            )
            for (wave, group, kind), rows in households.groupby(["year", groups, "type"])
        }

    def points(
        self, group: str, kind: str, birth: int, working_only: bool = False
    ) -> dict[int, float]:
        """The cohort's median wages by wages year; working_only: of those with wages."""
        key = (group, kind, birth, working_only)
        if key not in self._points:
            points = {}
            for wave in self.waves:
                births, wages, weights = self._cells.get(
                    (int(wave), group, kind), (np.array([]), np.array([]), np.array([]))
                )
                for half_width in (2, 4):
                    inside = np.abs(births - birth) <= half_width
                    if working_only:
                        inside &= wages > 0
                    if inside.sum() >= MIN_COHORT:
                        points[int(wave) - 1] = _weighted_median(wages[inside], weights[inside])
                        break
            self._points[key] = points
        return self._points[key]

    def seen_rise(self, group: str, kind: str, birth: int, year: int, n_years: int) -> np.ndarray:
        """The rise in pay a cohort could see coming in calendar year `year` (a wave's
        wages year): the median wages then of each older cohort (born 1, 2, ... years
        earlier), over its own; flat past the oldest with wages then (1: none known)."""
        rise = np.ones(n_years)
        own = self.points(group, kind, birth, working_only=True).get(year)
        if not own:
            return rise
        for k in range(1, n_years):
            older = self.points(group, kind, birth - k, working_only=True).get(year)
            rise[k] = older / own if older is not None else rise[k - 1]
        return rise

    def path(
        self,
        group: str,
        kind: str,
        birth: int,
        first_year: int,
        n_years: int,
        working_only: bool = False,
    ) -> np.ndarray:
        """Median wages, calendar years first_year .. + n_years - 1 (flat beyond the
        waves); working_only: of those with wages."""
        points = self.points(group, kind, birth, working_only)
        years = sorted(year for year, value in points.items() if value > 0)
        if not years:
            return np.zeros(n_years)
        values = []
        for year in range(first_year, first_year + n_years):
            before = max([y for y in years if y <= year], default=years[0])
            after = min([y for y in years if y >= year], default=years[-1])
            if after == before:
                values.append(points[before])
            else:
                weight = (year - before) / (after - before)
                values.append(
                    float(
                        np.exp(
                            np.log(points[before])
                            + (np.log(points[after]) - np.log(points[before])) * weight
                        )
                    )
                )
        return np.array(values)


# ---------------------------------------------------------------- workplace pensions
COVERAGE_BAND_STARTS = (25, 35, 45, 55)  # the head's 10-year age bands (younger: the first)


class PensionCoverage:
    """The share of households with a retirement account in each wave, by household type,
    education level and 10-year age band of the head (the SCF's IRAs, 401(k)s and other
    accounts: the model's retirement account is the workplace pension's), between waves
    linear. Few households have one: in 2001, 46% of singles and 68% of couples aged
    25-64; singles without a high-school diploma 10%, couples with a degree 83%."""

    def __init__(self, households: pd.DataFrame):
        band = np.clip(
            np.searchsorted(COVERAGE_BAND_STARTS, households["age"], side="right") - 1, 0, None
        )
        has_account = (households["retirement"] > 0).astype(float)
        self.waves = sorted(int(wave) for wave in households["year"].unique())
        self._shares: dict = {}
        for (wave, kind, level, band_index), rows in households.assign(
            band=band, has_account=has_account
        ).groupby(["year", "type", "edcl", "band"]):
            if len(rows) >= MIN_COHORT:
                self._shares[(int(wave), kind, int(level), int(band_index))] = float(
                    np.average(rows["has_account"], weights=rows["wgt"])
                )

    def share(self, year: int, kind: str, level: int, age: int) -> float:
        """The share in a calendar year (between waves linear; flat outside them)."""
        band = max(int(np.searchsorted(COVERAGE_BAND_STARTS, age, side="right")) - 1, 0)
        known = [
            (wave, self._shares[(wave, kind, level, band)])
            for wave in self.waves
            if (wave, kind, level, band) in self._shares
        ]
        if not known:
            return 0.0
        waves, shares = zip(*known)
        return float(np.interp(year, waves, shares))

    def years_covered(
        self,
        random: np.random.Generator,
        has_account: bool,
        kind: str,
        level: int,
        age: int,
        start_year: int,
        n_years: int,
    ) -> tuple:
        """Whether the household's jobs have a workplace pension in each year: a lasting
        rank among its peers (below the share then: covered), drawn to agree with
        whether it had an account at the start."""
        first = self.share(start_year, kind, level, age)
        rank = random.uniform(0.0, first) if has_account else random.uniform(first, 1.0)
        return tuple(
            bool(rank < self.share(start_year + t, kind, level, age + t)) for t in range(n_years)
        )


# ---------------------------------------------------------------- children
def new_couple_births(draw, peaks: tuple, kids: int, partner_age: int) -> list[int]:
    """The head's ages at the births of a couple formed at partner_age with kids children
    (up to two in all): a first child at the chance its couples come to have one (the
    most of them with children at home, peaks[0]), UNION_TO_FIRST_BIRTH years after
    moving in on average (spread evenly from the next year); a second SECOND_CHILD_GAP
    years later at the share of their parents with two or more. A parent already: a
    second at that share, as long after. draw: a uniform draw (0.5: the middle one); no
    births past LAST_BIRTH_AGE."""
    one_peak, two_peak = peaks
    spread = 2 * UNION_TO_FIRST_BIRTH - 1
    second_chance = two_peak / one_peak if one_peak > 0 else 0.0
    chance = one_peak if kids == 0 else second_chance if kids == 1 else 0.0
    births = []
    position = draw()
    if position < chance:
        births.append(partner_age + 1 + int(position / chance * spread))
        if kids == 0 and draw() < second_chance:
            births.append(births[0] + SECOND_CHILD_GAP)
    return [birth_age for birth_age in births if birth_age <= LAST_BIRTH_AGE]


class CohortChildren:
    """The shares of a cohort's couples (same birth years, degree group) with children at
    home - one or more, two or more - in each wave: the births its couples had (net of
    children leaving), drawn for the couples the backtest follows."""

    def __init__(self, households: pd.DataFrame):
        couples = households[households["type"] == "couple"]
        groups = couples["edcl"].map(DEGREE_GROUP_OF_EDCL)
        self._cells = {
            (int(wave), group): (
                (wave - rows["age"]).to_numpy(),
                rows["kids"].to_numpy(float),
                rows["wgt"].to_numpy(float),
            )
            for (wave, group), rows in couples.groupby(["year", groups])
        }
        self._shares: dict = {}

    def shares(self, group: str, birth: int) -> dict[int, tuple[float, float]]:
        """Wave -> (share with one or more children at home, with two or more)."""
        key = (group, birth)
        if key not in self._shares:
            shares = {}
            for (wave, cell_group), (births, kids, weights) in self._cells.items():
                if cell_group != group:
                    continue
                for half_width in (2, 4):
                    inside = np.abs(births - birth) <= half_width
                    if inside.sum() >= MIN_COHORT:
                        shares[wave] = (
                            float(np.average(kids[inside] >= 1, weights=weights[inside])),
                            float(np.average(kids[inside] >= 2, weights=weights[inside])),
                        )
                        break
            self._shares[key] = shares
        return self._shares[key]

    def peaks_seen(self, group: str, wave: int, partner_age: int) -> Optional[tuple]:
        """The most couples of its elders in a wave have children at home - one or more,
        two or more - at the ages from partner_age to LAST_BIRTH_AGE (a cross-section:
        what a single could see then)."""
        nearby = [
            self.shares(group, wave - other).get(wave)
            for other in range(partner_age, LAST_BIRTH_AGE + AGES_SMOOTHED + 1)
        ]
        nearby = [share for share in nearby if share is not None]
        if not nearby:
            return None
        smoothed = np.array(
            [
                np.mean(nearby[max(i - AGES_SMOOTHED, 0) : i + AGES_SMOOTHED + 1], axis=0)
                for i in range(len(nearby))
            ]
        )
        return float(smoothed[:, 0].max()), float(smoothed[:, 1].max())

    def peaks_reached(self, group: str, wave: int, age: int, partner_age: int):
        """The most of the cohort's own couples had children at home - one or more, two
        or more - in the waves at which the head had reached partner_age (None: none)."""
        shares = self.shares(group, wave - age)
        later = [
            shares[later_wave]
            for later_wave in shares
            if later_wave > wave and age + later_wave - wave >= partner_age
        ]
        if not later:
            return None
        return max(share[0] for share in later), max(share[1] for share in later)

    def expected_births(self, group: str, wave: int, age: int, kids: int, partner_age: int):
        """The head's ages at the births a single of this age expects with a partner who
        moves in at partner_age: new_couple_births at the middle draw, by its elders'
        couples in its wave."""
        peaks = self.peaks_seen(group, wave, partner_age)
        if peaks is None:
            return []
        return new_couple_births(lambda: 0.5, peaks, kids, partner_age)

    def births_drawn_after_joining(
        self,
        random: np.random.Generator,
        group: str,
        wave: int,
        age: int,
        kids: int,
        partner_age: int,
    ) -> list[int]:
        """The head's ages at the births of a single whose partner moves in at
        partner_age: new_couple_births, at the peak shares its own cohort's couples
        reached (its elders' in its wave, beyond the survey's last)."""
        peaks = self.peaks_reached(group, wave, age, partner_age) or self.peaks_seen(
            group, wave, partner_age
        )
        if peaks is None:
            return []
        return new_couple_births(random.random, peaks, kids, partner_age)

    def births_drawn(
        self,
        random: np.random.Generator,
        group: str,
        wave: int,
        age: int,
        kids: int,
        n_years: int,
    ) -> list[int]:
        """The head's ages at the births a couple with `kids` children at home (up to two)
        has from now on: a first (or second) child by each later wave at the chance that
        takes its cohort's share with one or more (two or more) from where it was to where
        the survey found it (log-linear chances between waves, rising only), up to
        LAST_BIRTH_AGE; after a first child drawn, a second SECOND_CHILD_GAP years later at
        the share of the cohort's parents with two or more by then."""
        shares = self.shares(group, wave - age)
        if kids >= 2 or wave not in shares or age >= LAST_BIRTH_AGE:
            return []
        one_then, two_then = shares[wave]
        later = sorted(later for later in shares if later > wave)

        def year_reached(index: int, base: float, room: float) -> Optional[int]:
            """Years from now until the draw is reached by the chance of moving from
            `base` to the cohort's later shares[index] (None: not in the horizon)."""
            if room <= 0:
                return None
            draw, reached, years, chances = random.random(), 0.0, [0], [0.0]
            for later_wave in later:
                reached = max(reached, (shares[later_wave][index] - base) / room)
                years.append(later_wave - wave)
                chances.append(min(reached, 1.0))
            if draw >= chances[-1]:
                return None
            return int(np.ceil(np.interp(draw, chances, years)))

        births = []
        if kids == 0:
            first = year_reached(0, one_then, 1 - one_then)
            if first is not None and age + first <= LAST_BIRTH_AGE and first < n_years:
                births.append(age + first)
                second = first + SECOND_CHILD_GAP
                then = [later_wave for later_wave in later if later_wave - wave >= second] or later
                one_later, two_later = shares[then[0]] if then else (0.0, 0.0)
                if (
                    one_later > 0
                    and random.random() < two_later / one_later
                    and age + second <= LAST_BIRTH_AGE
                    and second < n_years
                ):
                    births.append(age + second)
        else:
            second = year_reached(1, two_then, one_then - two_then)
            if second is not None and age + second <= LAST_BIRTH_AGE and second < n_years:
                births.append(age + second)
        return births


class CohortCoupling:
    """How a cohort's singles pair up: the share of its adults living as couples (two in
    a couple, one alone; same birth years and degree group) in each wave. A single moves
    in with a partner by each later wave at the chance that takes the cohort's singles
    from where they were to where the survey found them, allowing for the couples that
    parted on the way (deaths and divorces, econsim.partners) - log-linear chances
    between waves, rising only."""

    def __init__(self, households: pd.DataFrame, iso3: str):
        self.iso3 = iso3
        groups = households["edcl"].map(DEGREE_GROUP_OF_EDCL)
        self._cells = {
            (int(wave), group): (
                (wave - rows["age"]).to_numpy(),
                (rows["type"] == "couple").to_numpy(),
                rows["wgt"].to_numpy(float),
            )
            for (wave, group), rows in households.groupby(["year", groups])
        }
        self._shares: dict = {}

    def shares(self, group: str, birth: int) -> dict[int, float]:
        """Wave -> the share of the cohort's adults living as couples."""
        key = (group, birth)
        if key not in self._shares:
            shares = {}
            for (wave, cell_group), (births, couple, weights) in self._cells.items():
                if cell_group != group:
                    continue
                for half_width in (2, 4):
                    inside = np.abs(births - birth) <= half_width
                    if inside.sum() >= MIN_COHORT:
                        adults = weights[inside] * np.where(couple[inside], 2.0, 1.0)
                        shares[wave] = float(adults[couple[inside]].sum() / adults.sum())
                        break
            self._shares[key] = dict(sorted(shares.items()))
        return self._shares[key]

    def parted_by(self, year0: int, age0: int, n_years: int, education: str) -> float:
        return parted_by(self.iso3, year0, age0, n_years, education)

    def expected(self, group: str, wave: int, age: int, education: str) -> tuple:
        """The chance a single of this cohort sees of a partner moving in by each later
        age (age, chance): what it could see in its wave - its elders then, as many
        years older (pairing_chances), up to EXPECTED_PARTNER_TO_AGE."""
        key = ("expected", group, wave, age, education)
        if key in self._shares:
            return self._shares[key]

        def coupled(at_age: int) -> Optional[float]:
            nearby = [
                self.shares(group, wave - other).get(wave)
                for other in range(at_age - AGES_SMOOTHED, at_age + AGES_SMOOTHED + 1)
            ]
            nearby = [share for share in nearby if share is not None]
            return float(np.mean(nearby)) if nearby else None

        later = [
            (later_age - age, coupled(later_age))
            for later_age in range(age + 1, EXPECTED_PARTNER_TO_AGE + 1)
        ]
        spans, chances = pairing_chances(self.iso3, wave, age, education, coupled(age), later)
        self._shares[key] = tuple(zip((age + span for span in spans[1:]), chances[1:]))
        return self._shares[key]

    def joins_drawn(
        self,
        random: np.random.Generator,
        group: str,
        wave: int,
        age: int,
        n_years: int,
        education: str,
    ) -> Optional[int]:
        """The years from now until a single of this cohort moves in with a partner
        (None: not within n_years, or no later wave to go by)."""
        shares = self.shares(group, wave - age)
        if wave not in shares:
            return None
        later = [(later - wave, shares[later]) for later in shares if later > wave]
        spans, chances = pairing_chances(self.iso3, wave, age, education, shares[wave], later)
        return join_drawn(random, spans, chances, n_years)


def parted_by(iso3: str, year0: int, age0: int, n_years: int, education: str) -> float:
    """The share of couples (both age0 in year0) parted within n_years: either partner's
    death, or a divorce."""
    together = 1.0
    for t in range(1, n_years + 1):
        year, age = year0 + t, age0 + t
        together *= (
            1
            - death_chance(iso3, "male", year, age, education)
            - death_chance(iso3, "female", year, age, education)
            - divorce_chance(iso3, year, age)
        )
    return 1 - together


def pairing_chances(
    iso3: str, year0: int, age0: int, education: str, then: Optional[float], later: list
) -> tuple[list, list]:
    """The chance a single (age0 in year0) has moved in with a partner by each later span
    (years, chance; from 0, 0): what takes the share of its cohort living as couples
    from `then` to each later share (later: span, share or None), allowing for the
    couples that parted on the way (deaths and divorces) - rising only."""
    spans, chances, reached = [0], [0.0], 0.0
    if then is None or then >= 1:
        return spans, chances
    for span, share in later:
        if share is None:
            continue
        # singles then: those who stayed single, and those of the couples who parted
        parted = parted_by(iso3, year0, age0, span, education)
        paired = 1 - ((1 - share) - then * parted) / (1 - then)
        reached = min(max(reached, paired), 1.0)
        spans.append(span)
        chances.append(reached)
    return spans, chances


def join_drawn(random: np.random.Generator, spans: list, chances: list, n_years: int):
    """The years until a partner moves in, drawn by these chances (pairing_chances; None:
    not within n_years)."""
    if len(spans) < 2:
        return None
    draw = random.random()
    if draw >= chances[-1]:
        return None
    joins = int(np.ceil(np.interp(draw, chances, spans)))
    return joins if 1 <= joins < n_years else None


# each education level's own unemployment in the labour-force surveys (CPS ASEC; Eurostat
# LFS), relative to everyone's at the same age
UNEMPLOYMENT_LEVEL_OF_EDCL = {
    "USA": {1: "below_upper_secondary", 2: "upper_secondary", 3: "short_tertiary", 4: "degree"},
    "ITA": {1: "below_upper_secondary", 2: "upper_secondary", 3: "upper_secondary", 4: "tertiary"},
}
OLDEST_AGE = 110


def unemployment_relative(cohort: pd.DataFrame, iso3: str) -> dict[int, np.ndarray]:
    """How often each education level (by EDCL) is out of work against everyone of its
    age: by age (index), the median over the surveys' years of its unemployment rate over
    everyone's (ages the surveys leave out take the nearest ones'). The ratios hold
    steady across the years measured (US 2003-2026: no degree 1.2-1.4, degree 0.5-0.8)."""
    levels = UNEMPLOYMENT_LEVEL_OF_EDCL.get(iso3, {})
    rows = cohort[(cohort["iso3"] == iso3) & (cohort["measure"] == "unemp")]
    if "household_type" in rows:
        rows = rows[rows["household_type"] == "all"]
    rates = rows.pivot_table(index=["year", "age"], columns="education", values="value")
    ages = np.arange(OLDEST_AGE + 1)
    out = {}
    for edcl, level in levels.items():
        if level not in rates or "all" not in rates:
            continue
        ratio = (rates[level] / rates["all"]).replace([np.inf, -np.inf], np.nan).dropna()
        by_age = ratio.groupby(level="age").median()
        if by_age.empty:
            continue
        out[edcl] = np.interp(ages, by_age.index.to_numpy(float), by_age.to_numpy(float))
    return out


def luck(
    random: np.random.Generator, unemployment_rates: np.ndarray, replacement: float
) -> np.ndarray:
    """One household's luck, year by year, as a factor on its pay: lasting shocks (a
    random walk), passing shocks, and years out of work (UNEMPLOYED_MONTHS without pay,
    replaced at the country's net replacement rate) at the national unemployment rate."""
    n_years = len(unemployment_rates)
    lasting = np.cumsum(
        random.normal(-(PERMANENT_SHOCK_DEVIATION**2) / 2, PERMANENT_SHOCK_DEVIATION, n_years)
    )
    lasting -= lasting[0]
    passing = random.normal(
        -(TRANSITORY_SHOCK_DEVIATION**2) / 2, TRANSITORY_SHOCK_DEVIATION, n_years
    )
    passing[0] = 0.0  # the start year's pay is the survey's
    out_of_work = random.random(n_years) < unemployment_rates
    out_of_work[0] = False
    kept = np.where(out_of_work, 1 - UNEMPLOYED_MONTHS / 12 * (1 - replacement), 1.0)
    return np.exp(lasting + passing) * kept


# ---------------------------------------------------------------- the backtest
class Backtest:
    def __init__(self, store: DataStore, iso3: str = "USA", variant: str = "actual"):
        self.store, self.iso3, self.variant = store, iso3, variant
        self._drawn_jobs: dict = {}  # (sample, waves) -> the households' jobs (_jobs)
        self._survey_split = None  # the survey's cells (_survey_cells)
        self.country_data = store.country(iso3)
        self.households = HOUSEHOLDS[iso3](store)
        self.waves = sorted(self.households["year"].unique())
        self.last = int(max(self.waves))
        self.cohort_pay = CohortPay(self.households)
        self.cohort_children = CohortChildren(self.households)
        self.cohort_coupling = CohortCoupling(self.households, iso3)
        # young adults living with their parents (where a survey of them is there)
        young = store.folder / f"{'us' if iso3 == 'USA' else 'shiw'}_young_adults.csv"
        self.young = YOUNG_ADULTS[iso3](store) if iso3 in YOUNG_ADULTS and young.exists() else None
        self.pension_coverage = PensionCoverage(self.households)
        self.employer_pensions = bool(
            zero_if_missing(self.country_data.household_rules.get("employer_match_pct"))
        )
        table = (
            pd.read_csv(store.folder / "us_history.csv")
            if iso3 == "USA"
            else pd.read_csv(store.folder / "eu_history.csv")
        )
        if "iso3" in table:
            table = table[table["iso3"] == iso3]
        rates = table[table["series"] == "unemployment"].set_index("year")["value"]
        self.unemployment_by_year = (rates / 100).to_dict()
        self.unemployment_relative = unemployment_relative(store.cohort, iso3)
        self.wage_index = table[table["series"] == "wage"].set_index("year")["value"]
        self.cpi_index = table[table["series"] == "cpi"].set_index("year")["value"]
        inheritances = store.folder / "inheritances.csv"
        self.inheritances = pd.read_csv(inheritances) if inheritances.exists() else None
        # what the parents' generation leaves, relative to the US's (econsim.inheritance)
        self.estate_scale = estate_scales(store, [iso3])[iso3] if iso3 != "USA" else 1.0
        # homes from family, where measured
        self.home_transfers = home_transfers_for(store.folder, iso3)
        self.replacement = (
            next(iter(self.country_data.nrr.values())).value / 100
            if self.country_data.nrr
            else 0.6
        )

    def start_households(self, wave: int, sample: Optional[int], seed: int) -> pd.DataFrame:
        households = self.households[
            (self.households["year"] == wave) & self.households["age"].between(*AGES)
        ]
        if sample:  # a random subset of each type, its survey weights scaled up to the
            #         whole type's (so couples and singles mix as in the survey)
            households = pd.concat(
                [
                    _standing_for(group.sample(min(sample, len(group)), random_state=seed), group)
                    for _, group in households.groupby("type")
                ]
            )
        return households

    def entrants(self, wave: int, seed: int) -> pd.DataFrame:
        """Those living with their parents at the start (ENTRANT_AGES; a random
        ENTRANT_SAMPLE of them, standing for all), in the households' layout: one adult,
        no children, its own pay, nothing saved (none in the surveys) - followed once it
        heads a household of its own."""
        if self.young is None or wave not in set(self.young["year"]):
            return pd.DataFrame()
        young = self.young
        people = young[
            (young["year"] == wave)
            & young["age"].between(*ENTRANT_AGES)
            & young["at_parents"].astype(bool)
        ]
        if len(people) > ENTRANT_SAMPLE:
            people = _standing_for(people.sample(ENTRANT_SAMPLE, random_state=seed), people)
        return people.assign(
            type="single",
            kids=0,
            savings=0.0,
            retirement=0.0,
            home=0.0,
            mortgage=0.0,
            other_debt=0.0,
            owner=False,
        )

    def plan_for(
        self,
        household,
        wave: int,
        random: np.random.Generator,
        with_parents: bool = False,
        **plan_options,
    ):
        age = int(household.age)
        group = DEGREE_GROUP_OF_EDCL[int(household.edcl)]
        kind = household.type
        couple = kind == "couple"
        n_years = self.last - wave + 1
        # wages are for the calendar year before the wave: the start year is the wave's
        start_year = wave
        birth = wave - age
        cohort = self.cohort_pay.path(group, kind, birth, start_year - 1, n_years + 1)
        cohort = cohort[1:] if len(cohort) > 1 else cohort
        wages0 = float(household.wages)
        # the national rate of each year, times how often the household's education
        # level is out of work at its age against everyone
        relative = self.unemployment_relative.get(int(household.edcl))
        unemployment = np.array(
            [
                self.unemployment_by_year.get(start_year + t, 0.05)
                * (relative[min(age + t, OLDEST_AGE)] if relative is not None else 1.0)
                for t in range(n_years)
            ]
        ).clip(0.0, 1.0)
        earners_wanted = (SPLIT, 1 - SPLIT) if couple else (1.0, 0.0)
        if self.variant == "model" or not cohort.any():
            pay_paths = expected_paths = [None, None]
        else:
            distance = np.log(wages0 / cohort[0]) if wages0 > 0 and cohort[0] > 0 else -np.inf
            path = (
                cohort
                * np.exp(distance * RANK_PERSISTENCE ** np.arange(n_years))
                * luck(random, unemployment, self.replacement)
                if np.isfinite(distance)
                else np.zeros(n_years)
            )
            pay_paths = [tuple(path * share) for share in earners_wanted]
            # what the household could see coming: its pay then, rising as the pay of its
            # older peers then did (drifting to theirs as ranks do) and with the real wage
            # growth of the decade before; not the pay, luck and wage trends that came
            seen = self.cohort_pay.seen_rise(group, kind, birth, start_year - 1, n_years)
            seen_distance = distance if np.isfinite(distance) else 0.0
            expected = (
                seen
                * np.exp(seen_distance * (RANK_PERSISTENCE ** np.arange(n_years) - 1))
                * self.wage_trend(start_year) ** np.arange(n_years)
            )
            expected_paths = [tuple(expected) for _ in earners_wanted]
        education = EDUCATION_OF_EDCL[int(household.edcl)]
        # a single may move in with a partner (drawn apart from the other draws, so the
        # couples' stay as they were)
        partner_random = random.spawn(1)[0] if not couple else None
        joins = (
            self.cohort_coupling.joins_drawn(partner_random, group, wave, age, n_years, education)
            if partner_random is not None and pay_paths[0] is not None
            else None
        )
        family_expected = {}
        if partner_random is not None and pay_paths[0] is not None:
            # the partner: of the same age and degree, earning what the cohort's couples
            # earn beyond its singles, at the household's place among them, with luck of
            # its own; expecting the pay rise the household does - one that moves in, or
            # the one a single expects (Plan.partner_expected)
            partner_cohort = np.maximum(
                self.cohort_pay.path(group, "couple", birth, start_year, n_years) - cohort, 0.0
            )
            partner_path = (
                partner_cohort
                * np.exp(seen_distance * RANK_PERSISTENCE ** np.arange(n_years))
                * luck(partner_random, unemployment, self.replacement)
            )
            pay_paths[1] = tuple(partner_path)
            expected_paths[1] = expected_paths[0]
            family_expected = self.family_expected(
                group, wave, age, education, int(min(household.kids, 2))
            )
        if joins is not None:
            earners_wanted = (1.0, 1.0)
        earners = [
            Earner(
                age,
                education=education,
                pay_path=pay_paths[i],
                expected_pay_path=expected_paths[i],
                pay_now=wages0 * share / 12 if self.variant == "model" and wages0 > 0 else None,
                works=share > 0 and (wages0 > 0 or self.variant != "model"),
            )
            for i, share in enumerate(earners_wanted)
        ]
        inheritances = ()
        if self.inheritances is not None and self.variant != "none":
            start_wage = self.average_wage(start_year)
            inheritances = tuple(
                (
                    age_then,
                    years_of_wages
                    * start_wage
                    * self.real_wage_change(start_year, age_then - age),
                )
                for age_then, years_of_wages in inheritances_drawn(
                    random,
                    self.inheritances,
                    int(group == "degree"),
                    np.arange(age + 1, age + n_years),
                    self.estate_scale,
                )
            )
        kids = int(min(household.kids, 2))
        births = [age - min(max(age - 28 - 3 * i, 0), 17) for i in range(kids)]
        if couple:  # the children its cohort's couples went on to have
            births += self.cohort_children.births_drawn(random, group, wave, age, kids, n_years)
        elif joins is not None:  # once a partner moves in, as new couples do
            births += [
                birth_age
                for birth_age in self.cohort_children.births_drawn_after_joining(
                    partner_random, group, wave, age, kids, age + joins
                )
                if birth_age - age < n_years
            ]
        births = sorted(births)[:2] + [None] * (2 - min(len(births), 2))
        own = bool(household.owner) and float(household.home) > 0
        # family's help with a first home (owners have had their first)
        help_share = down_payment_help_drawn(random, self.estate_scale)
        home_options, inheritances = self.homes_from_family(
            household, random, own, with_parents, inheritances, start_year, n_years
        )
        # whose jobs pay into a workplace pension, and when (where those are voluntary)
        workplace_pension = (
            self.pension_coverage.years_covered(
                random,
                float(household.retirement) > 0,
                kind,
                int(household.edcl),
                age,
                start_year,
                n_years,
            )
            if self.employer_pensions
            else None
        )
        actual = self.variant != "model"
        # a couple may part: a death or a divorce, unforeseen (earner 0 the man)
        parting = (
            parting_drawn(
                random, self.iso3, start_year, age, n_years, EDUCATION_OF_EDCL[int(household.edcl)]
            )
            if couple
            else parting_drawn(
                partner_random,
                self.iso3,
                start_year + joins,
                age + joins,
                n_years - joins,
                education,
            )
            if joins is not None
            else None
        )
        parting_options = (
            {
                "partner_leaves_age": parting.age,
                "partner_leaving": parting.leaving,
                "partner_leaves_by": parting.by,
                "divorce_keeps_home": parting.keeps_home,
            }
            if parting is not None
            else {}
        )
        plan = Plan(
            self.iso3,
            (earners[0], earners[1]),
            start_year=start_year,
            horizon_age=age + n_years - 1,
            marriage_age=age if couple else None if joins is None else age + joins,
            single=not couple and joins is None,
            partner_joins_age=None if joins is None else age + joins,
            primary_parent=1 if couple else 0,
            child_ages=tuple(births),
            buy_house_age=age,
            own_home=own,
            home_value_now=float(household.home) if own else None,
            mortgage_now=float(household.mortgage) if own else None,
            starting_savings=float(household.savings),
            starting_retirement=float(household.retirement),
            workplace_pension=workplace_pension,
            student_loan=float(household.other_debt) if self.iso3 == "USA" else 0.0,
            student_loan_rate=6.8,
            with_parents=with_parents,
            career_model=not actual,
            cohort_effects="off" if actual else "history",
            unemployment_risk=not actual,  # actual: the years out of work are drawn
            typical_student_debt=False,
            price_outlook="cpi",
            inheritances_received=inheritances,
            down_payment_help=0.0 if own else help_share,
            **home_options,
            **family_expected,
            # renters decide whether and when to buy, in a year they move (their wait for
            # the next move drawn); owners sell and rent as often as owners do
            **{
                "home_buying": "when_it_pays",
                "renter_move_phase": float(random.random()),
                "owner_exits": True,
                "owner_exit_phase": float(random.random()),
                **parting_options,
                **plan_options,
            },
        )
        return plan, n_years

    def family_expected(self, group: str, wave: int, age: int, education: str, kids: int) -> dict:
        """The partner and children a single expects (Plan.partner_expected,
        children_expected): as the singles and couples of its elders then fared
        (CohortCoupling.expected, CohortChildren.expected_births)."""
        chances = self.cohort_coupling.expected(group, wave, age, education)
        partner_age = partner_age_expected(chances, age, age)
        if partner_age is None:
            return {"partner_expected": chances}
        births = self.cohort_children.expected_births(group, wave, age, kids, partner_age)
        return {
            "partner_expected": chances,
            "children_expected": tuple(birth_age - partner_age for birth_age in births),
        }

    def homes_from_family(
        self, household, random, own, with_parents, inheritances, start_year, n_years
    ) -> tuple[dict, tuple]:
        """Where homes from family are measured (HomeTransfers): whether the household
        lives rent-free in a home family lends it (as surveyed; a young adult at its
        parents' has one to go to as often as the young heads of its age then do), and
        when it receives a home or the lent one is taken back - and the inheritances
        it draws, less those the home received stands for (each dropped with the home's
        chance over theirs). Drawn apart from the other draws."""
        if self.home_transfers is None:
            return {}, inheritances
        transfers, age = self.home_transfers, int(household.age)
        home_random = random.spawn(1)[0]
        lent = bool(getattr(household, "rent_free", False)) or (
            with_parents and home_random.random() < transfers.free_share(start_year, age)
        )
        tenure = "owner" if own else "rent_free" if lent else "renter"
        received_age, ends_age = transfers.drawn(home_random, tenure, age, n_years)
        degree = int(DEGREE_GROUP_OF_EDCL[int(household.edcl)] == "degree")
        kept = []
        for age_then, amount in inheritances:
            chance = inheritance_chance(self.inheritances, degree, age_then)
            home = transfers.home_chance(tenure, age_then)
            dropped = min(home / chance, 1.0) if chance > 0 else 1.0
            if home_random.random() >= dropped:
                kept.append((age_then, amount))
        options = {
            "rent_free": tenure == "rent_free",
            "home_received_age": received_age,
            "rent_free_ends_age": ends_age,
        }
        return options, tuple(kept)

    def average_wage(self, year: int) -> float:
        """The country's average annual wage in that year's money (the data year's,
        moved by the wage index)."""
        wages = self.wage_index
        base = int(wages.index.max())
        year = min(max(year, int(wages.index.min())), base)
        return self.country_data.average_wage.value * wages[year] / wages[base]

    def wage_trend(self, start_year: int) -> float:
        """The yearly real growth of average wages households saw before a start year:
        over the WAGE_TREND_YEARS before it (1 where unknown)."""
        change = self.real_wage_change(start_year - WAGE_TREND_YEARS, WAGE_TREND_YEARS)
        return change ** (1 / WAGE_TREND_YEARS)

    def real_wage_change(self, start_year: int, years_later: int) -> float:
        """Real average wages years_later after the start, relative to the start's."""
        wages, cpi = self.wage_index, self.cpi_index
        later = start_year + years_later
        if not {start_year, later} <= set(wages.index) & set(cpi.index):
            return 1.0
        return (wages[later] / wages[start_year]) / (cpi[later] / cpi[start_year])

    def run(
        self, sample: Optional[int] = 400, waves=None, workers: int = 16, **plan_options
    ) -> pd.DataFrame:
        """One row per household x later wave: its wealth and home in the model."""
        # the draws do not depend on the plan options: the workers set them on the plans
        jobs = self._jobs(sample, tuple(waves or self.waves))
        simulate_household = partial(_one, plan_options=plan_options)
        initargs = (str(self.store.folder), self.iso3)
        _prepared(self.store, self.iso3, sorted({job[1] for job in jobs}))
        if workers and workers > 1:
            with ProcessPoolExecutor(
                workers,
                mp_context=_FORKING,
                initializer=_start_worker,
                initargs=initargs,
            ) as pool:
                results = list(pool.map(simulate_household, jobs, chunksize=8))
        else:
            _start_worker(*initargs)
            results = [simulate_household(job) for job in jobs]
        _report_failed(results, f"{self.iso3} backtest")
        return pd.DataFrame([row for result in results if result for row in result])

    def _jobs(self, sample: Optional[int], waves: tuple) -> list:
        """The households drawn from each start wave and their plans (without the
        caller's plan options), drawn once per sample size and waves: an estimation runs
        the same households at every set of preferences."""
        key = (sample, waves)
        if key not in self._drawn_jobs:
            jobs = []
            for wave in waves:
                if wave >= self.last or wave not in self.waves:
                    continue
                random = np.random.default_rng(int(wave))
                for household in self.start_households(wave, sample, seed=int(wave)).itertuples(
                    index=False
                ):
                    plan, _ = self.plan_for(household, int(wave), random)
                    jobs.append(
                        (
                            plan,
                            int(wave),
                            int(household.age),
                            DEGREE_GROUP_OF_EDCL[int(household.edcl)],
                            household.type,
                            float(household.wgt),
                            [int(later) for later in self.waves if later > wave],
                        )
                    )
                # and those still at their parents' (drawn apart, so the households'
                # draws stay as they were)
                entrant_random = np.random.default_rng(int(wave) + 2)
                for person in self.entrants(int(wave), seed=int(wave)).itertuples(index=False):
                    plan, _ = self.plan_for(person, int(wave), entrant_random, with_parents=True)
                    jobs.append(
                        (
                            plan,
                            int(wave),
                            int(person.age),
                            DEGREE_GROUP_OF_EDCL[int(person.edcl)],
                            ENTRANT,
                            float(person.wgt),
                            [int(later) for later in self.waves if later > wave],
                        )
                    )
            self._drawn_jobs[key] = jobs
        return self._drawn_jobs[key]

    def _survey_cells(self) -> tuple[dict, dict]:
        """The survey's households by wave, degree group and type, and by wave and degree
        group (each in the survey's own order, as arrays of the columns compare reads),
        split once: compare looks up thousands of cells."""
        if self._survey_split is None:
            survey = self.households.copy()
            survey["birth"] = survey["year"] - survey["age"]
            survey["group"] = survey["edcl"].map(DEGREE_GROUP_OF_EDCL)
            self._survey_split = tuple(
                {
                    key: _arrays(rows, SURVEY_COLUMNS)
                    for key, rows in survey.groupby(keys, sort=False)
                }
                for keys in (["year", "group", "type"], ["year", "group"])
            )
        return self._survey_split

    def compare(self, simulated: pd.DataFrame, min_model: int = MIN_CELL) -> pd.DataFrame:
        """Cells: start wave x later wave x 5-year birth cohort x degree group x household
        type (the type then, in the survey and the model; "all": both)."""
        survey_by_type, survey_by_group = self._survey_cells()
        simulated = simulated.copy()
        simulated["birth"] = simulated["wave"] - simulated["age0"]
        both = simulated.assign(type="all")
        rows_out = []
        for (start_wave, wave, group, kind), rows in pd.concat([simulated, both]).groupby(
            ["wave", "year", "group", "type"]
        ):
            model = _arrays(rows, MODEL_COLUMNS)
            surveyed = (
                survey_by_group.get((wave, group))
                if kind == "all"
                else survey_by_type.get((wave, group, kind))
            )
            for birth_from in range(
                int(model["birth"].min()) // 5 * 5, int(model["birth"].max()) + 1, 5
            ):
                model_cell = _born_in(model, birth_from)
                survey_cell = _born_in(surveyed, birth_from) if surveyed is not None else None
                if (
                    len(model_cell["wgt"]) < min_model
                    or survey_cell is None
                    or len(survey_cell["wgt"]) < MIN_CELL
                ):
                    continue
                working = survey_cell["wages"] > 0
                income = _weighted_median(
                    survey_cell["wages"][working], survey_cell["wgt"][working]
                )
                model_weights, survey_weights = model_cell["wgt"], survey_cell["wgt"]
                row = {
                    "country": self.iso3,
                    "wave": start_wave,
                    "year": wave,
                    "h": wave - start_wave,
                    "group": group,
                    "type": kind,
                    "birth": birth_from,
                    "age": wave - birth_from - 2,
                    "income": income,
                    "n_model": len(model_weights),
                    "n_survey": len(survey_weights),
                    "own_model": float(np.average(model_cell["owned"], weights=model_weights)),
                    "own_survey": float(np.average(survey_cell["owner"], weights=survey_weights)),
                    "wage_model": _weighted_median(model_cell["wage"], model_weights),
                    "wage_survey": income,
                }
                for name, quantile in (("wealth", 0.5), ("p25", 0.25), ("p75", 0.75)):
                    row[f"{name}_model"] = _weighted_quantile(
                        model_cell["wealth"], model_weights, quantile
                    )
                    row[f"{name}_survey"] = _weighted_quantile(
                        survey_cell["wealth"], survey_weights, quantile
                    )
                row.update(_owning_by_children(model_cell, survey_cell))
                row["low_model"], row["high_model"] = _by_earnings(
                    model_cell["wealth"], model_cell["wage"], model_weights
                )
                row["low_survey"], row["high_survey"] = _by_earnings(
                    survey_cell["wealth"], survey_cell["wages"], survey_weights
                )
                rows_out.append(row)
        cells = pd.DataFrame(rows_out)
        if not cells.empty:
            # in years of the cohort's median wages (log errors explode near zero)
            for k in ("wealth", "p25", "p75", "low", "high"):
                cells[f"{k}_err"] = (cells[f"{k}_model"] - cells[f"{k}_survey"]) / cells["income"]
            cells["own_err"] = cells["own_model"] - cells["own_survey"]
            cells["wage_ratio"] = cells["wage_model"] / cells["wage_survey"]
        return cells


_WORKER: dict = {}


# What the workers need, built once in the parent and shared with the workers it forks
# (a country takes seconds to build; the estimation runs the backtests many times)
_PREPARED: dict = {}
# fork where the system has it (workers then share what the parent built), else the default
_FORKING = (
    multiprocessing.get_context("fork")
    if "fork" in multiprocessing.get_all_start_methods()
    else None
)


def _prepared(store: DataStore, iso3: str, waves) -> dict:
    """The workers' country, history table and each start wave's history, built once."""
    key = (str(store.folder), iso3)
    if key not in _PREPARED:
        table = (
            pd.read_csv(store.folder / "us_history.csv")
            if iso3 == "USA"
            else pd.read_csv(store.folder / "eu_history.csv")
        )
        _PREPARED[key] = dict(
            store=store,
            country=store.country(iso3),
            us=store.us_params() if iso3 == "USA" else None,
            table=table,
            iso3=iso3,
            histories={},
        )
    prepared = _PREPARED[key]
    warm_mortality_factors((iso3,))  # once here, not in every worker
    for wave in waves:
        if wave not in prepared["histories"]:
            prepared["histories"][wave] = from_table(
                prepared["table"],
                wave,
                prepared["country"].data_year,
                iso3=None if iso3 == "USA" else iso3,
            )
    return prepared


def _start_worker(data_folder: str, iso3: str) -> None:
    warnings.simplefilter("ignore")
    prepared = _PREPARED.get((data_folder, iso3))  # forked from the parent: shared
    if prepared is None:  # started afresh (no fork): built here
        prepared = _prepared(DataStore(data_folder), iso3, [])
    _WORKER.update(prepared)


def _report_failed(results: list, what: str) -> None:
    """Households whose simulation failed (None) are left out: say how many."""
    failed = sum(result is None for result in results)
    if failed:
        warnings.warn(f"{what}: {failed} of {len(results)} households failed and are left out")


def _owning_by_children(model_cell: dict, survey_cell: dict) -> dict:
    """How many more of a cell's households with children at home own than of those
    without, in the model and in the survey (nan where either side has fewer than
    MIN_SIDE of either). Cells: arrays by column (_arrays)."""
    gaps = {}
    for side, children, owned, weights in (
        ("model", model_cell["children"], model_cell["owned"], model_cell["wgt"]),
        ("survey", survey_cell["kids"] >= 1, survey_cell["owner"], survey_cell["wgt"]),
    ):
        children = children.astype(bool)
        if min(int(children.sum()), int((~children).sum())) < MIN_SIDE:
            gaps[f"own_gap_{side}"] = float("nan")
            continue
        gaps[f"own_gap_{side}"] = float(
            np.average(owned[children], weights=weights[children])
            - np.average(owned[~children], weights=weights[~children])
        )
    return gaps


# the columns compare reads, of the model's households and the survey's
MODEL_COLUMNS = ("birth", "owned", "wage", "wealth", "wgt", "children")
SURVEY_COLUMNS = ("birth", "wages", "wgt", "owner", "wealth", "kids")


def _arrays(rows: pd.DataFrame, columns: tuple[str, ...]) -> dict:
    """These columns of the rows, as arrays (in the rows' order)."""
    return {column: rows[column].to_numpy() for column in columns}


def _born_in(cell: dict, birth_from: int) -> dict:
    """The households of a cell born in the five years from birth_from."""
    births = cell["birth"]
    inside = (births >= birth_from) & (births <= birth_from + 4)
    return {column: values[inside] for column, values in cell.items()}


def _standing_for(drawn: pd.DataFrame, whole: pd.DataFrame) -> pd.DataFrame:
    """Households drawn from a group, their weights scaled up to stand for all of it."""
    return drawn.assign(wgt=drawn["wgt"] * whole["wgt"].sum() / drawn["wgt"].sum())


# the columns of a run's years the backtest reads
_COLUMNS_READ = (
    "year",
    "married",
    "at_parents",
    "owned",
    "children_at_home",
    "gross",
    "liquid",
    "retirement_account",
    "home_value",
    "mortgage_balance",
    "student_loan_balance",
)


def _households_now(plan: Plan, age: int) -> float:
    """How many households one followed stands for at this age, for each it stood for at
    the start: two like singles who move in together are one couple (a half each), and
    a couple who divorce are two singles (the one followed stands for both)."""
    joined = plan.partner_joins_age is not None and age >= plan.partner_joins_age
    parted = plan.partner_leaves_age is not None and age >= plan.partner_leaves_age
    together = 0.5 if joined else 1.0
    if parted and plan.partner_leaves_by == "divorce":
        return 2 * together
    return together


def _one(job, plan_options: dict | None = None) -> list[dict]:
    plan, wave, age0, group, kind, weight, later_waves = job
    if plan_options:
        plan = replace(plan, **plan_options)
    country_data = _WORKER["country"]
    histories = _WORKER["histories"]
    if wave not in histories:
        histories[wave] = from_table(
            _WORKER["table"],
            wave,
            country_data.data_year,
            iso3=None if _WORKER["iso3"] == "USA" else _WORKER["iso3"],
        )
    try:
        years = simulate_columns(
            plan, country_data, _COLUMNS_READ, _WORKER["us"], history=histories[wave]
        ).set_index("year")
    except Exception:  # noqa: BLE001 - a failed household is reported as missing
        return None
    out = []
    for survey_wave in later_waves:
        # wealth at the time of the survey (fieldwork in the survey year): the end of
        # the year before
        if survey_wave - 1 not in years.index:
            continue
        row = years.loc[survey_wave - 1]
        if row["at_parents"]:  # not yet a household of its own
            continue
        out.append(
            {
                "wave": wave,
                "year": survey_wave,
                "age0": age0,
                "group": group,
                # the household's type then: a couple who parted lives alone, a single
                # whose partner moved in lives as a couple
                "type": "couple" if row["married"] else "single",
                "start_type": kind,
                "wgt": weight * _households_now(plan, age0 + survey_wave - 1 - wave),
                "owned": bool(row["owned"]),
                "children": bool(row["children_at_home"] > 0),
                "wage": row["gross"],
                "wealth": row["liquid"]
                + row["retirement_account"]
                + row["home_value"]
                - row["mortgage_balance"]
                - row["student_loan_balance"],
            }
        )
    return out


def score(cells: pd.DataFrame) -> dict:
    """Errors over all cells: wealth in years of the cohort's median wages, ownership in
    percentage points; weighted by the smaller cell size."""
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
        },
        "spread_mae": float(
            np.mean(
                [
                    np.average(cells[f"{k}_err"].abs(), weights=weights)
                    for k in ("p25", "p75", "low", "high")
                ]
            )
        ),
    }


def run_countries(
    store: DataStore,
    countries=COUNTRIES,
    sample: Optional[int] = 400,
    variant: str = "actual",
    workers: int = 16,
    **plan_options,
) -> pd.DataFrame:
    """Cells of every country's backtest, together."""
    cells = []
    for iso3 in countries:
        backtest = Backtest(store, iso3, variant)
        cells.append(backtest.compare(backtest.run(sample, workers=workers, **plan_options)))
    return pd.concat(cells, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--countries", nargs="*", default=list(COUNTRIES))
    parser.add_argument("--sample", type=int, default=400)
    parser.add_argument("--variant", default="actual", choices=["actual", "model"])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out")
    parser.add_argument("--data", help="data folder (default: econ_data)")
    args = parser.parse_args()
    cells = run_countries(
        DataStore(args.data) if args.data else DataStore(),
        args.countries,
        args.sample or None,
        args.variant,
        args.workers,
    )
    for (country, kind), group in cells.groupby(["country", "type"]):
        print(country, kind, {name: round(value, 3) for name, value in score(group).items()})
    if args.out:
        cells.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
