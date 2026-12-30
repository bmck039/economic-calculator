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
    log income) and averages the survey's share; owners hold the median home value, and
    as many as the survey found in debt owe the median debt (the rest own outright),
    both rising with income^0.5; financial assets follow income and tenure (the survey's
    owner / renter ratio);
  * the financial assets of the group the median household is in (owners where most own,
    renters where most rent) scaled so the population's median net wealth is the
    survey's - the others keep what the survey found;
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
import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .assumptions import DOWN_PAYMENT_HELP_CHANCE, DOWN_PAYMENT_HELP_SHARE
from .backtest import (
    _FORKING,
    EXPECTED_PARTNER_TO_AGE,
    _report_failed,
    gross_from_net_table,
    join_drawn,
    new_couple_births,
    pairing_chances,
    past_tax_factors,
)
from .career import RANK_PERSISTENCE
from .data import DataStore
from .engine import partner_age_expected, simulate_columns
from .history import from_table
from .inheritance import (
    average_wage,
    estate_scales,
    home_transfers_for,
    inheritance_chance,
    inheritances_drawn,
)
from .model import Earner, Plan
from .partners import parting_drawn, warm_mortality_factors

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
LOWEST_DECILE_LEVEL = 0.6  # income levels below it: the first decile (0.46 of the median)
SIGMA = 0.6  # spread of household income within an age
GOLDEN_RATIO_FRACTION = 0.618034  # spreads the renters' move phases evenly over 0-1
OWN_SLOPE = 1.0  # logit of owning per log income
SPLIT = 0.6
MIN_YEARS_BETWEEN_WAVES = 2  # years between waves to compare
INHERITANCE_DRAWS = 10  # lives drawn per synthetic couple (most inherit nothing)
# young adults living with their parents, followed from where Eurostat measured them
# (econsim/params/with_parents_eu.csv) into the cohorts starting at 30 and 40: start age
# of those at home -> (the band measured, years before the cohort's first wave)
AT_HOME_STARTS = {30: (25, 27), 40: (30, 32)}
WITH_PARENTS = Path(__file__).resolve().parent / "params" / "with_parents_eu.csv"
COUPLES = Path(__file__).resolve().parent / "params" / "couples_census_eu.csv"
# the children of the couples they form: as the backtest's couples (Plan.child_ages: two),
# from the year after moving in (backtest.new_couple_births)
NEW_COUPLE_CHILDREN = (1.0, 1.0)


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
        self._points_by_table: dict = {}  # (table, wave, log) -> _points

    def at(self, table: str, wave: int, age: float, log: bool = True) -> float:
        points = self._points(table, wave, log)
        if points is None:
            return float("nan")
        x, y = points
        if log:
            return float(np.exp(np.interp(age, x, y)))
        return float(np.interp(age, x, y))

    def _points(self, table: str, wave: int, log: bool):
        """A table's values by age centre (logs: of those above 0), as arrays; None with
        fewer than two. Worked out once each: the comparison asks thousands of times."""
        key = (table, wave, log)
        if key not in self._points_by_table:
            rows = self.age.get((table, wave))
            points = None
            if rows is not None:
                rows = rows.dropna(subset=["value"])
                rows = rows[rows["value"] > 0] if log else rows
                if len(rows) >= 2:
                    x, y = rows["c"].to_numpy(float), rows["value"].to_numpy(float)
                    points = (x, np.log(y) if log else y)
            self._points_by_table[key] = points
        return self._points_by_table[key]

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
        # owners with a mortgage (the survey's share in debt) and owners outright; renters
        # decide for themselves whether and when to buy (econsim.tenure)
        kinds = [
            (True, True, own_level * mortgage_factor),
            (True, False, own_level * (1 - mortgage_factor)),
            (False, False, 1 - own_level),
        ]
        for owner, in_debt, weight in kinds:
            if weight <= 1e-9:
                continue
            home_value = home * income_level**0.5 if owner else 0.0
            mortgage = debt * income_level**0.5 if in_debt else 0.0
            financial_assets = financial * income_level * (owner_ratio if owner else renter_ratio)
            rows.append(
                {
                    "k": income_level,
                    "own": owner,
                    "buy_age": int(round(age0)) if owner else None,
                    "w": weight / len(income_levels),
                    "home": home_value,
                    "mort": min(mortgage, 0.9 * home_value),
                    "mort_cap": 1.25 * home_value,
                    "fin0": financial_assets,
                }
            )
    couples = pd.DataFrame(rows)

    # the median household is an owner where most own, a renter where most rent: only that
    # group's financial assets are scaled to the median (the others keep the survey's)
    majority = (couples["own"] if own >= 0.5 else ~couples["own"]).to_numpy()

    def scaled(financial_scale):
        return couples["fin0"] * np.where(majority, financial_scale, 1.0)

    def median_net_worth(financial_scale, mortgage_scale=1.0):
        mortgage = np.minimum(
            couples["mort"] * mortgage_scale, np.maximum(couples["mort_cap"], couples["mort"])
        )
        return _weighted_median(scaled(financial_scale) + couples["home"] - mortgage, couples["w"])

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
    couples["fin"] = scaled(financial_scale)
    couples.attrs.update(
        nw=net_worth,
        inc=income,
        own=own,
        start_nw_fit=median_net_worth(financial_scale),  # the mortgages scaled already
    )
    return couples


class Inheritances:
    """Inheritances drawn for a country's synthetic couples (econsim.inheritance: the SCF's
    chances and amounts, scaled to what the country's elderly hold), in the start year's
    money: years of the average wage then, moved with real wages to the year received;
    and, where measured, a home family hands the couple (econsim.inheritance.
    home_transfers_for), the inheritances it stands for left out."""

    def __init__(self, store, iso3: str, scale: float):
        self.table = pd.read_csv(store.folder / "inheritances.csv")
        history = pd.read_csv(
            store.folder / ("us_history.csv" if iso3 == "USA" else "eu_history.csv")
        )
        if "iso3" in history:
            history = history[history["iso3"] == iso3]
        self.history, self.country_data, self.scale = history, store.country(iso3), scale
        self.homes = home_transfers_for(store.folder, iso3)
        self.wage = history[history["series"] == "wage"].set_index("year")["value"]
        self.cpi = history[history["series"] == "cpi"].set_index("year")["value"]
        self.start_wages = {}  # year -> the average wage then
        self._wages, self._prices = self.wage.to_dict(), self.cpi.to_dict()
        self._years_with_both = set(self.wage.index) & set(self.cpi.index)

    def real_wage_change(self, year0: int, year: int) -> float:
        if not {year0, year} <= self._years_with_both:
            return 1.0
        wages, prices = self._wages, self._prices
        return (wages[year] / wages[year0]) / (prices[year] / prices[year0])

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

    def life(self, random, degree: int, age0: int, year0: int, years: int) -> tuple:
        """One life's inheritances, and the age a home is received (None: none)."""
        received = self.drawn(random, degree, age0, year0, years)
        if self.homes is None:
            return received, None
        home_age, _ = self.homes.drawn(random, "any", age0, years)
        kept = []
        for age, amount in received:
            chance = inheritance_chance(self.table, degree, age)
            home = self.homes.home_chance("any", age)
            dropped = min(home / chance, 1.0) if chance > 0 else 1.0
            if random.random() >= dropped:
                kept.append((age, amount))
        return tuple(kept), home_age


def inheritance_histories(
    inheritances: Optional[Inheritances],
    seed: tuple,
    degree: int,
    age0: int,
    year0: int,
    years: int,
) -> list[tuple[tuple, float]]:
    """INHERITANCE_DRAWS lives' inheritances (and home received) for one couple, as
    ((inheritances, home age), share of the draws): the draws without any merged into
    one."""
    if inheritances is None:
        return [(((), None), 1.0)]
    random = np.random.default_rng(list(seed))
    lives = [
        inheritances.life(random, degree, age0, year0, years) for _ in range(INHERITANCE_DRAWS)
    ]
    empty = ((), None)
    none = sum(1 for life in lives if life == empty) / INHERITANCE_DRAWS
    return ([(empty, none)] if none else []) + [
        (life, 1 / INHERITANCE_DRAWS) for life in lives if life != empty
    ]


class WithParents:
    """The share of a country's young adults living with their parents, by age band and
    year (Eurostat ilc_lvps08: tools/with_parents.py); a year not measured takes the
    nearest one's."""

    def __init__(self, iso3: str, path: Path = WITH_PARENTS):
        table = pd.read_csv(path) if path.exists() else pd.DataFrame()
        self.shares = (
            {
                band: rows.set_index("year")["share"].sort_index()
                for band, rows in table[table["iso3"] == iso3].groupby("age_from")
            }
            if not table.empty
            else {}
        )

    def share(self, age_from: int, year: int) -> Optional[float]:
        series = self.shares.get(age_from)
        if series is None or series.empty:
            return None
        nearest = series.index[np.argmin(np.abs(series.index.to_numpy() - year))]
        return float(series[nearest])


class CensusCoupling:
    """The share of a country's adults living in a couple by age, in the censuses of
    2001, 2011 and 2021 (tools/with_parents.py), linear between band centres and census
    years (the nearest census beyond them): how a single pairs up (backtest.
    pairing_chances) - by its own cohort's path from census to census, or (what it
    expects) by its elders in its own year."""

    def __init__(self, iso3: str, path: Path = COUPLES):
        table = pd.read_csv(path) if path.exists() else pd.DataFrame()
        table = table[table["iso3"] == iso3] if not table.empty else table
        self.iso3 = iso3
        self.by_census = {
            int(year): (
                (rows["age_from"] + rows["age_to"]).to_numpy(float) / 2,
                rows["share"].to_numpy(float),
            )
            for year, rows in (table.groupby("year") if not table.empty else [])
        }
        self.years = sorted(self.by_census)

    def share(self, age: float, year: float) -> Optional[float]:
        if not self.years:
            return None
        at_census = [
            float(np.interp(age, *self.by_census[census_year])) for census_year in self.years
        ]
        return float(np.interp(year, self.years, at_census))

    def joins_drawn(self, random, age: int, year: int, n_years: int, education: str):
        """The years until a single (age in year) moves in with a partner, as its cohort's
        adults paired up (None: not within n_years)."""
        later = [(span, self.share(age + span, year + span)) for span in range(1, n_years)]
        spans, chances = pairing_chances(
            self.iso3, year, age, education, self.share(age, year), later
        )
        return join_drawn(random, spans, chances, n_years)

    def expected(self, age: int, year: int, education: str) -> tuple:
        """The chance it sees of a partner by each later age (Plan.partner_expected)."""
        later = [
            (later_age - age, self.share(later_age, year))
            for later_age in range(age + 1, EXPECTED_PARTNER_TO_AGE + 1)
        ]
        spans, chances = pairing_chances(
            self.iso3, year, age, education, self.share(age, year), later
        )
        return tuple(zip((age + span for span in spans[1:]), chances[1:]))


def at_home_cells(
    tables: Tables,
    wave0: int,
    age0: int,
    year0: int,
    years: int,
    with_parents: WithParents,
    coupling: CensusCoupling,
    inheritances: Optional[Inheritances],
) -> list[dict]:
    """Young adults of a cohort living with their parents, as Eurostat found them some
    years before the cohort's first wave (AT_HOME_STARTS): singles at the cohort's five
    income levels, earning a couple's first earner's share, with no savings yet. Each
    may pair up as its cohort's adults did (CensusCoupling), expecting a partner and
    children as its elders then had them, and decides when to leave (econsim.engine: the
    rent saved at home against a home of its own; with a partner, they leave together).
    Those still at home in the first wave who have left by a later one join the cohort's
    households there (compare). Inheritances, a home from family and help with buying are
    drawn as for the couples."""
    if age0 not in AT_HOME_STARTS:
        return []
    band, start_age = AT_HOME_STARTS[age0]
    lead = age0 - start_age
    start_year = year0 - lead
    share = with_parents.share(band, start_year)
    if not share:
        return []
    path = income_path(tables, wave0, age0, start_year, years + lead) * 1000
    if not np.isfinite(path).all():
        return []
    jobs = []
    for i, income_level in enumerate(np.exp(SIGMA * DECILE_NORMAL_SCORES)):
        pay_path = path * np.exp(np.log(income_level) * RANK_PERSISTENCE ** np.arange(len(path)))
        degree = int(income_level > 1)
        education = education_of(income_level)
        seed = (wave0, age0, 100 + i, sum(map(ord, tables.iso3)))
        family = single_family(
            np.random.default_rng(list(seed) + [1]),
            coupling,
            start_age,
            start_year,
            len(path),
            education,
        )
        lent_homes = lent_home_branches(
            inheritances, np.random.default_rng(list(seed) + [2]), start_age, start_year, len(path)
        )
        scale = inheritances.scale if inheritances is not None else 1.0
        helped = min(DOWN_PAYMENT_HELP_SHARE * scale, 1.0)
        helps = ((0.0, 1 - DOWN_PAYMENT_HELP_CHANCE), (helped, DOWN_PAYMENT_HELP_CHANCE))
        for ((received, home_age), weight), (help_share, help_weight), (
            lent,
            lent_weight,
        ) in itertools.product(
            inheritance_histories(inheritances, seed, degree, start_age, start_year, len(path)),
            helps,
            lent_homes,
        ):
            if lent:  # a home lent is handed over when it is (or taken back)
                home_age = lent["home_received_age"]
            jobs.append(
                {
                    "iso3": tables.iso3,
                    "w0": wave0,
                    "a0": age0,
                    "age": start_age,
                    "lead": lead,
                    "at_home_share": share,
                    "y0": start_year,
                    "years": len(path),
                    "hh": 100 + i,
                    "w": weight * help_weight * lent_weight / len(DECILE_NORMAL_SCORES),
                    "rent_free": bool(lent),
                    "rent_free_ends_age": lent.get("rent_free_ends_age") if lent else None,
                    "help": help_share,
                    "own": False,
                    "buy_age": None,
                    "home": 0.0,
                    "mort": 0.0,
                    "fin": 0.0,
                    "pay": tuple(pay_path),
                    "inherited": received,
                    "education": education,
                    "home_age": home_age,
                    **family,
                }
            )
    return jobs


def lent_home_branches(
    inheritances: Optional[Inheritances], random, age: int, year: int, years: int
) -> list[tuple[dict, float]]:
    """A young adult at home has a home family lends it to go to as often as young heads
    of its age then live in one (econsim.inheritance.home_transfers_for), and that home is
    handed over or taken back as in Italy: (the lent home's ages - none: no home lent -
    and the share of young adults each stands for)."""
    homes = inheritances.homes if inheritances is not None else None
    share = homes.free_share(year, age) if homes is not None else 0.0
    if share <= 0:
        return [({}, 1.0)]
    received_age, ends_age = homes.drawn(random, "rent_free", age, years)
    lent = {"home_received_age": received_age, "rent_free_ends_age": ends_age}
    return [({}, 1 - share), (lent, share)]


def single_family(
    random: np.random.Generator,
    coupling: CensusCoupling,
    age: int,
    year: int,
    years: int,
    education: str,
) -> dict:
    """A single's partner and children: when a partner moves in (drawn: CensusCoupling)
    and the births after, and the partner and children it expects."""
    joins = coupling.joins_drawn(random, age, year, years, education)
    births = (
        new_couple_births(random.random, NEW_COUPLE_CHILDREN, 0, age + joins)
        if joins is not None
        else []
    )
    chances = coupling.expected(age, year, education)
    partner_age = partner_age_expected(chances, age, age)
    expected_births = (
        new_couple_births(lambda: 0.5, NEW_COUPLE_CHILDREN, 0, partner_age)
        if partner_age is not None
        else []
    )
    births = [birth_age for birth_age in births if birth_age - age < years]
    return {
        "joins": joins,
        "births": tuple(births) + (None,) * (2 - len(births)),
        "partner_expected": chances,
        "children_expected": tuple(birth_age - partner_age for birth_age in expected_births),
    }


def spread_evenly(weights, random) -> np.ndarray:
    """A point in 0-1 for each of a cell's households, spread by their weights: in a drawn
    order, each at the middle of its own share of 0-1, all turned by one drawn amount.
    Each household meets an event as often as its chance, and the cell's households,
    weighted, about that often between them (points of their own can all sit near an
    event, or far from one, and leave a cell with none of it or much too much)."""
    weights = np.asarray(weights, float)
    if not len(weights) or weights.sum() <= 0:
        return np.zeros(len(weights))
    order = random.permutation(len(weights))
    shares = weights[order] / weights.sum()
    points = np.empty(len(weights))
    points[order] = (np.cumsum(shares) - shares / 2 + random.random()) % 1.0
    return points


def owner_exit_phases(owns, weights, seed) -> list:
    """Where each of a cell's owners starts on the way to its next sale (Plan.owner_exit_phase):
    spread by weight, so a cell's owners sell, between them, about as often as the yearly
    chances say; renters get 0."""
    owns = np.asarray(owns, bool)
    phases = np.zeros(len(owns))
    phases[owns] = spread_evenly(np.asarray(weights, float)[owns], np.random.default_rng(seed))
    return [float(phase) for phase in phases]


def parting_quantiles(weights, seed) -> list:
    """Where each of a cell's couples stands among the chances of parting (partners.
    parting_drawn's quantile): spread by weight, so about as many part as the chances say."""
    return [float(point) for point in spread_evenly(weights, np.random.default_rng(seed))]


def education_of(income_level: float) -> str:
    """The better-paid stand for those with a degree (SCF chances by degree; partings by
    education), the worst-paid for those without upper secondary."""
    if income_level > 1:
        return "bachelor"
    return "below_upper_secondary" if income_level < LOWEST_DECILE_LEVEL else "upper_secondary"


def cells_for(
    tables: Tables,
    data_year: int,
    plan_options: Optional[dict] = None,
    inheritances: Optional[Inheritances] = None,
) -> list[dict]:
    jobs = []
    with_parents, coupling = WithParents(tables.iso3), CensusCoupling(tables.iso3)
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
            cell_seed = (wave0, age0, sum(map(ord, tables.iso3)))
            exit_phases = owner_exit_phases(couples["own"], couples["w"], seed=cell_seed)
            parting_points = parting_quantiles(couples["w"], seed=(*cell_seed, 1))
            for i, couple in enumerate(couples.itertuples(index=False)):
                pay_path = path * np.exp(np.log(couple.k) * RANK_PERSISTENCE ** np.arange(years))
                degree = int(couple.k > 1)
                education = education_of(couple.k)
                seed = (wave0, age0, i, sum(map(ord, tables.iso3)))
                # family helps with a first home for a share of renters (as US first-time
                # buyers): each renter couple stands for both, in proportion
                scale = inheritances.scale if inheritances is not None else 1.0
                helped = min(DOWN_PAYMENT_HELP_SHARE * scale, 1.0)
                helps = (
                    ((0.0, 1.0),)
                    if couple.own
                    else ((0.0, 1 - DOWN_PAYMENT_HELP_CHANCE), (helped, DOWN_PAYMENT_HELP_CHANCE))
                )
                for ((received, home_age), share), (help_share, help_weight) in itertools.product(
                    inheritance_histories(
                        inheritances, seed, degree, int(round(age0)), year0, years
                    ),
                    helps,
                ):
                    jobs.append(
                        {
                            "iso3": tables.iso3,
                            "w0": wave0,
                            "a0": age0,
                            "y0": year0,
                            "years": years,
                            "hh": i,
                            "w": couple.w * share * help_weight,
                            "help": help_share,
                            "own": couple.own,
                            "buy_age": couple.buy_age,
                            "home": couple.home,
                            "mort": couple.mort,
                            "fin": couple.fin,
                            "pay": tuple(pay_path),
                            "inherited": received,
                            "education": education,
                            "home_age": home_age,
                            "exit_phase": exit_phases[i],
                            "parting_quantile": parting_points[i],
                            "data_year": data_year,
                            "kw": plan_options or {},
                        }
                    )
            jobs += [
                {**job, "data_year": data_year, "kw": plan_options or {}}
                for job in at_home_cells(
                    tables, wave0, age0, year0, years, with_parents, coupling, inheritances
                )
            ]
    for number, job in enumerate(jobs):
        job["id"] = number
    return jobs


# ------------------------------------------------------------ simulation (workers)
_STORE = None
# the columns of a run's years the comparison reads
_COLUMNS_READ = (
    "owned",
    "liquid",
    "retirement_account",
    "home_value",
    "mortgage_balance",
    "student_loan_balance",
    "at_parents",
    "married",
)


# The store the workers use, its countries and histories built once in the parent and
# shared with the workers it forks (a country takes seconds to build)
_PREPARED: dict = {}


def _prepared_store(data_folder: str, store: Optional[DataStore] = None) -> DataStore:
    if data_folder not in _PREPARED:
        prepared = store if store is not None else DataStore(data_folder)
        prepared._countries, prepared._histories = {}, {}
        prepared._eu_history = (
            pd.read_csv(Path(data_folder) / "eu_history.csv")
            if (Path(data_folder) / "eu_history.csv").exists()
            else pd.DataFrame()
        )
        prepared._us_history = pd.read_csv(Path(data_folder) / "us_history.csv")
        _PREPARED[data_folder] = prepared
    return _PREPARED[data_folder]


def _prepare(store: DataStore, jobs: list) -> None:
    """Every country and start year's history the jobs need, built before the workers
    start."""
    prepared = _prepared_store(str(store.folder), store)
    for iso3, start_year in sorted({(job["iso3"], job["y0"]) for job in jobs}):
        _country_and_history(prepared, iso3, start_year)
    warm_mortality_factors({job["iso3"] for job in jobs})  # once here, not in every worker


def _country_and_history(prepared: DataStore, iso3: str, start_year: int):
    if iso3 not in prepared._countries:
        prepared._countries[iso3] = prepared.country(iso3)
    country_data = prepared._countries[iso3]
    key = (iso3, start_year)
    if key not in prepared._histories:
        prepared._histories[key] = (
            from_table(prepared._us_history, start_year, country_data.data_year)
            if iso3 == "USA"
            else from_table(prepared._eu_history, start_year, country_data.data_year, iso3=iso3)
        )
    return country_data, prepared._histories[key]


def _start_worker(data_folder):
    global _STORE
    warnings.simplefilter("ignore")
    _STORE = _prepared_store(data_folder)  # forked from the parent: already built


def _one(job):
    iso3 = job["iso3"]
    country_data, history = _country_and_history(_STORE, iso3, job["y0"])
    age = int(job.get("age", round(job["a0"])))
    lead = int(job.get("lead", 0))
    # a single living with its parents: alone until a partner moves in (if one does)
    joins = job.get("joins") if lead else 0
    single = joins is None
    # a couple may part (a death or a divorce): where it stands among the chances (its
    # cell's couples spread evenly), or drawn from the household's own seed
    parting = (
        parting_drawn(
            np.random.default_rng((int(job["hh"]), int(job["y0"]), age)),
            iso3,
            job["y0"] + joins,
            age + joins,
            job["years"] - joins,
            job.get("education"),
            quantile=job.get("parting_quantile"),
        )
        if not single
        else None
    )
    earners = [
        Earner(
            age,
            pay_path=tuple(pay * split for pay in job["pay"]),
            works=not (single and i == 1),
        )
        for i, split in enumerate((SPLIT, 1 - SPLIT))
    ]
    family = (
        {
            "single": single,
            "partner_joins_age": None if single else age + joins,
            "primary_parent": 0,
            "child_ages": job["births"],
            "partner_expected": job["partner_expected"],
            "children_expected": job["children_expected"],
        }
        if lead
        else {}
    )
    plan = Plan(
        iso3,
        (earners[0], earners[1]),
        start_year=job["y0"],
        horizon_age=age + job["years"] - 1,
        marriage_age=None if single else age + joins,
        **family,
        buy_house_age=age,
        home_buying="when_it_pays",
        # the renters of a cell wait different times for their next move
        renter_move_phase=(job["hh"] * GOLDEN_RATIO_FRACTION) % 1.0,
        owner_exits=True,  # owners sell and rent as often as owners do
        owner_exit_phase=job.get("exit_phase", (job["hh"] * GOLDEN_RATIO_FRACTION + 0.5) % 1.0),
        own_home=job["own"],
        home_value_now=job["home"] if job["own"] else None,
        mortgage_now=job["mort"] if job["own"] else None,
        starting_savings=job["fin"],
        starting_retirement=0.0,
        career_model=False,
        cohort_effects="off",
        typical_student_debt=False,
        inheritances_received=job.get("inherited", ()),
        home_received_age=job.get("home_age"),
        with_parents=lead > 0,
        rent_free=job.get("rent_free", False),
        rent_free_ends_age=job.get("rent_free_ends_age"),
        down_payment_help=job.get("help", 0.0),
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
        years = simulate_columns(
            plan,
            country_data,
            _COLUMNS_READ,
            _STORE.us_params() if iso3 == "USA" else None,
            history=history,
        )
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
        - years["student_loan_balance"]
    )
    return [
        {
            "iso3": iso3,
            "w0": job["w0"],
            "a0": job["a0"],
            "hh": job["hh"],
            "id": job.get("id", 0),
            "w": job["w"],
            # years from the cohort's first wave (those at home start before it)
            "t": int(t) - lead,
            "nw": float(net_worth.iloc[t]),
            "owned": bool(years["owned"].iloc[t]),
            "at_home_share": job.get("at_home_share", 0.0) if lead else 0.0,
            "at_parents": bool(years["at_parents"].iloc[t]),
            "married": bool(years["married"].iloc[t]),
        }
        for t in range(len(years))
    ]


# (data folder, id of the tables, countries, inherit) -> (the tables, tables by country,
# cells): built once, an estimation runs the same cells at every set of preferences
_CELLS: dict = {}


def _cells(store, tables: pd.DataFrame, countries: tuple, inherit: bool) -> tuple[dict, list]:
    """Each country's tables and the couples started from them (without plan options)."""
    key = (str(store.folder), id(tables), countries, inherit)
    if key not in _CELLS or _CELLS[key][0] is not tables:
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
                tables_by_country[iso3], store.country(iso3).data_year, None, inheritances
            )
        _CELLS[key] = (tables, tables_by_country, jobs)
    return _CELLS[key][1], _CELLS[key][2]


def run(
    store,
    tables: pd.DataFrame,
    countries,
    workers: int = 16,
    inherit: bool = True,
    **plan_options,
) -> tuple[pd.DataFrame, dict]:
    tables_by_country, jobs = _cells(store, tables, tuple(countries), inherit)
    jobs = [{**job, "kw": plan_options} for job in jobs]
    _prepare(store, jobs)
    if workers and workers > 1:
        with ProcessPoolExecutor(
            workers,
            mp_context=_FORKING,
            initializer=_start_worker,
            initargs=(str(store.folder),),
        ) as pool:
            # the longest runs first (fewer idle workers at the end), results in job order
            order = sorted(range(len(jobs)), key=lambda i: -jobs[i]["years"])
            results = [None] * len(jobs)
            for i, result in zip(order, pool.map(_one, [jobs[i] for i in order], chunksize=4)):
                results[i] = result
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
    for (iso3, wave0, age0), frame in simulated.groupby(["iso3", "w0", "a0"]):
        tables = tables_by_country[iso3]
        fieldwork0 = tables.fieldwork[wave0]
        at_home = frame["at_home_share"].to_numpy() > 0
        rows = {
            column: frame.loc[~at_home, column].to_numpy() for column in ("t", "nw", "w", "owned")
        }
        start_rows = _in_year(rows, 0)
        young = _at_home_followed(frame[at_home])
        for wave1 in tables.waves:
            if wave1 <= wave0 or tables.fieldwork[wave1] - fieldwork0 < MIN_YEARS_BETWEEN_WAVES:
                continue
            years_on = tables.fieldwork[wave1] - fieldwork0
            t = int(np.floor(years_on + 0.5))
            model_rows = _in_year(rows, t)
            if len(model_rows["w"]) < 4:
                continue
            model_rows = _with_households_formed(
                model_rows, young, t, _with_parents(iso3).share(30, int(tables.fieldwork[wave1]))
            )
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


@lru_cache(maxsize=None)
def _with_parents(iso3: str) -> WithParents:
    return WithParents(iso3)


def _at_home_followed(frame: pd.DataFrame) -> Optional[dict]:
    """A cell's young adults followed from their parents' home: who was still at home in
    the cohort's first wave, and the weight each such household carries (at_home_cells)."""
    if frame.empty:
        return None
    first = frame[frame["t"] == 0]
    if first.empty or first["w"].sum() <= 0:
        return None
    share = float(frame["at_home_share"].iloc[0])
    # the share of them still at home then, of those Eurostat found at home
    still = float(np.average(first["at_parents"], weights=first["w"]))
    # the cohort's households then stand for those not at home: 1 - share x still of it;
    # those at home are share of it, each weighed against the couples' weights (1 in all)
    scale = share / (1 - share * still) if share * still < 1 else 0.0
    return {
        "frame": frame,
        "at_first_wave": set(first.loc[first["at_parents"], "id"]),
        "scale": scale,
    }


def _with_households_formed(
    model_rows: dict, young: Optional[dict], t: int, partners_at_home: Optional[float]
) -> dict:
    """The cohort's households in year t of its run: the couples followed, and the
    households formed by those still with their parents in the first wave who have
    left since. One who left alone forms a household; one who left with a partner forms
    one with another who was at home (the chance a partner of its age still is:
    partners_at_home), two of them one household - and none by joining a partner who
    had a home of their own already (a household the cohort had)."""
    if young is None or not young["at_first_wave"]:
        return model_rows
    frame = young["frame"]
    formed = frame[
        (frame["t"] == t) & ~frame["at_parents"] & frame["id"].isin(young["at_first_wave"])
    ]
    if formed.empty:
        return model_rows
    return {
        "t": np.concatenate([model_rows["t"], formed["t"].to_numpy()]),
        "nw": np.concatenate([model_rows["nw"], formed["nw"].to_numpy()]),
        "w": np.concatenate(
            [
                model_rows["w"],
                formed["w"].to_numpy()
                * young["scale"]
                * np.where(formed["married"], (partners_at_home or 0.0) / 2, 1.0),
            ]
        ),
        "owned": np.concatenate([model_rows["owned"], formed["owned"].to_numpy()]),
    }


def _in_year(rows: dict, t: int) -> dict:
    """A cell's simulated couples in year t of their run (arrays by column)."""
    inside = rows["t"] == t
    return {column: values[inside] for column, values in rows.items()}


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
