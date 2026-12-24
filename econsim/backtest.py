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
years out of work at the national unemployment rate of the time (econsim.assumptions; one
fixed seed per household). Variant "model": the model projects pay itself from the
household's pay at the start, as the app does - a test of the earnings model as well.

    python -m econsim.backtest [--countries USA ITA] [--sample 400] [--variant actual]
                               [--out cells.csv]
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np
import pandas as pd

from .assumptions import PERMANENT_SHOCK_DEVIATION, TRANSITORY_SHOCK_DEVIATION
from .career import RANK_PERSISTENCE
from .data import DataStore
from .engine import simulate
from .history import _relative_rates, from_table
from .model import Earner, Plan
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
SPLIT = 0.6  # a couple's wages: the head's share
MIN_CELL = 40  # households in a cell (model and survey) to compare it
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
    edcl, kids, wages (gross), savings (liquid), retirement, home, mortgage, other
    debt (student loans), wealth, owner."""
    scf = pd.read_csv(store.folder / "scf_households.csv")
    if "married" not in scf:  # a build before singles were kept
        scf["married"] = 1
    return pd.DataFrame(
        {
            "year": scf["year"].astype(int),
            "wgt": scf["wgt"],
            "age": scf["age"].astype(int),
            "type": scf["married"].map(TYPE_OF_MARRIED).fillna("single"),
            "edcl": scf["edcl"].fillna(2).astype(int),
            "kids": scf["kids"].fillna(0).astype(int),
            "wages": scf["wageinc"].clip(lower=0),
            "savings": (scf["fin"] - scf["retqliq"]).clip(lower=0),
            "retirement": scf["retqliq"].clip(lower=0),
            "home": scf["houses"].clip(lower=0),
            "mortgage": scf["mrthel"].clip(lower=0),
            "other_debt": scf["edn_inst"].fillna(0).clip(lower=0),
            "wealth": scf["fin"] + scf["houses"] - scf["mrthel"] - scf["edn_inst"].fillna(0),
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
    wealth = shiw["fin"] + shiw["houses"] - shiw["mrthel"] - shiw["otherdebt"]
    return pd.DataFrame(
        {
            "year": shiw["year"].astype(int),
            "wgt": shiw["wgt"],
            "age": shiw["age"].astype(int),
            "type": shiw["married"].map(TYPE_OF_MARRIED).fillna("single"),
            "edcl": shiw["edcl"].astype(int),
            "kids": shiw["kids"].astype(int),
            "wages": gross,
            "savings": shiw["fin"].clip(lower=0),
            "retirement": 0.0,
            "home": shiw["houses"].clip(lower=0),
            "mortgage": shiw["mrthel"].clip(lower=0),
            "other_debt": shiw["otherdebt"].clip(lower=0),
            "wealth": wealth,
            "owner": shiw["owner"].astype(bool),
        }
    )


HOUSEHOLDS = {"USA": us_households, "ITA": italy_households}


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

    def points(self, group: str, kind: str, birth: int) -> dict[int, float]:
        key = (group, kind, birth)
        if key not in self._points:
            points = {}
            for wave in self.waves:
                births, wages, weights = self._cells.get(
                    (int(wave), group, kind), (np.array([]), np.array([]), np.array([]))
                )
                for half_width in (2, 4):
                    inside = np.abs(births - birth) <= half_width
                    if inside.sum() >= MIN_COHORT:
                        points[int(wave) - 1] = _weighted_median(wages[inside], weights[inside])
                        break
            self._points[key] = points
        return self._points[key]

    def path(self, group: str, kind: str, birth: int, first_year: int, n_years: int) -> np.ndarray:
        """Median wages, calendar years first_year .. + n_years - 1 (flat beyond the
        waves)."""
        points = {year: value for year, value in self.points(group, kind, birth).items()}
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


INHERITANCE_DECILES = ("p10", "p25", "p50", "p75", "p90")
INHERITANCE_SHARES = np.array([0.1, 0.25, 0.5, 0.75, 0.9])


def inheritances_drawn(
    random: np.random.Generator, table: pd.DataFrame, degree: int, ages: np.ndarray
) -> list[tuple[int, float]]:
    """Inheritances (and large gifts) a household receives at these ages: each year's
    chance for its age and degree (SCF), and an amount drawn from that group's deciles
    (log-linear between them, in years of the average wage)."""
    group = table[table["degree"] == degree]
    starts, ends = group["age_from"].to_numpy(), group["age_to"].to_numpy()
    chances = group["annual_chance"].to_numpy(float)
    amounts = np.log(group[list(INHERITANCE_DECILES)].to_numpy(float))
    received = []
    for age, draw in zip(ages, random.random(len(ages))):
        band = np.flatnonzero((starts <= age) & (ends >= age))
        if not len(band) or draw >= chances[band[0]]:
            continue
        share = random.uniform(0.05, 0.95)  # the tails beyond the deciles are not kept
        received.append(
            (int(age), float(np.exp(np.interp(share, INHERITANCE_SHARES, amounts[band[0]]))))
        )
    return received


# ---------------------------------------------------------------- the backtest
class Backtest:
    def __init__(self, store: DataStore, iso3: str = "USA", variant: str = "actual"):
        self.store, self.iso3, self.variant = store, iso3, variant
        self.country_data = store.country(iso3)
        self.households = HOUSEHOLDS[iso3](store)
        self.waves = sorted(self.households["year"].unique())
        self.last = int(max(self.waves))
        self.cohort_pay = CohortPay(self.households)
        table = (
            pd.read_csv(store.folder / "us_history.csv")
            if iso3 == "USA"
            else pd.read_csv(store.folder / "eu_history.csv")
        )
        if "iso3" in table:
            table = table[table["iso3"] == iso3]
        rates = table[table["series"] == "unemployment"].set_index("year")["value"]
        self.unemployment_by_year = (rates / 100).to_dict()
        self.wage_index = table[table["series"] == "wage"].set_index("year")["value"]
        self.cpi_index = table[table["series"] == "cpi"].set_index("year")["value"]
        inheritances = store.folder / "inheritances.csv"
        self.inheritances = pd.read_csv(inheritances) if inheritances.exists() else None
        self.replacement = (
            next(iter(self.country_data.nrr.values())).value / 100
            if self.country_data.nrr
            else 0.6
        )

    def start_households(self, wave: int, sample: Optional[int], seed: int) -> pd.DataFrame:
        households = self.households[
            (self.households["year"] == wave) & self.households["age"].between(*AGES)
        ]
        if sample:  # a random subset of each type, keeping the survey weights
            households = pd.concat(
                [
                    group.sample(min(sample, len(group)), random_state=seed)
                    for _, group in households.groupby("type")
                ]
            )
        return households

    def plan_for(self, household, wave: int, random: np.random.Generator, **plan_options):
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
        unemployment = np.array(
            [self.unemployment_by_year.get(start_year + t, 0.05) for t in range(n_years)]
        )
        earners_wanted = (SPLIT, 1 - SPLIT) if couple else (1.0, 0.0)
        if self.variant == "model" or not cohort.any():
            pay_paths = [None, None]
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
        education = EDUCATION_OF_EDCL[int(household.edcl)]
        earners = [
            Earner(
                age,
                education=education,
                pay_path=pay_paths[i],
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
                )
            )
        kids = int(min(household.kids, 2))
        births = [age - min(max(age - 28 - 3 * i, 0), 17) for i in range(kids)]
        births = sorted(births)[:2] + [None] * (2 - min(len(births), 2))
        own = bool(household.owner) and float(household.home) > 0
        actual = self.variant != "model"
        plan = Plan(
            self.iso3,
            (earners[0], earners[1]),
            start_year=start_year,
            horizon_age=age + n_years - 1,
            marriage_age=age if couple else None,
            single=not couple,
            primary_parent=1 if couple else 0,
            child_ages=tuple(births),
            buy_house_age=age,
            own_home=own,
            home_value_now=float(household.home) if own else None,
            mortgage_now=float(household.mortgage) if own else None,
            starting_savings=float(household.savings),
            starting_retirement=float(household.retirement),
            student_loan=float(household.other_debt) if self.iso3 == "USA" else 0.0,
            student_loan_rate=6.8,
            career_model=not actual,
            cohort_effects="off" if actual else "history",
            unemployment_risk=not actual,  # actual: the years out of work are drawn
            typical_student_debt=False,
            price_outlook="cpi",
            inheritances_received=inheritances,
            # renters decide whether and when to buy, in a year they move (their wait for
            # the next move drawn)
            **{
                "home_buying": "when_it_pays",
                "renter_move_phase": float(random.random()),
                **plan_options,
            },
        )
        return plan, n_years

    def average_wage(self, year: int) -> float:
        """The country's average annual wage in that year's money (the data year's,
        moved by the wage index)."""
        wages = self.wage_index
        base = int(wages.index.max())
        year = min(max(year, int(wages.index.min())), base)
        return self.country_data.average_wage.value * wages[year] / wages[base]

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
        jobs = []
        for wave in waves or self.waves:
            if wave >= self.last or wave not in self.waves:
                continue
            random = np.random.default_rng(int(wave))
            for household in self.start_households(wave, sample, seed=int(wave)).itertuples(
                index=False
            ):
                plan, _ = self.plan_for(household, int(wave), random, **plan_options)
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
        initargs = (str(self.store.folder), self.iso3)
        if workers and workers > 1:
            with ProcessPoolExecutor(
                workers, initializer=_start_worker, initargs=initargs
            ) as pool:
                results = list(pool.map(_one, jobs, chunksize=8))
        else:
            _start_worker(*initargs)
            results = [_one(job) for job in jobs]
        return pd.DataFrame([row for result in results for row in result])

    def compare(self, simulated: pd.DataFrame, min_model: int = MIN_CELL) -> pd.DataFrame:
        """Cells: start wave x later wave x 5-year birth cohort x degree group x household
        type (the type at the start; "all": both)."""
        survey = self.households.copy()
        survey["birth"] = survey["year"] - survey["age"]
        survey["group"] = survey["edcl"].map(DEGREE_GROUP_OF_EDCL)
        simulated = simulated.copy()
        simulated["birth"] = simulated["wave"] - simulated["age0"]
        both = simulated.assign(type="all")
        rows_out = []
        for (start_wave, wave, group, kind), rows in pd.concat([simulated, both]).groupby(
            ["wave", "year", "group", "type"]
        ):
            for birth_from in range(
                int(rows["birth"].min()) // 5 * 5, int(rows["birth"].max()) + 1, 5
            ):
                model_cell = rows[rows["birth"].between(birth_from, birth_from + 4)]
                survey_cell = survey[
                    (survey["year"] == wave)
                    & (survey["group"] == group)
                    & survey["birth"].between(birth_from, birth_from + 4)
                ]
                if kind != "all":
                    survey_cell = survey_cell[survey_cell["type"] == kind]
                if len(model_cell) < min_model or len(survey_cell) < MIN_CELL:
                    continue
                working = survey_cell["wages"] > 0
                income = _weighted_median(
                    survey_cell.loc[working, "wages"], survey_cell.loc[working, "wgt"]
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
                    "n_model": len(model_cell),
                    "n_survey": len(survey_cell),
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


def _start_worker(data_folder: str, iso3: str) -> None:
    warnings.simplefilter("ignore")
    store = DataStore(data_folder)
    table = (
        pd.read_csv(store.folder / "us_history.csv")
        if iso3 == "USA"
        else pd.read_csv(store.folder / "eu_history.csv")
    )
    _WORKER.update(
        store=store,
        country=store.country(iso3),
        us=store.us_params() if iso3 == "USA" else None,
        table=table,
        iso3=iso3,
        histories={},
    )


def _one(job) -> list[dict]:
    plan, wave, age0, group, kind, weight, later_waves = job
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
        result = simulate(plan, country_data, _WORKER["us"], history=histories[wave])
    except Exception:  # noqa: BLE001 - a failed household is reported as missing
        return []
    years = result.years.set_index("year")
    out = []
    for survey_wave in later_waves:
        # wealth at the time of the survey (fieldwork in the survey year): the end of
        # the year before
        if survey_wave - 1 not in years.index:
            continue
        row = years.loc[survey_wave - 1]
        out.append(
            {
                "wave": wave,
                "year": survey_wave,
                "age0": age0,
                "group": group,
                "type": kind,
                "wgt": weight,
                "owned": bool(row["owned"]),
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
