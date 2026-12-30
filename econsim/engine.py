"""Year-by-year life-plan simulation (no UI code: testable on its own).

Conventions
-----------
* All money is simulated in NOMINAL local currency. Data defaults are in the
  country's data year prices and are first rolled to the start year. Prices grow
  with `inflation`; wages with inflation + real wage growth; a fixed-rate mortgage
  payment stays fixed in nominal terms (so it shrinks in real terms).
* `to_display()` converts the result to real (start-year prices) and/or USD /
  international dollars at start-year exchange rates / PPPs.
* Ages: events are keyed to partner 1's age.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .assumptions import (
    BORROW_LIMIT,
    BUYER_RESERVE_MONTHS,
    CAR_ELASTICITY,
    CAREER_START_AGE,
    CHURCH_TAX,
    EXIT_DECISION_AGE,
    FPL_2025,
    HOME_DRIFT,
    HOME_PURCHASE_YEARS_TRIED,
    HOUSING_ELASTICITY,
    INDEPENDENCE_VALUE,
    LAST_BIRTH_AGE,
    LEAVING_YEARS_TRIED,
    MOVING_PCT,
    OECD_CAREER_START,
    OWNER_CHILD_FACTOR,
    OWNER_CHILD_FACTOR_ELSEWHERE,
    OWNER_EXITS,
    OWNER_MOVES,
    OWNING_VALUE,
    OWNING_VALUE_CHILDREN,
    PATIENCE,
    PER_PERSON_LINES,
    PLAN_BORROW_LIMIT,
    PORTFOLIO_HALFWAY_WEALTH,
    PRICE_TREND_YEARS,
    PURCHASE_YEARS_TRIED,
    REFINANCE_COUNTRIES,
    RENT_BURDEN_MAX,
    RENT_ELASTICITY,
    RENTER_MOVES,
    SELLING_PCT,
    SELLING_PCT_BY_COUNTRY,
    SINGLE_HOME,
    SINGLE_PER_PERSON,
    SINGLE_SHARED,
    SPOUSE_PENSION_SHARE,
    STARTER_HOME_STEPS,
    SUBSISTENCE_SHARE,
    SURVIVOR_PENSION_SHARE,
    SURVIVOR_PENSION_SHARE_ELSEWHERE,
    SWISS_STYLE_MORTGAGE,
    YOUNG_DRIVER,
)
from .career import RANK_PERSISTENCE
from .cohort import from_relative, to_relative
from .consumption import Outlook, path_value, solve
from .household import (
    childcare_need,
    cut_extras,
    cut_living_costs,
    earnings_setup,
    health_cost,
    job_loss_months,
    leave_months,
    leave_schedule,
    life_events,
    living_budget,
    loan_limits,
    mortgage_terms,
    mortgage_year,
    new_loan_rate,
    own_cost_index,
    owner_costs,
    pension_contribution,
    price_paths,
    purchase_tax,
    spending_scale,
    student_loan_year,
    summarise,
)
from .inputs import horizon_default, pay_factor_for_education, resolve, unemployment_rate_for
from .model import CountryData, Plan
from .money import (
    annual_payment,
    replacement_rate_at,
    replacement_rate_in_month,
    roll_to_year,
    value_at_age,
    zero_if_missing,
)
from .params import us_federal_rules
from .partners import death_chance, divorce_chance, divorce_factor
from .tax import (
    USParams,
    household_income_tax,
    local_rates,
    us_expat_tax,
    us_fica,
    us_resident_tax,
    youth_tax_factor,
)
from .tenure import capital_recovery, owning_costs


@dataclass
class Result:
    years: pd.DataFrame  # one row per simulated year, nominal local
    events: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    inputs: dict = field(default_factory=dict)  # resolved inputs with provenance
    summary: dict = field(default_factory=dict)  # pension rights etc. (start-year money)
    career: list = field(default_factory=list)  # career.CareerPath per earner (US)


def simulate(
    plan: Plan, country_data: CountryData, us: USParams | None = None, history=None
) -> Result:
    """history: an econsim.history.History - what actually happened from the start year
    (prices, wages, home prices, rents, rates, returns, unemployment) in place of the
    forecasts; levels (budget, rents, home prices) are taken back to the start year by
    their own price indices. For backtests."""
    return _Simulation(plan, country_data, us, history).run()


def simulate_columns(
    plan: Plan,
    country_data: CountryData,
    columns: tuple[str, ...],
    us: USParams | None = None,
    history=None,
) -> pd.DataFrame:
    """The same run as simulate, but only these columns of its years (missing values 0,
    as in Result.years), without the rest of the table, the summary or the household's
    own cost index: for the backtests, which read a few columns of many runs."""
    simulation = _Simulation(plan, country_data, us, history)
    simulation.cost_index_wanted = False
    rows = simulation.run_years()
    return pd.DataFrame({column: [row.get(column) for row in rows] for column in columns}).fillna(
        0.0
    )


# what a household spends on everyday living (the life-cycle plan sets their total;
# econsim.consumption) - everything else is committed: housing, health, care, loans, taxes
CONSUMPTION_LINES = {"children", "cars", "public_transport"}
# an owner's housing costs (instead of rent)
OWNER_LINES = ("mortgage_payment", "owner_costs", "mortgage_insurance", "mortgage_interest_relief")


def survivor_pension(iso3: str, own: float, late_partners: float) -> float:
    """A widow's or widower's pension (own and survivor's) from their own and the late
    partner's (assumptions.SURVIVOR_PENSION_SHARE)."""
    share = SURVIVOR_PENSION_SHARE.get(iso3, SURVIVOR_PENSION_SHARE_ELSEWHERE)
    if share is None:  # the larger of the two
        return max(own, late_partners)
    return own + share * late_partners


_IS_CONSUMPTION: dict[str, bool] = {}  # line -> is_consumption, as lines come


def is_consumption(line: str) -> bool:
    known = _IS_CONSUMPTION.get(line)
    if known is None:
        known = _IS_CONSUMPTION[line] = line.startswith("budget:") or line in CONSUMPTION_LINES
    return known


class _Year:
    """What one simulated year has worked out so far (its ages, price levels, incomes,
    taxes and spending), passed from one stage of the year to the next."""

    def __init__(self, t: int, ages: tuple[int, int]):
        self.t = t
        self.age1, self.age2 = ages
        self.ages = ages


def partner_age_expected(points: tuple, start_age: int, age: int) -> int | None:
    """The age at which a single of this age expects a partner to move in: when half the
    chance of one it has left has come, by the chances from its start age (points: age,
    the chance one has moved in by then; Plan.partner_expected). None: it expects none."""
    if not points:
        return None
    ages = np.array([start_age] + [point[0] for point in points], dtype=float)
    chances = np.maximum.accumulate(np.array([0.0] + [point[1] for point in points], dtype=float))
    reached = float(np.interp(age, ages, chances))
    wanted = reached + 0.5 * (1 - reached)
    if chances[-1] < wanted:
        return None
    first = int(np.argmax(chances >= wanted))
    before = max(first - 1, 0)
    span = chances[first] - chances[before]
    at = (
        ages[before] + (wanted - chances[before]) / span * (ages[first] - ages[before])
        if span > 0
        else ages[first]
    )
    return max(int(np.ceil(at)), age + 1)


class _Simulation:
    """One household from the start age to the horizon. __init__ resolves the inputs and
    sets up everything fixed for the whole run (price paths, pay, the living budget,
    lending rules, the starting balances); `_year` then runs one year, stage by stage,
    and moves the balances on."""

    # ------------------------------------------------------------------ setup
    def __init__(
        self,
        plan: Plan,
        country_data: CountryData,
        us: USParams | None,
        history,
        expecting: bool = False,
        earnings: tuple | None = None,
    ):
        """expecting: this run only works out what the household expects (its income and
        committed costs, spending as its peers do, the planned home bought on time) for
        the life-cycle plan of the real run. earnings: the real run's pay setup (the same
        for both)."""
        self.plan, self.country_data, self.us, self.history = plan, country_data, us, history
        self.expecting = expecting
        # the rows keep what the own cost index needs (_result): not in an outlook's run
        self.cost_index_wanted = not expecting
        self._taxes_worked_out: dict = {}  # what taxes depends on -> its result
        self.actual_price_level = None  # the outlook run: the real run's price levels
        self.pay_seen_in = 0  # the outlook run: the year the household plans in
        inputs = self.inputs = resolve(plan, country_data)
        self.inflation = inputs["inflation"]["value"] / 100
        self.real_wage_growth = inputs["real_wage_growth"]["value"] / 100
        real_home_growth = inputs["home_real_appreciation"]["value"] / 100
        self.household_rules, self.lending_rules = (
            country_data.household_rules or {},
            country_data.lending_rules or {},
        )
        self.tax_drag = zero_if_missing(self.household_rules.get("invest_tax_drag"))
        self.investment_return = (inputs["return_nominal"]["value"] - self.tax_drag) / 100
        self.cash_return, self.debt_rate = (
            inputs["cash_return"]["value"] / 100,
            plan.debt_rate / 100,
        )
        self.deposit_return = inputs["deposit_return"]["value"] / 100
        self.deposit_share = min(max(inputs["deposit_share"]["value"] / 100, 0.0), 1.0)
        self.equity_share = inputs["equity_share"]["value"] / 100
        self.student_loan_rate = inputs["student_loan_rate"]["value"] / 100
        self.student_loan_years = max(int(inputs["student_loan_years"]["value"]), 1)
        self.retirement_age = int(round(inputs["retirement_age"]["value"]))
        if history is not None and plan.retirement_age is None and country_data.exit_age:
            self.retirement_age = self._exit_age_back_then()
        self.horizon_age = int(round(inputs["horizon_age"]["value"]))
        home_trend = inputs.get("home_trend_10y", {}).get("value")
        rent_trend = inputs.get("rent_trend_10y", {}).get("value", home_trend)
        self.start_year = plan.start_year
        self.data_year = country_data.data_year
        self.cpi = country_data.cpi or None

        self.earner1, self.earner2 = plan.earners
        self.n_years = max(self.horizon_age - self.earner1.age + 1, 1)
        self.life_end = int(round(horizon_default(plan, country_data).value))
        (
            self.inflation_path,
            self.price_level,
            self.real_wage_level,
            self.real_home_price_index,
            self.real_rent_index,
        ) = price_paths(
            self.n_years,
            self.inflation,
            inputs.get("inflation_next_5y", {}).get("value"),
            self.real_wage_growth,
            self.history,
            home_trend,
            rent_trend,
            real_home_growth,
        )
        self.warnings: list[str] = []
        self.events: list[dict] = []
        self.rows: list[dict] = []
        self.us_resident = country_data.iso3 == "USA" and us is not None
        self.cohort, self.cohort_mode = country_data.cohort, plan.cohort_effects
        (
            self.earnings_profiles,
            self.cohort_pay,
            self.career_paths,
            self.career_data,
            self.pay_rank_factor,
        ) = earnings or earnings_setup(
            plan, country_data, inputs, self.n_years, self.to_start_money, self.warnings
        )
        self.earnings_year = country_data.earnings_source.year
        self.first_birth_t = min(
            (
                birth_age - self.earner1.age
                for birth_age in plan.child_ages
                if birth_age is not None
            ),
            default=None,
        )
        self.average_wage0 = self.to_start_money(
            country_data.average_wage.value, country_data.average_wage.year
        )
        self._setup_costs()
        if self.history is not None:
            self._note_missing_history()
        self._setup_family()
        self._setup_housing()
        self.rent_free = self.rent_free and not self.owned
        self._setup_balances()
        self.policy = None
        if not expecting and plan.consumption == "life_cycle":
            self._plan_consumption()

    def _exit_age_back_then(self) -> int:
        """Backtests: the average age people left the labour market (OECD) in the year the
        household's head was about to (from 60; the nearest year with data)."""
        exits = self.country_data.exit_age
        year = self.plan.start_year + max(EXIT_DECISION_AGE - self.plan.earners[0].age, 0)
        year = min(max(year, min(exits)), max(exits))
        nearest = min(exits, key=lambda known: abs(known - year))
        self.inputs["retirement_age"] = {
            **self.inputs["retirement_age"],
            "value": exits[nearest],
            "source": f"OECD: average age of leaving the labour market in {nearest}",
        }
        return int(round(exits[nearest]))

    def _plan_consumption(self) -> None:
        """What the household expects (a run under the outlook it could see at the start:
        econsim.history.History.expected), and its consumption plan for it."""
        self._expect(self._foreseen(self.plan))
        if self.at_parents:
            self._plan_leaving_home(0)
            return
        if not self.owned and self.expected_bought_t is not None:
            self.planned_buy_t = self._best_purchase_year(
                0, self.expected_bought_t, may_rent=self.plan.home_buying == "when_it_pays"
            )
            self.expected_committed = (
                self._committed_buying_at(self.planned_buy_t)
                if self.planned_buy_t is not None
                else self._renting_committed()
            )
        self._solve_consumption(0)

    def _foreseen(self, plan: Plan, t: int = 0) -> Plan:
        """The plan as the household sees it in year t before the unforeseen happens: no
        partner leaving, and none moving in when it does - a single plans for the partner
        and children it expects (Plan.partner_expected), or none."""
        if not self.partner_known:
            plan = replace(plan, partner_leaves_age=None)
        if plan.with_parents:  # its costs on its own (at home: _at_home_until takes the
            #                    rent off)
            plan = replace(plan, with_parents=False)
        if plan.rent_free:  # a renter's costs, as with its parents (_at_home_until takes
            #                 the rent off while family lends it the home)
            plan = replace(plan, rent_free=False)
        waiting = self.joins_t is not None and not self.partner_joined
        if plan.single or waiting:  # a single, as it sees itself until a partner moves
            #   in: with the children it has, and the partner and children it expects
            own_births = tuple(
                birth_age
                if birth_age is not None and (not waiting or birth_age < plan.partner_joins_age)
                else None
                for birth_age in plan.child_ages
            )
            expected_age = self._expected_partner_age(t)
            if expected_age is None and waiting:
                plan = replace(
                    plan,
                    single=True,
                    partner_joins_age=None,
                    marriage_age=None,
                    child_ages=own_births,
                )
            elif expected_age is not None:
                plan = replace(
                    plan,
                    earners=(plan.earners[0], replace(plan.earners[1], works=True)),
                    single=False,
                    partner_joins_age=expected_age,
                    marriage_age=expected_age,
                    child_ages=self._with_expected_children(own_births, expected_age),
                )
        return plan

    def _expected_partner_age(self, t: int) -> int | None:
        """The age at which a single expects a partner to move in, seen in year t: when
        half the chance of one it has left has come (Plan.partner_expected); None: it
        does not expect one."""
        return partner_age_expected(
            self.plan.partner_expected, self.earner1.age, self.earner1.age + t
        )

    def _with_expected_children(self, own_births: tuple, partner_age: int) -> tuple:
        """The births a single expects: those it has, and the ones it expects with a
        partner who moves in at partner_age (Plan.children_expected), up to two."""
        births = [birth_age for birth_age in own_births if birth_age is not None]
        for years_after in self.plan.children_expected:
            birth_age = partner_age + years_after
            if len(births) < 2 and birth_age <= LAST_BIRTH_AGE:
                births.append(birth_age)
        births = sorted(births)
        return tuple(births) + (None,) * (2 - len(births))

    def _as_it_stands(self, plan: Plan) -> Plan:
        """The plan of the household as it now stands: one that owned from the start and
        has sold is a renter with its home's equity in savings; one family handed a home
        owns it, mortgage-free, from the start."""
        if self.owned and self.home_received:
            return replace(
                plan,
                own_home=True,
                home_value_now=self.received_value0,
                mortgage_now=0.0,
                with_parents=False,
                rent_free=False,
            )
        if self.owned or not self.owned_from_start:
            return plan
        return replace(
            plan,
            own_home=False,
            home_value_now=None,
            mortgage_now=None,
            starting_savings=self.inputs["starting_savings"]["value"]
            + max(self.starting_equity, 0.0),
        )

    def _expect(self, plan: Plan, seen_in: int = 0) -> None:
        """The household's expectations (its income, committed costs owning and renting,
        size, work and risks, year by year): the expected run of this plan, under the
        outlook it could see in year seen_in."""
        expectation, rows = self._expected_run(plan, seen_in)
        people = self._people_planned_for(expectation, len(rows))
        price_levels = np.array([row["price_factor"] for row in rows]) * people
        self.expected_income = np.array([row["net_income"] for row in rows]) / price_levels
        self.expected_usual_income = (
            np.array([row["usual_net_income"] for row in rows]) / price_levels
        )
        self.expected_committed = self.expected_committed_bought = (
            np.array([row["committed_costs"] - row["inflows"] for row in rows]) / price_levels
        )
        owner_housing = np.array([row["owner_housing"] for row in rows]) / price_levels
        # renting's costs: the rent and the removals of a renter's moves
        rent = (
            np.array([row.get("rent", 0.0) + row.get("moving", 0.0) for row in rows])
            / price_levels
        )
        removals = np.array([row["removals_if_renting"] for row in rows]) / price_levels
        rent_if_renting = (
            np.array([row["rent_if_renting"] for row in rows]) / price_levels + removals
        )
        # the home it would buy: the planned one, or the cheaper one the run settled for
        # (_try_to_buy) - its rent, and what owning it is worth, are that home's
        settled = self.expected_settled = expectation.bought_share
        rent_same_home = (
            np.array([row["rent_same_home"] for row in rows]) / price_levels * settled + removals
        )
        self.expected_owner_housing = owner_housing
        self.expected_rent_if_renting = rent_if_renting
        self.expected_lease_own = np.array([row["rent_if_renting"] for row in rows]) / price_levels
        self.expected_rent_same_home = rent_same_home
        self.expected_lease_same_home = (
            np.array([row["rent_same_home"] for row in rows]) / price_levels * settled
        )
        self.expected_children_home = np.array([row["children_at_home"] for row in rows])
        self.expected_home_wanted = (
            np.array([row["home_wanted"] for row in rows]) / price_levels * settled
        )
        # renting for good: everything else as expected, and the rent paid instead
        self.expected_committed_renting = (
            self.expected_committed_bought - owner_housing - rent + rent_if_renting
        )
        # and renting the very home it would buy: what the choice to buy is weighed
        # against (a smaller rented home is a choice an owner could make too)
        self.expected_committed_renting_same_home = (
            self.expected_committed_bought - owner_housing - rent + rent_same_home
        )
        self.expected_bought_t = expectation.bought_t
        self._expect_up_front(expectation, rows, price_levels)
        self.expected_size = np.array([row["household_size"] for row in rows]) / people
        self.expected_working = np.array([row["gross"] > 0 for row in rows])
        self.expected_unemployment = np.array([row["unemployment_chance"] for row in rows])
        self.expected_kept = np.array([row["income_kept_unemployed"] for row in rows])

    def _people_planned_for(self, expectation, n_years: int) -> np.ndarray:
        """Whose share of the household the plan is for, year by year: a single expecting
        a partner plans for itself, so from the year the partner is expected to move in
        its part is half the couple's - income, costs, savings and size (two like
        singles become one couple: _partner_joins) - and the plan needs no jump in
        savings then; otherwise the whole household's."""
        people = np.ones(n_years)
        expecting_partner = (self.plan.single or self.joins_t is not None) and not (
            self.partner_joined
        )
        if expecting_partner and expectation.joins_t is not None:
            people[expectation.joins_t :] = 2.0
        return people

    def _expected_run(self, plan: Plan, seen_in: int = 0):
        """A run of this plan under the outlook the household could see in year seen_in
        (econsim.history.History.expected_in; at the start: History.expected), to the
        end of life: the run and its rows."""
        # the plan runs to the end of life whatever age the chart stops at
        plan_end = max(self.horizon_age, self.life_end)
        expected_history = (
            self.history.expected_in(seen_in, plan_end - self.earner1.age + 1)
            if self.history is not None
            else None
        )
        expectation = _Simulation(
            replace(
                plan,
                horizon_age=plan_end,
                down_payment_help=0.0 if self.helped_to_buy else plan.down_payment_help,
            ),
            self.country_data,
            self.us,
            expected_history,
            expecting=True,
            earnings=(
                self.earnings_profiles,
                self.cohort_pay,
                self.career_paths,
                self.career_data,
                self.pay_rank_factor,
            ),
        )
        # pay given in each year's money (backtests) is, in the outlook, the same real pay
        # at the prices the household expected (not at the inflation that came)
        expectation.actual_price_level = self.price_level
        expectation.pay_seen_in = seen_in
        return expectation, [expectation._year(t) for t in range(expectation.n_years)]

    def _purchase_path_after_selling(self, t: int) -> bool:
        """A household that owned from the start and sold has no expected purchase to plan
        from: what buying would cost comes from the outlook of the same household starting
        as a renter with its home's equity in savings (once; False if it would never
        buy)."""
        if self.expected_bought_t is not None:
            return True
        if self.renter_outlook_tried:
            return False
        self.renter_outlook_tried = True
        expectation, rows = self._expected_run(self._as_it_stands(self._foreseen(self.plan, t)))
        if expectation.bought_t is None:
            return False
        price_levels = np.array([row["price_factor"] for row in rows]) * (
            self._people_planned_for(expectation, len(rows))
        )
        self.expected_owner_housing = (
            np.array([row["owner_housing"] for row in rows]) / price_levels
        )
        self.expected_home_wanted = (
            np.array([row["home_wanted"] for row in rows])
            / price_levels
            * expectation.bought_share
        )
        self.expected_bought_t = expectation.bought_t
        self._expect_up_front(expectation, rows, price_levels)
        return True

    def _expect_up_front(self, expectation, rows: list, price_levels: np.ndarray) -> None:
        """What buying costs up front in the expectation run (down payment, taxes, fees,
        removal), in real money, in the year it buys."""
        bought_t = expectation.bought_t
        self.expected_up_front = (
            rows[bought_t]["buying_up_front"] / price_levels[bought_t]
            if bought_t is not None
            else 0.0
        )

    def _saved_before_buying(self, buy_t: int) -> float:
        """What a buyer must have saved by the start of year buy_t (real): the up-front
        costs of the home then (the expectation run's, at that year's prices) and the
        reserve it keeps back (_try_to_buy)."""
        wanted = self.expected_home_wanted
        price_ratio = wanted[min(buy_t, len(wanted) - 1)] / wanted[self.expected_bought_t]
        reserve = BUYER_RESERVE_MONTHS / 12 * self.expected_income[min(buy_t, len(wanted) - 1)]
        return self.expected_up_front * price_ratio + reserve

    def _solve_consumption(self, t: int) -> None:
        """The consumption plan from year t on (at the real return expected then)."""
        buy_t = self.planned_buy_t if not self.owned else None
        self.policy = self._policy_for(t, self.expected_committed, buy_t)
        self.policy_start = t

    def _policy_for(self, t: int, committed: np.ndarray, buy_t: int | None = None):
        """The consumption plan from year t on with these committed costs - and, buying a
        home in a later year buy_t, its up-front costs saved by the end of the year before
        (buyers pay from savings, not from the year's pay: _try_to_buy)."""
        working = self.expected_working[t:]
        borrow_limit = np.where(working, PLAN_BORROW_LIMIT, 0.0)
        if buy_t is not None and buy_t > t and self.expected_bought_t is not None:
            income = self.expected_income[t:]
            income = np.maximum(income, 1e-9 + 0.05 * np.max(income))
            before = buy_t - 1 - t
            if before < len(borrow_limit):
                borrow_limit[before] = -self._saved_before_buying(buy_t) / income[before]
        return solve(
            Outlook(
                income=self.expected_income[t:],
                committed=committed[t:],
                size=self.expected_size[t:],
                working=working,
                unemployment_chance=self.expected_unemployment[t:],
                income_kept_unemployed=self.expected_kept[t:],
                borrow_limit=borrow_limit,
                real_return=self.expected_real_return(t),
                survival=self._survival(t, len(working)),
            ),
            self._patience(),
        )

    def _survival(self, t: int, n_years: int) -> np.ndarray:
        """The chance the household is still there in each year from year t (index 0: 1),
        given it was the year before: someone of it alive (life tables, for each adult's
        education; earner 0 a man, earner 1 a woman, as partners.parting_drawn; a single
        of either sex: the average of both)."""
        alone = self.alone(t)
        key = (t, n_years, alone)
        known = self._survival_by_start.get(key)
        if known is not None:
            return known
        iso3, year0 = self.country_data.iso3, self.start_year + t
        earners = self.plan.earners
        if self.plan.single or self._before_partner(t):
            people = [(earners[0], ("male", "female"))]
        elif alone:
            left = 1 - self.gone
            people = [(earners[left], ("male",) if left == 0 else ("female",))]
        else:
            people = [(earners[0], ("male",)), (earners[1], ("female",))]
        nobody_alive = np.ones(n_years)
        for earner, sexes in people:
            alive = np.ones(n_years)
            for k in range(1, n_years):
                year, age = year0 + k - 1, earner.age + t + k - 1
                dying = np.mean(
                    [death_chance(iso3, sex, year, age, earner.education) for sex in sexes]
                )
                alive[k] = alive[k - 1] * (1 - dying)
            nobody_alive *= 1 - alive
        household = 1 - nobody_alive
        survival = np.ones(n_years)
        survival[1:] = np.divide(
            household[1:], household[:-1], out=np.zeros(n_years - 1), where=household[:-1] > 0
        )
        self._survival_by_start[key] = survival
        return survival

    def _patience(self) -> float:
        return self.plan.patience if self.plan.patience is not None else PATIENCE

    def _owning_value(self) -> float:
        """What owning its home is worth to a household beyond the money (security of
        tenure, a payment that does not follow rents, control of the home), as a share of
        the home's rent a year (assumptions.OWNING_VALUE)."""
        return self.plan.owning_value if self.plan.owning_value is not None else OWNING_VALUE

    def _owning_value_children(self) -> float:
        """What owning is worth beyond the money, on top, in a year children live at home
        (stability for them: no forced moves, the same school), as a share of the rent
        (assumptions.OWNING_VALUE_CHILDREN)."""
        value = self.plan.owning_value_children
        return value if value is not None else OWNING_VALUE_CHILDREN

    def _children_at_home(self, t: int) -> int:
        """Children living at home in year t, as planned (born, and not yet left)."""
        known = self._children_by_year.get(t)
        if known is None:  # the births are set up front: counted once a year
            known = self._children_by_year[t] = sum(
                1
                for birth_t in self.birth_t
                if birth_t is not None and 0 <= t - birth_t <= self.dependent_to_age
            )
        return known

    def _down_payment_help(self, up_front: float) -> float:
        """What family pays of a first home's up-front costs (Plan.down_payment_help):
        once."""
        if self.helped_to_buy:
            return 0.0
        return min(max(self.plan.down_payment_help, 0.0), 1.0) * up_front

    def _years_staying(self, age: int) -> int:
        """The years an owner of this age expects to stay in a home it buys: 1 / its
        yearly chance of moving (_owner_move_chance)."""
        return max(int(round(1 / max(self._owner_move_chance(age), 1e-3))), 1)

    def _home_family_factor(self, t: int, age: int) -> float:
        """How much more home a buyer takes for its children, vs a couple without (at the
        same income): for the most children it expects at home in the years it expects to
        stay (assumptions.OWNER_CHILD_FACTOR) - an owner, unlike a renter, does not move
        as the family grows."""
        children = self._most_children_staying(t, age)
        if not children:
            return 1.0
        factors = OWNER_CHILD_FACTOR.get(self.country_data.iso3, OWNER_CHILD_FACTOR_ELSEWHERE)
        return factors[min(children, 2) - 1]

    def _most_children_staying(self, t: int, age: int) -> int:
        """The most children at home in any of the years an owner of this age expects to
        stay, from year t (counted once for each year and age)."""
        key = (t, age)
        known = self._most_children_by_year.get(key)
        if known is None:
            # no child is at home after the last one has left: the stay is counted to then
            births = [birth_t for birth_t in self.birth_t if birth_t is not None]
            all_left = max(births) + self.dependent_to_age + 1 if births else t
            end = min(t + self._years_staying(age), all_left)
            known = self._most_children_by_year[key] = max(
                (self._children_at_home(later) for later in range(t, end)), default=0
            )
        return known

    def _owning_value_now(self, t: int, age: int) -> float:
        """What owning is worth beyond the money this year, as a share of the rent: the
        value of owning, and its part for children over the share of the years it expects
        to stay that children live at home."""
        years = range(t, t + self._years_staying(age))
        with_children = sum(self._children_at_home(later) > 0 for later in years) / len(years)
        return self._owning_value() + self._owning_value_children() * with_children

    def _committed_buying_at(self, buy_t: int, same_home: bool = False) -> np.ndarray:
        """The committed costs the plan expects with the home bought in year buy_t: renting
        until then, then the expectation run's costs of owning (bought in its own year)
        moved to buy_t - only the housing part moves; childcare, health and the rest stay
        at their own ages. same_home: renting, until then, the home it buys."""
        renting, rent = self.expected_committed_renting, self.expected_rent_if_renting
        if same_home:
            renting = self.expected_committed_renting_same_home
            rent = self.expected_rent_same_home
        owner_housing, wanted = self.expected_owner_housing, self.expected_home_wanted
        bought_t = self.expected_bought_t
        shift = buy_t - bought_t
        # the home then costs what the home wanted then does (prices, income)
        price_ratio = wanted[min(buy_t, len(wanted) - 1)] / wanted[bought_t]
        committed = renting.copy()
        for later in range(max(buy_t, 0), len(committed)):
            source = later - shift
            if 0 <= source < len(committed):
                owning = owner_housing[source] * price_ratio
                committed[later] = renting[later] - rent[later] + owning
        committed = self._at_home_until(committed, rent, buy_t)
        # the reserve a buyer keeps back (_try_to_buy) is saved for too; it stays the
        # household's, to spend from the year after
        if 0 <= buy_t < len(committed):
            reserve = BUYER_RESERVE_MONTHS / 12 * self.expected_income[buy_t]
            committed[buy_t] += reserve
            if buy_t + 1 < len(committed):
                committed[buy_t + 1] -= reserve
        return committed

    def _at_home_until(
        self, committed: np.ndarray, rent: np.ndarray, buy_t: int | None = None
    ) -> np.ndarray:
        """These committed costs without the rent (and removals) of the years the plan
        weighed living with its parents (to leave_t_tried) - or, living rent-free in a
        home family lends it, of the years until it buys (buy_t; None: all)."""
        free_until = (
            (buy_t if buy_t is not None else len(committed))
            if self.rent_free
            else self.leave_t_tried
        )
        if free_until is None:
            return committed
        committed = committed.copy()
        committed[:free_until] -= rent[:free_until]
        return committed

    def _renting_committed(self, same_home: bool = False) -> np.ndarray:
        """The committed costs renting for good (or the home it would buy: same_home),
        at its parents' until the year weighed."""
        if same_home:
            return self._at_home_until(
                self.expected_committed_renting_same_home, self.expected_rent_same_home
            )
        return self._at_home_until(self.expected_committed_renting, self.expected_rent_if_renting)

    def _independence_value(self) -> float:
        """What a home of its own is worth beyond the money to someone living with its
        parents: the share by which everything it spends at home is worth less than on
        its own (assumptions.INDEPENDENCE_VALUE)."""
        value = self.plan.independence_value
        return value if value is not None else INDEPENDENCE_VALUE

    def _plan_leaving_home(self, t: int) -> None:
        """Living with its parents: the year it moves out (of the years from now in
        LEAVING_YEARS_TRIED) and the home it then rents or buys - the plan it expects to
        live best with: saving the rent at home, against a home of its own (worth
        _independence_value beyond the money). It can buy straight from its parents'
        home, or rent and buy later (or rent for good, where it may)."""
        may_rent = self.plan.home_buying == "when_it_pays" or self.expected_bought_t is None
        n_years = len(self.expected_working)
        best_value, best_leave, best_buy = float("-inf"), t, None
        for delay in LEAVING_YEARS_TRIED:
            leave_t = t + delay
            if leave_t >= n_years:
                break
            self.leave_t_tried = leave_t
            if self.expected_bought_t is not None:
                buy_t, value = self._best_purchase(t, leave_t, may_rent, HOME_PURCHASE_YEARS_TRIED)
            else:
                buy_t, value = None, self._plan_value(t, self._renting_committed(), None)
            if value > best_value:
                best_value, best_leave, best_buy = value, leave_t, buy_t
        self.leave_t_tried = self.planned_leave_t = best_leave
        self.planned_buy_t = best_buy
        self.expected_committed = (
            self._committed_buying_at(best_buy)
            if best_buy is not None
            else self._renting_committed()
        )
        self._solve_consumption(t)

    def _leave_home(self, t: int) -> None:
        """It moves out of its parents' home at the start of year t: a new lease, or the
        home it buys this year."""
        self.at_parents = False
        self.leave_t_tried = self.planned_leave_t = t
        self.rent_now = None
        self.moving_now = True
        self.events.append({"t": t, "age": self.earner1.age + t, "event": "Leaves home"})

    def _plan_value(self, t: int, committed: np.ndarray, buy_t: int | None) -> float:
        """How well the household expects to live from year t (its discounted wellbeing
        along the expected path, from its savings now, spending as its plan would) with
        these committed costs - or -inf if it would not have saved, by year buy_t, what
        buying then costs up front (_saved_before_buying).
        A home bought is wealth: its value then counts as drawn on through retirement
        (equity release, downsizing), as an owner's is when savings run out. Each year it
        owns, the home is also worth what owning is beyond the money (_owning_value: a
        share of its rent - more while children live at home - counted as spending).
        The spending plan the path is valued with counts the home drawn on as money it
        will have (so it does not save for a retirement the home pays for, then spend
        both); owning's own worth it does not count, as that is not money."""
        all_committed = committed
        income = self.expected_income[t:]
        income = np.maximum(income, 1e-9 + 0.05 * np.max(income))
        committed, size = committed[t:], self.expected_size[t:]
        gross_return = 1 + self.expected_real_return(t)
        working = self.expected_working[t:]
        drawn = np.zeros(len(income))
        if buy_t is not None and not working.all():
            # drawn on from retirement, or from buying if that is later
            drawn_from = max(int(np.argmin(working)), buy_t - t)
            # the home is worth then what it costs when bought, risen beyond inflation as
            # the household expects for its 10-year outlook (no trend further than that)
            home = self.expected_home_wanted[min(buy_t, len(self.expected_home_wanted) - 1)]
            years_rising = min(max(t + drawn_from - buy_t, 0), 10)
            home *= (1 + self.expected_real_home_rise(t)) ** years_rising
            if drawn_from < len(income):
                drawn[drawn_from:] = home * capital_recovery(
                    gross_return - 1, len(income) - drawn_from
                )
        home_drawn = np.zeros(len(all_committed))
        home_drawn[t:] = drawn
        policy = self._policy_for(t, all_committed - home_drawn, buy_t)
        committed = committed - drawn  # the home drawn on is money it has
        worth = np.zeros(len(income))
        if buy_t is not None:
            owned = slice(max(buy_t - t, 0), None)
            value_now = self._owning_value() + self._owning_value_children() * (
                self.expected_children_home[t:] > 0
            )
            worth[owned] = (value_now * self.expected_lease_same_home[t:])[owned]
        # living with its parents, what it spends is worth less (_independence_value)
        at_home = np.ones(len(income))
        if self.plan.with_parents and self.leave_t_tried is not None:
            at_home[: max(self.leave_t_tried - t, 0)] = 1 - self._independence_value()
        alive = np.cumprod(self._survival(t, len(income)))  # a year it may not live to
        #                                                     weighs less
        wealth = (self.cash + self.investments) / self.price_level[t]
        needed = self._saved_before_buying(buy_t) if buy_t is not None else 0.0
        # owning's own worth adds to what is spent (the home drawn on is in the cash)
        return path_value(
            policy,
            income,
            committed,
            size,
            worth,
            at_home,
            alive,
            wealth,
            needed,
            buy_t - t if buy_t is not None else -1,
            self._patience(),
            gross_return,
        )

    def _best_purchase_year(self, t: int, earliest: int, may_rent: bool) -> int | None:
        return self._best_purchase(t, earliest, may_rent)[0]

    def _best_purchase(
        self, t: int, earliest: int, may_rent: bool, delays=PURCHASE_YEARS_TRIED
    ) -> tuple[int | None, float]:
        """The year the plan buys the home: of the years from `earliest` on - and, if the
        household may stay renting, never - the one it expects to live best with: saving
        the down payment sooner, against renting longer (at any age: older buyers borrow on
        their pensions or pay from their savings, as lenders and savings allow when it
        buys). None: it rents (or could pay for the home in none of those years)."""
        best = None
        best_value = (
            self._plan_value(t, self._renting_committed(same_home=True), None)
            if may_rent
            else float("-inf")
        )
        for delay in delays:
            buy_t = max(earliest, t) + delay
            if buy_t >= len(self.expected_working):
                break
            value = self._plan_value(t, self._committed_buying_at(buy_t, same_home=True), buy_t)
            if value > best_value:
                best, best_value = buy_t, value
        return best, best_value

    def _plan_later_purchase(self, t: int, earliest: int | None = None) -> None:
        """The planned home was not bought (or the home was sold): the plan weighs again
        when to buy, from next year on - or from `earliest` - (or renting, where it
        may)."""
        if not self._purchase_path_after_selling(t):
            self.planned_buy_t = None
            self.expected_committed = self._renting_committed()
            self._solve_consumption(t)
            return
        self.planned_buy_t = self._best_purchase_year(
            t,
            t + 1 if earliest is None else earliest,
            may_rent=self.plan.home_buying == "when_it_pays",
        )
        self.expected_committed = (
            self._committed_buying_at(self.planned_buy_t)
            if self.planned_buy_t is not None
            else self._renting_committed()
        )
        self._solve_consumption(t)

    def _buying_weighed_again(self, t: int) -> bool:
        """A renter that planned no purchase (or a later one) weighs buying again in a
        year it moves, with what it can see then (its savings now; backtests: that year's
        rates, prices and trends; forecasts: the same outlook, from where it now stands):
        whether it buys this year."""
        if self.policy is None or t == 0:
            return False
        self._expect(self._as_it_stands(self._foreseen(self.plan, t)), seen_in=t)
        if self.expected_bought_t is None:  # even the outlook's run would not buy: it rents
            self.planned_buy_t = None
            self.expected_committed = self._renting_committed()
            self._solve_consumption(t)
            return False
        self.planned_buy_t = self._best_purchase_year(t, t, may_rent=True)
        self.expected_committed = (
            self._committed_buying_at(self.planned_buy_t)
            if self.planned_buy_t is not None
            else self._renting_committed()
        )
        self._solve_consumption(t)
        return self.planned_buy_t == t

    def expected_real_return(self, t: int) -> float:
        """The real return a household expects in year t on its savings (deposits and
        investments as it holds them, after fees and tax drag): today's rates (backtests:
        that year's) less the inflation it expects (backtests: the last 10 years')."""
        deposit_share = self.deposit_share_now
        history = self.history
        if history is None:
            nominal = (
                deposit_share * self.deposit_return + (1 - deposit_share) * self.investment_return
            )
            inflation = self.inflation
        else:
            k = min(t, len(history.years) - 1)

            def rate(values: list, default: float) -> float:
                value = values[k] if k < len(values) else float("nan")
                return value / 100 if value == value else default

            bond_yield = rate(history.bond_yield, self.investment_return)
            invested = (
                bond_yield
                + self.equity_share_now * self.plan.equity_premium / 100
                - (self.plan.fund_fees + self.tax_drag) / 100
            )
            nominal = (
                deposit_share * rate(history.deposit, self.deposit_return)
                + (1 - deposit_share) * invested
            )
            inflation = self.expected_inflation(t)
        real = (1 + nominal) / (1 + inflation) - 1
        return min(max(real, -0.03), 0.08)

    def expected_inflation(self, t: int) -> float:
        """The inflation a household expects in year t: backtests the last 10 years', a
        forward run the run's own outlook."""
        if self.history is None:
            return self.inflation
        return self._trailing(
            self.history.inflation, self.history.trailing_inflation, t, self.inflation
        )

    def expected_real_home_rise(self, t: int) -> float:
        """The real rise in home prices a household expects in year t: the last 10
        years' (a forward run: its own outlook for the next 10)."""
        if self.history is None:
            index = self.real_home_price_index
            ahead = index[min(t + 10, len(index) - 1)] / index[t]
            years = min(10, len(index) - 1 - t)
            return ahead ** (1 / years) - 1 if years > 0 else 0.0
        return self._trailing(self.history.home_real, self.history.trailing_home_real, t, 0.0)

    @staticmethod
    def _trailing(values: list, before: float, t: int, default: float) -> float:
        """The average change over the 10 years before year t (the trend before the run
        for the years before it starts)."""
        past = [x for x in values[:t] if x == x][-10:]
        n_before = 10 - len(past)
        if before == before:
            return (sum(past) + n_before * before) / 10
        return sum(past) / len(past) if past else default

    def _note_missing_history(self) -> None:
        """Say which of what actually happened the run had to do without."""
        history = self.history
        missing = list(history.missing) + sorted(
            k for k in self.budget0 if k not in history.relative_price
        )
        if missing:
            self.warnings.append(
                f"No history from {history.year0} for: {', '.join(missing)}. Their levels "
                "back then are taken as the data year's (relative to prices and wages), and "
                "they move with prices (home prices and rents: with that year's real wages)."
            )

    def to_start_money(self, value, year=None):
        """Data-year money -> start-year money (back to a past start year with the actual
        CPI in backtests)."""
        history = self.history
        if history is not None:
            # the history's own CPI reaches back to the start year (the country's CPI
            # table only covers recent years: rolled at a flat rate before them)
            try:
                from_year = int(str(year if year is not None else self.data_year)[:4])
            except ValueError:
                from_year = self.data_year
            cpi_by_year = history.cpi_by_year
            if from_year in cpi_by_year and history.year0 in cpi_by_year:
                return value * cpi_by_year[history.year0] / cpi_by_year[from_year]
            return (
                roll_to_year(
                    value,
                    year if year is not None else self.data_year,
                    self.data_year,
                    self.inflation * 100,
                    self.cpi,
                )
                * self.history.cpi_level
            )
        return roll_to_year(
            value,
            year if year is not None else self.data_year,
            self.start_year,
            self.inflation * 100,
            self.cpi,
        )

    def _setup_costs(self) -> None:
        """The living budget (survey lines minus what the car and health modules
        replace), the survey couple's income it is scaled against, and every other cost
        in start-year money - taken back to their own price levels in backtests."""
        plan, country_data, inputs, rules, to_start_money = (
            self.plan,
            self.country_data,
            self.inputs,
            self.household_rules,
            self.to_start_money,
        )
        self.have_cars = bool(rules) and zero_if_missing(rules.get("car_price")) > 0
        self.have_health = bool(rules) and zero_if_missing(rules.get("health_premium_adult")) > 0
        self.have_out_of_pocket = bool(rules) and rules.get(
            "health_oop_adult", float("nan")
        ) == rules.get("health_oop_adult", 0)
        self.budget0 = living_budget(
            country_data,
            plan,
            to_start_money,
            self.have_cars,
            self.have_health,
            self.have_out_of_pocket,
        )
        survey_income = country_data.survey_income
        self.survey_income_after_housing0 = None
        budget_year = (
            next(iter(country_data.budget.values())).year
            if country_data.budget
            else self.data_year
        )
        self.survey_income0 = None
        if survey_income is not None:  # ref.value is already in the budget's price year
            self.survey_income_after_housing0 = self.survey_income0 = to_start_money(
                survey_income.value, budget_year
            )
            if country_data.survey_housing_cost is not None:  # income left after housing costs
                self.survey_income_after_housing0 -= (
                    to_start_money(country_data.survey_housing_cost.value, budget_year) * 12
                )
        self.rent0 = to_start_money(inputs["rent"]["value"], inputs["rent"]["year"]) * 12
        self.child_spending0 = (
            to_start_money(
                country_data.child_extra_spending.value, country_data.child_extra_spending.year
            )
            * 12
        )
        self.childcare0 = to_start_money(
            country_data.childcare_per_child.value, country_data.childcare_per_child.year
        )
        self.child_benefit0 = (
            0.0
            if self.us_resident
            else to_start_money(
                country_data.child_benefit_per_child.value,
                country_data.child_benefit_per_child.year,
            )
        )
        self.emergencies0 = to_start_money(
            inputs["emergency_annual_cost"]["value"], inputs["emergency_annual_cost"]["year"]
        )
        self.wedding0 = to_start_money(
            inputs["wedding_cost"]["value"], inputs["wedding_cost"]["year"]
        )
        self.price0 = to_start_money(inputs["home_price"]["value"], inputs["home_price"]["year"])

        def from_2025_money(value):  # curated params: 2025 money
            return to_start_money(zero_if_missing(value), 2025)

        # cars (per car, per year, start-year money)
        self.n_cars = (
            plan.cars if plan.cars is not None else int(zero_if_missing(rules.get("cars")) or 1)
        )
        self.car_running_cost0 = self.car_insurance0 = self.transit0 = 0.0
        if self.have_cars:
            self.car_running_cost0 = from_2025_money(
                0.10 * zero_if_missing(rules["car_price"])
                + zero_if_missing(rules["car_tax"])
                + zero_if_missing(rules["km_year"])
                * zero_if_missing(rules["l_per_100km"])
                / 100
                * zero_if_missing(rules["fuel_price"])
                + zero_if_missing(rules["car_maintenance"])
                + zero_if_missing(rules["parking_tolls"])
            )
            self.car_insurance0 = from_2025_money(rules["car_insurance"])
            self.transit0 = from_2025_money(rules["transit_pass"]) * 12
        self.health_price_factor = 1.0
        history = self.history
        if history is not None:
            # back then: each price vs the CPI, and living standards (spending norms and
            # the incomes they go with) as much lower as real wages were - a 2004 couple
            # earning what the survey couple earns in real terms TODAY was well above
            # the typical couple OF 2004
            relative_level = history.relative_price_level.get
            self.average_wage0 *= history.wage_level
            for k in self.budget0:
                self.budget0[k] *= relative_level(k, 1.0) * history.wage_level
            if self.survey_income_after_housing0:
                self.survey_income_after_housing0 *= history.wage_level
                self.survey_income0 *= history.wage_level
            self.rent0 *= history.rent_level
            self.price0 *= history.home_level
            self.childcare0 *= relative_level("childcare", 1.0)
            self.child_spending0 *= history.wage_level
            self.car_running_cost0 *= relative_level("vehicle_running", 1.0)
            self.car_insurance0 *= relative_level("insurance_vehicle", 1.0)
            self.transit0 *= relative_level("transport_services", 1.0)
            self.health_price_factor = relative_level("insurance_health", 1.0)
        if plan.single:
            self._norms_for_one_adult()
        elif plan.partner_joins_age is not None:  # alone until a partner moves in: the
            #                                       couple's norms kept for then
            self._couple_norms = (
                dict(self.budget0),
                self.survey_income0,
                self.survey_income_after_housing0,
                self.rent0,
                self.price0,
                self.n_cars,
            )
            self._norms_for_one_adult()
        # current price trends: each cost's last-10-year trend vs prices in general
        # continues for the next 10 years (then it moves with prices / wages like the rest)
        self.price_trends = country_data.price_trends if plan.price_outlook == "trend" else {}

    def _norms_for_one_adult(self) -> None:
        """One adult (single, or a partner gone): the couple's norms scaled to one person -
        spending, the survey's incomes, the rent of a new lease, the home it would buy and
        the cars."""
        plan = self.plan
        for k in self.budget0:
            self.budget0[k] *= SINGLE_PER_PERSON if k in PER_PERSON_LINES else SINGLE_SHARED
        if self.survey_income0:
            self.survey_income0 *= SINGLE_PER_PERSON
            self.survey_income_after_housing0 *= SINGLE_PER_PERSON
        if plan.rent is None:
            self.rent0 *= SINGLE_HOME
        if plan.home_price is None:
            self.price0 *= SINGLE_HOME
        if plan.cars is None:
            self.n_cars = min(self.n_cars, 1)

    def _setup_family(self) -> None:
        """Leave, benefits, marriage, children and the plan's other life events."""
        plan, country_data, earner1 = self.plan, self.country_data, self.earner1
        self.leave = leave_schedule(
            self.n_years,
            [
                None if birth_age is None else birth_age - earner1.age
                for birth_age in plan.child_ages
            ],
            self.household_rules,
            plan,
        )
        self.nrr = {months: rate.value for months, rate in country_data.nrr.items()}
        self.nrr_6_months = replacement_rate_in_month(self.nrr, 6) if self.nrr else 0.6
        self.lcu_per_usd = country_data.lcu_per_usd.value
        self.us_citizens_abroad = (
            plan.us_citizens and country_data.iso3 != "USA" and self.us is not None
        )
        self.birth_t = [
            None if birth_age is None else birth_age - earner1.age for birth_age in plan.child_ages
        ]
        self._children_by_year: dict[int, int] = {}
        self._survival_by_start: dict[tuple, np.ndarray] = {}
        self._most_children_by_year: dict[tuple[int, int], int] = {}
        self.marry_t = None if plan.marriage_age is None else plan.marriage_age - earner1.age
        self.married_from_start = (
            plan.marriage_age is not None and plan.marriage_age <= earner1.age
        )
        # children live at home (and cost money) until the country's average leaving age
        if plan.child_dependent_to is not None:
            self.dependent_to_age = plan.child_dependent_to
        elif (
            country_data.leave_home_age is not None
            and country_data.leave_home_age.value == country_data.leave_home_age.value
        ):
            self.dependent_to_age = max(int(round(country_data.leave_home_age.value)), 18)
        else:
            self.dependent_to_age = 18
        self.primary_parent = 0 if plan.single else plan.primary_parent
        # a partner who dies or leaves (Plan.partner_leaves_age): from then on one adult
        self.partner_known = False  # the plan does not foresee it
        self.gone = 1 if plan.single else plan.partner_leaving
        self.alone_from = (
            0
            if plan.single
            else None
            if plan.partner_leaves_age is None
            else max(plan.partner_leaves_age - earner1.age, 1)
        )
        # a partner who moves in (Plan.partner_joins_age): alone until then, unforeseen
        self.joins_t = (
            None
            if plan.single or plan.partner_joins_age is None
            else max(plan.partner_joins_age - earner1.age, 1)
        )
        self.partner_joined = False
        self.moving_now = False  # a move this year: a partner moving in, or leaving home
        # living with its parents (Plan.with_parents): until the year the plan chose
        self.at_parents = plan.with_parents
        self.rent_free = plan.rent_free  # (an owner at the start is not: _setup_housing)
        self.home_received = False
        self.received_value0 = 0.0
        self.planned_leave_t: int | None = None  # the year it plans to move out
        self.leave_t_tried: int | None = None  # the plan weighed: at home until then
        self.gift_t, self.inheritance_t, self.university0, self.ltc0, self.ltc_from = life_events(
            plan, country_data, self.to_start_money, earner1.age, self.n_years
        )
        # retirement: career record for the pension, then price-indexed payments
        self.pension_nrr = dict(country_data.pension_nrr or {})
        if not self.pension_nrr and zero_if_missing(self.household_rules.get("pension_nrr")):
            self.pension_nrr = {1.0: zero_if_missing(self.household_rules.get("pension_nrr"))}
        self.wage_multiple_sum, self.years_worked, self.net_share_sum = (
            [0.0, 0.0],
            [0, 0],
            [0.0, 0.0],
        )
        self.first_pension = [None, None]  # (nominal payment in its first year, price level then)
        normal_age = (
            country_data.retirement_age.value
            if country_data.retirement_age is not None
            else self.retirement_age
        )
        self.full_career_years = max(normal_age - OECD_CAREER_START, 1.0)
        self.job_loss = plan.job_loss

    def _setup_housing(self) -> None:
        """Lending rules (plan defaults where the country has no curated rules) and a home
        already owned at the start."""
        plan, country_data, inputs = self.plan, self.country_data, self.inputs
        self.planned_buy_t = (
            None if plan.buy_house_age is None else plan.buy_house_age - self.earner1.age
        )
        self.try_from_t = self.planned_buy_t  # planned age: tries from then on
        self.why_not_bought = None  # why the planned home is not yet affordable
        self.bought_t = None  # the year a home was bought
        self.bought_share = 1.0  # its price over the planned home's (STARTER_HOME_STEPS)
        self.owning_over_renting = float("nan")  # last year's cost of owning / rent
        self.moves_due = min(max(plan.renter_move_phase, 0.0), 1.0)  # _moves_this_year
        self.purchase_missed = False  # moved in a planned year without buying
        self.exits_due = min(max(plan.owner_exit_phase, 0.0), 1.0)  # _owner_exits
        self.renter_outlook_tried = False  # _purchase_path_after_selling
        if plan.home_buying == "when_it_pays":
            self.planned_buy_t = None  # set by the plan (or never planned)
        self.mortgage_rate_now = inputs["mortgage_rate"]["value"] / 100
        self.mortgage_rate_long_run = (
            inputs["mortgage_rate_after_fixation"]["value"] / 100 or self.mortgage_rate_now
        )
        self.fixation_years = zero_if_missing(self.lending_rules.get("fixation_years")) or (
            plan.mortgage_years or 25
        )
        self.transfer_tax_given = plan.transfer_tax_pct is not None
        self.down_payment_given = plan.down_payment_pct is not None
        self.owned = False
        self.home_value = self.mortgage_balance = self.mortgage_payment = 0.0
        self.mortgage_rate = self.mortgage_rate_now
        self.mortgage_years_left = 0.0
        self.mortgage_age = 0
        self.original_loan = self.buy_price = 0.0
        self.swiss_style_mortgage = False
        self.fixed_rate_years = self.fixation_years
        self.owned_from_start = bool(inputs["own_home"]["value"])
        # family helps with a first home (Plan.down_payment_help): not with a later one
        self.helped_to_buy = self.owned_from_start
        self.starting_equity = (
            inputs["home_value_now"]["value"] - inputs["mortgage_now"]["value"]
            if self.owned_from_start
            else 0.0
        )
        if self.owned_from_start:  # already own: today's value, balance, rate, term left
            self.owned = True
            self.home_value = self.buy_price = self.to_start_money(
                inputs["home_value_now"]["value"], self.starting_wealth_year("home_value_now")
            )
            self.mortgage_balance = self.original_loan = self.to_start_money(
                inputs["mortgage_now"]["value"], self.starting_wealth_year("mortgage_now")
            )
            self.mortgage_rate = inputs["mortgage_rate_now"]["value"] / 100
            self.mortgage_years_left = inputs["mortgage_years_left"]["value"]
            self.fixed_rate_years = (
                99 if country_data.iso3 in ("USA", "DNK") else max(self.fixation_years / 2, 1)
            )
            self.mortgage_payment = (
                annual_payment(
                    self.mortgage_balance, self.mortgage_rate, max(self.mortgage_years_left, 1)
                )
                if self.mortgage_balance > 0
                else 0.0
            )

    def starting_wealth_year(self, key: str) -> int:
        return self.inputs[key].get("year") or self.start_year

    def _setup_balances(self) -> None:
        """Starting savings, student loans and how savings are invested."""
        plan, country_data, inputs = self.plan, self.country_data, self.inputs
        self.housing_scale0 = 1.0
        self.rent_now: float | None = None  # this tenancy's rent (expected), nominal
        self.rent_want0 = 1.0
        self.previous_rent_index = 1.0
        self.cash = self.to_start_money(
            inputs["starting_savings"]["value"], self.starting_wealth_year("starting_savings")
        )
        self.retirement_account = self.to_start_money(
            inputs["starting_retirement"]["value"],
            self.starting_wealth_year("starting_retirement"),
        )
        self.investments = 0.0
        self.student_loan0 = plan.student_loan
        if plan.typical_student_debt and not self.student_loan0:
            for e in plan.earners:
                debt = (country_data.student_debt or {}).get(e.education or "")
                if debt is not None and e.age <= 30:
                    self.student_loan0 += self.to_start_money(debt.value, debt.year)
        self.student_loan_balance = self.student_loan0
        self.previous_recurring = 0.0
        self.previous_housing_cost = 0.0
        self.previous_cash_target = 0.0
        self.debt_rate_now = self.debt_rate
        # savings are held as typical households hold them, moving toward the whole
        # household sector's mix (wealth-weighted: more in shares, less in deposits) as
        # they grow
        self.portfolio_wealth_k = (
            plan.portfolio_wealth_k
            if plan.portfolio_wealth_k is not None
            else PORTFOLIO_HALFWAY_WEALTH
        )
        portfolio = country_data.portfolio or {}
        self.sector_portfolio = None
        if (
            self.portfolio_wealth_k
            and plan.equity_share is None
            and plan.deposit_share is None
            and portfolio.get("deposit_share_typical") is not None
            and portfolio.get("deposit_share") is not None
            and portfolio.get("equity_share") is not None
        ):
            self.sector_portfolio = (
                float(portfolio["equity_share"]),
                float(portfolio["deposit_share"]),
            )
        self.equity_share_now, self.deposit_share_now = self.equity_share, self.deposit_share

    # ------------------------------------------------------------------ lookups
    def education_pay_factor(self, i: int, age: float) -> float:
        e = self.plan.earners[i]
        return (
            pay_factor_for_education(self.country_data, e.education, age)
            if self.plan.education_pay
            else 1.0
        )

    def gross_at(self, i: int, age: int, t: int) -> float:
        """Earner i's usual gross pay at this age (before leave, job loss and the family
        employment factor)."""
        plan = self.plan
        e = plan.earners[i]
        if not e.works or age >= self.retirement_age or age < 18 or self.gone_at(i, t):
            return 0.0
        penalty_factor = 1.0
        if e.pay_path is not None:  # given pay (backtests: what it was)
            k = min(t, len(e.pay_path) - 1)
            if self.actual_price_level is not None:  # the plan's outlook: the same real pay
                k = min(k, len(self.actual_price_level) - 1)
                expected = e.expected_pay_path
                if expected is not None and t > self.pay_seen_in:
                    # beyond the year it plans in, the pay it has then, rising as it expects
                    # (not the pay that came)
                    seen = min(self.pay_seen_in, k)
                    real_now = e.pay_path[seen] / self.actual_price_level[seen]
                    later = min(t, len(expected) - 1)
                    rise = expected[later] / expected[seen] if expected[seen] > 0 else 0.0
                    return float(real_now * rise * self.price_level[t])
                return float(e.pay_path[k] / self.actual_price_level[k] * self.price_level[t])
            return float(e.pay_path[k])
        if (
            i == plan.primary_parent
            and plan.child_wage_penalty
            and self.first_birth_t is not None
            and t >= self.first_birth_t
        ):
            penalty_factor = 1 - plan.child_wage_penalty / 100  # lasting hourly-pay penalty
        real_wage_level, price_level = self.real_wage_level, self.price_level
        if self.career_paths[i] is not None:
            pay = self.career_paths[i].pay
            return (
                self.to_start_money(pay[min(t, len(pay) - 1)], self.career_data.year)
                * penalty_factor
                * real_wage_level[t]
                * price_level[t]
            )
        profiles = self.earnings_profiles
        base0 = value_at_age(profiles[i], e.age) * self.education_pay_factor(i, e.age)
        shape = (
            value_at_age(profiles[i], age) * self.education_pay_factor(i, age) / base0
            if base0
            else 1.0
        )
        cohort_pay = self.cohort_pay
        if cohort_pay[i] is not None and cohort_pay[i][1] is not None:  # the cohort's lasting gap
            shape *= cohort_pay[i][1][min(t, len(cohort_pay[i][1]) - 1)]
        growth = shape**e.career_growth if shape > 0 else 0.0
        k = (
            1 + (self.pay_rank_factor[i] - 1) * RANK_PERSISTENCE**t
        )  # stated pay fades to the profile
        return (
            self.to_start_money(base0, self.earnings_year)
            * k
            * growth
            * penalty_factor
            * real_wage_level[t]
            * price_level[t]
        )

    def unemployment_rate(
        self, age: int, education: str | None = None, i: int | None = None
    ) -> float:
        rate = self._unemployment_rate_without_history(age, education, i)
        history = self.history
        if history is not None and i is not None:
            t = age - self.plan.earners[i].age
            rate *= history.unemployment_factor[
                min(max(t, 0), len(history.unemployment_factor) - 1)
            ]
        return rate

    def _unemployment_rate_without_history(
        self, age: int, education: str | None = None, i: int | None = None
    ) -> float:
        plan, country_data = self.plan, self.country_data
        if i is not None and self.career_paths[i] is not None:
            path = self.career_paths[i]
            return (
                100 * path.unemployment[min(age - plan.earners[i].age, len(path.unemployment) - 1)]
            )
        rate, _ = unemployment_rate_for(country_data, age, education)
        if rate is not None:  # by age band and degree (labour_market.csv)
            if i is not None and self.cohort is not None and self.cohort_mode != "off":
                cohort_shift = self.cohort.adjustment(
                    "unemp",
                    education,
                    plan.earners[i].age,
                    age - plan.earners[i].age,
                    self.cohort_mode,
                )
                if cohort_shift:
                    rate = 100 * float(
                        from_relative(
                            to_relative(rate / 100, 0.5, "logit") + cohort_shift, 0.5, "logit"
                        )
                    )
            return rate
        y, overall = (
            zero_if_missing(country_data.youth_unemployment_pct),
            zero_if_missing(country_data.unemployment_pct),
        )
        if age < 25:
            return y or overall
        if age < 30:
            return (y + overall) / 2 if y else overall
        return overall

    def alone(self, t: int) -> bool:
        """One adult in year t: a single household, a partner not yet moved in, or a
        partner gone."""
        if self._before_partner(t):
            return True
        return self.alone_from is not None and t >= self.alone_from

    def _before_partner(self, t: int) -> bool:
        """Year t is before a partner moves in (Plan.partner_joins_age)."""
        return self.joins_t is not None and t < self.joins_t

    def _gone_in(self, t: int) -> int:
        """The earner who is not in the household in year t (when one adult is)."""
        return 1 if self._before_partner(t) else self.gone

    def gone_at(self, i: int, t: int) -> bool:
        """Earner i is not (or not yet, or no longer) in the household in year t."""
        return i == self._gone_in(t) and self.alone(t)

    def adult_ages(self, y: _Year) -> tuple[int, ...]:
        return (y.ages[1 - self._gone_in(y.t)],) if self.alone(y.t) else y.ages

    def family_factor(self, table: dict, child_ages: list[int]) -> float:
        """Primary parent's typical work vs no children, by number of children and the
        youngest's age (1 once the youngest is 18)."""
        plan = self.plan
        if not plan.child_penalty or not table or not child_ages:
            return 1.0
        youngest = min(child_ages)
        if youngest >= 18:
            return 1.0
        band = "lt6" if youngest < 6 else "6-11" if youngest < 12 else "ge12"
        n_children = str(min(len(child_ages), 3))
        education = plan.earners[self.primary_parent].education
        education_group = {
            "short_tertiary": "tertiary",
            "bachelor": "tertiary",
            "master_plus": "tertiary",
        }.get(education or "all", education or "all")
        for key in (
            (n_children, band, education_group),
            (n_children, band, "all"),
            ("2", band, "all"),
            ("1", band, "all"),
            (n_children, "6-11" if band == "ge12" else band, "all"),
        ):
            if key in table:
                return min(table[key], 1.0)
        return 1.0

    def relative_price(self, line: str, t: int) -> float:
        """A cost's price vs prices in general: what it did (backtests) or its trend."""
        history = self.history
        if history is not None:  # what it did; a line with no history: with prices
            prices = history.relative_price.get(line)
            price = prices[min(t, len(prices) - 1)] if prices else float("nan")
            return price if price == price else 1.0
        trend = self.price_trends.get(line)
        return (
            (1 + min(max(trend[0], -4.0), 4.0) / 100) ** min(t, PRICE_TREND_YEARS)
            if trend
            else 1.0
        )

    def relative_price_beyond_wages(self, line: str, t: int) -> float:
        """For costs that already rise with wages: only the part of the trend beyond."""
        history = self.history
        if history is not None:  # what that price did; no history: with wages
            prices = history.relative_price.get(line)
            price = prices[min(t, len(prices) - 1)] if prices else float("nan")
            return price / self.real_wage_level[t] if price == price else 1.0
        trend = self.price_trends.get(line)
        if not trend:
            return 1.0
        beyond_wages = (1 + min(trend[0], 4.0) / 100) / (1 + self.real_wage_growth)
        return max(beyond_wages, 1.0) ** min(t, PRICE_TREND_YEARS)

    def grow_cash(self, cash: float) -> float:
        """One year's interest on cash: the emergency fund earns the overnight rate,
        deposits above it the household deposit rate; overdrafts cost the debt rate."""
        if cash < 0:
            return cash * (1 + self.debt_rate_now)
        emergency_part = min(cash, self.previous_cash_target)
        return (
            cash
            + emergency_part * self.cash_return
            + (cash - emergency_part) * self.deposit_return
        )

    def taxes(
        self, y: _Year, gross: list[float], interest: float = 0.0, property_tax: float = 0.0
    ) -> tuple[list[float], list[float]]:
        """Income tax and social contributions per earner (US residents: the federal and
        state system, mortgage interest and property tax itemised)."""
        # the same year's taxes on the same pay are asked again (usual and actual income,
        # weighing a purchase): worked out once
        key = (y.t, tuple(gross), interest, property_tax, y.married) + (
            (y.n_child_tax_credit, y.n_dependants)
            if self.us_resident
            else (y.n_dependants, y.average_wage, y.ages, y.n_children)
        )
        known = self._taxes_worked_out.get(key)
        if known is None:
            known = self._taxes_worked_out[key] = self._taxes(y, gross, interest, property_tax)
        return list(known[0]), list(known[1])  # copies: callers adjust their own

    def _taxes(
        self, y: _Year, gross: list[float], interest: float, property_tax: float
    ) -> tuple[list[float], list[float]]:
        country_data, plan, t = self.country_data, self.plan, y.t
        if self.us_resident:
            us_params = self.us.indexed(
                (
                    self.history.cpi_level
                    if self.history is not None
                    else (1 + self.inflation) ** (self.start_year - 2026)
                )
                * self.price_level[t]
            )
            lcu_per_usd = self.lcu_per_usd
            us_tax = us_resident_tax(
                [pay / lcu_per_usd for pay in gross],
                y.married,
                y.n_child_tax_credit,
                y.n_dependants,
                us_params,
                country_data.state_tax,
                interest / lcu_per_usd,
                property_tax / lcu_per_usd,
                self.start_year + t,
                rules_of_the_year=self.history is not None,
            )
            total_gross = sum(gross) or 1.0
            income_tax_factor, payroll_tax_factor = self.past_tax_factors(t)
            if self.history is not None and us_federal_rules(self.start_year + t, y.married):
                income_tax_factor = 1.0  # that year's own federal schedule
            return (
                [
                    us_tax.income_tax * income_tax_factor * lcu_per_usd * pay / total_gross
                    for pay in gross
                ],
                [
                    us_tax.ssc * payroll_tax_factor * lcu_per_usd * pay / total_gross
                    for pay in gross
                ],
            )
        income_tax, ssc = zip(
            *[
                local_rates(
                    pay, y.average_wage, country_data.tax_points, country_data.marginal_rate_top
                )
                for pay in gross
            ]
        )
        income_tax = household_income_tax(
            country_data.iso3,
            list(gross),
            y.married,
            y.n_dependants,
            y.average_wage,
            country_data.tax_points,
            country_data.marginal_rate_top,
        )
        income_tax = [
            x
            * youth_tax_factor(
                country_data.iso3,
                age,
                pay,
                y.average_wage,
                max(age - 23, 0),
                i == plan.primary_parent and y.n_children >= 2,
            )
            for i, (x, age, pay) in enumerate(zip(income_tax, y.ages, gross))
        ]
        if plan.church_tax and country_data.iso3 in CHURCH_TAX:
            income_tax = [x * (1 + CHURCH_TAX[country_data.iso3]) for x in income_tax]
        income_tax_factor, payroll_tax_factor = self.past_tax_factors(t)
        return (
            [x * income_tax_factor for x in income_tax],
            [x * payroll_tax_factor for x in ssc],
        )

    def past_tax_factors(self, t: int) -> tuple[float, float]:
        """Backtests: how much more (or less) heavily pay was taxed in year t than under
        today's rules - income taxes and social contributions, average rates (today's
        rules scaled; 1 in projections)."""
        history = self.history
        if history is None:
            return 1.0, 1.0

        def factor(values: list) -> float:
            value = values[min(t, len(values) - 1)] if values else 1.0
            return value if value == value and value > 0 else 1.0

        return factor(history.income_tax_factor), factor(history.payroll_tax_factor)

    # ------------------------------------------------------------------ one year
    def run(self) -> Result:
        self.run_years()
        return self._result()

    def run_years(self) -> list[dict]:
        """Every year's row, in order (the run's rows)."""
        for t in range(self.n_years):
            self.rows.append(self._year(t))
        return self.rows

    def _year(self, t: int) -> dict:
        y = _Year(t, (self.earner1.age + t, self.earner2.age + t))
        if t == self.joins_t:
            self._partner_joins(t)
        if t == self.alone_from and not self.plan.single:
            self._partner_leaves(t)
        if (
            self.rent_free
            and not self.expecting
            and self.plan.rent_free_ends_age == self.earner1.age + t
        ):
            self._free_use_ends(t)
        if self.at_parents:
            if self.policy is None:  # no plan (the budget option): on its own
                self._leave_home(t)
            else:
                if t > 0:  # weighed again each year, with what it can see now
                    self._expect(self._as_it_stands(self._foreseen(self.plan, t)), seen_in=t)
                    self._plan_leaving_home(t)
                if self.planned_leave_t == t:
                    self._leave_home(t)
        waiting = (
            self.policy is not None
            and self.planned_buy_t is not None
            and self.expected_bought_t is not None
            and not self.owned
            and t > self.planned_buy_t
            and not self.purchase_missed
        )
        if waiting:  # the planned year passed without a move: the purchase waits for the
            #          next one, and what was saved for it stays saved
            self.planned_buy_t = t
            self.expected_committed = self._committed_buying_at(t)
        if self.policy is not None and (
            waiting or (self.history is not None and t > self.policy_start)
        ):
            self._solve_consumption(t)  # each year: what savings will earn, seen from now
        if (
            self.policy is not None
            and self.planned_buy_t is not None
            and not self.owned
            and t > self.planned_buy_t
            and self.purchase_missed  # it moved, but could not buy (or it no longer paid)
        ):
            self.purchase_missed = False
            self._plan_later_purchase(t)
        self._prices_and_family(y)
        self._transfers(y)
        self._usual_income(y)
        self._actual_income(y)
        self._living_costs(y)
        self._one_offs(y)
        self._housing(y)
        self._wealth_tax(y)
        self._consumption(y)
        self._balance_budget(y)
        self._move_balances(y)
        return self._row(y)

    def _prices_and_family(self, y: _Year) -> None:
        """This year's price levels, investment returns (glide path; backtests: what
        markets did), marriage and children."""
        t, plan, history = y.t, self.plan, self.history
        y.price_level = self.price_level[t]
        y.wage_level = self.real_wage_level[t] * self.price_level[t]
        # glide path: the share in shares falls over the 15 years before retirement to
        # half of it (as target-date funds and most retirees' portfolios)
        y.investment_return = (
            self.investment_return
            + (self.equity_share_now - self.equity_share) * plan.equity_premium / 100
        )
        if plan.glide_path:
            glide = min(max((y.age1 - (self.retirement_age - 15)) / 15, 0.0), 1.0)
            y.investment_return -= 0.5 * glide * self.equity_share_now * plan.equity_premium / 100
        else:
            glide = 0.0
        if (
            history is not None
            and t < len(history.years)
            and history.equity[t] == history.equity[t]
        ):
            equity_now = self.equity_share_now * (
                1 - 0.5 * glide
            )  # what markets actually returned
            bond = history.bond[t] if history.bond[t] == history.bond[t] else history.cash[t]
            y.investment_return = (
                equity_now * history.equity[t]
                + (1 - equity_now) * bond
                - plan.fund_fees
                - self.tax_drag
            ) / 100
            self.cash_return = (
                history.cash[t] / 100 if history.cash[t] == history.cash[t] else self.cash_return
            )
            self.deposit_return = (
                history.deposit[t] / 100
                if history.deposit[t] == history.deposit[t]
                else self.deposit_return
            )
        y.rent_index = y.price_level * self.real_rent_index[t]  # rents
        y.home_price_index = y.price_level * self.real_home_price_index[t]  # home prices
        y.average_wage = self.average_wage0 * y.wage_level
        y.married = not self.alone(t) and (
            self.married_from_start or (self.marry_t is not None and t >= self.marry_t)
        )
        y.child_ages = [
            t - birth_t for birth_t in self.birth_t if birth_t is not None and t >= birth_t
        ]
        y.n_children = len(y.child_ages)
        y.n_dependants = sum(1 for k in y.child_ages if k <= 18)  # benefits and taxes
        y.n_home = sum(
            1 for k in y.child_ages if k <= self.dependent_to_age
        )  # living at home (costs)
        y.n_child_tax_credit = sum(1 for k in y.child_ages if k < 17)
        # OECD-modified equivalence scale: the first adult 1, another 0.5, children at
        # home 0.3 (under 14) or 0.5
        y.household_size = (1.0 if self.alone(t) else 1.5) + sum(
            0.3 if k < 14 else 0.5 for k in y.child_ages if k <= self.dependent_to_age
        )

    def _transfers(self, y: _Year) -> None:
        """A family gift (to cash) or an inheritance (invested) this year."""
        plan, t = self.plan, y.t
        y.transfers = 0.0
        if self.gift_t is not None and t == self.gift_t:
            y.transfers += plan.family_gift * y.price_level
            self.cash += plan.family_gift * y.price_level
            self.events.append({"t": t, "age": y.age1, "event": "Family gift"})
        if self.inheritance_t is not None and t == self.inheritance_t:
            y.transfers += plan.inheritance * y.price_level
            self.investments += plan.inheritance * y.price_level
            self.events.append({"t": t, "age": y.age1, "event": "Inheritance"})
        if not self.expecting:  # unforeseen: the plan learns of them when they come
            for age, amount in plan.inheritances_received:
                if age == y.age1 and amount > 0:
                    y.transfers += amount * y.price_level
                    self.investments += amount * y.price_level
                    self.events.append({"t": t, "age": y.age1, "event": "Inheritance"})

    def _usual_income(self, y: _Year) -> None:
        """Pay, taxes and net income without leave or job loss, child benefits and
        pensions: career-average earnings relative to the average wage (incl. the child
        penalty) x the OECD net replacement rate at that level, from the retirement age;
        then indexed to prices."""
        t, age1 = y.t, y.age1
        y.usual_gross = [self.gross_at(0, age1, t), self.gross_at(1, y.age2, t)]
        y.family_work_factor = self.family_factor(self.country_data.family_earnings, y.child_ages)
        y.usual_gross[self.primary_parent] *= y.family_work_factor
        income_tax, ssc = self.taxes(y, y.usual_gross)
        pension_contributions = [
            pension_contribution(self.country_data.iso3, pay, age, self.household_rules)
            for pay, age in zip(y.usual_gross, y.ages)
        ]
        y.usual_net = [
            pay - i - contributions - pension
            for pay, i, contributions, pension in zip(
                y.usual_gross, income_tax, ssc, pension_contributions
            )
        ]
        y.child_benefits = (
            self.child_benefit0 * y.price_level * y.n_dependants * self.real_wage_level[t]
        )
        pensions = [0.0, 0.0]
        for i in (0, 1):
            if y.usual_gross[i] > 0:
                wage_multiple = y.usual_gross[i] / y.average_wage
                net_share = y.usual_net[i] / y.usual_gross[i]
                if not self.years_worked[i]:
                    # the career before the simulation: from the age people with this
                    # education start work, at the same place in the pay distribution
                    start_age = CAREER_START_AGE.get(self.plan.earners[i].education, 20)
                    years_before = max(y.ages[i] - start_age, 0)
                    self.wage_multiple_sum[i] += years_before * wage_multiple
                    self.net_share_sum[i] += years_before * net_share
                    self.years_worked[i] += years_before
                self.wage_multiple_sum[i] += wage_multiple
                self.years_worked[i] += 1
                self.net_share_sum[i] += net_share
            elif y.ages[i] >= self.retirement_age and self.years_worked[i] and self.pension_nrr:
                if self.first_pension[i] is None:
                    career_wage_multiple = self.wage_multiple_sum[i] / self.years_worked[i]
                    # the OECD rates are for a full career (from 22 to the normal age):
                    # a shorter one earns proportionally less
                    career_share = min(self.years_worked[i] / self.full_career_years, 1.0)
                    replacement_rate = (
                        replacement_rate_at(self.pension_nrr, career_wage_multiple)
                        / 100
                        * career_share
                    )
                    self.first_pension[i] = (
                        replacement_rate
                        * career_wage_multiple
                        * y.average_wage
                        * self.net_share_sum[i]
                        / self.years_worked[i],
                        y.price_level,
                    )
                    if not self.gone_at(i, t):
                        self.events.append(
                            {"t": t, "age": age1, "event": f"Partner {i + 1} retires"}
                        )
                pensions[i] = self.first_pension[i][0] * y.price_level / self.first_pension[i][1]
        # a married partner's pension on the other's record (the US spouse's benefit),
        # once both are of pension age
        spouse_share = SPOUSE_PENSION_SHARE.get(self.country_data.iso3)
        if spouse_share and y.married and min(y.ages) >= self.retirement_age:
            pensions = [
                max(pensions[0], spouse_share * pensions[1]),
                max(pensions[1], spouse_share * pensions[0]),
            ]
        if self.alone(t) and not self.plan.single and not self._before_partner(t):
            # a partner gone: no pension of theirs, but a widow's or widower's
            gone, survivor = self.gone, 1 - self.gone
            if self.plan.partner_leaves_by == "death":
                pensions[survivor] = survivor_pension(
                    self.country_data.iso3, pensions[survivor], pensions[gone]
                )
            pensions[gone] = 0.0
        y.pension_income = sum(pensions)
        y.usual_net_income = sum(y.usual_net) + y.child_benefits + y.pension_income

    def _actual_income(self, y: _Year) -> None:
        """Parental leave and job loss (months without pay, replaced by benefits), the
        expected cost of unemployment, US tax for citizens abroad - and the net income."""
        plan, country_data, t, job_loss = self.plan, self.country_data, y.t, self.job_loss
        y.paid_share, y.leave_benefits, y.leave_months = leave_months(
            self.leave,
            t,
            y.usual_gross,
            y.usual_net,
            self.primary_parent,
            y.family_work_factor,
            y.wage_level,
        )
        y.unemployment_months, y.job_loss_benefits = 0, 0.0
        if job_loss is not None and y.usual_gross[job_loss.earner] > 0:
            job_loss_t = job_loss.age - self.earner1.age
            y.unemployment_months, y.job_loss_benefits = job_loss_months(
                job_loss, t, job_loss_t, self.nrr, y.usual_net_income, y.usual_net[job_loss.earner]
            )
            if y.unemployment_months and t == job_loss_t:
                self.events.append(
                    {
                        "t": t,
                        "age": y.age1,
                        "event": f"Job loss (partner {job_loss.earner + 1}, {job_loss.months} mo)",
                    }
                )
        y.gross = [pay * share for pay, share in zip(y.usual_gross, y.paid_share)]
        # mortgage interest and property tax (owned from an earlier year) for itemising (US)
        previous_interest = self.rows[-1]["mortgage_interest"] if self.rows and self.owned else 0.0
        previous_property_tax = (
            self.home_value * zero_if_missing(self.lending_rules.get("property_tax_pct")) / 100
            if self.owned
            else 0.0
        )
        y.income_tax, y.ssc = self.taxes(y, y.gross, previous_interest, previous_property_tax)
        y.pension_contributions = [
            pension_contribution(country_data.iso3, pay, age, self.household_rules)
            for pay, age in zip(y.gross, y.ages)
        ]
        if (
            y.unemployment_months
        ):  # the earner's pay, taxes and contributions stop for those months
            earner, keep = (
                job_loss.earner,
                max(y.paid_share[job_loss.earner] - y.unemployment_months / 12, 0),
            )
            kept = keep / y.paid_share[earner] if y.paid_share[earner] else 0.0
            y.gross[earner] *= kept
            y.income_tax[earner] *= kept
            y.ssc[earner] *= kept
            y.pension_contributions[earner] *= kept
            y.paid_share[earner] = keep
        # expected cost of unemployment (risk-weighted, outside a simulated job loss)
        y.unemployment_cost = 0.0
        if plan.unemployment_risk:
            for i in (0, 1):
                if y.gross[i] > 0 and not (
                    job_loss is not None and i == job_loss.earner and y.unemployment_months
                ):
                    y.unemployment_cost += (
                        self.unemployment_rate(y.ages[i], plan.earners[i].education, i)
                        / 100
                        * y.usual_net[i]
                        * y.paid_share[i]
                        * (1 - self.nrr_6_months)
                    )
        # the chance of a year out of work and the share of income it would leave, for
        # the consumption plan (each earner's unemployment rate; benefits at 6 months)
        y.unemployment_chance, income_lost = 0.0, 0.0
        usual_net_total = sum(y.usual_net) or 1.0
        for i in (0, 1):
            if y.usual_gross[i] > 0:
                rate = self.unemployment_rate(y.ages[i], plan.earners[i].education, i) / 100
                y.unemployment_chance += rate
                income_lost += rate * y.usual_net[i] / usual_net_total * (1 - self.nrr_6_months)
        y.income_kept_unemployed = (
            1 - income_lost / y.unemployment_chance if y.unemployment_chance > 0 else 1.0
        )
        y.unemployment_chance = min(y.unemployment_chance, 0.5)
        # US citizens abroad
        y.us_tax = 0.0
        y.us_method = ""
        if self.us_citizens_abroad:
            lcu_per_usd = self.lcu_per_usd
            us_price_level = (
                self.history.cpi_level
                if self.history is not None
                else (1 + self.inflation) ** (self.start_year - 2026)
            ) * self.price_level[t]
            us_params = self.us.indexed(us_price_level)
            housing_usd = (self.rent0 * y.rent_index / lcu_per_usd) if not self.owned else 0.0
            expat_tax = us_expat_tax(
                [pay / lcu_per_usd for pay in y.gross],
                [x / lcu_per_usd for x in y.income_tax],
                y.married,
                y.n_child_tax_credit,
                housing_usd,
                us_params,
            )
            y.us_tax = expat_tax.residual * lcu_per_usd
            y.us_method = expat_tax.method
            if plan.us_employer and not country_data.totalization:
                y.us_tax += (
                    sum(us_fica(pay / lcu_per_usd, us_params) for pay in y.gross) * lcu_per_usd
                )
        y.net = (
            sum(y.gross)
            - sum(y.income_tax)
            - sum(y.ssc)
            - sum(y.pension_contributions)
            + y.child_benefits
            + y.leave_benefits
            + y.job_loss_benefits
            - y.unemployment_cost
            - y.us_tax
            + y.pension_income
        )
        y.retired = sum(y.usual_gross) == 0 and min(self.adult_ages(y)) >= self.retirement_age

    def _living_costs(self, y: _Year) -> None:
        """The year's regular spending (nominal): the living budget scaled with income,
        children, childcare, university, care, health, cars, emergencies, student loans."""
        plan, country_data, rules, t, price_level = (
            self.plan,
            self.country_data,
            self.household_rules,
            y.t,
            y.price_level,
        )
        real_wage_level = y.real_wage_level = self.real_wage_level[
            t
        ]  # living standards rise with economy-wide real wages
        y.budget_scale = real_wage_level
        relative_income = 1.0  # income vs the survey couple's (same year)
        if self.survey_income_after_housing0 and plan.budget_elasticity:
            # what the household can afford in housing and cars: its income before
            # housing vs the survey couple's (after housing it would feed back on itself)
            income_before_housing = (y.usual_net_income - y.child_benefits) / price_level
            relative_income = (
                income_before_housing / (self.survey_income0 * real_wage_level)
                if income_before_housing > 0 and self.survey_income0
                else 0.25
            )
        # housing and cars follow income too (cheaper flats and older cars on less)
        housing_elasticity = (
            plan.housing_elasticity if plan.housing_elasticity is not None else HOUSING_ELASTICITY
        )
        car_elasticity = plan.car_elasticity if plan.car_elasticity is not None else CAR_ELASTICITY
        y.housing_scale = min(max(relative_income, 0.25), 4.0) ** housing_elasticity
        if t == 0:
            self.housing_scale0 = y.housing_scale
        if plan.home_price is not None:  # your price is today's: only later changes
            y.housing_scale = (
                y.housing_scale / self.housing_scale0 if self.housing_scale0 > 0 else 1.0
            )
        # the home a buyer wants: by its income, and with room for its children
        family = self._home_family_factor(t, y.age1)
        if t == 0:
            self.home_family0 = family
        if plan.home_price is not None:  # your home is today's family's
            family /= self.home_family0
        y.home_size = y.housing_scale * family
        y.rent = y.rent_market = 0.0
        paying_rent = not self.owned and not self.at_parents and not self.rent_free
        if paying_rent:
            y.rent = self._rent(y, relative_income)
        # what renting would cost an owner (or one at its parents', or lent a home) instead
        y.rent_if_renting = y.rent if paying_rent else self._market_rent(y, relative_income)
        y.rent_same_home = self._rent_same_home(y)
        if self.survey_income_after_housing0 and plan.budget_elasticity:
            housing_now = self.previous_housing_cost if self.owned else y.rent
            income_after_housing = (
                y.usual_net_income
                - y.child_benefits
                - (housing_now if country_data.survey_housing_cost is not None else 0.0)
            ) / price_level
            if y.retired and plan.spend_down:
                # retirees also live off their savings, but draw them down slowly: about
                # 1 / years left, as US minimum distributions (which most retirees'
                # withdrawals track: Poterba, Venti & Wise) - returns above that build up
                financial_wealth = (
                    max(self.cash + self.investments + self.retirement_account, 0.0) / price_level
                )
                income_after_housing += financial_wealth / max(self.n_years - t, 1)
            y.budget_scale = spending_scale(
                plan, income_after_housing, self.survey_income_after_housing0, real_wage_level
            )
        car_scale = min(max(relative_income, 0.25), 4.0) ** car_elasticity
        spending = y.spending = {
            f"budget:{k}": amount * price_level * y.budget_scale * self.relative_price(k, t)
            for k, amount in self.budget0.items()
        }
        # children: OECD-modified equivalence scale (couple 1.5; child <14 +0.3, 14+ +0.5)
        # applied to the couple's non-housing living budget; housing via the rent factor,
        # childcare, health and cars separately
        if rules:
            # OECD-modified scale on PER-PERSON spending only (food, clothes, recreation,
            # ...): energy, internet, furnishings, insurance or council tax barely change
            # with children, and children do not drink or smoke
            child_weight = sum(
                0.3 / 1.5 if k < 14 else 0.5 / 1.5
                for k in y.child_ages
                if k <= self.dependent_to_age
            )
            spending["children"] = (
                sum(amount for k, amount in self.budget0.items() if k in PER_PERSON_LINES)
                * price_level
                * y.budget_scale
                * child_weight
            )
        else:
            spending["children"] = self.child_spending0 * price_level * y.n_home * y.budget_scale
        # fewer working parents -> less paid care (expected value)
        childcare = childcare_need(
            y.child_ages, plan, rules, self.childcare0
        ) * self.family_factor(country_data.family_employment, y.child_ages)
        spending["childcare"] = (
            childcare
            * price_level
            * real_wage_level
            * self.relative_price_beyond_wages("childcare", t)
        )  # rises with wages (or faster)
        if plan.university_share and self.university0:
            n_students = sum(
                1
                for k in y.child_ages
                if plan.university_from <= k < plan.university_from + plan.university_years
            )
            if n_students:
                spending["university"] = (
                    plan.university_share
                    / 100
                    * self.university0
                    * n_students
                    * price_level
                    * real_wage_level
                )
        if self.ltc_from is not None and t >= self.ltc_from and self.ltc0:
            spending["long_term_care"] = self.ltc0 * price_level * real_wage_level
        # health insurance and out-of-pocket costs
        if self.have_health or self.have_out_of_pocket:
            poverty_line = (
                self.to_start_money(
                    FPL_2025[0] + FPL_2025[1] * (len(self.adult_ages(y)) + y.n_home), 2025
                )
                * price_level
            )
            health = health_cost(
                rules,
                country_data.iso3,
                self.adult_ages(y),
                y.child_ages,
                self.dependent_to_age,
                self.have_health,
                self.have_out_of_pocket,
                poverty_line,
                sum(y.usual_gross),
                self.start_year + t,
                plan.private_health,
                y.n_dependants,
            )
            spending["health"] = (
                self.to_start_money(health, 2025)
                * self.health_price_factor
                * price_level
                * real_wage_level
                * self.relative_price_beyond_wages("insurance_health", t)
            )
        # cars and public transport
        if self.have_cars:
            car = 0.0
            for k in range(self.n_cars):
                age = y.ages[min(k, 1)]
                young_driver_factor = next(
                    (factor for age_limit, factor in YOUNG_DRIVER if age < age_limit), 1.0
                )
                car += self.car_running_cost0 + self.car_insurance0 * young_driver_factor
            spending["cars"] = (
                car
                * price_level
                * real_wage_level
                * self.relative_price_beyond_wages("insurance_vehicle", t)
                * car_scale
            )
            spending["public_transport"] = (
                max(len(self.adult_ages(y)) - self.n_cars, 0)
                * self.transit0
                * price_level
                * real_wage_level
            )
        spending["emergencies"] = self.emergencies0 * price_level * real_wage_level
        # student loan
        if self.student_loan_balance > 0.5:
            spending["student_loan"], self.student_loan_balance = student_loan_year(
                country_data.iso3,
                self.student_loan_balance,
                self.student_loan0,
                self.student_loan_rate,
                self.student_loan_years,
                y.gross,
                price_level,
                t,
            )

    def _one_offs(self, y: _Year) -> None:
        """A wedding and births this year."""
        t, price_level, real_wage_level = y.t, y.price_level, y.real_wage_level
        y.one_off = {}
        if (
            self.marry_t is not None
            and t == self.marry_t
            and not self.married_from_start
            and not self.plan.single
        ):
            y.one_off["wedding"] = self.wedding0 * price_level * real_wage_level
            self.events.append({"t": t, "age": y.age1, "event": "Marriage"})
        for k, birth_t in enumerate(self.birth_t):
            if birth_t is not None and t == birth_t:
                self.events.append({"t": t, "age": y.age1, "event": f"Child {k + 1}"})
                birth_cost = zero_if_missing(self.household_rules.get("birth_cost"))
                if birth_cost:
                    y.one_off[f"birth_{k + 1}"] = (
                        self.to_start_money(birth_cost, 2025) * price_level * real_wage_level
                    )

    def _housing(self, y: _Year) -> None:
        """Rent - or, once the planned home is affordable, its purchase - then the
        mortgage and owner's costs, and the owned home following the price index."""
        country_data, lending_rules, t, price_level = (
            self.country_data,
            self.lending_rules,
            y.t,
            y.price_level,
        )
        if not self.expecting and self.plan.home_received_age == y.age1:
            self._receive_home(y)
        if not self.owned and not self.at_parents:
            if self.plan.home_buying == "when_it_pays":
                # the expectation run buys once owning pays; the plan from the year it
                # chose (if it chose to buy), and only while owning still pays then
                planned = self.expecting or (
                    self.planned_buy_t is not None and t >= self.planned_buy_t
                )
                if self.policy is None and not self.expecting:
                    planned = True  # no plan (the budget option): once it pays
                # the expectation run looks for the best year; the household itself buys
                # in a year it moves (a household rarely changes tenure but when it moves
                # anyway) - and one that planned no purchase then weighs buying again
                moving = self.expecting or self._moves_this_year(y)
                if moving and not self.expecting and not planned:
                    planned = self._buying_weighed_again(t)
                if planned and moving:
                    if self._owning_pays(y):
                        self._try_to_buy(y)
                    self.purchase_missed = not self.owned
            elif self.try_from_t is not None and t >= self.try_from_t:
                self._try_to_buy(y)
        y.interest = 0.0
        if self.owned:
            if self.mortgage_balance > 0.5:
                (
                    self.mortgage_balance,
                    self.mortgage_rate,
                    self.mortgage_years_left,
                    self.mortgage_payment,
                    self.fixed_rate_years,
                    self.mortgage_age,
                    y.interest,
                    principal,
                ) = mortgage_year(
                    self.mortgage_balance,
                    self.mortgage_rate,
                    self.mortgage_years_left,
                    self.mortgage_payment,
                    self.fixed_rate_years,
                    self.mortgage_age,
                    swiss_style=self.swiss_style_mortgage,
                    buy_price=self.buy_price,
                    original_loan=self.original_loan,
                    can_refinance=country_data.iso3 in REFINANCE_COUNTRIES
                    and not self.swiss_style_mortgage
                    and t > 0,
                    new_rate=new_loan_rate(
                        t, self.mortgage_rate_now, self.mortgage_rate_long_run, self.history
                    ),
                    rate_long_run=self.mortgage_rate_long_run,
                )
                y.spending["mortgage_payment"] = y.interest + principal
            y.spending.update(
                owner_costs(
                    self.plan,
                    lending_rules,
                    country_data.iso3,
                    self.home_value,
                    self.mortgage_balance,
                    self.buy_price,
                    self.original_loan,
                    y.interest,
                    price_level,
                )
            )
            # owners move too (to another home they buy): the yearly chance x the costs
            y.spending["owner_costs"] += (
                self._owner_move_chance(y.age1)
                * (
                    self._buying_share(y, self.home_value)
                    + self._selling_share()
                    + MOVING_PCT / 100
                )
                * self.home_value
            )
            # an owned home follows the (repeat-sales) price index
            drift = next(rate for age_limit, rate in HOME_DRIFT if y.age1 < age_limit)
            self.home_value *= (
                self.price_level[t + 1]
                / self.price_level[t]
                * self.real_home_price_index[t + 1]
                / self.real_home_price_index[t]
                * (1 + drift)
            )
            if self.plan.owner_exits and not self.expecting and self._owner_exits(y):
                self._sell_home(y)
        elif not self.at_parents:
            y.spending["rent"] = y.rent
            # removals, as often as renters of this age move (expected; the home's size)
            if self.price0 > 0 and not self.rent_free:
                y.spending["moving"] = (
                    getattr(y, "renter_move_share", 0.0)
                    * MOVING_PCT
                    / 100
                    * self.price0
                    * y.home_price_index
                    * y.housing_scale
                )

    def _rent_want(self, y: _Year, relative_income: float) -> float:
        """The home a household rents, vs the typical couple's: by its income and children."""
        plan, country_data = self.plan, self.country_data
        elasticity = plan.housing_elasticity
        if elasticity is None:
            elasticity = (
                country_data.rent_elasticity.value
                if country_data.rent_elasticity is not None
                else RENT_ELASTICITY
            )
        size = country_data.rent_factor_per_child[min(y.n_home, 2) - 1] if y.n_home else 1.0
        return min(max(relative_income, 0.25), 4.0) ** elasticity * size

    def _market_rent(self, y: _Year, relative_income: float) -> float:
        """A new lease on the home this household would rent this year."""
        taste = 1 / self.rent_want0 if self.plan.rent is not None and self.rent_want0 else 1.0
        return self.rent0 * y.rent_index * self._rent_want(y, relative_income) * taste

    def _rent(self, y: _Year, relative_income: float) -> float:
        """This year's rent while renting (expected over whether the household moves).
        Staying, the rent rises with market rents less the discount sitting tenants get;
        moving (the share of renting couples of that age who move each year, or anyone
        whose rent passes RENT_BURDEN_MAX of income and could pay less), a new lease costs
        what a couple with this income and these children pays now. The default rents are
        new leases; your own rent keeps its gap to them."""
        country_data = self.country_data
        first = self.rent_now is None
        if first:
            self.rent_want0 = self._rent_want(y, relative_income)
        # the default rents are new leases (recent movers, asking rents)
        market = y.rent_market = self._market_rent(y, relative_income)
        if first:  # first year renting: the rent given (or a new lease)
            self.rent_now = market
        else:
            # a rent index follows all tenancies: a sitting tenant falls behind it by what
            # leases reset on moving add (the country's tenure_discount)
            stay = (
                self.rent_now
                * y.rent_index
                / self.previous_rent_index
                * (1 - country_data.tenure_discount)
            )
            move_share = self._renter_move_chance(y.age1)
            if market < stay > RENT_BURDEN_MAX * y.usual_net_income:
                move_share = 1.0
            self.rent_now = (1 - move_share) * stay + move_share * market
            y.renter_move_share = move_share
        self.previous_rent_index = y.rent_index
        return self.rent_now

    def _renter_move_chance(self, age: int) -> float:
        """The share of renting couples of this age who move in a year."""
        return min(
            next(rate for age_limit, rate in RENTER_MOVES if age < age_limit)
            * self.country_data.renter_moves,
            0.9,
        )

    def _moves_this_year(self, y: _Year) -> bool:
        """Whether a renter moves this year - when it weighs buying (a household rarely
        changes tenure without moving): its yearly chances of moving add up, and it moves
        each time they pass a whole move (from Plan.renter_move_phase). Moving in with
        a partner is a move too."""
        if self.moving_now:
            self.moving_now = False
            return True
        self.moves_due += getattr(y, "renter_move_share", self._renter_move_chance(y.age1))
        if self.moves_due >= 1.0:
            self.moves_due -= 1.0
            return True
        return False

    def _owner_exits(self, y: _Year) -> bool:
        """Whether an owner sells and rents this year: its yearly chances (OWNER_EXITS, as
        often as the country's households move) add up from Plan.owner_exit_phase, and
        it sells each time they pass a whole one."""
        chance = next(rate for age_limit, rate in OWNER_EXITS if y.age1 < age_limit)
        chance *= self.country_data.renter_moves
        if y.married:  # divorces, drawn on their own (Plan.partner_leaves_age), are among
            #           those exits: half of them (the other partner keeps the home)
            iso3, year = self.country_data.iso3, self.start_year + y.t
            education, birth = self.earner1.education, self.start_year - self.earner1.age
            chance -= (
                0.5 * divorce_chance(iso3, year, y.age1) * divorce_factor(iso3, education, birth)
            )
        self.exits_due += min(max(chance, 0.0), 0.9)
        if self.exits_due >= 1.0:
            self.exits_due -= 1.0
            return True
        return False

    def _sell_home(self, y: _Year) -> None:
        """Sell at the year's end: the selling costs paid, the mortgage repaid and the rest
        saved; the household rents from next year (a new lease) and weighs buying again."""
        y.home_sold = self._home_sold(y.t, y.age1)
        if self.policy is not None and self.plan.home_buying == "when_it_pays":
            self._plan_later_purchase(y.t)

    def _home_sold(self, t: int, age: int) -> float:
        """The home sold: the selling costs paid, the mortgage repaid and the rest saved
        (the equity, returned)."""
        equity = self.home_value * (1 - self._selling_share()) - self.mortgage_balance
        self.investments += equity
        self.owned = False
        self.home_value = self.mortgage_balance = self.mortgage_payment = 0.0
        self.mortgage_years_left = 0.0
        self.rent_now = None
        self.events.append({"t": t, "age": age, "event": "Home sold"})
        return equity

    def _receive_home(self, y: _Year) -> None:
        """Family hands the household a home at the start of the year (inherited or given;
        unforeseen; backtests draw it): the home it would buy now, worth what that costs
        (as received homes are: SHIW). It moves in, mortgage-free, leaving its parents' or
        a lent or rented home - or, owning already, sells it and saves what that brings.
        The plan is redone with what it can see now."""
        t, age = y.t, y.age1
        price = self.price0 * y.home_price_index * y.home_size
        if price <= 0:
            return
        if self.owned:
            self.investments += price * (1 - self._selling_share())
            self.events.append({"t": t, "age": age, "event": "Home from family (sold)"})
            return
        if self.at_parents:
            self._leave_home(t)
        self.moving_now = False
        self.rent_free = False
        self.owned = self.home_received = True
        self.bought_share = 1.0
        self.swiss_style_mortgage = False
        self.home_value = self.buy_price = price
        self.mortgage_balance = self.original_loan = self.mortgage_payment = 0.0
        self.mortgage_years_left = 0.0
        self.mortgage_age = 0
        self.bought_t = t
        # its value at the start (the plan's run owns it from then): back along the
        # home price index
        self.received_value0 = price * (
            self.price_level[0]
            / self.price_level[t]
            * self.real_home_price_index[0]
            / self.real_home_price_index[t]
        )
        y.one_off["moving"] = MOVING_PCT / 100 * price
        self.events.append({"t": t, "age": age, "event": "Home from family"})
        if self.policy is not None:
            self._expect(self._as_it_stands(self._foreseen(self.plan, t)), seen_in=t)
            self._plan_after_change(t)

    def _free_use_ends(self, t: int) -> None:
        """Family takes back the home it lent, at the start of year t (unforeseen;
        backtests draw it): the household takes a lease (and weighs buying this year) -
        or, still at its parents', weighs leaving with the rent to pay."""
        self.rent_free = False
        if self.at_parents:
            return
        self.rent_now = None
        self.moving_now = True
        self.events.append({"t": t, "age": self.earner1.age + t, "event": "Lent home ends"})
        if self.policy is not None:
            self._expect(self._as_it_stands(self._foreseen(self.plan, t)), seen_in=t)
            self._plan_later_purchase(t, earliest=t)

    def _partner_joins(self, t: int) -> None:
        """A partner moves in at the start of year t (unforeseen; backtests draw it): a
        single of the same age and degree with what the household has (two like singles
        become one couple), so savings, accounts and debts double - and an owner's equity
        comes in as cash, the partner's own home sold. The couple's norms apply from now
        on, a renting couple takes a new lease (a home for two), and the plan is redone
        with what the household can see now."""
        age = self.earner1.age + t
        if self.at_parents:  # they move in together: it leaves its parents' home
            self._leave_home(t)
        self.cash *= 2
        self.investments *= 2
        self.retirement_account *= 2
        self.student_loan_balance *= 2
        self.student_loan0 *= 2
        if self.owned:
            equity = max(self.home_value - self.mortgage_balance, 0.0)
            self.cash += equity * (1 - self._selling_share())
        else:
            self.rent_now = None  # a home for two
        (
            self.budget0,
            self.survey_income0,
            self.survey_income_after_housing0,
            self.rent0,
            self.price0,
            self.n_cars,
        ) = self._couple_norms
        self.partner_joined = True
        self.events.append({"t": t, "age": age, "event": "Partner moves in"})
        if self.policy is None:
            return
        self._expect(self._as_it_stands(self._foreseen(self.plan, t)), seen_in=t)
        if self.owned:
            self._plan_after_change(t)
        else:  # moving anyway: the couple weighs buying now
            self.moving_now = True
            self._plan_later_purchase(t, earliest=t)

    def _plan_after_change(self, t: int) -> None:
        """The consumption plan (and a renter's purchase) redone after the household
        changed (_expect run anew)."""
        if self.owned:
            self.expected_committed = (
                self._committed_buying_at(self.bought_t)
                if self.bought_t is not None and self.expected_bought_t is not None
                else self.expected_committed_bought
            )
            self._solve_consumption(t)
        else:
            self._plan_later_purchase(t)

    def _partner_leaves(self, t: int) -> None:
        """A partner dies or the couple divorces, at the start of year t (unforeseen). After
        a divorce savings and debts are split in two, and the home is sold - or kept, its
        mortgage too, with half its equity paid out - and the one left takes a new lease
        if renting. The norms become one adult's, and the plan is redone from the
        expectations of the household as it now is."""
        plan, age = self.plan, self.earner1.age + t
        divorce = plan.partner_leaves_by == "divorce"
        if divorce:
            if self.owned and not plan.divorce_keeps_home:
                self._home_sold(t, age)
            self.cash *= 0.5
            self.investments *= 0.5
            self.retirement_account *= 0.5
            self.student_loan_balance *= 0.5
            self.student_loan0 *= 0.5
            if self.owned and plan.divorce_keeps_home:  # the other's half of the equity:
                #   from savings, and the rest by borrowing it on the home (a cash-out
                #   refinance over what is left of the term, or a new one)
                owed = 0.5 * max(self.home_value - self.mortgage_balance, 0.0)
                from_cash = min(owed, max(self.cash, 0.0))
                from_investments = min(owed - from_cash, max(self.investments, 0.0))
                self.cash -= from_cash
                self.investments -= from_investments
                borrowed = owed - from_cash - from_investments
                if borrowed > 0:
                    self.mortgage_balance += borrowed
                    self.original_loan = max(self.original_loan, self.mortgage_balance)
                    if self.mortgage_years_left < 1:
                        self.mortgage_years_left = (
                            zero_if_missing(self.lending_rules.get("term")) or 25
                        )
                    if not self.swiss_style_mortgage:
                        self.mortgage_payment = annual_payment(
                            self.mortgage_balance, self.mortgage_rate, self.mortgage_years_left
                        )
            if not self.owned:
                self.rent_now = None  # a home of its own
        self.primary_parent = 1 - self.gone
        self.partner_known = True
        self._norms_for_one_adult()
        self.events.append({"t": t, "age": age, "event": "Divorce" if divorce else "Partner dies"})
        if self.policy is None:
            return
        self._expect(self._as_it_stands(self._foreseen(self.plan)))
        self._plan_after_change(t)

    def _owner_move_chance(self, age: int) -> float:
        return min(
            next(rate for age_limit, rate in OWNER_MOVES if age < age_limit)
            * self.country_data.renter_moves,
            0.5,
        )

    def _selling_share(self) -> float:
        return SELLING_PCT_BY_COUNTRY.get(self.country_data.iso3, SELLING_PCT) / 100

    def _buying_share(self, y: _Year, price: float) -> float:
        """Transfer taxes and fees of buying a home at this price, as a share of it."""
        tax = purchase_tax(
            self.country_data.iso3,
            self.lending_rules,
            self.inputs,
            self.transfer_tax_given,
            price,
            y.price_level,
            y.age1,
        )
        return tax / price + self._closing_pct() / 100 if price > 0 else 0.0

    def _closing_pct(self) -> float:
        return (
            zero_if_missing(self.lending_rules.get("closing_pct"))
            if self.lending_rules
            else self.plan.closing_cost_pct
        )

    def _owning_pays(self, y: _Year) -> bool:
        """Whether owning the home the household wants would cost less a year than
        renting it, plus what owning is worth beyond the money (_owning_value)
        (econsim.tenure): the household's own loan (what its savings leave it to borrow),
        this year's rate, taxes, fees and rules (US: the income tax itemising
        saves), how often owners of its age move, the years it has left, and the rise in
        prices it expects."""
        t, plan, country_data = y.t, self.plan, self.country_data
        price = self.price0 * y.home_price_index * y.home_size
        if price <= 0:
            return False
        terms = self._purchase_terms(y, price)
        buying = (terms["up_front"] - (price - terms["loan"]) + terms["insurance_premium"]) / price
        loan = terms["loan"]
        if not self.expecting:  # savings beyond the costs and a buffer go into the home
            buffer = BUYER_RESERVE_MONTHS * self.previous_recurring / 12
            own_money = self.cash + self.investments - buffer - (buying + MOVING_PCT / 100) * price
            loan = min(loan, max(price - own_money, 0.0))
        running = sum(
            owner_costs(
                plan,
                self.lending_rules,
                country_data.iso3,
                price,
                loan,
                price,
                loan,
                loan * terms["rate"],
                y.price_level,
            ).values()
        )
        if self.us_resident:  # the income tax that itemising interest and property tax saves
            property_tax_pct = zero_if_missing(self.lending_rules.get("property_tax_pct"))
            property_tax = price * property_tax_pct / 100
            running -= sum(self.taxes(y, y.gross)[0]) - sum(
                self.taxes(y, y.gross, loan * terms["rate"], property_tax)[0]
            )
        inflation = self.expected_inflation(t)
        costs = owning_costs(
            loan_share=loan / price,
            mortgage_rate=terms["rate"],
            savings_return=(1 + self.expected_real_return(t)) * (1 + inflation) - 1,
            running_share=running / price,
            buying_share=buying,
            selling_share=self._selling_share(),
            moving_share=MOVING_PCT / 100,
            move_chance=self._owner_move_chance(y.age1),
            renter_move_chance=self._renter_move_chance(y.age1),
            years_left=self.life_end - y.age1,
            expected_rise=(1 + self.expected_real_home_rise(t)) * (1 + inflation) - 1,
        )
        rent = self._rent_same_home(y)
        self.owning_over_renting = costs.total * price / rent if rent > 0 else float("inf")
        # lent a home, it pays no rent: owning must be worth its whole cost
        rent_saved = 0.0 if self.rent_free and not self.expecting else 1.0
        return self.owning_over_renting < rent_saved + self._owning_value_now(t, y.age1)

    def _rent_same_home(self, y: _Year) -> float:
        """A new lease on the home the household would buy (the default rent's home scaled
        to the one priced: CountryData.home_rent_ratio; with its room for children)."""
        size = self.country_data.home_rent_ratio if self.plan.home_price is None else 1.0
        return self.rent0 * y.rent_index * size * y.home_size

    def _purchase_terms(self, y: _Year, price: float) -> dict:
        """What buying a home at this price would take this year: the loan the lenders'
        limits allow (and which limit binds), the money needed up front (down payment,
        taxes, fees; Canada's mortgage insurance is added to the loan) and the loan's
        terms."""
        plan, country_data, lending_rules, t, price_level, age1 = (
            self.plan,
            self.country_data,
            self.lending_rules,
            y.t,
            y.price_level,
            y.age1,
        )
        down_payment_min, term, rate, fixed_all = mortgage_terms(
            lending_rules,
            self.inputs,
            plan,
            country_data.iso3,
            age1,
            t,
            self.mortgage_rate_now,
            self.mortgage_rate_long_run,
            self.history,
            self.down_payment_given,
            price,
            price_level,
        )
        swiss_style = country_data.iso3 in SWISS_STYLE_MORTGAGE and not (term and term > 0)
        limits = loan_limits(
            lending_rules,
            plan,
            country_data.iso3,
            price,
            rate,
            term,
            down_payment_min,
            # lenders count pensions as income (they are taxed lightly: net as gross)
            sum(y.usual_gross) + y.pension_income,
            y.usual_net_income,
            swiss_style,
        )
        loan = max(min(limits.values()), 0.0)
        tax_buy = purchase_tax(
            country_data.iso3,
            lending_rules,
            self.inputs,
            self.transfer_tax_given,
            price,
            price_level,
            age1,
        )
        closing = price * self._closing_pct() / 100
        insurance_premium = 0.0
        if country_data.iso3 == "CAN" and loan > 0.8 * price:
            loan_to_value = loan / price
            insurance_premium = loan * (
                0.04 if loan_to_value > 0.9 else 0.031 if loan_to_value > 0.85 else 0.028
            )
        elif loan > 0.9 * price and lending_rules:  # e.g. the US FHA's upfront premium
            insurance_premium = (
                loan * zero_if_missing(lending_rules.get("mortgage_ins_upfront_pct")) / 100
            )
        return {
            "price": price,
            "loan": loan,
            "binding": min(limits, key=limits.get),
            "up_front": price - loan + tax_buy + closing,
            "insurance_premium": insurance_premium,
            "loan_ok": loan >= 0.5 * price * (1 - down_payment_min)
            or self.cash + self.investments >= price,
            "term": term,
            "rate": rate,
            "fixed_all": fixed_all,
            "swiss_style": swiss_style,
        }

    def _try_to_buy(self, y: _Year) -> None:
        """Buy the planned home if the lenders' limits and the savings allow it - or, where
        they do not, the dearest cheaper home (down to STARTER_HOME_STEPS' last share of the
        planned price) that they allow, as first-time buyers do."""
        plan, t, age1 = self.plan, y.t, y.age1
        planned_price = self.price0 * y.home_price_index * y.home_size
        # money kept back after buying: the plan's emergency fund (as peers spend), or
        # lenders' usual reserves (the life-cycle plan keeps its own buffer)
        reserve_months = (
            plan.emergency_fund_months if self.policy is None else BUYER_RESERVE_MONTHS
        )
        buffer = reserve_months * self.previous_recurring / 12
        liquid = self.cash + self.investments
        # the expectation run settles for a cheaper home as the household would (its
        # lenders' limits; it does not check savings, which the plan saves for)
        steps = (1.0,) if plan.home_price is not None else STARTER_HOME_STEPS
        terms = None
        for share in steps:
            terms = self._purchase_terms(y, planned_price * share)
            own_share = terms["up_front"] - self._down_payment_help(terms["up_front"])
            if terms["loan_ok"] and (
                self.expecting or liquid - own_share - MOVING_PCT / 100 * terms["price"] >= buffer
            ):
                break
        else:
            terms = self._purchase_terms(y, planned_price)  # why the planned home is not
            self._note_why_not_bought(y, terms)
            return
        price, loan = terms["price"], terms["loan"]
        self.bought_share = share
        self.swiss_style_mortgage = terms["swiss_style"]
        self.owned = True
        # family's help with a first home goes to the purchase: the household pays the rest
        help_given = self._down_payment_help(terms["up_front"])
        if help_given > 0:
            self.helped_to_buy = True
            self.events.append({"t": t, "age": age1, "event": "Family help with the purchase"})
        y.one_off["house_purchase"] = terms["up_front"] - help_given
        y.one_off["moving"] = MOVING_PCT / 100 * price
        self.home_value = self.buy_price = price
        self.mortgage_balance = self.original_loan = loan + terms["insurance_premium"]
        self.mortgage_rate = terms["rate"]
        self.fixed_rate_years = terms["term"] if terms["fixed_all"] else self.fixation_years
        self.mortgage_years_left = terms["term"]
        self.mortgage_age = 0
        self.mortgage_payment = (
            annual_payment(self.mortgage_balance, self.mortgage_rate, self.mortgage_years_left)
            if not self.swiss_style_mortgage
            else 0.0
        )
        self.bought_t = t
        self.events.append({"t": t, "age": age1, "event": "House purchase"})
        if (
            self.policy is not None
            and t != self.planned_buy_t
            and self.expected_bought_t is not None
        ):
            self.planned_buy_t = t
            self.expected_committed = self._committed_buying_at(t)
            self._solve_consumption(t)
        if price < planned_price * 0.999:
            self.warnings.append(
                f"At age {age1} the planned home was out of reach; a cheaper one "
                f"({price / planned_price:.0%} of its price) was bought instead."
            )
        if self.planned_buy_t is not None and t > self.planned_buy_t:
            self.warnings.append(
                f"House purchase delayed from age {self.earner1.age + self.planned_buy_t} "
                f"to {age1}: the "
                f"binding limit was {terms['binding']} and/or savings for the "
                f"{terms['up_front'] / price * 100:.0f}% up-front (down payment + taxes + fees)"
            )

    def _note_why_not_bought(self, y: _Year, terms: dict) -> None:
        """Why the planned home is still out of reach (kept from the last year anyone
        still earned: after retirement no lender would lend, which would hide the
        reason)."""
        country_data, price_level = self.country_data, y.price_level
        if sum(y.usual_gross) > 0 or self.why_not_bought is None:
            self.why_not_bought = (
                f"up-front {terms['up_front'] / price_level:,.0f} {country_data.currency} in "
                "today's money (down payment, taxes, fees) > savings minus the buffer kept"
                if terms["loan_ok"]
                else f"the {terms['binding']} limit allows a loan of only "
                f"{terms['loan'] / price_level:,.0f} {country_data.currency} in today's money"
            )
        if y.t == self.n_years - 1:
            self.warnings.append(
                f"House never affordable within the horizon "
                f"({self.why_not_bought}). Try a cheaper home, a larger down "
                "payment or a longer term."
            )

    def _wealth_tax(self, y: _Year) -> None:
        """Norway, Switzerland."""
        rules = self.household_rules
        rate = zero_if_missing(rules.get("wealth_tax_rate"))
        if rate:
            base = (
                self.cash
                + self.investments * (0.8 if self.country_data.iso3 == "NOR" else 1.0)
                + self.home_value * zero_if_missing(rules.get("wealth_home_share"))
                - self.mortgage_balance
            )
            threshold = zero_if_missing(rules.get("wealth_tax_threshold")) * 2 * y.price_level
            if base > threshold:
                y.spending["wealth_tax"] = rate * (base - threshold)

    def _consumption(self, y: _Year) -> None:
        """Everyday spending: what the life-cycle plan sets (econsim.consumption) - its
        total, split over the lines as peers with this income spend (the budget so far);
        everything else is committed. Without a plan (the expectation run, or the budget
        option): as peers spend."""
        spending, plan = y.spending, self.plan
        lines = [k for k in spending if is_consumption(k)]
        y.consumption_norm = sum(spending[k] for k in lines)
        y.committed_costs = sum(
            amount for k, amount in spending.items() if not is_consumption(k)
        ) + sum(y.one_off.values())
        y.consumption = y.consumption_norm
        y.constrained = False
        if self.policy is None:
            return
        price_level, t = y.price_level, y.t
        # its expected income, revised by how its usual income turned out
        usual_real = y.usual_net_income / price_level
        expected_usual = self.expected_usual_income[t]
        surprise = usual_real / expected_usual if expected_usual > 0 and usual_real > 0 else 1.0
        scale = max(self.expected_income[t] * surprise, 0.05 * float(np.max(self.expected_income)))
        wealth = self.grow_cash(self.cash) + self.investments * (1 + y.investment_return)
        if (
            self.planned_buy_t == t and not self.owned and self.expected_bought_t is not None
        ):  # the plan buys this year but has not (no move yet, or out of reach): what it
            #  saved for the purchase (as far as it has) stays kept for it, as the plan
            #  counts it spent
            wealth -= min(self._saved_before_buying(t) * price_level, max(wealth, 0.0))
        cash_on_hand = (wealth + y.net - y.committed_costs) / price_level / scale
        share = self.policy.consumption(t - self.policy_start, cash_on_hand)
        floor = SUBSISTENCE_SHARE * y.household_size
        y.constrained = cash_on_hand - share < 1e-6 - (0.0 if y.retired else PLAN_BORROW_LIMIT)
        consumption = max(share, floor) * scale * price_level
        if y.retired and not plan.spend_down:  # savings left to heirs: live on income
            consumption = min(
                consumption, max(y.net - y.committed_costs, floor * scale * price_level)
            )
        if y.consumption_norm > 0:
            factor = consumption / y.consumption_norm
            for k in lines:
                spending[k] *= factor
        else:
            spending["budget:other"] = consumption
        y.consumption = consumption

    def _price_factors(self, y: _Year) -> dict[str, float]:
        """What each line's PRICE did this year (quantities aside): the household's own
        cost of living, like the UK Household Costs Indices - its own basket, with market
        rents and what its mortgage actually costs (fixed loans: nothing more)."""
        t, price_level, real_wage_level = y.t, y.price_level, y.real_wage_level
        factors = {
            "rent": y.rent_index,
            "owner_costs": y.home_price_index,
            "children": price_level,
            "emergencies": price_level * real_wage_level,
            "childcare": price_level
            * real_wage_level
            * self.relative_price_beyond_wages("childcare", t),
            "health": price_level
            * real_wage_level
            * self.relative_price_beyond_wages("insurance_health", t),
            "cars": price_level
            * real_wage_level
            * self.relative_price_beyond_wages("insurance_vehicle", t),
            "public_transport": price_level * real_wage_level,
            "university": price_level * real_wage_level,
            "long_term_care": price_level * real_wage_level,
            "mortgage_payment": 1.0,
            "mortgage_insurance": 1.0,
            "student_loan": 1.0,
        }
        for k in self.budget0:
            factors[f"budget:{k}"] = price_level * self.relative_price(k, t)
        return factors

    def _balance_budget(self, y: _Year) -> None:
        """Saving = net income - spending; when the money runs out: cut discretionary
        spending, borrow (within a limit), cut living costs; in old age, borrow against the
        home and then the state's minimum income for older people."""
        plan, spending = self.plan, y.spending

        def totals():
            y.recurring = sum(spending.values())
            y.total_spending = y.recurring + sum(y.one_off.values())
            y.saving = y.net - y.total_spending

        totals()
        self.previous_housing_cost = (
            y.interest
            + spending.get("owner_costs", 0.0)
            + spending.get("mortgage_insurance", 0.0)
            + spending.get("mortgage_interest_relief", 0.0)
        ) * (1 + self.inflation_path[y.t])
        y.squeeze = 0.0
        # retirees cannot borrow unsecured: owners borrow against the home at mortgage
        # rates (equity release), and everyone cuts living costs harder first
        self.debt_rate_now = (
            (self.mortgage_rate_long_run + 0.01 if self.owned else self.debt_rate)
            if y.retired
            else self.debt_rate
        )

        def available():
            return (
                self.grow_cash(self.cash) + self.investments * (1 + y.investment_return) + y.saving
            )

        available_now = available()
        # how much to find: what savings cannot cover - or, for households that protect
        # their savings, the whole of this year's shortfall on regular costs
        need = max(
            -available_now, y.recurring - y.net if plan.protect_savings and not y.retired else 0.0
        )
        # (the life-cycle plan already keeps within what can be borrowed; the
        # expectation run spends as planned)
        budgeting = plan.budget_constraint and not self.expecting
        if need > 0 and budgeting and self.policy is None:
            y.squeeze = cut_extras(spending, need, y.retired)
            if y.squeeze:
                totals()
        # beyond what a household can borrow unsecured (credit cards, overdrafts: a share
        # of a year's income), everything but housing, care, health and loans is cut
        limit = 0.0 if y.retired else BORROW_LIMIT * max(y.net, 0.0)
        available_now = available()
        if available_now < -limit and budgeting:
            cut = cut_living_costs(spending, -limit - available_now)
            if cut:
                y.squeeze += cut
                totals()
        # what is not run up as debt: in old age, with savings gone, owners borrow against
        # the home (up to its equity) and beyond that the state's minimum income for older
        # people (safety-net pension, housing benefit) fills the year's gap; at working
        # age, beyond what can be borrowed unsecured, income support (food, cash and
        # housing help) does. Debts older than the year that nothing can repay are
        # written off (bankruptcy), not paid as income.
        # (without the budget constraint, a working household is shown running into debt)
        y.assistance = y.support = y.written_off = 0.0
        available_now = available()
        if y.retired:
            floor = -(self.home_value - self.mortgage_balance) * 0.8 if self.owned else 0.0
        else:
            floor = -limit - (self.home_value - self.mortgage_balance) * 0.8 * self.owned
        if available_now < floor and (y.retired or budgeting):
            gap = floor - available_now
            this_year = min(gap, max(-y.saving, 0.0))  # the year's own shortfall
            if y.retired:
                y.assistance = this_year
            else:
                y.support = this_year
            y.written_off = gap - this_year
            y.saving += gap
            y.net += this_year
        self.previous_recurring = y.recurring

    def _move_balances(self, y: _Year) -> None:
        """Interest and returns, then the saving: the emergency fund (cash) first; the
        rest split between bank deposits and investments as the country's households
        hold their savings."""
        plan = self.plan
        target = plan.emergency_fund_months * y.recurring / 12
        self.cash = self.grow_cash(self.cash)
        self.investments *= 1 + y.investment_return
        # employer pension contributions: a retirement account (net worth, not liquid), in
        # the years its jobs have a workplace pension
        covered = plan.workplace_pension
        y.match = (
            zero_if_missing(self.household_rules.get("employer_match_pct")) / 100 * sum(y.gross)
            if covered is None or covered[min(y.t, len(covered) - 1)]
            else 0.0
        )
        self.retirement_account = self.retirement_account * (1 + y.investment_return) + y.match
        y.released = 0.0
        if (
            y.age1 >= self.retirement_age and self.retirement_account
        ):  # pension pots become spendable at retirement
            y.released = self.retirement_account
            self.investments += self.retirement_account
            self.retirement_account = 0.0
        self.cash += y.saving
        free = self.cash + self.investments - target
        if self.sector_portfolio is not None:
            free_years = max(free, 0.0) / max(y.net, 1.0)  # free savings in years of income
            toward_sector = free_years / (free_years + self.portfolio_wealth_k)
            self.equity_share_now = self.equity_share + toward_sector * (
                self.sector_portfolio[0] - self.equity_share
            )
            self.deposit_share_now = self.deposit_share + toward_sector * (
                self.sector_portfolio[1] - self.deposit_share
            )
        if free > 0:
            self.cash, self.investments = (
                target + self.deposit_share_now * free,
                (1 - self.deposit_share_now) * free,
            )
        else:
            self.cash, self.investments = self.cash + self.investments, 0.0
        self.previous_cash_target = target

    def _row(self, y: _Year) -> dict:
        gross, income_tax, ssc, pension_contributions, spending, owned = (
            y.gross,
            y.income_tax,
            y.ssc,
            y.pension_contributions,
            y.spending,
            self.owned,
        )
        return {
            "t": y.t,
            "year": self.start_year + y.t,
            "age1": y.age1,
            "age2": y.age2,
            "married": y.married,
            "at_parents": self.at_parents,
            "rent_free": self.rent_free,
            "n_children": y.n_children,
            "owned": owned,
            "price_factor": y.price_level,
            "gross1": gross[0],
            "gross2": gross[1],
            "gross": sum(gross),
            "income_tax_local": sum(income_tax),
            "ssc_local": sum(ssc),
            "pension_contrib": sum(pension_contributions),
            "us_tax": y.us_tax,
            "us_method": y.us_method,
            "child_benefits": y.child_benefits,
            "leave_benefits": y.leave_benefits,
            "leave_months": sum(y.leave_months),
            "unemployment_months": y.unemployment_months,
            "job_loss_benefits": y.job_loss_benefits,
            "unemployment_risk_cost": y.unemployment_cost,
            "employer_pension": y.match,
            "budget_scale": y.budget_scale,
            "child_penalty_factor": y.family_work_factor,
            "spending_squeeze": y.squeeze,
            "retirement_account": self.retirement_account,
            "pension_income": y.pension_income,
            "family_transfers": y.transfers,
            "retired": y.retired,
            "old_age_assistance": y.assistance,
            "income_support": y.support,
            "debts_written_off": y.written_off,
            "net1": gross[0] - income_tax[0] - ssc[0] - pension_contributions[0],
            "net2": gross[1] - income_tax[1] - ssc[1] - pension_contributions[1],
            "net_income": y.net,
            "usual_net_income": y.usual_net_income,
            "household_size": y.household_size,
            "consumption": y.consumption,
            "consumption_norm": y.consumption_norm,
            "committed_costs": y.committed_costs,
            "owning_over_renting": self.owning_over_renting,
            "owner_housing": sum(y.spending.get(k, 0.0) for k in OWNER_LINES)
            + y.one_off.get("house_purchase", 0.0)
            + y.one_off.get("moving", 0.0),
            "rent_if_renting": y.rent_if_renting,
            "rent_same_home": y.rent_same_home,
            "home_wanted": self.price0 * y.home_price_index * y.home_size,
            "children_at_home": y.n_home,
            "buying_up_front": y.one_off.get("house_purchase", 0.0) + y.one_off.get("moving", 0.0),
            # a renter's removals (expected), on either of the plan's paths
            "removals_if_renting": self._renter_move_chance(y.age1)
            * MOVING_PCT
            / 100
            * self.price0
            * y.home_price_index
            * y.housing_scale,
            "spending_constrained": y.constrained,
            "inflows": y.transfers + y.released,
            "unemployment_chance": y.unemployment_chance,
            "income_kept_unemployed": y.income_kept_unemployed,
            **spending,
            **{f"oneoff:{k}": amount for k, amount in y.one_off.items()},
            "expenses_recurring": y.recurring,
            "expenses_total": y.total_spending,
            "saving": y.saving,
            "cash": self.cash,
            "invest": self.investments,
            "liquid": self.cash + self.investments,
            "rent_market": y.rent_market,  # a new lease for this household now
            "home_value": self.home_value if owned else 0.0,
            "mortgage_balance": self.mortgage_balance if owned else 0.0,
            "mortgage_interest": y.interest,
            "mortgage_rate": self.mortgage_rate * 100 if owned else 0.0,
            "student_loan_balance": max(self.student_loan_balance, 0.0),
            # for the household's own cost index (_result), in runs that build it
            **(
                {
                    "_pfac": self._price_factors(y),
                    "_exp": {k: amount for k, amount in spending.items() if amount > 0},
                }
                if self.cost_index_wanted
                else {}
            ),
        }

    # ------------------------------------------------------------------ result
    def _result(self) -> Result:
        rows = self.rows
        for row, cost_index in zip(rows, own_cost_index(rows)):
            row.pop("_pfac")
            row.pop("_exp")
            row["cost_index"] = cost_index
        df = pd.DataFrame(rows).fillna(0.0)
        df["home_equity"] = df["home_value"] - df["mortgage_balance"]
        df["net_worth"] = df["liquid"] + df["home_equity"] + df["retirement_account"]
        income_tax_and_ssc = df["income_tax_local"] + df["ssc_local"]
        df["local_tax_rate"] = np.where(
            df["gross"] > 0, income_tax_and_ssc / df["gross"].replace(0, np.nan), 0
        )
        df["saving_rate"] = np.where(
            df["net_income"] > 0, df["saving"] / df["net_income"].replace(0, np.nan), 0
        )
        summary = summarise(
            df,
            self.plan,
            self.retirement_age,
            self.horizon_age,
            self.pension_nrr,
            self.household_rules,
            self.warnings,
        )
        return Result(
            df,
            self.events,
            self.warnings,
            self.inputs,
            summary,
            [path for path in self.career_paths if path is not None],
        )


def to_display(
    result: Result,
    country_data: CountryData,
    real: bool = True,
    currency: str = "local",
    deflator: str = "cpi",
) -> pd.DataFrame:
    """Convert money columns: real (start-year prices; deflator "cpi" = consumer prices,
    "own" = what the household's own spending costs) and/or USD / intl $ at the
    start-year exchange rate / PPP (held constant)."""
    df = result.years.copy()
    skip = {
        "t",
        "year",
        "age1",
        "age2",
        "married",
        "n_children",
        "children_at_home",
        "owned",
        "price_factor",
        "cost_index",
        "us_method",
        "unemployment_months",
        "local_tax_rate",
        "saving_rate",
        "budget_scale",
        "leave_months",
        "mortgage_rate",
        "child_penalty_factor",
        "retired",
    }
    money = [
        column
        for column in df.columns
        if column not in skip and pd.api.types.is_numeric_dtype(df[column])
    ]
    deflator_by_year = (
        (df["cost_index"] if deflator == "own" and "cost_index" in df else df["price_factor"])
        if real
        else 1.0
    )
    currency_rate = {
        "local": 1.0,
        "USD": country_data.lcu_per_usd.value,
        "intl$": country_data.lcu_per_intl.value,
    }[currency]
    for column in money:
        df[column] = df[column] / deflator_by_year / currency_rate
    return df
