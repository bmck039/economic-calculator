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

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .assumptions import (
    BORROW_LIMIT,
    CAR_ELASTICITY,
    CHURCH_TAX,
    FPL_2025,
    HOME_DRIFT,
    HOUSING_ELASTICITY,
    MOVING_PCT,
    PER_PERSON_LINES,
    PORTFOLIO_HALFWAY_WEALTH,
    PRICE_TREND_YEARS,
    REFINANCE_COUNTRIES,
    RENT_BURDEN_MAX,
    RENT_ELASTICITY,
    RENTER_MOVES,
    SWISS_STYLE_MORTGAGE,
    WEALTH_MPC,
    WEALTH_MPC_DECLINE,
    YOUNG_DRIVER,
)
from .career import RANK_PERSISTENCE
from .cohort import from_relative, to_relative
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
from .inputs import pay_factor_for_education, resolve, unemployment_rate_for
from .model import CountryData, Plan
from .money import (
    annual_payment,
    replacement_rate_at,
    replacement_rate_in_month,
    roll_to_year,
    value_at_age,
    zero_if_missing,
)
from .tax import (
    USParams,
    household_income_tax,
    local_rates,
    us_expat_tax,
    us_fica,
    us_resident_tax,
    youth_tax_factor,
)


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


class _Year:
    """What one simulated year has worked out so far (its ages, price levels, incomes,
    taxes and spending), passed from one stage of the year to the next."""

    def __init__(self, t: int, ages: tuple[int, int]):
        self.t = t
        self.age1, self.age2 = ages
        self.ages = ages


class _Simulation:
    """One household from the start age to the horizon. __init__ resolves the inputs and
    sets up everything fixed for the whole run (price paths, pay, the living budget,
    lending rules, the starting balances); `_year` then runs one year, stage by stage,
    and moves the balances on."""

    # ------------------------------------------------------------------ setup
    def __init__(self, plan: Plan, country_data: CountryData, us: USParams | None, history):
        self.plan, self.country_data, self.us, self.history = plan, country_data, us, history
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
        self.horizon_age = int(round(inputs["horizon_age"]["value"]))
        home_trend = inputs.get("home_trend_10y", {}).get("value")
        rent_trend = inputs.get("rent_trend_10y", {}).get("value", home_trend)
        self.start_year = plan.start_year
        self.data_year = country_data.data_year
        self.cpi = country_data.cpi or None

        self.earner1, self.earner2 = plan.earners
        self.n_years = max(self.horizon_age - self.earner1.age + 1, 1)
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
        ) = earnings_setup(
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
        self._setup_family()
        self._setup_housing()
        self._setup_balances()

    def to_start_money(self, value, year=None):
        """Data-year money -> start-year money (back to a past start year with the actual
        CPI in backtests)."""
        if self.history is not None:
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
        self.spending_level = (
            plan.spending_level
            if plan.spending_level is not None
            else (
                float(country_data.spending_level.value)
                if plan.spending_fit and country_data.spending_level is not None
                else 1.0
            )
        )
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
        if history is not None:  # back then: each price vs the CPI, spending norms vs real wages
            relative_level = history.relative_price_level.get
            self.average_wage0 *= history.wage_level
            for k in self.budget0:
                self.budget0[k] *= relative_level(k, 1.0) / history.wage_level
            if self.survey_income_after_housing0:
                self.survey_income_after_housing0 /= history.wage_level
                self.survey_income0 /= history.wage_level
            self.rent0 *= history.rent_level
            self.price0 *= history.home_level
            self.childcare0 *= relative_level("childcare", 1.0)
            self.child_spending0 /= history.wage_level
            self.car_running_cost0 *= relative_level("vehicle_running", 1.0)
            self.car_insurance0 *= relative_level("insurance_vehicle", 1.0)
            self.transit0 *= relative_level("transport_services", 1.0)
            self.health_price_factor = relative_level("insurance_health", 1.0)
        # current price trends: each cost's last-10-year trend vs prices in general
        # continues for the next 10 years (then it moves with prices / wages like the rest)
        self.price_trends = country_data.price_trends if plan.price_outlook == "trend" else {}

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
        self.primary_parent = plan.primary_parent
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
        self.job_loss = plan.job_loss

    def _setup_housing(self) -> None:
        """Lending rules (plan defaults where the country has no curated rules) and a home
        already owned at the start."""
        plan, country_data, inputs = self.plan, self.country_data, self.inputs
        self.planned_buy_t = (
            None if plan.buy_house_age is None else plan.buy_house_age - self.earner1.age
        )
        self.why_not_bought = None  # why the planned home is not yet affordable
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
        if inputs["own_home"]["value"]:  # already own: today's value, balance, rate, term left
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
        if not e.works or age >= self.retirement_age or age < 18:
            return 0.0
        penalty_factor = 1.0
        if e.pay_path is not None:  # given pay (backtests: what it was)
            return float(e.pay_path[min(t, len(e.pay_path) - 1)])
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
        if history is not None and line in history.relative_price:
            price = history.relative_price[line][min(t, len(history.relative_price[line]) - 1)]
            if price == price:
                return price
        trend = self.price_trends.get(line)
        return (
            (1 + min(max(trend[0], -4.0), 4.0) / 100) ** min(t, PRICE_TREND_YEARS)
            if trend
            else 1.0
        )

    def relative_price_beyond_wages(self, line: str, t: int) -> float:
        """For costs that already rise with wages: only the part of the trend beyond."""
        history = self.history
        if history is not None and line in history.relative_price:
            price = history.relative_price[line][min(t, len(history.relative_price[line]) - 1)]
            if price == price:
                return price / self.real_wage_level[t]  # what that price actually did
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
            )
            total_gross = sum(gross) or 1.0
            return (
                [us_tax.income_tax * lcu_per_usd * pay / total_gross for pay in gross],
                [us_tax.ssc * lcu_per_usd * pay / total_gross for pay in gross],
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
        return list(income_tax), list(ssc)

    # ------------------------------------------------------------------ one year
    def run(self) -> Result:
        for t in range(self.n_years):
            self.rows.append(self._year(t))
        return self._result()

    def _year(self, t: int) -> dict:
        y = _Year(t, (self.earner1.age + t, self.earner2.age + t))
        self._prices_and_family(y)
        self._transfers(y)
        self._usual_income(y)
        self._actual_income(y)
        self._living_costs(y)
        self._one_offs(y)
        self._housing(y)
        self._wealth_tax(y)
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
        y.married = self.married_from_start or (self.marry_t is not None and t >= self.marry_t)
        y.child_ages = [
            t - birth_t for birth_t in self.birth_t if birth_t is not None and t >= birth_t
        ]
        y.n_children = len(y.child_ages)
        y.n_dependants = sum(1 for k in y.child_ages if k <= 18)  # benefits and taxes
        y.n_home = sum(
            1 for k in y.child_ages if k <= self.dependent_to_age
        )  # living at home (costs)
        y.n_child_tax_credit = sum(1 for k in y.child_ages if k < 17)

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
                self.wage_multiple_sum[i] += y.usual_gross[i] / y.average_wage
                self.years_worked[i] += 1
                self.net_share_sum[i] += y.usual_net[i] / y.usual_gross[i]
            elif y.ages[i] >= self.retirement_age and self.years_worked[i] and self.pension_nrr:
                if self.first_pension[i] is None:
                    career_wage_multiple = self.wage_multiple_sum[i] / self.years_worked[i]
                    replacement_rate = (
                        replacement_rate_at(self.pension_nrr, career_wage_multiple) / 100
                    )
                    self.first_pension[i] = (
                        replacement_rate
                        * career_wage_multiple
                        * y.average_wage
                        * self.net_share_sum[i]
                        / self.years_worked[i],
                        y.price_level,
                    )
                    self.events.append({"t": t, "age": age1, "event": f"Partner {i + 1} retires"})
                pensions[i] = self.first_pension[i][0] * y.price_level / self.first_pension[i][1]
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
        y.retired = sum(y.usual_gross) == 0 and min(y.ages) >= self.retirement_age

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
        y.rent = y.rent_market = 0.0
        if not self.owned:
            y.rent = self._rent(y, relative_income)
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
        spending_level = self.spending_level
        spending = y.spending = {
            f"budget:{k}": amount * price_level * y.budget_scale * self.relative_price(k, t)
            for k, amount in self.budget0.items()
        }
        # what households spend beyond any survey category, even at national-accounts
        # level (interest on consumer debt, gifts and transfers, giving, irregular big
        # costs): the calibrated level (econsim.backtest / .calibrate), as its own line
        if spending_level > 1.0:
            spending["budget:other_unrecorded"] = (spending_level - 1.0) * sum(spending.values())
        elif spending_level < 1.0:  # the national-accounts basket overshoots: scaled down
            spending = y.spending = {k: amount * spending_level for k, amount in spending.items()}
        # wealth effect: before retirement households spend a share of their savings
        # above the emergency fund each year (bigger homes, cars, trips, helping family);
        # calibrated in econsim.backtest on what SCF couples actually accumulated
        wealth_mpc = plan.wealth_mpc if plan.wealth_mpc is not None else WEALTH_MPC
        saving_for_home = not self.owned and self.planned_buy_t is not None
        if wealth_mpc and not y.retired and not saving_for_home:
            free_wealth = max(self.cash + self.investments - self.previous_cash_target, 0.0)
            base_spending = sum(spending.values())
            if base_spending > 0 and free_wealth > 0:
                mpc_decline = (
                    plan.wealth_mpc_decline
                    if plan.wealth_mpc_decline is not None
                    else WEALTH_MPC_DECLINE
                )
                if (
                    mpc_decline and y.usual_net_income > 0
                ):  # less of each dollar spent as savings pile up
                    free_wealth *= (1 + free_wealth / y.usual_net_income) ** -mpc_decline
                wealth_factor = 1 + wealth_mpc * free_wealth / base_spending
                spending = y.spending = {
                    k: amount * wealth_factor for k, amount in spending.items()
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
                spending_level
                * sum(amount for k, amount in self.budget0.items() if k in PER_PERSON_LINES)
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
                self.to_start_money(FPL_2025[0] + FPL_2025[1] * (2 + y.n_home), 2025) * price_level
            )
            health = health_cost(
                rules,
                country_data.iso3,
                y.ages,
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
                max(2 - self.n_cars, 0) * self.transit0 * price_level * real_wage_level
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
        if self.marry_t is not None and t == self.marry_t and not self.married_from_start:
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
        if not self.owned and self.planned_buy_t is not None and t >= self.planned_buy_t:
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
            # an owned home follows the (repeat-sales) price index
            drift = next(rate for age_limit, rate in HOME_DRIFT if y.age1 < age_limit)
            self.home_value *= (
                self.price_level[t + 1]
                / self.price_level[t]
                * self.real_home_price_index[t + 1]
                / self.real_home_price_index[t]
                * (1 + drift)
            )
        else:
            y.spending["rent"] = y.rent

    def _rent(self, y: _Year, relative_income: float) -> float:
        """This year's rent while renting (expected over whether the household moves).
        Staying, the rent rises with market rents less the discount sitting tenants get;
        moving (the share of renting couples of that age who move each year, or anyone
        whose rent passes RENT_BURDEN_MAX of income and could pay less), a new lease costs
        what a couple with this income and these children pays now. The default rents are
        new leases; your own rent keeps its gap to them."""
        plan, country_data = self.plan, self.country_data
        elasticity = plan.housing_elasticity
        if elasticity is None:
            elasticity = (
                country_data.rent_elasticity.value
                if country_data.rent_elasticity is not None
                else RENT_ELASTICITY
            )
        size = country_data.rent_factor_per_child[min(y.n_home, 2) - 1] if y.n_home else 1.0
        want = (
            min(max(relative_income, 0.25), 4.0) ** elasticity * size
        )  # vs the typical couple's rent
        first = self.rent_now is None
        if first:
            self.rent_want0 = want
        taste = 1 / self.rent_want0 if plan.rent is not None else 1.0
        # the default rents are new leases (recent movers, asking rents)
        market = y.rent_market = self.rent0 * y.rent_index * want * taste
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
            move_share = min(
                next(rate for age_limit, rate in RENTER_MOVES if y.age1 < age_limit)
                * country_data.renter_moves,
                0.9,
            )
            if market < stay > RENT_BURDEN_MAX * y.usual_net_income:
                move_share = 1.0
            self.rent_now = (1 - move_share) * stay + move_share * market
        self.previous_rent_index = y.rent_index
        return self.rent_now

    def _try_to_buy(self, y: _Year) -> None:
        """Buy the planned home if the lenders' limits and the savings allow it."""
        plan, country_data, lending_rules, t, price_level, age1 = (
            self.plan,
            self.country_data,
            self.lending_rules,
            y.t,
            y.price_level,
            y.age1,
        )
        price = self.price0 * y.home_price_index * y.housing_scale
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
        self.swiss_style_mortgage = country_data.iso3 in SWISS_STYLE_MORTGAGE and not (
            term and term > 0
        )
        household_gross = sum(y.usual_gross)
        limits = loan_limits(
            lending_rules,
            plan,
            country_data.iso3,
            price,
            rate,
            term,
            down_payment_min,
            household_gross,
            y.usual_net_income,
            self.swiss_style_mortgage,
        )
        binding = min(limits, key=limits.get)
        loan = max(min(limits.values()), 0.0)
        # up-front costs
        tax_buy = purchase_tax(
            country_data.iso3,
            lending_rules,
            self.inputs,
            self.transfer_tax_given,
            price,
            price_level,
            age1,
        )
        closing = (
            price
            * (
                zero_if_missing(lending_rules.get("closing_pct"))
                if lending_rules
                else plan.closing_cost_pct
            )
            / 100
        )
        insurance_premium = 0.0
        if country_data.iso3 == "CAN" and loan > 0.8 * price:
            loan_to_value = loan / price
            insurance_premium = loan * (
                0.04 if loan_to_value > 0.9 else 0.031 if loan_to_value > 0.85 else 0.028
            )
        equity = price - loan + tax_buy + closing
        buffer = plan.emergency_fund_months * self.previous_recurring / 12
        liquid = self.cash + self.investments
        ok_loan = loan >= 0.5 * price * (1 - down_payment_min) or liquid >= price
        if ok_loan and liquid - equity >= buffer:
            self.owned = True
            y.one_off["house_purchase"] = equity
            y.one_off["moving"] = MOVING_PCT / 100 * price
            self.home_value = self.buy_price = price
            self.mortgage_balance = self.original_loan = loan + insurance_premium
            self.mortgage_rate = rate
            self.fixed_rate_years = term if fixed_all else self.fixation_years
            self.mortgage_years_left = term
            self.mortgage_age = 0
            self.mortgage_payment = (
                annual_payment(self.mortgage_balance, self.mortgage_rate, self.mortgage_years_left)
                if not self.swiss_style_mortgage
                else 0.0
            )
            self.events.append({"t": t, "age": age1, "event": "House purchase"})
            if t > self.planned_buy_t:
                self.warnings.append(
                    f"House purchase delayed from age {plan.buy_house_age} to {age1}: the "
                    f"binding limit was {binding} and/or savings for the "
                    f"{equity / price * 100:.0f}% up-front (down payment + taxes + fees)"
                )
            return
        # why not (kept from the last year anyone still earned: after retirement no
        # lender would lend, which would hide the reason)
        if household_gross > 0 or self.why_not_bought is None:
            self.why_not_bought = (
                f"up-front {equity / price_level:,.0f} {country_data.currency} in today's money "
                "(down payment, taxes, fees) > savings minus the buffer kept"
                if ok_loan
                else f"the {binding} limit allows a loan of only "
                f"{loan / price_level:,.0f} {country_data.currency} in today's money"
            )
        if t == self.n_years - 1:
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
        factors["budget:other_unrecorded"] = price_level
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
        if need > 0 and plan.budget_constraint:
            y.squeeze = cut_extras(spending, need, y.retired)
            if y.squeeze:
                totals()
        # beyond what a household can borrow unsecured (credit cards, overdrafts: a share
        # of a year's income), everything but housing, care, health and loans is cut
        limit = 0.0 if y.retired else BORROW_LIMIT * max(y.net, 0.0)
        available_now = available()
        if available_now < -limit and plan.budget_constraint:
            cut = cut_living_costs(spending, -limit - available_now)
            if cut:
                y.squeeze += cut
                totals()
        # old age with savings gone: owners borrow against the home (up to its equity);
        # beyond that the state's minimum income for older people (safety-net pension,
        # housing benefit) fills the gap - it is not run up as debt
        y.assistance = 0.0
        if y.retired:
            available_now = available()
            floor = -(self.home_value - self.mortgage_balance) * 0.8 if self.owned else 0.0
            if available_now < floor:
                y.assistance = floor - available_now
                y.saving += y.assistance
                y.net += y.assistance
        self.previous_recurring = y.recurring

    def _move_balances(self, y: _Year) -> None:
        """Interest and returns, then the saving: the emergency fund (cash) first; the
        rest split between bank deposits and investments as the country's households
        hold their savings."""
        plan = self.plan
        target = plan.emergency_fund_months * y.recurring / 12
        self.cash = self.grow_cash(self.cash)
        self.investments *= 1 + y.investment_return
        # employer pension contributions: a retirement account (net worth, not liquid)
        y.match = (
            zero_if_missing(self.household_rules.get("employer_match_pct")) / 100 * sum(y.gross)
        )
        self.retirement_account = self.retirement_account * (1 + y.investment_return) + y.match
        if (
            y.age1 >= self.retirement_age and self.retirement_account
        ):  # pension pots become spendable at retirement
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
            "net1": gross[0] - income_tax[0] - ssc[0] - pension_contributions[0],
            "net2": gross[1] - income_tax[1] - ssc[1] - pension_contributions[1],
            "net_income": y.net,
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
            "_pfac": self._price_factors(y),
            "_exp": {k: amount for k, amount in spending.items() if amount > 0},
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
