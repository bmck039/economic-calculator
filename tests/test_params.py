"""Curated parameters (econsim/params) and the modules that use them."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_engine import US, country, plan  # synthetic country & plan helpers

from econsim import params
from econsim.engine import simulate
from econsim.household import leave_schedule, mortgage_terms, pension_contribution
from econsim.model import Earner, Plan
from econsim.money import loan_for_payment
from econsim.tax import household_income_tax, uk_sdlt_first_time, us_resident_tax, youth_tax_factor

ALL = [
    "AUT",
    "BEL",
    "BGR",
    "HRV",
    "CYP",
    "CZE",
    "DNK",
    "EST",
    "FIN",
    "FRA",
    "DEU",
    "GRC",
    "HUN",
    "ISL",
    "IRL",
    "ITA",
    "LVA",
    "LTU",
    "LUX",
    "MLT",
    "NLD",
    "NOR",
    "POL",
    "PRT",
    "ROU",
    "SVK",
    "SVN",
    "ESP",
    "SWE",
    "CHE",
    "LIE",
    "GBR",
    "CAN",
    "USA",
]
DATA = (Path(__file__).resolve().parent.parent / "econ_data" / "earnings_profile.csv").exists()


def test_every_country_has_complete_curated_rows():
    for iso3 in ALL:
        assert params.housing_item(iso3, "rent_new_lease") is not None, iso3
        assert params.housing_item(iso3, "home_price") or params.housing_item(
            iso3, "home_price_m2"
        ), iso3
        lending_rules, household_rules = params.lending(iso3), params.household(iso3)
        for k in (
            "down_pct",
            "term",
            "transfer_pct",
            "closing_pct",
            "rate_longrun",
            "fixation_years",
            "property_tax_pct",
        ):
            assert lending_rules[k] == lending_rules[k], (iso3, k)
        for k in (
            "cars",
            "car_price",
            "car_insurance",
            "fuel_price",
            "km_year",
            "leave1_months",
            "school_age",
            "pension_nrr",
            "invest_tax_drag",
            "wedding_cost",
            "real_wage_growth",
            "transit_pass",
            "free_childcare_from",
        ):
            assert household_rules[k] == household_rules[k], (iso3, k)
    sources = params.household_sources()
    for k in params.household("DEU"):
        assert k in sources, f"{k} has no source in household_sources.csv"


def test_us_states_complete():
    states = params.us_states()
    assert len(states) == 52 and states.notna().all().all()
    t = params.us_state_tax()
    assert len(t) == 51 and set(t.index) == set(states.index) - {"US"}


def test_state_income_tax_examples():
    us_params = US
    texas = us_resident_tax(
        [60000, 55000], True, 0, 0, us_params, params.us_state_tax().loc["TX"].to_dict()
    )
    california = us_resident_tax(
        [60000, 55000], True, 0, 0, us_params, params.us_state_tax().loc["CA"].to_dict()
    )
    assert texas.state == 0 and 2500 < california.state < 3500
    assert texas.federal == pytest.approx(9440)  # (115000-32200) MFJ brackets
    assert california.state_payroll == pytest.approx(0.013 * 115000)  # CA SDI


def test_itemising_mortgage_interest_lowers_us_tax():
    state_rules = params.us_state_tax().loc["NJ"].to_dict()
    before = us_resident_tax([90000, 80000], True, 0, 0, US, state_rules)
    after = us_resident_tax(
        [90000, 80000], True, 0, 0, US, state_rules, mortgage_interest=25000, property_tax=9000
    )
    assert after.federal < before.federal


def test_past_us_tax_years_use_their_own_schedules():
    # 1987 (married): 11% to 3,000, 15% to 28,000, 28% to 45,000, 35% beyond; 2 x 1,900
    # exemptions; standard deduction 3,760 - 70,000 of wages leaves 62,440 taxable
    tax = us_resident_tax([70000, 0], True, 0, 0, US, None, year=1987, rules_of_the_year=True)
    expected = 0.11 * 3000 + 0.15 * 25000 + 0.28 * 17000 + 0.35 * 17440
    assert tax.federal == pytest.approx(expected, rel=1e-6)
    # 1980: the standard deduction is the schedule's 0% bracket, not taken twice
    no_eitc = replace(US, eitc_scale=0.0)
    for wages, due in ((5400, 0.0), (5500, 14.0)):  # 3,400 + 2 x 1,000 exemptions free
        tax = us_resident_tax(
            [wages, 0], True, 0, 0, no_eitc, None, year=1980, rules_of_the_year=True
        )
        assert tax.federal == pytest.approx(due, abs=1e-6)
    # far heavier than today's schedule in that year's money suggests
    then = us_resident_tax(
        [14000, 8000], True, 2, 2, US.indexed(0.25), None, year=1980, rules_of_the_year=True
    )
    today = us_resident_tax([14000, 8000], True, 2, 2, US.indexed(0.25), None, year=1980)
    assert then.federal > today.federal + 1000


def test_past_lending_follows_its_years():
    down_factor, term_factor, cap = params.lending_then("USA", 1963)
    assert down_factor > 1.2 and term_factor < 0.8 and cap != cap  # more down, shorter
    assert params.lending_then("USA", 2018)[:2] == (1.0, 1.0)  # the table's last year
    assert params.lending_then("USA", 2024)[:2] == (1.0, 1.0)  # after it: today's
    assert params.lending_then("ITA", 1991)[2] == 50  # credito fondiario before 1995
    assert params.lending_then("ITA", 1995)[2] != params.lending_then("ITA", 1995)[2]


def test_young_buyer_schemes_start_in_their_year():
    """Italy's under-36 guarantee (100% of the price) began in 2021: an Italian couple of
    30 buying in 2000 needed the general 20% down, one buying in 2022 nothing."""
    from types import SimpleNamespace

    rules = params.lending("ITA")
    inputs = {"down_payment_pct": {"value": 20.0}}

    def down_share(year: int, history_given: bool = True) -> float:
        history = (
            SimpleNamespace(year0=year, years=[year], mortgage_rate=[5.0])
            if history_given
            else None
        )
        terms = mortgage_terms(
            rules, inputs, plan(), "ITA", 30, 0, 0.03, 0.03, history, False, 2e5, 1.0
        )
        return terms[0]

    assert down_share(2022) == pytest.approx(0.0)
    assert down_share(2000) >= 0.2 - 1e-9
    assert down_share(2000, history_given=False) == pytest.approx(0.0)  # today's rules


def test_uk_stamp_duty_first_time_buyer():
    assert uk_sdlt_first_time(300_000) == 0
    assert uk_sdlt_first_time(400_000) == pytest.approx(5000)
    assert uk_sdlt_first_time(600_000) == pytest.approx(0.02 * 125_000 + 0.05 * 350_000)


def test_youth_exemptions():
    assert youth_tax_factor("POL", 24, 60_000, 90_000, 1) == 0.0
    assert youth_tax_factor("POL", 26, 60_000, 90_000, 3) == 1.0
    assert youth_tax_factor("HRV", 27, 20_000, 20_000, 4) == 0.5
    assert youth_tax_factor("PRT", 23, 20_000, 20_000, 0) == 0.0
    assert youth_tax_factor("DEU", 23, 20_000, 40_000, 0) == 1.0


def test_income_splitting_helps_unequal_couple_only():
    tax_points = country().tax_points
    equal = household_income_tax("DEU", [40000, 40000], True, 0, 40000, tax_points, 0.45)
    individual = household_income_tax("ITA", [40000, 40000], True, 0, 40000, tax_points, 0.45)
    assert sum(equal) == pytest.approx(sum(individual))
    unequal = household_income_tax("DEU", [80000, 0], True, 0, 40000, tax_points, 0.45)
    individual_unequal = household_income_tax("ITA", [80000, 0], True, 0, 40000, tax_points, 0.45)
    assert sum(unequal) < sum(individual_unequal)


def test_swiss_occupational_pension_by_age():
    rules = params.household("CHE")
    assert pension_contribution("CHE", 80000, 24, rules) == 0
    assert pension_contribution("CHE", 80000, 30, rules) == pytest.approx((80000 - 26460) * 0.035)
    assert pension_contribution("CHE", 80000, 50, rules) == pytest.approx((80000 - 26460) * 0.075)


def test_leave_schedule_primary_and_partner():
    rules = params.household("DEU")
    custom_plan = plan(child_ages=(30, None), primary_parent=1)
    schedule = leave_schedule(10, [2, None], rules, custom_plan)
    on1 = sum(x is not None for x in schedule[1])
    on0 = sum(x is not None for x in schedule[0])
    assert on1 == 12 and on0 == 2  # 2 + 10 months; father 2.5 -> 2


def test_parental_leave_cuts_income_in_birth_years():
    country_data = country(household_rules=params.household("DEU"))
    base = simulate(plan(), country_data).years
    with_child = simulate(plan(child_ages=(30, None)), country_data).years
    t = 30 - 28
    assert with_child["leave_months"].iloc[t] > 0 and with_child["leave_benefits"].iloc[t] > 0
    assert with_child["gross"].iloc[t] < base["gross"].iloc[t]


def test_lti_limit_binds_in_ireland_like_rules():
    lending_rules = params.lending("IRL")
    country_data = country(
        lending_rules=lending_rules, home_price=country().home_price.with_value(900_000.0)
    )
    result = simulate(
        plan(buy_house_age=30, starting_savings=400_000, horizon_age=45), country_data
    )
    purchases = [e for e in result.events if e["event"] == "House purchase"]
    # 4x gross (~2 x 30-40k) is far below 90% of 900k: needs a huge deposit -> later / never
    assert not purchases or purchases[0]["age"] > 30
    assert any("loan-to-income" in warning for warning in result.warnings)


def test_loan_for_payment_inverts_annual_payment():
    from econsim.money import annual_payment

    pay = annual_payment(300_000, 0.04, 25)
    assert loan_for_payment(pay, 0.04, 25) == pytest.approx(300_000)


@pytest.mark.skipif(not DATA, reason="run build_econ_dataset.py first")
def test_all_countries_and_some_states_simulate_sanely():
    from econsim.data import DataStore

    store = DataStore()
    us_values = store.us_params()
    for iso3, state_rules in [(iso3, None) for iso3, _ in store.countries()] + [
        ("USA", "CA"),
        ("USA", "TX"),
    ]:
        country_data = store.country(iso3, state_rules)
        custom_plan = Plan(
            country=iso3,
            earners=(Earner(23), Earner(24)),
            marriage_age=28,
            child_ages=(30, 33),
            buy_house_age=30,
            horizon_age=66,
            us_citizens=False,
            state=state_rules,
        )
        years = simulate(custom_plan, country_data, us_values).years
        assert years["net_income"].iloc[0] > 0, iso3
        ratio = years["expenses_recurring"].iloc[0] / years["net_income"].iloc[0]
        assert 0.4 < ratio < 1.3, (iso3, state_rules, ratio)  # spending vs income at 23
        assert years.filter(like="budget:vehicle").sum().sum() == 0, iso3  # car module replaces
        assert 0.4 <= years["budget_scale"].iloc[0] <= 2.0


@pytest.mark.skipif(not DATA, reason="run build_econ_dataset.py first")
def test_state_changes_prices_and_taxes():
    from econsim.data import DataStore

    store = DataStore()
    california, months = store.country("USA", "CA"), store.country("USA", "MS")
    assert california.home_price.value > 2 * months.home_price.value
    assert california.rent.value > months.rent.value
    assert (
        california.state_tax["brackets_mfj"]
        and store.country("USA", "TX").state_tax["brackets_mfj"] == ""
    )
