"""Engine tests on a synthetic country (no downloaded data needed)."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from econsim.assumptions import RENT_CHILD_FACTOR, TENURE_DISCOUNT
from econsim.data import DataStore
from econsim.engine import simulate, to_display
from econsim.model import CountryData, Earner, JobLoss, Plan, Sourced, TaxPoint
from econsim.money import replacement_rate_in_month, value_at_age
from econsim.tax import USParams, bracket_tax, local_rates, parse_brackets, us_expat_tax

US = USParams(
    brackets_mfj=parse_brackets("10:0;12:24800;22:100800;24:211400;32:403550;35:512450;37:768700"),
    brackets_single=parse_brackets(
        "10:0;12:12400;22:50400;24:105700;32:201775;35:256225;37:640600"
    ),
    standard_deduction_mfj=32200,
    standard_deduction_single=16100,
    ctc=2200,
    ctc_refundable=1700,
    feie=132900,
    housing_base=21264,
    housing_limit=39870,
    fica_rate=0.0765,
    social_security_wage_base=184500,
)


def sourced(value, unit="", year=2026):
    return Sourced(value, unit, "test", year)


def country(**options) -> CountryData:
    base = dict(
        iso3="TST",
        name="Testland",
        currency="EUR",
        data_year=2026,
        earnings={
            "median": [(25, 30000.0), (35, 40000.0), (45, 45000.0), (55, 45000.0)],
            "p25": [(25, 24000.0), (55, 34000.0)],
            "p75": [(25, 38000.0), (55, 60000.0)],
        },
        earnings_source=sourced(float("nan")),
        tax_points=[
            TaxPoint(0.5, 0.05, 0.15),
            TaxPoint(1.0, 0.15, 0.15),
            TaxPoint(1.67, 0.25, 0.12),
        ],
        average_wage=sourced(40000.0),
        marginal_rate_top=0.45,
        tax_source=sourced(float("nan")),
        child_benefit_per_child=sourced(2000.0),
        budget={"groceries": sourced(600.0), "other": sourced(1400.0)},
        rent=sourced(1000.0),
        rent_factor_per_child=[1.1, 1.2],
        rent_factor_source=sourced(1.1),
        home_price=sourced(300000.0),
        down_payment_pct=sourced(20.0),
        transfer_tax_pct=sourced(3.0),
        mortgage_rate=sourced(4.0),
        wedding_cost=sourced(15000.0),
        child_extra_spending=sourced(400.0),
        childcare_per_child=sourced(6000.0),
        emergency_expense_size=sourced(1000.0),
        nrr={2: sourced(80.0), 6: sourced(70.0), 12: sourced(60.0), 24: sourced(50.0)},
        unemployment_rate=sourced(6.0),
        past_inflation=sourced(2.5),
        past_real_wage_growth=sourced(0.8),
        lcu_per_usd=sourced(0.9),
        lcu_per_intl=sourced(0.7),
        totalization=True,
    )
    base.update(options)
    return CountryData(**base)


def plan(**options) -> Plan:
    base = dict(
        country="TST",
        earners=(Earner(28), Earner(27)),
        horizon_age=60,
        marriage_age=None,
        child_ages=(None, None),
        buy_house_age=None,
        inflation=2.0,
        real_wage_growth=1.0,
        return_nominal=5.0,
        us_citizens=False,
        # mechanism tests: spending follows the budget (the life-cycle plan: own tests)
        consumption="budget",
        housing_elasticity=0.0,
        car_elasticity=0.0,
        budget_elasticity=0.8,
    )
    base.update(options)
    return Plan(**base)


# ------------------------------------------------------------------ tax
def test_bracket_tax_mfj_2026():
    # 24,800 x 10% + (50,000 - 24,800) x 12%
    assert bracket_tax(50000, US.brackets_mfj) == pytest.approx(2480 + 25200 * 0.12)
    assert bracket_tax(0, US.brackets_mfj) == 0


def test_local_rates_interpolate_and_extrapolate():
    points = country().tax_points
    it, ssc = local_rates(40000, 40000, points, 0.45)
    assert it == pytest.approx(6000) and ssc == pytest.approx(6000)
    it2, _ = local_rates(48000, 40000, points, 0.45)  # 1.2 AW: between 1.0 and 1.67
    assert 0.15 < it2 / 48000 < 0.25
    it3, ssc3 = local_rates(100000, 40000, points, 0.45)  # above the top point
    top_gross = 1.67 * 40000
    assert it3 + ssc3 == pytest.approx(top_gross * 0.37 + 0.45 * (100000 - top_gross))


def test_feie_wipes_out_us_tax_for_median_earners():
    result = us_expat_tax([60000, 50000], [9000, 7000], True, 0, 0, US)
    assert result.residual == pytest.approx(0) and result.method == "FEIE+FTC"


def test_low_tax_country_leaves_residual_us_tax_above_feie():
    # 200k each, almost no local tax -> income above the FEIE is taxed at stacked rates
    result = us_expat_tax([200000, 200000], [1000, 1000], True, 0, 0, US)
    assert result.residual > 20000


def test_high_tax_country_ftc_covers_everything():
    result = us_expat_tax([200000, 200000], [80000, 80000], True, 0, 0, US)
    assert result.residual <= 0


def test_ftc_route_can_refund_child_credit():
    # a high-tax country: FTC route gives refundable CTC -> negative residual chosen
    result = us_expat_tax([40000, 0], [10000, 0], True, 2, 0, US)
    assert result.method == "FTC" and result.residual < 0


# ------------------------------------------------------------------ engine
def test_profile_interpolation_flat_outside():
    points = [(25, 10.0), (35, 20.0)]
    assert value_at_age(points, 30) == 15 and value_at_age(points, 20) == 10
    assert value_at_age(points, 60) == 20


def test_nrr_buckets():
    nrr = {2: 80, 6: 70, 12: 60, 24: 50}
    assert replacement_rate_in_month(nrr, 1) == 0.8 and replacement_rate_in_month(nrr, 3) == 0.7
    assert replacement_rate_in_month(nrr, 13) == 0.5 and replacement_rate_in_month(nrr, 40) == 0.5


def test_baseline_accounting_identity():
    result = simulate(plan(), country())
    years = result.years
    assert len(years) == 60 - 28 + 1
    assert (years["saving"] - (years["net_income"] - years["expenses_total"])).abs().max() < 1e-6
    # net worth = liquid when renting
    assert (years["net_worth"] - years["liquid"]).abs().max() < 1e-6
    assert years["liquid"].iloc[-1] > 0


def test_real_display_removes_inflation():
    result = simulate(plan(real_wage_growth=0.0), country())
    real = to_display(result, country(), real=True)
    # with zero real growth, a new lease costs the same in real terms every year
    assert real["rent_market"].iloc[0] == pytest.approx(real["rent_market"].iloc[10])
    nominal = to_display(result, country(), real=False)
    assert nominal["rent_market"].iloc[10] == pytest.approx(
        nominal["rent_market"].iloc[0] * 1.02**10
    )
    assert nominal["rent"].iloc[10] / real["rent"].iloc[10] == pytest.approx(1.02**10)


def test_currency_conversion():
    country_data = country()
    result = simulate(plan(), country_data)
    usd = to_display(result, country_data, real=False, currency="USD")
    assert usd["gross"].iloc[0] == pytest.approx(result.years["gross"].iloc[0] / 0.9)


def test_children_add_costs_and_benefits():
    base = simulate(plan(), country()).years
    kids = simulate(plan(child_ages=(30, 32)), country()).years
    t = 35 - 28  # both kids born
    assert kids["children"].iloc[t] > 0 and kids["childcare"].iloc[t] > 0
    assert kids["child_benefits"].iloc[t] > 0
    assert kids["liquid"].iloc[-1] < base["liquid"].iloc[-1]
    # childcare stops after age 5 of the youngest child
    assert kids["childcare"].iloc[32 + 6 - 28] == 0


def test_wedding_is_one_off():
    result = simulate(plan(marriage_age=30), country())
    years = result.years
    # prices x living standards (real wage growth 1%): weddings get richer too
    assert years["oneoff:wedding"].iloc[2] == pytest.approx(15000 * 1.02**2 * 1.01**2)
    assert years["oneoff:wedding"].drop(index=2).sum() == 0
    assert any(e["event"] == "Marriage" for e in result.events)


def test_house_purchase_and_mortgage_amortisation():
    result = simulate(
        plan(buy_house_age=33, starting_savings=150000, home_real_appreciation=0.5), country()
    )
    years = result.years
    t = 33 - 28
    assert years["owned"].iloc[t] and not years["owned"].iloc[t - 1]
    assert years["rent"].iloc[t] == 0
    assert years["mortgage_balance"].iloc[t] < 300000 * 1.02**t * 1.005**t * 0.8
    # 25-year mortgage is paid off by the end of term
    assert years["mortgage_balance"].iloc[t + 25] == pytest.approx(0, abs=1)
    assert years["home_equity"].iloc[-1] > 0


def test_house_purchase_delayed_when_unaffordable():
    result = simulate(plan(buy_house_age=29, starting_savings=0), country())
    purchases = [e for e in result.events if e["event"] == "House purchase"]
    assert not purchases or purchases[0]["age"] > 29
    assert any("delayed" in warning or "never" in warning for warning in result.warnings)


def test_job_loss_reduces_income_by_nrr():
    base = simulate(plan(), country()).years
    job_loss_years = simulate(plan(job_loss=JobLoss(earner=0, age=35, months=6)), country()).years
    t = 35 - 28
    lost = base["net_income"].iloc[t] - job_loss_years["net_income"].iloc[t]
    normal_month = base["net_income"].iloc[t] / 12
    # months 1-2 at 80%, 3-6 at 70% -> lose 2*0.2 + 4*0.3 = 1.6 months of net income
    assert lost == pytest.approx(1.6 * normal_month, rel=0.02)
    assert job_loss_years["unemployment_months"].iloc[t] == 6


def test_us_layer_only_abroad_and_zero_for_median_couple():
    country_data = country()
    result = simulate(plan(us_citizens=True), country_data, US)
    assert result.years["us_tax"].abs().max() < 1  # FEIE covers median earnings
    result_us = simulate(plan(us_citizens=True), replace(country_data, iso3="USA"), US)
    assert (result_us.years["us_tax"] == 0).all()


def test_percentile_ordering():
    lower = simulate(plan(earners=(Earner(28, "p25"), Earner(27, "p25"))), country()).years
    higher = simulate(plan(earners=(Earner(28, "p75"), Earner(27, "p75"))), country()).years
    assert higher["gross"].iloc[0] > lower["gross"].iloc[0]
    assert higher["liquid"].iloc[-1] > lower["liquid"].iloc[-1]


def test_retirement_stops_earnings():
    years = simulate(plan(horizon_age=70, retirement_age=65), country()).years
    assert years.loc[years["age1"] >= 65, "gross1"].sum() == 0
    assert not math.isnan(years["net_worth"].iloc[-1])


def test_high_tax_country_child_credit_becomes_refund():
    # FTC wipes out US tax first, so the child credit is unused and refundable (ACTC)
    result = us_expat_tax([90000, 60000], [25000, 15000], True, 2, 0, US)
    assert result.method == "FTC" and result.residual == pytest.approx(-2 * 1700)


def test_feie_route_gets_no_refundable_child_credit():
    result = us_expat_tax([50000, 0], [0, 0], True, 1, 0, US)
    assert result.feie_residual >= 0


def test_payment_to_income_cap_blocks_unaffordable_house():
    country_data = country(home_price=sourced(30_000_000.0))
    result = simulate(plan(buy_house_age=30, starting_savings=2_000_000), country_data)
    assert not result.years["owned"].any()
    assert any("payment" in warning for warning in result.warnings)


def test_protect_savings_cuts_extras_before_using_savings():
    """A job loss: households that protect their savings cut optional spending in that
    year; the default keeps spending and draws on savings (it only cuts once they run
    out)."""
    base = dict(job_loss=JobLoss(earner=0, age=33, months=12), starting_savings=60000.0)
    country_data = country(
        budget={
            "groceries": sourced(600.0),
            "recreation": sourced(500.0),
            "restaurants_hotels": sourced(400.0),
            "other": sourced(900.0),
        }
    )
    before = simulate(plan(**base), country_data).years.set_index("age1")
    after = simulate(plan(protect_savings=True, **base), country_data).years.set_index("age1")
    assert before.loc[33, "spending_squeeze"] == 0
    assert after.loc[33, "spending_squeeze"] > 0
    assert after.loc[33, "liquid"] > before.loc[33, "liquid"]
    # no difference in years when income covers the bills
    assert before.loc[30, "expenses_recurring"] == pytest.approx(
        after.loc[30, "expenses_recurring"]
    )


def test_budget_constraint_off_shows_planned_spending():
    """Without the cuts, a household that overspends its budget runs into debt rather
    than having its spending cut."""
    with_it = simulate(plan(budget_scale=1.8), country()).years
    off = simulate(plan(budget_scale=1.8, budget_constraint=False), country()).years
    assert with_it["spending_squeeze"].sum() > 0
    assert off["spending_squeeze"].sum() == 0
    assert off["liquid"].min() < with_it["liquid"].min()


# ------------------------------------------------------------------ renting
def test_rent_stays_unless_the_household_moves():
    from econsim.assumptions import RENTER_MOVES, TENURE_DISCOUNT

    years = simulate(plan(real_wage_growth=0.0, rent=1200.0), country()).years
    assert years["rent"].iloc[0] == pytest.approx(1200 * 12)  # your rent is your rent now
    move_share = next(
        rate for age_limit, rate in RENTER_MOVES if 29 < age_limit
    )  # partner 1 is 29 in year 1
    growth = years["price_factor"].iloc[1] / years["price_factor"].iloc[0]  # market rents: prices
    stay = 1200 * 12 * growth * (1 - TENURE_DISCOUNT)
    new = 1200 * 12 * growth  # a new lease: the market (default rents are new leases)
    assert years["rent_market"].iloc[1] == pytest.approx(new)
    assert years["rent"].iloc[1] == pytest.approx((1 - move_share) * stay + move_share * new)
    # no jumps: never more than a new lease, and rising slowly toward it
    result = years["rent"] / years["price_factor"]
    assert (result.diff().dropna() < 0.02 * 1200 * 12).all()
    assert (years["rent"] <= years["rent_market"] + 1e-6).all()


def test_rent_follows_income_with_the_measured_elasticity():
    from econsim.assumptions import RENT_ELASTICITY

    country_data = country(survey_income=sourced(40000.0))  # the survey couple's income
    lower = simulate(plan(housing_elasticity=None), country_data).years
    higher = simulate(
        plan(
            housing_elasticity=None, earners=(Earner(28, pay_now=6000), Earner(27, pay_now=6000))
        ),
        country_data,
    ).years
    income_ratio = higher["net_income"].iloc[0] / lower["net_income"].iloc[0]
    assert income_ratio > 1.3
    ratio = higher["rent"].iloc[0] / lower["rent"].iloc[0]
    assert ratio == pytest.approx(income_ratio**RENT_ELASTICITY, rel=0.15)  # not inc^0.75


def test_children_raise_the_rent_gradually():
    country_data = country()
    years = simulate(plan(child_ages=(32, None), rent=1000.0), country_data).years
    result = years["rent"] / years["price_factor"]
    t = 4  # partner 1 is 32
    market = years["rent_market"]
    jump = (market.iloc[t] / market.iloc[t - 1]) / (
        market.iloc[t - 1] / market.iloc[t - 2]
    )  # vs the trend
    assert jump == pytest.approx(country_data.rent_factor_per_child[0])
    assert result.iloc[t] / result.iloc[t - 1] < 1.04  # only the households that move pay more


def test_unaffordable_rent_means_moving_somewhere_cheaper():
    from econsim.assumptions import RENT_BURDEN_MAX, TENURE_DISCOUNT

    # a high rent; at retirement income falls and a cheaper place is found
    country_data = country(survey_income=sourced(40000.0))
    custom_plan = plan(
        earners=(Earner(60), Earner(60)),
        horizon_age=70,
        retirement_age=65,
        housing_elasticity=0.4,
        rent=3000.0,
    )
    years = simulate(custom_plan, country_data).years
    moved = 0
    for t in range(1, len(years)):
        growth = years["rent_market"].iloc[t] / years["rent_market"].iloc[t - 1]
        stay = years["rent"].iloc[t - 1] * (
            years["price_factor"].iloc[t] / years["price_factor"].iloc[t - 1]
        )
        stay *= 1.01 * (1 - TENURE_DISCOUNT)  # market rents: prices x real wages (1%)
        cheaper = years["rent_market"].iloc[t] < stay
        if cheaper and stay > RENT_BURDEN_MAX * years["net_income"].iloc[t] and growth < 1:
            assert years["rent"].iloc[t] == pytest.approx(years["rent_market"].iloc[t], rel=1e-3)
            moved += 1
    assert moved


def test_country_data_carries_its_renting_rules():
    from econsim import params

    store = DataStore()
    if store.earnings_profiles.empty:
        pytest.skip("needs the built data")
    germany, country_data = params.renting("DEU"), store.country("DEU")
    assert country_data.tenure_discount == pytest.approx(germany.tenure_discount.value)
    assert country_data.rent_factor_per_child == pytest.approx(list(germany.child_factors.value))


def test_renting_differs_by_country():
    from econsim import params

    germany, us_values = params.renting("DEU"), params.renting("USA")
    assert germany is not None and us_values is not None
    assert us_values.elasticity.value == pytest.approx(0.4) and us_values.mover_scale == 1.0
    assert us_values.tenure_discount.value == pytest.approx(TENURE_DISCOUNT)
    assert us_values.child_factors.value == pytest.approx(RENT_CHILD_FACTOR)
    # measured, not the US
    assert 0.1 < germany.elasticity.value < 0.8 and 0.05 < germany.mover_scale < 2.0
    assert 0.002 < germany.tenure_discount.value < TENURE_DISCOUNT
    for iso3 in ("FRA", "GBR", "SWE", "CAN", "LIE", "ROU"):
        rules = params.renting(iso3)
        assert rules is not None and 0.0 < rules.tenure_discount.value < 0.03, iso3
        one_child, two_children = rules.child_factors.value
        assert 1.0 <= one_child <= two_children < 1.5, iso3  # market tenants need more room
    # fewer moves: the rent stays closer to what you pay now
    country_data = country()
    slow = simulate(plan(rent=1000.0), replace(country_data, renter_moves=0.2)).years
    fast = simulate(plan(rent=1000.0), replace(country_data, renter_moves=1.0)).years
    gap = lambda years: (years["rent_market"] - years["rent"]).iloc[5]  # noqa: E731
    assert gap(slow) != gap(fast)


def test_what_owning_is_worth_makes_a_renter_buy():
    """Where renting is cheap, a household that values only the money rents for good; one
    that values owning for itself (Plan.owning_value, a share of the rent) buys, and no
    later the more it values it."""

    def bought_at(owning_value):
        result = simulate(
            plan(
                home_buying="when_it_pays",
                consumption="life_cycle",
                owning_value=owning_value,
                horizon_age=80,
            ),
            country(rent=sourced(700.0)),
            None,
        )
        bought = [event["age"] for event in result.events if event["event"] == "House purchase"]
        return bought[0] if bought else None

    assert bought_at(0.0) is None
    ages = [bought_at(value) for value in (0.25, 0.5, 1.0)]
    assert None not in ages and ages == sorted(ages, reverse=True)


def test_a_household_that_sold_plans_as_a_renter():
    """One that owned from the start and sold weighs buying again as the renter it now is,
    its home's equity in its savings (not as the owner it started as, whose outlook never
    buys)."""
    from econsim.engine import _Simulation

    owner = plan(
        own_home=True,
        home_value_now=200000.0,
        mortgage_now=50000.0,
        starting_savings=10000.0,
        home_buying="when_it_pays",
    )
    simulation = _Simulation(owner, country(), None, None)
    assert simulation._as_it_stands(owner) is owner  # still owning
    simulation.owned = False
    renter = simulation._as_it_stands(owner)
    assert renter.own_home is False and renter.home_value_now is None
    assert renter.starting_savings == pytest.approx(10000.0 + 150000.0)


def test_a_buyer_wants_room_for_the_children_it_expects():
    """The home a buyer wants is bigger for the children it expects at home in the years
    it expects to stay (owners do not move as the family grows), by the owners' measured
    factor, and so is the rent of that home it is weighed against."""
    from econsim.assumptions import OWNER_CHILD_FACTOR_ELSEWHERE

    def first_year(child_ages):
        return simulate(plan(child_ages=child_ages), country(), None).years.iloc[0]

    with_two, without = first_year((30, 32)), first_year((None, None))
    assert with_two["home_wanted"] / without["home_wanted"] == pytest.approx(
        OWNER_CHILD_FACTOR_ELSEWHERE[1]
    )
    assert with_two["rent_same_home"] / without["rent_same_home"] == pytest.approx(
        OWNER_CHILD_FACTOR_ELSEWHERE[1]
    )
    one = first_year((30, None))
    assert one["home_wanted"] / without["home_wanted"] == pytest.approx(
        OWNER_CHILD_FACTOR_ELSEWHERE[0]
    )


def test_owning_is_worth_more_to_a_family():
    """What owning is worth while children live at home (Plan.owning_value_children)
    makes a family buy where renting is cheap; a couple without children does not."""

    def bought(child_ages):
        result = simulate(
            plan(
                home_buying="when_it_pays",
                consumption="life_cycle",
                owning_value=0.0,
                owning_value_children=0.5,
                child_ages=child_ages,
                horizon_age=80,
            ),
            country(rent=sourced(700.0)),
            None,
        )
        return any(event["event"] == "House purchase" for event in result.events)

    assert bought((30, 32)) and not bought((None, None))


def test_a_buyer_has_saved_what_buying_costs_up_front():
    """Buyers pay the down payment, taxes, fees and removal from savings made before the
    year they buy (the plan saves for them by then), not from that year's pay."""
    result = simulate(
        plan(
            home_buying="when_it_pays",
            consumption="life_cycle",
            owning_value=0.5,
            horizon_age=80,
        ),
        country(),
        None,
    )
    bought = [event["t"] for event in result.events if event["event"] == "House purchase"]
    assert bought and bought[0] > 0
    years, t = result.years, bought[0]
    up_front = years.loc[t, "oneoff:house_purchase"] + years.loc[t, "oneoff:moving"]
    assert up_front > 0 and years.loc[t - 1, "liquid"] >= up_front


def test_the_outlook_settles_for_a_cheaper_home_as_buyers_do():
    """Where the lenders' limits do not stretch to the planned home, the plan expects to buy
    the cheaper home a buyer would settle for (STARTER_HOME_STEPS), not to rent for good."""

    from econsim.engine import _Simulation

    def outlook(payment_cap):
        return _Simulation(
            plan(
                home_buying="when_it_pays",
                consumption="life_cycle",
                owning_value=0.5,
                max_payment_to_income=payment_cap,
            ),
            country(),
            None,
            None,
        )

    roomy, tight = outlook(40.0), outlook(12.0)
    assert roomy.expected_bought_t is not None and roomy.expected_settled == 1.0
    assert tight.expected_bought_t is not None and tight.expected_settled < 1.0


def test_family_help_with_the_first_home():
    """Family paying part of the first home's up-front costs (Plan.down_payment_help)
    lowers what the household pays and lets it buy no later."""

    def first_purchase(help_share):
        result = simulate(
            plan(
                home_buying="when_it_pays",
                consumption="life_cycle",
                owning_value=0.5,
                horizon_age=80,
                down_payment_help=help_share,
            ),
            country(),
            None,
        )
        events = [event for event in result.events if event["event"] == "House purchase"]
        helped = [event for event in result.events if "Family help" in event["event"]]
        t = events[0]["t"]
        return events[0]["age"], result.years.loc[t, "oneoff:house_purchase"], len(helped)

    age_alone, paid_alone, helped_alone = first_purchase(0.0)
    age_helped, paid_helped, helped = first_purchase(0.5)
    assert helped_alone == 0 and helped == 1
    assert age_helped <= age_alone and paid_helped < 0.75 * paid_alone


def test_help_is_drawn_at_its_chance():
    import numpy as np

    from econsim.assumptions import DOWN_PAYMENT_HELP_CHANCE, DOWN_PAYMENT_HELP_SHARE
    from econsim.inheritance import down_payment_help_drawn

    random = np.random.default_rng(0)
    shares = np.array([down_payment_help_drawn(random, 1.0) for _ in range(4000)])
    assert set(np.unique(shares)) == {0.0, DOWN_PAYMENT_HELP_SHARE}
    assert abs((shares > 0).mean() - DOWN_PAYMENT_HELP_CHANCE) < 0.02
    assert down_payment_help_drawn(np.random.default_rng(1), 5.0) in (0.0, 1.0)  # at most all


def test_a_retired_renter_can_buy_from_its_savings():
    """Buying is weighed at any age: a retired renter with the savings for it buys (in a
    year it moves), as older buyers do; without them it keeps renting."""

    def bought_at(savings):
        result = simulate(
            plan(
                earners=(Earner(66), Earner(66)),
                retirement_age=65,
                home_buying="when_it_pays",
                consumption="life_cycle",
                owning_value=0.5,
                horizon_age=85,
                starting_savings=savings,
                own_home=False,
            ),
            country(rent=sourced(1400.0)),
            None,
        )
        ages = [event["age"] for event in result.events if event["event"] == "House purchase"]
        return ages[0] if ages else None

    assert bought_at(50000.0) is None
    assert bought_at(400000.0) is not None and bought_at(400000.0) > 66


def test_a_few_columns_are_the_full_runs():
    from econsim.engine import simulate_columns

    store = DataStore()
    if store.earnings_profiles.empty:
        pytest.skip("needs the built data")
    plan = Plan(
        "ITA",
        (Earner(30), Earner(30)),
        consumption="life_cycle",
        home_buying="when_it_pays",
    )
    columns = ("year", "owned", "liquid", "home_value", "mortgage_balance")
    full = simulate(plan, store.country("ITA")).years
    some = simulate_columns(plan, store.country("ITA"), columns)
    assert list(some.columns) == list(columns)
    for column in columns:  # the same run, to the last bit
        assert (some[column].to_numpy() == full[column].to_numpy()).all(), column


def test_forecast_renters_weigh_buying_again_when_they_move(monkeypatch):
    """As in the backtests, a renter that planned no purchase weighs buying again in the
    years it moves, from where it then stands."""
    from econsim import engine

    store = DataStore()
    if store.earnings_profiles.empty:
        pytest.skip("needs the built data")
    weighed = []
    original = engine._Simulation._buying_weighed_again

    def weighing(self, t):
        weighed.append(t)
        return original(self, t)

    monkeypatch.setattr(engine._Simulation, "_buying_weighed_again", weighing)
    plan = Plan(  # a couple without a degree there plans no purchase at first
        "DEU",
        (Earner(25, education="high_school"), Earner(25, education="high_school")),
        consumption="life_cycle",
        home_buying="when_it_pays",
        child_ages=(None, None),
    )
    simulate(plan, store.country("DEU"))
    assert weighed


def test_a_partner_without_a_career_gets_the_us_spouses_pension():
    """Social Security pays a married partner at least half the other's benefit
    (assumptions.SPOUSE_PENSION_SHARE); where no such rule is listed, nothing."""
    from econsim import engine

    store = DataStore()
    if store.earnings_profiles.empty:
        pytest.skip("needs the built data")
    one_earner = Plan(
        "USA", (Earner(40), Earner(40, works=False)), horizon_age=75, marriage_age=40
    )
    with_rule = simulate(one_earner, store.country("USA"), store.us_params()).years
    pension = with_rule.set_index("age1").loc[70, "pension_income"]
    without = dict(engine.SPOUSE_PENSION_SHARE)
    try:
        engine.SPOUSE_PENSION_SHARE.clear()
        alone = simulate(one_earner, store.country("USA"), store.us_params()).years
    finally:
        engine.SPOUSE_PENSION_SHARE.update(without)
    assert pension == pytest.approx(1.5 * alone.set_index("age1").loc[70, "pension_income"])


def test_living_with_parents_saves_the_rent_until_moving_out():
    """A young adult at its parents' pays no rent; it moves out in the year its plan
    expects to live best with - at once if a home of its own is worth a lot more than what
    the rent would buy, never if it is worth nothing more - and then pays rent."""

    def run(independence_value):
        young = plan(
            earners=(Earner(23), Earner(23, works=False)),
            single=True,
            horizon_age=35,
            with_parents=True,
            consumption="life_cycle",
            independence_value=independence_value,
        )
        result = simulate(young, country(), None)
        return result.years.set_index("age1"), result.events

    eager, eager_events = run(0.6)
    assert not eager.loc[23, "at_parents"] and eager.loc[23, "rent"] > 0
    assert any(event["event"] == "Leaves home" for event in eager_events)
    content, _ = run(0.0)
    assert content["at_parents"].all() and "rent" not in content  # no rent paid


def test_a_home_lent_or_handed_down_by_family():
    """Lent a home by family, a household pays no rent until the loan ends (then it rents
    and may buy); handed a home, it owns it outright from that year and pays no rent."""

    def run(**options):
        household = plan(
            earners=(Earner(28), Earner(28)),
            horizon_age=45,
            consumption="life_cycle",
            home_buying="when_it_pays",
            own_home=False,
            **options,
        )
        result = simulate(household, country(), None)
        return result.years.set_index("age1"), [event["event"] for event in result.events]

    renting, _ = run()
    lent, _ = run(rent_free=True, rent_free_ends_age=33)
    assert (lent.loc[:32, "rent"] == 0).all() and lent.loc[:32, "rent_free"].all()
    assert lent.loc[33, "rent"] > 0 and not lent.loc[33, "rent_free"]
    assert renting.loc[28, "rent"] > 0
    handed, events = run(home_received_age=35)
    assert "Home from family" in events
    assert handed.loc[35:, "owned"].all() and (handed.loc[35:, "mortgage_balance"] == 0).all()
    assert not handed.loc[34, "owned"] and handed.loc[34, "rent"] > 0


def test_a_single_plans_for_the_partner_it_expects():
    """A single who expects a partner (Plan.partner_expected) plans for one at the age
    half its chance has come, and for the children it expects with them; it plans for
    its own share of the couple, so its savings need no jump when the partner comes. One
    expecting none plans as before."""
    from econsim.engine import partner_age_expected

    chances = ((30, 0.3), (35, 0.7), (40, 0.8))
    assert partner_age_expected(chances, 25, 25) == 33  # half of the chance: 0.5 at 32.5
    # at 36 it has seen 0.72 of the chance: half the rest (0.86) is beyond the 0.8 seen
    assert partner_age_expected(chances, 25, 36) is None
    assert partner_age_expected(((40, 0.3),), 25, 25) is None
    assert partner_age_expected((), 25, 25) is None

    def run(**options):
        household = plan(
            earners=(Earner(26), Earner(26, works=False)),
            horizon_age=45,
            single=True,
            child_ages=(None, None),
            consumption="life_cycle",
            home_buying="when_it_pays",
            own_home=False,
            **options,
        )
        return simulate(household, country(), None).years.set_index("age1")

    alone = run()
    expecting = run(partner_expected=chances, children_expected=(2, 5))
    assert (expecting["n_children"] == alone["n_children"]).all()  # none come
    assert not expecting["married"].any()
    assert not (expecting["liquid"] == alone["liquid"]).all()  # but it plans for them
    unchanged = run(partner_expected=((40, 0.3),))
    assert (unchanged["liquid"] == alone["liquid"]).all()
