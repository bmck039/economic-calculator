"""Property tests on the real data: every country must respond sensibly to inputs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from econsim.model import Earner, Plan

DATA = (Path(__file__).resolve().parent.parent / "econ_data" / "earnings_profile.csv").exists()
pytestmark = pytest.mark.skipif(not DATA, reason="run build_econ_dataset.py first")


@pytest.fixture(scope="module")
def store():
    from econsim.data import DataStore

    return DataStore()


def base(iso3, **options):
    plan_options = dict(
        country=iso3,
        earners=(Earner(23), Earner(24)),
        marriage_age=28,
        child_ages=(30, 33),
        buy_house_age=30,
        horizon_age=66,
        us_citizens=False,
    )
    plan_options.update(options)
    return Plan(**plan_options)


def run(store, plan, country_data=None):
    from econsim.engine import simulate

    return simulate(plan, country_data or store.country(plan.country), store.us_params())


def countries(store):
    return [iso3 for iso3, _ in store.countries()]


def test_no_missing_infinite_or_negative_costs(store):
    for iso3 in countries(store):
        y = run(store, base(iso3)).years
        count = y.select_dtypes("number")
        assert np.isfinite(count.to_numpy()).all(), iso3
        costs = [
            column
            for column in y
            if column.startswith("budget:")
            or column in ("rent", "childcare", "children", "health", "cars", "owner_costs")
        ]
        assert (y[costs] >= -1e-6).all().all(), (iso3, y[costs].min()[y[costs].min() < 0])
        assert (y["income_tax_local"] >= -1e-6).all() or iso3 == "USA", iso3
        assert (
            y["net_income"]
            <= y["gross"]
            + y["child_benefits"]
            + y["leave_benefits"]
            + y["pension_income"]
            + y["old_age_assistance"]
            + 1e-6
        ).all(), iso3


def test_more_rent_less_wealth_and_more_pay_more_wealth(store):
    for iso3 in countries(store):
        country_data = store.country(iso3)

        def net_worth_at_end(plan_now, country_now=country_data):
            """Net worth in the last working year, plus the old-age assistance needed
            later (two renters who both run out end at 0 whatever their rent)."""
            y = run(store, plan_now, country_now).years
            return (
                y.loc[~y["retired"].astype(bool), "net_worth"].iloc[-1]
                - y["old_age_assistance"].sum()
            )

        # couples without children, who save (with children many live pay cheque to pay
        # cheque, and then more rent means less spending, not less wealth); spending set
        # by the budget (in the life-cycle plan, rent that stays higher in retirement is
        # a reason to save MORE: below)
        custom_plan = base(
            iso3,
            buy_house_age=None,
            horizon_age=None,
            rent=country_data.rent.value,
            child_ages=(None, None),
            consumption="budget",
        )
        higher_rent = replace(custom_plan, rent=country_data.rent.value * 1.3)
        # a couple living pay cheque to pay cheque cuts other spending instead: no richer
        assert (
            net_worth_at_end(higher_rent)
            <= net_worth_at_end(custom_plan) + 0.01 * abs(net_worth_at_end(custom_plan)) + 1000
        ), iso3
        if "p75" in country_data.earnings:
            rich = replace(custom_plan, earners=(Earner(23, "p75"), Earner(24, "p75")))
            assert net_worth_at_end(rich) > net_worth_at_end(custom_plan), iso3
            # a couple that saves (modest lifestyle): strictly less
            saver = replace(rich, budget_scale=0.6)
            assert net_worth_at_end(
                replace(saver, rent=country_data.rent.value * 1.3)
            ) < net_worth_at_end(saver), iso3


def test_life_cycle_more_rent_less_spending_and_more_pay_more_wealth(store):
    """The life-cycle plan: a higher rent for life is paid for with less spending in
    every year; higher pay means more wealth."""
    for iso3 in ("DEU", "USA", "ITA", "POL"):
        country_data = store.country(iso3)
        custom_plan = base(
            iso3,
            buy_house_age=None,
            horizon_age=None,
            rent=country_data.rent.value,
            child_ages=(None, None),
        )
        higher_rent = replace(custom_plan, rent=country_data.rent.value * 1.3)
        now, then = run(store, custom_plan).years, run(store, higher_rent).years
        assert (then["consumption"] <= now["consumption"] + 1.0).all(), iso3
        if "p75" in country_data.earnings:
            rich = replace(custom_plan, earners=(Earner(23, "p75"), Earner(24, "p75")))
            working = ~now["retired"].astype(bool)
            assert (
                run(store, rich).years.loc[working, "net_worth"].iloc[-1]
                > now.loc[working, "net_worth"].iloc[-1]
            ), iso3


def test_purchase_event_matches_ownership(store):
    for iso3 in countries(store):
        result = run(store, base(iso3))
        y = result.years
        bought = [e for e in result.events if e["event"] == "House purchase"]
        assert bool(bought) == bool(y["owned"].any()), iso3
        if bought:
            first = int(y.loc[y["owned"], "age1"].iloc[0])
            assert first == bought[0]["age"], iso3
            assert (y.loc[y["owned"], "home_value"] > 0).all(), iso3


def test_saving_rate_does_not_trend_with_economic_growth_alone(store):
    """Spending set by the budget, a flat career and no life events: faster economy-wide
    wage growth must not raise the saving rate over time (spending norms rise with
    average incomes). Not the
    US: its brackets are indexed to prices, so real growth means bracket creep."""
    from econsim.engine import simulate

    for iso3 in ("DEU", "POL", "FRA"):
        country_data = store.country(iso3)
        custom_plan = base(
            iso3,
            earners=(Earner(30, career_growth=0), Earner(30, career_growth=0)),
            marriage_age=None,
            child_ages=(None, None),
            buy_house_age=None,
            horizon_age=60,
            unemployment_risk=False,
            consumption="budget",  # the life-cycle plan rightly borrows against growth
        )
        saving_change = {}
        for growth_pct in (0.0, 2.0):
            y = simulate(
                replace(
                    custom_plan, real_wage_growth=growth_pct, home_real_appreciation=growth_pct
                ),
                country_data,
                store.us_params(),
            ).years
            saving_change[growth_pct] = y["saving_rate"].iloc[-1] - y["saving_rate"].iloc[1]
        assert abs(saving_change[2.0] - saving_change[0.0]) < 0.03, (iso3, saving_change)


def test_pension_only_keeps_savings_and_households_hold_deposits(store):
    for iso3 in ("DEU", "USA", "POL"):
        country_data = store.country(iso3)
        # a couple with savings to spend down (modest lifestyle)
        custom_plan = base(
            iso3,
            horizon_age=None,
            earners=(Earner(23, "p75"), Earner(24, "p75")),
            budget_scale=0.6,
        )
        down, keep = (
            run(store, custom_plan, country_data),
            run(store, replace(custom_plan, spend_down=False), country_data),
        )
        old = down.years["retired"].astype(bool)
        assert keep.years["net_worth"].iloc[-1] > down.years["net_worth"].iloc[-1], iso3
        assert (
            keep.years.loc[old, "expenses_recurring"].sum()
            < down.years.loc[old, "expenses_recurring"].sum()
        ), iso3
        # households' own mix: some savings stay in the bank at (low) deposit rates
        inputs = down.inputs
        assert 5 < inputs["deposit_share"]["value"] < 95, iso3
        assert inputs["deposit_return"]["value"] < inputs["return_nominal"]["value"], iso3
        # (a couple with savings, without the wealth effect that spends them, and in
        # typical households' mix throughout - not moving toward the sector's)
        custom_plan = replace(
            custom_plan, wealth_mpc=0.0, starting_savings=200_000.0, portfolio_wealth_k=0.0
        )
        down = run(store, custom_plan, country_data)
        all_in = run(
            store,
            replace(
                custom_plan, deposit_share=0.0, equity_share=inputs["equity_share"]["value"] / 100
            ),
            country_data,
        )
        net_worth_at_retirement = lambda years: years.loc[
            ~years["retired"].astype(bool), "net_worth"
        ].iloc[-1]  # noqa
        assert net_worth_at_retirement(all_in.years) > net_worth_at_retirement(down.years), iso3


def test_a_single_person_earns_alone_and_is_a_household_of_one(store):
    custom_plan = base("DEU", buy_house_age=None, child_ages=(None, None))
    couple = run(store, custom_plan).years
    single = run(store, replace(custom_plan, single=True)).years
    assert (single["household_size"].iloc[:3] == 1.0).all()
    assert single["gross"].iloc[0] < 0.7 * couple["gross"].iloc[0]
    assert single["consumption"].iloc[0] < couple["consumption"].iloc[0]


def test_an_unforeseen_inheritance_is_kept_and_spent_over_time(store):
    custom_plan = base("DEU", buy_house_age=None, child_ages=(None, None), horizon_age=70)
    without = run(store, custom_plan).years.set_index("age1")
    with_it = run(
        store, replace(custom_plan, inheritances_received=((40, 100_000.0),))
    ).years.set_index("age1")
    assert with_it.loc[:39, "net_worth"].equals(without.loc[:39, "net_worth"])
    assert with_it.loc[40, "net_worth"] > without.loc[40, "net_worth"] + 80_000
    # spent over time: more spending in every later year, at most a third in one year
    # (windfalls: 20-50% within the year, Fagereng, Holm & Natvik 2021)
    later = with_it.loc[41:60, "consumption"] - without.loc[41:60, "consumption"]
    assert (later > 0).all() and later.max() < 100_000 / 3
