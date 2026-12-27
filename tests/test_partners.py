"""Couples parting: how often (econsim.partners) and what follows (econsim.engine)."""

from dataclasses import replace

import numpy as np
import pytest
from test_engine import country, plan

from econsim.engine import simulate, survivor_pension
from econsim.model import Earner
from econsim.partners import death_chance, divorce_chance, parting_drawn


def test_divorce_is_likelier_young_and_where_divorce_is_common():
    assert divorce_chance("USA", 1990, 30) > divorce_chance("USA", 1990, 60) > 0
    assert divorce_chance("USA", 2010, 40) > divorce_chance("ITA", 2010, 40) > 0
    assert divorce_chance("XXX", 2010, 40) == 0.0


def test_death_grows_with_age_and_men_die_sooner():
    assert death_chance("ITA", "male", 2000, 75) > death_chance("ITA", "male", 2000, 45) > 0
    assert death_chance("ITA", "male", 2000, 60) > death_chance("ITA", "female", 2000, 60)


def test_partings_drawn_at_about_the_rates():
    random = np.random.default_rng(0)
    partings = [parting_drawn(random, "USA", 1989, 35, 30) for _ in range(2000)]
    divorces = (
        sum(1 for parting in partings if parting is not None and parting.by == "divorce") / 2000
    )
    assert 0.2 < divorces < 0.5  # a third of US couples married by 35 divorce later


def test_survivor_pensions():
    assert survivor_pension("USA", 10.0, 30.0) == 30.0  # the larger of the two
    assert survivor_pension("ITA", 10.0, 30.0) == pytest.approx(28.0)  # + 60%


def wealth(years, age):
    row = years.set_index("age1").loc[age]
    return row["liquid"] + row["retirement_account"] + row["home_value"] - row["mortgage_balance"]


def test_a_divorce_splits_the_wealth_and_a_death_leaves_the_home():
    couple = plan(
        earners=(Earner(40), Earner(40)),
        marriage_age=30,
        horizon_age=50,
        own_home=True,
        home_value_now=250_000.0,
        mortgage_now=100_000.0,
        starting_savings=40_000.0,
    )
    testland = country()
    together = simulate(couple, testland, None).years
    divorced = simulate(
        replace(couple, partner_leaves_age=45, partner_leaves_by="divorce"), testland, None
    ).years
    widowed = simulate(replace(couple, partner_leaves_age=45), testland, None).years
    after = divorced.set_index("age1").loc[45]
    assert not after["married"] and not after["owned"]
    assert divorced.set_index("age1").loc[44]["married"]
    # the year before the divorce: the same; just after, about half (less selling costs)
    assert wealth(divorced, 44) == pytest.approx(wealth(together, 44))
    assert 0.3 < wealth(divorced, 45) / wealth(together, 45) < 0.55
    assert widowed.set_index("age1").loc[46]["owned"]
    assert widowed.set_index("age1").loc[46]["gross2"] == 0.0


def test_keeping_the_home_borrows_what_savings_cannot_pay():
    """The partner who keeps the home pays the other's half of the equity from savings,
    and borrows the rest on the home: savings are not run down by the USD 150,000 owed
    (half the savings, 10,000, pays part; one income's first year may still dip)."""
    couple = plan(
        earners=(Earner(40), Earner(40)),
        marriage_age=30,
        horizon_age=50,
        own_home=True,
        home_value_now=400_000.0,
        mortgage_now=100_000.0,
        starting_savings=20_000.0,
        partner_leaves_age=45,
        partner_leaves_by="divorce",
        divorce_keeps_home=True,
    )
    years = simulate(couple, country(), None).years.set_index("age1")
    assert years.loc[45, "owned"]
    assert years.loc[45, "mortgage_balance"] > years.loc[44, "mortgage_balance"] + 50_000
    assert years.loc[45, "liquid"] > -60_000.0
