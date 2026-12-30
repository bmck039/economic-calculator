"""Couples parting: how often (econsim.partners) and what follows (econsim.engine)."""

from dataclasses import replace

import numpy as np
import pytest
from test_engine import country, plan

from econsim.engine import simulate, survivor_pension
from econsim.model import Earner
from econsim.partners import death_chance, divorce_chance, divorce_factor, parting_drawn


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


def test_couples_spread_over_the_chances_part_as_often_as_drawn():
    """Given evenly spread quantiles, as many couples part each way as the yearly draws make
    part on average - with no luck in it - and half of those divorcing keep the home."""
    count, years = 4000, 20
    random = np.random.default_rng(2)
    drawn = [parting_drawn(random, "ITA", 1995, 40, years) for _ in range(count)]
    spread = [
        parting_drawn(random, "ITA", 1995, 40, years, quantile=(rank + 0.5) / count)
        for rank in range(count)
    ]

    def shares(partings):
        return {
            by: sum(parting is not None and parting.by == by for parting in partings) / count
            for by in ("death", "divorce")
        }

    for by, share in shares(spread).items():
        assert share == pytest.approx(shares(drawn)[by], abs=0.015)
    divorces = [parting for parting in spread if parting is not None and parting.by == "divorce"]
    assert np.mean([parting.keeps_home for parting in divorces]) == pytest.approx(0.5, abs=0.03)
    early = sum(parting is not None and parting.age < 50 for parting in spread) / count
    assert early == pytest.approx(
        sum(parting is not None and parting.age < 50 for parting in drawn) / count, abs=0.015
    )
    assert parting_drawn(random, "ITA", 1995, 40, years, quantile=0.999) is None


def test_divorce_follows_education_as_measured():
    """US couples with a degree part less often, and more so for later cohorts; in Italy
    those with more schooling once parted more, and less now; the national rate stays
    (the factors average out over the married of a cohort)."""
    assert (
        divorce_factor("USA", "bachelor", 1980)
        < 0.6
        < 1.4
        < divorce_factor("USA", "below_upper_secondary", 1980)
    )
    assert divorce_factor("USA", "bachelor", 1950) > divorce_factor("USA", "bachelor", 1980)
    assert divorce_factor("ITA", "bachelor", 1948) > 1.5
    assert divorce_factor("ITA", "bachelor", 1980) < 1.0
    assert divorce_factor("XXX", "bachelor", 1980) == divorce_factor("USA", None, 1980) == 1.0
    random = np.random.default_rng(1)
    partings = [
        parting_drawn(random, "USA", 2005, 30, 30, education) for education in
        ("below_upper_secondary", "bachelor") for _ in range(1500)
    ]  # fmt: skip
    divorced = [parting is not None and parting.by == "divorce" for parting in partings]
    assert np.mean(divorced[:1500]) > 1.3 * np.mean(divorced[1500:])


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


def test_death_follows_education_as_life_expectancy_does():
    """The life tables scaled by education (econsim.params/mortality_education.csv): a
    graduate's yearly chance of dying is lower than a non-graduate's, more so recently
    (the US gap widened, Case & Deaton 2023), and an unknown education keeps the table."""
    from econsim.partners import mortality_factor

    assert death_chance("USA", "male", 2015, 60, "bachelor") < death_chance(
        "USA", "male", 2015, 60, "high_school"
    )
    graduate_then = mortality_factor("USA", "male", "bachelor", 1992)
    graduate_now = mortality_factor("USA", "male", "bachelor", 2019)
    without_degree = mortality_factor("USA", "male", "high_school", 2019)
    assert graduate_now < graduate_then < 1.0 < without_degree
    assert death_chance("USA", "male", 2015, 60, None) == death_chance("USA", "male", 2015, 60)
    assert mortality_factor("XXX", "male", "bachelor", 2015) == 1.0


def test_a_partner_moving_in_makes_a_couple_with_twice_what_it_had():
    """A single whose partner moves in (backtests draw it) lives alone until then; from
    that year it is a married couple of two earners, with what the household had twice
    (two like singles: their savings together), and later births are the couple's."""
    single = plan(
        earners=(Earner(28), Earner(28)),
        single=True,
        horizon_age=40,
        starting_savings=10_000.0,
    )
    testland = country()
    alone = simulate(single, testland, None)
    joined = simulate(
        replace(single, single=False, partner_joins_age=32, marriage_age=32), testland, None
    )
    before, after = alone.years.set_index("age1"), joined.years.set_index("age1")
    assert after.loc[31, "liquid"] == pytest.approx(before.loc[31, "liquid"])
    assert not after.loc[31, "married"] and after.loc[31, "gross2"] == 0.0
    assert after.loc[32, "married"] and after.loc[32, "gross2"] > 0.0
    assert any(event["event"] == "Partner moves in" for event in joined.events)
    # the savings of two (less the wedding), not one
    assert after.loc[32, "liquid"] > before.loc[32, "liquid"] + 0.5 * before.loc[31, "liquid"]
