"""Cohorts: gaps between generations are measured, kept as far as history says they last,
and the simulation starts where people of each age are now. Also: starting wealth by
age, owning at the start, and the household's own cost of living."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_engine import country, plan

from econdata.sources.cohorts import census_table
from econsim.cohort import CohortData, fit_all
from econsim.engine import simulate
from econsim.model import Earner

YEARS = range(2000, 2027)
AGES = range(18, 80)


def table(function, measure="earn_ftyr", span=1, noise=0.0, seed=0) -> pd.DataFrame:
    """Synthetic survey: value = ref x exp(fn(age, year)) (+ sampling noise)."""
    random = np.random.default_rng(seed)
    rows = [
        {
            "iso3": "TST",
            "measure": measure,
            "education": "all",
            "age": age,
            "year": y,
            "value": 50_000 * np.exp(function(age, y) + noise * random.standard_normal()),
            "ref": 50_000.0,
            "span": span,
            "source": "test",
        }
        for y in YEARS
        for age in AGES
    ]
    return pd.DataFrame(rows)


def life(before):  # the same lifecycle every year
    return 0.6 * np.log(min(before, 50) / 25)


# ------------------------------------------------------------------ estimation
def test_lasting_cohort_gaps_are_recognised():
    # cohorts born after 1990 earn 15% less at every age, for good
    t = table(lambda age, y: life(age) - 0.15 * (y - age > 1990), noise=0.01)
    fits = fit_all(t)["earn_ftyr"]
    assert all(fits[horizon].phi > 0.9 for horizon in (5, 8, 10))
    country_data = CohortData.from_table(t, fits={"earn_ftyr": fits})
    # the example: someone now 33 (born 1993) vs today's 35-year-olds (born 1991) - both
    # after the break, no gap; vs today's 40-year-olds (born 1986): 15% behind, and stays
    assert country_data.adjustment("earn_ftyr", None, 33, 2) == pytest.approx(0.0, abs=0.02)
    assert country_data.adjustment("earn_ftyr", None, 33, 7) == pytest.approx(-0.15, abs=0.03)
    assert country_data.adjustment("earn_ftyr", None, 33, 10) == pytest.approx(-0.15, abs=0.03)


def test_passing_shocks_are_not_carried():
    # a bad year for the young (age x year noise, no cohort pattern) does not last
    random = np.random.default_rng(1)
    shock = {(age, y): 0.08 * random.standard_normal() for age in AGES for y in YEARS}
    t = table(lambda age, y: life(age) + shock[(age, y)])
    fits = fit_all(t)["earn_ftyr"]
    assert all(fits[horizon].phi < 0.2 for horizon in (5, 8, 10))


def test_short_horizons_ramp_up_and_shared_samples_are_skipped():
    t = table(lambda age, y: life(age) - 0.15 * (y - age > 1990), span=5, noise=0.01)
    fits = fit_all(t)["earn_ftyr"]
    assert min(fits) == 5  # gap and outcome share people below 5
    country_data = CohortData.from_table(t, fits={"earn_ftyr": fits})
    assert country_data.phi("earn_ftyr", 2) == pytest.approx(fits[5].phi * 2 / 5)


def test_brackets_hold_when_there_is_no_gap():
    t = table(lambda age, y: life(age))
    country_data = CohortData.from_table(t)
    log_path = country_data.path("earn_ftyr", None, 25, 10)
    assert np.exp(log_path[5] - log_path[0]) == pytest.approx(
        np.exp(life(30) - life(25)), rel=1e-6
    )


def test_census_table_parses_like_json():
    body = b'[["A_AGE","PEARNVAL","A_AGE"],\n["23","41000","23"],\n["40",null,"40"]]'
    table = census_table(body)
    assert list(table.columns) == ["A_AGE", "PEARNVAL"]
    assert table["PEARNVAL"].iloc[0] == 41000 and np.isnan(table["PEARNVAL"].iloc[1])


# ------------------------------------------------------------------ engine
def cohort_country(gap=-0.15, **options):
    t = table(lambda age, y: -0.10 * 0 + gap * (y - age > 1996), measure="earn_ses", span=1)
    t = t[t["year"] % 4 == 2]  # surveys every 4 years
    fits = fit_all(table(lambda age, y: gap * (y - age > 1996)))["earn_ftyr"]
    country_data = CohortData.from_table(t, borrow={"earn_ses": ("test", fits)})
    return country(cohort=country_data, **options)


def test_engine_keeps_the_generation_gap():
    country_data = cohort_country()
    plan_options = dict(earners=(Earner(25), Earner(25)), horizon_age=50)
    years_with_gap = simulate(plan(**plan_options), country_data).years
    years_without_gap = simulate(plan(cohort_effects="off", **plan_options), country_data).years
    assert years_with_gap["gross1"].iloc[0] == pytest.approx(
        years_without_gap["gross1"].iloc[0]
    )  # now = data
    # born 2001: 15% behind people who were 25 a decade ago, so behind today's 35s later
    ratio = years_with_gap["gross1"].iloc[10] / years_without_gap["gross1"].iloc[10]
    assert 0.84 < ratio < 0.9
    ratio_full_gap = (
        simulate(plan(cohort_effects="full", **plan_options), country_data)
        .years["gross1"]
        .iloc[10]
        / years_without_gap["gross1"].iloc[10]
    )
    assert ratio_full_gap == pytest.approx(np.exp(-0.15), rel=0.02)
    assert "P1 cohort pay gap" in simulate(plan(**plan_options), country_data).inputs


def start_table():
    rows = []
    for age in range(20, 80):
        for state_rules, value in (
            ("renter_fin", 400 * age),
            ("renter_retirement", 100 * age),
            ("owner_fin", 3000 * age),
            ("owner_retirement", 2000 * age),
            ("owner_home", 300_000.0),
            ("owner_mortgage", max(250_000 - 6000 * (age - 30), 0)),
            ("networth", 5000 * age),
            ("scf_own", min(age / 60, 0.9)),
        ):
            for education in ("all", "degree"):
                rows.append(
                    {
                        "iso3": "TST",
                        "statistic": state_rules,
                        "education": education,
                        "household_type": "couple",
                        "age": age,
                        "year": 2026,
                        "value": value,
                    }
                )
    return pd.DataFrame(rows)


def test_starting_wealth_follows_the_age():
    country_data = country(start_wealth=start_table(), data_year=2026)
    result = simulate(plan(earners=(Earner(40), Earner(40))), country_data)
    assert result.inputs["starting_retirement"]["value"] == pytest.approx(4000)
    assert result.inputs["starting_savings"]["value"] == pytest.approx(16000 - 4000)
    assert result.years["retirement_account"].iloc[0] > 4000
    # you can always enter yours
    result = simulate(
        plan(earners=(Earner(40), Earner(40)), starting_savings=0.0, starting_retirement=0.0),
        country_data,
    )
    assert result.inputs["starting_savings"]["source"] == "user input"


def test_owning_at_the_start():
    country_data = country(start_wealth=start_table(), data_year=2026)
    result = simulate(plan(earners=(Earner(45), Earner(45)), buy_house_age=35), country_data)
    y = result.years
    assert result.inputs["own_home"]["value"] == 1.0
    assert y["owned"].iloc[0] and y["home_value"].iloc[0] > 290_000
    assert y["mortgage_balance"].iloc[0] < 160_000  # 160k owed, paid down in year 1
    assert not any(e["event"] == "House purchase" for e in result.events)
    assert "rent" not in y or y["rent"].iloc[0] == 0
    # a younger plan still buys later
    result_not_owning = simulate(
        plan(earners=(Earner(30), Earner(30)), buy_house_age=35), country_data
    )
    assert result_not_owning.inputs["own_home"]["value"] == 0.0


# ------------------------------------------------------------------ own cost of living
def test_own_inflation_follows_the_household():
    renter = simulate(plan(home_real_appreciation=2.0, home_outlook="incomes"), country())
    summary = renter.summary
    assert summary["own_inflation"] > summary["cpi_inflation"]  # rents outpace prices
    y = renter.years
    assert y["cost_index"].iloc[0] == 1.0
    # an owner with a fixed mortgage: the payment does not rise
    owner = simulate(
        plan(
            buy_house_age=28,
            starting_savings=150_000,
            home_real_appreciation=2.0,
            home_outlook="incomes",
        ),
        country(),
    )
    assert owner.summary["own_inflation"] < summary["own_inflation"]


# ------------------------------------------------------------------ against the surveys
@pytest.fixture(scope="module")
def us_store():
    from econsim.data import DataStore

    store = DataStore()
    if store.cohort.empty or "USA" not in set(store.cohort["iso3"]):
        pytest.skip("cohort data not built")
    return store


@pytest.mark.parametrize("education", ["bachelor", "upper_secondary"])
def test_first_years_move_with_todays_age_brackets(us_store, education):
    from econsim.validate import sweep

    sweep_table = sweep(
        us_store.country("USA"), ages=range(20, 61, 4), educations=(education,), years=4
    )
    early_years = sweep_table[sweep_table["h"].between(1, 3)].dropna(subset=["pay_model"])
    deviation = (early_years["pay_model"] / early_years["pay_brackets"] - 1).abs()
    assert deviation.median() < 0.02 and deviation.max() < 0.08
    # unemployment from today's CPS careers agrees with the March supplement
    assert abs(early_years["unemp_model"].mean() - early_years["unemp_survey"].mean()) < 1.5


def test_cohort_method_beats_todays_brackets_out_of_sample(us_store):
    from econsim.validate import backtest

    t = us_store.cohort[us_store.cohort["iso3"] == "USA"]
    results = [
        result
        for statistic in ("earn_ftyr", "hh_income", "own")
        for cut in (2014, 2016)
        for result in backtest(t, statistic, cut)
    ]
    assert results
    better = sum(result["rmse_cohort"] <= result["rmse_brackets"] * 1.001 for result in results)
    assert better >= 0.75 * len(results)
    assert np.mean([result["rmse_cohort"] / result["rmse_brackets"] for result in results]) < 1.0
