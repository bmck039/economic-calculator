"""The life-cycle consumption plan (econsim.consumption): textbook properties."""

import numpy as np
import pytest

from econsim.consumption import Outlook, solve


def outlook(years_working: int = 35, years_retired: int = 25, **changes) -> Outlook:
    """Flat income while working, 60% of it in retirement; committed costs 30% of income."""
    n_years = years_working + years_retired
    working = np.arange(n_years) < years_working
    values = dict(
        income=np.where(working, 1.0, 0.6),
        committed=np.full(n_years, 0.3),
        size=np.full(n_years, 1.5),
        working=working,
        unemployment_chance=np.where(working, 0.05, 0.0),
        income_kept_unemployed=np.full(n_years, 0.6),
        borrow_limit=np.zeros(n_years),
        real_return=0.02,
    )
    values.update(changes)
    return Outlook(**values)


def test_spending_rises_with_cash_but_by_less_than_it():
    policy = solve(outlook(), 0.96)
    spending = [policy.consumption(0, cash) for cash in (0.5, 1.0, 2.0, 4.0)]
    assert np.all(np.diff(spending) > 0)
    assert np.all(np.diff(spending) < np.diff([0.5, 1.0, 2.0, 4.0]))


def test_patient_households_spend_less_now():
    impatient, patient = solve(outlook(), 0.93), solve(outlook(), 0.99)
    assert patient.consumption(0, 1.0) < impatient.consumption(0, 1.0)


def test_a_smaller_pension_means_more_saving_while_working():
    generous = solve(outlook(), 0.96)
    meagre = solve(outlook(income=np.where(np.arange(60) < 35, 1.0, 0.3)), 0.96)
    assert meagre.consumption(5, 1.5) < generous.consumption(5, 1.5)


def test_more_income_risk_means_more_saving():
    safe = solve(outlook(), 0.96)
    risky = solve(outlook(unemployment_chance=np.where(np.arange(60) < 35, 0.2, 0.0)), 0.96)
    assert risky.consumption(0, 1.0) < safe.consumption(0, 1.0)


def test_the_last_year_spends_everything():
    policy = solve(outlook(), 0.96)
    assert policy.consumption(59, 3.0) == pytest.approx(3.0, rel=1e-3)


def test_compiled_steps_match_the_plain_ones():
    """Where numba is installed the backward steps are compiled: the plan is the same as
    numpy's (to rounding)."""
    from econsim import consumption

    if consumption._backward_compiled is None:
        pytest.skip("numba is not installed")
    situation = outlook(unemployment_chance=np.where(np.arange(60) < 35, 0.08, 0.0))
    situation.borrow_limit[10] = -1.5  # a down payment saved by then
    situation.survival = np.linspace(1.0, 0.8, 60)  # later years less likely lived to
    compiled = solve(situation, 0.97)
    income = np.maximum(situation.income, 1e-9 + 0.05 * np.max(situation.income))
    growth = np.append(income[1:] / income[:-1], 1.0)
    discount = np.full(60, 0.97)
    discount[:-1] = 0.97 * situation.survival[1:]
    plain = consumption._backward(situation, discount, growth, situation.committed / income)
    for t in range(60):
        assert np.allclose(compiled.cash_points[t], plain.cash_points[t], rtol=1e-12)
        assert np.allclose(compiled.consumption_points[t], plain.consumption_points[t], rtol=1e-12)


def test_a_year_it_may_not_live_to_weighs_less():
    """With the chance of living to later years below one, the plan saves less."""
    certain = outlook()
    mortal = outlook()
    mortal.survival = np.where(np.arange(60) > 40, 0.9, 1.0)
    cash = 2.0
    assert solve(mortal, 0.97).consumption(0, cash) > solve(certain, 0.97).consumption(0, cash)
