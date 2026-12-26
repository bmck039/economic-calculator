"""Rent or buy (econsim.tenure): the user cost of owning behaves as it should."""

import pytest

from econsim.tenure import capital_recovery, owning_costs

TYPICAL = dict(
    loan_share=0.8,
    mortgage_rate=0.04,
    savings_return=0.03,
    running_share=0.015,
    buying_share=0.05,
    selling_share=0.03,
    moving_share=0.01,
    move_chance=0.05,
    years_left=40,
    expected_rise=0.02,
)


def costs(**changes):
    return owning_costs(**{**TYPICAL, **changes})


def test_capital_recovery_is_an_annuity():
    assert capital_recovery(0.0, 10) == pytest.approx(0.1)
    # 1 paid today = 10 payments of 0.1295 at 5%
    assert capital_recovery(0.05, 10) == pytest.approx(0.129505, rel=1e-5)
    assert capital_recovery(0.05, 0.2) == pytest.approx(1.05)  # at least a year


def test_the_parts_add_up():
    owning = costs()
    assert owning.interest == pytest.approx(0.8 * 0.04 + 0.2 * 0.03)
    assert owning.moving == pytest.approx(0.05 * (0.05 + 0.01 + 0.03))
    assert owning.total == pytest.approx(
        owning.interest + owning.running + owning.moving + owning.purchase - 0.02
    )


def test_owning_costs_more_with_dearer_loans_and_less_with_rising_prices():
    assert costs(mortgage_rate=0.07).total > costs().total
    assert costs(expected_rise=0.05).total < costs().total


def test_short_stays_and_frequent_moves_make_owning_dearer():
    assert costs(years_left=3).total > costs(years_left=30).total
    assert costs(move_chance=0.12).total > costs(move_chance=0.02).total


def test_the_loan_share_stays_between_none_and_all():
    assert costs(loan_share=1.7).interest == pytest.approx(0.04)
    assert costs(loan_share=-0.5).interest == pytest.approx(0.03)


def test_renters_moves_cost_removals_too():
    # a renter who moves often pays removals an owner saves; a purchase in a year the
    # renter moves anyway adds no removal of its own
    assert costs(renter_move_chance=0.3).total < costs(renter_move_chance=0.0).total
    assert costs(renter_move_chance=0.3).moving == pytest.approx(
        0.05 * (0.05 + 0.01 + 0.03) - 0.3 * 0.01
    )
    assert costs(moving_share=0.0).purchase == pytest.approx(costs().purchase)
