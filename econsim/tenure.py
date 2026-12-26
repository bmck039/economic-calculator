"""Rent or buy: what owning a home costs a year, against renting the same home.

The user cost of owning (Poterba 1984; Himmelberg, Mayer and Sinai 2005), as a share of
the price, for a household that would buy this year:

    loan share x mortgage rate + own money's share x what that money earns instead
  + upkeep, property tax, insurance, mortgage insurance - mortgage-interest relief
  + the costs of moving owners face each year (buying and selling again, removals:
    the chance an owner of that age moves x those costs), less the removals a renter of
    that age pays as often as renters move
  + the costs of this purchase (taxes, fees) spread over the years left - not its
    removal: a renter buys in a year it moves anyway
  - the rise in the home's price the household expects (the last 10 years' trend, as it
    expects everything else: econsim.history.History.expected)

Renting the same home costs its market rent. Nothing here is fitted: every term is a
rate, tax, fee or trend from the country's data in that year, so who buys, and when,
comes out of each household's own situation - its savings (how much it borrows), its
age (how often it would move, how many years it has left), its income (tax relief, the
home it wants) - and the country's prices, rents, rates and rules at the time.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OwningCosts:
    """One year's costs of owning, each as a share of the price."""

    interest: float  # on the loan and on the household's own money tied up in the home
    running: float  # upkeep, property tax, insurance less mortgage-interest relief
    moving: float  # an owner's yearly chance of moving on x buying, selling and removal
    #               costs, less a renter's yearly chance of moving x removal costs
    purchase: float  # this purchase's own costs, spread over the years left
    expected_rise: float  # the price rise expected (a gain, subtracted)

    @property
    def total(self) -> float:
        return self.interest + self.running + self.moving + self.purchase - self.expected_rise


def capital_recovery(rate: float, years: float) -> float:
    """The yearly payment, per unit paid today, over `years` years at `rate`."""
    years = max(years, 1.0)
    if abs(rate) < 1e-6:
        return 1 / years
    return rate / (1 - (1 + rate) ** -years)


def owning_costs(
    *,
    loan_share: float,
    mortgage_rate: float,
    savings_return: float,
    running_share: float,
    buying_share: float,
    selling_share: float,
    moving_share: float,
    move_chance: float,
    years_left: float,
    expected_rise: float,
    renter_move_chance: float = 0.0,
) -> OwningCosts:
    """All rates nominal and per year; shares of the price. buying_share: transfer taxes
    and fees of a purchase; moving_share: removals; move_chance: the yearly chance an
    owner of this age moves to another home it buys; renter_move_chance: the yearly
    chance a renter of this age moves (and pays removals)."""
    loan_share = min(max(loan_share, 0.0), 1.0)
    # this purchase's costs, paid now, recovered over the years left at what money earns
    # beyond the home's expected rise (the costs scale with the home's price)
    spread = capital_recovery(savings_return - expected_rise, years_left)
    return OwningCosts(
        interest=loan_share * mortgage_rate + (1 - loan_share) * savings_return,
        running=running_share,
        moving=move_chance * (buying_share + moving_share + selling_share)
        - renter_move_chance * moving_share,
        purchase=buying_share * spread,
        expected_rise=expected_rise,
    )
