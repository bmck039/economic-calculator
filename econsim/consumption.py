"""How much a household spends: a life-cycle plan under uncertainty, not a set budget.

Each year the household spends on everyday living (the consumption basket: food, clothes,
transport, recreation, ...) what a forward-looking household would, given its wealth, what
it expects to earn for the rest of its life (pay by age, its pension), what it must pay
regardless (housing, health insurance, childcare, loan payments, the down payment on a
planned home), the interest it expects on savings, how many people it feeds, and the
risks to its income (permanent and passing changes in pay, unemployment). Saving is what
is left: it is never set or calibrated directly, so saving rates differ between countries
and decades because incomes, prices, rates, pensions, families and risks do.

The plan is the standard buffer-stock life-cycle model (Deaton 1991; Carroll 1997, 2006;
Gourinchas & Parker 2002), solved by the endogenous grid method (Carroll 2006):

    max E sum_t beta^t n_t u(C_t / n_t),   u(x) = x^(1 - rho) / (1 - rho)

C_t consumption, n_t the household's equivalence size (OECD-modified scale). Income is
P_t x theta_t: P_t the expected path (permanent shocks psi move it for good), theta_t a
passing shock (or a year of unemployment). The household must pay its committed costs
K_t (in proportion to P_t), and cannot borrow more than a share of a year's income
(nothing once retired). Everything is normalised by P_t, so one solution serves every
income level; all money is real (start-year prices).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .assumptions import (
    PERMANENT_SHOCK_DEVIATION,
    RISK_AVERSION,
    SUBSISTENCE_SHARE,
    TRANSITORY_SHOCK_DEVIATION,
)

ASSET_GRID_POINTS = 48
ASSET_GRID_TOP = 40.0  # most savings on the grid, in years of expected income
SHOCK_NODES = 5  # Gauss-Hermite nodes per lognormal shock


@dataclass
class Outlook:
    """What the household expects, year by year from now (index 0 = this year), in real
    start-year money: net income (incl. pensions and benefits, after the expected cost of
    unemployment), committed costs, its size, whether it still works (its income can
    change), the chance and size of a year's unemployment, and how much it may borrow
    (x a year's income)."""

    income: np.ndarray
    committed: np.ndarray
    size: np.ndarray
    working: np.ndarray
    unemployment_chance: np.ndarray
    income_kept_unemployed: np.ndarray
    borrow_limit: np.ndarray
    real_return: float  # expected real return on savings, a fraction


def _lognormal_nodes(deviation: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean-one lognormal shock: values and probabilities (Gauss-Hermite)."""
    if deviation <= 0:
        return np.ones(1), np.ones(1)
    points, weights = np.polynomial.hermite_e.hermegauss(SHOCK_NODES)
    weights = weights / weights.sum()
    values = np.exp(deviation * points - deviation**2 / 2)
    return values, weights


class Policy:
    """The consumption rule: for each year, consumption (x expected income) at each level
    of cash on hand (x expected income), linear in between; below the lowest point the
    household spends all it has and may borrow."""

    def __init__(self, cash_points: list[np.ndarray], consumption_points: list[np.ndarray]):
        self.cash_points = cash_points
        self.consumption_points = consumption_points

    def consumption(self, t: int, cash_on_hand: float) -> float:
        """Consumption (x expected income) in year t with this cash on hand (x expected
        income, after committed costs, incl. what may be borrowed)."""
        t = min(t, len(self.cash_points) - 1)
        cash, consumption = self.cash_points[t], self.consumption_points[t]
        if cash_on_hand <= cash[0]:
            return max(cash_on_hand - cash[0] + consumption[0], 0.0)
        if cash_on_hand >= cash[-1]:  # beyond the grid: the last slope continues
            slope = (consumption[-1] - consumption[-2]) / (cash[-1] - cash[-2])
            return float(consumption[-1] + slope * (cash_on_hand - cash[-1]))
        return float(np.interp(cash_on_hand, cash, consumption))


def solve(outlook: Outlook, patience: float) -> Policy:
    """Solve the plan backward from the last year (everything spent) by the endogenous
    grid method. `patience`: beta, the weight on next year's wellbeing."""
    n_years = len(outlook.income)
    income = np.maximum(outlook.income, 1e-9 + 0.05 * np.max(outlook.income))
    growth = np.append(income[1:] / income[:-1], 1.0)  # expected income t+1 vs t
    committed_share = outlook.committed / income
    size = outlook.size
    gross_return = 1 + outlook.real_return
    rho = RISK_AVERSION
    permanent, permanent_weights = _lognormal_nodes(PERMANENT_SHOCK_DEVIATION)
    passing, passing_weights = _lognormal_nodes(TRANSITORY_SHOCK_DEVIATION)
    floor_share = SUBSISTENCE_SHARE

    # last year: everything goes (no bequest motive)
    cash_last = np.linspace(0.0, ASSET_GRID_TOP, ASSET_GRID_POINTS)
    cash_points = [None] * n_years
    consumption_points = [None] * n_years
    cash_points[-1] = cash_last
    consumption_points[-1] = np.maximum(cash_last, 1e-6)
    for t in range(n_years - 2, -1, -1):
        lowest = -outlook.borrow_limit[t]
        assets = lowest + (ASSET_GRID_TOP - lowest) * np.linspace(0, 1, ASSET_GRID_POINTS) ** 2
        if outlook.working[t + 1]:
            chance = float(outlook.unemployment_chance[t + 1])
            kept = float(outlook.income_kept_unemployed[t + 1])
            # employed: passing shocks around a mean that, with unemployment, averages 1
            employed_mean = (1 - chance * kept) / (1 - chance) if chance < 1 else 1.0
            income_shocks = np.append(passing * employed_mean, kept)
            income_weights = np.append(passing_weights * (1 - chance), chance)
            # every pair of a lasting and a passing shock
            lasting = np.repeat(permanent, len(income_shocks))
            passing_now = np.tile(income_shocks, len(permanent))
            weights = np.repeat(permanent_weights, len(income_shocks)) * np.tile(
                income_weights, len(permanent)
            )
        else:
            lasting, passing_now, weights = np.ones(1), np.ones(1), np.ones(1)
        normaliser = growth[t] * lasting[:, None]
        cash_next = (
            assets[None, :] * gross_return / normaliser
            + passing_now[:, None]
            - committed_share[t + 1]
        )
        next_cash, next_consumption = cash_points[t + 1], consumption_points[t + 1]
        consumption_next = np.interp(
            cash_next.ravel(), next_cash, next_consumption, left=np.nan
        ).reshape(cash_next.shape)
        below = np.isnan(consumption_next)  # beyond what can be borrowed: spend all
        consumption_next[below] = np.maximum(
            cash_next[below] - next_cash[0] + next_consumption[0], 0.0
        )
        consumption_next = np.maximum(consumption_next, floor_share * size[t + 1])
        expected_marginal = weights @ ((normaliser * consumption_next / size[t + 1]) ** (-rho))
        consumption = size[t] * (patience * gross_return * expected_marginal) ** (-1 / rho)
        cash = assets + consumption
        # the borrowing limit: at cash below its point the household spends it all
        cash_points[t] = np.concatenate([[lowest], cash])
        consumption_points[t] = np.concatenate([[0.0], consumption])
    return Policy(cash_points, consumption_points)
