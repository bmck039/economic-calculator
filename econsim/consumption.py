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
from functools import lru_cache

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
# where the asset grid's points lie between the lowest and the top (denser near the
# lowest, where the choice bends)
_GRID_SPACING = np.linspace(0, 1, ASSET_GRID_POINTS) ** 2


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


@lru_cache(maxsize=8)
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
    income = np.maximum(outlook.income, 1e-9 + 0.05 * np.max(outlook.income))
    growth = np.append(income[1:] / income[:-1], 1.0)  # expected income t+1 vs t
    committed_share = outlook.committed / income
    if _backward_compiled is not None:  # the same steps, compiled by numba
        permanent, permanent_weights = _lognormal_nodes(PERMANENT_SHOCK_DEVIATION)
        passing, passing_weights = _lognormal_nodes(TRANSITORY_SHOCK_DEVIATION)
        cash_rows, consumption_rows = _backward_compiled(
            growth,
            committed_share,
            np.asarray(outlook.size, dtype=float),
            np.asarray(outlook.working, dtype=np.bool_),
            np.asarray(outlook.unemployment_chance, dtype=float),
            np.asarray(outlook.income_kept_unemployed, dtype=float),
            np.asarray(outlook.borrow_limit, dtype=float),
            1 + outlook.real_return,
            patience,
            RISK_AVERSION,
            SUBSISTENCE_SHARE,
            permanent,
            permanent_weights,
            passing,
            passing_weights,
            _GRID_SPACING,
            ASSET_GRID_TOP,
        )
        # the last year's points have no borrowing-limit point in front
        cash_points = list(cash_rows[:-1]) + [cash_rows[-1, 1:]]
        consumption_points = list(consumption_rows[:-1]) + [consumption_rows[-1, 1:]]
        return Policy(cash_points, consumption_points)
    return _backward(outlook, patience, growth, committed_share)


def _backward(
    outlook: Outlook, patience: float, growth: np.ndarray, committed_share: np.ndarray
) -> Policy:
    """solve's backward steps in numpy."""
    n_years = len(outlook.income)
    size = outlook.size
    gross_return = 1 + outlook.real_return
    rho = RISK_AVERSION
    permanent, permanent_weights = _lognormal_nodes(PERMANENT_SHOCK_DEVIATION)
    passing, passing_weights = _lognormal_nodes(TRANSITORY_SHOCK_DEVIATION)
    floor_share = SUBSISTENCE_SHARE
    # every pair of a lasting and a passing shock (or a year out of work), laid out once
    n_income_shocks = len(passing) + 1
    lasting_working = np.repeat(permanent, n_income_shocks)[:, None]
    lasting_retired = np.ones((1, 1))
    income_shocks = np.empty(n_income_shocks)
    income_weights = np.empty(n_income_shocks)

    # last year: everything goes (no bequest motive)
    cash_last = np.linspace(0.0, ASSET_GRID_TOP, ASSET_GRID_POINTS)
    cash_points = [None] * n_years
    consumption_points = [None] * n_years
    cash_points[-1] = cash_last
    consumption_points[-1] = np.maximum(cash_last, 1e-6)
    for t in range(n_years - 2, -1, -1):
        lowest = -outlook.borrow_limit[t]
        assets = lowest + (ASSET_GRID_TOP - lowest) * _GRID_SPACING
        if outlook.working[t + 1]:
            chance = float(outlook.unemployment_chance[t + 1])
            kept = float(outlook.income_kept_unemployed[t + 1])
            # employed: passing shocks around a mean that, with unemployment, averages 1
            employed_mean = (1 - chance * kept) / (1 - chance) if chance < 1 else 1.0
            income_shocks[:-1] = passing * employed_mean
            income_shocks[-1] = kept
            income_weights[:-1] = passing_weights * (1 - chance)
            income_weights[-1] = chance
            lasting = lasting_working
            passing_now = np.tile(income_shocks, len(permanent))[:, None]
            weights = np.outer(permanent_weights, income_weights).ravel()
        else:
            lasting, passing_now, weights = lasting_retired, lasting_retired, np.ones(1)
        normaliser = growth[t] * lasting
        cash_next = assets[None, :] * (gross_return / normaliser) + (
            passing_now - committed_share[t + 1]
        )
        next_cash, next_consumption = cash_points[t + 1], consumption_points[t + 1]
        consumption_next = np.interp(cash_next, next_cash, next_consumption)
        # beyond what can be borrowed: spend all (never below the floor)
        floor = floor_share * size[t + 1]
        consumption_next = np.where(
            cash_next < next_cash[0],
            np.maximum(cash_next - next_cash[0] + next_consumption[0], floor),
            np.maximum(consumption_next, floor),
        )
        ratio = normaliser * consumption_next / size[t + 1]
        marginal = 1.0 / (ratio * ratio) if rho == 2.0 else ratio ** (-rho)
        expected_marginal = weights @ marginal
        consumption = size[t] * (patience * gross_return * expected_marginal) ** (-1 / rho)
        cash = assets + consumption
        # the borrowing limit: at cash below its point the household spends it all
        cash_points[t] = np.concatenate([[lowest], cash])
        consumption_points[t] = np.concatenate([[0.0], consumption])
    return Policy(cash_points, consumption_points)


def _backward_steps(
    growth,
    committed_share,
    size,
    working,
    unemployment_chance,
    income_kept_unemployed,
    borrow_limit,
    gross_return,
    patience,
    rho,
    floor_share,
    permanent,
    permanent_weights,
    passing,
    passing_weights,
    grid_spacing,
    grid_top,
):
    """_backward's steps one number at a time, for numba to compile: the points of each
    year's rule, row t = [the borrowing limit's point, the grid's points]."""
    n_years = len(growth)
    n_points = len(grid_spacing)
    n_passing = len(passing)
    cash_rows = np.zeros((n_years, n_points + 1))
    consumption_rows = np.zeros((n_years, n_points + 1))
    for point in range(n_points):  # last year: everything goes
        cash_rows[-1, point + 1] = grid_top * point / (n_points - 1)
        consumption_rows[-1, point + 1] = max(cash_rows[-1, point + 1], 1e-6)
    income_shocks = np.empty(n_passing + 1)
    income_weights = np.empty(n_passing + 1)
    for t in range(n_years - 2, -1, -1):
        lowest = -borrow_limit[t]
        # next year's rule (the last year's has no borrowing-limit point)
        first = 1 if t + 1 == n_years - 1 else 0
        next_cash = cash_rows[t + 1, first:]
        next_consumption = consumption_rows[t + 1, first:]
        n_next = len(next_cash)
        floor = floor_share * size[t + 1]
        works = working[t + 1]
        if works:
            chance = unemployment_chance[t + 1]
            kept = income_kept_unemployed[t + 1]
            employed_mean = (1 - chance * kept) / (1 - chance) if chance < 1 else 1.0
            for shock in range(n_passing):
                income_shocks[shock] = passing[shock] * employed_mean
                income_weights[shock] = passing_weights[shock] * (1 - chance)
            income_shocks[n_passing] = kept
            income_weights[n_passing] = chance
            n_lasting, n_income = len(permanent), n_passing + 1
        else:
            n_lasting, n_income = 1, 1
        cash_rows[t, 0] = lowest
        consumption_rows[t, 0] = 0.0
        expected_marginal = np.zeros(n_points)
        for lasting_index in range(n_lasting):
            lasting = permanent[lasting_index] if works else 1.0
            lasting_weight = permanent_weights[lasting_index] if works else 1.0
            normaliser = growth[t] * lasting
            for income_index in range(n_income):
                income_now = income_shocks[income_index] if works else 1.0
                weight = lasting_weight * income_weights[income_index] if works else 1.0
                upper = 1  # next year's cash rises with this year's assets: walk forward
                for point in range(n_points):
                    assets = lowest + (grid_top - lowest) * grid_spacing[point]
                    cash_next = assets * (gross_return / normaliser) + (
                        income_now - committed_share[t + 1]
                    )
                    if cash_next < next_cash[0]:
                        consumption_next = cash_next - next_cash[0] + next_consumption[0]
                    elif cash_next >= next_cash[n_next - 1]:
                        consumption_next = next_consumption[n_next - 1]
                    else:
                        while next_cash[upper] <= cash_next:
                            upper += 1
                        lower = upper - 1
                        share = (cash_next - next_cash[lower]) / (
                            next_cash[upper] - next_cash[lower]
                        )
                        consumption_next = next_consumption[lower] + share * (
                            next_consumption[upper] - next_consumption[lower]
                        )
                    consumption_next = max(consumption_next, floor)
                    ratio = normaliser * consumption_next / size[t + 1]
                    marginal = 1.0 / (ratio * ratio) if rho == 2.0 else ratio ** (-rho)
                    expected_marginal[point] += weight * marginal
        for point in range(n_points):
            assets = lowest + (grid_top - lowest) * grid_spacing[point]
            consumption = size[t] * (patience * gross_return * expected_marginal[point]) ** (
                -1 / rho
            )
            cash_rows[t, point + 1] = assets + consumption
            consumption_rows[t, point + 1] = consumption
    return cash_rows, consumption_rows


try:  # numba (in requirements.txt) compiles the steps: the same results, many times faster
    import numba

    _backward_compiled = numba.njit(cache=True)(_backward_steps)
except ImportError:  # pragma: no cover - plain numpy if numba cannot be installed
    _backward_compiled = None
