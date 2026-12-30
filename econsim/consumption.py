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

    max E sum_t beta^t S_t n_t u(C_t / n_t),   u(x) = x^(1 - rho) / (1 - rho)

C_t consumption, n_t the household's equivalence size (OECD-modified scale), S_t the
chance the household is still there in year t (someone of it alive: life tables), as in
the standard models (Hubbard, Skinner & Zeldes 1995; Gourinchas & Parker 2002; Cagetti
2003): a year it may not live to weighs less. Income is
P_t x theta_t: P_t the expected path (permanent shocks psi move it for good), theta_t a
passing shock (or a year of unemployment). The household must pay its committed costs
K_t (in proportion to P_t), and cannot borrow more than a share of a year's income
(nothing once retired). Everything is normalised by P_t, so one solution serves every
income level; all money is real (start-year prices).
"""

from __future__ import annotations

import hashlib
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
    # the chance the household is still there in year t, given it was the year before
    # (index 0: this year, 1); None: certain to the last year
    survival: np.ndarray | None = None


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

    def __init__(
        self,
        cash_points: list[np.ndarray],
        consumption_points: list[np.ndarray],
        rows: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.cash_points = cash_points
        self.consumption_points = consumption_points
        # the same points as two arrays, a year a row (the last year's first point unused),
        # where numba solved them: what compiled code reads the rule from
        self.rows = rows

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
    # next year's wellbeing weighs patience x the chance of living to it
    discount = np.full(len(income), float(patience))
    if outlook.survival is not None:
        discount[:-1] = patience * np.asarray(outlook.survival, dtype=float)[1:]
    if _backward_compiled is not None:  # the same steps, compiled by numba
        permanent, permanent_weights = _lognormal_nodes(PERMANENT_SHOCK_DEVIATION)
        passing, passing_weights = _lognormal_nodes(TRANSITORY_SHOCK_DEVIATION)
        size = np.asarray(outlook.size, dtype=float)
        working = np.asarray(outlook.working, dtype=np.bool_)
        unemployment_chance = np.asarray(outlook.unemployment_chance, dtype=float)
        kept = np.asarray(outlook.income_kept_unemployed, dtype=float)
        borrow_limit = np.asarray(outlook.borrow_limit, dtype=float)
        gross_return = 1 + outlook.real_return
        n_years, n_points = len(income), len(_GRID_SPACING) + 1
        cash_rows = np.zeros((n_years, n_points))
        consumption_rows = np.zeros((n_years, n_points))
        keys = _year_keys(
            gross_return,
            np.column_stack(
                (
                    borrow_limit[:-1],
                    growth[:-1],
                    discount[:-1],
                    size[:-1],
                    size[1:],
                    working[1:],
                    unemployment_chance[1:],
                    kept[1:],
                    committed_share[1:],
                )
            ),
        )
        # the years at the end already solved with the same inputs (_SOLVED_YEARS)
        solved_from = n_years - 1
        while solved_from > 0:
            known = _SOLVED_YEARS.get(keys[solved_from - 1])
            if known is None:
                break
            solved_from -= 1
            cash_rows[solved_from], consumption_rows[solved_from] = known
        _backward_compiled(
            growth,
            committed_share,
            size,
            working,
            unemployment_chance,
            kept,
            borrow_limit,
            gross_return,
            discount,
            RISK_AVERSION,
            SUBSISTENCE_SHARE,
            permanent,
            permanent_weights,
            passing,
            passing_weights,
            _GRID_SPACING,
            ASSET_GRID_TOP,
            cash_rows,
            consumption_rows,
            solved_from,
        )
        for t in range(solved_from):
            _remember_year(keys[t], cash_rows[t].copy(), consumption_rows[t].copy())
        # the last year's points have no borrowing-limit point in front
        cash_points = list(cash_rows[:-1]) + [cash_rows[-1, 1:]]
        consumption_points = list(consumption_rows[:-1]) + [consumption_rows[-1, 1:]]
        return Policy(cash_points, consumption_points, (cash_rows, consumption_rows))
    return _backward(outlook, discount, growth, committed_share)


# A year's rule depends only on that year's and later years' inputs (solved backward from
# the end): plans that differ only in their early years - moving out or buying in
# different years - share the rest. Each year's rule solved is kept under a digest of
# every input from that year to the end, and a plan whose later years match takes them
# as they are (the same numbers) and solves only the years before.
_SOLVED_YEARS: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
SOLVED_YEARS_KEPT = 40_000  # yearly rules kept (each ~0.8 kB), the oldest dropped first


def _year_keys(gross_return: float, inputs: np.ndarray) -> list[bytes]:
    """For each year but the last, a digest of everything its rule and the later years'
    rules are solved from: the year's inputs (inputs[t]: its own and the next year's)
    and the next year's digest; the last year's rule is always the same."""
    digest = hashlib.blake2b(
        np.array([gross_return, RISK_AVERSION, SUBSISTENCE_SHARE]).tobytes(), digest_size=16
    ).digest()
    keys = [b""] * len(inputs)
    for t in range(len(inputs) - 1, -1, -1):
        digest = hashlib.blake2b(inputs[t].tobytes() + digest, digest_size=16).digest()
        keys[t] = digest
    return keys


def _remember_year(key: bytes, cash_row: np.ndarray, consumption_row: np.ndarray) -> None:
    if len(_SOLVED_YEARS) >= SOLVED_YEARS_KEPT:
        del _SOLVED_YEARS[next(iter(_SOLVED_YEARS))]
    _SOLVED_YEARS[key] = (cash_row, consumption_row)


def _backward(
    outlook: Outlook,
    discount: np.ndarray,
    growth: np.ndarray,
    committed_share: np.ndarray,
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
        consumption = size[t] * (discount[t] * gross_return * expected_marginal) ** (-1 / rho)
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
    discount,
    rho,
    floor_share,
    permanent,
    permanent_weights,
    passing,
    passing_weights,
    grid_spacing,
    grid_top,
    cash_rows,
    consumption_rows,
    solved_from,
):
    """_backward's steps one number at a time, for numba to compile: the points of each
    year's rule, row t = [the borrowing limit's point, the grid's points], into
    cash_rows and consumption_rows (zeros) - the years before solved_from (the rows
    from it on are solved already)."""
    n_years = len(growth)
    n_points = len(grid_spacing)
    n_passing = len(passing)
    for point in range(n_points):  # last year: everything goes
        cash_rows[-1, point + 1] = grid_top * point / (n_points - 1)
        consumption_rows[-1, point + 1] = max(cash_rows[-1, point + 1], 1e-6)
    income_shocks = np.empty(n_passing + 1)
    income_weights = np.empty(n_passing + 1)
    for t in range(min(solved_from, n_years - 1) - 1, -1, -1):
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
            consumption = size[t] * (discount[t] * gross_return * expected_marginal[point]) ** (
                -1 / rho
            )
            cash_rows[t, point + 1] = assets + consumption
            consumption_rows[t, point + 1] = consumption


def _point_below(key, points, guess):
    """numpy.interp's search (binary_search_with_guess in numpy's compiled_base.c), step
    for step: the index of the last point at or below key (-1 below the first, len above
    the last)."""
    n_points = len(points)
    lowest, highest = 0, n_points
    if key > points[n_points - 1]:
        return n_points
    if key < points[0]:
        return -1
    if n_points <= 4:
        index = 1
        while index < n_points and key >= points[index]:
            index += 1
        return index - 1
    guess = min(max(guess, 1), n_points - 3)
    if key < points[guess]:
        if key < points[guess - 1]:
            highest = guess - 1
            if guess > 8 and key >= points[guess - 8]:
                lowest = guess - 8
        else:
            return guess - 1
    else:
        if key < points[guess + 1]:
            return guess
        if key < points[guess + 2]:
            return guess + 1
        lowest = guess + 2
        if guess < n_points - 8 - 1 and key < points[guess + 8]:
            highest = guess + 8
    while lowest < highest:
        middle = lowest + ((highest - lowest) >> 1)
        if key >= points[middle]:
            lowest = middle + 1
        else:
            highest = middle
    return lowest - 1


def _interpolated(key, points, values):
    """numpy.interp(key, points, values) for one key, as numpy computes it."""
    n_points = len(points)
    if n_points == 1:
        return values[0]
    if key != key:
        return key
    below = _point_below(key, points, 0)
    if below == -1:
        return values[0]
    if below == n_points:
        return values[n_points - 1]
    if below == n_points - 1 or points[below] == key:
        return values[below]
    slope = (values[below + 1] - values[below]) / (points[below + 1] - points[below])
    result = slope * (key - points[below]) + values[below]
    if result != result:
        result = slope * (key - points[below + 1]) + values[below + 1]
        if result != result and values[below] == values[below + 1]:
            result = values[below]
    return result


def _consumption_at(cash_rows, consumption_rows, t, cash_on_hand):
    """Policy.consumption from the rule's rows (Policy.rows), the same steps."""
    n_years = cash_rows.shape[0]
    t = min(t, n_years - 1)
    first = 1 if t == n_years - 1 else 0
    cash, consumption = cash_rows[t, first:], consumption_rows[t, first:]
    last = len(cash) - 1
    if cash_on_hand <= cash[0]:
        spent = cash_on_hand - cash[0] + consumption[0]
        return 0.0 if 0.0 > spent else spent  # max(spent, 0.0) as Python takes it
    if cash_on_hand >= cash[last]:  # beyond the grid: the last slope continues
        slope = (consumption[last] - consumption[last - 1]) / (cash[last] - cash[last - 1])
        return consumption[last] + slope * (cash_on_hand - cash[last])
    return _interpolated(cash_on_hand, cash, consumption)


def _path_value_steps(
    income,
    committed,
    size,
    worth,
    at_home,
    alive,
    cash_rows,
    consumption_rows,
    wealth,
    needed,
    purchase_year,
    patience,
    rho,
    floor_share,
    gross_return,
):
    """path_value's loop, for numba to compile (the same steps in the same order)."""
    value = 0.0
    for k in range(len(income)):
        if k == purchase_year and wealth < needed * (1 - 1e-6):  # not saved: cannot buy
            return -np.inf
        cash_on_hand = (wealth + income[k] - committed[k]) / income[k]
        planned = _consumption_at(cash_rows, consumption_rows, k, cash_on_hand)
        floor = floor_share * size[k]
        consumption = floor if floor > planned else planned
        spent = (consumption * income[k] + worth[k]) * at_home[k]
        value += (
            patience ** float(k) * alive[k] * size[k] * (spent / income[k] / size[k]) ** (1 - rho)
        ) / (1 - rho)
        wealth = (cash_on_hand - consumption) * income[k] * gross_return
    return value


def path_value(
    policy: Policy,
    income: np.ndarray,
    committed: np.ndarray,
    size: np.ndarray,
    worth: np.ndarray,
    at_home: np.ndarray,
    alive: np.ndarray,
    wealth: float,
    needed: float,
    purchase_year: int,
    patience: float,
    gross_return: float,
) -> float:
    """The discounted wellbeing of spending as the policy plans along this expected path
    (engine._Simulation._plan_value): from wealth now, each year's cash on hand (x income),
    what the rule spends (never below the floor), worth what owning adds (worth) and less
    at its parents' (at_home), weighed by patience and the chance of living to it; -inf if
    by year purchase_year it has not saved `needed`."""
    rho = RISK_AVERSION
    if policy.rows is not None and _path_value_compiled is not None:
        return float(
            _path_value_compiled(
                np.asarray(income, dtype=float),
                np.asarray(committed, dtype=float),
                np.asarray(size, dtype=float),
                np.asarray(worth, dtype=float),
                np.asarray(at_home, dtype=float),
                np.asarray(alive, dtype=float),
                policy.rows[0],
                policy.rows[1],
                float(wealth),
                float(needed),
                purchase_year,
                float(patience),
                float(rho),
                float(SUBSISTENCE_SHARE),
                float(gross_return),
            )
        )
    value = 0.0
    for k in range(len(income)):
        if k == purchase_year and wealth < needed * (1 - 1e-6):  # not saved: cannot buy
            return float("-inf")
        cash_on_hand = (wealth + income[k] - committed[k]) / income[k]
        consumption = max(policy.consumption(k, cash_on_hand), SUBSISTENCE_SHARE * size[k])
        # owning's own worth adds to what is spent (the home drawn on is in the cash)
        spent = (consumption * income[k] + worth[k]) * at_home[k]
        value += (
            patience**k * alive[k] * size[k] * (spent / income[k] / size[k]) ** (1 - rho)
        ) / (1 - rho)
        wealth = (cash_on_hand - consumption) * income[k] * gross_return
    return value


try:  # numba (in requirements.txt) compiles the steps: the same results, many times faster
    import numba

    _backward_compiled = numba.njit(cache=True)(_backward_steps)
    _point_below = numba.njit(cache=True)(_point_below)
    _interpolated = numba.njit(cache=True)(_interpolated)
    _consumption_at = numba.njit(cache=True)(_consumption_at)
    _path_value_compiled = numba.njit(cache=True)(_path_value_steps)
except ImportError:  # pragma: no cover - plain numpy if numba cannot be installed
    _backward_compiled = None
    _path_value_compiled = None
