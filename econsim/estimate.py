"""The preferences the model has, estimated once for every country on the backtests:
patience (assumptions.PATIENCE) and what owning a home is worth beyond its money
(assumptions.OWNING_VALUE, and its part while children live at home,
OWNING_VALUE_CHILDREN).

Saving and buying are not tuned per country: they come out of the life-cycle plan
(econsim.consumption) and the decision to buy (econsim.engine) given each household's own
income, costs, rates, risks and children. What no price or rule gives is left:

- patience, the discount factor beta (risk aversion fixed at assumptions.RISK_AVERSION):
  how much a household gives up now for later; it sets how much is saved;
- the value of owning: what owning its home is worth to a household beyond the money
  (security of tenure, a payment that does not follow rents, control of the home), as a
  share of the home's rent a year; it sets who buys;
- and its part while children live at home (stability for them: no forced moves, the
  same school); it sets how much more often families own.

They are chosen together here: the values at which real households, started from past
wealth surveys and run through what actually happened, end up with the wealth and the
home ownership the same birth cohorts reported in later waves. Three sources count
equally: the US and Italian household backtests (econsim.backtest, variant "actual") and
the euro-area survey tables (econsim.backtest_eu, 22 countries). In each, the absolute
errors of median wealth and of the share owning are divided by how much the survey's
cells themselves differ (their standard deviation), so years of wages and percentage
points weigh alike; in the household backtests, so is the error in how much more
households with children at home own than those without, in the same cells (in the
surveys, couples with children own about 8 points more in the US, 4 in Italy, at the same
income, age and degree: tools/owner_child_factors.py). A source's loss is
the sum, the loss the mean over sources.

The value of owning and its part for children stand in for each other: where one is
high, the other has little left to explain. Searched one at a time from zero, the search
stopped where the general value did all the work (loss 1.57, families owning 2 points
more than others against 11 in the US surveys), far from the better fit where the part
for children does (1.35). So the search starts at the best point of a coarse grid of
both. From there it goes along one preference at a time (the value of owning, its part
for children, patience, then round again with half the steps): a few points around the
best, stepping outward while the best point is on the edge, points halfway between the
best point and its better neighbour, then the parabola through the three points nearest
the best.

    python -m econsim.estimate [--data econ_data] [--sample 300] [--out results.csv]
        [--evaluations evaluations.jsonl]   # resume a search stopped part way
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest_eu, leaving
from .assumptions import INDEPENDENCE_VALUE, PATIENCE
from .backtest import COUNTRIES, Backtest
from .data import DataStore

EXTRA_PASSES = 3  # rounds near the best point after the first, at most
PATIENCE_STEPS = (-0.01, 0.0, 0.01)
OWNING_VALUE_GRID = (0.0, 0.75, 1.5)  # the coarse grid it starts from: its bounds and middle
# the part for children reaches further: its loss falls slowly to about 2.5 and is flat
# beyond (econsim.assumptions)
OWNING_VALUE_CHILDREN_GRID = (0.0, 0.75, 1.5, 3.0)
INDEPENDENCE_STEP = 0.05
BOUNDS = {
    "patience": (0.9, 0.999),
    "owning_value": (0.0, 1.5),
    "owning_value_children": (0.0, 9.0),  # 6 was reached in v0.13's first estimate
    "independence_value": (0.0, 0.6),
}
DIGITS = {
    "patience": 4,
    "owning_value": 3,
    "owning_value_children": 3,
    "independence_value": 3,
}
# what the household backtests and the survey tables depend on (all four: young adults
# living with their parents start in both): their scores are kept for each set of these
HOUSEHOLD_PREFERENCES = ("patience", "owning_value", "owning_value_children", "independence_value")
LEAVING_SAMPLE = 100  # young adults followed per start wave
MIN_MODEL = 25  # simulated households in a cell (the survey side keeps its 40)
TABLES = "tables"  # the euro-area survey tables, as a source


def source_loss(cells: pd.DataFrame, weights=None, family_cells=None) -> dict:
    """A source's errors, each over how much the survey's cells differ: median wealth (in
    years of the cohort's median income) and the share owning - and, given household
    cells (family_cells), how much more those with children at home own than those
    without, on average (its error over the same spread as owning's)."""
    weights = np.ones(len(cells)) if weights is None else weights
    wealth_spread = float(np.std(cells["wealth_survey"] / cells["income"]))
    owning_spread = float(np.std(cells["own_survey"]))
    wealth_error = float(np.average(cells["wealth_err"].abs(), weights=weights))
    owning_error = float(np.average(cells["own_err"].abs(), weights=weights))
    scores = {
        "wealth_bias": float(np.average(cells["wealth_err"], weights=weights)),
        "wealth_mae": wealth_error,
        "own_bias_pp": float(100 * np.average(cells["own_err"], weights=weights)),
        "own_mae_pp": 100 * owning_error,
        "loss": wealth_error / wealth_spread + owning_error / owning_spread,
    }
    if family_cells is not None:
        both = family_cells.dropna(subset=["own_gap_model", "own_gap_survey"])
        if len(both):
            family_weights = score_weights(both)
            model_gap = float(np.average(both["own_gap_model"], weights=family_weights))
            survey_gap = float(np.average(both["own_gap_survey"], weights=family_weights))
            scores["children_gap_model_pp"] = 100 * model_gap
            scores["children_gap_survey_pp"] = 100 * survey_gap
            scores["loss"] += abs(model_gap - survey_gap) / owning_spread
    return scores


def leaving_loss(cells: pd.DataFrame) -> dict:
    """The leaving-home backtest's error: the share living with their parents, its
    absolute error over how much the survey's cells differ."""
    weights = score_weights(cells)
    error = float(np.average(cells["home_err"].abs(), weights=weights))
    return {
        "home_bias_pp": float(100 * np.average(cells["home_err"], weights=weights)),
        "home_mae_pp": 100 * error,
        "home_loss": error / float(np.std(cells["home_survey"])),
    }


_BACKTESTS: dict = {}  # (data folder, country) -> its Backtest, kept between evaluations
_LEAVING: dict = {}  # (data folder, country) -> its LeavingHome
_HOUSEHOLD_SCORES: dict = {}  # (data folder, source, sample, preferences) -> its scores
_SURVEY_TABLES: dict = {}  # data folder -> the euro-area tables (backtest_eu.load_tables)


def evaluate(
    store: DataStore,
    preferences: dict,
    sample: int,
    workers: int,
    countries=COUNTRIES,
    tables: bool = True,
) -> dict:
    """Backtest scores at one set of preferences (Plan fields): per source and the
    loss."""
    by_source = {}
    household = {name: preferences[name] for name in HOUSEHOLD_PREFERENCES if name in preferences}
    held = tuple(sorted(household.items()))
    for iso3 in countries:
        kept = (str(store.folder), iso3, sample, held)
        if kept not in _HOUSEHOLD_SCORES:
            key = (str(store.folder), iso3)
            if key not in _BACKTESTS:  # built once: the same households at every evaluation
                _BACKTESTS[key] = Backtest(store, iso3, "actual")
            backtest = _BACKTESTS[key]
            cells = backtest.compare(backtest.run(sample, workers=workers, **household), MIN_MODEL)
            everyone = cells[cells["type"] == "all"] if "all" in set(cells["type"]) else cells
            _HOUSEHOLD_SCORES[kept] = source_loss(everyone, score_weights(everyone), everyone)
        by_source[iso3] = dict(_HOUSEHOLD_SCORES[kept])
        if iso3 in leaving.YOUNG_ADULTS:  # and leaving home, in the same country
            key = (str(store.folder), iso3)
            if key not in _LEAVING:
                _LEAVING[key] = leaving.LeavingHome(store, iso3)
            leaving_home = _LEAVING[key]
            cells = leaving_home.compare(
                leaving_home.run(LEAVING_SAMPLE, workers=workers, **preferences)
            )
            home = leaving_loss(cells)
            by_source[iso3].update(home)
            by_source[iso3]["loss"] += home["home_loss"]
    if tables:
        kept = (str(store.folder), TABLES, sample, held)
        if kept not in _HOUSEHOLD_SCORES:
            if store.folder not in _SURVEY_TABLES:  # the same object each time: its cells
                #                                     are kept
                _SURVEY_TABLES[store.folder] = backtest_eu.load_tables(store)
            survey_tables = _SURVEY_TABLES[store.folder]
            countries_there = sorted(set(survey_tables["iso3"]) - {"EA"})
            simulated, tables_by_country = backtest_eu.run(
                store, survey_tables, countries_there, workers=workers, **household
            )
            _HOUSEHOLD_SCORES[kept] = source_loss(
                backtest_eu.compare(simulated, tables_by_country)
            )
        by_source[TABLES] = dict(_HOUSEHOLD_SCORES[kept])
    loss = float(np.mean([scores["loss"] for scores in by_source.values()]))
    return {**preferences, "loss": loss, "by_source": by_source}


def score_weights(cells: pd.DataFrame) -> np.ndarray:
    """Household-backtest cells weigh by the smaller side's size (as backtest.score)."""
    return np.minimum(cells["n_model"], cells["n_survey"]).to_numpy()


def report(result: dict) -> None:
    print(
        "  ".join(f"{name} {result[name]:.4g}" for name in DIGITS)
        + f"  loss {result['loss']:.3f}  "
        + "  ".join(
            f"{source}: wealth {scores['wealth_bias']:+.2f}/{scores['wealth_mae']:.2f} "
            f"own {scores['own_bias_pp']:+.1f}/{scores['own_mae_pp']:.1f}pp"
            + (
                f" children gap {scores['children_gap_model_pp']:+.1f}"
                f" vs {scores['children_gap_survey_pp']:+.1f}pp"
                if "children_gap_model_pp" in scores
                else ""
            )
            + (
                f" at home {scores['home_bias_pp']:+.1f}/{scores['home_mae_pp']:.1f}pp"
                if "home_bias_pp" in scores
                else ""
            )
            for source, scores in result["by_source"].items()
        ),
        flush=True,
    )


def _line_search(run, grid, refinements: int, bounds) -> float:
    """Along one preference: the grid (stepping outward while the best point is on its
    edge), `refinements` points each halfway between the best point so far and its better
    neighbour, then the parabola's lowest point through the three points nearest the best
    (run too, if it is new)."""
    grid = sorted(set(grid))  # a point at a bound comes once
    for point in grid:
        run(point)
    step = grid[-1] - grid[-2] if len(grid) > 1 else 0.0
    while step > 0:  # the best point on the grid's edge: step outward
        points, losses = run.along()
        k = int(np.argmin(losses))
        outward = (
            points[k] - step if k == 0 else points[k] + step if k == len(points) - 1 else None
        )
        if outward is None or not bounds[0] <= outward <= bounds[1]:
            break
        run(outward)
    for _ in range(refinements):
        points, losses = run.along()
        k = int(np.argmin(losses))
        neighbours = [j for j in (k - 1, k + 1) if 0 <= j < len(points)]
        better = min(neighbours, key=lambda j: losses[j])
        run((points[k] + points[better]) / 2)
    points, losses = run.along()
    k = int(np.argmin(losses))
    best = points[k]
    if len(points) >= 3:  # the three points nearest the best (it on the edge at a bound)
        first = min(max(k - 1, 0), len(points) - 3)
        x, y = np.array(points[first : first + 3]), np.array(losses[first : first + 3])
        curvature, slope, _ = np.polyfit(x, y, 2)
        if curvature > 0:
            vertex = float(np.clip(-slope / (2 * curvature), *bounds))
            run(vertex)
            points, losses = run.along()
            best = points[int(np.argmin(losses))]
    return best


def estimate(
    store: DataStore,
    sample: int = 300,
    workers: int = 16,
    countries=COUNTRIES,
    tables: bool = True,
    patience: float = PATIENCE,
    independence_value: float = INDEPENDENCE_VALUE,
    owning_value_grid=OWNING_VALUE_GRID,
    owning_value_children_grid=OWNING_VALUE_CHILDREN_GRID,
    refinements: int = 1,
    evaluations: Path | None = None,
):
    """The best preferences, and every set's scores. From the best point of the grid of
    both values of owning (at the starting patience), along one preference at a time: the
    value of owning, its part for children, patience - then round again near where each
    now is, with half the steps, until none moves. evaluations: a
    file of evaluations (one JSON line each), reused where they are there and added to as
    they are made - the runs are deterministic, so a search stopped part way goes on where
    it was (the file must come from the same code, data and sample)."""
    results: dict = {}
    if evaluations is not None and Path(evaluations).exists():
        for line in Path(evaluations).read_text().splitlines():
            if line.strip():
                saved = json.loads(line)
                results[tuple(saved["key"])] = saved["result"]
    best = {
        "patience": patience,
        "owning_value": owning_value_grid[0],
        "owning_value_children": owning_value_children_grid[0],
        "independence_value": independence_value,
    }

    def evaluated(preferences: dict) -> dict:
        key = tuple(round(preferences[name], DIGITS[name]) for name in DIGITS)
        if key not in results:
            results[key] = evaluate(
                store, dict(zip(DIGITS, key)), sample, workers, countries, tables
            )
            if evaluations is not None:
                with open(evaluations, "a") as file:
                    file.write(json.dumps({"key": key, "result": results[key]}, default=float))
                    file.write("\n")
            report(results[key])
        return results[key]

    class Along:
        """Runs along one preference with the others held where they are best."""

        def __init__(self, name: str):
            self.name, self.held, self.points = name, dict(best), set()

        def at(self, point):
            return {**self.held, self.name: point}

        def __call__(self, point):
            point = round(point, DIGITS[self.name])
            self.points.add(point)
            evaluated(self.at(point))

        def along(self):
            points = sorted(self.points)
            return points, [evaluated(self.at(point))["loss"] for point in points]

    def search(name, grid, refinements_here):
        best[name] = _line_search(Along(name), grid, refinements_here, BOUNDS[name])

    def around(name, step):
        low, high = BOUNDS[name]
        return [max(best[name] - step, low), best[name], min(best[name] + step, high)]

    # the two values of owning stand in for each other (module docstring): start where
    # the coarse grid of both fits best
    start = min(
        (
            evaluated({**best, "owning_value": value, "owning_value_children": children})
            for value in owning_value_grid
            for children in owning_value_children_grid
        ),
        key=lambda result: result["loss"],
    )
    best["owning_value"] = start["owning_value"]
    best["owning_value_children"] = start["owning_value_children"]
    # a grid of one value says nothing of the scale: use the default grid's step
    steps = {
        name: (grid[1] - grid[0]) / 2
        for name, grid in (
            (
                "owning_value",
                owning_value_grid if len(owning_value_grid) > 1 else OWNING_VALUE_GRID,
            ),
            (
                "owning_value_children",
                owning_value_children_grid
                if len(owning_value_children_grid) > 1
                else OWNING_VALUE_CHILDREN_GRID,
            ),
        )
    }
    search("owning_value", around("owning_value", steps["owning_value"]), refinements)
    search(
        "owning_value_children", around("owning_value_children", steps["owning_value_children"]), 0
    )
    search("patience", [patience + step for step in PATIENCE_STEPS], 0)
    search("independence_value", around("independence_value", INDEPENDENCE_STEP), 0)
    # the preferences trade off against each other: go round again near where each now
    # is, with half the steps each time, until none moves
    steps = {name: step / 2 for name, step in steps.items()}
    steps["patience"] = PATIENCE_STEPS[-1] / 2
    steps["independence_value"] = INDEPENDENCE_STEP / 2
    for _ in range(EXTRA_PASSES):
        before = dict(best)
        for name, step in steps.items():
            search(name, around(name, step), 0)
        steps = {name: step / 2 for name, step in steps.items()}
        if all(abs(best[name] - before[name]) < 10 ** -DIGITS[name] for name in best):
            break
    winner = min(results, key=lambda key: results[key]["loss"])
    return dict(zip(DIGITS, winner)), [results[key] for key in sorted(results)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--countries", nargs="*", default=list(COUNTRIES))
    parser.add_argument("--no-tables", action="store_true", help="household backtests only")
    parser.add_argument("--patience", type=float, default=PATIENCE, help="where to start")
    parser.add_argument(
        "--independence-value", type=float, default=INDEPENDENCE_VALUE, help="where to start"
    )
    parser.add_argument("--owning-values", nargs="*", type=float, default=list(OWNING_VALUE_GRID))
    parser.add_argument(
        "--owning-values-children",
        nargs="*",
        type=float,
        default=list(OWNING_VALUE_CHILDREN_GRID),
    )
    parser.add_argument("--out")
    parser.add_argument(
        "--evaluations",
        type=Path,
        help="file of evaluations: reused where there, added to (to resume a search)",
    )
    args = parser.parse_args()
    store = DataStore(args.data) if args.data else DataStore()
    best, results = estimate(
        store,
        args.sample,
        args.workers,
        args.countries,
        not args.no_tables,
        args.patience,
        args.independence_value,
        args.owning_values,
        args.owning_values_children,
        evaluations=args.evaluations,
    )
    print("best: " + ", ".join(f"{name} {value:.4g}" for name, value in best.items()))
    if args.out:
        pd.DataFrame(
            [
                {
                    **{name: result[name] for name in DIGITS},
                    "loss": result["loss"],
                    "source": source,
                    **scores,
                }
                for result in results
                for source, scores in result["by_source"].items()
            ]
        ).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
