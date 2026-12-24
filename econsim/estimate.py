"""Patience (assumptions.PATIENCE), estimated once for every country on the backtests.

Saving is not tuned per country: it comes out of the life-cycle plan (econsim.consumption)
given each household's own income, costs, rates and risks. The one preference that sets
how much any household is willing to give up now for later - patience, the discount
factor beta (risk aversion fixed at assumptions.RISK_AVERSION) - is chosen here: the
value at which real households, started from past wealth surveys and run through what
actually happened (econsim.backtest, variant "actual"), end up with the wealth the same
birth cohorts reported in later waves. The loss is the mean over countries of the
median-wealth error (years of the cohort's median wages, absolute, cells weighted by
size); countries count equally, so the larger survey does not decide alone.

    python -m econsim.estimate [--data econ_data] [--grid 0.94 0.95 ...] [--sample 300]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .backtest import COUNTRIES, Backtest, score
from .data import DataStore

GRID = (0.94, 0.96, 0.98)
MIN_MODEL = 25  # simulated households in a cell (the survey side keeps its 40)


def evaluate(store: DataStore, patience: float, sample: int, workers: int, countries) -> dict:
    """Backtest scores at one patience: per country and the loss."""
    by_country = {}
    for iso3 in countries:
        backtest = Backtest(store, iso3, "actual")
        cells = backtest.compare(
            backtest.run(sample, workers=workers, patience=patience), min_model=MIN_MODEL
        )
        by_country[iso3] = score(
            cells[cells["type"] == "all"] if "all" in set(cells["type"]) else cells
        )
    loss = float(np.mean([scores["wealth_mae"] for scores in by_country.values()]))
    return {"patience": patience, "loss": loss, "by_country": by_country}


def report(result: dict) -> None:
    print(
        f"patience {result['patience']:.4f}  loss {result['loss']:.3f}  "
        + "  ".join(
            f"{iso3}: wealth bias {scores['wealth_bias']:+.2f} mae {scores['wealth_mae']:.2f} "
            f"own bias {scores['own_bias_pp']:+.1f}pp"
            for iso3, scores in result["by_country"].items()
        ),
        flush=True,
    )


def estimate(
    store: DataStore,
    grid=GRID,
    sample: int = 600,
    workers: int = 16,
    countries=COUNTRIES,
    refinements: int = 2,
):
    """The grid's scores, then `refinements` more points, each halfway between the best
    point so far and its better neighbour; the best patience is the parabola through the
    best point and its neighbours."""
    results = {}

    def run(patience: float) -> None:
        patience = round(patience, 4)
        if patience not in results:
            results[patience] = evaluate(store, patience, sample, workers, countries)
            report(results[patience])

    for patience in grid:
        run(patience)
    for _ in range(refinements):
        points = sorted(results)
        best = min(points, key=lambda point: results[point]["loss"])
        k = points.index(best)
        neighbours = [points[j] for j in (k - 1, k + 1) if 0 <= j < len(points)]
        better = min(neighbours, key=lambda point: results[point]["loss"])
        run((best + better) / 2)
    points = sorted(results)
    losses = np.array([results[point]["loss"] for point in points])
    k = int(losses.argmin())
    patience = points[k]
    if 0 < k < len(points) - 1:
        x, y = np.array(points[k - 1 : k + 2]), losses[k - 1 : k + 2]
        curvature, slope, _ = np.polyfit(x, y, 2)
        if curvature > 0:
            patience = float(np.clip(-slope / (2 * curvature), x[0], x[-1]))
    return patience, [results[point] for point in points]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--grid", nargs="*", type=float, default=list(GRID))
    parser.add_argument("--sample", type=int, default=600)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--countries", nargs="*", default=list(COUNTRIES))
    parser.add_argument("--out")
    args = parser.parse_args()
    store = DataStore(args.data) if args.data else DataStore()
    patience, results = estimate(store, args.grid, args.sample, args.workers, args.countries)
    print(f"best patience: {patience:.4f}")
    if args.out:
        pd.DataFrame(
            [
                {"patience": result["patience"], "loss": result["loss"], "country": iso3, **scores}
                for result in results
                for iso3, scores in result["by_country"].items()
            ]
        ).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
