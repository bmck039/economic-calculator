"""The preference estimator's search and loss (econsim.estimate), on made-up losses."""

import numpy as np
import pandas as pd
import pytest

from econsim import estimate


def _fake_evaluate(best, calls):
    def evaluate(store, preferences, sample, workers, countries, tables):
        calls.append(tuple(preferences.values()))
        loss = (
            300 * (preferences["patience"] - best["patience"]) ** 2
            + (preferences["owning_value"] - best["owning_value"]) ** 2
            + (preferences["owning_value_children"] - best["owning_value_children"]) ** 2
        )
        return {
            **preferences,
            "loss": loss,
            "by_source": {
                "USA": {
                    "loss": loss,
                    "wealth_bias": 0.0,
                    "wealth_mae": 0.0,
                    "own_bias_pp": 0.0,
                    "own_mae_pp": 0.0,
                }
            },
        }

    return evaluate


@pytest.mark.parametrize(
    "best_owning_value, best_children", [(0.35, 0.15), (0.9, 0.55)]
)  # inside the grids, beyond them
def test_search_finds_every_preference(monkeypatch, best_owning_value, best_children):
    best = {
        "patience": 0.968,
        "owning_value": best_owning_value,
        "owning_value_children": best_children,
    }
    calls = []
    monkeypatch.setattr(estimate, "evaluate", _fake_evaluate(best, calls))
    found, results = estimate.estimate(None, patience=0.96)
    assert found["owning_value"] == pytest.approx(best_owning_value, abs=0.03)
    assert found["owning_value_children"] == pytest.approx(best_children, abs=0.03)
    assert found["patience"] == pytest.approx(0.968, abs=0.003)
    assert len(calls) == len(set(calls)) == len(results)  # no set run twice
    assert len(calls) <= 20


def _cells():
    return pd.DataFrame(
        {
            "wealth_survey": [1.0, 3.0, 5.0],
            "income": [1.0, 1.0, 1.0],
            "own_survey": [0.4, 0.5, 0.6],
            "wealth_err": [0.5, -0.5, 0.5],
            "own_err": [0.05, -0.05, 0.05],
            "n_model": [50, 50, 100],
            "n_survey": [100, 100, 100],
            "own_gap_model": [0.02, 0.04, np.nan],
            "own_gap_survey": [0.10, 0.06, 0.08],
        }
    )


def test_errors_weigh_by_how_much_the_survey_differs():
    scores = estimate.source_loss(_cells())
    assert scores["loss"] == pytest.approx(
        0.5 / np.std([1, 3, 5]) + 0.05 / np.std([0.4, 0.5, 0.6])
    )
    assert scores["own_bias_pp"] == pytest.approx(100 * 0.05 / 3)


def test_families_owning_more_counts_where_both_sides_measure_it():
    cells = _cells()
    without = estimate.source_loss(cells)
    scores = estimate.source_loss(cells, family_cells=cells)
    # the cells with both gaps (equal weights): model +3 points, survey +8
    assert scores["children_gap_model_pp"] == pytest.approx(3.0)
    assert scores["children_gap_survey_pp"] == pytest.approx(8.0)
    assert scores["loss"] - without["loss"] == pytest.approx(0.05 / np.std([0.4, 0.5, 0.6]))
