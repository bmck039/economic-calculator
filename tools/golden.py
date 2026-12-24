"""Exact-results check for refactoring: run a fixed set of plans and compare every number.

    python -m tools.golden save     record today's results (econ_data/golden/)
    python -m tools.golden check    re-run and compare with what was recorded

A refactor that is meant to change nothing must pass `check` with no differences. The
plans cover every country, US states, the career model, job loss, owners, US citizens
abroad, the backtest's history path and the saving check. Results depend on the built data,
so they are kept next to it (not in git); `save` again after a deliberate model change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from econsim.engine import simulate, to_display
from econsim.model import Earner, JobLoss, Plan

DEFAULT_COUPLE = (Earner(30), Earner(30))


def plans(store) -> dict[str, tuple[Plan, str | None]]:
    """name -> (plan, US state)."""
    out: dict[str, tuple[Plan, str | None]] = {}
    for iso3, _ in store.countries():  # every country, default couple
        out[f"{iso3}:default"] = (Plan(iso3, DEFAULT_COUPLE), None)
        out[f"{iso3}:young"] = (Plan(iso3, (Earner(23), Earner(23))), None)
    for st in ("CA", "MS", "TX", "NY", "MA"):
        out[f"USA-{st}:default"] = (Plan("USA", DEFAULT_COUPLE, state=st), st)
    variants = {
        "p75_degrees": dict(
            earners=(
                Earner(28, "p75", education="tertiary"),
                Earner(28, "p75", education="tertiary"),
            )
        ),
        "p25_no_kids": dict(
            earners=(Earner(35, "p25"), Earner(35, "p25")), child_ages=(None, None)
        ),
        "one_earner": dict(earners=(Earner(30), Earner(30, works=False))),
        "job_loss": dict(job_loss=JobLoss(earner=0, age=36, months=12)),
        "protect": dict(
            job_loss=JobLoss(earner=1, age=33, months=9),
            protect_savings=True,
            consumption="budget",
        ),
        "own_home": dict(earners=(Earner(45), Earner(45)), own_home=True),
        "single": dict(single=True),
        "budget": dict(consumption="budget"),
        "early_retire": dict(retirement_age=60, spend_down=False),
        "no_career": dict(career_model=False, job_market="now"),
        "outlooks": dict(
            wage_outlook="trend",
            home_outlook="trend",
            rate_outlook="history",
            price_outlook="flat",
        ),
        "gift_inherit": dict(family_gift=40_000.0, inheritance=150_000.0),
        "rent_own": dict(rent=1500.0, buy_house_age=None),
        "glide_off": dict(glide_path=False, equity_share=0.8),
    }
    for iso3 in ("USA", "DEU", "GBR", "NLD", "FRA", "CHE", "IRL", "DNK", "CAN", "HUN"):
        for name, options in variants.items():
            options = dict(options)
            earners = options.pop("earners", DEFAULT_COUPLE)
            out[f"{iso3}:{name}"] = (Plan(iso3, earners, **options), None)
    for iso3 in ("DEU", "FRA", "GBR", "ESP"):  # US citizens abroad
        out[f"{iso3}:us_citizens"] = (
            Plan(iso3, DEFAULT_COUPLE, us_citizens=True, us_employer=True),
            None,
        )
    return out


def run(store) -> dict[str, pd.DataFrame]:
    us = store.us_params()
    results = {}
    for name, (plan, state) in plans(store).items():
        country_data = store.country(plan.country, state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = simulate(plan, country_data, us)
        years = result.years.copy()
        # what the app shows: real, intl$ - covers to_display
        display = to_display(result, country_data, True, "intl$")
        for column in ("net_worth", "saving", "net_income"):
            years[f"display:{column}"] = display[column]
        years.attrs = {}
        meta = {
            "events": result.events,
            "warnings": result.warnings,
            "summary": {
                k: value
                for k, value in result.summary.items()
                if isinstance(value, (int, float, str, bool, type(None)))
            },
        }
        results[name] = (years, json.loads(json.dumps(meta, default=float)))
    # the backtest's history path (start in a past year, real prices since)
    from econsim.backtest import Backtest

    backtest = Backtest(store)
    simulated = backtest.run(60, waves=(1989, 2010), workers=4)
    results["backtest:sims"] = (
        simulated.sort_values(list(simulated.columns)).reset_index(drop=True),
        {},
    )
    # the saving check's population
    from econsim.calibrate import population_saving

    for iso3 in ("USA", "DEU", "ITA"):
        country_data = store.country(iso3)
        result = population_saving(country_data, us if iso3 == "USA" else None)
        results[f"calibrate:{iso3}"] = (
            pd.DataFrame(result["cells"], columns=["age", "pct", "kids", "rate"]).astype(str),
            {"rate": result["rate"]},
        )
    return results


def _fingerprint(store) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(store.folder).glob("*.csv")):
        if path.name.startswith("fetch_log"):
            continue
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def compare(saved: pd.DataFrame, now: pd.DataFrame, relative_tolerance: float = 1e-9) -> list[str]:
    diffs = []
    if list(saved.columns) != list(now.columns):
        diffs.append(f"columns differ: {sorted(set(saved.columns) ^ set(now.columns))}")
    if len(saved) != len(now):
        return diffs + [f"rows {len(saved)} vs {len(now)}"]
    for column in [column for column in saved.columns if column in now.columns]:
        x, y = saved[column], now[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            saved_values, now_values = x.to_numpy(float), y.to_numpy(float)
            bad = ~(
                np.isclose(saved_values, now_values, rtol=relative_tolerance, atol=1e-6)
                | (np.isnan(saved_values) & np.isnan(now_values))
            )
            if bad.any():
                i = int(np.argmax(bad))
                diffs.append(
                    f"{column}: {int(bad.sum())} values, e.g. row {i}: {saved_values[i]} vs "
                    f"{now_values[i]}"
                )
        elif not x.astype(str).equals(y.astype(str)):
            diffs.append(f"{column}: text differs")
    return diffs


def main() -> int:
    from econsim.data import DataStore

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["save", "check"])
    args = parser.parse_args()
    store = DataStore()
    out = Path(store.folder) / "golden"
    results = run(store)
    if args.action == "save":
        out.mkdir(exist_ok=True)
        for name, (table, meta) in results.items():
            table.to_pickle(out / f"{name.replace(':', '__')}.pkl")
            (out / f"{name.replace(':', '__')}.json").write_text(json.dumps(meta, indent=1))
        (out / "FINGERPRINT").write_text(_fingerprint(store))
        print(f"saved {len(results)} results to {out}")
        return 0
    if (out / "FINGERPRINT").read_text() != _fingerprint(store):
        print("the data changed since the results were saved - save again first")
        return 2
    n_bad = 0
    for name, (table, meta) in results.items():
        base = out / name.replace(":", "__")
        old = pd.read_pickle(f"{base}.pkl")
        diffs = compare(old, table)
        old_meta = json.loads(Path(f"{base}.json").read_text())
        if old_meta != meta:
            diffs.append("events / warnings / summary differ")
        if diffs:
            n_bad += 1
            print(f"{name}:\n  " + "\n  ".join(diffs[:8]))
    print(f"{len(results) - n_bad} of {len(results)} identical")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
