"""Measure how much more home owners take for their children (assumptions.OWNER_CHILD_FACTOR)
and how much more often couples with children own (econsim.estimate's target).

From the wealth-survey microdata the data build keeps (econ_data/scf_households and
shiw_households): married couples, head aged 25-55, weighted.

- Home value: owners only, log home value on log income, children at home (one; two or
  more), 10-year age bands and survey years. The factors are exp(coefficient); the
  standard errors come from 100 bootstrap draws.
- Owning: all couples, owning on log income, children, 5-year age bands, degree and
  survey years (a linear probability).

The HFCS tables give home values by household size only, mixed with age (two-person
households are mostly older couples), so they cannot measure this at the same income.

    python tools/owner_child_factors.py [--data econ_data]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

AGES = (25, 55)
BOOTSTRAP_DRAWS = 100
SURVEYS = {"USA": ("scf_households", "income"), "ITA": ("shiw_households", "disposable_income")}


def _couples(data: Path, survey: str, income: str) -> pd.DataFrame:
    households = pd.read_parquet(data / f"{survey}.parquet")
    couples = households[
        (households["married"] == 1)
        & households["age"].between(*AGES)
        & (households[income] > 1000)
    ].copy()
    couples["one"] = (couples["kids"] == 1).astype(float)
    couples["two"] = (couples["kids"] >= 2).astype(float)
    couples["log_income"] = np.log(couples[income])
    couples["owner"] = (
        couples["owner"] == 1 if "owner" in couples else couples["houses"] > 1000
    ).astype(float)
    return couples


def _fit(rows: pd.DataFrame, outcome: np.ndarray, controls: list[pd.DataFrame]) -> np.ndarray:
    columns = pd.concat([rows[["log_income", "one", "two"]], *controls], axis=1)
    columns.insert(0, "constant", 1.0)
    root_weights = np.sqrt(rows["wgt"].to_numpy())
    coefficients, *_ = np.linalg.lstsq(
        columns.to_numpy(float) * root_weights[:, None], outcome * root_weights, rcond=None
    )
    return coefficients[1:4]  # income, one child, two or more


def _dummies(values: pd.Series, prefix: str) -> pd.DataFrame:
    return pd.get_dummies(values, prefix=prefix, drop_first=True, dtype=float)


def home_factors(couples: pd.DataFrame, random: np.random.Generator) -> dict:
    owners = couples[(couples["owner"] == 1) & (couples["houses"] > 1000)].reset_index(drop=True)
    log_home = np.log(owners["houses"].to_numpy(float))

    def fitted(rows, outcome):
        return _fit(
            rows,
            outcome,
            [_dummies(rows["age"] // 10, "age"), _dummies(rows["year"], "year")],
        )

    income, one, two = fitted(owners, log_home)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        index = random.integers(0, len(owners), len(owners))
        draws.append(fitted(owners.iloc[index].reset_index(drop=True), log_home[index])[1:])
    errors = np.std(draws, axis=0)
    return {
        "owners": len(owners),
        "income_elasticity": round(float(income), 2),
        "one_child": round(float(np.exp(one)), 3),
        "two_or_more": round(float(np.exp(two)), 3),
        "standard_errors": tuple(round(float(error), 3) for error in errors),
    }


def owning_gaps(couples: pd.DataFrame) -> dict:
    _, one, two = _fit(
        couples,
        couples["owner"].to_numpy(float),
        [
            _dummies(couples["age"] // 5, "age"),
            _dummies(couples["year"], "year"),
            _dummies(couples["edcl"], "degree"),
        ],
    )
    return {
        "one_child_pp": round(100 * float(one), 1),
        "two_or_more_pp": round(100 * float(two), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="econ_data")
    args = parser.parse_args()
    random = np.random.default_rng(0)
    for iso3, (survey, income) in SURVEYS.items():
        couples = _couples(Path(args.data), survey, income)
        print(iso3, "home value:", home_factors(couples, random))
        print(iso3, "owning:", owning_gaps(couples))


if __name__ == "__main__":
    main()
