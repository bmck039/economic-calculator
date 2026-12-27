"""Curated, sourced country parameters (econsim/params/*.csv).

These are policy rules and market levels that no statistics API publishes in a
comparable form: new-lease rents, existing-home prices, lending rules, transfer
taxes, health premiums, car costs, parental leave, pensions, US state taxes...
Every value carries a source and a quality grade (A official/statutory, B official
but approximated, C estimate). They ship with the code, so changing one does not
need a data rebuild.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .model import Sourced

PARAMS_FOLDER = Path(__file__).resolve().parent / "params"


def _number(x, default=float("nan")) -> float:
    try:
        number = float(x)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(number) else number


@lru_cache(maxsize=1)
def _housing() -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / "housing.csv", comment="#")


@lru_cache(maxsize=8)
def _wide(name: str) -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / f"{name}.csv").set_index("iso3")


@lru_cache(maxsize=1)
def household_sources() -> dict[str, tuple[str, str]]:
    sources = pd.read_csv(PARAMS_FOLDER / "household_sources.csv")
    return {row.param: (row.source, row.quality) for row in sources.itertuples()}


@lru_cache(maxsize=1)
def us_states() -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / "us_states.csv").set_index("state")


@lru_cache(maxsize=1)
def _us_standard_deduction() -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / "us_standard_deduction.csv", comment="#").set_index("year")


@lru_cache(maxsize=4096)
def _standard_deduction_from_table(year: int, married: bool) -> float:
    table = _us_standard_deduction()
    year = min(year, int(table.index.max()))
    return float(table.loc[year, "married" if married else "single"])


def us_standard_deduction(year: int, married: bool, income: float) -> float:
    """The US federal standard deduction in a tax year (USD of that year); before 1970,
    10% of income up to USD 1000."""
    if year < _first_standard_deduction_year():
        return min(0.1 * income, 1000.0)
    return _standard_deduction_from_table(year, married)


@lru_cache(maxsize=1)
def _first_standard_deduction_year() -> int:
    return int(_us_standard_deduction().index.min())


@lru_cache(maxsize=1)
def us_state_tax() -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / "us_state_tax.csv", keep_default_na=False).set_index(
        "state"
    )


def us_state_names() -> dict[str, str]:
    states = us_states()
    return {k: name for k, name in states["name"].items() if k != "US"}


def housing_item(iso3: str, key: str) -> Sourced | None:
    housing = _housing()
    row = housing[(housing["key"] == key) & (housing["iso3"] == iso3)]
    if row.empty:
        row = housing[(housing["key"] == key) & (housing["iso3"] == "*")]
    if row.empty:
        return None
    row = row.iloc[0]
    quality = str(row["quality"])
    return Sourced(
        float(row["value"]),
        str(row["unit"]),
        str(row["source"]),
        None if pd.isna(row["year"]) else str(int(row["year"])),
        quality == "C" or str(row["source"]).startswith("ESTIMATE"),
        quality,
        "" if pd.isna(row["note"]) else str(row["note"]),
    )


def lending(iso3: str) -> dict:
    table = _wide("lending")
    if iso3 not in table.index:
        return {}
    row = table.loc[iso3]
    rules = {
        k: (_number(value) if k not in ("dsti_basis", "source", "quality") else value)
        for k, value in row.items()
    }
    return rules


@dataclass(frozen=True)
class RentingRules:
    """How renting works in a country (renting.csv, written by tools/rent_research.py)."""

    elasticity: Sourced  # new-lease rent vs permanent income
    mover_scale: float  # renters' yearly moves vs the US at the same age
    tenure_discount: Sourced  # fraction a year a sitting tenant falls behind the rent index
    child_factors: Sourced  # value: (one child, two or more), new-lease rent vs no children


def renting(iso3: str) -> RentingRules | None:
    """The country's renting rules, or None where renting.csv has no row."""
    table = _wide("renting")
    if iso3 not in table.index:
        return None
    row = table.loc[iso3]
    quality = str(row["quality"])
    return RentingRules(
        elasticity=Sourced(
            _number(row["rent_elasticity"]), "elasticity", str(row["source"]), None, False, quality
        ),
        mover_scale=_number(row["mover_scale"], 1.0),
        tenure_discount=Sourced(
            _number(row["tenure_discount"]),
            "per year",
            str(row["tenure_source"]),
            None,
            False,
            quality,
        ),
        child_factors=Sourced(
            (_number(row["child_factor_one"]), _number(row["child_factor_two"])),
            "ratio",
            str(row["child_source"]),
            None,
            False,
            quality,
        ),
    )


def household(iso3: str) -> dict[str, float]:
    table = _wide("household")
    if iso3 not in table.index:
        return {}
    return {k: _number(value) for k, value in table.loc[iso3].items()}


def household_sourced(iso3: str, key: str, unit: str = "") -> Sourced | None:
    value = household(iso3).get(key, float("nan"))
    if value != value:
        return None
    source, quality = household_sources().get(key, ("", "C"))
    return Sourced(value, unit, source, "2025", quality == "C", quality)


def parse_rate_brackets(text: str) -> list[tuple[float, float]]:
    """'2:0;4:500' -> [(0.02, 0), (0.04, 500)] (rate %, lower threshold)."""
    brackets = []
    for part in str(text).split(";"):
        if part.strip():
            rate, threshold = part.split(":")
            brackets.append((float(rate) / 100, float(threshold)))
    return sorted(brackets, key=lambda x: x[1])


@lru_cache(maxsize=1)
def _student_debt() -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / "student_debt.csv")


def student_debt(iso3: str) -> dict[str, dict]:
    """Typical student debt at graduation by degree, for those who borrow (local money,
    in the stated year's prices). Only where borrowing is the norm and a national figure
    exists; elsewhere tuition is low and debt mostly small or absent."""
    debts = _student_debt()
    return {row["education"]: row for row in debts[debts["iso3"] == iso3].to_dict("records")}


@lru_cache(maxsize=1)
def _lending_history() -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / "lending_history.csv")


@lru_cache(maxsize=None)  # called for every purchase weighed: once per country and year
def lending_then(iso3: str, year: int) -> tuple[float, float, float]:
    """How a past year's lending differed from today's rules (lending_history.csv): the
    factor on today's minimum down payment (the average buyer's own share of the price
    then over in the table's latest year), the factor on today's term (the average term
    then over the latest), and a legal cap on the loan-to-value ratio (nan: none). Years
    after a country's table and countries without one: today's rules (1, 1, nan)."""
    table = _lending_history()
    rows = table[table["iso3"] == iso3].set_index("year")
    if year not in rows.index:
        return 1.0, 1.0, float("nan")
    row, latest = rows.loc[year], rows.dropna(subset=["loan_to_price"])
    down_factor = term_factor = 1.0
    if _number(row["loan_to_price"]) == _number(row["loan_to_price"]) and len(latest):
        last = latest.iloc[-1]
        down_factor = (100 - row["loan_to_price"]) / (100 - last["loan_to_price"])
        term_factor = row["term"] / last["term"]
    return float(down_factor), float(term_factor), _number(row["max_loan_to_value"])


ZERO_BRACKET_YEARS = range(1977, 1987)  # schedules with the standard deduction built in


@lru_cache(maxsize=1)
def _us_federal_brackets() -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / "us_federal_brackets.csv", comment="#")


@lru_cache(maxsize=1)
def _us_exemptions() -> pd.DataFrame:
    return pd.read_csv(PARAMS_FOLDER / "us_exemptions.csv", comment="#").set_index("year")


@dataclass(frozen=True)
class USFederalRules:
    """A past tax year's federal income tax (nominal USD of that year)."""

    brackets: list  # (rate as a fraction, taxable income over)
    exemption: float  # per person
    child_credit: float  # per child
    zero_bracket: bool  # the schedule includes the standard deduction as a 0% bracket


@lru_cache(maxsize=256)
def us_federal_rules(year: int, married: bool) -> USFederalRules | None:
    """The federal schedule of a past tax year (us_federal_brackets.csv, us_exemptions.csv);
    None for a year without one."""
    brackets = _us_federal_brackets()
    rows = brackets[
        (brackets["year"] == year) & (brackets["filing"] == ("married" if married else "single"))
    ]
    exemptions = _us_exemptions()
    if rows.empty or year not in exemptions.index:
        return None
    return USFederalRules(
        brackets=[(row.rate / 100, row.over) for row in rows.sort_values("over").itertuples()],
        exemption=float(exemptions.loc[year, "exemption"]),
        child_credit=float(exemptions.loc[year, "child_credit"]),
        zero_bracket=year in ZERO_BRACKET_YEARS,
    )
