"""What actually happened, year by year: the environment for backtesting the simulation.

A History replaces the simulation's forecasts with realised values from a start year:
consumer prices (and each cost category's own price), economy-wide real wages, home prices,
rents, the mortgage rate for new loans, market returns, deposit rates and unemployment.
Backtests (econsim.backtest) start households in a past survey year and compare what the
model then predicts with what the same birth years held in later surveys.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

BOND_DURATION = 7.0  # a 10-year bond fund's return ~ yield + duration x fall in yield


@dataclass
class History:
    year0: int
    years: list  # calendar years covered, from year0
    inflation: list  # CPI change year t -> t + 1
    wage_real: list  # economy-wide real wage change t -> t + 1
    home_real: list  # real home-price change t -> t + 1
    rent_real: list  # real rent change t -> t + 1
    mortgage_rate: list  # % for new 30-year loans in year t
    equity: list  # % nominal total return in year t
    bond: list  # % nominal return of 10-year bonds in year t
    cash: list  # % on money-market / bills in year t
    deposit: list  # % banks paid on savings deposits in year t
    unemployment_factor: list  # national unemployment in t vs the data year
    bond_yield: list = field(default_factory=list)  # % 10-year government yield in year t
    # how heavily pay was taxed in year t vs the data year: income taxes and social
    # contributions, average rates (US: BEA; Europe: Eurostat national accounts; before
    # a series starts: its first year)
    income_tax_factor: list = field(default_factory=list)
    payroll_tax_factor: list = field(default_factory=list)
    relative_price: dict = field(default_factory=dict)  # key -> price relative to the CPI, by t
    #                                           (1 at year0)
    relative_price_level: dict = field(default_factory=dict)  # key -> (price / CPI) in year0
    #                                                vs the data year (levels back then)
    wage_level: float = 1.0  # real wages in year0 vs the data year
    home_level: float = 1.0  # real home prices in year0 vs the data year
    rent_level: float = 1.0  # real rents in year0 vs the data year
    cpi_level: float = 1.0  # CPI in year0 vs the data year
    cpi_by_year: dict = field(default_factory=dict)  # year -> CPI, the whole series (to
    #                                           move any year's money to year0's)
    missing: list = field(default_factory=list)  # series with no value in year0: the run
    #                                           keeps their level at the data year's
    # what households saw before year0 (yearly averages over TRAILING_YEARS): what they
    # could expect from then on
    trailing_inflation: float = float("nan")
    trailing_wage_real: float = float("nan")
    trailing_home_real: float = float("nan")
    trailing_rent_real: float = float("nan")

    def n(self) -> int:
        return len(self.inflation)

    def expected(self, n_years: int = 0) -> "History":
        """What a household could expect in year0: the levels of that year; prices, wages,
        home prices and rents moving as they had over the years before (home prices and
        rents for that many years ahead, then with inflation); rates, returns and
        unemployment staying where they were (no hindsight). n_years: how many years
        it plans for (at least the history's own)."""
        n_years = max(n_years, len(self.years))
        n_changes = n_years - (len(self.years) - self.n())

        def constant(value: float, n: int) -> list:
            return [value if value == value else float("nan")] * n

        def first(values: list) -> float:
            return values[0] if values else float("nan")

        def for_a_while(value: float, n: int) -> list:
            """A trend households carry on for as long as the past they drew it from
            (TRAILING_YEARS), then prices that keep pace with inflation."""
            value = value if value == value else float("nan")
            return [value if k < TRAILING_YEARS else 0.0 for k in range(n)]

        return History(
            year0=self.year0,
            years=list(range(self.year0, self.year0 + n_years)),
            inflation=constant(self.trailing_inflation, n_changes),
            wage_real=constant(self.trailing_wage_real, n_changes),
            home_real=for_a_while(self.trailing_home_real, n_changes),
            rent_real=for_a_while(self.trailing_rent_real, n_changes),
            mortgage_rate=constant(first(self.mortgage_rate), n_years),
            equity=constant(float("nan"), n_years),
            bond=constant(float("nan"), n_years),
            cash=constant(first(self.cash), n_years),
            deposit=constant(first(self.deposit), n_years),
            unemployment_factor=constant(first(self.unemployment_factor), n_years),
            bond_yield=constant(first(self.bond_yield), n_years),
            income_tax_factor=constant(first(self.income_tax_factor), n_years),
            payroll_tax_factor=constant(first(self.payroll_tax_factor), n_years),
            relative_price={k: [1.0] * n_years for k in self.relative_price},
            relative_price_level=dict(self.relative_price_level),
            wage_level=self.wage_level,
            home_level=self.home_level,
            rent_level=self.rent_level,
            cpi_level=self.cpi_level,
            cpi_by_year=self.cpi_by_year,
            missing=list(self.missing),
            trailing_inflation=self.trailing_inflation,
            trailing_wage_real=self.trailing_wage_real,
            trailing_home_real=self.trailing_home_real,
            trailing_rent_real=self.trailing_rent_real,
        )

    def expected_in(self, t: int, n_years: int = 0) -> "History":
        """What a household could expect in year0 + t: what happened until then, and from
        then on what it could see that year (as `expected` at year0: the trends of the
        TRAILING_YEARS before - the years before year0 as the history recorded them - and
        that year's rates)."""
        outlook = self.expected(n_years)
        if t <= 0:
            return outlook

        def trend(values: list, before: float) -> float:
            seen = [value for value in values[max(t - TRAILING_YEARS, 0) : t] if value == value]
            years_before = max(TRAILING_YEARS - t, 0) if before == before else 0
            if not seen and not years_before:
                return float("nan")
            return (sum(seen) + before * years_before) / (len(seen) + years_before)

        def changes(name: str, value: float, for_a_while: bool = False) -> list:
            happened = list(getattr(self, name)[:t])
            ahead = len(getattr(outlook, name)) - len(happened)
            if for_a_while:
                return happened + [value if k < TRAILING_YEARS else 0.0 for k in range(ahead)]
            return happened + [value] * ahead

        def rates(name: str) -> list:
            happened = list(getattr(self, name))
            n = len(getattr(outlook, name))
            if not happened:
                return list(getattr(outlook, name))
            now = happened[min(t, len(happened) - 1)]
            return _padded(happened[: t + 1][:n], now, n)

        inflation = trend(self.inflation, self.trailing_inflation)
        return replace(
            outlook,
            inflation=changes("inflation", inflation),
            wage_real=changes("wage_real", trend(self.wage_real, self.trailing_wage_real)),
            home_real=changes(
                "home_real", trend(self.home_real, self.trailing_home_real), for_a_while=True
            ),
            rent_real=changes(
                "rent_real", trend(self.rent_real, self.trailing_rent_real), for_a_while=True
            ),
            mortgage_rate=rates("mortgage_rate"),
            equity=list(self.equity[:t]) + outlook.equity[t:],
            bond=list(self.bond[:t]) + outlook.bond[t:],
            cash=rates("cash"),
            deposit=rates("deposit"),
            unemployment_factor=rates("unemployment_factor"),
            bond_yield=rates("bond_yield"),
            income_tax_factor=rates("income_tax_factor"),
            payroll_tax_factor=rates("payroll_tax_factor"),
            relative_price={
                key: _padded(values[: t + 1], values[min(t, len(values) - 1)], len(ahead))
                for key, values in self.relative_price.items()
                for ahead in (outlook.relative_price[key],)
            },
            trailing_inflation=inflation,
        )

    def at(self, name: str, t: int, default=None):
        values = getattr(self, name)
        return values[t] if 0 <= t < len(values) else default


def _series(table: pd.DataFrame, name: str) -> pd.Series:
    rows = table[table["series"] == name]
    return pd.Series(rows["value"].to_numpy(float), index=rows["year"].to_numpy(int))


TRAILING_YEARS = 10  # the past households extrapolate from


def _trailing_growth(series: pd.Series, year0: int) -> float:
    """Average yearly growth over the TRAILING_YEARS to year0 (fewer where the series
    starts later; nan without two years)."""
    series = series.dropna()
    years = [y for y in series.index if year0 - TRAILING_YEARS <= y <= year0]
    if len(years) < 2 or not series[min(years)] > 0:
        return float("nan")
    first_year, last_year = min(years), max(years)
    return float((series[last_year] / series[first_year]) ** (1 / (last_year - first_year)) - 1)


def _relative_rates(rates: pd.Series, years: list, data_year: int) -> list:
    """A rate in each year vs the data year's (1 without the series; before it starts,
    its first year's)."""
    rates = rates.dropna()
    if rates.empty:
        return [1.0] * len(years)
    base = rates[data_year] if data_year in rates.index else rates[rates.index.max()]
    first_year = int(rates.index.min())
    return [
        float(rates[y] / base)
        if y in rates.index
        else float(rates[first_year] / base)
        if y < first_year
        else 1.0
        for y in years
    ]


def from_table(
    table: pd.DataFrame,
    year0: int,
    data_year: int,
    end: Optional[int] = None,
    iso3: Optional[str] = None,
) -> History:
    """us_history.csv / eu_history.csv -> History from year0 to `end` (default: the last
    complete year). data_year: the year the country's levels (budget, rents, prices) are
    from. iso3: the country, for tables with several (eu_history.csv)."""
    if iso3 is not None and "iso3" in table:
        table = table[table["iso3"] == iso3]
    cpi = _series(table, "cpi")
    end = int(cpi.index.max()) if end is None else min(end, int(cpi.index.max()))
    years = list(range(year0, end + 1))
    wage = _series(table, "wage") / cpi
    home_prices, rent = _series(table, "hpi") / cpi, _series(table, "rent") / cpi
    mortgage_rate_30_year, yield_10_year = _series(table, "mortgage30"), _series(table, "y10")
    equity_return, bill_return = _series(table, "equity_return"), _series(table, "tbill_return")
    bill_rate_3_month = _series(table, "tbill3m")
    deposit_rate = _series(table, "deposit_savings")
    unemployment = _series(table, "unemployment")
    # savings deposits before FDIC's series (2021-): the share of the bill rate they paid
    both = [
        y
        for y in deposit_rate.index
        if y in bill_rate_3_month.index and bill_rate_3_month[y] > 0.5
    ]
    pass_through = (
        float(np.median([deposit_rate[y] / bill_rate_3_month[y] for y in both])) if both else 0.3
    )

    def change(series: pd.Series, year: int) -> float:
        return (
            float(series[year + 1] / series[year] - 1)
            if year in series.index and year + 1 in series.index
            else np.nan
        )

    def relative_to_data_year(series: pd.Series) -> float:
        series = series.dropna()
        if series.empty or year0 not in series.index:
            return 1.0
        base_year = data_year if data_year in series.index else int(series.index.max())
        level = float(series[year0] / series[base_year])
        return level if level == level and level > 0 else 1.0

    pairs = years[:-1]
    history = History(
        year0=year0,
        years=years,
        inflation=[change(cpi, y) for y in pairs],
        wage_real=[change(wage, y) for y in pairs],
        home_real=[change(home_prices, y) for y in pairs],
        rent_real=[change(rent, y) for y in pairs],
        mortgage_rate=[float(mortgage_rate_30_year.get(y, np.nan)) for y in years],
        equity=[float(equity_return.get(y, np.nan)) for y in years],
        bond=[
            float(yield_10_year[y - 1] + BOND_DURATION * (yield_10_year[y - 1] - yield_10_year[y]))
            if y in yield_10_year.index and y - 1 in yield_10_year.index
            else np.nan
            for y in years
        ],
        cash=[float(bill_return.get(y, np.nan)) for y in years],
        deposit=[
            float(deposit_rate[y])
            if y in deposit_rate.index
            else float(bill_rate_3_month.get(y, np.nan)) * pass_through
            for y in years
        ],
        unemployment_factor=[
            float(
                unemployment[y]
                / unemployment[
                    data_year if data_year in unemployment.index else int(unemployment.index.max())
                ]
            )
            if y in unemployment.index
            else 1.0
            for y in years
        ],
        bond_yield=[float(yield_10_year.get(y, np.nan)) for y in years],
        income_tax_factor=_relative_rates(_series(table, "income_tax_rate"), years, data_year),
        payroll_tax_factor=_relative_rates(_series(table, "payroll_tax_rate"), years, data_year),
        wage_level=relative_to_data_year(wage),
        home_level=relative_to_data_year(home_prices),
        rent_level=relative_to_data_year(rent),
        cpi_level=relative_to_data_year(cpi),
        cpi_by_year={int(year): float(value) for year, value in cpi.dropna().items()},
        missing=[
            name
            for name, series in (("wage", wage), ("hpi", home_prices), ("rent", rent))
            if year0 not in series.dropna().index
        ],
        trailing_inflation=_trailing_growth(cpi, year0),
        trailing_wage_real=_trailing_growth(wage, year0),
        trailing_home_real=_trailing_growth(home_prices, year0),
        trailing_rent_real=_trailing_growth(rent, year0),
    )
    keys = sorted({x[4:] for x in table["series"].unique() if str(x).startswith("cpi:")})
    for k in keys:
        index = _series(table, f"cpi:{k}")
        if index.empty or year0 not in index.index:
            continue
        relative = (index / cpi).dropna()
        if year0 not in relative.index:
            continue
        relative_by_year = [
            float(relative[y] / relative[year0]) if y in relative.index else np.nan for y in years
        ]
        for i in range(1, len(relative_by_year)):  # a missing year: as the year before
            if relative_by_year[i] != relative_by_year[i]:
                relative_by_year[i] = relative_by_year[i - 1]
        history.relative_price[k] = relative_by_year
        history.relative_price_level[k] = relative_to_data_year(relative)
    return history


def _padded(kept: list, now: float, n_years: int) -> list:
    """What happened until year t, then that year's value to n_years in all (the history
    may end before year t: its last value)."""
    return kept + [now] * max(n_years - len(kept), 0)
