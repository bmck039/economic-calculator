"""What actually happened, year by year: the environment for backtesting the simulation.

A History replaces the simulation's forecasts with realised values from a start year:
consumer prices (and each cost category's own price), economy-wide real wages, home prices,
rents, the mortgage rate for new loans, market returns, deposit rates and unemployment.
Backtests (econsim.backtest) start households in a past survey year and compare what the
model then predicts with what the same birth years held in later surveys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    relative_price: dict = field(default_factory=dict)  # key -> price relative to the CPI, by t
    #                                           (1 at year0)
    relative_price_level: dict = field(default_factory=dict)  # key -> (price / CPI) in year0
    #                                                vs the data year (levels back then)
    wage_level: float = 1.0  # real wages in year0 vs the data year
    home_level: float = 1.0  # real home prices in year0 vs the data year
    rent_level: float = 1.0  # real rents in year0 vs the data year
    cpi_level: float = 1.0  # CPI in year0 vs the data year

    def n(self) -> int:
        return len(self.inflation)

    def at(self, name: str, t: int, default=None):
        values = getattr(self, name)
        return values[t] if 0 <= t < len(values) else default


def _series(table: pd.DataFrame, name: str) -> pd.Series:
    rows = table[table["series"] == name]
    return pd.Series(rows["value"].to_numpy(float), index=rows["year"].to_numpy(int))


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
        wage_level=relative_to_data_year(wage),
        home_level=relative_to_data_year(home_prices),
        rent_level=relative_to_data_year(rent),
        cpi_level=relative_to_data_year(cpi),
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
