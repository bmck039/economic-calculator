"""Inheritances and large gifts a household receives, for the backtests.

The chances by age and degree, and the amounts' spread, come from the US Survey of
Consumer Finances (inheritances.csv: receipts 2002-2021, amounts in years of the average
wage). What can be left depends on how much the generation that leaves it holds, and
that differs by country: in each country an inheritance is the US amount scaled by its
estate ratio - the median net wealth of households aged 75 and over (the generation
whose estates are passed on) in years of the country's average wage, over the same ratio
in the US. Both come from the same survey tables (the ECB HFCS, Spain's and Finland's own
surveys, and the SCF in the HFCS layout), averaged over the waves; the US average is over
the SCF waves of the receipts (2004-2022). The chances stay the US's: they follow the
parents' deaths, much alike in rich countries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .assumptions import DOWN_PAYMENT_HELP_CHANCE, DOWN_PAYMENT_HELP_SHARE

INHERITANCE_DECILES = ("p10", "p25", "p50", "p75", "p90")
INHERITANCE_SHARES = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
US_RECEIPT_WAVES = (2004, 2022)  # SCF waves around the receipts the amounts come from
ESTATE_AGE_BAND = "75+"
THOUSAND = 1000.0
_GROUPS: dict = {}  # (id of the table, degree) -> (the table, its arrays)


def inheritances_drawn(
    random: np.random.Generator,
    table: pd.DataFrame,
    degree: int,
    ages: np.ndarray,
    scale: float = 1.0,
) -> list[tuple[int, float]]:
    """Inheritances (and large gifts) a household receives at these ages: each year's
    chance for its age and degree (SCF), and an amount drawn from that group's deciles
    (log-linear between them, in years of the average wage) times the country's scale."""
    key = (id(table), degree)
    # the table's arrays for the group, once (kept with the table, so an id reused by
    # another table is not mistaken for it)
    if key not in _GROUPS or _GROUPS[key][0] is not table:
        group = table[table["degree"] == degree]
        _GROUPS[key] = (
            table,
            (
                group["age_from"].to_numpy(),
                group["age_to"].to_numpy(),
                group["annual_chance"].to_numpy(float),
                np.log(group[list(INHERITANCE_DECILES)].to_numpy(float)),
                {},  # age -> its band, filled as ages come
            ),
        )
    starts, ends, chances, amounts, band_of_age = _GROUPS[key][1]
    received = []
    for age, draw in zip(ages.tolist(), random.random(len(ages)).tolist()):
        if age not in band_of_age:  # the first band holding this age (None: none)
            bands = np.flatnonzero((starts <= age) & (ends >= age))
            band_of_age[age] = int(bands[0]) if len(bands) else None
        band = band_of_age[age]
        if band is None or draw >= chances[band]:
            continue
        share = random.uniform(0.05, 0.95)  # the tails beyond the deciles are not kept
        amount = float(np.exp(np.interp(share, INHERITANCE_SHARES, amounts[band])))
        received.append((int(age), scale * amount))
    return received


def down_payment_help_drawn(random: np.random.Generator, estate_scale: float) -> float:
    """The share of a first home's up-front costs family will pay (Plan.down_payment_help):
    DOWN_PAYMENT_HELP_SHARE with chance DOWN_PAYMENT_HELP_CHANCE (US first-time buyers),
    scaled as inheritances are by what older households own in the country, at most all
    of it. The household knows it: parents tell."""
    helped = random.random() < DOWN_PAYMENT_HELP_CHANCE
    return min(DOWN_PAYMENT_HELP_SHARE * estate_scale, 1.0) if helped else 0.0


def average_wage(history: pd.DataFrame, country_data, year: int) -> float:
    """The country's average annual wage in that year's money: the data year's, moved by
    the history's wage index (held at its ends outside it)."""
    wages = history[history["series"] == "wage"].set_index("year")["value"]
    base = int(str(country_data.average_wage.year or country_data.data_year)[:4])
    base = base if base in wages.index else int(wages.index.max())
    year = min(max(int(year), int(wages.index.min())), int(wages.index.max()))
    return country_data.average_wage.value * wages[year] / wages[base]


def estate_ratio(tables: pd.DataFrame, history: pd.DataFrame, country_data, waves=None) -> float:
    """Median net wealth of households aged 75+, in years of the average wage of the
    survey's income year, averaged over the waves (all, or those from waves[0] to
    waves[1]). nan without such a table."""
    rows = tables[
        (tables["table"] == "A3")
        & (tables["group"] == "Age of RP")
        & (tables["row"] == ESTATE_AGE_BAND)
    ]
    if waves is not None:
        rows = rows[rows["wave"].between(*waves)]
    reference = tables[(tables["table"] == "REF") & (tables["indicator"] == "income_year_mid")]
    income_year = reference.set_index("wave")["value"].to_dict()
    ratios = [
        row.value
        * THOUSAND
        / average_wage(history, country_data, income_year.get(row.wave, row.wave))
        for row in rows.itertuples(index=False)
    ]
    return float(np.mean(ratios)) if ratios else float("nan")


def estate_scales(store, countries) -> dict[str, float]:
    """Each country's inheritances relative to the US's: its estate ratio over the US's
    (1 where a country has no 75+ table)."""
    from .backtest_eu import load_tables  # the backtests' own tables

    us_ratio = estate_ratio(
        load_tables(store, us=True),
        pd.read_csv(store.folder / "us_history.csv"),
        store.country("USA"),
        US_RECEIPT_WAVES,
    )
    tables = load_tables(store)
    history = pd.read_csv(store.folder / "eu_history.csv")
    scales = {"USA": 1.0}
    for iso3 in countries:
        if iso3 == "USA":
            continue
        ratio = estate_ratio(
            tables[tables["iso3"] == iso3],
            history[history["iso3"] == iso3],
            store.country(iso3),
        )
        scales[iso3] = ratio / us_ratio if ratio == ratio and us_ratio > 0 else 1.0
    return scales
