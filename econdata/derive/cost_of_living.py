"""A cost-of-living index that prices what households cannot squeeze at what they actually
pay (cost_of_living.csv, and the cost-of-living real wages in real_wage_history.csv).

A consumer price index prices a fixed basket at constant quality. That is the right measure
of inflation, but not of what living costs when the cheaper version of a necessity stops
being available: when the stock of flats shifts to new, better-equipped ones, rents paid
rise faster than the CPI's rent for the same flat, and tenants cannot buy the old flat at
the old price. So the costs households have little control over (rent and owners' housing,
water and other dwelling services, energy, health, insurance) move here with what is
spent on them, which includes being pushed up the quality ladder: the costs of the home
per household (people living in smaller households is not a higher price; per person
where the number of households is not published), health and insurance per person.
What households can cut back on (food, clothing, transport, leisure, ...) keeps its price
index, because there a quality upgrade is a choice.

The index is chained each year, with last year's spending shares as weights:

    growth = sum over the costs households cannot squeeze of share x growth of spending
             per household (the home's costs) or per person (health, insurance) on it
           + share of everything else x growth of its price index

The price index of everything else comes from the national accounts: the price index of
all household spending less the share-weighted price indices of the costs above.

Caveats: spending per household on housing also grows when people choose a bigger home,
so this index overstates the cost of living by however much of that is a choice; and for
years after the national accounts end it moves with the CPI (flagged estimated).

Sources: OECD / Eurostat national accounts (household consumption by COICOP purpose), IMF
population, Eurostat LFS / US Census private households, World Bank CPI; US health care
from the BLS Consumer Expenditure Survey.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from econdata.config import COUNTRIES
from econdata.derive.context import DeriveContext

# COICOP purposes priced at what households spend per person on them
INFLEXIBLE_COSTS = {
    "CP041": "rent paid",
    "CP042": "owners' housing (imputed rent)",
    "CP044": "water and other dwelling services",
    "CP045": "electricity, gas and other fuels",
    "CP06": "health",
    "CP125": "insurance",
}

HEALTH = "CP06"
PER_HOME = {"CP041", "CP042", "CP044", "CP045", "CP04"}  # the home's costs: per household

COST_OF_LIVING_SOURCE = {
    "national_accounts": "OECD / Eurostat national accounts (household consumption by "
    "purpose), IMF population",
    "USA": "OECD national accounts (household consumption by purpose), IMF population; "
    "health: BLS Consumer Expenditure Survey",
}


def _by_year(rows: pd.DataFrame) -> dict[int, float]:
    rows = rows.dropna(subset=["year", "value"])
    return {int(year): float(value) for year, value in zip(rows["year"], rows["value"])}


def _us_health_per_household(context: DeriveContext) -> tuple[dict, dict]:
    """US health spending per person (USD a year) and as a share of all spending, by year
    (BLS CE). Persons per consumer unit is published to one decimal, so its linear trend
    stands in for it (a rounding step would otherwise move spending per person by 4%)."""
    rows = context.measure_for("us_health_spending", "USA")
    health, total, persons = (
        _by_year(rows[rows["statistic"] == statistic])
        for statistic in ("health", "total", "persons")
    )
    if len(persons) < 2:
        return {}, {}
    years = sorted(persons)
    slope, intercept = np.polyfit(years, [persons[year] for year in years], 1)
    per_person = {year: health[year] / (intercept + slope * year) for year in health}
    share = {year: health[year] / total[year] for year in health if total.get(year)}
    return per_person, share


HOUSING = {"CP041", "CP042"}

# housing, water, electricity and gas as one division: the housing cost of a country that
# publishes no detail (Switzerland), in place of CP041-CP045
HOUSING_DIVISION = "CP04"
HOUSING_DIVISION_PARTS = {"CP041", "CP042", "CP044", "CP045"}


def _latest_housing_year(consumption: pd.DataFrame) -> int:
    """The last year a source has both housing spending and its price index."""
    housing = consumption[consumption["category"].isin(HOUSING | {HOUSING_DIVISION})].dropna(
        subset=["year", "value"]
    )
    years_by_statistic = [
        set(housing.loc[housing["statistic"] == statistic, "year"].astype(int))
        for statistic in ("spending", "price_index")
    ]
    both = years_by_statistic[0] & years_by_statistic[1]
    return max(both) if both else 0


def _best_source(consumption: pd.DataFrame) -> pd.DataFrame:
    """The rows of the source (OECD or Eurostat) whose housing detail, with prices, reaches
    the latest year; OECD on a tie."""
    by_source = {
        source: rows for source, rows in consumption.groupby(consumption["source"].fillna(""))
    }
    best = max(
        by_source,
        key=lambda source: (_latest_housing_year(by_source[source]), source.startswith("OECD")),
    )
    return by_source[best]


def cost_of_living_index(context: DeriveContext, iso3: str) -> pd.DataFrame:
    """year, index (first year = 100), inflation_pct, the national accounts' price inflation
    of all household spending (price_inflation_pct: the same weights at constant quality),
    inflexible_share_pct and estimated for one country; empty without national accounts by
    purpose. The years run while housing is published with its price index."""
    consumption = context.measure_for("household_consumption", iso3)
    if consumption.empty:
        return pd.DataFrame()
    consumption = _best_source(consumption)
    spending = {
        category: _by_year(rows)
        for category, rows in consumption[consumption["statistic"] == "spending"].groupby(
            "category"
        )
    }
    prices = {
        category: _by_year(rows)
        for category, rows in consumption[consumption["statistic"] == "price_index"].groupby(
            "category"
        )
    }
    population_rows = context.measure_for("population", iso3).dropna(subset=["year", "value"])
    population = _by_year(population_rows)
    population_projected = {
        int(year) for year in population_rows.loc[population_rows["estimated"], "year"]
    }
    households = _by_year(context.measure_for("private_households", iso3))
    health_per_person, health_share = (
        _us_health_per_household(context) if iso3 == "USA" else ({}, {})
    )
    total_spending, total_prices = spending.get("TOTAL", {}), prices.get("TOTAL", {})
    years = sorted(
        year
        for year in total_spending
        if year - 1 in total_spending
        and {year, year - 1} <= total_prices.keys()
        and {year, year - 1} <= population.keys()
    )
    rows, index = [], 100.0
    for year in years:
        if not rows:
            rows.append(
                {"year": year - 1, "index": index, "inflation_pct": np.nan, "estimated": False}
            )
        elif rows[-1]["year"] != year - 1:
            break  # a gap: stop rather than chain across it
        costs = [
            category
            for category in INFLEXIBLE_COSTS
            if {year, year - 1} <= spending.get(category, {}).keys()
            and {year, year - 1} <= prices.get(category, {}).keys()
        ]
        has_division = {year, year - 1} <= spending.get(HOUSING_DIVISION, {}).keys() and {
            year,
            year - 1,
        } <= prices.get(HOUSING_DIVISION, {}).keys()
        if not HOUSING & set(costs) and has_division:
            costs = [category for category in costs if category not in HOUSING_DIVISION_PARTS] + [
                HOUSING_DIVISION
            ]
        if not (HOUSING | {HOUSING_DIVISION}) & set(costs):  # the detail ends before the total
            if len(rows) > 1:
                break
            rows = []  # not started yet: start where housing is published
            continue
        weight = {
            category: spending[category][year - 1] / total_spending[year - 1] for category in costs
        }
        price_growth = {
            category: prices[category][year] / prices[category][year - 1] for category in costs
        }
        per_home = {year, year - 1} <= households.keys()
        spending_growth = {
            category: (spending[category][year] / population[year])
            / (spending[category][year - 1] / population[year - 1])
            for category in costs
        }
        if per_home:  # the home's costs per household
            people_per_home_growth = (population[year] / households[year]) / (
                population[year - 1] / households[year - 1]
            )
            for category in PER_HOME & set(costs):
                spending_growth[category] *= people_per_home_growth
        flexible_weight = 1 - sum(weight.values())
        # the price index of all spending, less the costs above, is that of the rest
        flexible_price_growth = (
            total_prices[year] / total_prices[year - 1]
            - sum(weight[category] * price_growth[category] for category in costs)
        ) / flexible_weight
        if HEALTH in weight and {year, year - 1} <= health_per_person.keys() & health_share.keys():
            # US: what households pay for health care, at its share of what they spend
            rescale = (1 - health_share[year - 1]) / (1 - weight[HEALTH])
            weight = {category: share * rescale for category, share in weight.items()}
            weight[HEALTH] = health_share[year - 1]
            flexible_weight *= rescale
            spending_growth[HEALTH] = health_per_person[year] / health_per_person[year - 1]
        growth = (
            sum(weight[category] * spending_growth[category] for category in costs)
            + flexible_weight * flexible_price_growth
        )
        index *= growth
        rows.append(
            {
                "year": year,
                "index": index,
                "inflation_pct": 100 * (growth - 1),
                "price_inflation_pct": 100 * (total_prices[year] / total_prices[year - 1] - 1),
                "inflexible_share_pct": 100 * sum(weight.values()),
                "estimated": year in population_projected,
                "method": "" if per_home else "housing per person (households not published)",
            }
        )
    return pd.DataFrame(rows) if len(rows) > 1 else pd.DataFrame()


def _extended_with_cpi(context: DeriveContext, iso3: str, index: pd.DataFrame) -> pd.DataFrame:
    """The index moved on with the CPI for the years after the national accounts end, up to
    the CPI's latest year (flagged estimated)."""
    last = index.iloc[-1]
    rows = [index]
    level, year = float(last["index"]), int(last["year"])
    while year < context.latest_year:
        before, after = context.cpi(iso3, year), context.cpi(iso3, year + 1)
        if not before or not after:
            break
        level *= after / before
        year += 1
        rows.append(
            pd.DataFrame(
                [
                    {
                        "year": year,
                        "index": level,
                        "inflation_pct": 100 * (after / before - 1),
                        "estimated": True,
                        "method": "after the national accounts: CPI",
                    }
                ]
            )
        )
    return pd.concat(rows, ignore_index=True)


def derive_cost_of_living(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """cost_of_living.csv: per country and year, the cost-of-living index (first year =
    100), its inflation, the national accounts' price inflation (the same spending at
    constant quality) and the CPI's (% a year), the share of spending priced at what
    households pay, and the source."""
    parts = []
    for iso3 in COUNTRIES:
        index = cost_of_living_index(context, "CHE" if iso3 == "LIE" else iso3)
        if index.empty:
            continue
        index = _extended_with_cpi(context, "CHE" if iso3 == "LIE" else iso3, index)
        cpi_by_year = {year: context.cpi(iso3, year) for year in index["year"]}
        index["cpi_inflation_pct"] = [
            100 * (cpi_by_year[year] / context.cpi(iso3, year - 1) - 1)
            if cpi_by_year[year] and context.cpi(iso3, year - 1)
            else np.nan
            for year in index["year"]
        ]
        parts.append(
            index.assign(
                iso3=iso3,
                source=COST_OF_LIVING_SOURCE["USA" if iso3 == "USA" else "national_accounts"],
            )
        )
    if not parts:
        return pd.DataFrame()
    table = pd.concat(parts, ignore_index=True)
    if "method" not in table:
        table["method"] = ""
    columns = [
        "iso3",
        "year",
        "index",
        "inflation_pct",
        "price_inflation_pct",
        "cpi_inflation_pct",
        "inflexible_share_pct",
        "estimated",
        "method",
        "source",
    ]
    return table[columns].astype({"year": int})


def cost_of_living_by_country(long: pd.DataFrame, context: DeriveContext) -> dict:
    """iso3 -> {year: index} (the table above, for deflating wages)."""
    table = derive_cost_of_living(long, context)
    if table.empty:
        return {}
    return {
        iso3: dict(zip(rows["year"].astype(int), rows["index"]))
        for iso3, rows in table.groupby("iso3")
    }
