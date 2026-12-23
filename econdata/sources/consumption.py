"""What households spend, by purpose, for a cost-of-living index that prices the costs
households cannot squeeze at what they actually pay (derive/cost_of_living.py).

* household_consumption: household final consumption expenditure by COICOP purpose,
  current prices (national currency) and its price index (the national accounts' deflator,
  built from the same quality-adjusted prices as the CPI): OECD Table 5 for OECD members,
  Eurostat nama_10_co3_p3 for the other EU members.
* population: IMF World Economic Outlook (with projections, flagged estimated), to put
  spending per person.
* us_health_spending: US health spending per household from the BLS Consumer Expenditure
  Survey (out of pocket, health insurance premiums included). US national accounts count
  what Medicare, Medicaid and employers' insurance pay as household spending on health,
  which is not what households pay; elsewhere the national accounts' figure is out of
  pocket.

Annual.
"""

from __future__ import annotations

import pandas as pd

from econdata.clients import (
    EU_EUROSTAT_CODES,
    eurostat,
    fred,
    imf_datamapper,
    imf_publication_years,
    oecd,
)
from econdata.config import COUNTRIES, OECD_MEMBERS
from econdata.fetch import CachedFetcher, FetchError
from econdata.tidy import frame

# COICOP purposes kept: the total, the costs households have little control over, and the
# housing division as a whole (CP04: housing, water, electricity, gas), the only housing
# figure some countries publish (Switzerland)
CONSUMPTION_PURPOSES = ["CP04", "CP041", "CP042", "CP044", "CP045", "CP06", "CP125"]

CONSUMPTION_TABLE_DIMENSIONS = [
    "FREQ",
    "REF_AREA",
    "SECTOR",
    "COUNTERPART_SECTOR",
    "TRANSACTION",
    "INSTR_ASSET",
    "ACTIVITY",
    "EXPENDITURE",
    "UNIT_MEASURE",
    "PRICE_BASE",
    "TRANSFORMATION",
    "TABLE_IDENTIFIER",
]

# OECD price base -> statistic: current prices (V) and the deflator, rebased (DR)
OECD_PRICE_BASES = {"V": "spending", "DR": "price_index"}

# Eurostat unit -> statistic: current prices, million national currency (CP_MNAC) and the
# price index, 2015 = 100, national currency (PD15_NAC)
EUROSTAT_UNITS = {"CP_MNAC": "spending", "PD15_NAC": "price_index"}

CONSUMPTION_NOTE = (
    "Household final consumption on the territory, by COICOP purpose (imputed rent of "
    "owner-occupiers included; insurance at its service charge, premiums less claims)."
)


def _consumption_rows(rows: pd.DataFrame, source: str) -> pd.DataFrame:
    rows = rows.assign(
        unit=rows["statistic"].map({"spending": "national currency", "price_index": "index"}),
        category=rows["category"].replace({"_T": "TOTAL"}),
    )
    return frame(
        rows,
        measure="household_consumption",
        frequency="A",
        source=source,
        comparability_note=CONSUMPTION_NOTE,
    )


def household_consumption_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Household consumption by purpose, current prices and deflator (OECD Table 5, COICOP
    1999), OECD members."""
    table = oecd(
        fetcher,
        "OECD.SDD.NAD,DSD_NAMAIN10@DF_TABLE5_T501",
        CONSUMPTION_TABLE_DIMENSIONS,
        {
            "FREQ": ["A"],
            "REF_AREA": sorted(iso3 for iso3 in COUNTRIES if iso3 in OECD_MEMBERS),
            "SECTOR": ["S14"],
            "EXPENDITURE": ["_T"] + CONSUMPTION_PURPOSES,
            "PRICE_BASE": list(OECD_PRICE_BASES),
        },
        since,
        version="1.0",
    )
    table = table[table["PRICE_BASE"].isin(OECD_PRICE_BASES)]
    if table.empty:
        raise FetchError("OECD Table 5: no household consumption rows")
    multiplier = 10 ** pd.to_numeric(table.get("UNIT_MULT", 0), errors="coerce").fillna(0)
    rows = pd.DataFrame(
        {
            "iso3": table["REF_AREA"],
            "period": table["TIME_PERIOD"],
            "value": pd.to_numeric(table["OBS_VALUE"], errors="coerce")
            * multiplier.where(table["PRICE_BASE"] == "V", 1),
            "statistic": table["PRICE_BASE"].map(OECD_PRICE_BASES),
            "category": table["EXPENDITURE"],
            "series": "DF_TABLE5_T501:" + table["EXPENDITURE"],
        }
    )
    return _consumption_rows(rows, "OECD national accounts (Table 5)")


def household_consumption_eurostat(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Household consumption by purpose, current prices and price index (Eurostat
    nama_10_co3_p3), European countries: the only source for the EU members outside the
    OECD, and for Norway, Czechia and Ireland, which OECD Table 5 lacks or has without price
    indices; derive/cost_of_living.py picks the source per country."""
    table = eurostat(
        fetcher,
        "nama_10_co3_p3",
        required={"unit": list(EUROSTAT_UNITS)},
        optional={"coicop": ["TOTAL"] + CONSUMPTION_PURPOSES},
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    table = table[table["coicop"].isin(["TOTAL"] + CONSUMPTION_PURPOSES)]
    if table.empty:
        raise FetchError("nama_10_co3_p3: no household consumption rows")
    millions = table["unit"].map({"CP_MNAC": 1e6, "PD15_NAC": 1.0})
    rows = pd.DataFrame(
        {
            "iso3": table["iso3"],
            "period": table["time"],
            "value": table["value"] * millions,
            "statistic": table["unit"].map(EUROSTAT_UNITS),
            "category": table["coicop"],
            "series": "nama_10_co3_p3:" + table["coicop"],
        }
    )
    return _consumption_rows(rows, "Eurostat national accounts (nama_10_co3_p3)")


def population_imf(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Population, millions (IMF World Economic Outlook, LP); projection years flagged."""
    rows = imf_datamapper(fetcher, "LP")
    try:
        first_projection_year = imf_publication_years(fetcher).get("LP")
    except FetchError:
        first_projection_year = None
    if first_projection_year:
        rows["estimated"] = rows["period"].astype(int) >= first_projection_year
    if since:
        rows = rows[rows["period"].astype(int) >= since]
    return frame(
        rows.assign(series="LP"),
        measure="population",
        statistic="persons",
        frequency="A",
        unit="million",
        source="IMF World Economic Outlook (DataMapper)",
    )


US_HEALTH_SPENDING_SERIES = {  # BLS CE, all consumer units (FRED ids)
    "health": "CXUHEALTHLB0101M",  # health care, out of pocket incl. insurance premiums
    "total": "CXUTOTALEXPLB0101M",  # all spending
    "persons": "CXU980010LB0101M",  # average persons per consumer unit (one decimal)
}


def health_spending_us_ce(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """US health spending and all spending per consumer unit (USD a year), and persons per
    consumer unit (BLS Consumer Expenditure Survey, all consumer units)."""
    parts = []
    for statistic, series_id in US_HEALTH_SPENDING_SERIES.items():
        rows = fred(fetcher, series_id)
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "USA",
                    "period": rows["date"].str[:4],
                    "value": rows["value"],
                    "statistic": statistic,
                    "unit": "persons" if statistic == "persons" else "USD/year",
                    "series": series_id,
                }
            )
        )
    rows = pd.concat(parts, ignore_index=True)
    if since:
        rows = rows[rows["period"].astype(int) >= since]
    return frame(
        rows,
        measure="us_health_spending",
        household_type="all consumer units",
        frequency="A",
        source="BLS CE (via FRED)",
        comparability_note="What households pay: out of pocket and their share of health "
        "insurance premiums, not what employers or Medicare pay.",
    )
