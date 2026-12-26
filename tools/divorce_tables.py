"""Compile how often married couples divorce into econsim/params/divorce.csv.

The rate is divorces a year per 1,000 married couples (the "refined" divorce rate: per
1,000 married people, each divorce ending one couple), by country and year.

- The US: the National Center for Family & Marriage Research (Bowling Green State
  University). Vital statistics per 1,000 married women for 1960, 1970 and 1980
  (FP-24-11, "Divorce: More than a Century of Change"; each divorce ends one couple,
  so per married woman is per couple), per 1,000 married people for 1990 (FP-25-24) and
  every year 2008-2024 from the ACS (Charting Marriage & Divorce, 2024: women and men).
- Europe: Eurostat divorces (demo_ndivind) over married couples, half of the married
  people (demo_pjanmarsta). Where a country does not report its married people for a year,
  the nearest year it does; where it never does, its crude divorce rate (per 1,000 people)
  over the married couples per 1,000 people of the countries that report them that year.

    python tools/divorce_tables.py
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from econdata.config import EUROSTAT_TO_ISO3  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "econsim" / "params" / "divorce.csv"
EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{}?{}"
US_RATES = {  # per 1,000 married couples (see above)
    1960: 9.2,
    1970: 14.9,
    1980: 22.6,
    1990: 19.0,
    2008: 19.4,
    2009: 18.0,
    2010: 18.3,
    2011: 18.6,
    2012: 18.6,
    2013: 17.5,
    2014: 16.6,
    2015: 16.1,
    2016: 15.9,
    2017: 15.3,
    2018: 14.9,
    2019: 14.7,
    2020: 13.3,
    2021: 13.4,
    2022: 13.6,
    2023: 13.4,
    2024: 13.3,
}
US_SOURCE = (
    "NCFMR: vital statistics 1960-1980 (FP-24-11), 1990 (FP-25-24), ACS 2008-2024 "
    "(Charting Marriage & Divorce 2024); linear between"
)


def eurostat_series(dataset: str, query: str) -> pd.DataFrame:
    """A Eurostat dataset as rows of region (Eurostat country code), year, value."""
    with urllib.request.urlopen(EUROSTAT.format(dataset, query), timeout=120) as response:
        data = json.load(response)
    region = {k: code for code, k in data["dimension"]["geo"]["category"]["index"].items()}
    time = {k: year for year, k in data["dimension"]["time"]["category"]["index"].items()}
    n_time = len(time)
    rows = [
        (
            region[(int(position) // n_time) % len(region)],
            int(time[int(position) % n_time]),
            value,
        )
        for position, value in data["value"].items()
    ]
    return pd.DataFrame(rows, columns=["region", "year", "value"])


def europe(countries: dict[str, str]) -> pd.DataFrame:
    divorces = eurostat_series("demo_ndivind", "format=JSON&lang=en&indic_de=DIV")
    crude = eurostat_series("demo_ndivind", "format=JSON&lang=en&indic_de=GDIVRT")
    married = eurostat_series("demo_pjanmarsta", "format=JSON&lang=en&sex=T&age=TOTAL&marsta=MAR")
    population = eurostat_series("demo_pjan", "format=JSON&lang=en&sex=T&age=TOTAL")
    shares = married.merge(population, on=["region", "year"], suffixes=("_married", "_all"))
    shares["couples_per_1000"] = shares["value_married"] / 2 / shares["value_all"] * 1000
    couples_per_1000_typical = shares.groupby("year")["couples_per_1000"].median()
    rows = []
    for region, iso3 in countries.items():
        own_divorces = divorces[divorces["region"] == region].set_index("year")["value"]
        own_crude = crude[crude["region"] == region].set_index("year")["value"]
        own_married = married[married["region"] == region].set_index("year")["value"]
        for year in sorted(set(own_divorces.index) | set(own_crude.index)):
            if len(own_married) and year in own_divorces.index:
                nearest = min(own_married.index, key=lambda known: abs(known - year))
                rate = own_divorces[year] / (own_married[nearest] / 2) * 1000
                how = (
                    "Eurostat demo_ndivind divorces / half the married (demo_pjanmarsta"
                    + (f", {nearest}" if nearest != year else "")
                    + ")"
                )
            elif year in own_crude.index and couples_per_1000_typical.size:
                known = couples_per_1000_typical.index
                nearest = min(known, key=lambda k: abs(k - year))
                rate = own_crude[year] / couples_per_1000_typical[nearest] * 1000
                how = (
                    "Eurostat crude divorce rate / married couples per 1,000 people of the "
                    f"reporting countries ({nearest}: {couples_per_1000_typical[nearest]:.0f})"
                )
            else:
                continue
            if rate == rate:
                rows.append((iso3, year, round(float(rate), 2), how))
    return pd.DataFrame(rows, columns=["iso3", "year", "rate", "source"])


def united_states() -> pd.DataFrame:
    years = np.arange(min(US_RATES), max(US_RATES) + 1)
    rates = np.interp(years, list(US_RATES), list(US_RATES.values()))
    return pd.DataFrame(
        {"iso3": "USA", "year": years, "rate": rates.round(2), "source": US_SOURCE}
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    housing = pd.read_csv(OUT.parent / "housing.csv", comment="#")
    kept = set(housing["iso3"].dropna()) - {"USA"}
    countries = {region: iso3 for region, iso3 in EUROSTAT_TO_ISO3.items() if iso3 in kept}
    table = pd.concat([united_states(), europe(countries)]).sort_values(["iso3", "year"])
    header = (
        "# Divorces a year per 1,000 married couples, by country and year "
        "(tools/divorce_tables.py; sources per row)\n"
    )
    with open(args.out, "w") as out:
        out.write(header)
        table.to_csv(out, index=False)
    print(table.groupby("iso3")["year"].agg(["min", "max", "count"]).to_string())


if __name__ == "__main__":
    main()
