"""Compile life expectancy by education into econsim/params/mortality_education.csv.

People with less schooling die younger, and a household saving for a retirement it is
less likely to see saves less. The simulator scales each country's life table (UN, in
mortality.csv) for an adult's education, so the table reproduces these figures:

- Europe: Eurostat demo_mlexpecedu, life expectancy at 25 by sex and ISCED level (0-2,
  3-4, 5-8, and all), 2007-2017, for every country it covers. The education factors are
  taken relative to the country's own total, so the national average stays the UN's.
- US: Case & Deaton (2023), "Accounting for the widening mortality gap between American
  adults with and without a BA", Brookings Papers on Economic Activity, Fall: expected
  years of life between the 25th and 85th birthdays, with and without a BA, by sex, 1992
  and 2019 (the pandemic years left out): men with a BA 51.1 and 54.7, women 53.7 and
  56.2; the gaps to those without a BA 4.2 and 6.3 years (men), 1.6 and 3.8 (women).

    python tools/mortality_education.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/demo_mlexpecedu"
    "?format=JSON&age=Y25&unit=YR"
)
OUT = Path(__file__).resolve().parents[1] / "econsim" / "params" / "mortality_education.csv"
ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CY": "CYP", "CZ": "CZE", "DE": "DEU", "DK": "DNK",
    "EE": "EST", "EL": "GRC", "ES": "ESP", "FI": "FIN", "FR": "FRA", "HR": "HRV", "HU": "HUN",
    "IE": "IRL", "IT": "ITA", "LT": "LTU", "LU": "LUX", "LV": "LVA", "MT": "MLT", "NL": "NLD",
    "PL": "POL", "PT": "PRT", "RO": "ROU", "SE": "SWE", "SI": "SVN", "SK": "SVK", "NO": "NOR",
    "CH": "CHE", "IS": "ISL", "UK": "GBR", "LI": "LIE",
}  # fmt: skip
LEVEL = {
    "TOTAL": "total",
    "ED0-2": "below_upper_secondary",
    "ED3_4": "upper_secondary",
    "ED5-8": "tertiary",
}
SEX = {"M": "male", "F": "female"}
US = [  # sex, education, year, expected years from 25 to 85 (Case & Deaton 2023)
    ("male", "degree", 1992, 51.1),
    ("male", "no_degree", 1992, 51.1 - 4.2),
    ("male", "degree", 2019, 54.7),
    ("male", "no_degree", 2019, 54.7 - 6.3),
    ("female", "degree", 1992, 53.7),
    ("female", "no_degree", 1992, 53.7 - 1.6),
    ("female", "degree", 2019, 56.2),
    ("female", "no_degree", 2019, 56.2 - 3.8),
]
HEADER = (
    "# Life expectancy by education, for scaling each country's life table (econsim."
    "partners): measure e25 = years of life expected at 25 (Eurostat demo_mlexpecedu, "
    "by ISCED level, 2007-2017); e25_85 = years expected between the 25th and 85th "
    "birthdays (US: Case & Deaton 2023, Brookings Papers on Economic Activity, with and "
    "without a BA). tools/mortality_education.py\n"
)


def eurostat_rows(body: dict) -> list[tuple]:
    dimensions, sizes = body["id"], body["size"]
    categories = {k: list(body["dimension"][k]["category"]["index"]) for k in dimensions}
    strides = [1] * len(sizes)
    for j in range(len(sizes) - 2, -1, -1):
        strides[j] = strides[j + 1] * sizes[j + 1]
    rows = []
    for position, value in body["value"].items():
        key = {
            k: categories[k][(int(position) // strides[j]) % sizes[j]]
            for j, k in enumerate(dimensions)
        }
        iso3 = ISO3.get(key["geo"])
        if iso3 and key["sex"] in SEX and key["isced11"] in LEVEL:
            rows.append(
                (iso3, SEX[key["sex"]], LEVEL[key["isced11"]], int(key["time"]), "e25", value)
            )
    return rows


def main() -> None:
    with urllib.request.urlopen(URL, timeout=120) as response:
        body = json.load(response)
    rows = eurostat_rows(body) + [
        ("USA", sex, education, year, "e25_85", round(value, 1))
        for sex, education, year, value in US
    ]
    table = pd.DataFrame(rows, columns=["iso3", "sex", "education", "year", "measure", "value"])
    table = table.sort_values(["iso3", "sex", "education", "year"])
    with open(OUT, "w") as file:
        file.write(HEADER)
        table.to_csv(file, index=False)
    print(f"wrote {len(table)} rows to {OUT}")


if __name__ == "__main__":
    main()
