"""Compile the UN's life tables into econsim/params/mortality.csv (for widowhood).

The UN World Population Prospects 2024 publishes abridged life tables for every country,
by sex, for every year 1950-2023 (WPP2024_Life_Table_Abridged_Medium_1950-2023.csv.gz,
~145 MB). The simulator needs only the death rates (mx) of adults, for its countries,
so this keeps ages 15 and over, every fifth year (1950, 1955, ... 2020) and the latest,
and writes them as one small table that ships with the code (the yearly chance of dying
is read off it, linear between the years kept).

    python tools/mortality_tables.py \
        --life-tables WPP2024_Life_Table_Abridged_Medium_1950-2023.csv.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

URL = (
    "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/"
    "WPP2024_Life_Table_Abridged_Medium_1950-2023.csv.gz"
)
OUT = Path(__file__).resolve().parents[1] / "econsim" / "params" / "mortality.csv"
YEARS_KEPT = 5  # every fifth year, and the latest
FIRST_AGE = 15


def compile_table(life_tables: Path, countries: list[str]) -> pd.DataFrame:
    table = pd.read_csv(
        life_tables,
        usecols=["ISO3_code", "Time", "Sex", "AgeGrpStart", "mx"],
        dtype={"ISO3_code": str},
    )
    table = table[table["ISO3_code"].isin(countries) & table["Sex"].isin(["Male", "Female"])]
    latest = int(table["Time"].max())
    table = table[(table["Time"] % YEARS_KEPT == 0) | (table["Time"] == latest)]
    table = table[table["AgeGrpStart"] >= FIRST_AGE]
    return (
        table.rename(
            columns={"ISO3_code": "iso3", "Time": "year", "Sex": "sex", "AgeGrpStart": "age_from"}
        )
        .assign(sex=lambda frame: frame["sex"].str.lower(), mx=lambda frame: frame["mx"].round(6))
        .sort_values(["iso3", "sex", "year", "age_from"])
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--life-tables", required=True, help=f"the downloaded file ({URL})")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    housing = pd.read_csv(OUT.parent / "housing.csv", comment="#")
    countries = sorted(set(housing["iso3"].dropna()))
    table = compile_table(Path(args.life_tables), countries)
    header = (
        "# Adult death rates (mx: deaths per person-year) by country, sex, 5-year age group "
        "(from age_from) and year: UN World Population Prospects 2024, abridged life tables "
        "(medium variant, estimates 1950-2023), every fifth year and 2023. "
        "tools/mortality_tables.py\n"
    )
    Path(args.out).write_text(header + table.to_csv(index=False))
    print(f"{len(table)} rows, {table['iso3'].nunique()} countries -> {args.out}")


if __name__ == "__main__":
    main()
