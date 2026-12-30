"""Fetch the share of young adults living with their parents into
econsim/params/with_parents_eu.csv, and the share of adults living in a couple by age
into econsim/params/couples_census_eu.csv.

Europe's wealth survey counts households by the age of their reference person, so a
cohort's households in a later wave include those its members formed on leaving their
parents' home in between - many, where young adults stay at home into their thirties.
The survey-table backtest (econsim.backtest_eu) starts those at home where Eurostat found
them and lets each decide when to leave.

Measure: Eurostat, EU-SILC, ilc_lvps08 - the share of persons living with at least one
parent (PB160/PB170), by age band, both sexes, every European country, 2003 on. The
bands kept: 25-29 and 25-34; 30-34 is worked out from the two as twice 25-34 less 25-29
(the two five-year bands taken as equally large).

Those at home pair up as their cohort's adults did: the share of persons living in a
couple (married, registered or consensual), by five-year age band, in the censuses of
2001 (cens_01nhfst: private households, married plus consensual unions), 2011
(cens_11fs_r3) and 2021 (cens_21fe_r2), every European country (Eurostat census hub).

    python tools/with_parents.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from econdata.clients import EU_EUROSTAT_CODES, eurostat  # noqa: E402
from econdata.fetch import CachedFetcher  # noqa: E402

OUT = ROOT / "econsim" / "params" / "with_parents_eu.csv"
COUPLES_OUT = ROOT / "econsim" / "params" / "couples_census_eu.csv"
SOURCE = "Eurostat ilc_lvps08 (EU-SILC), both sexes"
# census -> (dataset, filters, the family statuses that are couples)
CENSUSES = {
    2001: (
        "cens_01nhfst",
        {"sex": ["T"], "wstatus": ["POP"], "hhstatus": ["TOTAL", "MAR", "CSU"]},
        ("MAR", "CSU"),
    ),
    2011: ("cens_11fs_r3", {"sex": ["T"], "hhstatus": ["TOTAL", "CPL"]}, ("CPL",)),
    2021: (
        "cens_21fe_r2",
        {"sex": ["T"], "isced11": ["TOTAL"], "hhstatus": ["TOTAL", "CPL"]},
        ("CPL",),
    ),
}
FIVE_YEAR_BAND = 5


def main() -> None:
    fetcher = CachedFetcher(ROOT / "econ_data" / ".cache")
    table = eurostat(
        fetcher,
        "ilc_lvps08",
        required={"sex": ["T"], "unit": ["PC"], "age": ["Y25-29", "Y25-34"]},
        countries=EU_EUROSTAT_CODES,
    )
    table = table.dropna(subset=["value"])
    shares = table.pivot_table(index=["iso3", "time"], columns="age", values="value")
    rows = []
    for (iso3, year), row in shares.iterrows():
        young, all_band = row.get("Y25-29"), row.get("Y25-34")
        if young == young and young is not None:
            rows.append((iso3, int(year), 25, 29, young / 100, SOURCE))
        if all(value == value and value is not None for value in (young, all_band)):
            older = min(max(2 * all_band - young, 0.0), 100.0) / 100
            rows.append((iso3, int(year), 30, 34, older, SOURCE + ", 2 x 25-34 less 25-29"))
    out = pd.DataFrame(
        rows, columns=["iso3", "year", "age_from", "age_to", "share", "source"]
    ).sort_values(["iso3", "year", "age_from"])
    out.to_csv(OUT, index=False, float_format="%.4f")
    print(f"wrote {len(out)} rows, {out['iso3'].nunique()} countries -> {OUT}")
    couples = couples_in_censuses(fetcher)
    couples.to_csv(COUPLES_OUT, index=False, float_format="%.4f")
    print(f"wrote {len(couples)} rows, {couples['iso3'].nunique()} countries -> {COUPLES_OUT}")


def couples_in_censuses(fetcher: CachedFetcher) -> pd.DataFrame:
    """The share of each five-year age band living in a couple, census by census."""
    rows = []
    for year, (dataset, filters, couple_codes) in CENSUSES.items():
        table = eurostat(fetcher, dataset, required=filters, countries=EU_EUROSTAT_CODES)
        bands = table[table["age"].str.fullmatch(r"Y\d+-\d+")]
        counts = bands.pivot_table(
            index=["iso3", "age"], columns="hhstatus", values="value", aggfunc="sum"
        )
        for (iso3, age), row in counts.iterrows():
            age_from, age_to = (int(part) for part in age[1:].split("-"))
            if age_to - age_from + 1 != FIVE_YEAR_BAND or not row.get("TOTAL"):
                continue
            couple = sum(row.get(code, 0.0) for code in couple_codes)
            source = f"Eurostat {dataset} (census {year}), persons in a couple"
            rows.append((iso3, year, age_from, age_to, couple / row["TOTAL"], source))
    return pd.DataFrame(
        rows, columns=["iso3", "year", "age_from", "age_to", "share", "source"]
    ).sort_values(["iso3", "year", "age_from"])


if __name__ == "__main__":
    main()
