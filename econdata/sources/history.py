"""History: what prices, rates and returns did year by year (US, Europe)."""

from __future__ import annotations

import io
import logging
import zipfile

import pandas as pd

from econdata.clients import _annual
from econdata.fetch import CachedFetcher, FetchError, is_zip
from econdata.sources.spending import US_CPI_PARTS, cpi_series
from econdata.tidy import frame

log = logging.getLogger("econ")


FAMA_FRENCH_US = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
)


# Annual US history for backtests (what actually happened): CPI and its parts, home prices,
# rents, mortgage and market rates, deposit rates, returns, wages, unemployment.
US_HISTORY = {
    "cpi": "CPIAUCSL",
    "hpi": "CSUSHPISA",
    "rent": "CUSR0000SEHA",
    "mortgage30": "MORTGAGE30US",
    "tbill3m": "TB3MS",
    "y10": "GS10",
    "deposit_savings": "SNDR",
    "wage": "AHETPI",
    "unemployment": "UNRATE",
    # older series that carry the ones above further back (spliced in derive_us_history)
    "wage_manufacturing": "AHEMAN",  # production workers in manufacturing, 1939-
    "hpi_fhfa": "USSTHPI",  # FHFA all-transactions index, 1975-
    "rent_unadjusted": "CUUR0000SEHA",  # CPI rent of primary residence, 1914-
    # how heavily pay was taxed (derive_us_history: average rates, 1959-)
    "federal_personal_taxes": "W055RC1",  # federal personal current taxes
    "personal_income": "PI",
    "social_insurance": "A061RC1",  # contributions for government social insurance
    "wages_and_salaries": "A576RC1",
}


FAMA_FRENCH_EUROPE = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Europe_3_Factors_CSV.zip"
)


def french_annual(fetcher: CachedFetcher, url: str, label: str) -> dict[int, tuple[float, float]]:
    """Kenneth French data library: year -> (market minus risk-free, risk-free), % (USD)."""
    body = fetcher.get(url, label=label, validate=is_zip, timeout=120)
    archive = zipfile.ZipFile(io.BytesIO(body))
    text = archive.open(archive.namelist()[0]).read().decode("latin-1")
    annual_part = text[text.index("Annual Factors") :]
    out = {}
    for line in annual_part.splitlines()[2:]:
        fields = [x.strip() for x in line.split(",")]
        if len(fields) >= 5 and fields[0].isdigit():
            out[int(fields[0])] = (float(fields[1]), float(fields[4]))
    return out


# household sector (S14_S15) national accounts: taxes on income and social contributions
# paid, and the compensation of employees received (derive_eu_history: their ratios)
EU_TAX_ITEMS = {("PAID", "D5"): "income_taxes", ("PAID", "D61"): "social_contributions"}
EU_PAY_ITEM = ("RECV", "D1")


def tax_history_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Taxes on income and social contributions households paid, and the pay employees
    received, year by year (Eurostat nasa_10_nf_tr, 1995-): how heavily pay was taxed in
    the past, for backtests."""
    from econdata.clients import EU_EUROSTAT_CODES, eurostat

    table = eurostat(
        fetcher,
        "nasa_10_nf_tr",
        {"unit": ["CP_MNAC"], "sector": ["S14_S15"]},
        {"direct": ["PAID", "RECV"], "na_item": ["D5", "D61", "D1"]},
        since=None,
        countries=EU_EUROSTAT_CODES,
    )
    names = {**EU_TAX_ITEMS, EU_PAY_ITEM: "compensation_of_employees"}
    table["statistic"] = [
        names.get((direct, item)) for direct, item in zip(table["direct"], table["na_item"])
    ]
    table = table.dropna(subset=["statistic"])
    return frame(
        pd.DataFrame(
            {
                "iso3": table["iso3"],
                "statistic": table["statistic"],
                "period": table["time"],
                "value": table["value"],
                "series": "nasa_10_nf_tr",
            }
        ),
        measure="tax_history_eu",
        frequency="A",
        unit="million national currency",
        source="Eurostat national accounts (nasa_10_nf_tr)",
    )


US_HOUSEHOLDS = "TTLHH"  # FRED: total US households (Census CPS), thousands


def private_households(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """How many private households each country has, year by year (Eurostat
    lfst_hhnhtych, thousands; US: Census CPS via FRED TTLHH): with population, persons per
    household, so housing costs in the cost-of-living index move per home, not per person
    (smaller households are not a higher price)."""
    from econdata.clients import EU_EUROSTAT_CODES, eurostat, fred

    table = eurostat(
        fetcher,
        "lfst_hhnhtych",
        {"phhcomp": ["TOTAL"]},
        {"n_child": ["TOTAL"], "agechild": ["TOTAL"]},
        since=None,
        countries=EU_EUROSTAT_CODES,
    )
    rows = pd.DataFrame(
        {
            "iso3": table["iso3"],
            "period": table["time"],
            "value": table["value"],
            "series": "Eurostat lfst_hhnhtych",
        }
    )
    try:
        us = fred(fetcher, US_HOUSEHOLDS).dropna()
        rows = pd.concat(
            [
                rows,
                pd.DataFrame(
                    {
                        "iso3": "USA",
                        "period": pd.to_datetime(us["date"]).dt.year.astype(str),
                        "value": us["value"],
                        "series": f"FRED {US_HOUSEHOLDS}",
                    }
                ),
            ]
        )
    except FetchError as e:
        log.warning("US households skipped: %s", str(e)[:120])
    return frame(
        rows.assign(statistic="households"),
        measure="private_households",
        frequency="A",
        unit="thousand",
        source="Eurostat LFS (lfst_hhnhtych); US Census CPS (FRED TTLHH)",
    )


def history_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """European stock market total returns in USD (Kenneth French data library: developed
    Europe, value-weighted); converted to each currency in derive_eu_history."""
    rows = [
        {
            "iso3": "EA",
            "statistic": "equity_return_usd",
            "period": str(y),
            "value": market + risk_free,
            "series": "Kenneth French data library (Europe market)",
        }
        for y, (market, risk_free) in french_annual(
            fetcher, FAMA_FRENCH_EUROPE, "french:europe3"
        ).items()
    ]
    return frame(
        pd.DataFrame(rows),
        measure="history_eu",
        frequency="A",
        unit="% per year",
        source="Kenneth French data library",
    )


def history_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """What US prices, rates, returns and wages did, year by year (FRED; stock market
    returns from the Kenneth French data library: CRSP value-weighted market)."""
    rows = []
    for key, series_id in list(US_HISTORY.items()) + [
        (f"cpi:{k}", value) for k, value in US_CPI_PARTS.items()
    ]:
        try:
            annual = _annual(cpi_series(fetcher, series_id))
        except FetchError as e:
            log.warning("history %s skipped: %s", series_id, str(e)[:120])
            continue
        rows += [
            {
                "iso3": "USA",
                "statistic": key,
                "period": str(y),
                "value": value,
                "series": f"FRED {series_id}",
            }
            for y, value in annual.items()
        ]
    for y, (market, risk_free) in french_annual(fetcher, FAMA_FRENCH_US, "french:ff3").items():
        rows.append(
            {
                "iso3": "USA",
                "statistic": "equity_return",
                "period": str(y),
                "value": market + risk_free,
                "series": "Kenneth French data library (CRSP market)",
            }
        )
        rows.append(
            {
                "iso3": "USA",
                "statistic": "tbill_return",
                "period": str(y),
                "value": risk_free,
                "series": "Kenneth French data library",
            }
        )
    return frame(
        pd.DataFrame(rows),
        measure="history",
        frequency="A",
        unit="index / % / % per year",
        source="FRED; Kenneth French data library",
    )
