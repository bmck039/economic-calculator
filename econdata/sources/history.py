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
