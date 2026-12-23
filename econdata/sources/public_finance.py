"""Government debt and how heavy it is (measure "public_finance"; annual, % of GDP or % per
year): the IMF Fiscal Monitor's general-government gross and net debt, primary and overall
balance and revenue, and the World Economic Outlook's real growth and inflation, which set
how fast GDP grows in money terms. Both include the IMF's projections, about five years
ahead: those rows are flagged estimated=True from the edition's year on.

Debt alone does not say how much of a problem it is: what matters is what it costs to carry
(interest against revenue) and whether it is on course to keep growing faster than the
economy (the gap between the budget a country runs and the one that would hold its debt
steady relative to GDP). derive/macro.py turns these rows into those two measures.
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from econdata.clients import imf_datamapper, imf_publication_years
from econdata.fetch import CachedFetcher, FetchError
from econdata.tidy import frame

log = logging.getLogger("econ")

PUBLIC_FINANCE_INDICATORS = {  # IMF DataMapper code -> (statistic, unit)
    "G_XWDG_G01_GDP_PT": ("gross_debt", "% of GDP"),  # Fiscal Monitor, general government
    "GGXWDN_G01_GDP_PT": ("net_debt", "% of GDP"),  # gross debt less financial assets
    "GGXONLB_G01_GDP_PT": ("primary_balance", "% of GDP"),  # balance before interest
    "GGXCNL_G01_GDP_PT": ("overall_balance", "% of GDP"),  # net lending (+) / borrowing (-)
    "GGR_G01_GDP_PT": ("revenue", "% of GDP"),
    "NGDP_RPCH": ("real_gdp_growth", "% per year"),  # World Economic Outlook
    "PCPIPCH": ("inflation", "% per year"),  # World Economic Outlook, average consumer prices
}


def public_finance_imf(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """General-government debt, balances and revenue (IMF Fiscal Monitor) and real growth and
    inflation (IMF World Economic Outlook), history and projections."""
    try:
        edition_year_by_indicator = imf_publication_years(fetcher)
    except FetchError as e:
        log.warning("IMF indicator list unavailable (%s); projections from this year", e)
        edition_year_by_indicator = {}
    parts = []
    for indicator, (statistic, unit) in PUBLIC_FINANCE_INDICATORS.items():
        try:
            rows = imf_datamapper(fetcher, indicator)
        except FetchError as e:
            log.warning("IMF %s skipped: %s", indicator, e)
            continue
        first_projection_year = edition_year_by_indicator.get(indicator, date.today().year)
        is_projection = rows["period"].astype(int) >= first_projection_year
        parts.append(
            rows.assign(
                statistic=statistic,
                unit=unit,
                series=indicator,
                estimated=is_projection,
                method=is_projection.map(
                    {True: f"IMF projection ({first_projection_year} edition)", False: ""}
                ),
            )
        )
    if not parts:
        raise FetchError("IMF DataMapper: no public-finance indicators")
    rows = pd.concat(parts, ignore_index=True)
    if since:
        rows = rows[rows["period"].astype(int) >= since]
    return frame(
        rows,
        measure="public_finance",
        frequency="A",
        source="IMF Fiscal Monitor and World Economic Outlook (DataMapper)",
        comparability_note="General government (all levels), IMF definitions, the same in "
        "every country. Net debt is gross debt less the government's financial assets; "
        "where a country does not report it, gross debt is the fallback.",
    )
