"""Finland's wealth survey (Statistics Finland, Households' assets: 1987, 1988, 1994,
1998, 2004, 2009, 2013, 2016, 2019, 2023) in the layout of the ECB's HFCS statistical
tables (hfcs_tables.csv): the same statistics by the same age bands of the reference
person, thousands of nominal euro (markkas at the euro's fixed rate, as published). The
2009-2019 surveys are Finland's HFCS waves; the series reaches back to 1987.

Statistics Finland publishes disposable income only: it is stored as "income_median_net"
(table I1N), and the backtest grosses it up with the model's own Finnish tax curve, as it
does Italy's net pay (econsim.backtest).
"""

from __future__ import annotations

import itertools
import json

import pandas as pd

from econdata.fetch import CachedFetcher

STATFIN_WEALTH = "https://pxdata.stat.fi/PxWeb/api/v1/en/StatFin/vtutk/151s.px"
STATFIN_WEALTH_BY_TENURE = "https://pxdata.stat.fi/PxWeb/api/v1/en/StatFin/vtutk/151z.px"
FINLAND_TENURE_ROWS = {  # Statistics Finland's tenure -> the HFCS rows
    "SS": ("Total population", "All"),
    "1": ("Housing status", "Owners - outright"),
    "2": ("Housing status", "Owners - with mortgage"),
    "3": ("Housing status", "Renters / other"),
}
FINLAND_AGE_BANDS = {  # Statistics Finland's age groups -> the HFCS rows
    "1": "16-34",  # under 25 and 25-34 are pooled below (the HFCS has one band)
    "2": "16-34",
    "3": "35-44",
    "4": "45-54",
    "5": "55-64",
    "6": "65-74",
    "7": "75+",
}
# (HFCS table, indicator) <- (asset type, statistic); medians are of holders, as the HFCS's
FINLAND_SERIES = {
    ("A3", "networth_median"): ("nettoae_DN3001", "vtutk_mediaani_n"),
    ("B3", "own_hmr_pct"): ("asarav", "vtutk_kotitalousosuus"),
    ("B5", "realestate_median"): ("asarav", "vtutk_mediaani_n"),
    ("C4", "financial_median"): ("finan", "vtutk_mediaani_n"),
    ("E5", "has_debt_pct"): ("luototy", "vtutk_kotitalousosuus"),
    ("E6", "debt_median"): ("luototy", "vtutk_mediaani_n"),
    ("I1N", "income_median_net"): ("kturaha", "vtutk_mediaani_n"),
}
FINLAND_YOUNGEST = "2"  # of the two youngest groups, 25-34 stands for the 16-34 band


def _cells(fetcher: CachedFetcher, url: str, label: str, query: list) -> tuple[dict, dict]:
    """One StatFin table's cells: {(codes in the table's dimension order): value} and
    each dimension's position."""
    body = fetcher.get(
        url,
        label=label,
        method="POST",
        json_body={"query": query, "response": {"format": "json-stat2"}},
        validate=lambda body: body.lstrip().startswith(b"{"),
    )
    data = json.loads(body)
    dimensions = data["id"]
    labels = [list(data["dimension"][k]["category"]["index"]) for k in dimensions]
    cells = {
        combination: value
        for combination, value in zip(itertools.product(*labels), data["value"])
        if value is not None
    }
    return cells, {k: i for i, k in enumerate(dimensions)}


def _cell(cells: dict, position: dict, **codes):
    key = [None] * len(position)
    for dimension, code in codes.items():
        key[position[dimension]] = code
    return cells.get(tuple(key))


def finland_wealth_tables(fetcher: CachedFetcher) -> pd.DataFrame:
    """Finland's survey in the HFCS-table layout (iso3 FIN). Wealth refers to the end of
    the survey year and income to the whole survey year (Statistics Finland), so the
    survey's date is the end of the year and its income year the year itself."""
    assets = sorted({asset for asset, _ in FINLAND_SERIES.values()})
    statistics = sorted({statistic for _, statistic in FINLAND_SERIES.values()})
    query = [
        {"code": "vtutk_varlaji_6_20200101", "selection": {"filter": "item", "values": assets}},
        {
            "code": "ikakausi_6_20120501",
            "selection": {"filter": "item", "values": list(FINLAND_AGE_BANDS)},
        },
        {"code": "contentscode", "selection": {"filter": "item", "values": statistics}},
    ]
    cells, position = _cells(fetcher, STATFIN_WEALTH, "statfin:vtutk151s", query)
    years = sorted({key[position["timeperiod_y"]] for key in cells})
    rows = []
    for (table, indicator), (asset, statistic) in FINLAND_SERIES.items():
        for year in years:
            for age, band in FINLAND_AGE_BANDS.items():
                if band == "16-34" and age != FINLAND_YOUNGEST:
                    continue
                value = _cell(
                    cells,
                    position,
                    vtutk_varlaji_6_20200101=asset,
                    ikakausi_6_20120501=age,
                    timeperiod_y=year,
                    contentscode=statistic,
                )
                if value is None:
                    continue
                percent = statistic == "vtutk_kotitalousosuus"
                rows.append(
                    {
                        "wave": int(year),
                        "table": table,
                        "indicator": indicator,
                        "group": "Age of RP",
                        "row": band,
                        "value": float(value) if percent else float(value) / 1000,
                    }
                )
    # financial assets by tenure (backtest_eu's starting portfolios of owners, renters)
    query = [
        {"code": "vtutk_varlaji_6_20200101", "selection": {"filter": "item", "values": ["finan"]}},
        {
            "code": "hallintaperuste_1_20150401",
            "selection": {"filter": "item", "values": list(FINLAND_TENURE_ROWS)},
        },
        {"code": "contentscode", "selection": {"filter": "item", "values": ["vtutk_mediaani_n"]}},
    ]
    cells, position = _cells(fetcher, STATFIN_WEALTH_BY_TENURE, "statfin:vtutk151z", query)
    for year in years:
        for tenure, (group, row) in FINLAND_TENURE_ROWS.items():
            value = _cell(
                cells,
                position,
                vtutk_varlaji_6_20200101="finan",
                hallintaperuste_1_20150401=tenure,
                timeperiod_y=year,
                contentscode="vtutk_mediaani_n",
            )
            if value is not None:
                rows.append(
                    {
                        "wave": int(year),
                        "table": "C4",
                        "indicator": "financial_median",
                        "group": group,
                        "row": row,
                        "value": float(value) / 1000,
                    }
                )
    for year in years:
        for indicator, value in (
            ("fieldwork_mid", int(year) + 1.0),
            ("income_year_mid", int(year) + 0.5),
        ):
            rows.append(
                {
                    "wave": int(year),
                    "table": "REF",
                    "indicator": indicator,
                    "group": "Total population ALL",
                    "row": "Total population ALL",
                    "value": value,
                }
            )
    out = pd.DataFrame(rows)
    out["iso3"], out["se"], out["currency"] = "FIN", float("nan"), "EUR"
    return out[["wave", "iso3", "table", "indicator", "group", "row", "value", "se", "currency"]]
