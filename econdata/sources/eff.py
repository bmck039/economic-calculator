"""Spain's wealth survey, the Bank of Spain's EFF (Encuesta Financiera de las Familias),
2002-2024, in the layout of the ECB's HFCS statistical tables (hfcs_tables.csv): the same
statistics by the same age bands of the household head, thousands of euro of the
fieldwork year. Spain's HFCS waves (2011-2020) are EFF waves; the EFF reaches back to
2002 and on to 2024.

The Bank of Spain publishes every wave's results as series through its EFF website
(app.bde.es/efs_www, "Descarga"): constant euros of the latest wave, turned back into
each wave's own euros here with the CPI (the survey's own deflator).
"""

from __future__ import annotations

import io
import json

import pandas as pd

from econdata.fetch import CachedFetcher

EFF_SITE = "https://app.bde.es/efs_www"
# fieldwork (Bank of Spain methods documents: Documentos Ocasionales 0409, 0803, 1103,
# 2413, 2610; 2011-2020 as the HFCS reference tables) and the year incomes refer to (the
# calendar year before each wave)
EFF_FIELDWORK_MIDDLE = {
    2002: 2003.05,  # October 2002 - May 2003
    2005: 2006.1,  # November 2005 - May 2006
    2008: 2009.25,  # late November 2008 - July 2009 (reference: end of March 2009)
    2011: 2012.04,
    2014: 2014.96,
    2017: 2018.08,
    2020: 2021.21,
    2022: 2023.05,  # October 2022 - June 2023
    2024: 2025.05,  # October 2024 - June 2025
}
EFF_AGE_BANDS = {  # the EFF's age groups of the household head -> the HFCS rows
    "Under 35": "16-34",
    "Between 35 and 44": "35-44",
    "Between 45 and 54": "45-54",
    "Between 55 and 64": "55-64",
    "Between 65 and 74": "65-74",
    "Over 75": "75+",
}
# (HFCS table, indicator) <- (EFF concept, variable, statistic, breakdown)
EFF_SERIES = {
    ("A3", "networth_median"): ("A", "A00", "P50", "EDAD"),
    ("B3", "own_hmr_pct"): ("A", "A11", "PCT", "EDAD"),
    ("B5", "realestate_median"): ("A", "A11", "P50", "EDAD"),
    ("C4", "financial_median"): ("A", "A20", "P50", "EDAD"),
    ("E5", "has_debt_pct"): ("D", "D00", "PCT", "EDAD"),
    ("E6", "debt_median"): ("D", "D00", "P50", "EDAD"),
    ("I1", "income_median"): ("R", "R00", "P50", "EDAD"),
}
EFF_TENURE_ROWS = {"Ownership": "Owners -", "Other": "Renters / other"}
EFF_CATEGORIES = {
    "EDAD": ["EDAD1", "EDAD2", "EDAD3", "EDAD4", "EDAD5", "EDAD6"],
    "RTEN": ["RTEN1", "RTEN2"],
    "TOT": ["TOT"],
}


def _download_link(fetcher: CachedFetcher, series: tuple, label: str) -> str:
    """The site's own link to one series' CSV (its download button's callback)."""
    concept, variable, statistic, breakdown = series

    def value(identifier, property_name, current):
        return {"id": identifier, "property": property_name, "value": current}

    request = {
        "output": "download-btn-2.href",
        "outputs": {"id": "download-btn-2", "property": "href"},
        "inputs": [
            value("concept-selector-d", "value", [concept]),
            value("variable-selector-d", "value", [variable]),
            value("statistic-selector-d", "value", [statistic]),
            value("breakdown-selector-d", "value", [breakdown]),
            value("category-selector-d", "value", EFF_CATEGORIES[breakdown]),
            value("main-table", "selected_rows", [0]),
        ],
        "state": [value("lang-dl", "data", "EN"), value("select-all-button", "on", True)],
        "changedPropIds": ["main-table.selected_rows"],
    }
    body = fetcher.get(
        f"{EFF_SITE}/_dash-update-component",
        label=f"{label}:link",
        method="POST",
        json_body=request,
        validate=lambda body: body.lstrip().startswith(b"{"),
    )
    return json.loads(body)["response"]["download-btn-2"]["href"]


def _series(fetcher: CachedFetcher, series: tuple) -> pd.DataFrame:
    label = "bde:eff:" + "-".join(series)
    link = _download_link(fetcher, series, label)
    body = fetcher.get(
        "https://app.bde.es" + link,
        label=label,
        validate=lambda body: body.startswith(b"concept,"),
    )
    return pd.read_csv(io.BytesIO(body))


def eff_tables(fetcher: CachedFetcher, cpi: pd.Series) -> pd.DataFrame:
    """The EFF in the HFCS-table layout (iso3 ESP). `cpi`: Spain's CPI by year (to turn
    the published constant euros back into each wave's)."""
    rows = []
    latest = None

    def to_wave_money(value: float, wave: int, base: int) -> float:
        year = int(EFF_FIELDWORK_MIDDLE[wave])
        return value * float(cpi[year] / cpi[base]) if year in cpi and base in cpi else value

    for (table, indicator), series in EFF_SERIES.items():
        frame = _series(fetcher, series)
        latest = latest or int(frame["wave"].max())
        money = not indicator.endswith("_pct")
        for record in frame.itertuples(index=False):
            band = EFF_AGE_BANDS.get(record.category)
            if band is None or record.wave not in EFF_FIELDWORK_MIDDLE:
                continue
            value = float(record.value)
            rows.append(
                {
                    "wave": int(record.wave),
                    "table": table,
                    "indicator": indicator,
                    "group": "Age of RP",
                    "row": band,
                    "value": to_wave_money(value, int(record.wave), latest) if money else value,
                }
            )
    # financial assets of owners and renters, and of all households (backtest_eu's
    # starting portfolios by tenure)
    for breakdown, group in (("RTEN", "Housing status"), ("TOT", "Total population")):
        frame = _series(fetcher, ("A", "A20", "P50", breakdown))
        for record in frame.itertuples(index=False):
            row = "All" if breakdown == "TOT" else EFF_TENURE_ROWS.get(record.category)
            if row is None or record.wave not in EFF_FIELDWORK_MIDDLE:
                continue
            rows.append(
                {
                    "wave": int(record.wave),
                    "table": "C4",
                    "indicator": "financial_median",
                    "group": group,
                    "row": row,
                    "value": to_wave_money(float(record.value), int(record.wave), latest),
                }
            )
    for wave, middle in EFF_FIELDWORK_MIDDLE.items():
        for indicator, value in (("fieldwork_mid", middle), ("income_year_mid", wave - 0.5)):
            rows.append(
                {
                    "wave": wave,
                    "table": "REF",
                    "indicator": indicator,
                    "group": "Total population ALL",
                    "row": "Total population ALL",
                    "value": value,
                }
            )
    out = pd.DataFrame(rows)
    out["iso3"], out["se"], out["currency"] = "ESP", float("nan"), "EUR"
    return out[["wave", "iso3", "table", "indicator", "group", "row", "value", "se", "currency"]]
