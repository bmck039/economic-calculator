"""Uncertainty indices."""

from __future__ import annotations

import pandas as pd

from econdata.clients import fred, worldbank
from econdata.config import COUNTRIES, NOTES
from econdata.fetch import CachedFetcher, FetchError
from econdata.tidy import frame


def uncertainty_wui(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    parts = []
    for iso3 in COUNTRIES:
        for series_id, statistic in ((f"WUIMA{iso3}", "wui_smoothed"), (f"WUI{iso3}", "wui")):
            try:
                rows = fred(fetcher, series_id)
            except FetchError:
                continue
            per = pd.to_datetime(rows["date"])
            parts.append(
                rows.assign(
                    iso3=iso3,
                    statistic=statistic,
                    series=series_id,
                    period=per.dt.year.astype(str) + "-Q" + per.dt.quarter.astype(str),
                )
            )
            break
    if not parts:
        raise FetchError("No WUI series fetched")
    df = pd.concat(parts)
    if since:
        df = df[df["period"].str[:4].astype(int) >= since]
    return frame(
        df,
        measure="uncertainty",
        frequency="Q",
        unit="index",
        source="World Uncertainty Index (via FRED)",
        comparability_note=NOTES["wui"],
    )


def uncertainty_wgi(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    try:
        rows = worldbank(
            fetcher, "GOV_WGI_PV_EST", list(COUNTRIES), since, sources=(None, "3", "2")
        )
        series_id = "GOV_WGI_PV_EST"
    except FetchError:
        rows = worldbank(fetcher, "PV.EST", list(COUNTRIES), since, sources=("3",))
        series_id = "PV.EST"
    rows = rows.rename(columns={"date": "period"}).assign(
        statistic="political_stability", series=series_id
    )
    return frame(
        rows,
        measure="uncertainty",
        frequency="A",
        unit="estimate (-2.5..2.5)",
        source="World Bank WGI",
        comparability_note=NOTES["wgi"],
    )
