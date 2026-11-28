"""The tidy row layout every source returns (econ_long.csv)."""

from __future__ import annotations

import re

import pandas as pd

from econdata.config import COUNTRIES

TIDY_COLUMNS = [
    "iso3",
    "country",
    "region",
    "measure",
    "statistic",
    "age_band",
    "career_stage",
    "household_type",
    "area_type",
    "category",
    "period",
    "year",
    "frequency",
    "value",
    "unit",
    "estimated",
    "method",
    "source",
    "series",
    "comparability_note",
]


AGE_RANGE_PATTERN = re.compile(r"(\d{2})\s*(?:-|to|T)\s*(\d{2})")


AGE_PLUS = re.compile(r"(\d{2})\s*(?:\+|years and over|years or over|and over)|_GE(\d{2})")


AGE_UNDER_PATTERN = re.compile(r"(?:less than|under|_LT)\s*(\d{2})", re.I)


def career_stage(age_band) -> str:
    """Map an age band to early (<30) / mid (30-49) / late (50+) by its midpoint.
    Broad bands map to 'all'. Age is only a proxy for career stage."""
    band = str(age_band or "").strip()
    if band.upper() in ("TOTAL", "ALL", "", "_T", "NAN"):
        return "all"
    if match := AGE_UNDER_PATTERN.search(band):
        return "early" if int(match.group(1)) <= 30 else "all"
    if match := AGE_RANGE_PATTERN.search(band):
        youngest, oldest = int(match.group(1)), int(match.group(2))
        if oldest - youngest > 35:
            return "all"
        midpoint = (youngest + oldest) / 2
    elif match := AGE_PLUS.search(band):
        youngest = int(next(group for group in match.groups() if group))
        if youngest <= 25:
            return "all"
        midpoint = youngest + 5
    else:
        return "unknown"
    return "early" if midpoint < 30 else ("mid" if midpoint < 50 else "late")


def frame(rows: pd.DataFrame, **constants) -> pd.DataFrame:
    df = rows.copy()
    for k, value in constants.items():
        df[k] = value
    df["country"] = df["iso3"].map(lambda iso3: COUNTRIES.get(iso3, ("", "", iso3, ""))[2])
    df["region"] = df["iso3"].map(lambda iso3: COUNTRIES.get(iso3, ("", "", "", "?"))[3])
    if "age_band" not in df:
        df["age_band"] = "total"
    if "career_stage" not in df:
        df["career_stage"] = df["age_band"].map(career_stage)
    if "estimated" not in df:
        df["estimated"] = False
    df["period"] = df["period"].astype(str)
    df["year"] = pd.to_numeric(df["period"].str[:4], errors="coerce").astype("Int64")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    for column in TIDY_COLUMNS:
        if column not in df:
            df[column] = pd.NA
    return df[TIDY_COLUMNS].dropna(subset=["value"])


def latest(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Keep the latest year per group."""
    if df.empty:
        return df
    return df.sort_values("year").groupby(by, dropna=False).tail(1)
