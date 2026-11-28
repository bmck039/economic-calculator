"""Wellbeing over time: happiness, poverty at a cost-of-living line, depression, addiction
and suicide (measure "wellbeing"; one statistic each, annual).

Comparable across countries: happiness (World Happiness Report), poverty (World Bank PIP
at one line in PPP dollars, so it allows for each country's prices), suicide (WHO).
National surveys, comparable over time within a country but not across them: depression
(Europe: Eurostat EHIS, current depressive symptoms; US: CDC BRFSS, ever diagnosed) and
addiction (Europe: Eurostat deaths from alcohol and drug use disorders; US: CDC drug
overdose deaths, the main way US drug deaths are recorded).
"""

from __future__ import annotations

import io

import pandas as pd

from econdata.clients import eurostat
from econdata.config import COUNTRIES, EUROSTAT_TO_ISO3
from econdata.fetch import CachedFetcher, FetchError, is_json
from econdata.tidy import frame

HAPPINESS_CSV = "https://ourworldindata.org/grapher/happiness-cantril-ladder.csv"
PIP_API = "https://api.worldbank.org/pip/v1/pip"
PROSPERITY_LINE = 28.0  # USD a day per person, 2021 PPP: the World Bank's prosperity
#                         standard, about the average income at the high-income threshold
WHO_SUICIDE = "https://ghoapi.azureedge.net/api/MH_12"  # age-standardised, per 100,000
CDC_BRFSS = "https://data.cdc.gov/resource/dttw-5yxu.json"
CDC_MORTALITY = "https://data.cdc.gov/resource/489q-934x.json"  # VSRR quarterly estimates
OVERDOSE_HISTORY = "https://data.cdc.gov/resource/44rk-q6r2.json"  # NCHS, 1999-2018
# 2019-2022, between the open datasets: NCHS Data Brief No. 491 (Spencer et al., Dec 2023),
# age-adjusted drug overdose deaths per 100,000 (2023 there, 31.3, matches the VSRR series)
OVERDOSE_DATA_BRIEF = {2019: 21.6, 2020: 28.3, 2021: 32.4, 2022: 32.6}


def _rows(statistic: str, unit: str, source: str, table: pd.DataFrame, note: str) -> pd.DataFrame:
    """iso3 / period / value rows -> the tidy frame (measure "wellbeing")."""
    return frame(
        table.assign(statistic=statistic, series=statistic, method=note),
        measure="wellbeing",
        frequency="A",
        unit=unit,
        source=source,
        comparability_note=note,
    )


def happiness_world_report(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Life evaluation (Cantril ladder, 0-10), Gallup World Poll via the World Happiness
    Report (Our World in Data)."""
    body = fetcher.get(
        HAPPINESS_CSV,
        {"v": "1", "csvType": "full", "useColumnShortNames": "true"},
        label="owid:happiness",
    )
    table = pd.read_csv(io.BytesIO(body))
    table = table[table["code"].isin(COUNTRIES)].rename(
        columns={"code": "iso3", "year": "period", "cantril_ladder_score": "value"}
    )
    if since:
        table = table[table["period"] >= since]
    return _rows(
        "life_evaluation",
        "0-10",
        "World Happiness Report (Gallup World Poll, via Our World in Data)",
        table[["iso3", "period", "value"]],
        "3-year average around the year (World Happiness Report)",
    )


def poverty_prosperity_line(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """% of people living on less than PROSPERITY_LINE a day (World Bank PIP: household
    surveys, incomes in PPP dollars, years between surveys filled by the Bank)."""
    body = fetcher.get(
        PIP_API,
        {
            "country": "all",
            "year": "all",
            "povline": str(PROSPERITY_LINE),
            "fill_gaps": "true",
            "format": "csv",
        },
        label="worldbank:pip:prosperity",
        timeout=300,
    )
    table = pd.read_csv(io.BytesIO(body))
    table = table[table["country_code"].isin(COUNTRIES) & (table["reporting_level"] == "national")]
    table = table.rename(columns={"country_code": "iso3", "reporting_year": "period"})
    table["value"] = table["headcount"] * 100
    if since:
        table = table[table["period"] >= since]
    return _rows(
        "poverty_prosperity_line",
        "% of people",
        "World Bank PIP",
        table[["iso3", "period", "value"]],
        f"below ${PROSPERITY_LINE:.0f} a day per person (2021 PPP, so prices differ by "
        "country); incomes after taxes and transfers in most rich countries",
    )


def suicide_who(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Age-standardised suicide deaths per 100,000, both sexes (WHO Global Health Estimates)."""
    import json

    document = json.loads(
        fetcher.get(
            WHO_SUICIDE,
            {"$filter": "Dim1 eq 'SEX_BTSX'"},
            label="who:suicide",
            validate=is_json,
            timeout=180,
        )
    )
    table = pd.DataFrame(document["value"])
    table = table[table["SpatialDim"].isin(COUNTRIES)].rename(
        columns={"SpatialDim": "iso3", "TimeDim": "period", "NumericValue": "value"}
    )
    if since:
        table = table[table["period"] >= since]
    return _rows(
        "suicide_rate",
        "per 100,000",
        "WHO Global Health Estimates",
        table[["iso3", "period", "value"]],
        "age-standardised, both sexes",
    )


def depression_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """% of people 15+ with current depressive symptoms (Eurostat EHIS, PHQ-8; 2014, 2019)."""
    table = eurostat(
        fetcher,
        "hlth_ehis_mh1e",
        {"hlth_pb": ["DPR"], "sex": ["T"], "age": ["TOTAL"], "isced11": ["TOTAL"], "unit": ["PC"]},
        since=since,
    )
    table["iso3"] = table["geo"].map(EUROSTAT_TO_ISO3)
    table = table.dropna(subset=["iso3", "value"]).rename(columns={"time": "period"})
    return _rows(
        "depression",
        "% of people 15+",
        "Eurostat EHIS (hlth_ehis_mh1e)",
        table[["iso3", "period", "value"]],
        "current depressive symptoms (PHQ-8), survey waves 2014 and 2019",
    )


def depression_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """% of adults ever told they have a form of depression (CDC BRFSS, median of states)."""
    import json

    document = json.loads(
        fetcher.get(
            CDC_BRFSS,
            {
                "$where": "topic='Depression' AND locationabbr='US' AND response='Yes' AND "
                "break_out='Overall'",
                "$limit": "100",
            },
            label="cdc:brfss:depression",
            validate=is_json,
        )
    )
    table = pd.DataFrame(document)
    if table.empty:
        raise FetchError("BRFSS: no depression rows")
    table = table.assign(
        iso3="USA",
        period=table["year"].astype(int),
        value=pd.to_numeric(table["data_value"], errors="coerce"),
    )
    table = table.groupby(["iso3", "period"], as_index=False)["value"].mean()
    if since:
        table = table[table["period"] >= since]
    return _rows(
        "depression",
        "% of adults",
        "CDC BRFSS",
        table,
        "ever told they have a form of depression (median of the states); not the same "
        "question as Europe's",
    )


def addiction_deaths_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Deaths from alcohol use (ICD F10) and drug dependence (F11-F19) per 100,000,
    age-standardised (Eurostat hlth_cd_asdr2)."""
    table = eurostat(
        fetcher,
        "hlth_cd_asdr2",
        {"icd10": ["F10", "TOXICO"], "sex": ["T"], "age": ["TOTAL"], "unit": ["RT"]},
        since=since,
    )
    table["iso3"] = table["geo"].map(EUROSTAT_TO_ISO3)
    table = table.dropna(subset=["iso3", "value"]).rename(columns={"time": "period"})
    table = table.groupby(["iso3", "period"], as_index=False)["value"].sum(min_count=2)
    return _rows(
        "addiction_deaths",
        "per 100,000",
        "Eurostat causes of death (hlth_cd_asdr2)",
        table.dropna(subset=["value"]),
        "deaths from alcohol and drug use disorders (ICD-10 F10-F19), age-standardised",
    )


def addiction_deaths_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Drug overdose deaths per 100,000, age-adjusted (CDC NCHS 1999-2018, NCHS Data Brief
    491 for 2019-2022, then the VSRR 12-month estimates at each fourth quarter)."""
    import json

    history = pd.DataFrame(
        json.loads(
            fetcher.get(
                OVERDOSE_HISTORY,
                {
                    "$where": "state='United States'",
                    "$select": "year,usageadjrate",
                    "$group": "year,usageadjrate",
                    "$limit": "100",
                },
                label="cdc:overdose:history",
                validate=is_json,
            )
        )
    )
    recent = pd.DataFrame(
        json.loads(
            fetcher.get(
                CDC_MORTALITY,
                {
                    "$where": "cause_of_death='Drug overdose' AND rate_type='Age-adjusted' AND "
                    "time_period='12 months ending with quarter'",
                    "$limit": "200",
                },
                label="cdc:vsrr:overdose",
                validate=is_json,
            )
        )
    )
    parts = []
    if not history.empty:
        rate = "usageadjrate"  # the US age-adjusted rate, the same on every row of a year
        parts.append(
            pd.DataFrame(
                {
                    "period": history["year"].astype(int),
                    "value": pd.to_numeric(history[rate], errors="coerce"),
                }
            )
        )
    if not recent.empty:
        recent = recent[recent["year_and_quarter"].str.endswith("Q4")]
        parts.append(
            pd.DataFrame(
                {
                    "period": recent["year_and_quarter"].str[:4].astype(int),
                    "value": pd.to_numeric(recent["rate_overall"], errors="coerce"),
                }
            )
        )
    if not parts:
        raise FetchError("CDC: no overdose rows")
    parts.insert(
        1,
        pd.DataFrame(
            {"period": list(OVERDOSE_DATA_BRIEF), "value": list(OVERDOSE_DATA_BRIEF.values())}
        ),
    )
    table = pd.concat(parts).dropna().drop_duplicates("period", keep="last").assign(iso3="USA")
    if since:
        table = table[table["period"] >= since]
    return _rows(
        "addiction_deaths",
        "per 100,000",
        "CDC NCHS (data sets, Data Brief 491, VSRR)",
        table,
        "drug overdose deaths, age-adjusted (US drug deaths are recorded as poisonings, so "
        "not the same definition as Europe's)",
    )
