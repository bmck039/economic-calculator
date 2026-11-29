"""Wellbeing over time: happiness, poverty at a cost-of-living line, depression, addiction
and suicide (measure "wellbeing"; one statistic each, annual).

Comparable across countries: happiness (World Happiness Report), suicide (WHO).
National measures, comparable over time within a country but not across them: poverty at
each country's own cost of living (US Supplemental Poverty Measure, Canada's Market Basket
Measure, the UK's absolute low income after housing costs, and in Europe the share who
cannot afford everyday necessities), depression
(Europe: Eurostat EHIS, current depressive symptoms; US: CDC BRFSS, ever diagnosed) and
addiction (Europe: Eurostat deaths from alcohol and drug use disorders; US: CDC drug
overdose deaths, the main way US drug deaths are recorded).
"""

from __future__ import annotations

import io
import json
import os
from datetime import date

import pandas as pd

from econdata.clients import eurostat
from econdata.config import COUNTRIES, EUROSTAT_TO_ISO3
from econdata.fetch import CachedFetcher, FetchError, is_json
from econdata.sources.cohorts import ASEC, census_table
from econdata.tidy import frame

HAPPINESS_CSV = "https://ourworldindata.org/grapher/happiness-cantril-ladder.csv"
SPM_FIRST_SURVEY = 2019  # first March supplement on the Census API with SPM_POOR (2018 income)
STATCAN_COORDINATE_API = (
    "https://www150.statcan.gc.ca/t1/wds/rest/getDataFromCubePidCoordAndLatestNPeriods"
)
# StatCan 11-10-0135-01: Canada, all persons, % in low income, by Market Basket Measure base
MARKET_BASKET_COORDINATES = {2023: "1.1.7.2.0.0.0.0.0.0", 2018: "1.1.6.2.0.0.0.0.0.0"}
# DWP HBAI FYE 2025 summary tables (26 March 2026), table 1.3a: % of individuals in absolute
# low income after housing costs, by the year each financial year starts (2021 = 2021/22).
# Earlier years use a different line (the 2010/11 median) and unlinked benefit data, so they
# are not comparable and are left out.
UK_ABSOLUTE_AFTER_HOUSING = {2021: 20.71, 2022: 21.65, 2023: 21.00, 2024: 19.64}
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


def poverty_us_supplemental(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """% of people below the US Supplemental Poverty Measure, computed from the CPS ASEC
    microdata (SPM_POOR, person weights). The line is the cost of food, clothing, shelter
    and utilities, set each year from what families spend and adjusted for local rents;
    income is after taxes and benefits, less medical, work and childcare costs."""
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        raise FetchError("the Supplemental Poverty Measure needs CENSUS_API_KEY")
    rates = []
    for survey_year in range(max(SPM_FIRST_SURVEY, (since or 0) + 1), date.today().year + 1):
        try:
            people = census_table(
                fetcher.get(
                    ASEC.format(y=survey_year),
                    {"get": "SPM_POOR,MARSUPWT", "key": key},
                    label=f"census:asec:spm:{survey_year}",
                    validate=is_json,
                    timeout=300,
                )
            )
        except FetchError as e:
            if any(marker in str(e) for marker in ("HTTP 404", "HTTP 204", "unexpected response")):
                break  # this year's supplement is not out yet
            raise
        weights = people["MARSUPWT"]
        rate_pct = 100 * weights[people["SPM_POOR"] == 1].sum() / weights.sum()
        rates.append({"iso3": "USA", "period": survey_year - 1, "value": rate_pct})
    if not rates:
        raise FetchError("CPS ASEC: no Supplemental Poverty Measure years")
    return _rows(
        "poverty_cost_of_living",
        "% of people",
        "US Census Bureau, CPS ASEC (Supplemental Poverty Measure)",
        pd.DataFrame(rates),
        "Supplemental Poverty Measure: below the cost of food, clothing, shelter and "
        "utilities, adjusted for local rents; income after taxes, benefits and necessary "
        "costs",
    )


def poverty_canada_basket(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """% of people below Canada's Market Basket Measure, Canada's official poverty line:
    the cost of a basket of food, clothing, shelter, transport and other needs in each
    region (StatCan 11-10-0135-01). The 2023-base basket starts in 2020; earlier years are
    the 2018-base series scaled by the ratio of the two over the years both cover."""
    series = {}
    for base, coordinate in MARKET_BASKET_COORDINATES.items():
        body = fetcher.get(
            STATCAN_COORDINATE_API,
            label=f"statcan:mbm:{base}",
            method="POST",
            json_body=[{"productId": 11100135, "coordinate": coordinate, "latestN": 40}],
            validate=is_json,
        )
        points = json.loads(body)[0]["object"]["vectorDataPoint"]
        series[base] = pd.Series(
            {
                int(point["refPer"][:4]): point["value"]
                for point in points
                if point["value"] is not None
            },
            dtype=float,
        )
    newer, older = series[2023], series[2018]
    overlap = newer.index.intersection(older.index)
    scaled_older = older[older.index < newer.index.min()] * (
        newer[overlap].mean() / older[overlap].mean() if len(overlap) else 1.0
    )
    rates = pd.concat([scaled_older, newer]).sort_index()
    table = pd.DataFrame({"iso3": "CAN", "period": rates.index, "value": rates.values})
    if since:
        table = table[table["period"] >= since]
    return _rows(
        "poverty_cost_of_living",
        "% of people",
        "Statistics Canada 11-10-0135-01 (Market Basket Measure)",
        table,
        "Market Basket Measure: below the cost of a basket of food, clothing, shelter, "
        "transport and other needs where people live",
    )


def poverty_uk_absolute(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """% of people in absolute low income after housing costs (DWP HBAI, table 1.3a): below
    60% of the 2024/25 median, held fixed in what it buys, after rent and mortgage interest.
    DWP publishes it once a year as a spreadsheet, so the values are kept here."""
    table = pd.DataFrame(
        {
            "iso3": "GBR",
            "period": list(UK_ABSOLUTE_AFTER_HOUSING),
            "value": list(UK_ABSOLUTE_AFTER_HOUSING.values()),
        }
    )
    if since:
        table = table[table["period"] >= since]
    return _rows(
        "poverty_cost_of_living",
        "% of people",
        "DWP Households Below Average Income, table 1.3a",
        table,
        "absolute low income after housing costs: below a fixed real line (60% of the "
        "2024/25 median), after rent and mortgage interest",
    )


def poverty_europe_deprivation(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """% of people who cannot afford at least 5 of 13 everyday necessities (rent and bills
    on time, heating, an unexpected expense, a proper meal every other day, ...): Eurostat's
    material and social deprivation rate (EU-SILC, ilc_mdsd07). It is measured at each
    country's own prices, so it rises when the cost of living outruns incomes."""
    table = eurostat(
        fetcher,
        "ilc_mdsd07",
        {"unit": ["PC"], "age": ["TOTAL"], "sex": ["T"]},
        since=since,
    )
    table["iso3"] = table["geo"].map(EUROSTAT_TO_ISO3)
    table = table[table["iso3"] != "GBR"]  # the UK has its own measure, and none here since 2018
    table = table.dropna(subset=["iso3", "value"]).rename(columns={"time": "period"})
    return _rows(
        "poverty_cost_of_living",
        "% of people",
        "Eurostat EU-SILC (ilc_mdsd07)",
        table[["iso3", "period", "value"]],
        "material and social deprivation: cannot afford at least 5 of 13 necessities",
    )


def suicide_who(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Age-standardised suicide deaths per 100,000, both sexes (WHO Global Health Estimates)."""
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
