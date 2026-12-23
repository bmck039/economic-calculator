"""Open jobs against the people who want one, and the odds of being hired.

* job_vacancies (count, thousand): jobs employers are trying to fill now. Eurostat JVS
  (NACE B-S; firms with 10+ employees where that is all a country reports), BLS JOLTS,
  StatCan JVWS, ONS Vacancy Survey.
* labour_force_count (thousand): the employed and the unemployed (OECD infra-annual labour
  statistics; Europe's come from Eurostat's slack table, fetched in labour.py) and, for the
  US, the marginally attached (want a job, could start, looked in the past year but not the
  past month: BLS), who want work without being counted as unemployed.
* job_finding (% of the unemployed): the share of unemployed people who are in work three
  months later, by age (Eurostat labour-market transitions) and, in the US, by age and
  degree from matched CPS households. No statistical office counts open jobs by seniority
  or (bar Hungary) by occupation, so how hard it is to get hired at a career stage is
  measured on the seekers' side: how quickly people at that stage find work.

Counts are annual means of the months or quarters published; a year with fewer is flagged
estimated.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import pandas as pd

from econdata.clients import EU_EUROSTAT_CODES, eurostat, fred, oecd, statcan
from econdata.fetch import CachedFetcher, FetchError, is_json
from econdata.sources.labour import (
    CPS_HISTORY_FROM,
    CPS_HISTORY_MONTHS,
    ONS_LABOUR_MARKET,
    UNEMPLOYMENT_DIMENSIONS,
    cps_education,
    cps_month,
)
from econdata.tidy import frame

log = logging.getLogger("econ")

THOUSAND = 1000
QUARTERS_PER_YEAR = 4
MONTHS_PER_QUARTER = 3


def _annual_mean(rows: pd.DataFrame, periods_per_year: int) -> pd.DataFrame:
    """iso3 / period / value rows of one frequency -> calendar-year means; a year with
    fewer periods than a full one is flagged estimated."""
    rows = rows.dropna(subset=["value"]).assign(year=rows["period"].astype(str).str[:4])
    annual = rows.groupby(["iso3", "year"], as_index=False).agg(
        value=("value", "mean"), n=("value", "size"), last=("period", "max")
    )
    return annual.assign(
        period=annual["year"],
        estimated=annual["n"] < periods_per_year,
        method=[
            f"mean of {n} of {periods_per_year} periods (to {last})"
            for n, last in zip(annual["n"], annual["last"])
        ],
    ).drop(columns=["year", "n", "last"])


def _vacancy_rows(rows: pd.DataFrame, source: str, note: str) -> pd.DataFrame:
    return frame(
        rows,
        measure="job_vacancies",
        statistic="count",
        frequency="A",
        unit="thousand",
        source=source,
        comparability_note=note,
    )


def vacancy_counts_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Job vacancies, NACE B-S (industry and services), quarterly -> annual (Eurostat JVS);
    all firms where published, else firms with 10+ employees (marked in method)."""
    vacancies = eurostat(
        fetcher,
        "jvs_q_nace2",
        optional={
            "nace_r2": ["B-S"],
            "indic_em": ["JOBVAC"],
            "s_adj": ["NSA"],
            "sizeclas": ["TOTAL", "GE10"],
        },
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    if "indic_em" in vacancies:
        vacancies = vacancies[vacancies["indic_em"] == "JOBVAC"]
    vacancies = vacancies[vacancies["iso3"] != "GBR"]  # the ONS series covers the UK
    if vacancies.empty:
        raise FetchError("jvs_q_nace2: no job-vacancy counts")
    firm_size_rank = vacancies["sizeclas"].map({"TOTAL": 0, "GE10": 1}).fillna(2)
    vacancies = (
        vacancies.assign(rank=firm_size_rank).sort_values("rank").drop_duplicates(["iso3", "time"])
    )
    small_firms_left_out = set(vacancies.loc[vacancies["sizeclas"] == "GE10", "iso3"])
    annual = _annual_mean(
        pd.DataFrame(
            {
                "iso3": vacancies["iso3"],
                "period": vacancies["time"],
                "value": vacancies["value"] / THOUSAND,
            }
        ),
        QUARTERS_PER_YEAR,
    )
    annual["method"] = [
        method + ("; firms with 10+ employees only" if iso3 in small_firms_left_out else "")
        for iso3, method in zip(annual["iso3"], annual["method"])
    ]
    return _vacancy_rows(
        annual.assign(series="jvs_q_nace2:JOBVAC"),
        "Eurostat JVS",
        "Vacancies in industry and services (NACE B-S); some countries count only firms "
        "with 10+ employees, which lowers their count.",
    )


def vacancy_counts_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Job openings, total nonfarm, monthly -> annual (BLS JOLTS, thousands)."""
    monthly = fred(fetcher, "JTSJOL")
    annual = _annual_mean(
        pd.DataFrame(
            {"iso3": "USA", "period": monthly["date"].str[:7], "value": monthly["value"]}
        ),
        12,
    )
    if since:
        annual = annual[annual["period"].astype(int) >= since]
    return _vacancy_rows(
        annual.assign(series="JTSJOL"),
        "BLS JOLTS (via FRED)",
        "Job openings on the last business day of the month, total nonfarm.",
    )


# StatCan Job Vacancy and Wage Survey, monthly, unadjusted (2015-04 on); the quarterly
# table 14-10-0325-01 was archived after 2023 Q3
CANADA_VACANCIES_TABLE = "14100371"


def vacancy_counts_canada(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Job vacancies, monthly -> annual (StatCan 14-10-0371-01)."""
    rows = statcan(fetcher, CANADA_VACANCIES_TABLE, "Canada", {"statistic": "job vacancies"})
    annual = _annual_mean(
        pd.DataFrame(
            {"iso3": "CAN", "period": rows["REF_DATE"], "value": rows["VALUE"] / THOUSAND}
        ),
        12,
    )
    if since:
        annual = annual[annual["period"].astype(int) >= since]
    return _vacancy_rows(
        annual.assign(series="14-10-0371-01"),
        "StatCan JVWS",
        "Job vacancies, all industries, payroll employers.",
    )


def vacancy_counts_uk(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Vacancies, rolling 3-month averages -> annual (ONS Vacancy Survey AP2Y, thousands)."""
    document = json.loads(
        fetcher.get(ONS_LABOUR_MARKET.format(cdid="ap2y"), label="ons:AP2Y", validate=is_json)
    )
    monthly = pd.DataFrame(
        [
            {"iso3": "GBR", "period": f"{point['year']}-{point['month']}", "value": point["value"]}
            for point in document.get("months") or []
        ]
    )
    if monthly.empty:
        raise FetchError("ONS AP2Y: no observations")
    monthly["value"] = pd.to_numeric(monthly["value"], errors="coerce")
    annual = _annual_mean(monthly, 12)
    if since:
        annual = annual[annual["period"].astype(int) >= since]
    return _vacancy_rows(
        annual.assign(series="ONS AP2Y"),
        "ONS Vacancy Survey",
        "Vacancies, whole economy (agriculture, forestry and fishing excluded).",
    )


def labour_force_counts_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Employed and unemployed people aged 15+, thousands (OECD infra-annual labour
    statistics) for the US, Canada and the UK: annual values, or the mean of the
    seasonally adjusted months where the annual is not out."""
    counts = oecd(
        fetcher,
        "OECD.SDD.TPS,DSD_LFS@DF_IALFS_INDIC",
        UNEMPLOYMENT_DIMENSIONS,
        {
            "REF_AREA": ["USA", "CAN", "GBR"],
            "MEASURE": ["EMP", "UNE"],
            "UNIT_MEASURE": ["PS"],
            "TRANSFORMATION": ["_Z"],
            "SEX": ["_T"],
            "AGE": ["Y_GE15"],
            "ACTIVITY": ["_Z"],
            "FREQ": ["A", "M"],
        },
        since,
        version="1.0",
    )
    counts["OBS_VALUE"] = pd.to_numeric(counts["OBS_VALUE"], errors="coerce")
    parts = []
    for (measure, frequency), rows in counts.groupby(["MEASURE", "FREQ"]):
        if frequency == "M":
            rows = rows[rows["ADJUSTMENT"] == "Y"]
        else:
            rows = rows.sort_values("ADJUSTMENT").drop_duplicates(["REF_AREA", "TIME_PERIOD"])
        table = pd.DataFrame(
            {
                "iso3": rows["REF_AREA"],
                "period": rows["TIME_PERIOD"].astype(str),
                "value": rows["OBS_VALUE"],
            }
        )
        table = _annual_mean(table, 12) if frequency == "M" else table.assign(estimated=False)
        parts.append(table.assign(statistic=measure.lower(), frequency_published=frequency))
    if not parts:
        raise FetchError("OECD IALFS: no employment or unemployment levels")
    rows = pd.concat(parts, ignore_index=True)
    # the published annual value where there is one, else the mean of the months
    rows = rows.sort_values("frequency_published").drop_duplicates(["iso3", "statistic", "period"])
    return frame(
        rows.drop(columns="frequency_published").assign(series="DF_IALFS_INDIC"),
        measure="labour_force_count",
        age_band="15+",
        frequency="A",
        unit="thousand",
        source="OECD IALFS",
        comparability_note="ILO definitions; employed and unemployed people aged 15+ "
        "(16+ in the US and the UK).",
    )


def marginally_attached_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """People who want a job and could start, and looked in the past 12 months but not
    the past 4 weeks (BLS marginally attached, LNU05026642, thousands, monthly ->
    annual): the US counterpart of Eurostat's 'available but not seeking'."""
    monthly = fred(fetcher, "LNU05026642")
    annual = _annual_mean(
        pd.DataFrame(
            {"iso3": "USA", "period": monthly["date"].str[:7], "value": monthly["value"]}
        ),
        12,
    )
    if since:
        annual = annual[annual["period"].astype(int) >= since]
    return frame(
        annual.assign(series="LNU05026642"),
        measure="labour_force_count",
        statistic="potential_labour_force",
        age_band="16+",
        frequency="A",
        unit="thousand",
        source="BLS CPS (via FRED)",
        comparability_note="Marginally attached to the labour force, not seasonally adjusted.",
    )


EUROSTAT_TRANSITION_BANDS = {"Y15-24": "15-24", "Y25-54": "25-54", "Y55-74": "55-74"}


def _job_finding_rows(rows: pd.DataFrame, source: str, note: str) -> pd.DataFrame:
    return frame(
        rows,
        measure="job_finding",
        statistic="unemployed_to_employed",
        frequency="A",
        unit="% of the unemployed in work 3 months later",
        source=source,
        comparability_note=note,
    )


def job_finding_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Share of the unemployed who are employed the next quarter, by age (Eurostat
    lfsi_long_e01: annual averages of quarterly transitions, all durations of
    unemployment)."""
    transitions = eurostat(
        fetcher,
        "lfsi_long_e01",
        required={"sex": ["T"], "duration": ["TOTAL"]},
        optional={"age": list(EUROSTAT_TRANSITION_BANDS), "unit": ["PC_UNE"]},
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    transitions = transitions[transitions["age"].isin(EUROSTAT_TRANSITION_BANDS)]
    if transitions.empty:
        raise FetchError("lfsi_long_e01: no transition rows")
    return _job_finding_rows(
        pd.DataFrame(
            {
                "iso3": transitions["iso3"],
                "period": transitions["time"],
                "value": transitions["value"],
                "age_band": transitions["age"].map(EUROSTAT_TRANSITION_BANDS),
                "category": "all",
                "series": "lfsi_long_e01",
            }
        ),
        "Eurostat LFS (labour-market transitions)",
        "The same people a quarter apart in the labour force survey; Eurostat calls these "
        "experimental statistics. All degrees together.",
    )


# Age bands for the US: the job-market bands of the app and Eurostat's transition bands
# (the CPS files are fetched for ages 16-64, so the oldest is 55-64, not 55-74)
JOB_FINDING_US_BANDS = {
    "20-24": (20, 24),
    "25-29": (25, 29),
    "30-34": (30, 34),
    "25-64": (25, 64),
    "15-24": (16, 24),
    "25-54": (25, 54),
    "55-64": (55, 64),
}
JOB_FINDING_MIN_SAMPLE = 40  # matched unemployed people: fewer and the cell is left out
JOB_FINDING_SMALL_SAMPLE = 150  # fewer than this: flagged estimated (wide sampling error)


def matched_three_months_later(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """The people unemployed in one CPS month, matched to their situation three months
    later. A household is interviewed for four months in a row, then again after eight
    months out, so month-in-sample 1 is seen again at 4 and 5 at 8 (household id, line
    number; the same sex and an age at most a year apart guard against false matches)."""
    household_person = ["HRHHID", "HRHHID2", "PULINENO"]
    unemployed = before[before["HRMIS"].isin([1, 5]) & before["PEMLR"].isin([3, 4])]
    matched = unemployed.merge(
        after[after["HRMIS"].isin([4, 8])], on=household_person, suffixes=("0", "1")
    )
    same_person = (
        (matched["HRMIS1"] - matched["HRMIS0"] == MONTHS_PER_QUARTER)
        & (matched["PESEX0"] == matched["PESEX1"])
        & (matched["PRTAGE1"] - matched["PRTAGE0"]).between(0, 1)
    )
    return matched.loc[same_person, ["PRTAGE0", "PEEDUCA0", "PWCMPWGT0", "PEMLR1"]]


def _month_after(year: int, month_index: int, n_months: int) -> tuple[int, int]:
    shifted = month_index + n_months
    return year + shifted // 12, shifted % 12


def job_finding_us_cps(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Share of unemployed people who are employed three months later, by age band and
    degree, from CPS basic monthly microdata (the months labour.labour_us_cps uses: every
    month of last year and this year, one a quarter back to CPS_HISTORY_FROM), pooled by
    the year of the first month and weighted with the first month's composite weight."""
    now = datetime.now()
    rows = []
    for year in range(max(CPS_HISTORY_FROM, since or 0), now.year + 1):
        recent = year >= now.year - 1
        matched = []
        for month_index in range(12) if recent else CPS_HISTORY_MONTHS:
            later_year, later_index = _month_after(year, month_index, MONTHS_PER_QUARTER)
            if (later_year, later_index + 1) >= (now.year, now.month):
                break  # the later month is not out yet
            before = cps_month(fetcher, year, month_index, keep=recent)
            after = cps_month(fetcher, later_year, later_index, keep=later_year >= now.year - 1)
            if before is None or after is None:  # October 2025: not collected
                continue
            matched.append(matched_three_months_later(before, after))
        if not matched:
            continue
        people = pd.concat(matched, ignore_index=True)
        people["education"] = cps_education(people["PEEDUCA0"])
        is_tertiary = people["education"].isin(["short_tertiary", "bachelor", "master_plus"])
        for band, (youngest, oldest) in JOB_FINDING_US_BANDS.items():
            band_people = people[people["PRTAGE0"].between(youngest, oldest)]
            groups = [
                ("all", band_people),
                ("tertiary", band_people[is_tertiary.loc[band_people.index]]),
            ] + [(education, group) for education, group in band_people.groupby("education")]
            for education, group in groups:
                if education == "nan" or len(group) < JOB_FINDING_MIN_SAMPLE:
                    continue
                weights = group["PWCMPWGT0"]
                found_work = group["PEMLR1"].isin([1, 2])
                rows.append(
                    {
                        "iso3": "USA",
                        "period": str(year),
                        "age_band": band,
                        "category": education,
                        "value": 100 * weights[found_work].sum() / weights.sum(),
                        "estimated": len(group) < JOB_FINDING_SMALL_SAMPLE,
                        "method": f"{len(matched)} month pairs, {len(group)} matched "
                        "unemployed people",
                    }
                )
    if not rows:
        raise FetchError("CPS microdata: no matched months")
    return _job_finding_rows(
        pd.DataFrame(rows).assign(series="CPS basic monthly (matched)"),
        "Census/BLS CPS microdata",
        "The same people three months apart (month-in-sample 1 to 4 and 5 to 8), as "
        "Eurostat's quarterly transitions; ages 16-64.",
    )
