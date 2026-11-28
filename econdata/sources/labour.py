"""Job market: unemployment, slack, education, CPS microdata (US), careers."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

from econdata.clients import (
    EU_EUROSTAT_CODES,
    column_like,
    eurostat,
    fred,
    oecd,
    oecd_rows,
    statcan,
)
from econdata.config import COUNTRIES, NOTES
from econdata.fetch import CachedFetcher, FetchError, is_json
from econdata.tidy import frame


def unemployment_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    df = eurostat(
        fetcher,
        "une_rt_a",
        required={"unit": ["PC_ACT"], "sex": ["T"]},
        optional={"age": ["Y15-24", "Y25-54", "Y25-74", "Y55-74", "Y15-74"]},
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    df = df[df["iso3"] != "GBR"]  # UK from OECD (Eurostat stops 2019)
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"],
            "value": df["value"],
            "age_band": df["age"],
            "series": "une_rt_a",
        }
    )
    return frame(
        out,
        measure="unemployment_rate",
        statistic="rate",
        frequency="A",
        unit="% of labour force",
        source="Eurostat LFS",
        comparability_note=NOTES["une_eu"],
    )


UNEMPLOYMENT_DIMENSIONS = [
    "REF_AREA",
    "MEASURE",
    "UNIT_MEASURE",
    "TRANSFORMATION",
    "ADJUSTMENT",
    "SEX",
    "AGE",
    "ACTIVITY",
    "FREQ",
]


def annual_from_monthly(monthly: pd.DataFrame, have: set, keys: list[str]) -> pd.DataFrame:
    """Calendar-year means of monthly rows (period 'YYYY-MM') for (keys, year) groups
    that have no published annual value: the current year so far, and years whose annual
    average was never published (the US skipped October 2025: federal shutdown)."""
    if monthly.empty:
        return monthly
    monthly = monthly.assign(year=monthly["period"].str[:4])
    annual = monthly.groupby(keys + ["year"], as_index=False).agg(
        value=("value", "mean"),
        n=("value", "size"),
        first=("period", "min"),
        last=("period", "max"),
    )
    annual = annual[
        [tuple(row) not in have for row in annual[keys + ["year"]].itertuples(index=False)]
    ]
    return annual.assign(
        period=annual["year"],
        estimated=annual["n"] < 12,
        method=[
            f"mean of {n} monthly values ({first} to {last}), seasonally adjusted"
            for n, first, last in zip(annual["n"], annual["first"], annual["last"])
        ],
    ).drop(columns=["year", "n", "first", "last"])


def unemployment_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    df = oecd(
        fetcher,
        "OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M",
        UNEMPLOYMENT_DIMENSIONS,
        {
            "REF_AREA": ["USA", "CAN", "GBR"],
            "MEASURE": ["UNE_LF_M"],
            "UNIT_MEASURE": ["PT_LF_SUB"],
            "TRANSFORMATION": ["_Z"],
            "SEX": ["_T"],
            "AGE": ["Y15T24", "Y_GE25", "Y_GE15"],
            "ACTIVITY": ["_Z"],
            "FREQ": ["A", "M"],
        },
        since,
        version="1.0",
    )
    df["_rank"] = df["ADJUSTMENT"].map({"Y": 0, "N": 1}).fillna(2)
    df = df.sort_values("_rank").drop_duplicates(["REF_AREA", "AGE", "FREQ", "TIME_PERIOD"])
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    annual = df[df["FREQ"] == "A"]
    out = pd.DataFrame(
        {
            "iso3": annual["REF_AREA"],
            "period": annual["TIME_PERIOD"],
            "value": annual["OBS_VALUE"],
            "age_band": annual["AGE"],
        }
    )
    # monthly -> annual where the annual is missing (US 2025: no October survey) or the
    # year is not over yet; SA months only, so a part year has no seasonal bias
    monthly = df[(df["FREQ"] == "M") & (df["ADJUSTMENT"] == "Y")]
    monthly = pd.DataFrame(
        {
            "iso3": monthly["REF_AREA"],
            "period": monthly["TIME_PERIOD"].astype(str),
            "value": monthly["OBS_VALUE"],
            "age_band": monthly["AGE"],
        }
    ).dropna()
    have = {(row.iso3, row.age_band, str(row.period)[:4]) for row in out.itertuples()}
    out = pd.concat(
        [out, annual_from_monthly(monthly, have, ["iso3", "age_band"])], ignore_index=True
    )
    return frame(
        out.assign(series="DF_IALFS_UNE_M"),
        measure="unemployment_rate",
        statistic="rate",
        frequency="A",
        unit="% of labour force",
        source="OECD IALFS",
        comparability_note=NOTES["une_oecd"],
    )


def unemployment_europe_monthly(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Current-year (year-to-date) unemployment for Europe from the monthly series; the
    annual table (une_rt_a) only has complete years."""
    this_year = datetime.now().year
    df = eurostat(
        fetcher,
        "une_rt_m",
        required={"unit": ["PC_ACT"], "sex": ["T"], "s_adj": ["SA"]},
        optional={"age": ["TOTAL", "Y_LT25"]},
        since=this_year - 1,
        countries=EU_EUROSTAT_CODES,
    )
    df = df[df["iso3"] != "GBR"]
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"].astype(str),
            "value": pd.to_numeric(df["value"], errors="coerce"),
            "age_band": df["age"].map({"TOTAL": "Y15-74", "Y_LT25": "Y15-24"}),
        }
    )
    out = out.dropna()
    out = annual_from_monthly(
        out[out["period"].str[:4] == str(this_year)], set(), ["iso3", "age_band"]
    )
    return frame(
        out.assign(series="une_rt_m"),
        measure="unemployment_rate",
        statistic="rate",
        frequency="A",
        unit="% of labour force",
        source="Eurostat LFS (monthly)",
        comparability_note=NOTES["une_eu"],
    )


# ---- unemployment, slack and underemployment by age and education ---------------------
# Education keys used everywhere downstream (ISCED 2011 attainment):
EDUCATION_EUROSTAT = {
    "TOTAL": "all",
    "ED0-2": "below_upper_secondary",
    "ED3_4": "upper_secondary",
    "ED5-8": "tertiary",
}


EDUCATION_OECD = {
    "_T": "all",
    "ISCED11A_0T2": "below_upper_secondary",
    "ISCED11A_3_4": "upper_secondary",
    "ISCED11A_5": "short_tertiary",
    "ISCED11A_6": "bachelor",
    "ISCED11A_7_8": "master_plus",
    "ISCED11A_5T8": "tertiary",
}


def _age(code: str) -> str:
    """'Y15-24' / 'Y25T34' / 'Y_GE15' -> '15-24' / '25-34' / '15+'."""
    text = str(code)
    if match := re.fullmatch(r"Y(\d+)[-T](\d+)", text):
        return f"{match.group(1)}-{match.group(2)}"
    if match := re.fullmatch(r"Y_GE(\d+)", text):
        return f"{match.group(1)}+"
    return text


def unemployment_by_education_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    df = eurostat(
        fetcher,
        "lfsa_urgaed",
        required={"unit": ["PC"], "sex": ["T"]},
        optional={
            "age": ["Y15-24", "Y20-24", "Y25-29", "Y30-34", "Y25-64"],
            "isced11": list(EDUCATION_EUROSTAT),
        },
        since=max(since or 2010, 2010),
        countries=EU_EUROSTAT_CODES,
    )
    df = df[df["isced11"].isin(EDUCATION_EUROSTAT)]
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"],
            "value": df["value"],
            "age_band": df["age"].map(_age),
            "category": df["isced11"].map(EDUCATION_EUROSTAT),
            "series": "lfsa_urgaed",
        }
    )
    return frame(
        out,
        measure="unemployment_by_education",
        statistic="rate",
        frequency="A",
        unit="% of labour force",
        source="Eurostat LFS",
        comparability_note="ILO unemployment rate by highest level of education "
        "completed (ISCED 2011).",
    )


SLACK_STATUS = ["UNE", "UEMP_PT", "SEEK_NAVL", "NSEEK_AVL", "SLACK"]


def slack_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Eurostat labour-market slack (the EU's U-6): unemployed + underemployed part-timers
    + people available but not seeking + seeking but not available, % of the extended
    labour force (labour force + the last two groups)."""
    parts = []
    annual = eurostat(
        fetcher,
        "lfsi_sla_a",
        required={"sex": ["T"], "unit": ["PC_ELF", "THS_PER"]},
        optional={"age": ["Y15-24", "Y15-29", "Y25-54", "Y15-74"], "wstatus": SLACK_STATUS},
        since=max(since or 2010, 2010),
        countries=EU_EUROSTAT_CODES,
    )
    parts.append(
        pd.DataFrame(
            {
                "iso3": annual["iso3"],
                "period": annual["time"],
                "value": annual["value"],
                "age_band": annual["age"].map(_age),
                "category": "all",
                "statistic": annual["wstatus"].str.lower(),
                "unit": annual["unit"].map(
                    {"PC_ELF": "% of extended labour force", "THS_PER": "thousand persons"}
                ),
                "series": "lfsi_sla_a",
            }
        )
    )
    e = eurostat(
        fetcher,
        "lfsa_sup_edu",
        required={"sex": ["T"], "unit": ["PC_ELF", "THS_PER"]},
        optional={"age": ["Y25-74"], "isced11": list(EDUCATION_EUROSTAT), "wstatus": SLACK_STATUS},
        since=max(since or 2010, 2010),
        countries=EU_EUROSTAT_CODES,
    )
    e = e[e["isced11"].isin(EDUCATION_EUROSTAT)]
    parts.append(
        pd.DataFrame(
            {
                "iso3": e["iso3"],
                "period": e["time"],
                "value": e["value"],
                "age_band": e["age"].map(_age),
                "category": e["isced11"].map(EDUCATION_EUROSTAT),
                "statistic": e["wstatus"].str.lower(),
                "unit": e["unit"].map(
                    {"PC_ELF": "% of extended labour force", "THS_PER": "thousand persons"}
                ),
                "series": "lfsa_sup_edu",
            }
        )
    )
    return frame(
        pd.concat(parts, ignore_index=True),
        measure="labour_slack",
        frequency="A",
        source="Eurostat LFS",
        comparability_note="Eurostat labour-market slack: UNE unemployed, UEMP_PT "
        "part-timers who want and are available for more hours, NSEEK_AVL available "
        "but not seeking, SEEK_NAVL seeking but not available.",
    )


def overqualification_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    df = eurostat(
        fetcher,
        "lfsa_eoqgan",
        required={"sex": ["T"], "unit": ["PC"]},
        optional={"citizen": ["TOTAL"], "age": ["Y20-34", "Y25-34", "Y20-64"]},
        since=max(since or 2010, 2010),
        countries=EU_EUROSTAT_CODES,
    )
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"],
            "value": df["value"],
            "age_band": df["age"].map(_age),
            "category": "tertiary",
            "series": "lfsa_eoqgan",
        }
    )
    return frame(
        out,
        measure="overqualification",
        statistic="rate",
        frequency="A",
        unit="% of employed tertiary graduates",
        source="Eurostat LFS",
        comparability_note="Over-qualification: tertiary graduates employed in "
        "ISCO 4-9 jobs (clerical, service, sales, trades, operators, elementary), "
        "which do not usually require a degree.",
    )


EAG_DIMENSIONS = [
    "REF_AREA",
    "SEX",
    "AGE",
    "ATTAINMENT_LEV",
    "EDUCATION_FIELD",
    "MEASURE",
    "INCOME",
    "BIRTH_PLACE",
    "MIGRATION_AGE",
    "EDU_STATUS",
    "LABOUR_FORCE_STATUS",
    "DURATION_UNEMP",
    "UNIT_MEASURE",
    "STATISTICAL_OPERATION",
    "WORK_TIME_ARNGMNT",
    "QUESTIONNAIRE",
    "FREQ",
]


EAG_FLOWS = {  # flow -> (measure, statistic, unit)
    "DF_LSO_NEAC_UNEMP": ("unemployment_by_education", "rate", "% of labour force"),
    "DF_LSO_NEAC_EMP": ("employment_by_education", "rate", "% of population"),
    "DF_LSO_NEAC_DISTR_EA": ("attainment_share", "share", "% of population"),
    "DF_LSO_EARN_REL_UPPER": (
        "relative_earnings",
        "index_upper_secondary_100",
        "upper secondary = 100",
    ),
}


def education_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """OECD Education at a Glance: unemployment, employment, attainment shares and relative
    full-time earnings by education level and age (all OECD countries + BG/HR/RO)."""
    parts = []
    for flow, (measure, statistic, unit) in EAG_FLOWS.items():
        df = oecd(
            fetcher,
            f"OECD.EDU.IMEP,DSD_EAG_LSO_EA@{flow}",
            EAG_DIMENSIONS,
            {
                "REF_AREA": [iso3 for iso3 in COUNTRIES if iso3 != "LIE"],
                "SEX": ["_T"],
                "AGE": ["Y25T34", "Y35T44", "Y45T54", "Y55T64", "Y25T64"],
                "ATTAINMENT_LEV": list(EDUCATION_OECD),
            },
            max(since or 2010, 2010),
        )
        df = df[
            (df.get("STATISTICAL_OPERATION", "OBS") == "OBS")
            & df["ATTAINMENT_LEV"].isin(EDUCATION_OECD)
            & (df["SEX"] == "_T")
        ]
        if "WORK_TIME_ARNGMNT" in df and flow == "DF_LSO_EARN_REL_UPPER":
            df = df[df["WORK_TIME_ARNGMNT"] == "FT"]
        parts.append(
            frame(
                oecd_rows(
                    df,
                    {
                        "age_band": df["AGE"].map(_age),
                        "category": df["ATTAINMENT_LEV"].map(EDUCATION_OECD),
                        "series": flow,
                    },
                ),
                measure=measure,
                statistic=statistic,
                unit=unit,
                frequency="A",
                source="OECD Education at a Glance",
                comparability_note="Labour-force survey data by highest attainment (ISCED 2011)."
                + (
                    " Earnings: full-time full-year earners, upper secondary = 100."
                    if measure == "relative_earnings"
                    else ""
                ),
            )
        )
    return pd.concat(parts, ignore_index=True)


INVOLUNTARY_PART_TIME_DIMENSIONS = [
    "REF_AREA",
    "MEASURE",
    "UNIT_MEASURE",
    "SEX",
    "AGE",
    "WORKER_STATUS",
    "FREQ",
]


def involuntary_part_time_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    df = oecd(
        fetcher,
        "OECD.ELS.SAE,DSD_INVPT_EMP@DF_INVPT_I",
        INVOLUNTARY_PART_TIME_DIMENSIONS,
        {
            "REF_AREA": ["USA", "CAN", "GBR"],
            "UNIT_MEASURE": ["PT_LF"],
            "SEX": ["_T"],
            "AGE": ["Y15T24", "Y25T54"],
            "WORKER_STATUS": ["_T"],
        },
        max(since or 2010, 2010),
    )
    out = oecd_rows(
        df,
        {
            "age_band": df["AGE"].map(_age),
            "category": "all",
            "series": "DF_INVPT_I",
        },
    )
    return frame(
        out,
        measure="involuntary_part_time",
        statistic="rate",
        frequency="A",
        unit="% of labour force",
        source="OECD Employment Database",
        comparability_note="Part-timers (<30 usual hours) who could not find a "
        "full-time job (OECD-harmonised definition).",
    )


def slack_canada(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """StatCan supplementary unemployment rates (monthly, unadjusted): R4 = official,
    R6 = + discouraged searchers + waiting group (people who want work and would take it
    but are not counted as unemployed)."""
    df = statcan(
        fetcher,
        "14100077",
        match={"supplementary": ["R4 -", "R6 -"], "gender": "Total", "age": None},
        since=max(since or 2010, 2010),
    )
    age_column = column_like(df, "age")
    rate_column = column_like(df, "supplementary")
    bands = {
        "15 to 24 years": "15-24",
        "25 to 44 years": "25-44",
        "25 to 54 years": "25-54",
        "15 years and over": "15+",
    }
    df = df[df[age_column].isin(bands)]
    monthly = pd.DataFrame(
        {
            "iso3": "CAN",
            "period": df["REF_DATE"].astype(str).str[:7],
            "value": df["VALUE"],
            "age_band": df[age_column].map(bands),
            "statistic": df[rate_column].str[:2].str.lower(),
        }
    ).dropna()
    monthly = monthly.assign(year=monthly["period"].str[:4])
    annual = monthly.groupby(["iso3", "age_band", "statistic", "year"], as_index=False).agg(
        value=("value", "mean"), n=("value", "size"), last=("period", "max")
    )
    annual = annual.assign(
        period=annual["year"],
        estimated=annual["n"] < 12,
        category="all",
        method=[f"mean of {n} months (to {last})" for n, last in zip(annual["n"], annual["last"])],
    )
    return frame(
        annual.drop(columns=["year", "n", "last"]).assign(series="14-10-0077-01"),
        measure="labour_slack",
        frequency="A",
        unit="% of labour force",
        source="StatCan LFS",
        comparability_note="StatCan supplementary unemployment rates R4 / R6.",
    )


ONS_LABOUR_MARKET = (
    "https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/"
    "employmentandemployeetypes/timeseries/{cdid}/lms/data"
)


def slack_uk(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """UK discouraged workers (ONS LF8B, 16-64) as % of the extended labour force (LF2K
    economically active 16-64 + discouraged). Eurostat stopped UK slack data in 2019."""

    def monthly_series(series_id):
        document = json.loads(
            fetcher.get(
                ONS_LABOUR_MARKET.format(cdid=series_id),
                label=f"ons:{series_id}",
                validate=is_json,
            )
        )
        out = {}
        for point in document.get("months") or []:
            try:
                out.setdefault(int(point["year"]), []).append(float(point["value"]))
            except (KeyError, TypeError, ValueError):
                continue
        return out

    discouraged, labour_force = monthly_series("lf8b"), monthly_series("lf2k")
    rows = [
        {
            "iso3": "GBR",
            "period": str(y),
            "value": 100
            * (sum(discouraged_count) / len(discouraged_count))
            / (
                sum(labour_force[y]) / len(labour_force[y])
                + sum(discouraged_count) / len(discouraged_count)
            ),
            "estimated": len(discouraged_count) < 12,
            "method": f"mean of {len(discouraged_count)} months",
        }
        for y, discouraged_count in discouraged.items()
        if y in labour_force and y >= max(since or 2010, 2010)
    ]
    if not rows:
        raise FetchError("ONS LF8B/LF2K: no observations")
    return frame(
        pd.DataFrame(rows).assign(series="ONS LF8B"),
        measure="labour_slack",
        statistic="discouraged",
        age_band="16-64",
        category="all",
        frequency="A",
        unit=PERCENT_EXTENDED_LABOUR_FORCE,
        source="ONS LFS",
        comparability_note="ONS discouraged workers (inactive, want a job, believe "
        "no jobs are available): narrower than US 'marginally attached'.",
    )


CPS_BASIC = "https://api.census.gov/data/{y}/cps/basic/{m}"


CPS_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


CPS_VARIABLES = (
    "PRTAGE,PEEDUCA,PEMLR,PRWKSTAT,PRDISC,PEHRWANT,PEHRAVL,PRMJOCC1,PTIO1OCD,"
    "PWCMPWGT,PESEX,PTERNWA,PWORWGT,PRERELG,HRMIS,HRHHID,HRHHID2,PULINENO,PESCHENR,"
    "PEHRUSL1"
)


_CPS_MEMO: dict = {}


def cps_month(fetcher: CachedFetcher, y: int, i: int, keep: bool = True) -> pd.DataFrame | None:
    """One month of CPS basic microdata (ages 16-64), or None if not released / not
    collected (October 2025: federal shutdown). i = month index 0-11. keep=False: not
    kept in memory for reuse (the older months only the job-market history needs)."""
    if (y, i) in _CPS_MEMO:
        return _CPS_MEMO[(y, i)]
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        raise FetchError(
            "CPS microdata needs CENSUS_API_KEY (free: "
            "https://api.census.gov/data/key_signup.html)"
        )
    try:
        document = json.loads(
            fetcher.get(
                CPS_BASIC.format(y=y, m=CPS_MONTHS[i]),
                {"get": CPS_VARIABLES, "PRTAGE": "16:64", "key": key},
                label=f"census:cps:{y}-{CPS_MONTHS[i]}",
                validate=is_json,
                timeout=180,
            )
        )
    except FetchError as e:
        if "HTTP 404" in str(e) or "unexpected response" in str(e) or "HTTP 204" in str(e):
            if keep:
                _CPS_MEMO[(y, i)] = None
            return None
        raise
    people = pd.DataFrame(document[1:], columns=document[0]).loc[
        :, lambda x: ~x.columns.duplicated()
    ]
    ids = people[["HRHHID", "HRHHID2"]].astype(str)
    people = people.drop(columns=["HRHHID", "HRHHID2"]).apply(pd.to_numeric, errors="coerce")
    people = pd.concat([people, ids], axis=1).assign(month=i + 1, year=y)
    if keep:
        _CPS_MEMO[(y, i)] = people
    return people


# Sales / office occupations that ISCO-08 puts in major groups 2-3 (professionals,
# associate professionals): graduate-level jobs for the over-qualification measure.
CPS_GRADUATE_OCCUPATIONS = {
    4710,
    4800,
    4810,
    4820,
    4840,
    4850,
    4920,
    4930,
    5000,
    5250,
    5500,
    5710,
    5720,
    5730,
}


CPS_BANDS = {
    "15-24": (16, 24),
    "20-24": (20, 24),
    "25-29": (25, 29),
    "30-34": (30, 34),
    "25-34": (25, 34),
    "25-54": (25, 54),
    "25-64": (25, 64),
    "15-64": (16, 64),
}


def cps_education(peeduca: pd.Series) -> pd.Series:
    """CPS PEEDUCA -> education key. 'Some college, no degree' is upper secondary."""
    return pd.cut(
        peeduca,
        [0, 38, 40, 42, 43, 46],
        labels=[
            "below_upper_secondary",
            "upper_secondary",
            "short_tertiary",
            "bachelor",
            "master_plus",
        ],
    ).astype(str)


def cps_rates(people: pd.DataFrame) -> dict:
    """Weighted labour-market rates for a CPS microdata frame (columns as CPS_VARS)."""
    weights = people["PWCMPWGT"]
    in_labour_force = people["PEMLR"].between(1, 4)
    unemployed = people["PEMLR"].isin([3, 4])
    employed = people["PEMLR"].isin([1, 2])
    # marginally attached (BLS): want a job, available, searched in the past 12 months
    marginally_attached = people["PEMLR"].between(5, 7) & people["PRDISC"].isin([1, 2])
    # part-timers who want full-time hours and are available (Eurostat UEMP_PT concept)
    part_time_wanting_more = employed & (people["PEHRWANT"] == 1) & (people["PEHRAVL"] != 2)
    part_time_economic = employed & people["PRWKSTAT"].isin(
        [3, 6]
    )  # BLS 'part time for economic reasons'
    has_occupation = employed & people["PRMJOCC1"].between(1, 10)
    # non-graduate job ~ ISCO 4-9: outside management/business/financial/professional,
    # except the sales and office jobs ISCO classes as associate professional
    detailed_occupation = (
        people["PTIO1OCD"] if "PTIO1OCD" in people else pd.Series(-1, index=people.index)
    )
    nongrad_job = (
        has_occupation
        & people["PRMJOCC1"].between(3, 10)
        & ~detailed_occupation.isin(CPS_GRADUATE_OCCUPATIONS)
    )
    # underemployed (ILO): working too few hours, or - graduates - in a job below their
    # skills (associate degree and above, as TERTIARY)
    grad = people["PEEDUCA"] >= 41
    under = employed & (part_time_wanting_more | (grad & nongrad_job))
    weighted_count = lambda mask: float(weights[mask].sum())  # noqa: E731
    labour_force_count, extended_labour_force, employed_count = (
        weighted_count(in_labour_force),
        weighted_count(in_labour_force) + weighted_count(marginally_attached),
        weighted_count(employed),
    )
    if labour_force_count <= 0:
        return {}
    nan = float("nan")
    return {
        "unemployment": 100 * weighted_count(unemployed) / labour_force_count,
        "functional": 100
        * (
            weighted_count(unemployed)
            + weighted_count(part_time_wanting_more)
            + weighted_count(marginally_attached)
        )
        / extended_labour_force,
        "u6": 100
        * (
            weighted_count(unemployed)
            + weighted_count(part_time_economic)
            + weighted_count(marginally_attached)
        )
        / extended_labour_force,
        "hours_underemployment": 100
        * weighted_count(part_time_wanting_more)
        / extended_labour_force,
        "slack_extra": 100
        * (weighted_count(part_time_wanting_more) + weighted_count(marginally_attached))
        / extended_labour_force,
        "marginally_attached": 100 * weighted_count(marginally_attached) / extended_labour_force,
        "overqualification": 100 * weighted_count(nongrad_job) / weighted_count(has_occupation)
        if weighted_count(has_occupation)
        else nan,
        "time_underemployment": 100 * weighted_count(part_time_wanting_more) / employed_count
        if employed_count
        else nan,
        "underemployment": 100 * weighted_count(under) / employed_count if employed_count else nan,
        "n_lf": float(in_labour_force.sum()),
    }


# Earlier years of the job-market history: one month a quarter (a third of a full year's
# sample, enough for 20-24-year-old graduates) keeps the download and memory small.
CPS_HISTORY_FROM = 2015
CPS_HISTORY_MONTHS = (0, 3, 6, 9)  # Jan, Apr, Jul, Oct


def labour_us_cps(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """US rates by age and education straight from the CPS basic monthly microdata (Census
    API), pooled by calendar year: every month of last year and of the current year so
    far; one month a quarter back to CPS_HISTORY_FROM, for the history charts. BLS
    publishes no age x education U-6, and OECD/BLS annual tables lag (or, for 2025, are
    missing)."""
    now = datetime.now()
    rows = []
    for y in range(CPS_HISTORY_FROM, now.year + 1):
        recent = y >= now.year - 1
        months = []
        for i in range(12) if recent else CPS_HISTORY_MONTHS:
            if y == now.year and i + 1 >= now.month:
                break
            people = cps_month(fetcher, y, i, keep=recent)
            if people is not None:
                months.append(people.copy() if recent else people)
        if not months:
            continue
        people = pd.concat(months, ignore_index=True)
        del months
        people["PWCMPWGT"] = (
            people["PWCMPWGT"] / people["month"].nunique()
        )  # pooled = average month
        people["edu"] = cps_education(people["PEEDUCA"])
        is_tertiary = people["edu"].isin(["short_tertiary", "bachelor", "master_plus"])
        got = sorted(people["month"].unique())
        span = f"{CPS_MONTHS[got[0] - 1].title()}-{CPS_MONTHS[got[-1] - 1].title()} {y}"
        for band, (youngest, oldest) in CPS_BANDS.items():
            band_people = people[people["PRTAGE"].between(youngest, oldest)]
            for education, group in [
                ("all", band_people),
                ("tertiary", band_people[is_tertiary.loc[band_people.index]]),
            ] + [(e, rows) for e, rows in band_people.groupby("edu")]:
                if education == "nan":
                    continue
                for statistic, value in cps_rates(group).items():
                    rows.append(
                        {
                            "iso3": "USA",
                            "period": str(y),
                            "age_band": band,
                            "category": education,
                            "statistic": statistic,
                            "value": value,
                            "estimated": recent and len(got) < 12,
                            "method": (
                                f"{len(got)} months pooled ({span})"
                                if recent
                                else f"{len(got)} months sampled (one a quarter, {y})"
                            ),
                        }
                    )
    if not rows:
        raise FetchError("CPS microdata: no months fetched")
    return frame(
        pd.DataFrame(rows).assign(series="CPS basic monthly"),
        measure="us_cps_labour",
        frequency="A",
        unit="% (see statistic)",
        source="Census/BLS CPS microdata",
        comparability_note="Computed from CPS public-use microdata with composite "
        "weights. functional = (unemployed + part-timers wanting full-time + "
        "marginally attached) / (labour force + marginally attached); "
        "overqualification = employed outside management, business, financial and "
        "professional occupations (approximates ISCO 4-9); underemployment = employed "
        "part-timers wanting more hours + graduates in non-graduate jobs, of the "
        "employed. Before 2020 occupations are 2010 Census codes (secretaries not split "
        "by kind).",
    )


CAREER_STATES = ["FT_grad", "FT_nongrad", "PT", "U"]


CAREER_BANDS = {
    "20-24": (20, 24),
    "25-29": (25, 29),
    "30-34": (30, 34),
    "35-39": (35, 39),
    "40-44": (40, 44),
    "45-49": (45, 49),
    "50-54": (50, 54),
    "55-59": (55, 59),
    "60-64": (60, 64),
}


CAREER_GROUPS = {
    "20-24": (20, 24),
    "25-29": (25, 29),
    "30-34": (30, 34),
    "35-44": (35, 44),
    "45-54": (45, 54),
    "55-64": (55, 64),
}


CAREER_EDUCATION = {
    "below_upper_secondary": ["below_upper_secondary"],
    "upper_secondary": ["upper_secondary"],
    "short_tertiary": ["short_tertiary"],
    "bachelor": ["bachelor"],
    "master_plus": ["master_plus"],
    "no_degree": ["below_upper_secondary", "upper_secondary"],
    "degree": ["bachelor", "master_plus"],
    "all": None,
}


EARNINGS_QUANTILES = (10, 25, 50, 75, 90)


def cps_career_state(people: pd.DataFrame) -> pd.Series:
    """Each person's situation: full-time in a graduate-level job (management, business,
    financial, professional, or the sales/office jobs ISCO puts in groups 2-3), full-time
    in another job, part-time (< 35 usual hours), or unemployed (incl. discouraged and
    other marginally attached workers). Students (enrolled, 16-24) and people not looking
    for work are left out."""
    employed = people["PEMLR"].isin([1, 2])
    unemployed = people["PEMLR"].isin([3, 4]) | (
        people["PEMLR"].between(5, 7) & people["PRDISC"].isin([1, 2])
    )
    hours = people["PEHRUSL1"]
    part_time = employed & (
        hours.between(1, 34) | ((hours < 0) & people["PRWKSTAT"].isin([3, 4, 5, 6]))
    )
    grad = people["PRMJOCC1"].isin([1, 2]) | people["PTIO1OCD"].isin(CPS_GRADUATE_OCCUPATIONS)
    st = np.select(
        [unemployed, part_time, employed & grad, employed],
        ["U", "PT", "FT_grad", "FT_nongrad"],
        "NILF",
    )
    st = pd.Series(st, index=people.index)
    st[people["PESCHENR"] == 1] = "student"
    return st


def _weighted_quantiles(x: pd.Series, weights: pd.Series, quantiles) -> list[float]:
    order = np.argsort(x.to_numpy())
    sorted_values, sorted_weights = x.to_numpy()[order], weights.to_numpy()[order]
    cumulative = np.cumsum(sorted_weights) / sorted_weights.sum()
    return [
        float(
            sorted_values[min(np.searchsorted(cumulative, quantile / 100), len(sorted_values) - 1)]
        )
        for quantile in quantiles
    ]


def _education_mask(education: pd.Series, key: str) -> pd.Series:
    levels = CAREER_EDUCATION[key]
    return pd.Series(True, index=education.index) if levels is None else education.isin(levels)


def career_us_cps(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """The current US career picture from CPS microdata, last 12 months vs the 12 before:
    shares of each situation by age and degree; pay distributions in each (outgoing
    rotation groups); year-on-year moves between situations and individual pay growth
    (the same people matched one year apart, months-in-sample 1-4 -> 5-8 and 4 -> 8)."""
    got = _cps_recent_months(fetcher)
    if not got:
        raise FetchError("CPS microdata: no months fetched")
    last = max(got)
    cpi = fred(fetcher, "CPIAUCSL").assign(
        per=lambda x: pd.PeriodIndex(x["date"].str[:7], freq="M")
    )
    cpi = cpi.set_index("per")["value"]
    rows = []

    def add_row(window, statistic, band, education, value, n, method):
        rows.append(
            {
                "iso3": "USA",
                "period": str(window[1]),
                "age_band": band,
                "category": education,
                "statistic": statistic,
                "value": value,
                "method": f"{method}; n={n}; {window[0]}..{window[1]}",
                "estimated": False,
            }
        )

    for window, (month_from, month_to) in {
        "current": (last - 11, last),
        "prior": (last - 23, last - 12),
    }.items():
        months = [month for month in got if month_from <= month <= month_to]
        if not months:
            continue
        win = (month_from, month_to)
        tag = lambda statistic: statistic if window == "current" else f"prior:{statistic}"  # noqa: E731
        people = pd.concat([got[month] for month in months], ignore_index=True)
        people["wc"] = people["PWCMPWGT"] / len(months)
        people["wo"] = people["PWORWGT"] / len(months)
        _career_shares_and_pay(add_row, win, tag, window == "current", people)
        pairs, grow = _matched_pairs(months, got, cpi)
        if pairs:
            _career_moves(add_row, win, tag, pairs)
        if grow and window == "current":
            _pay_growth(fetcher, add_row, win, grow, months)
    if not rows:
        raise FetchError("CPS career: nothing computed")
    return frame(
        pd.DataFrame(rows).assign(series="CPS basic monthly"),
        measure="us_career",
        frequency="A",
        unit="share / USD per month / %",
        source="Census/BLS CPS microdata (Census API)",
    )


def _cps_recent_months(fetcher: CachedFetcher) -> dict:
    """The CPS basic monthly files of about the last 3 years, with each person's degree
    and situation."""
    now = pd.Period(datetime.now(), "M")
    got = {}
    for k in range(1, 40):  # newest release back ~3 years
        per = now - k
        people = cps_month(fetcher, per.year, per.month - 1)
        if people is not None:
            people = people.copy()
            people["edu"] = cps_education(people["PEEDUCA"]).astype(str)
            people["state"] = cps_career_state(people)
            got[per] = people
    return got


def _career_shares_and_pay(add, window, tag, current: bool, people: pd.DataFrame) -> None:
    """Shares of each situation by age and degree; pay distributions in each (outgoing
    rotation groups; current window only)."""
    in_labour_force = people["state"].isin(CAREER_STATES)
    outgoing_rotation = (
        people["HRMIS"].isin([4, 8])
        & people["state"].isin(CAREER_STATES[:3])
        & (people["PRERELG"] == 1)
        & (people["PTERNWA"] > 0)
    )
    for band, (youngest, oldest) in CAREER_BANDS.items():
        in_band = people["PRTAGE"].between(youngest, oldest)
        for education_key in CAREER_EDUCATION:
            selected = in_band & _education_mask(people["edu"], education_key)
            members = people[selected & in_labour_force]
            if len(members) < 50:
                continue
            total = members["wc"].sum()
            for state in CAREER_STATES:
                add(
                    window,
                    tag(f"share|{state}"),
                    band,
                    education_key,
                    float(members.loc[members["state"] == state, "wc"].sum() / total),
                    len(members),
                    "share of the labour force (incl. discouraged), students excluded",
                )
            if not current:
                continue
            for state in CAREER_STATES[:3]:
                e = people[selected & outgoing_rotation & (people["state"] == state)]
                if len(e) < 30:
                    continue
                for quantile, value in zip(
                    EARNINGS_QUANTILES,
                    _weighted_quantiles(e["PTERNWA"], e["wo"], EARNINGS_QUANTILES),
                ):
                    add(
                        window,
                        f"earn_q{quantile}|{state}",
                        band,
                        education_key,
                        value * 52 / 12,
                        len(e),
                        "usual weekly earnings x 52 / 12, outgoing rotation groups",
                    )


def _matched_pairs(months: list, got: dict, cpi: pd.Series) -> tuple[list, list]:
    """The same people one year apart: all matched pairs, and those in the same situation
    with pay both years (with the CPI change over that year)."""
    pairs, grow = [], []
    for month in months:
        year_before = month - 12
        if year_before not in got:
            continue
        before, after = got[year_before], got[month]
        k = ["HRHHID", "HRHHID2", "PULINENO"]
        x = before[before["HRMIS"].between(1, 4)].merge(
            after[after["HRMIS"].between(5, 8)], on=k, suffixes=("0", "1")
        )
        ok = (x["PESEX0"] == x["PESEX1"]) & (x["PRTAGE1"] - x["PRTAGE0"]).between(0, 2)
        x = x[ok]
        pairs.append(x)
        matched = x[
            (x["HRMIS0"] == 4)
            & (x["HRMIS1"] == 8)
            & (x["PRERELG0"] == 1)
            & (x["PRERELG1"] == 1)
            & (x["PTERNWA0"] > 0)
            & (x["PTERNWA1"] > 0)
            & x["state0"].isin(CAREER_STATES[:3])
            & (x["state1"] == x["state0"])
        ]
        if year_before in cpi.index and month in cpi.index:
            matched = matched.assign(cpi_g=float(cpi[month] / cpi[year_before] - 1))
            grow.append(matched)
    return pairs, grow


def _career_moves(add, win, tag, pairs: list) -> None:
    """Year-on-year moves between situations, by age group and degree."""
    x = pd.concat(pairs, ignore_index=True)
    x = x[x["state0"].isin(CAREER_STATES) & x["state1"].isin(CAREER_STATES)]
    for group, (youngest, oldest) in CAREER_GROUPS.items():
        for education_key in CAREER_EDUCATION:
            members = x[
                x["PRTAGE0"].between(youngest, oldest) & _education_mask(x["edu0"], education_key)
            ]
            for state_from in CAREER_STATES:
                from_rows = members[members["state0"] == state_from]
                if len(from_rows) < 40:
                    continue
                total = from_rows["PWCMPWGT0"].sum()
                for state_to in CAREER_STATES:
                    add(
                        win,
                        tag(f"trans|{state_from}>{state_to}"),
                        group,
                        education_key,
                        float(
                            from_rows.loc[from_rows["state1"] == state_to, "PWCMPWGT0"].sum()
                            / total
                        ),
                        len(from_rows),
                        "share of those in the first situation who are in "
                        "the second a year later (matched CPS households)",
                    )


def _pay_growth(fetcher: CachedFetcher, add, win, grow: list, months: list) -> None:
    """Inflation, economy-wide wage growth and the same workers' pay growth over a year."""
    growth_rows = pd.concat(grow, ignore_index=True)
    growth_rows["lg"] = np.log(growth_rows["PTERNWA1"] / growth_rows["PTERNWA0"])
    growth_rows = growth_rows[
        growth_rows["lg"].abs() < 1.5
    ]  # coding errors (e.g. weekly vs annual)
    inflation = float(np.log(1 + growth_rows["cpi_g"]).mean())
    add(
        win,
        "cpi_yoy",
        "total",
        "all",
        100 * (np.exp(inflation) - 1),
        len(growth_rows),
        "CPI-U change over the matched years",
    )
    average_hourly_earnings = fred(fetcher, "CES0500000003")
    average_hourly_earnings = average_hourly_earnings.assign(
        per=pd.PeriodIndex(average_hourly_earnings["date"].str[:7], freq="M")
    ).set_index("per")["value"]
    yearly_growth = [
        average_hourly_earnings[month] / average_hourly_earnings[month - 12] - 1
        for month in months
        if month in average_hourly_earnings.index and (month - 12) in average_hourly_earnings.index
    ]
    if yearly_growth:
        add(
            win,
            "agg_wage_yoy",
            "total",
            "all",
            100 * float(np.mean(yearly_growth)),
            len(yearly_growth),
            "average hourly earnings, all private employees (BLS CES), change over a year",
        )
    for group, (youngest, oldest) in list(CAREER_GROUPS.items()) + [
        ("25-54", (25, 54)),
        ("16-64", (16, 64)),
    ]:
        for education_key in (
            "all",
            "degree",
            "no_degree",
            "short_tertiary",
            "bachelor",
            "master_plus",
        ):
            members = growth_rows[
                growth_rows["PRTAGE0"].between(youngest, oldest)
                & _education_mask(growth_rows["edu0"], education_key)
            ]
            if len(members) < 60:
                continue
            median = _weighted_quantiles(members["lg"], members["PWORWGT0"], (50,))[0]
            add(
                win,
                "pay_growth_median",
                group,
                education_key,
                100 * (np.exp(median) - 1),
                len(members),
                "median change in the same worker's usual weekly pay over "
                "a year, nominal, workers in the same situation both years (moves "
                "between situations are modelled separately)",
            )


PERCENT_EXTENDED_LABOUR_FORCE = "% of extended labour force"
