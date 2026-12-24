"""Life events and emergencies: children, families, pensions, retirement,
university, interest rates, household assets, job loss."""

from __future__ import annotations

import io
import json
import logging
import os
from datetime import datetime

import pandas as pd

from econdata.clients import (
    EU_EUROSTAT_CODES,
    EUROSTAT_API,
    column_like,
    dimension_column,
    eurostat,
    fred,
    oecd,
    oecd_rows,
    parse_jsonstat,
    statcan,
)
from econdata.config import COUNTRIES, EURO_AREA, ISO2_TO_ISO3, NOTES
from econdata.fetch import CachedFetcher, FetchError, is_json
from econdata.sources.housing import ECB_API
from econdata.sources.labour import CPS_BASIC, CPS_MONTHS, EDUCATION_EUROSTAT, cps_education
from econdata.tidy import frame

log = logging.getLogger("econ")


NET_CHILDCARE_DIMENSIONS = [
    "REF_AREA",
    "MEASURE",
    "UNIT_MEASURE",
    "INCOME_CURR",
    "HOUSEHOLD_TYPE",
    "AGE_CHILDREN",
    "INCOME_PART",
    "CHILDCARE_USE",
    "SOC_ASS_BENEFIT",
    "HOUSE_BENEFIT",
    "CHILDCARE_COST",
    "FREQ",
]


# ---- families: mothers' work by children, leaving home, survey under-recording ---------
FAMILY_CHILD = {"0": "0", "1": "1", "2": "2", "GE3": "3"}


FAMILY_YOUNGEST = {"NAP": "none", "Y_LT6": "lt6", "Y6-11": "6-11", "Y_GE12": "ge12"}


def family_work_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Women 25-49: employment rate (by education) and part-time share by number of
    children and age of the youngest child, plus usual weekly hours of full-time and
    part-time women: the 'child penalty' in employment and hours."""
    year_from = max(since or 2015, 2015)
    parts = []
    e = eurostat(
        fetcher,
        "lfst_hheredch",
        required={"sex": ["F"], "unit": ["RT"], "age": ["Y25-49"]},
        optional={
            "n_child": list(FAMILY_CHILD),
            "agechild": list(FAMILY_YOUNGEST),
            "isced11": list(EDUCATION_EUROSTAT),
        },
        since=year_from,
        countries=EU_EUROSTAT_CODES,
    )
    e = e[
        e["n_child"].isin(FAMILY_CHILD)
        & e["agechild"].isin(FAMILY_YOUNGEST)
        & e["isced11"].isin(EDUCATION_EUROSTAT)
    ]
    parts.append(
        pd.DataFrame(
            {
                "iso3": e["iso3"],
                "period": e["time"],
                "value": e["value"],
                "statistic": "employment_rate",
                "unit": "%",
                "category": e["isced11"].map(EDUCATION_EUROSTAT),
                "household_type": e["n_child"].map(FAMILY_CHILD)
                + "|"
                + e["agechild"].map(FAMILY_YOUNGEST),
                "series": "lfst_hheredch",
            }
        )
    )
    part_time = eurostat(
        fetcher,
        "lfst_hhptechi",
        required={"sex": ["F"], "unit": ["PC"], "age": ["Y25-49"]},
        optional={"n_child": list(FAMILY_CHILD), "agechild": list(FAMILY_YOUNGEST)},
        since=year_from,
        countries=EU_EUROSTAT_CODES,
    )
    part_time = part_time[
        part_time["n_child"].isin(FAMILY_CHILD) & part_time["agechild"].isin(FAMILY_YOUNGEST)
    ]
    parts.append(
        pd.DataFrame(
            {
                "iso3": part_time["iso3"],
                "period": part_time["time"],
                "value": part_time["value"],
                "statistic": "part_time_share",
                "unit": "%",
                "category": "all",
                "household_type": part_time["n_child"].map(FAMILY_CHILD)
                + "|"
                + part_time["agechild"].map(FAMILY_YOUNGEST),
                "series": "lfst_hhptechi",
            }
        )
    )
    hours = eurostat(
        fetcher,
        "lfsa_ewhun2",
        required={"sex": ["F"], "unit": ["HR"], "age": ["Y25-54"]},
        optional={"nace_r2": ["TOTAL"], "wstatus": ["EMP"], "worktime": ["FT", "PT"]},
        since=year_from,
        countries=EU_EUROSTAT_CODES,
    )
    hours = hours[hours["worktime"].isin(["FT", "PT"])]
    parts.append(
        pd.DataFrame(
            {
                "iso3": hours["iso3"],
                "period": hours["time"],
                "value": hours["value"],
                "statistic": "hours_" + hours["worktime"].str.lower(),
                "unit": "hours",
                "category": "all",
                "household_type": "any",
                "series": "lfsa_ewhun2",
            }
        )
    )
    return frame(
        pd.concat(parts, ignore_index=True),
        measure="family_work",
        frequency="A",
        source="Eurostat LFS",
        age_band="25-49",
        comparability_note="Women aged 25-49 by number of children and age of the "
        "youngest child; hours = usual weekly hours in the main job.",
    )


def leave_home_europe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    df = eurostat(
        fetcher,
        "yth_demo_030",
        required={"sex": ["T"], "unit": ["AVG"]},
        since=max(since or 2010, 2010),
        countries=EU_EUROSTAT_CODES,
    )
    out = pd.DataFrame(
        {"iso3": df["iso3"], "period": df["time"], "value": df["value"], "series": "yth_demo_030"}
    )
    return frame(
        out,
        measure="age_leave_home",
        statistic="mean",
        unit="years",
        frequency="A",
        source="Eurostat LFS",
        comparability_note="Estimated average age at which young people leave the "
        "parental household.",
    )


CPS_FAMILY_VARIABLES = (
    "PRTAGE,PESEX,PERRP,PRCHLD,PRNMCHLD,PEMLR,PEHRUSL1,PEEDUCA,HRHHID,HRHHID2,PWCMPWGT"
)


CPS_YOUNGEST = {
    1: "lt6",
    2: "lt6",
    5: "lt6",
    6: "lt6",
    7: "lt6",
    8: "lt6",
    9: "lt6",
    11: "lt6",
    12: "lt6",
    13: "lt6",
    14: "lt6",
    15: "lt6",
    3: "6-11",
    10: "6-11",
    4: "ge12",
}


def family_us_cps(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """From the CPS basic monthly microdata (last 3 published months): the age at which
    half of young adults no longer live with a parent, and women 25-49's employment rate
    and usual hours by number of own children and the youngest child's age."""
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        raise FetchError("CPS microdata needs CENSUS_API_KEY")
    now = datetime.now()
    got, frames = [], []
    for back in range(1, 16):
        year, month = now.year, now.month - back
        while month <= 0:
            year, month = year - 1, month + 12
        try:
            document = json.loads(
                fetcher.get(
                    CPS_BASIC.format(y=year, m=CPS_MONTHS[month - 1]),
                    {"get": CPS_FAMILY_VARIABLES, "PRTAGE": "16:49", "key": key},
                    label=f"census:cps-fam:{year}-{month:02d}",
                    validate=is_json,
                    timeout=120,
                )
            )
        except FetchError as e:
            if "HTTP 404" in str(e) or "unexpected response" in str(e):
                continue
            raise
        people = pd.DataFrame(document[1:], columns=document[0]).loc[
            :, lambda x: ~x.columns.duplicated()
        ]
        frames.append(people.assign(month=f"{year}-{month:02d}"))
        got.append(f"{year}-{month:02d}")
        if len(got) == 3:
            break
    if not frames:
        raise FetchError("CPS family microdata: no months fetched")
    people = pd.concat(frames, ignore_index=True)
    for column in people.columns:
        if column not in ("HRHHID", "HRHHID2", "month"):
            people[column] = pd.to_numeric(people[column], errors="coerce")
    weight = people["PWCMPWGT"]
    household_id = people["HRHHID"].astype(str) + people["HRHHID2"].astype(str) + people["month"]
    has_parent = household_id.isin(
        set(household_id[people["PERRP"] == 50])
    )  # a parent of the reference person
    with_parents = (people["PERRP"] == 48) | (people["PERRP"].isin([40, 41]) & has_parent)
    period, method = got[0][:4], f"CPS basic monthly {got[-1]} to {got[0]}"
    rows = []
    share = {
        age: float(
            weight[(people.PRTAGE == age) & with_parents].sum()
            / weight[people.PRTAGE == age].sum()
        )
        for age in range(18, 41)
    }
    below = [age for age in share if share[age] < 0.5]
    if below:
        age_half = below[0]
        share_before = share.get(age_half - 1, 1.0)
        age = (
            age_half - 1 + (share_before - 0.5) / (share_before - share[age_half])
            if share_before > share[age_half]
            else age_half
        )
        rows.append(
            {
                "measure": "age_leave_home",
                "statistic": "mean",
                "value": age + 0.5,
                "unit": "years",
                "category": "all",
                "household_type": "any",
                "series": "CPS age_leave_home",
                "method": method + "; age at which half no longer live with a parent",
            }
        )
    women = people[(people.PESEX == 2) & people.PRTAGE.between(25, 49)].copy()
    women["edu"] = cps_education(women["PEEDUCA"]).replace(
        {"short_tertiary": "tertiary", "bachelor": "tertiary", "master_plus": "tertiary"}
    )
    women["young"] = women["PRCHLD"].map(CPS_YOUNGEST).fillna("none")
    women["n"] = women["PRNMCHLD"].clip(lower=0, upper=3).astype(int).astype(str)
    women.loc[women["young"] == "none", "n"] = "0"
    employed = women["PEMLR"].isin([1, 2])
    women["hrs"] = women["PEHRUSL1"].where(employed & (women["PEHRUSL1"] > 0))
    for (n, youngest), group in women.groupby(["n", "young"]):
        if n != "0" and youngest == "none":
            continue
        for education, members in [("all", group)] + list(group.groupby("edu")):
            if education == "nan" or len(members) < 30:
                continue
            weights = members["PWCMPWGT"]
            e = members["PEMLR"].isin([1, 2])
            hours = members["hrs"].dropna()
            household_type = f"{n}|{youngest}"
            rows.append(
                {
                    "measure": "family_work",
                    "statistic": "employment_rate",
                    "value": 100 * weights[e].sum() / weights.sum(),
                    "unit": "%",
                    "category": education,
                    "household_type": household_type,
                    "series": "CPS family",
                    "method": method,
                }
            )
            if education == "all" and len(hours):
                rows.append(
                    {
                        "measure": "family_work",
                        "statistic": "mean_hours",
                        "value": float(
                            (hours * weights[hours.index]).sum() / weights[hours.index].sum()
                        ),
                        "unit": "hours",
                        "category": "all",
                        "household_type": household_type,
                        "series": "CPS family",
                        "method": method,
                    }
                )
    out = pd.DataFrame(rows).assign(iso3="USA", period=period)
    return frame(
        out,
        frequency="A",
        source="Census/BLS CPS microdata",
        age_band="25-49",
        estimated=True,
        comparability_note="Computed from CPS public-use microdata.",
    )


def family_canada(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """StatCan 14-10-0120 (discontinued after 2020): women in couple families, employment
    and full-/part-time employment by the youngest child's age."""
    df = statcan(
        fetcher,
        "14100120",
        match={
            "labour force": [
                "Population",
                "Employment",
                "Full-time employment",
                "Part-time employment",
            ],
            "family type": "Female reference person/spouse with employed husband",
            "age composition": None,
        },
        since=2015,
    )
    status_column, age_column = column_like(df, "labour force"), column_like(df, "age composition")
    youngest_band = {
        "Youngest child less than 6 years": "lt6",
        "Youngest child 6 to 15 years": "6-11",
        "Without children less than 16 years": "none",
    }
    df = df[df[age_column].isin(youngest_band)]
    wide = df.pivot_table(
        index=["REF_DATE", age_column], columns=status_column, values="VALUE", aggfunc="first"
    )
    rows = []
    for (year, age_composition), row in wide.iterrows():
        if not row.get("Population"):
            continue
        n = "0" if youngest_band[age_composition] == "none" else "2"
        household_type = f"{n}|{youngest_band[age_composition]}"
        rows.append(
            {
                "period": str(year)[:4],
                "statistic": "employment_rate",
                "value": 100 * row["Employment"] / row["Population"],
                "unit": "%",
                "household_type": household_type,
            }
        )
        if row.get("Employment"):
            rows.append(
                {
                    "period": str(year)[:4],
                    "statistic": "part_time_share",
                    "value": 100 * row["Part-time employment"] / row["Employment"],
                    "unit": "%",
                    "household_type": household_type,
                }
            )
    out = pd.DataFrame(rows).assign(iso3="CAN", category="all", series="14-10-0120-01")
    return frame(
        out,
        measure="family_work",
        frequency="A",
        source="StatCan LFS",
        age_band="all",
        estimated=True,
        comparability_note="Women in couple families with an employed husband; "
        "table discontinued after 2020; youngest child 6-15 used for 6-11 and 12+.",
    )


HBS_DIVISIONS = [f"CP{i:02d}" for i in range(1, 13)]


def hbs_coverage_eu(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Inputs for the HBS under-recording correction: HBS mean spending per household by
    COICOP division (EUR = PPS shares x EUR total), national-accounts household consumption
    by division, and the number of private households."""
    parts = []
    hbs = eurostat(
        fetcher,
        "hbs_exp_t121",
        required={"unit": ["PPS_HH"]},
        optional={"coicop": HBS_DIVISIONS},
        countries=EU_EUROSTAT_CODES,
    )
    totals = eurostat(
        fetcher, "hbs_exp_t111", required={"unit": ["EUR_HH"]}, countries=EU_EUROSTAT_CODES
    )
    hbs = hbs[hbs["coicop"].isin(HBS_DIVISIONS)].copy()
    hbs["share"] = hbs["value"] / hbs.groupby(["iso3", "time"])["value"].transform("sum")
    t = totals.set_index(["iso3", "time"])["value"]
    hbs["eur"] = hbs["share"] * [t.get((i, y)) for i, y in zip(hbs["iso3"], hbs["time"])]
    parts.append(
        pd.DataFrame(
            {
                "iso3": hbs["iso3"],
                "period": hbs["time"],
                "value": hbs["eur"],
                "statistic": "hbs_eur_per_household",
                "category": hbs["coicop"],
                "unit": "EUR/year",
                "series": "hbs_exp_t121",
            }
        )
    )
    national_accounts = eurostat(
        fetcher,
        "nama_10_co3_p3",
        required={"unit": ["CP_MEUR"]},
        optional={"coicop": HBS_DIVISIONS},
        since=2010,
        countries=EU_EUROSTAT_CODES,
    )
    national_accounts = national_accounts[national_accounts["coicop"].isin(HBS_DIVISIONS)]
    parts.append(
        pd.DataFrame(
            {
                "iso3": national_accounts["iso3"],
                "period": national_accounts["time"],
                "value": national_accounts["value"],
                "statistic": "na_meur",
                "category": national_accounts["coicop"],
                "unit": "million EUR",
                "series": "nama_10_co3_p3",
            }
        )
    )
    households = eurostat(
        fetcher,
        "lfst_hhnhtych",
        required={"unit": ["THS_HH"]},
        optional={"phhcomp": ["TOTAL"], "n_child": ["TOTAL"], "agechild": ["TOTAL"]},
        since=2010,
        countries=EU_EUROSTAT_CODES,
    )
    parts.append(
        pd.DataFrame(
            {
                "iso3": households["iso3"],
                "period": households["time"],
                "value": households["value"],
                "statistic": "households_ths",
                "category": "all",
                "unit": "thousand",
                "series": "lfst_hhnhtych",
            }
        )
    )
    return frame(
        pd.concat(parts, ignore_index=True),
        measure="hbs_coverage",
        frequency="A",
        source="Eurostat HBS / national accounts / LFS",
        comparability_note="Household budget survey vs national-accounts household "
        "consumption by COICOP division.",
    )


# US: BEA personal consumption (NIPA table 2.4.5, $bn) vs the BLS Consumer Expenditure
# Survey (all consumer units, $ per unit), matched to the same COICOP divisions as Europe
US_COVERAGE = {
    "CP01": (["DFXARC1A027NBEA", "-DAOPRC1A027NBEA"], ["CXUFOODHOMELB0101M"]),
    "CP02": (["DAOPRC1A027NBEA", "DTOBRC1A027NBEA"], ["CXUALCBEVGLB0101M", "CXUTOBACCOLB0101M"]),
    "CP03": (["DCLORC1A027NBEA"], ["CXUAPPARELLB0101M"]),
    "CP05": (["DFDHRC1A027NBEA"], ["CXUHHFURNSHLB0101M"]),
    "CP09": (["DRCARC1A027NBEA", "DREQRC1A027NBEA"], ["CXUENTRTAINLB0101M"]),
    "CP10": (["DEDURC1A027NBEA"], ["CXUEDUCATNLB0101M"]),
    "CP11": (["DFSERC1A027NBEA"], ["CXUFOODAWAYLB0101M"]),
}


def coverage_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """US version of the survey under-recording inputs: BEA PCE by product vs BLS CE means
    for all consumer units, and the number of households (Census CPS/HVS, FRED)."""

    def annual_from_fred(series_id):
        monthly = fred(fetcher, series_id.lstrip("-"))
        yearly = monthly.assign(y=monthly["date"].str[:4]).groupby("y")["value"].mean()
        return -yearly if series_id.startswith("-") else yearly

    rows = []
    for coicop, (pce_series, ce_series) in US_COVERAGE.items():
        national_accounts = (
            sum(annual_from_fred(series_id) for series_id in pce_series) * 1000.0
        )  # $bn -> $m
        survey = sum(annual_from_fred(series_id) for series_id in ce_series)
        for year, value in national_accounts.dropna().items():
            rows.append(
                {
                    "period": year,
                    "value": value,
                    "statistic": "na_meur",
                    "category": coicop,
                    "unit": "million USD",
                    "series": "+".join(pce_series),
                }
            )
        for year, value in survey.dropna().items():
            rows.append(
                {
                    "period": year,
                    "value": value,
                    "statistic": "hbs_eur_per_household",
                    "category": coicop,
                    "unit": "USD/year",
                    "series": "+".join(ce_series),
                }
            )
    for year, value in annual_from_fred("TTLHHM156N").dropna().items():
        rows.append(
            {
                "period": year,
                "value": value,
                "statistic": "households_ths",
                "category": "all",
                "unit": "thousand",
                "series": "TTLHHM156N",
            }
        )
    df = pd.DataFrame(rows).assign(iso3="USA")
    df = df[df["period"].astype(int) >= 2015]
    return frame(
        df,
        measure="hbs_coverage",
        frequency="A",
        source="BEA PCE / BLS CE / Census households (FRED)",
        comparability_note="Consumer Expenditure Survey vs national-accounts "
        "personal consumption by category.",
    )


PENSION_REPLACEMENT_DIMENSIONS = [
    "REF_AREA",
    "FREQ",
    "MEASURE",
    "UNIT_MEASURE",
    "SEX",
    "AGE",
    "OPTIONALITY",
]


NET_PENSION_REPLACEMENT_STATISTIC = {
    "NPRR100": "net_rate_average_earner",
    "NPRR50": "net_rate_half_average",
    "NPRR200": "net_rate_double_average",
}


def pensions_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """OECD Pensions at a Glance: net pension replacement rates at 50%, 100% and 200% of
    the average wage (mandatory schemes; mandatory + voluntary where voluntary plans are
    widespread). These are PROSPECTIVE: a person entering the labour market at 22 in the
    reference year, under the rules already legislated for their whole career."""
    df = oecd(
        fetcher,
        "OECD.ELS.SPD,DSD_PAG@DF_PRR",
        PENSION_REPLACEMENT_DIMENSIONS,
        {
            "REF_AREA": [iso3 for iso3 in COUNTRIES if iso3 != "LIE"],
            "MEASURE": list(NET_PENSION_REPLACEMENT_STATISTIC),
        },
        None,
    )
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    grouped = df.groupby(["REF_AREA", "TIME_PERIOD", "OPTIONALITY", "MEASURE"], as_index=False)[
        "OBS_VALUE"
    ].mean()  # average of men and women
    out = pd.DataFrame(
        {
            "iso3": grouped["REF_AREA"],
            "period": grouped["TIME_PERIOD"],
            "value": grouped["OBS_VALUE"],
            "statistic": grouped["MEASURE"].map(NET_PENSION_REPLACEMENT_STATISTIC),
            "category": grouped["OPTIONALITY"].map(
                {"M": "mandatory", "MV": "mandatory_voluntary"}
            ),
            "series": "DF_PRR " + grouped["MEASURE"],
        }
    )
    return frame(
        out,
        measure="pension_replacement",
        unit="% of net pre-retirement earnings",
        frequency="A",
        source="OECD Pensions at a Glance",
        comparability_note="Net replacement rate, full career from age 22 under "
        "legislated rules; men and women averaged.",
    )


def retirement_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """OECD Pensions at a Glance: the normal retirement age for someone who entered the
    labour market at 22 in the reference year (legislated increases, including links to
    life expectancy, applied), today's normal age, and life expectancy at 65 now and as
    projected for 2065 (UN World Population Prospects), and the average age at which
    people actually left the labour market, year by year since 1970."""
    df = oecd(
        fetcher,
        "OECD.ELS.SPD,DSD_PAG@DF_PAG",
        PENSION_REPLACEMENT_DIMENSIONS,
        {
            "REF_AREA": [iso3 for iso3 in COUNTRIES if iso3 != "LIE"],
            "MEASURE": ["FRPLF22", "CRPLF22", "LE", "ELMEA"],
        },
        None,
    )
    df = df[(df["MEASURE"] != "LE") | (df["AGE"] == "Y65")]
    statistic = {
        "FRPLF22": "normal_age_future_entrant",
        "CRPLF22": "normal_age_current",
        "LE": "life_expectancy_at_65",
        "ELMEA": "effective_exit_age",  # average age of leaving the labour market, by year
    }
    out = oecd_rows(
        df,
        {
            "statistic": df["MEASURE"].map(statistic),
            "category": df["SEX"].map({"M": "male", "F": "female"}),
            "series": "DF_PAG " + df["MEASURE"],
        },
    )
    return frame(
        out,
        measure="retirement",
        unit="age (years)",
        frequency="A",
        source="OECD Pensions at a Glance",
        comparability_note="Retirement ages for a labour-market entrant at 22; "
        "life expectancy at 65 expressed as the age reached (65 + years left).",
    )


EAG_FINANCE_DIMENSIONS = [
    "REF_AREA",
    "MEASURE",
    "EDUCATION_LEV",
    "EXP_SOURCE",
    "EXP_DESTINATION",
    "EXPENDITURE_TYPE",
    "PRICE_BASE",
    "UNIT_MEASURE",
    "Q_SHEET",
]


def university_cost_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """OECD Education at a Glance (UOE finance): what households pay to tertiary
    institutions per full-time-equivalent student (tuition and fees net of grants paid to
    the institution, incl. fees financed by student loans), national currency. Where the
    household share is not reported, all private non-educational sources (households and
    firms) are used and flagged."""
    df = oecd(
        fetcher,
        "OECD.EDU.IMEP,DSD_EAG_UOE_FIN@DF_UOE_FIN_INDIC_SOURCE_NATURE",
        EAG_FINANCE_DIMENSIONS,
        {
            "REF_AREA": [iso3 for iso3 in COUNTRIES if iso3 != "LIE"],
            "MEASURE": ["FIN_PERSTUD"],
            "EDUCATION_LEV": ["ISCED11_5T8"],
            "EXP_SOURCE": ["S14", "S1D_NON_EDU"],
            "EXP_DESTINATION": ["INST_EDU"],
            "EXPENDITURE_TYPE": ["DIR_EXP"],
            "PRICE_BASE": ["V"],
            "UNIT_MEASURE": ["XDC_ST"],
        },
        max(since or 2015, 2015),
    )
    out = oecd_rows(
        df,
        {
            "statistic": df["EXP_SOURCE"].map({"S14": "households", "S1D_NON_EDU": "all_private"}),
            "series": "EAG UOE_FIN FIN_PERSTUD",
        },
    )
    return frame(
        out,
        measure="tertiary_private_cost",
        unit="national currency per FTE student",
        frequency="A",
        source="OECD Education at a Glance",
        comparability_note="Payments to tertiary institutions per FTE student; an "
        "average over all students, including those paying nothing.",
    )


SHORT_TERM_STATISTICS_DIMENSIONS = [
    "REF_AREA",
    "FREQ",
    "MEASURE",
    "UNIT_MEASURE",
    "ACTIVITY",
    "ADJUSTMENT",
    "TRANSFORMATION",
    "TIME_HORIZ",
    "METHODOLOGY",
]


def interest_rates_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """OECD financial-market statistics: 10-year government bond yields (IRLT) and
    3-month interbank rates (IR3TIB), monthly, for the non-EU countries."""
    areas = [iso3 for iso3 in COUNTRIES if COUNTRIES[iso3][3] != "EU" and iso3 != "LIE"]
    df = oecd(
        fetcher,
        "OECD.SDD.STES,DSD_STES@DF_FINMARK",
        SHORT_TERM_STATISTICS_DIMENSIONS,
        {"REF_AREA": areas, "FREQ": ["M"], "MEASURE": ["IRLT", "IR3TIB"]},
        max(since or 2000, 2000),
    )
    statistic = {"IRLT": "govt_bond_10y", "IR3TIB": "interbank_3m"}
    out = oecd_rows(
        df,
        {
            "statistic": df["MEASURE"].map(statistic),
            "series": "STES " + df["MEASURE"],
        },
    )
    return frame(
        out,
        measure="interest_rate",
        unit="% p.a.",
        frequency="M",
        source="OECD financial market statistics",
    )


def interest_rates_eu(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Eurostat: EMU convergence-criterion 10-year bond yields (all EU members) and 3-month
    money-market rates (euro area as one, plus the non-euro members)."""
    year_from = max(since or 2000, 2000)
    long_term = eurostat(
        fetcher,
        "irt_lt_mcby_m",
        required={"int_rt": ["MCBY"]},
        since=year_from,
        countries=[COUNTRIES[iso3][1] for iso3 in COUNTRIES if COUNTRIES[iso3][3] == "EU"],
    )
    long_term = long_term.assign(statistic="govt_bond_10y", series="irt_lt_mcby_m")
    outside_euro = [
        COUNTRIES[iso3][1]
        for iso3 in COUNTRIES
        if COUNTRIES[iso3][3] == "EU" and iso3 not in EURO_AREA
    ]
    own = eurostat(
        fetcher,
        "irt_st_m",
        required={"int_rt": ["IRT_M3"]},
        since=year_from,
        countries=outside_euro,
    )
    # the euro-area aggregate has no ISO3 code, so eurostat() would drop it: fetch it raw
    euro_area = parse_jsonstat(
        fetcher.get(
            EUROSTAT_API + "irt_st_m",
            [
                ("format", "JSON"),
                ("lang", "EN"),
                ("int_rt", "IRT_M3"),
                ("geo", "EA"),
                ("sinceTimePeriod", str(year_from)),
            ],
            label="eurostat:irt_st_m:EA",
            validate=is_json,
        )
    )
    short_term = pd.concat(
        [own] + [euro_area.assign(iso3=iso3) for iso3 in sorted(EURO_AREA)], ignore_index=True
    ).assign(statistic="interbank_3m", series="irt_st_m")
    rates = pd.concat([long_term, short_term], ignore_index=True)
    out = pd.DataFrame(
        {
            "iso3": rates["iso3"],
            "period": rates["time"].astype(str),
            "value": rates["value"],
            "statistic": rates["statistic"],
            "series": rates["series"],
        }
    )
    return frame(
        out,
        measure="interest_rate",
        unit="% p.a.",
        frequency="M",
        source="Eurostat (ECB) interest rates",
    )


def deposit_rates_ecb(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """What banks actually pay households: ECB MFI interest rates on overnight deposits
    (new business = the current rate) and on deposits with an agreed maturity
    (outstanding amounts), euro-area members."""
    euro_codes = "+".join(COUNTRIES[iso3][0] for iso3 in sorted(EURO_AREA))
    params = {"format": "csvdata", "startPeriod": f"{max(since or 2015, 2015)}-01"}
    parts = []
    for item, coverage, statistic in (
        ("L21", "N", "deposit_overnight"),
        ("L22", "O", "deposit_term"),
    ):
        key = f"M.{euro_codes}.B.{item}.A.R.A.2250.EUR.{coverage}"
        rows = pd.read_csv(
            io.BytesIO(fetcher.get(ECB_API + key, params, label=f"ecb:MIR:{statistic}")), dtype=str
        )
        parts.append(
            pd.DataFrame(
                {
                    "iso3": rows["REF_AREA"].map(ISO2_TO_ISO3),
                    "period": rows["TIME_PERIOD"],
                    "value": rows["OBS_VALUE"],
                    "statistic": statistic,
                    "series": "MIR:" + rows["KEY"],
                }
            )
        )
    out = pd.concat(parts, ignore_index=True).dropna(subset=["iso3"])
    return frame(
        out,
        measure="interest_rate",
        unit="% p.a.",
        frequency="M",
        source="ECB MFI interest rates (households)",
    )


def deposit_rates_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """FDIC national rates (via FRED): savings accounts and 12-month CDs."""
    parts = []
    for series_id, statistic in (("SNDR", "deposit_overnight"), ("NDR12MCD", "deposit_term")):
        rows = fred(fetcher, series_id)
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "USA",
                    "period": rows["date"].str[:7],
                    "value": rows["value"],
                    "statistic": statistic,
                    "series": f"FRED {series_id}",
                }
            )
        )
    return frame(
        pd.concat(parts, ignore_index=True),
        measure="interest_rate",
        unit="% p.a.",
        frequency="M",
        source="FDIC national deposit rates (FRED)",
    )


OECD_TABLE_720_DIMENSIONS = [
    "FREQ",
    "ADJUSTMENT",
    "REF_AREA",
    "COUNTERPART_AREA",
    "SECTOR",
    "COUNTERPART_SECTOR",
    "CONSOLIDATION",
    "ACCOUNTING_ENTRY",
    "TRANSACTION",
    "INSTR_ASSET",
    "MATURITY",
    "UNIT_MEASURE",
    "CURRENCY_DENOM",
    "VALUATION",
    "PRICE_BASE",
    "TRANSFORMATION",
    "TABLE_IDENTIFIER",
    "DEBT_BREAKDOWN",
]


PORTFOLIO_ITEMS = {
    "F2": "deposits",
    "F22": "deposits_transferable",
    "F29": "deposits_other",
    "F3": "debt_securities",
    "F511": "listed_shares",
    "F52": "fund_shares",
    "F62": "life_insurance",
}


def household_assets_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """OECD financial balance sheets (SNA Table 720): what households (and NPISH) hold
    their financial savings in - deposits, bonds, listed shares, funds, life insurance."""
    df = oecd(
        fetcher,
        "OECD.SDD.NAD,DSD_NASEC20@DF_T720R_A",
        OECD_TABLE_720_DIMENSIONS,
        {
            "FREQ": ["A"],
            "REF_AREA": [iso3 for iso3 in COUNTRIES if iso3 != "LIE"],
            "SECTOR": ["S1M"],
            "ACCOUNTING_ENTRY": ["A"],
            "TRANSACTION": ["LE"],
            "INSTR_ASSET": list(PORTFOLIO_ITEMS),
            "MATURITY": ["T", "_Z"],
            "UNIT_MEASURE": ["XDC"],
        },
        max(since or 2015, 2015),
    )
    out = oecd_rows(
        df,
        {
            "statistic": df["INSTR_ASSET"].map(PORTFOLIO_ITEMS),
            "series": "T720 " + df["INSTR_ASSET"],
        },
    )
    return frame(
        out.dropna(subset=["statistic"]),
        measure="household_assets",
        unit="national currency, millions",
        frequency="A",
        source="OECD financial balance sheets (households and NPISH)",
    )


def childcare_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    areas = [iso3 for iso3 in COUNTRIES if iso3 != "LIE"]
    df = oecd(
        fetcher,
        "OECD.ELS.JAI,DSD_TAXBEN_NCC@DF_NCC",
        NET_CHILDCARE_DIMENSIONS,
        {
            "REF_AREA": areas,
            "INCOME_CURR": ["AW100"],
            "HOUSEHOLD_TYPE": ["C_C2"],
            "INCOME_PART": ["AW67", "AW100"],
            "HOUSE_BENEFIT": ["NO"],
            "FREQ": ["A"],
        },
        since,
    )
    if "CHILDCARE_COST" in df and (df["CHILDCARE_COST"] == "_T").any():
        df = df[df["CHILDCARE_COST"] == "_T"]
    if "SOC_ASS_BENEFIT" in df and (df["SOC_ASS_BENEFIT"] == "YES").any():
        df = df[df["SOC_ASS_BENEFIT"] == "YES"]
    household_type = "couple 100%+" + df["INCOME_PART"].fillna("") + " AW, 2 children"
    out = oecd_rows(
        df,
        {
            "statistic": df["MEASURE"],
            "household_type": household_type,
            "unit": df["UNIT_MEASURE"],
            "category": df.get("CHILDCARE_USE", ""),
            "series": "TAXBEN_NCC",
        },
    )
    return frame(
        out,
        measure="childcare_net_cost",
        frequency="A",
        source="OECD TaxBEN",
        comparability_note=NOTES["ncc"],
    )


NRR_DIMENSIONS = [
    "REF_AREA",
    "MEASURE",
    "UNIT_MEASURE",
    "HOUSEHOLD_TYPE",
    "AGE_CHILDREN",
    "INCOME_PREV",
    "INCOME_PART",
    "UNEMP_DURATION",
    "SOC_ASS_BENEFIT",
    "HOUSE_BENEFIT",
    "FREQ",
]


def job_loss_replacement_oecd(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    areas = [iso3 for iso3 in COUNTRIES if iso3 != "LIE"]
    df = oecd(
        fetcher,
        "OECD.ELS.JAI,DSD_TAXBEN_NRR@DF_NRR",
        NRR_DIMENSIONS,
        {
            "REF_AREA": areas,
            "HOUSEHOLD_TYPE": ["C_C0", "C_C2"],
            "INCOME_PREV": ["AW100"],
            "UNEMP_DURATION": ["M2", "M6", "M12", "M24"],
            "SOC_ASS_BENEFIT": ["YES"],
            "HOUSE_BENEFIT": ["NO"],
            "FREQ": ["A"],
        },
        since,
    )
    household_type = df["HOUSEHOLD_TYPE"] + " | spouse " + df["INCOME_PART"].fillna("")
    out = oecd_rows(
        df,
        {
            "statistic": "net_replacement_rate_" + df["UNEMP_DURATION"].str.lower(),
            "household_type": household_type,
            "unit": "% of pre-job-loss net income",
            "series": "TAXBEN_NRR",
        },
    )
    return frame(
        out,
        measure="emergency",
        frequency="A",
        source="OECD TaxBEN",
        comparability_note=NOTES["nrr"],
    )


def emergency_eu(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    parts = []
    # incgrp -> rskpovth, hhtyp -> hhcomp (Eurostat restructuring)
    df = eurostat(
        fetcher,
        "ilc_mdes04",
        optional={"rskpovth": ["TOTAL"]},
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    household_column = dimension_column(df, "hhcomp", "hhtyp")
    parts.append(
        pd.DataFrame(
            {
                "iso3": df["iso3"],
                "period": df["time"],
                "value": df["value"],
                "statistic": "share_cannot_cover_unexpected_expense",
                "household_type": df[household_column + "_label"],
                "unit": "% of persons",
                "series": "ilc_mdes04:" + df[household_column],
            }
        )
    )
    try:
        # poverty threshold: was indic_il=LI_C_M60; now statinfo=MED_EI x rskpovth=B_60
        threshold = eurostat(
            fetcher,
            "ilc_li01",
            optional={
                "hhcomp": ["A1"],
                "statinfo": ["MED_EI"],
                "rskpovth": ["B_60"],
                "unit": ["NAC", "EUR"],
            },
            since=since,
            countries=EU_EUROSTAT_CODES,
        )
        threshold = threshold[threshold[dimension_column(threshold, "hhcomp", "hhtyp")] == "A1"]
        unit_column = dimension_column(threshold, "unit", "currency")
        threshold = threshold.sort_values(
            unit_column, key=lambda units: units.map({"NAC": 0, "EUR": 1})
        )
        threshold = threshold.drop_duplicates(["iso3", "time"])
        parts.append(
            pd.DataFrame(
                {
                    "iso3": threshold["iso3"],
                    "period": threshold["time"],
                    "value": threshold["value"] / 12,
                    "statistic": "unexpected_expense_size",
                    "household_type": "reference amount",
                    "unit": threshold[unit_column]
                    + " (monthly 60% poverty threshold, one person)",
                    "series": "ilc_li01:A1:MED_EI:B_60/12",
                }
            )
        )
    except FetchError as e:
        log.warning("ilc_li01 skipped: %s", e)
    return frame(
        pd.concat(parts),
        measure="emergency",
        frequency="A",
        source="Eurostat EU-SILC",
        comparability_note=NOTES["mdes"],
    )
