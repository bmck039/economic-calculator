"""Cost of living: housing (rents, prices, mortgage rates)."""

from __future__ import annotations

import io
import json
import logging
import os
from datetime import datetime

import pandas as pd

from econdata.clients import EU_EUROSTAT_CODES, column_like, eurostat, fred, statcan
from econdata.config import COUNTRIES, ISO2_TO_ISO3, NOTES, ROOT
from econdata.fetch import CachedFetcher, FetchError, is_json
from econdata.sources.labour import annual_from_monthly
from econdata.tidy import frame

log = logging.getLogger("econ")


def housing_costs_silc(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    # tenure is now TOTAL/OWN/RENT (labels 'Owner'/'Tenant'); poverty status rskpovth
    df = eurostat(
        fetcher,
        "ilc_mded03",
        optional={
            "rskpovth": ["TOTAL"],
            "hhcomp": ["TOTAL", "A2", "A2_DCH1", "A2_DCH2", "A2_DCH_GE3"],
        },
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    tenure_column = column_like(df, "tenure")
    tenure_column = (
        tenure_column if tenure_column and not tenure_column.endswith("_label") else None
    )
    household_column = column_like(df, "hhtyp", "hhcomp")
    household_column = (
        household_column if household_column and not household_column.endswith("_label") else None
    )
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"],
            "value": df["value"],
            "statistic": "mean_total_housing_cost",
            "category": df[tenure_column + "_label"] if tenure_column else "all tenures",
            "household_type": df[household_column + "_label"] if household_column else "all",
            "unit": (df["unit"] if "unit" in df else "PPS") + "/month",
            "series": "ilc_mded03",
        }
    )
    if "incgrp" in df and (df["incgrp"] == "TOTAL").any():
        out = out[df["incgrp"].values == "TOTAL"]
    return frame(
        out,
        measure="housing",
        frequency="A",
        source="Eurostat EU-SILC",
        comparability_note=NOTES["silc_housing"],
    )


def house_price_index_eu(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    df = eurostat(
        fetcher,
        "prc_hpi_a",
        optional={"purchase": ["TOTAL"], "unit": ["I15_A_AVG"]},
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"],
            "value": df["value"],
            "statistic": "house_price_index",
            "unit": "2015=100",
            "series": "prc_hpi_a",
        }
    )
    parts = [out]
    try:  # current year so far from the quarterly index (the annual one lags a year)
        quarterly = eurostat(
            fetcher,
            "prc_hpi_q",
            optional={"purchase": ["TOTAL"], "unit": ["I15_Q"]},
            since=datetime.now().year - 1,
            countries=EU_EUROSTAT_CODES,
        )
        quarterly = pd.DataFrame(
            {
                "iso3": quarterly["iso3"],
                "period": quarterly["time"].astype(str),
                "value": pd.to_numeric(quarterly["value"], errors="coerce"),
            }
        ).dropna()
        have = {(row.iso3, str(row.period)) for row in out.itertuples()}
        quarterly = quarterly.assign(y=quarterly["period"].str[:4])
        annual = quarterly.groupby(["iso3", "y"], as_index=False).agg(
            value=("value", "mean"), n=("value", "size")
        )
        annual = annual[[(i, y) not in have for i, y in zip(annual["iso3"], annual["y"])]]
        parts.append(
            pd.DataFrame(
                {
                    "iso3": annual["iso3"],
                    "period": annual["y"],
                    "value": annual["value"],
                    "statistic": "house_price_index",
                    "unit": "2015=100",
                    "series": "prc_hpi_q",
                    "estimated": True,
                    "method": [f"mean of {n} quarters" for n in annual["n"]],
                }
            )
        )
    except FetchError as e:
        log.warning("Eurostat quarterly HPI skipped: %s", e)
    return frame(
        pd.concat(parts, ignore_index=True),
        measure="housing",
        frequency="A",
        source="Eurostat HPI",
        comparability_note="House price index, all dwellings, purchase prices.",
    )


def rent_index_eu(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """HICP actual rentals for housing (CP041), monthly -> calendar-year means (the
    current year so far): moves curated new-lease rents to the latest month."""
    df = eurostat(
        fetcher,
        "prc_hicp_midx",
        required={"unit": ["I15"], "coicop": ["CP041"]},
        since=max(since or 2015, 2015),
        countries=EU_EUROSTAT_CODES,
    )
    rents = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"].astype(str),
            "value": pd.to_numeric(df["value"], errors="coerce"),
        }
    ).dropna()
    out = annual_from_monthly(rents, set(), ["iso3"])
    return frame(
        out.assign(series="prc_hicp_midx:CP041"),
        measure="housing",
        statistic="rent_index",
        unit="2015=100",
        frequency="A",
        source="Eurostat HICP (actual rentals)",
        comparability_note="Rent index of sitting and new tenants (HICP CP041).",
    )


BIS_HPI = {
    "GBR": "QGBN628BIS",
    "CAN": "QCAN628BIS",
    "CHE": "QCHN628BIS",
    "USA": "QUSN628BIS",
    "GRC": "QGRN628BIS",
}


def house_prices_bis(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """BIS nominal residential property prices (via FRED) where Eurostat has none."""
    parts = []
    for iso3, series_id in BIS_HPI.items():
        try:
            rows = fred(fetcher, series_id)
        except FetchError as e:
            log.warning("FRED %s skipped: %s", series_id, e)
            continue
        rows = rows.assign(year=rows["date"].str[:4])
        annual = rows.groupby("year", as_index=False).agg(
            value=("value", "mean"), n=("value", "size")
        )
        parts.append(
            pd.DataFrame(
                {
                    "iso3": iso3,
                    "period": annual["year"],
                    "value": annual["value"],
                    "estimated": annual["n"] < 4,
                    "series": series_id,
                }
            )
        )
    if not parts:
        raise FetchError("BIS house prices: nothing fetched")
    return frame(
        pd.concat(parts, ignore_index=True),
        measure="housing",
        statistic="house_price_index",
        unit="index",
        frequency="A",
        source="BIS residential property prices (via FRED)",
        comparability_note="Nominal residential property prices.",
    )


CENSUS = "https://api.census.gov/data/{y}/acs/acs1"


def housing_us_acs(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    # The Census API now answers key-less requests with an HTML "Missing Key" page
    # (HTTP 200), which used to be cached as data and then silently skipped.
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        raise FetchError(
            "Census API now requires a key: get one free at "
            "https://api.census.gov/data/key_signup.html and set CENSUS_API_KEY. "
            "US rent falls back to reference_values.csv (ACS 2025 median)."
        )
    rows = []
    for y in range(max(since or 2005, 2005), datetime.now().year):
        if y == 2020:  # no standard 1-year release for 2020
            continue
        params = {"get": "NAME,B25064_001E,B25077_001E", "for": "us:1", "key": key}
        try:
            document = json.loads(
                fetcher.get(
                    CENSUS.format(y=y),
                    params,
                    label=f"census:acs1:{y}",
                    validate=is_json,
                    timeout=30,
                )
            )
        except FetchError as e:
            if "HTTP 404" in str(e) or "unexpected response" in str(e):
                continue  # year not released yet
            raise
        header, values = document[0], document[1]
        record = dict(zip(header, values))
        rows.append(
            {
                "period": str(y),
                "statistic": "median_gross_rent",
                "value": record.get("B25064_001E"),
                "unit": "USD/month",
                "series": "B25064",
            }
        )
        rows.append(
            {
                "period": str(y),
                "statistic": "median_home_value",
                "value": record.get("B25077_001E"),
                "unit": "USD",
                "series": "B25077",
            }
        )
    if not rows:
        raise FetchError("ACS: nothing fetched")
    return frame(
        pd.DataFrame(rows).assign(iso3="USA"),
        measure="housing",
        frequency="A",
        source="Census ACS",
        comparability_note=NOTES["acs"],
    )


ACS_STATE_VARIABLES = {
    "B25113_002E": "rent_recent_gross",
    "B25064_001E": "rent_median_gross",
    "B25077_001E": "home_value",
    "B25103_001E": "re_taxes",
    "B20017_003E": "earn_ft_male",
    "B20017_006E": "earn_ft_female",
    "B19013_001E": "hh_income",
}


def us_states_api(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Per state (+ US): ACS 1-year recent-mover rent, median rent, home value, real-estate
    taxes, full-time earnings and household income (latest year released), and the BEA
    regional price parity (FRED {ST}RPPALL)."""
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        raise FetchError("ACS by state needs CENSUS_API_KEY")
    rows, year = [], None
    for y in range(datetime.now().year - 1, datetime.now().year - 4, -1):
        try:
            got = []
            for geography in ("state:*", "us:1"):
                document = json.loads(
                    fetcher.get(
                        CENSUS.format(y=y),
                        {
                            "get": "NAME," + ",".join(ACS_STATE_VARIABLES),
                            "for": geography,
                            "key": key,
                        },
                        label=f"census:acs1-states:{y}",
                        validate=is_json,
                        timeout=60,
                    )
                )
                got += [dict(zip(document[0], record)) for record in document[1:]]
            year = y
            break
        except FetchError as e:
            if "HTTP 404" in str(e) or "unexpected response" in str(e):
                continue
            raise
    if year is None:
        raise FetchError("ACS by state: no year available")
    for record in got:
        name = "United States" if record["NAME"] == "United States" else record["NAME"]
        for variable, column in ACS_STATE_VARIABLES.items():
            rows.append(
                {
                    "category": name,
                    "statistic": column,
                    "value": record.get(variable),
                    "period": str(year),
                    "series": "ACS1 " + variable,
                }
            )
    names = state_codes()
    for code, name in names.items():
        series_id = "RPPALL" if code == "US" else f"{code}RPPALL"
        try:
            price_parity = fred(fetcher, series_id)
        except FetchError:
            continue
        last = price_parity.iloc[-1]
        rows.append(
            {
                "category": name,
                "statistic": "rpp",
                "value": last["value"],
                "period": str(last["date"])[:4],
                "series": "FRED " + series_id,
            }
        )
    return frame(
        pd.DataFrame(rows).assign(iso3="USA"),
        measure="us_state",
        frequency="A",
        unit="mixed",
        source="Census ACS 1-year / BEA RPP (FRED)",
        comparability_note="US states: ACS medians and BEA regional price parities.",
    )


def state_codes() -> dict[str, str]:
    """State code -> name, from the curated table shipped with the code."""
    path = ROOT / "econsim" / "params" / "us_states.csv"
    t = pd.read_csv(path, comment="#")
    return dict(zip(t["state"], t["name"].replace({"US": "United States"})))


FRED_HOUSING = {
    "HSFMEDUSM052N": ("median_existing_single_family_price", "USD"),
    "MORTGAGE30US": ("mortgage_rate_30y_fixed", "%"),
    "APU000072610": ("electricity_price", "USD/kWh"),
    "APU000072620": ("utility_gas_price", "USD/therm"),
    "GASREGW": ("gasoline_price", "USD/gallon"),
    "CUUR0000SEHA": ("rent_index", "index"),  # CPI rent of primary residence
}


def housing_energy_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    parts = []
    for series_id, (statistic, unit) in FRED_HOUSING.items():
        try:
            rows = fred(fetcher, series_id)
        except FetchError as e:
            log.warning("FRED %s skipped: %s", series_id, e)
            continue
        measure = (
            "housing" if statistic.startswith(("median", "mortgage", "rent")) else "energy_prices"
        )
        parts.append(
            rows.assign(
                iso3="USA",
                period=rows["date"].str[:7],
                statistic=statistic,
                unit=unit,
                series=series_id,
                measure=measure,
            )
        )
    if not parts:
        raise FetchError("No FRED housing/energy series")
    df = pd.concat(parts)
    if since:
        df = df[df["period"].str[:4].astype(int) >= since]
    return frame(
        df,
        frequency="M",
        source="FRED (NAR, Freddie Mac, BLS, EIA)",
        comparability_note="US national series.",
    )


def housing_canada(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    parts = []
    try:  # CMHC average rents, all centres 10k+; we keep two-bedroom
        rows = statcan(
            fetcher,
            "34100133",
            None,
            {"type of unit": ["two bedroom", "two-bedroom"]},
            since=since,
        )
        st = column_like(rows, "type of structure")
        if st:
            rows = rows[rows[st].str.contains("row and apartment|apartment", case=False, na=False)]
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "CAN",
                    "period": rows["REF_DATE"].str[:4],
                    "value": rows["VALUE"],
                    "statistic": "average_rent_2br",
                    "area_type": rows["GEO"],
                    "unit": "CAD/month",
                    "series": "34-10-0133-01",
                    "measure": "housing",
                }
            )
        )
    except FetchError as e:
        log.warning("CMHC rents skipped: %s", e)
    try:  # posted 5-year conventional mortgage rate (Bank of Canada Valet)
        document = json.loads(
            fetcher.get(
                "https://www.bankofcanada.ca/valet/observations/V80691335/json",
                label="boc:V80691335",
            )
        )
        observations = [
            (observation["d"], observation["V80691335"]["v"])
            for observation in document.get("observations", [])
            if observation.get("V80691335", {}).get("v") not in (None, "")
        ]
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "CAN",
                    "period": [date[:7] for date, _ in observations],
                    "value": [value for _, value in observations],
                    "statistic": "mortgage_rate_5y_posted",
                    "unit": "%",
                    "series": "BoC V80691335",
                    "measure": "housing",
                }
            )
        )
    except (FetchError, ValueError, KeyError) as e:
        log.warning("BoC mortgage rate skipped: %s", e)
    try:  # rate actually paid on new insured 5y+ fixed mortgages (posted rates are ~2 pts
        # higher than what borrowers get); insured = under 20% down, like the default plan
        document = json.loads(
            fetcher.get(
                "https://www.bankofcanada.ca/valet/observations/V122667780/json",
                label="boc:V122667780",
            )
        )
        observations = [
            (observation["d"], observation["V122667780"]["v"])
            for observation in document.get("observations", [])
            if observation.get("V122667780", {}).get("v") not in (None, "")
        ]
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "CAN",
                    "period": [date[:7] for date, _ in observations],
                    "value": [value for _, value in observations],
                    "statistic": "mortgage_rate_new_loans",
                    "unit": "%",
                    "series": "BoC V122667780 (funds advanced, insured, fixed 5y+)",
                    "measure": "housing",
                }
            )
        )
    except (FetchError, ValueError, KeyError) as e:
        log.warning("BoC new-mortgage rate skipped: %s", e)
    try:  # regular gasoline, self-serve, by city
        rows = statcan(
            fetcher, "18100001", None, {"type of fuel": "regular unleaded gasoline"}, since=since
        )
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "CAN",
                    "period": rows["REF_DATE"].str[:7],
                    "value": rows["VALUE"],
                    "statistic": "gasoline_price",
                    "area_type": rows["GEO"],
                    "unit": "CAD cents/litre",
                    "series": "18-10-0001-01",
                    "measure": "energy_prices",
                }
            )
        )
    except FetchError as e:
        log.warning("StatCan gasoline skipped: %s", e)
    if not parts:
        raise FetchError("No Canadian housing series")
    df = pd.concat(parts)
    if since:
        df = df[df["period"].str[:4].astype(int) >= since]
    return frame(
        df,
        frequency="M",
        source="StatCan / CMHC / Bank of Canada",
        comparability_note="CMHC rents: purpose-built rentals in centres 10k+; "
        "mortgage rate = rate paid on new insured 5y+ fixed loans "
        "(BoC), else the posted 5y rate (higher).",
    )


BOE_CSV = (
    "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
    "?csv.x=yes&Datefrom=01/Jan/2005&Dateto=now&SeriesCodes={s}&CSVF=TN&UsingCodes=Y"
)


def housing_uk_boe(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    raw = fetcher.get(
        BOE_CSV.format(s="IUMBV34"),
        label="boe:IUMBV34",
        headers={"User-Agent": "Mozilla/5.0 (research script)"},
    )
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = ["date", "value"][: len(df.columns)]
    df["period"] = pd.to_datetime(df["date"], format="%d %b %Y", errors="coerce").dt.strftime(
        "%Y-%m"
    )
    df = df.dropna(subset=["period"])
    out = df.assign(
        iso3="GBR", statistic="mortgage_rate_2y_fixed_75ltv", unit="%", series="BoE IUMBV34"
    )
    return frame(
        out,
        measure="housing",
        frequency="M",
        source="Bank of England",
        comparability_note="Quoted 2-year fixed rate, 75% LTV.",
    )


ECB_API = "https://data-api.ecb.europa.eu/service/data/MIR/"


def mortgage_rates_ecb(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    eu = [
        COUNTRIES[iso3][0] for iso3 in COUNTRIES if COUNTRIES[iso3][3] == "EU"
    ]  # ISO2; GR=Greece
    key = f"M.{'+'.join(eu)}.B.A2C.A.R.A.2250..N"  # currency wildcard (non-euro NAC)
    params = {"format": "csvdata"}
    if since:
        params["startPeriod"] = f"{since}-01"
    df = pd.read_csv(io.BytesIO(fetcher.get(ECB_API + key, params, label="ecb:MIR")), dtype=str)
    df["iso3"] = df["REF_AREA"].map(ISO2_TO_ISO3)
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["TIME_PERIOD"],
            "value": df["OBS_VALUE"],
            "statistic": "mortgage_rate_new_loans",
            "unit": "% p.a.",
            "series": "MIR:" + df.get("KEY", ""),
        }
    )
    return frame(
        out.dropna(subset=["iso3"]),
        measure="housing",
        frequency="M",
        source="ECB MFI interest rates",
        comparability_note="Agreed rate on NEW lending for house purchase, all "
        "fixation periods (actual contracts, not quotes).",
    )


def mortgage_rates_norway_switzerland(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Norway: SSB table 10748, interest on NEW loans secured on dwellings, households,
    all fixation periods (actual contracts). Switzerland: SNB 'zikrepro' MEDIAN offered
    rate on new mortgages (10-year fixed and variable). Iceland has no free API here:
    see reference_values.csv."""
    parts = []
    try:
        query = {
            "query": [
                {"code": "Utlanstype", "selection": {"filter": "item", "values": ["04"]}},
                {"code": "Sektor", "selection": {"filter": "item", "values": ["04b"]}},
                {"code": "Rentebinding", "selection": {"filter": "item", "values": ["99"]}},
            ],
            "response": {"format": "json-stat2"},
        }
        document = json.loads(
            fetcher.get(
                "https://data.ssb.no/api/v0/en/table/10748",
                label="ssb:10748",
                method="POST",
                json_body=query,
                validate=is_json,
            )
        )
        index = document["dimension"]["Tid"]["category"]["index"]
        per = sorted(index, key=index.get)
        values = document["value"]
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "NOR",
                    "period": [period.replace("M", "-") for period in per],
                    "value": values,
                    "statistic": "mortgage_rate_new_loans",
                    "unit": "% p.a.",
                    "series": "SSB 10748",
                    "source": "Statistics Norway",
                    "comparability_note": "Agreed rate on NEW household loans "
                    "secured on dwellings, all fixation periods.",
                }
            )
        )
    except (FetchError, ValueError, KeyError) as e:
        log.warning("SSB mortgage rate skipped: %s", e)
    try:
        raw = fetcher.get(
            "https://data.snb.ch/api/cube/zikrepro/data/csv/en",
            label="snb:zikrepro",
            validate=lambda body: b"zikrepro" in body[:200],
        )
        rows = []
        for line in raw.decode("utf-8-sig").splitlines():
            cells = [x.strip('"') for x in line.split(";")]
            if len(cells) == 4 and cells[1] == "05Q" and cells[2] in ("10", "MV") and cells[3]:
                rows.append(
                    {
                        "period": cells[0],
                        "value": float(cells[3]),
                        "statistic": "mortgage_rate_10y_fixed_median"
                        if cells[2] == "10"
                        else "mortgage_rate_variable_median",
                    }
                )
        monthly = pd.DataFrame(rows)
        parts.append(
            monthly.assign(
                iso3="CHE",
                unit="% p.a.",
                series="SNB zikrepro 05Q",
                source="Swiss National Bank",
                comparability_note="Median rate OFFERED on new mortgages "
                "(bank survey); 10-year fixed is the most common choice.",
            )
        )
    except (FetchError, ValueError) as e:
        log.warning("SNB mortgage rate skipped: %s", e)
    if not parts:
        raise FetchError("No NO/CH mortgage rates")
    df = pd.concat(parts)
    if since:
        df = df[df["period"].str[:4].astype(int) >= since]
    return frame(df, measure="housing", frequency="M")
