"""Cost of living: household spending surveys."""

from __future__ import annotations

import io
import json
import logging
import re
from datetime import datetime

import pandas as pd

from econdata.clients import (
    EU_EUROSTAT_CODES,
    _annual,
    column_like,
    eurostat,
    fred,
    statcan,
    statcan_dimensions,
)
from econdata.config import NOTES
from econdata.fetch import CachedFetcher, FetchError, is_json, is_zip
from econdata.sources.income import ONS, ons_edition_files, ons_editions
from econdata.tidy import frame

log = logging.getLogger("econ")


# Map COICOP (1999) codes to budget categories. Level-3/4 codes refine level-2.
COICOP_CATS = {
    "CP011": "groceries",
    "CP012": "groceries",
    "CP02": "alcohol_tobacco",
    "CP03": "clothing",
    "CP041": "rent_actual",
    "CP042": "rent_imputed_owners",
    "CP043": "home_maintenance",
    "CP044": "water_refuse",
    "CP045": "energy_home",
    "CP05": "furnishings_household",
    "CP06": "health_out_of_pocket",
    "CP071": "vehicle_purchase",
    "CP0722": "fuel_vehicle",
    "CP0721": "vehicle_maintenance",
    "CP0723": "vehicle_maintenance",
    "CP0724": "vehicle_other",
    "CP073": "transport_services",
    "CP08": "phone_internet",
    "CP09": "recreation",
    "CP10": "education",
    "CP11": "restaurants_hotels",
    "CP1252": "insurance_home",
    "CP1253": "insurance_health",
    "CP1254": "insurance_vehicle",
    "CP125": "insurance_other",
    "CP12": "personal_misc",
}


LEVEL2 = [
    "CP01",
    "CP02",
    "CP03",
    "CP04",
    "CP05",
    "CP06",
    "CP07",
    "CP08",
    "CP09",
    "CP10",
    "CP11",
    "CP12",
]


HOUSEHOLD_COUPLE = [
    r"two adults younger than 65",
    r"^two adults$",
    r"two adults(?!.*child)(?!.*65 years or over)",
]


HOUSEHOLD_ONE_CHILD = [r"two adults (?:with|and) one dependent child"]


HOUSEHOLD_ANY_CHILDREN = [r"^two adults with dependent children$"]


HBS_AVERAGE_CHILDREN = 1.7  # approx. EU mean children in 2-adult households with children


SHS_AVERAGE_CHILDREN = 1.8  # approx. Canada, couples with children


CE_AVERAGE_CHILDREN = 1.9  # BLS CE: married couple with children (~1.9 children)


HOUSEHOLD_EXCLUDE = r"at least one aged 65|65 years or over"


def _hbs(fetcher: CachedFetcher, code: str, since: int | None) -> pd.DataFrame:
    return eurostat(fetcher, code, since=since, countries=EU_EUROSTAT_CODES)


def spending_eu_hbs(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Raw HBS tables; the couple budget is assembled in derive_couple_budget()."""
    parts = []
    for code, kind in [
        ("hbs_exp_t134", "total_by_hhtype"),
        ("hbs_exp_t136", "total_by_urb"),
        ("hbs_str_t224", "share_by_hhtype"),
        ("hbs_str_t226", "share_by_urb"),
        ("hbs_exp_t121", "level_by_coicop"),
    ]:
        try:
            df = _hbs(fetcher, code, since)
        except FetchError as e:
            log.warning("HBS %s skipped: %s", code, e)
            continue
        household_column = column_like(df, "hhtyp", "hhcomp")
        household_column = (
            household_column
            if household_column and not household_column.endswith("_label")
            else None
        )
        out = pd.DataFrame(
            {
                "iso3": df["iso3"],
                "period": df["time"],
                "value": df["value"],
                "statistic": kind,
                "category": df["coicop"] if "coicop" in df else "TOTAL",
                "household_type": df[household_column + "_label"]
                if household_column
                else "all households",
                "area_type": df["deg_urb_label"] if "deg_urb" in df else "all areas",
                "unit": df["unit"] if "unit" in df else "",
                "series": code + (":" + df[household_column] if household_column else ""),
            }
        )
        parts.append(out)
    if not parts:
        raise FetchError("No HBS tables fetched")
    return frame(
        pd.concat(parts),
        measure="household_spending_raw",
        frequency="5-yearly",
        source="Eurostat HBS",
        comparability_note=NOTES["hbs"],
    )


HICP_CODES = [
    "CP00",
    "CP01",
    "CP011",
    "CP012",
    "CP02",
    "CP03",
    "CP04",
    "CP041",
    "CP043",
    "CP044",
    "CP045",
    "CP05",
    "CP06",
    "CP07",
    "CP071",
    "CP072",
    "CP0721",
    "CP0722",
    "CP0723",
    "CP0724",
    "CP073",
    "CP08",
    "CP09",
    "CP10",
    "CP11",
    "CP12",
    "CP124",
    "CP125",
    "CP1252",
    "CP1253",
    "CP1254",
]


# US CPI components (FRED, seasonally adjusted where available) for each budget line
# FRED ids; "BLS:" = only on the BLS public API (car insurance, day care: not on FRED)
US_CPI_PARTS = {
    "all": "CPIAUCSL",
    "groceries": "CUSR0000SAF11",
    "restaurants_hotels": "CUSR0000SEFV",
    "alcohol_tobacco": "CUSR0000SAF116",
    "clothing": "CPIAPPSL",
    "furnishings_household": "CUSR0000SAH3",
    "household_operations": "CUSR0000SAH3",
    "utilities_phone": "CUSR0000SAH2",
    "health_out_of_pocket": "CPIMEDSL",
    "insurance_health": "CUSR0000SAM2",
    "recreation": "CPIRECSL",
    "education": "CUSR0000SAE1",
    "transport_services": "CUSR0000SAS4",
    "personal_misc": "CPIOGSSL",
    "vehicle_purchase": "CUSR0000SETA02",
    "vehicle_running": "CUSR0000SETD",
    "insurance_vehicle": "BLS:CUUR0000SETE",
    "childcare": "BLS:CUUR0000SEEB03",
    "rent": "CUSR0000SEHA",
}


BLS_API = "https://api.bls.gov/publicAPI/v1/timeseries/data/"


def bls_series(fetcher: CachedFetcher, series_id: str, first: int = 1995) -> pd.DataFrame:
    """A BLS series (public API v1, no key: 10 years per request) as date/value."""
    rows = []
    last = datetime.now().year
    for year_from in range(first, last + 1, 10):
        document = json.loads(
            fetcher.get(
                BLS_API,
                label=f"bls:{series_id}:{year_from}",
                validate=is_json,
                timeout=60,
                method="POST",
                json_body={
                    "seriesid": [series_id],
                    "startyear": str(year_from),
                    "endyear": str(min(year_from + 9, last)),
                },
            )
        )
        if document.get("status") != "REQUEST_SUCCEEDED":
            raise FetchError(f"BLS {series_id}: {document.get('message')}")
        for series in document["Results"]["series"]:
            for point in series["data"]:
                if str(point["period"]).startswith("M") and point["period"] != "M13":
                    rows.append(
                        {
                            "date": f"{point['year']}-{point['period'][1:]}-01",
                            "value": point["value"],
                        }
                    )
    if not rows:
        raise FetchError(f"BLS {series_id}: no data")
    return pd.DataFrame(rows).drop_duplicates("date").sort_values("date")


def cpi_series(fetcher: CachedFetcher, series_id: str) -> pd.DataFrame:
    return (
        bls_series(fetcher, series_id[4:])
        if series_id.startswith("BLS:")
        else fred(fetcher, series_id)
    )


def hicp_eurostat(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    df = eurostat(
        fetcher,
        "prc_hicp_aind",
        optional={"unit": ["INX_A_AVG"], "coicop": HICP_CODES},
        since=since,
        countries=EU_EUROSTAT_CODES,
    )
    df = df[df["unit"] == "INX_A_AVG"] if "unit" in df else df
    out = pd.DataFrame(
        {
            "iso3": df["iso3"],
            "period": df["time"],
            "value": df["value"],
            "statistic": "hicp_index",
            "category": df["coicop"],
            "unit": "index",
            "series": "prc_hicp_aind:" + df["coicop"],
        }
    )
    return frame(
        out,
        measure="price_level",
        frequency="A",
        source="Eurostat HICP",
        comparability_note="Harmonised index of consumer prices, annual average.",
    )


def prices_us_cpi_parts(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """US CPI by component (annual averages of complete years), to see which costs have
    been rising faster than prices in general."""
    parts = []
    for key, series_id in US_CPI_PARTS.items():
        try:
            monthly = cpi_series(fetcher, series_id)
        except FetchError as e:
            log.warning("FRED %s skipped: %s", series_id, e)
            continue
        annual = _annual(monthly)  # complete years (one missing month filled)
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "USA",
                    "period": annual.index.astype(str),
                    "value": annual.values,
                    "category": key,
                    "series": f"FRED {series_id}",
                }
            )
        )
    if not parts:
        raise FetchError("no US CPI components")
    return frame(
        pd.concat(parts, ignore_index=True),
        measure="price_level",
        statistic="cpi_component",
        unit="index",
        frequency="A",
        source="BLS CPI by component (FRED)",
    )


# BLS relative importance of CPI-U components, December 2024 (shares of all items):
# shelter 35.4 = owners' equivalent rent 26.2 + rent 7.6 + lodging away 1.4 + insurance
HCI_WEIGHTS = {"ex_shelter": 0.646, "rent": 0.090, "owners": 0.264}


HCI_RATE_YEARS = 7  # existing loans: the 30-year rate averaged over this many years


def household_cost_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """What US households pay, not what the CPI's housing concept says: the CPI less
    shelter, renters' rents, and for owners what owning costs in interest - home prices x
    mortgage rates (instead of the CPI's imputed 'owners' equivalent rent'; as the UK's
    Household Costs Indices, and Bolhuis, Cramer, Schulz & Summers 2024, 'The Cost of
    Money is Part of the Cost of Living'). Existing loans carry the 30-year rate averaged
    over 7 years (most owners locked in or refinanced earlier). Weights: BLS relative
    importance, Dec 2024. Rows: 12-month, 5- and 10-year rates of this index and the CPI."""
    monthly = {}
    for k, series_id in (
        ("cpi", "CPIAUCSL"),
        ("ex_shelter", "CUSR0000SA0L2"),
        ("rent", "CUSR0000SEHA"),
        ("hpi", "CSUSHPISA"),
        ("m", "MORTGAGE30US"),
    ):
        series = fred(fetcher, series_id)
        x = pd.Series(
            pd.to_numeric(series["value"], errors="coerce").to_numpy(),
            index=pd.to_datetime(series["date"]),
        ).dropna()
        monthly[k] = x.resample("MS").mean()
    series = pd.concat(monthly, axis=1, sort=True)
    series[["cpi", "ex_shelter", "rent"]] = series[["cpi", "ex_shelter", "rent"]].interpolate(
        limit=2, limit_area="inside"
    )  # October 2025: not collected (shutdown)
    series["m_stock"] = series["m"].rolling(12 * HCI_RATE_YEARS, min_periods=12 * 5).mean()
    series["owners"] = series["hpi"] * series["m_stock"]
    series = series.dropna(subset=["cpi", "ex_shelter", "rent", "owners"])
    if len(series) < 12 * 11:
        raise FetchError("household cost index: too little overlapping history")
    last = series.index[-1]

    def growth(k: str, months: int) -> float:
        return float(series[k].iloc[-1] / series[k].iloc[-1 - months])

    rows = []
    for n, label in ((1, "12m"), (5, "5y"), (10, "10y")):
        # chained yearly (same month), the weights reset each year
        hci = cpi = 1.0
        for j in range(n):
            start, end = -1 - 12 * (j + 1), -1 - 12 * j
            hci *= sum(
                weight * series[k].iloc[end] / series[k].iloc[start]
                for k, weight in HCI_WEIGHTS.items()
            )
            cpi *= series["cpi"].iloc[end] / series["cpi"].iloc[start]
        for item, value in (("hci", hci), ("cpi", cpi)):
            rows.append(
                {
                    "iso3": "USA",
                    "period": str(last.date())[:7],
                    "category": f"{item}_{label}",
                    "value": 100 * (value ** (1 / n) - 1),
                    "method": "household cost index: CPI less shelter (FRED "
                    "CUSR0000SA0L2), rent (CUSR0000SEHA), owners' interest = Case-Shiller "
                    f"(CSUSHPISA) x 30-year rate, {HCI_RATE_YEARS}-year average "
                    "(MORTGAGE30US); BLS weights Dec 2024"
                    if item == "hci"
                    else "CPI-U (FRED CPIAUCSL)",
                }
            )
    return frame(
        pd.DataFrame(rows),
        measure="price_level",
        statistic="household_cost",
        unit="%/yr",
        frequency="M",
        source="FRED (BLS, S&P Case-Shiller, Freddie Mac)",
    )


def inflation_outlook_us(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """What bond markets expect US inflation to be: 5-year breakeven (TIPS vs nominal
    Treasuries) and the 5-year, 5-year-forward rate (FRED, daily -> monthly means)."""
    parts = []
    for series_id, statistic in (("T5YIE", "breakeven_5y"), ("T5YIFR", "forward_5y5y")):
        daily = fred(fetcher, series_id)
        monthly = daily.assign(period=daily["date"].str[:7]).groupby("period")["value"].mean()
        parts.append(
            pd.DataFrame(
                {
                    "iso3": "USA",
                    "period": monthly.index,
                    "value": monthly.values,
                    "statistic": statistic,
                    "series": f"FRED {series_id}",
                }
            )
        )
    return frame(
        pd.concat(parts, ignore_index=True),
        measure="inflation_outlook",
        unit="% p.a.",
        frequency="M",
        source="FRED (Federal Reserve Board)",
    )


CE_ITEMS = [
    "TOTALEXP",
    "FOODHOME",
    "FOODAWAY",
    "ALCBEVG",
    "HOUSING",
    "SHELTER",
    "OWNDWELL",
    "RNTDWELL",
    "UTILS",
    "HHOPER",
    "HKPGSUPP",
    "HHFURNSH",
    "APPAREL",
    "TRANS",
    "VEHPURCH",
    "GASOIL",
    "VEHOTHER",
    "VEHINSUR",
    "PUBTRANS",
    "HEALTH",
    "HLTHINSR",
    "ENTRTAIN",
    "PERSCARE",
    "EDUCATN",
    "MISC",
    "CASHCONT",
    "PERINSPN",
]


CE_GROUPS = {
    "LB0603M": "married couple only",
    "LB0605M": "married couple, oldest child under 6",
    "LB0606M": "married couple, oldest child 6-17",
}


CE_AGE = {"LB0403M": "age 25-34", "LB0404M": "age 35-44"}


def spending_us_ce(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    parts = []
    combos = [(i, group, label) for i in CE_ITEMS for group, label in CE_GROUPS.items()]
    combos += [("TOTALEXP", group, label) for group, label in CE_AGE.items()]
    for item, group, label in combos:
        series_id = f"CXU{item}{group}"
        try:
            rows = fred(fetcher, series_id)
        except FetchError:
            continue
        parts.append(
            rows.assign(
                iso3="USA",
                period=rows["date"].str[:4],
                category=item,
                household_type=label,
                series=series_id,
            )
        )
    if not parts:
        raise FetchError("No CE series on FRED")
    df = pd.concat(parts)
    if since:
        df = df[df["period"].astype(int) >= since]
    return frame(
        df,
        measure="household_spending",
        statistic="mean",
        frequency="A",
        unit="USD/year",
        area_type="all areas",
        source="BLS CE (via FRED)",
        comparability_note=NOTES["ce"],
    )


def spending_canada_shs(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    parts = []
    for product_id, group_keyword, kind in [
        ("11100224", "household type", "household_type"),
        ("11100226", "size of area", "area_type"),
    ]:
        try:
            table = statcan(fetcher, product_id, "Canada", since=since)
        except FetchError as e:
            log.warning("SHS %s skipped: %s", product_id, e)
            continue
        line_column = column_like(table, "expenditure", "spending")
        group_column = column_like(table, group_keyword)
        statistic_column = column_like(table, "statistic")
        if statistic_column:
            is_average = table[statistic_column].str.contains("average", case=False, na=False)
            if is_average.any():
                table = table[is_average]
        if line_column is None or group_column is None:
            log.warning("SHS %s: unexpected columns %s", product_id, statcan_dimensions(table))
            continue
        row = {
            "iso3": "CAN",
            "period": table["REF_DATE"].str[:4],
            "value": table["VALUE"],
            "category": table[line_column],
            "series": product_id,
        }
        row[kind] = table[group_column]
        parts.append(pd.DataFrame(row))
    if not parts:
        raise FetchError("No SHS tables parsed")
    return frame(
        pd.concat(parts),
        measure="household_spending",
        statistic="mean",
        frequency="A",
        unit="CAD/year",
        source="StatCan SHS",
        comparability_note=NOTES["shs"],
    )


# Household composition is Table A23, in WORKBOOK 2 ("expenditure by income"), not
# workbook 4. Editions (fye2025, fye2026, ...) are discovered from the /data JSON.
FAMILY_SPENDING_WORKBOOK_2 = (
    "/peoplepopulationandcommunity/personalandhouseholdfinances/expenditure/datasets/"
    "familyspendingworkbook2expenditurebyincome"
)


FAMILY_SPENDING_WORKBOOK_1 = (
    "/peoplepopulationandcommunity/personalandhouseholdfinances/expenditure/datasets/"
    "familyspendingworkbook1detailedexpenditureandtrends"
)


def _ons_latest_xlsx(fetcher: CachedFetcher, dataset: str, default_file: str) -> tuple[bytes, str]:
    editions = ons_editions(fetcher, dataset) or [dataset + "/fye2025"]
    for edition in editions[:2]:
        files = [uri for uri in ons_edition_files(fetcher, edition) if uri.endswith(".xlsx")] or [
            f"{edition}/{default_file}"
        ]
        try:
            return fetcher.get(
                ONS + "/file?uri=" + files[0], label=f"ons:{edition[-40:]}", validate=is_zip
            ), edition.rsplit("/", 1)[1]
        except FetchError as e:
            log.warning("ONS %s: %s", edition, e)
    raise FetchError(f"ONS {dataset}: no downloadable edition")


def _number(text) -> float:
    return pd.to_numeric(str(text).replace(",", "").strip(), errors="coerce")


def parse_family_spending_by_household(content: bytes) -> list[dict]:
    """Table A23: the column header is spread over ~7 rows ('Two adults' / 'with one
    child' / 'with two children'); rows are COICOP 1..13 and 'Total expenditure'."""
    grid = pd.read_excel(io.BytesIO(content), sheet_name="A23", header=None, dtype=str).fillna("")
    first = next(
        i for i in range(len(grid)) if str(grid.iat[i, 0]).lower().startswith("weighted number")
    )
    top = next(i for i in range(first) if "retired" in " ".join(grid.iloc[i]).lower())
    wanted, group, subgroup = {}, "", ""
    for j in range(2, grid.shape[1]):
        group_text = str(grid.iat[top, j]).strip().lower()
        subgroup = (
            group_text or subgroup
        )  # 'Retired households' / 'Non-retired' / 'Retired and non-retired'
        header = " ".join(" ".join(grid.iloc[top + 1 : first, j].astype(str)).split()).lower()
        if not header:
            continue
        if match := re.match(r"^(.*?(?:one|two|three or more) (?:adults?|person))", header):
            group = match.group(1)
        full = f"{subgroup} | " + (
            header if not header.startswith("with") else f"{group} {header}"
        )
        if subgroup.startswith("non-retired") and full.endswith("two adults"):
            wanted[j] = "two adults"
        elif re.search(r"two adults with one child", full):
            wanted[j] = "two adults, one child"
        elif re.search(r"two adults.*with two children", full):
            wanted[j] = "two adults, two children"
    rows = []
    for i in range(first, len(grid)):
        code = str(grid.iat[i, 0]).strip()
        if re.fullmatch(r"\d{1,2}", code) and 1 <= int(code) <= 13:
            cat = f"CP{int(code):02d}"
        elif code.lower().startswith("total expenditure"):
            cat = "TOTAL"
        else:
            continue
        for j, household in wanted.items():
            value = _number(grid.iat[i, j])
            if pd.notna(value):
                rows.append({"category": cat, "household_type": household, "value": value})
        if cat == "TOTAL":
            break
    return rows


def parse_family_spending_housing_split(content: bytes) -> dict[str, float]:
    """All-household shares of COICOP 4 sub-groups (4.1 net rent, 4.2 maintenance,
    4.3 water & dwelling services, 4.4 energy) from Table A1."""
    grid = pd.read_excel(io.BytesIO(content), sheet_name="A1", header=None, dtype=str).fillna("")
    values = {}
    for i in range(len(grid)):
        cells = [str(x).strip() for x in grid.iloc[i] if str(x).strip()]
        if len(cells) >= 3 and cells[0] in ("4", "4.1.3", "4.2", "4.3", "4.4"):
            values.setdefault(cells[0], _number(cells[2]))
    if not values.get("4"):
        return {}
    return {k: value / values["4"] for k, value in values.items() if k != "4" and pd.notna(value)}


def spending_uk_family(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """ONS Family Spending A23 (GBP/week): 2 non-retired adults, 2 adults + 1 child,
    2 adults + 2 children. COICOP 4 ('housing (net), fuel & power') is split into
    rent / maintenance / water / energy using the all-household structure of A1."""
    raw, edition = _ons_latest_xlsx(
        fetcher, FAMILY_SPENDING_WORKBOOK_2, "workbook2expenditurebyincome.xlsx"
    )
    rows = parse_family_spending_by_household(raw)
    if not rows:
        raise FetchError("Family Spending: Table A23 two-adult columns not found")
    fiscal_year_end = int(re.search(r"(\d{4})", edition).group(1))
    split = {}
    try:
        raw1, _ = _ons_latest_xlsx(
            fetcher, FAMILY_SPENDING_WORKBOOK_1, "workbook1detailedexpenditureandtrends.xlsx"
        )
        split = parse_family_spending_housing_split(raw1)
    except (FetchError, ValueError, StopIteration) as e:
        log.warning("Family Spending A1 split skipped: %s", e)
    out = []
    for row in rows:
        if row["category"] == "CP04" and split:
            for code, subline in [
                ("4.1.3", "CP041"),
                ("4.2", "CP043"),
                ("4.3", "CP044"),
                ("4.4", "CP045"),
            ]:
                if code in split:
                    out.append(
                        {
                            **row,
                            "category": subline,
                            "value": row["value"] * split[code],
                            "estimated": True,
                            "method": f"CP04 x all-household share of {code} (A1)",
                        }
                    )
        out.append(row)
    df = pd.DataFrame(out).assign(
        iso3="GBR", period=str(fiscal_year_end - 1), series=f"Family Spending {edition} A23"
    )
    df["estimated"] = df.get("estimated", False)
    df["estimated"] = df["estimated"].fillna(False).astype(bool)
    return frame(
        df.drop_duplicates(["category", "household_type"]),
        measure="household_spending",
        statistic="mean",
        frequency="A",
        unit="GBP/week",
        area_type="all areas",
        source=f"ONS Family Spending {edition.upper()}",
        comparability_note=NOTES["ons_fs"],
    )


def spending_canada_mbm(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """Market Basket Measure: cost of a *modest* basket for 2 adults + 2 children,
    by region incl. rural and small-population areas. A floor, not a typical spend."""
    table = statcan(fetcher, "11100066", None, since=since)
    component_column = column_like(table, "component")
    base = column_like(table, "base")
    if base:
        newest = sorted(table[base].dropna().unique())[-1]
        table = table[table[base] == newest]
    out = pd.DataFrame(
        {
            "iso3": "CAN",
            "period": table["REF_DATE"],
            "value": table["VALUE"],
            "category": table[component_column] if component_column else "total",
            "area_type": table["GEO"],
            "statistic": "mbm_threshold",
            "household_type": "2 adults + 2 children (reference family)",
            "series": "11-10-0066-01",
        }
    )
    return frame(
        out,
        measure="cost_floor",
        frequency="A",
        unit="CAD/year",
        source="StatCan MBM",
        comparability_note=(
            "Poverty-line basket (modest living standard) for 2 adults + 2 kids; "
            "divide by sqrt(4)/sqrt(2)=1.414 for a couple."
        ),
    )
