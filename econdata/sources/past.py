"""The more distant past, for backtests that start before today's series begin.

* Jorda-Schularick-Taylor Macrohistory Database (release 6; macrohistory.net): consumer
  prices, wages, home prices, rents, long and short rates, bill and stock-market returns
  and unemployment, yearly since 1870 for 18 advanced economies (to 2020). Used to carry
  each country's history back before its own statistical series start.
* The Federal Reserve's household wealth surveys before the modern SCF (1989-): the 1962
  Survey of Financial Characteristics of Consumers (SFCC: wealth at 31 December 1962,
  income for 1962) and the 1983 Survey of Consumer Finances - the same concepts as the
  SCF summary extract (financial assets, retirement accounts, homes, mortgages, wages).
* The Bank of Italy's Survey on Household Income and Wealth (SHIW, historical archive,
  1977-2022 in euro): the one European wealth survey with household records over decades.

Money in each survey is in that survey's own year's prices (euro for the SHIW; the
archive converts lire at 1,936.27).
"""

from __future__ import annotations

import io
import logging
import zipfile

import numpy as np
import pandas as pd

from econdata.fetch import CachedFetcher, FetchError, is_zip
from econdata.tidy import frame

log = logging.getLogger("econ")

JST_URL = "https://www.macrohistory.net/app/download/9834512469/JSTdatasetR6.xlsx"
# the file is a Stata dataset despite its name
JST_SERIES = {
    "cpi": "cpi",  # consumer prices, 1990 = 100
    "wage": "wage",  # nominal wages, index
    "hpnom": "hpi",  # nominal house prices, index
    "rent_ipolated": "rent",  # rents, index (interpolated where a year is missing)
    "housing_rent_yd": "rent_yield",  # rental yield (rent / home price)
    "ltrate": "y10",  # long-term government bond yield, %
    "stir": "tbill3m",  # short-term interest rate, %
    "bill_rate": "tbill_return",  # bill return, fraction
    "eq_tr": "equity_return",  # stock-market total return, fraction
    "unemp": "unemployment",  # unemployment rate, %
}
JST_FRACTIONS = {"bill_rate", "eq_tr"}  # returned as % per year


def is_stata(body: bytes) -> bool:
    """Stata 118/119 files start with '<stata_dta>'; older ones with a version byte."""
    return body[:11] == b"<stata_dta>" or body[:1] in (b"\x71", b"\x72", b"\x73")


def macrohistory(fetcher: CachedFetcher, since: int | None) -> pd.DataFrame:
    """The Macrohistory Database's prices, wages, home prices, rents, rates, returns and
    unemployment by country and year (measure 'macrohistory'; statistic as in
    us_history / eu_history)."""
    body = fetcher.get(JST_URL, label="jst:r6", validate=is_stata, timeout=180)
    table = pd.read_stata(io.BytesIO(body))
    rows = []
    for column, statistic in JST_SERIES.items():
        values = table[["iso", "year", column]].dropna()
        scale = 100.0 if column in JST_FRACTIONS else 1.0
        rows.append(
            pd.DataFrame(
                {
                    "iso3": values["iso"].astype(str),
                    "statistic": statistic,
                    "period": values["year"].astype(int).astype(str),
                    "value": values[column].astype(float) * scale,
                    "series": f"JST R6 {column}",
                }
            )
        )
    return frame(
        pd.concat(rows, ignore_index=True),
        measure="macrohistory",
        frequency="A",
        unit="index / % / % per year",
        source="Jorda-Schularick-Taylor Macrohistory Database R6",
    )


# ---------------------------------------------------------------- US: 1962 and 1983
FEDERAL_RESERVE_FILES = "https://www.federalreserve.gov/econres/files/"
SFCC_ZIP = FEDERAL_RESERVE_FILES + "6263_sfcc6263s.zip"  # Stata
SCF_1983_ZIP = FEDERAL_RESERVE_FILES + "1983_scf83b.ascii.zip"  # fixed width
SCF_1983_LAYOUT = FEDERAL_RESERVE_FILES + "1983_83bmap.txt"  # name, format, width, end column


def _positive_sum(table: pd.DataFrame, columns: list[str]) -> pd.Series:
    return table[columns].clip(lower=0).sum(axis=1)


def _education_class(years_of_school: pd.Series) -> np.ndarray:
    """SCF EDCL from years of school: 1 no high school, 2 high school, 3 some college,
    4 college degree."""
    years = years_of_school.astype(float).to_numpy()
    return np.select([years < 12, years == 12, years < 16], [1, 2, 3], 4)


def sfcc_1962(fetcher: CachedFetcher) -> pd.DataFrame:
    """Every family in the 1962 SFCC in the layout of scf_households (wealth at the end
    of 1962, wages in 1962): labelled 1963, as an SCF wave would be."""
    body = fetcher.get(SFCC_ZIP, label="fed:sfcc6263", validate=is_zip, timeout=180)
    archive = zipfile.ZipFile(io.BytesIO(body))
    name = next(n for n in archive.namelist() if n.lower().endswith(".dta"))
    families = pd.read_stata(archive.open(name))
    families = families[families["v180"].between(17, 98)]

    def holdings(numbers) -> pd.Series:
        return _positive_sum(families, [f"v{n}" for n in numbers])

    # codebook (sfcc6263 V-variables): amounts held at 31 Dec 1962
    retirement = holdings([101, 102])  # profit-sharing and retirement plans (withdrawable)
    financial = (
        holdings(range(5, 8))  # checking accounts
        + holdings(range(8, 11))  # US savings bonds
        + holdings(range(11, 19))  # other US government securities
        + holdings([19, 20, 21])  # state, local and corporate bonds
        + holdings(range(22, 25))  # mortgages held as assets
        + holdings(range(26, 29))  # loans to individuals
        + holdings(range(39, 42))  # cash value of life insurance
        + holdings(range(45, 70))  # savings accounts and shares
        + holdings(range(70, 75))  # stocks and mutual funds
        + retirement
        + holdings([109])  # credit balances at brokers
        - holdings([110])  # debit balances at brokers
    )
    education_years = families["v184"].where(families["v184"] < 99, 12)
    married = np.where(families["v182"] == 1, 1, 2)  # 1 married, wife present
    households = pd.DataFrame(
        {
            "wgt": families["v4"] / 1000,  # weights in thousandths
            "age": families["v180"].astype(int),
            "married": married,
            "edcl": _education_class(education_years),
            "kids": families["v196"].where(families["v196"] < 99, 0).astype(int),
            "fin": financial,
            "retqliq": retirement,
            "houses": families["v103"].clip(lower=0),  # value of the home
            "mrthel": families["v104"].clip(lower=0),  # mortgage on it
            "edn_inst": 0.0,
            "wageinc": holdings([125, 126]),  # head's and wife's wages and salaries
            "year": 1963,
        }
    )
    households["networth"] = households["fin"] + households["houses"] - households["mrthel"]
    households["income"] = households["wageinc"]
    return households


# SCF 1983 (B-variables, codebook codebk83): weight, age, marital status, education,
# children, wages, total income, financial assets, debts against them, retirement accounts
# (IRA/Keogh, withdrawable pensions), home value and mortgage
SCF_1983_VARIABLES = {
    "B3016": "wgt",
    "B4503": "age",
    "B3112": "marital_status",
    "B3113": "education",
    "B3104": "kids",
    "B3205": "wageinc",
    "B3201": "income",
    "B3303": "financial_assets",
    "B3601": "financial_debt",
    "B3446": "ira_keogh",
    "B3306": "pension_withdrawable",
    "B3708": "houses",
    "B4001": "mrthel",
}


def scf_1983(fetcher: CachedFetcher) -> pd.DataFrame:
    """Every family in the 1983 SCF in the layout of scf_households."""
    layout = pd.read_csv(
        io.BytesIO(fetcher.get(SCF_1983_LAYOUT, label="fed:scf83map", timeout=60)),
        sep="\t",
        header=None,
        names=["name", "format", "width", "end"],
    )
    layout = layout[layout["name"].astype(str).str.match(r"^B\d+$")].set_index("name")
    needed = list(SCF_1983_VARIABLES)
    columns = [
        (int(layout.loc[k, "end"]) - int(layout.loc[k, "width"]), int(layout.loc[k, "end"]))
        for k in needed
    ]
    body = fetcher.get(SCF_1983_ZIP, label="fed:scf83", validate=is_zip, timeout=300)
    archive = zipfile.ZipFile(io.BytesIO(body))
    families = pd.read_fwf(
        archive.open(archive.namelist()[0]),
        colspecs=columns,
        names=needed,
        header=None,
        dtype=str,
    )
    families = families.apply(lambda column: pd.to_numeric(column.str.strip(), errors="coerce"))
    families = families.rename(columns=SCF_1983_VARIABLES)
    families = families[families["age"].between(17, 98)]
    households = pd.DataFrame(
        {
            "wgt": families["wgt"],
            "age": families["age"].astype(int),
            "married": np.where(families["marital_status"] == 1, 1, 2),
            # 1-2 grade school / some high school, 3 high school, 4 some college, 5 degree
            "edcl": families["education"].map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4}).fillna(2),
            "kids": families["kids"].clip(lower=0).fillna(0).astype(int),
            "fin": families["financial_assets"].clip(lower=0)
            - families["financial_debt"].clip(lower=0),
            "retqliq": families["ira_keogh"].clip(lower=0)
            + families["pension_withdrawable"].clip(lower=0),
            "houses": families["houses"].clip(lower=0),
            "mrthel": families["mrthel"].clip(lower=0),
            "edn_inst": 0.0,
            "wageinc": families["wageinc"].clip(lower=0),
            "income": families["income"],
            "year": 1983,
        }
    )
    households["networth"] = households["fin"] + households["houses"] - households["mrthel"]
    return households


def early_us_households(fetcher: CachedFetcher) -> pd.DataFrame:
    """The 1962 SFCC and 1983 SCF families (all ages, married or not); a survey that
    cannot be fetched is left out (the backtests then start later)."""
    surveys = []
    for name, reader in (("SFCC 1962", sfcc_1962), ("SCF 1983", scf_1983)):
        try:
            surveys.append(reader(fetcher))
        except (FetchError, KeyError, ValueError) as e:
            log.warning("%s left out of the backtests: %s", name, str(e)[:160])
    return pd.concat(surveys, ignore_index=True) if surveys else pd.DataFrame()


# ---------------------------------------------------------------- Italy: SHIW
SHIW_ARCHIVE = (
    "https://www.bancaditalia.it/statistiche/tematiche/indagini-famiglie-imprese/"
    "bilanci-famiglie/distribuzione-microdati/documenti/storico/storico_stata.zip"
    "?language_id=1"
)
SHIW_FIRST = 1989  # wealth (ricf) is recorded consistently from the 1989 wave
SHIW_OWNER = {1, 3}  # godab: owns the home (3: under redemption)
SHIW_EDUCATION = {1: 1, 2: 1, 3: 1, 4: 2, 5: 4, 6: 4}  # studio -> SCF-style EDCL
SHIW_MARRIED = 1  # staciv: married


def shiw_households(fetcher: CachedFetcher) -> pd.DataFrame:
    """shiw_households.csv: every SHIW household since 1989 (head of any age, married or
    not): weight, age, marital status, education (EDCL as in the SCF), children under 18,
    net wealth, financial assets, the home's value and mortgage (owners), other debts,
    net labour income (employees' and the self-employed's, after tax), consumption and
    disposable income (incl. the rent owners would pay themselves), and whether the home
    is owned. Euro of the survey year."""
    body = fetcher.get(SHIW_ARCHIVE, label="bancaditalia:shiw", validate=is_zip, timeout=600)
    archive = zipfile.ZipFile(io.BytesIO(body))

    def read(name: str, columns: list[str]) -> pd.DataFrame:
        path = next(n for n in archive.namelist() if n.lower().endswith(f"/{name}.dta"))
        return pd.read_stata(archive.open(path), columns=columns)

    members = read("comp", ["nquest", "anno", "par", "eta", "studio", "staciv"])
    wealth = read("ricf", ["nquest", "anno", "w", "af", "pf", "pf1", "ar1"])
    income = read("rfam", ["nquest", "anno", "yl", "ym"])
    spending = read("cons", ["nquest", "anno", "c", "y"])  # consumption, disposable income
    weights = read("peso", ["nquest", "anno", "pesopop"])
    tenure = read("fami", ["nquest", "anno", "godab"])
    home = read("imma", ["nquest", "anno", "valabit"]).drop_duplicates(["nquest", "anno"])
    head = members[members["par"] == 1].drop_duplicates(["nquest", "anno"])
    children = (
        members[(members["par"] == 3) & (members["eta"] < 18)]
        .groupby(["nquest", "anno"])
        .size()
        .rename("kids")
    )
    keys = ["nquest", "anno"]
    households = (
        head.merge(wealth, on=keys)
        .merge(income, on=keys)
        .merge(spending, on=keys, how="left")
        .merge(weights, on=keys)
        .merge(tenure, on=keys, how="left")
        .merge(home, on=keys, how="left")
        .merge(children, on=keys, how="left")
    )
    households = households[households["anno"] >= SHIW_FIRST]
    owner = households["godab"].isin(SHIW_OWNER).to_numpy()
    main_debt = households["pf1"].fillna(0.0).to_numpy()
    return pd.DataFrame(
        {
            "year": households["anno"].astype(int).to_numpy(),
            "wgt": households["pesopop"].to_numpy(),
            "age": households["eta"].astype(int).to_numpy(),
            "married": np.where(households["staciv"] == SHIW_MARRIED, 1, 2),
            "edcl": households["studio"].map(SHIW_EDUCATION).fillna(2).astype(int).to_numpy(),
            "kids": households["kids"].fillna(0).astype(int).to_numpy(),
            "networth": households["w"].to_numpy(),
            "fin": households["af"].to_numpy(),
            # the home's value (else all real estate) and its mortgage, for owners
            "houses": np.where(owner, households["valabit"].fillna(households["ar1"]), 0.0),
            "mrthel": np.where(owner, main_debt, 0.0),
            "otherdebt": np.where(owner, 0.0, main_debt)
            + (households["pf"] - households["pf1"]).fillna(0.0).to_numpy(),
            "wageinc_net": (households["yl"].fillna(0) + households["ym"].fillna(0))
            .clip(lower=0)
            .to_numpy(),
            "consumption": households["c"].to_numpy(),
            "disposable_income": households["y"].to_numpy(),
            "owner": owner,
        }
    )


# ---------------------------------------------------------------- inheritances
SCF_INHERITANCE_ZIP = FEDERAL_RESERVE_FILES + "scf2022s.zip"  # full public data, Stata
SCF_INHERITANCE_YEAR = 2022
INHERITANCE_WINDOW = 20  # receipts in the last 20 years before the survey (recall fades)
INHERITANCE_AGE_BANDS = (20, 30, 40, 50, 60, 70)  # head's age at receipt, from
INHERITANCE_RECEIPTS = (  # each receipt: type, value when received, year received
    ("x5803", "x5804", "x5805"),
    ("x5808", "x5809", "x5810"),
    ("x5813", "x5814", "x5815"),
)
SCF_DEGREE_FROM = 12  # x5931 (education, 2016-): 12 bachelor's, 13 master's, 14 doctorate
INHERITANCE_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
WAGE_HOURS_PER_YEAR = 2080  # us_history "wage" is hourly (FRED AHETPI): x 40 h x 52 weeks


def scf_inheritances(fetcher: CachedFetcher, us_history: pd.DataFrame) -> pd.DataFrame:
    """inheritances.csv: inheritances, trusts and large gifts received, from the 2022 SCF's
    question on each one received (value when received, year): the chance a household
    receives one in a year, by the head's age then and degree, and the amounts in years
    of the average US wage of the year received (deciles). Receipts in the 20 years
    before the survey; implicates averaged (weights / 5)."""
    body = fetcher.get(SCF_INHERITANCE_ZIP, label="fed:scf2022_full", validate=is_zip, timeout=600)
    archive = zipfile.ZipFile(io.BytesIO(body))
    columns = ["x14", "x5931", "x42001"] + [
        column for receipt in INHERITANCE_RECEIPTS for column in receipt
    ]
    survey = pd.read_stata(
        archive.open(archive.namelist()[0]), columns=columns, convert_categoricals=False
    )
    survey["weight"] = survey["x42001"] / 5
    survey["degree"] = (survey["x5931"] >= SCF_DEGREE_FROM).astype(int)
    wage = us_history[us_history["series"] == "wage"].set_index("year")["value"]
    first = SCF_INHERITANCE_YEAR - INHERITANCE_WINDOW
    receipts = pd.concat(
        [
            survey.assign(amount=survey[value], year=survey[year])[
                ["x14", "degree", "weight", "amount", "year"]
            ]
            for _, value, year in INHERITANCE_RECEIPTS
        ]
    )
    receipts = receipts[
        (receipts["amount"] > 0) & receipts["year"].between(first, SCF_INHERITANCE_YEAR - 1)
    ]
    receipts["age"] = receipts["x14"] - (SCF_INHERITANCE_YEAR - receipts["year"])
    receipts["years_of_wages"] = receipts["amount"] / (
        receipts["year"].map(wage) * WAGE_HOURS_PER_YEAR
    )
    receipts = receipts.dropna(subset=["years_of_wages"])
    rows = []
    bands = list(INHERITANCE_AGE_BANDS) + [200]
    for degree in (0, 1):
        people = survey[survey["degree"] == degree]
        for low, high in zip(bands[:-1], bands[1:]):
            # household-years spent at these ages within the window
            exposure = sum(
                people.loc[
                    (people["x14"] - (SCF_INHERITANCE_YEAR - year)).between(low, high - 1),
                    "weight",
                ].sum()
                for year in range(first, SCF_INHERITANCE_YEAR)
            )
            received = receipts[
                (receipts["degree"] == degree) & receipts["age"].between(low, high - 1)
            ]
            if not exposure or received.empty:
                continue
            row = {
                "degree": degree,
                "age_from": low,
                "age_to": high - 1,
                "annual_chance": received["weight"].sum() / exposure,
                "receipts": len(received),
            }
            order = received.sort_values("years_of_wages")
            cumulative = order["weight"].cumsum() / order["weight"].sum()
            for quantile in INHERITANCE_QUANTILES:
                row[f"p{int(quantile * 100)}"] = float(
                    order["years_of_wages"].iloc[int(np.searchsorted(cumulative.values, quantile))]
                )
            row["mean"] = float(np.average(order["years_of_wages"], weights=order["weight"]))
            rows.append(row)
    table = pd.DataFrame(rows)
    table["source"] = (
        "Federal Reserve SCF 2022 (full public data): inheritances, trusts and gifts "
        f"received {first}-{SCF_INHERITANCE_YEAR - 1}; amounts in years of the average "
        "US wage (FRED average hourly earnings x 2080) of the year received"
    )
    return table
