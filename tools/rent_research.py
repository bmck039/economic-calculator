"""Where the renting assumptions come from (econsim.assumptions, "renting").

    python -m tools.rent_research           the US microdata analyses (needs CENSUS_API_KEY)
    python -m tools.rent_research --write   every country's values -> econsim/params/renting.csv

The US, from microdata (Census ACS PUMS and CPS ASEC):

- How often renting couples move, by age, and why: CPS ASEC 2023-2025 (married renters
  who lived in another home a year earlier; the main reason they give).
- What sitting tenants pay against a new lease, how rent rises with income when people
  move, and with children: ACS PUMS 2013, 2018, 2023, married couples who rent, within
  the same area (PUMA fixed effects). One year's income is noisy, so the permanent-income
  elasticity uses the householder's education x age as instruments.
- The same birth years followed 2013 -> 2018 -> 2023: their median rent against the rent
  index (CPI rent of primary residence) and their median income, a check of the rule on
  history.

Every country (`--write`). Europe's microdata (EU-SILC) are released only to research
institutions, and its free public-use files are synthetic: they reproduce rent levels but
not how rent varies with income (tested against the OECD's tables from the real survey).
So each value comes from tables published from the real surveys, and every method is
checked on the US, where the microdata give the answer directly.

- How rent follows income: tenants' median rent burden by income quintile (OECD
  Affordable Housing Database HC1.2.A2, 2015-2024 pooled) and each quintile's share of
  income (Eurostat ilc_di01; the US from the ACS, computed the same way). Across quintiles
  this also picks up richer households living in dearer places, so each country is scaled
  by the US: elasticity = US elasticity x country / US on this measure.
- How often renters move: the share of tenants at market rent who moved in the last five
  years (EU-SILC 2012, ilc_hcmp05; the US from the ACS 2013 the same way), as a yearly
  hazard relative to the US. The US moves by age are scaled by it.
- What children add to the rent: tenants' total housing cost of couples with one and two
  children against couples under 65 without (Eurostat ilc_mded03, 2015 on), less the part
  explained by those families' different incomes (ilc_di04, at the country's cross-section
  slope of rent on income). On the US the same method gives 1.08 / 1.13 against 1.07 /
  1.16 from the microdata (same income and area). Europe's tables also count tenants at a
  reduced rent, more often families: corrected with each type's share at reduced rent
  (ilc_lvho02) and their cost against the market, estimated so that the factors no longer
  depend on that gap. Small samples are pulled toward the European average (empirical
  Bayes) and a market tenant's factor is at least 1.
- The discount sitting tenants get: national tables of rent per square metre by when the
  tenancy began (Germany: Mikrozensus 2022; Austria: Mikrozensus Wohnen 2024) against the
  US gap from the ACS on the same footing. Cross-sections overstate the discount (long
  tenancies are in cheaper homes), so the US gap is used as the yardstick: discount = US
  discount x country slope / US slope. Elsewhere it follows how often renters move, at
  the power fitted on the measured countries.
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from econdata.clients import eurostat  # noqa: E402
from econdata.config import COUNTRIES, EUROSTAT_TO_ISO3  # noqa: E402
from econdata.fetch import CachedFetcher, is_zip  # noqa: E402
from econsim.assumptions import RENT_CHILD_FACTOR, TENURE_DISCOUNT  # noqa: E402

PUMS = "https://api.census.gov/data/{year}/acs/acs1/pums"
ASEC = "https://api.census.gov/data/{year}/cps/asec/mar"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
OECD_HOUSING_COSTS = (
    "https://webfs.oecd.org/els-com/Affordable_Housing_Database/"
    "HC1-2-Housing-costs-over-income.xlsx"
)
OUTPUT = ROOT / "econsim" / "params" / "renting.csv"
US_ELASTICITY = 0.4  # econsim.assumptions.RENT_ELASTICITY: the US, on permanent income
QUINTILES = ["2nd quintile", "3rd quintile", "4th quintile", "top quintile"]  # the bottom
#   one is left out: housing benefits and subsidised rents
OECD_NAMES = {"Slovak Republic": "SVK", "Türkiye": "TUR", "United States": "USA"}
AGE_EDGES = [17, 24, 29, 34, 39, 44, 54, 64, 79]
MOVE_REASONS = {  # CPS NXTRES codes -> group
    "family": (1, 2, 3, 4),
    "job": (5, 6, 7, 9),
    "better or bigger home / area": (10, 11, 12),
    "cheaper home / eviction": (13, 14),
}
EUROPE_GROUPS = ("EU", "EFTA", "UK")

# ---- children: Eurostat household types and the modified OECD scale (children under 14)
COUPLE_UNDER_65, ONE_CHILD, TWO_CHILDREN = "A2_2LT65", "A2_DCH1", "A2_DCH2"
EQUIVALENCE_SCALE = {COUPLE_UNDER_65: 1.5, ONE_CHILD: 1.8, TWO_CHILDREN: 2.1}
CHILD_TABLES_FROM = 2015

# ---- sitting tenants: published rent per square metre by when the tenancy began.
# Germany: Hessisches Statistisches Landesamt, Mikrozensus 2022 Endergebnis, Tabelle 1
# (Hauptmieterhaushalte, Nettokaltmiete): all 8.0, moved in 2019 or later 9.1 EUR/m2.
# Austria: Statistik Austria, Wohnen 2024 (Mikrozensus), Grafik 4.5 and Übersicht 3.2:
# contracts under 2 years 9.3, all 7.4 EUR/m2 net rent; mean contract length 11.4 years.
TENURE_TABLES = {
    "DEU": {
        "new": 9.1,
        "all": 8.0,
        "new_years": 1.75,  # moved in 2019-2022, surveyed in 2022
        "all_years": None,  # from the mover rate: 1 / yearly hazard
        "source": "Mikrozensus 2022 (Hessen): 9.1 EUR/m2 moved in 2019+ vs 8.0 all tenants",
    },
    "AUT": {
        "new": 9.3,
        "all": 7.4,
        "new_years": 1.0,  # contracts under 2 years
        "all_years": 11.4,
        "source": "Statistik Austria Wohnen 2024: 9.3 EUR/m2 contracts < 2 years vs 7.4 all",
    },
}
ACS_YEARS_IN_HOME = {1: 0.5, 2: 1.5, 3: 3.0, 4: 7.0, 5: 14.5, 6: 24.5, 7: 35.0}  # ACS MV codes
MOVE_SURVEY_WINDOW_YEARS = 5  # ilc_hcmp05: moved in the last five years


def census(fetcher: CachedFetcher, url: str, params: dict, label: str) -> pd.DataFrame:
    """A Census API table as numbers (PUMA and state stay text)."""
    query = dict(params, key=os.environ["CENSUS_API_KEY"])
    document = json.loads(fetcher.get(url, query, label=label, timeout=300))
    table = pd.DataFrame(document[1:], columns=document[0])
    table = table.loc[:, ~table.columns.duplicated()]
    for column in table.columns:
        if column not in ("PUMA", "state"):
            table[column] = pd.to_numeric(table[column], errors="coerce")
    return table


def married_couples(
    fetcher: CachedFetcher, year: int, columns: str, tenure: int, **filters
) -> pd.DataFrame:
    """ACS PUMS householders in married-couple households (TEN = tenure), with their area
    (state + PUMA) and income in that year's dollars."""
    people = census(
        fetcher,
        PUMS.format(year=year),
        {"get": columns, "TEN": tenure, "SPORDER": 1, "for": "state:*", **filters},
        f"acs-pums:{year}:{tenure}:{columns}",
    )
    people["area"] = people["state"] + "-" + people["PUMA"]
    adjustment = people["ADJINC"] / (1e6 if people["ADJINC"].max() > 100 else 1)
    people["income"] = people["HINCP"] * adjustment
    return people[(people["HHT"] == 1) & (people["income"] > 5000)].copy()


def _demean(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Each column less its weighted mean within the area (fixed effects)."""
    weights, area = table["WGTP"].astype(float), table["area"]
    area_weight = weights.groupby(area).transform("sum")
    return pd.DataFrame(
        {
            column: table[column]
            - (table[column] * weights).groupby(area).transform("sum") / area_weight
            for column in columns
        },
        index=table.index,
    )


def within_area_ols(table: pd.DataFrame, outcome: str, regressors: list[str]) -> dict:
    """Weighted least squares within areas: coefficient by regressor."""
    demeaned, root_weight = _demean(table, [outcome] + regressors), np.sqrt(table["WGTP"].values)
    coefficients = np.linalg.lstsq(
        demeaned[regressors].values * root_weight[:, None],
        demeaned[outcome].values * root_weight,
        rcond=None,
    )[0]
    return dict(zip(regressors, coefficients))


def within_area_iv(
    table: pd.DataFrame, outcome: str, regressor: str, instruments: list[str], controls: list[str]
) -> float:
    """Two-stage least squares within areas: the coefficient of `regressor`."""
    demeaned = _demean(table, [outcome, regressor] + instruments + controls)
    root_weight = np.sqrt(table["WGTP"].values)
    exogenous = demeaned[instruments + controls].values
    first_stage = np.linalg.lstsq(
        exogenous * root_weight[:, None], demeaned[regressor].values * root_weight, rcond=None
    )[0]
    fitted = np.column_stack([exogenous @ first_stage, demeaned[controls].values])
    return float(
        np.linalg.lstsq(
            fitted * root_weight[:, None], demeaned[outcome].values * root_weight, rcond=None
        )[0][0]
    )


def weighted_median(values: pd.Series, weights: pd.Series) -> float:
    order = np.argsort(values.values)
    cumulative = np.cumsum(weights.values[order])
    return float(values.values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


# ------------------------------------------------------------------ the US, from microdata
def print_moves(fetcher: CachedFetcher) -> None:
    """How often married renters move, by age, and why (CPS ASEC 2023-2025)."""
    people = pd.concat(
        census(
            fetcher,
            ASEC.format(year=year),
            {"get": "A_AGE,A_MARITL,H_TENURE,MIGSAME,NXTRES,A_EXPRRP,MARSUPWT", "A_AGE": "18:79"},
            f"asec-moves:{year}",
        )
        for year in (2023, 2024, 2025)
    )
    heads = people[
        people.A_EXPRRP.isin([1, 2]) & people.A_MARITL.isin([1, 2]) & people.MIGSAME.isin([1, 2])
    ]
    renters = heads[heads.H_TENURE == 2].assign(moved=lambda rows: rows.MIGSAME == 2)
    print("\nMarried renters who moved in the last year (CPS ASEC 2023-2025), by age:")
    for band, rows in renters.groupby(pd.cut(renters.A_AGE, AGE_EDGES), observed=True):
        share = np.average(rows.moved, weights=rows.MARSUPWT)
        print(f"  {band}: {share:.1%} (n={len(rows)})")
    movers = renters[renters.moved]
    total = movers.MARSUPWT.sum()
    print("Their main reason:")
    for reason, codes in MOVE_REASONS.items():
        print(f"  {reason}: {movers[movers.NXTRES.isin(codes)].MARSUPWT.sum() / total:.0%}")


def print_rents(fetcher: CachedFetcher) -> dict[int, pd.DataFrame]:
    """Sitting tenants vs new leases, and what income and children add to a new lease."""
    renters_by_year = {}
    print("\nMarried renters, within the same area (ACS PUMS):")
    for year in (2013, 2018, 2023):
        renters = married_couples(
            fetcher, year, "GRNTP,HINCP,MV,AGEP,NOC,HHT,BDSP,WGTP,ADJINC,PUMA", 3
        )
        renters = renters[renters.GRNTP > 0]
        renters_by_year[year] = renters
        renters["log_rent"], renters["log_income"] = np.log(renters.GRNTP), np.log(renters.income)
        years_in_home = [f"moved_{code}" for code in range(2, 8)]
        for code in range(2, 8):
            renters[f"moved_{code}"] = (renters.MV == code).astype(float)
        bedrooms = [f"bedrooms_{count}" for count in (0, 1, 3, 4, 5)]
        for count in range(6):
            renters[f"bedrooms_{count}"] = (renters.BDSP.clip(0, 5) == count).astype(float)
        renters["one_child"] = (renters.NOC == 1).astype(float)
        renters["two_children"] = (renters.NOC >= 2).astype(float)
        renters["age"], renters["age_squared"] = renters.AGEP, renters.AGEP**2 / 100
        household = ["log_income", "one_child", "two_children", "age", "age_squared"]
        tenure = within_area_ols(renters, "log_rent", years_in_home + household + bedrooms)
        tenure_effect = sum(renters[name] * tenure[name] for name in years_in_home)
        new_lease_premium = np.exp(-np.average(tenure_effect, weights=renters.WGTP))
        movers = within_area_ols(renters[renters.MV == 1], "log_rent", household)
        print(
            f"  {year}: same home 2-4 / 5-9 / 10-19 years {tenure['moved_3']:+.3f} / "
            f"{tenure['moved_4']:+.3f} / {tenure['moved_5']:+.3f} (log, same bedrooms); "
            f"new lease / all renters {new_lease_premium:.3f}; movers: income "
            f"{movers['log_income']:.2f}, 1 child {movers['one_child']:+.3f}, "
            f"2+ {movers['two_children']:+.3f}"
        )
    return renters_by_year


def print_permanent_income(fetcher: CachedFetcher) -> None:
    """Rent and home value on permanent income: education x age as instruments."""
    print("\nPermanent-income elasticity, couples who moved in the last year (education x age):")
    for year in (2018, 2023):
        for kind, column, tenure in (("rent", "GRNTP", 3), ("home value", "VALP", 2)):
            movers = married_couples(
                fetcher,
                year,
                f"{column},HINCP,MV,AGEP,NOC,HHT,SCHL,WGTP,ADJINC,PUMA",
                tenure,
                MV=1,
            )
            movers = movers[(movers[column] > 0) & movers.AGEP.between(22, 64)].copy()
            movers["log_outcome"], movers["log_income"] = (
                np.log(movers[column]),
                np.log(movers.income),
            )
            movers["one_child"] = (movers.NOC == 1).astype(float)
            movers["two_children"] = (movers.NOC >= 2).astype(float)
            schooling = pd.cut(movers.SCHL, [0, 15, 17, 19, 20, 21, 22, 24], labels=False)
            age_groups = [(22, 29), (30, 39), (40, 49), (50, 64)]
            for group, (youngest, oldest) in enumerate(age_groups):
                movers[f"age_group_{group}"] = movers.AGEP.between(youngest, oldest).astype(float)
            instruments = []
            for level in range(1, 7):
                for group in range(4):
                    name = f"school_{level}_age_{group}"
                    movers[name] = (
                        (schooling == level) & (movers[f"age_group_{group}"] == 1)
                    ).astype(float)
                    instruments.append(name)
            controls = ["one_child", "two_children", "age_group_1", "age_group_2", "age_group_3"]
            permanent = within_area_iv(movers, "log_outcome", "log_income", instruments, controls)
            one_year = within_area_ols(movers, "log_outcome", ["log_income"] + controls)
            print(
                f"  {year} {kind}: {permanent:.2f} (one year's income: "
                f"{one_year['log_income']:.2f}; n={len(movers)})"
            )


def print_cohorts(fetcher: CachedFetcher, renters_by_year: dict[int, pd.DataFrame]) -> None:
    """The same birth years 2013 -> 2018 -> 2023: rent against the rent index and income."""

    def annual(series_id: str) -> pd.Series:
        body = fetcher.get(FRED, {"id": series_id}, label=f"fred:{series_id}")
        monthly = pd.read_csv(io.BytesIO(body))
        monthly.columns = ["date", "value"]
        return monthly.groupby(monthly.date.str[:4].astype(int)).value.mean()

    rent_index, cpi = annual("CUUR0000SEHA"), annual("CPIAUCNS")
    print("\nThe same birth years, 2013 -> 2018 -> 2023 (married renters' medians):")
    for age0 in (22, 25, 30, 35):
        log_rent, log_income = [], []
        for step, year in enumerate((2013, 2018, 2023)):
            renters = renters_by_year[year]
            cohort = renters[renters.AGEP.between(age0 + 5 * step, age0 + 5 * step + 4)]
            log_rent.append(np.log(weighted_median(cohort.GRNTP, cohort.WGTP) / rent_index[year]))
            log_income.append(np.log(weighted_median(cohort.income, cohort.WGTP) / cpi[year]))
        rent_change, income_change = np.diff(log_rent), np.diff(log_income)
        print(
            f"  aged {age0}-{age0 + 4} in 2013: rent vs the rent index {rent_change.round(3)}, "
            f"real income {income_change.round(3)}; over 10 years "
            f"{rent_change.sum() / income_change.sum():.2f} of income growth"
        )


# ------------------------------------------------------------------ every country
def oecd_rent_burden(fetcher: CachedFetcher) -> pd.DataFrame:
    """Tenants' median rent / disposable income by income quintile: iso3, year, quintile,
    burden (OECD Affordable Housing Database HC1.2.A2)."""
    body = fetcher.get(OECD_HOUSING_COSTS, label="oecd:ahd:hc12", validate=is_zip, timeout=120)
    sheet = pd.read_excel(io.BytesIO(body), sheet_name="HC12_A2", header=None)
    years, quintiles = sheet.iloc[4].ffill(), sheet.iloc[5]
    iso3_by_name = {names[2]: iso3 for iso3, names in COUNTRIES.items()} | OECD_NAMES
    rows, iso3 = [], None
    for position in range(6, len(sheet)):
        label = sheet.iloc[position, 0]
        if not isinstance(label, str):
            continue
        if label.startswith("Rent"):
            for column in range(1, sheet.shape[1]):
                value = sheet.iloc[position, column]
                if iso3 and pd.notna(value) and isinstance(quintiles[column], str):
                    rows.append((iso3, int(years[column]), quintiles[column], float(value)))
        elif not label.startswith("Owner"):
            iso3 = iso3_by_name.get(label.strip())
    return pd.DataFrame(rows, columns=["iso3", "year", "quintile", "burden"])


def quintile_income_shares(fetcher: CachedFetcher) -> dict[str, np.ndarray]:
    """Shares (%) of equivalised income of quintiles 2-5 (Eurostat; the US from the ACS)."""
    shares = eurostat(
        fetcher,
        "ilc_di01",
        {"statinfo": ["SHARE"], "unit": ["EUR"], "quant_inc": ["QU2", "QU3", "QU4", "QU5"]},
        since=2015,
    )
    shares["iso3"] = shares["geo"].map(EUROSTAT_TO_ISO3)
    by_country = shares.dropna(subset=["iso3", "value"]).pivot_table(
        index="iso3", columns="quant_inc", values="value", aggfunc="mean"
    )
    result = {
        iso3: row[["QU2", "QU3", "QU4", "QU5"]].values for iso3, row in by_country.iterrows()
    }
    households = census(
        fetcher,
        PUMS.format(year=2023),
        {"get": "HINCP,NP,WGTP", "SPORDER": 1, "for": "state:*"},
        "acs-pums:2023:all-incomes",
    )
    households = households[(households.NP > 0) & households.HINCP.notna()]
    equivalised = (households.HINCP / np.sqrt(households.NP)).values.astype(float)
    persons = (households.WGTP * households.NP).values.astype(float)  # people, as Eurostat
    order = np.argsort(equivalised)
    cumulative = np.cumsum(persons[order]) / persons.sum()
    income = (equivalised * persons)[order]
    quintile = np.minimum((cumulative * 5).astype(int), 4)
    result["USA"] = np.array(
        [income[quintile == k].sum() / income.sum() * 100 for k in range(1, 5)]
    )
    return result


def income_slopes(fetcher: CachedFetcher) -> pd.Series:
    """How rent rises across income quintiles 2-5: 1 + d log(rent burden) / d log income."""
    burden = oecd_rent_burden(fetcher)
    burden = burden[burden.year.between(2015, 2024) & burden.quintile.isin(QUINTILES)]
    shares = quintile_income_shares(fetcher)
    slopes = {}
    for iso3, rows in burden.groupby("iso3"):
        if iso3 not in shares:
            continue
        log_burden = (
            rows.groupby("quintile").burden.apply(lambda burdens: np.log(burdens).mean())
        ).reindex(QUINTILES)
        usable = log_burden.notna().values & ~np.isnan(shares[iso3])
        if usable.sum() >= 3:  # quintiles with at least 100 tenants (OECD)
            slope = np.polyfit(np.log(shares[iso3][usable]), log_burden.values[usable], 1)[0]
            slopes[iso3] = 1 + slope
    return pd.Series(slopes)


def moved_in_5_years(fetcher: CachedFetcher) -> pd.Series:
    """% of tenants at market rent who moved in the last five years (EU-SILC 2012; the
    US: renters paying rent, ACS 2013, moved in less than five years)."""
    survey = eurostat(fetcher, "ilc_hcmp05", {"tenure": ["RENT_MKT"], "deg_urb": ["TOTAL"]})
    survey["iso3"] = survey["geo"].map(EUROSTAT_TO_ISO3)
    shares = survey.dropna(subset=["iso3", "value"]).groupby("iso3")["value"].mean()
    renters = census(
        fetcher,
        PUMS.format(year=2013),
        {"get": "GRNTP,MV,WGTP", "TEN": 3, "for": "state:*"},
        "acs:mv13",
    )
    renters = renters[renters.GRNTP > 0]
    shares["USA"] = 100 * np.average(renters.MV <= 3, weights=renters.WGTP)
    return shares


def child_rent_factors(fetcher: CachedFetcher, cross_section_slope: pd.Series) -> pd.DataFrame:
    """Tenants' housing cost with one / two children vs couples under 65 without, at the
    same income (Eurostat ilc_mded03 / ilc_di04, 2015 on). cross_section_slope: each
    country's rent-on-income slope across quintiles (income_slopes units). Columns:
    one_child, two_children (factors), years, note."""
    types = [COUPLE_UNDER_65, ONE_CHILD, TWO_CHILDREN]
    costs = eurostat(
        fetcher,
        "ilc_mded03",
        {"tenure": ["RENT"], "rskpovth": ["TOTAL"], "hhcomp": types},
        since=CHILD_TABLES_FROM,
    )
    incomes = eurostat(
        fetcher,
        "ilc_di04",
        {"statinfo": ["MEAN_EI"], "unit": ["EUR"], "hhcomp": types},
        since=CHILD_TABLES_FROM,
    )
    cost = costs.pivot_table(index=["geo", "time"], columns="hhcomp", values="value")
    income = incomes.pivot_table(index=["geo", "time"], columns="hhcomp", values="value")
    for household_type in types:  # equivalised -> household income
        income[household_type] = income[household_type] * EQUIVALENCE_SCALE[household_type]
    rows = []
    for eurostat_code, cost_rows in cost.groupby(level=0):
        iso3 = EUROSTAT_TO_ISO3.get(eurostat_code)
        if iso3 is None or iso3 not in cross_section_slope or eurostat_code not in income.index:
            continue
        slope = cross_section_slope[iso3]
        income_rows = income.loc[eurostat_code]
        row = {"iso3": iso3, "slope": slope}
        for key, household_type in (("one_child", ONE_CHILD), ("two_children", TWO_CHILDREN)):
            log_cost = np.log(cost_rows[household_type] / cost_rows[COUPLE_UNDER_65]).droplevel(0)
            log_income = np.log(income_rows[household_type] / income_rows[COUPLE_UNDER_65])
            both = pd.concat([log_cost, log_income], axis=1, keys=["cost", "income"]).dropna()
            adjusted = both["cost"] - slope * both["income"]
            row[f"{key}_raw"] = float(np.exp(both["cost"].mean())) if len(both) else np.nan
            row[f"{key}_log"] = float(adjusted.mean()) if len(both) else np.nan
            row[f"{key}_spread"] = float(adjusted.std()) if len(both) > 1 else np.nan
            row["years"] = len(both)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("iso3")
    # reduced-rent and social tenants are in the tables too, and families are more often
    # among them: their lower costs pull the family ratios down. Corrected with each type's
    # share at reduced rent (ilc_lvho02) and what such a tenancy costs against the market
    # (cost_ratio), estimated so the corrected factors no longer depend on that gap
    reduced = reduced_rent_shares(fetcher).reindex(table.index)
    cost_ratio = reduced_rent_cost_ratio(table, reduced)
    table.attrs["reduced_rent_cost_ratio"] = cost_ratio
    for key, household_type in (("one_child", ONE_CHILD), ("two_children", TWO_CHILDREN)):
        correction = _reduced_rent_bias(reduced, household_type, cost_ratio).fillna(0.0)
        table[f"{key}_log"] = table[f"{key}_log"] + correction
        table[key] = _shrink_toward_mean(
            table[f"{key}_log"], table[f"{key}_spread"], table["years"]
        )
    table["two_children"] = np.maximum(table["two_children"], table["one_child"])
    return table


def reduced_rent_shares(fetcher: CachedFetcher) -> pd.DataFrame:
    """Share of tenants at a reduced rent (or rent-free) by household type, 2015 on
    (Eurostat ilc_lvho02): iso3 x household type."""
    tenure = eurostat(
        fetcher,
        "ilc_lvho02",
        {
            "tenure": ["RENT_MKT", "RENT_FR"],
            "hhcomp": [COUPLE_UNDER_65, ONE_CHILD, TWO_CHILDREN],
            "rskpovth": ["TOTAL"],
        },
        since=CHILD_TABLES_FROM,
    )
    tenure["iso3"] = tenure["geo"].map(EUROSTAT_TO_ISO3)
    shares = (
        tenure.dropna(subset=["value", "iso3"])
        .groupby(["iso3", "hhcomp", "tenure"])["value"]
        .mean()
        .unstack("tenure")
    )
    reduced = shares["RENT_FR"] / (shares["RENT_MKT"] + shares["RENT_FR"])
    return reduced.unstack("hhcomp")


def _reduced_rent_bias(reduced: pd.DataFrame, household_type: str, cost_ratio: float):
    """log of how much a type's mean tenant cost understates its market rent against the
    couples': mean cost = market x (1 - share x (1 - cost_ratio))."""
    return np.log(
        (1 - reduced[COUPLE_UNDER_65] * (1 - cost_ratio))
        / (1 - reduced[household_type] * (1 - cost_ratio))
    )


def reduced_rent_cost_ratio(table: pd.DataFrame, reduced: pd.DataFrame) -> float:
    """What a reduced-rent tenancy costs against a market one: the value at which the
    countries' factors (both family types) no longer rise or fall with how much more often
    families than couples rent at a reduced rent."""
    usable = reduced.notna().all(axis=1) & table["one_child_log"].notna()
    best, best_ratio = np.inf, 1.0
    for cost_ratio in np.arange(0.2, 1.001, 0.01):
        total = 0.0
        for key, household_type in (("one_child", ONE_CHILD), ("two_children", TWO_CHILDREN)):
            gap = (reduced[household_type] - reduced[COUPLE_UNDER_65])[usable]
            corrected = table[f"{key}_log"][usable] + _reduced_rent_bias(
                reduced[usable], household_type, cost_ratio
            )
            total += np.polyfit(gap, corrected, 1)[0] ** 2
        if total < best:
            best, best_ratio = total, float(cost_ratio)
    return round(best_ratio, 2)


def _shrink_toward_mean(log_factor: pd.Series, spread: pd.Series, years: pd.Series) -> pd.Series:
    """Empirical Bayes: each country's mean log factor pulled toward the precision-weighted
    European mean as far as its sampling noise (year-to-year spread / sqrt(years)) is large
    against the spread between countries; then exp() and at least 1 (a market tenant does
    not rent less home with children; factors below 1 come from families in reduced-rent
    housing, which the tables include)."""
    pooled_spread = float(np.nanmedian(spread))
    noise = (spread.fillna(pooled_spread) / np.sqrt(years.clip(lower=1))) ** 2
    precision = 1 / noise
    mean = float((log_factor * precision).sum() / precision.sum())
    between = max(float(log_factor.var()) - float(noise.mean()), 1e-4)
    shrunk = (log_factor / noise + mean / between) / (1 / noise + 1 / between)
    return np.exp(shrunk).clip(lower=1.0)


def us_child_factor_check(fetcher: CachedFetcher, us_slope: float) -> tuple[float, float]:
    """The same table method on US microdata (ACS 2023, married renters under 65): raw rent
    ratios less the income gap at the cross-section slope. Prints the comparison with the
    microdata estimate at the same income and in the same area (RENT_CHILD_FACTOR)."""
    renters = census(
        fetcher,
        PUMS.format(year=2023),
        {
            "get": "GRNTP,HINCP,ADJINC,HHT,NOC,AGEP,MV,WGTP",
            "TEN": 3,
            "SPORDER": 1,
            "for": "state:*",
        },
        "acs-pums:2023:renters:children",
    )
    renters = renters[
        (renters.GRNTP > 0) & (renters.HHT == 1) & (renters.AGEP < 65) & renters.NOC.between(0, 2)
    ].copy()
    renters["income"] = renters.HINCP * renters.ADJINC / 1e6

    def mean(column: str, children: int) -> float:
        rows = renters[renters.NOC == children]
        return float(np.average(rows[column], weights=rows.WGTP))

    adjusted = []
    for children in (1, 2):
        raw = mean("GRNTP", children) / mean("GRNTP", 0)
        income_ratio = mean("income", children) / mean("income", 0)
        adjusted.append(raw / income_ratio**us_slope)
        print(
            f"  US, {children} child(ren): raw {raw:.3f}, income {income_ratio:.3f}, "
            f"adjusted {adjusted[-1]:.3f} vs microdata {RENT_CHILD_FACTOR[children - 1]:.2f}"
        )
    return adjusted[0], adjusted[1]


def us_tenure_slope(fetcher: CachedFetcher) -> float:
    """Log rent of new leases above all tenants', per year of tenure between them, within
    bedroom counts (ACS PUMS 2023, all renters paying rent): the yardstick for the tables."""
    renters = census(
        fetcher,
        PUMS.format(year=2023),
        {"get": "RNTP,MV,BDSP,WGTP,PUMA", "TEN": 3, "SPORDER": 1, "for": "state:*"},
        "acs-pums:2023:renters:mv",
    )
    renters = renters[(renters.RNTP > 0) & renters.MV.between(1, 7)].copy()
    renters["years_in_home"] = renters.MV.map(ACS_YEARS_IN_HOME)
    renters["bedrooms"] = renters.BDSP.clip(0, 4)
    mean_years = float(np.average(renters.years_in_home, weights=renters.WGTP))
    gaps, weights = [], []
    for _, rows in renters.groupby("bedrooms"):
        movers = rows[rows.MV == 1]
        all_rent = np.average(rows.RNTP, weights=rows.WGTP)
        new_rent = np.average(movers.RNTP, weights=movers.WGTP)
        gaps.append(np.log(new_rent / all_rent))
        weights.append(rows.WGTP.sum())
    gap = float(np.average(gaps, weights=weights))
    return gap / (mean_years - ACS_YEARS_IN_HOME[1])


def tenure_discounts(
    us_slope: float, mover_scale: pd.Series, moved_share: pd.Series
) -> tuple[dict, float]:
    """Yearly discount of a sitting tenant's rent against the rent index: measured where a
    national table exists, else US x mover_scale^power (power fitted on those countries).
    moved_share: % of market tenants who moved in five years. Returns ({iso3: (discount,
    note)} for the measured countries, power)."""
    measured = {}
    for iso3, table in TENURE_TABLES.items():
        hazard = -np.log(1 - moved_share[iso3] / 100) / MOVE_SURVEY_WINDOW_YEARS
        all_years = table["all_years"] or 1 / hazard
        slope = np.log(table["new"] / table["all"]) / (all_years - table["new_years"])
        ratio = slope / us_slope
        measured[iso3] = (
            TENURE_DISCOUNT * ratio,
            f"{table['source']}; {slope:.4f}/yr of tenure vs US {us_slope:.4f} (ACS 2023)",
        )
    x = np.log([mover_scale[iso3] for iso3 in measured])
    y = np.log([measured[iso3][0] / TENURE_DISCOUNT for iso3 in measured])
    power = float((x * y).sum() / (x * x).sum())
    return measured, power


def write_params(fetcher: CachedFetcher) -> pd.DataFrame:
    """Every country's renting values -> econsim/params/renting.csv."""
    slopes, moved = income_slopes(fetcher), moved_in_5_years(fetcher)
    elasticity = (US_ELASTICITY * slopes / slopes["USA"]).round(2)
    hazard = -np.log(1 - moved / 100)  # yearly hazard x 5
    mover_scale = (hazard / hazard["USA"]).round(2)
    median_elasticity = float(elasticity.drop("USA").median())

    def elasticity_for(iso3: str) -> tuple[float, str]:
        note = f"OECD AHD HC1.2.A2 x Eurostat ilc_di01, {slopes.get(iso3, np.nan):.2f} vs US"
        value = elasticity.get(iso3)
        if iso3 == "USA":
            return US_ELASTICITY, "ACS PUMS (tools/rent_research.py)"
        if (value is None or np.isnan(value)) and COUNTRIES[iso3][3] not in EUROPE_GROUPS:
            return US_ELASTICITY, "no comparable income shares: as the US"
        if value is None or np.isnan(value):
            value, note = round(median_elasticity, 2), "median of the countries with data"
        return value, note + f" {slopes['USA']:.2f}"

    def moves_for(iso3: str) -> tuple[float, str]:
        source_iso3 = "CHE" if iso3 == "LIE" else iso3
        scale = mover_scale.get(source_iso3)
        if iso3 == "USA" or scale is None or np.isnan(scale):
            return 1.0, "as the US" if iso3 != "USA" else "ACS 2013"
        return scale, (
            f"EU-SILC 2012 ilc_hcmp05: {moved[source_iso3]:.0f}% moved in 5 years vs US "
            f"{moved['USA']:.0f}% (ACS 2013)"
        )

    # children: the cross-section slope in income_slopes units (elasticity / 0.4 x US slope)
    cross_section = pd.Series(
        {iso3: elasticity_for(iso3)[0] / US_ELASTICITY * slopes["USA"] for iso3 in COUNTRIES}
    )
    print("\nChildren (the table method checked on the US):")
    us_child_factor_check(fetcher, slopes["USA"])
    children = child_rent_factors(fetcher, cross_section)
    cost_ratio = children.attrs["reduced_rent_cost_ratio"]
    print(f"  reduced-rent tenancies cost {cost_ratio:.2f} x market (estimated)")
    print(
        children[["one_child_raw", "one_child", "two_children_raw", "two_children", "years"]]
        .round(3)
        .to_string()
    )

    us_slope = us_tenure_slope(fetcher)
    measured, power = tenure_discounts(us_slope, mover_scale, moved)
    print(f"\nSitting tenants: the US gap is {us_slope:.4f} per year of tenure (ACS 2023)")
    for iso3, (discount, note) in measured.items():
        print(f"  {iso3}: {discount:.4f}/yr ({note})")
    print(f"  elsewhere: US {TENURE_DISCOUNT} x mover scale^{power:.2f}")

    rows = []
    for iso3 in COUNTRIES:
        rent_elasticity, elasticity_note = elasticity_for(iso3)
        scale, moves_note = moves_for(iso3)
        if iso3 in measured:
            discount, discount_note = measured[iso3]
        elif iso3 == "USA" or scale == 1.0:
            discount, discount_note = TENURE_DISCOUNT, "Knell (2025), US"
        else:
            discount = TENURE_DISCOUNT * scale**power
            discount_note = (
                f"US {TENURE_DISCOUNT:.3f} x moves {scale:.2f}^{power:.2f} (power fitted on "
                f"{', '.join(measured)})"
            )
        if iso3 in children.index:
            one_child, two_children = children.loc[iso3, ["one_child", "two_children"]]
            child_note = (
                f"Eurostat ilc_mded03 / ilc_di04 {CHILD_TABLES_FROM}+ "
                f"({int(children.loc[iso3, 'years'])} years): raw "
                f"{children.loc[iso3, 'one_child_raw']:.2f} / "
                f"{children.loc[iso3, 'two_children_raw']:.2f}; at the same income, for market "
                f"tenants (ilc_lvho02: reduced rents cost {cost_ratio:.2f} x market), pulled "
                "toward the European mean by sample noise"
            )
        else:
            one_child, two_children = RENT_CHILD_FACTOR
            child_note = "ACS PUMS (US): married renters who moved, same income and area"
        rows.append(
            {
                "iso3": iso3,
                "rent_elasticity": rent_elasticity,
                "mover_scale": scale,
                "tenure_discount": round(float(discount), 4),
                "child_factor_one": round(float(one_child), 3),
                "child_factor_two": round(float(two_children), 3),
                "quality": "B",
                "source": f"rent vs income: {elasticity_note}; moves: {moves_note}",
                "tenure_source": discount_note,
                "child_source": child_note,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT, index=False)
    print(f"\nWrote {OUTPUT.relative_to(ROOT)}:")
    print(table.drop(columns=["source", "tenure_source", "child_source"]).to_string(index=False))
    return table


def main() -> int:
    if not os.environ.get("CENSUS_API_KEY"):
        print("needs CENSUS_API_KEY (free: https://api.census.gov/data/key_signup.html)")
        return 2
    fetcher = CachedFetcher(ROOT / "econ_data" / ".cache", max_age_days=3650)
    if "--write" in sys.argv:
        write_params(fetcher)
        return 0
    print_moves(fetcher)
    renters_by_year = print_rents(fetcher)
    print_permanent_income(fetcher)
    print_cohorts(fetcher, renters_by_year)
    return 0


if __name__ == "__main__":
    sys.exit(main())
