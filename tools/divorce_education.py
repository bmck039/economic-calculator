"""Compile how often marriages part by education into econsim/params/divorce_education.csv.

Couples with less schooling part more often in the US, and have for marriages since the
1980s; in Italy those with more schooling once parted more, and the gap closed and turned.
Who parts matters for wealth: a parting splits savings and often sells the home. The
simulator scales each year's national divorce chance (econsim.partners.divorce_chance)
for a couple's education by the factors written here, which keep the national rate: each
group's yearly hazard over the married population's average, its groups weighted as the
household survey's married heads of that birth cohort are.

Measures: the share of first marriages that part (separation or divorce) within 10
years, by education and cohort:

- US: Martin (2006), "Trends in marital dissolution by women's education in the United
  States", Demographic Research 15(20), and Martin, "Growing evidence for a divorce
  divide?" (Russell Sage Foundation), Table 3: SIPP 1996/2001, women and men, first
  marriages of 1970-74 to 1990-94; McErlean (2021), "The growth of education
  differentials in marital dissolution in the United States", Demographic Research
  45(26), Table 2: NSFG 2006-2019, women, first marriages of 2000-04 and 2005-09.
- Italy: Bastianelli, Guetto & Vignoli (2024), "The changing educational and social class
  gradients in union dissolution", Research in Social Stratification and Mobility 92,
  Table 1: Istat FSS 2009 and 2016, women and men born before 1960, 1960-69, 1970-90.

Marriage cohorts are placed at the birth years of those marrying then: the cohort's middle
year less US_MARRIAGE_AGE. The shares of each education come from the SCF and SHIW married
heads born within BIRTH_BAND years (econ_data, all waves).

    python tools/divorce_education.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "econsim" / "params" / "divorce_education.csv"
DATA = ROOT / "econ_data"
YEARS_MEASURED = 10
US_MARRIAGE_AGE = 25  # median age at first marriage, women and men averaged, 1970-2005
#                      (US Census Bureau, Historical Marital Status Tables, MS-2)
BIRTH_BAND = 5
MARTIN = "Martin (2006), SIPP 1996/2001, first marriages within 10 years, women and men"
MCERLEAN = "McErlean (2021), NSFG 2006-2019, Table 2, first marriages within 10 years, women"
BASTIANELLI = "Bastianelli, Guetto & Vignoli (2024), Istat FSS 2009/2016, Table 1, women and men"
# US, SIPP: % of first marriages parted within 10 years, by marriage cohort (1970-74 ..
# 1990-94); women then men
MARTIN_COHORTS = (1972, 1977, 1982, 1987, 1992)
MARTIN_TABLE = {
    "master": ((26.5, 25.0, 20.8, 16.6, 15.5), (16.9, 18.7, 15.7, 16.2, 10.4)),
    "bachelor": ((23.1, 28.0, 20.3, 18.2, 17.2), (24.3, 23.8, 18.9, 18.9, 15.6)),
    "some_college": ((37.1, 38.3, 36.2, 33.8, 34.7), (36.1, 33.3, 31.1, 29.7, 27.8)),
    "high_school": ((32.2, 33.4, 31.0, 30.8, 35.3), (33.2, 35.2, 33.0, 32.6, 34.4)),
    "no_high_school": ((28.5, 31.2, 31.5, 31.6, 39.7), (28.7, 25.8, 28.2, 27.5, 27.0)),
}
MASTER_SHARE = 3066 / (3066 + 7511)  # of degree holders: NCHS NHSR 49 (NSFG 2006-10), Table 5
# US, NSFG: % parted within 10 years, women, marriages of 2000-04 and 2005-09
MCERLEAN_COHORTS = (2002, 2007)
MCERLEAN_TABLE = {
    "bachelor": (17.1, 14.2),
    "some_college": (28.2, 39.4),
    "high_school": (36.4, 29.4),
    "no_high_school": (29.0, 41.6),
}
# Italy: share parted within 10 years of marriage, by birth cohort (middle years); men then
# women
BASTIANELLI_BIRTHS = (1948, 1965, 1977)
BASTIANELLI_TABLE = {
    "tertiary": ((0.06, 0.12, 0.08), (0.07, 0.09, 0.12)),
    "upper_secondary": ((0.05, 0.09, 0.10), (0.05, 0.10, 0.12)),
    "below_upper_secondary": ((0.03, 0.09, 0.13), (0.02, 0.07, 0.13)),
}
GROUPS = ("below_upper_secondary", "upper_secondary", "tertiary")
HEADER = (
    "# How often marriages part by education, relative to all married couples of the "
    "birth cohort (econsim.partners.divorce_factor): factor = the group's yearly hazard "
    "(from the share of first marriages parted within 10 years) over the average, weighted "
    "by the married heads' education in the SCF / SHIW. US: Martin (2006) SIPP; McErlean "
    "(2021) NSFG. Italy: Bastianelli, Guetto & Vignoli (2024) Istat FSS. tools/"
    "divorce_education.py"
)


def _shares(survey: pd.DataFrame, birth_year: int) -> dict[str, float]:
    """Each survey education level's share of married heads born near birth_year."""
    married = survey[survey["married"] == 1]
    born = married["year"] - married["age"]
    near = married[(born - birth_year).abs() <= BIRTH_BAND]
    totals = near.groupby("edcl")["wgt"].sum()
    return (totals / totals.sum()).to_dict()


def _hazard(dissolved_share: float) -> float:
    return -np.log(1 - dissolved_share) / YEARS_MEASURED


def _rows(iso3: str, birth_year: int, dissolved: dict, shares: dict, source: str) -> list:
    """The factor rows of one cohort: dissolved and shares by GROUPS."""
    average = sum(shares[group] * _hazard(dissolved[group]) for group in GROUPS)
    return [
        {
            "iso3": iso3,
            "birth_year": birth_year,
            "education": group,
            "dissolved_10y": round(dissolved[group], 4),
            "share": round(shares[group], 4),
            "factor": round(_hazard(dissolved[group]) / average, 4),
            "source": source,
        }
        for group in GROUPS
    ]


def us_rows(scf: pd.DataFrame) -> list:
    rows = []
    measures = [
        (cohort, {level: np.mean([women[i], men[i]]) / 100 for level, (women, men) in
                  MARTIN_TABLE.items()}, MARTIN)
        for i, cohort in enumerate(MARTIN_COHORTS)
    ] + [
        (cohort, {level: values[i] / 100 for level, values in MCERLEAN_TABLE.items()}, MCERLEAN)
        for i, cohort in enumerate(MCERLEAN_COHORTS)
    ]  # fmt: skip
    for cohort, levels, source in measures:
        birth_year = cohort - US_MARRIAGE_AGE
        edcl = _shares(scf, birth_year)  # 1 no high school, 2 high school, 3 some college,
        #                                  4 a degree
        upper = edcl.get(2, 0.0) + edcl.get(3, 0.0)
        degree = (
            (1 - MASTER_SHARE) * levels["bachelor"] + MASTER_SHARE * levels["master"]
            if "master" in levels
            else levels["bachelor"]
        )
        dissolved = {
            "below_upper_secondary": levels["no_high_school"],
            "upper_secondary": (
                edcl.get(2, 0.0) * levels["high_school"]
                + edcl.get(3, 0.0) * levels["some_college"]
            )
            / upper,
            "tertiary": degree,
        }
        shares = {
            "below_upper_secondary": edcl.get(1, 0.0),
            "upper_secondary": upper,
            "tertiary": edcl.get(4, 0.0),
        }
        rows += _rows("USA", birth_year, dissolved, shares, source)
    return rows


def italy_rows(shiw: pd.DataFrame) -> list:
    rows = []
    for i, birth_year in enumerate(BASTIANELLI_BIRTHS):
        edcl = _shares(shiw, birth_year)  # 1 lower secondary or less, 2 upper secondary,
        #                                   4 a degree
        dissolved = {
            group: np.mean([men[i], women[i]]) for group, (men, women) in BASTIANELLI_TABLE.items()
        }
        shares = {
            "below_upper_secondary": edcl.get(1, 0.0),
            "upper_secondary": edcl.get(2, 0.0) + edcl.get(3, 0.0),
            "tertiary": edcl.get(4, 0.0),
        }
        rows += _rows("ITA", birth_year, dissolved, shares, BASTIANELLI)
    return rows


def main() -> None:
    scf = pd.read_csv(
        DATA / "scf_households.csv", usecols=["year", "age", "edcl", "married", "wgt"]
    )
    shiw = pd.read_csv(
        DATA / "shiw_households.csv", usecols=["year", "age", "edcl", "married", "wgt"]
    )
    table = pd.DataFrame(us_rows(scf) + italy_rows(shiw))
    with open(OUT, "w") as out:
        out.write(HEADER + "\n")
        table.to_csv(out, index=False)
    print(table.drop(columns="source").to_string(index=False))


if __name__ == "__main__":
    main()
