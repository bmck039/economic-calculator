"""Does the simulation start where people of each age are now, and move as they do?

For every starting age it compares the first years of the default plan with the surveys:

  pay           the model's pay path vs today's age brackets (full-time year-round pay,
                CPS ASEC) and vs the cohort benchmark (brackets + the gap that lasts)
  unemployment  the model's (CPS monthly careers) vs the March supplement at those ages
(wealth and ownership are validated against what really happened instead, in
econsim.backtest: never against today's older couples, who are another generation)

and backtests the cohort method itself: estimated on surveys up to a cut-off year, how
well it forecast what the cohorts then did, against simply assuming people reach today's
older brackets.

    python -m econsim.validate [--country USA] [--edu bachelor] [--out report.md]
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .assumptions import START_WEALTH_EDUCATION
from .cohort import CohortData, fit_all
from .data import DataStore
from .engine import simulate
from .inputs import start_wealth_value
from .model import Earner, Plan


@dataclass
class AgeCheck:
    age: int
    education: str
    pay_model: list  # pay ratio to year 0, relative to economy-wide wages
    pay_brackets: list  # today's brackets (full-time year-round)
    pay_cohort: list  # brackets + lasting gap
    unemployment_model: list  # %
    unemployment_survey: list  # % (March, same ages, today)
    net_worth_model: list  # net worth (today's money)
    net_worth_survey: list  # median of couples at those ages now (+ cohort gap)
    buy_age: float | None
    own50_age: float | None


def _economy(years: pd.DataFrame, real_wage_growth: float) -> np.ndarray:
    return (1 + real_wage_growth / 100) ** years["t"].to_numpy() * years["price_factor"].to_numpy()


def check_age(country_data, age: int, education: str, years: int = 6, **plan_options) -> AgeCheck:
    cohort: CohortData = country_data.cohort
    plan = Plan(
        country_data.iso3,
        (Earner(age, education=education), Earner(age, education=education)),
        unemployment_risk=True,
        **plan_options,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = simulate(plan, country_data)
    years_table = result.years.iloc[:years]
    economy = _economy(years_table, result.inputs["real_wage_growth"]["value"])
    gross_real = years_table["gross1"].to_numpy() / economy
    pay_model = list(gross_real / gross_real[0]) if gross_real[0] > 0 else [np.nan] * years
    brackets_path = cohort.path("earn_ftyr", education, age, years, "off")
    cohort_path = cohort.path("earn_ftyr", education, age, years, "history")
    pay_brackets = list(np.exp(brackets_path - brackets_path[0]))
    pay_cohort = list(np.exp(cohort_path - cohort_path[0]))
    unemployment_model = (
        [100 * float(x) for x in result.career[0].unemployment[:years]]
        if getattr(result, "career", None)
        else [np.nan] * years
    )
    unemployment_series = cohort.get("unemp", education)
    unemployment_survey = []
    for years_on in range(years):
        age_then = age + years_on
        latest_level = unemployment_series.level[-1] if unemployment_series is not None else None
        unemployment_survey.append(
            100
            * float(
                np.interp(
                    age_then,
                    unemployment_series.ages[~np.isnan(latest_level)],
                    latest_level[~np.isnan(latest_level)],
                )
            )
            if unemployment_series is not None
            else np.nan
        )
    price_level = years_table["price_factor"].to_numpy()
    net_worth_model = (
        (
            years_table["liquid"]
            + years_table["retirement_account"]
            + years_table["home_value"]
            - years_table["mortgage_balance"]
        )
        / price_level
    ).to_numpy()
    net_worth_survey = []
    wealth_education = START_WEALTH_EDUCATION.get(education, "all")
    for years_on in range(years):
        found = start_wealth_value(country_data, "networth", age + years_on, education)
        if found is None:
            net_worth_survey.append(np.nan)
            continue
        cohort_shift = cohort.adjustment("networth", wealth_education, age, years_on, "history")
        net_worth_survey.append(found[0] * float(np.exp(cohort_shift)))
    purchases = [e for e in result.events if e["event"] == "House purchase"]
    buy = purchases[0]["age"] if purchases else (age if result.years["owned"].iloc[0] else None)
    own = country_data.start_wealth
    owner_rows = own[
        (own["statistic"] == "scf_own")
        & (own["education"] == wealth_education)
        & (own["household_type"] == "couple")
    ].sort_values("age")
    found = owner_rows.set_index("age")["value"]
    own50 = next(
        (
            float(age_then)
            for age_then in found.index
            if all(found.get(age_then + k, 0) >= 0.5 for k in range(3))
        ),
        None,
    )
    retirement_age = result.inputs["retirement_age"]["value"]
    pay_model = [
        x if age + years_on < retirement_age else np.nan for years_on, x in enumerate(pay_model)
    ]
    return AgeCheck(
        age,
        education,
        pay_model,
        pay_brackets,
        pay_cohort,
        unemployment_model,
        unemployment_survey,
        list(net_worth_model),
        net_worth_survey,
        buy,
        own50,
    )


def sweep(
    country_data,
    ages=range(20, 65),
    educations=("bachelor", "upper_secondary"),
    years=6,
    **plan_options,
) -> pd.DataFrame:
    rows = []
    for education in educations:
        for age in ages:
            check = check_age(country_data, age, education, years, **plan_options)
            for years_on in range(years):
                rows.append(
                    {
                        "edu": education,
                        "age0": age,
                        "h": years_on,
                        "age": age + years_on,
                        "pay_model": check.pay_model[years_on],
                        "pay_brackets": check.pay_brackets[years_on],
                        "pay_cohort": check.pay_cohort[years_on],
                        "unemp_model": check.unemployment_model[years_on],
                        "unemp_survey": check.unemployment_survey[years_on],
                        "nw_model": check.net_worth_model[years_on],
                        "nw_survey": check.net_worth_survey[years_on],
                        "buy_age": check.buy_age,
                        "own50_age": check.own50_age,
                    }
                )
    return pd.DataFrame(rows)


def backtest(table: pd.DataFrame, measure: str, cut: int, horizons=(5, 8, 10)) -> list[dict]:
    """Estimate on surveys up to `cut`, forecast the cohorts' level h years on, compare
    with what the surveys then showed. Errors in the statistic's relative units."""
    rows = table[table["measure"] == measure]
    fits = fit_all(rows, max_year=cut)
    past = CohortData.from_table(rows, fits=fits, max_year=cut)
    full = CohortData.from_table(rows, fits=fits)
    out = []
    for horizon in horizons:
        if cut + horizon > rows["year"].max():
            continue
        errors_cohort, errors_brackets = [], []
        for (statistic, education), past_series in past.series.items():
            full_series = full.series[(statistic, education)]
            for age in range(20, 65 - horizon):
                now = past_series.relative_at(age + horizon, cut)
                actual = full_series.relative_at(age + horizon, cut + horizon)
                cohort_shift = past.adjustment(statistic, education, age, horizon, "history")
                if now == now and actual == actual:
                    errors_cohort.append(actual - (now + cohort_shift))
                    errors_brackets.append(actual - now)
        if errors_cohort:
            out.append(
                {
                    "measure": measure,
                    "cut": cut,
                    "h": horizon,
                    "n": len(errors_cohort),
                    "rmse_cohort": float(np.sqrt(np.mean(np.square(errors_cohort)))),
                    "rmse_brackets": float(np.sqrt(np.mean(np.square(errors_brackets)))),
                    "phi": past.phi(measure, horizon),
                }
            )
    return out


def report(country_data, table: pd.DataFrame | None = None) -> str:
    checks = sweep(country_data)
    lines = ["# Cohort validation", ""]
    for education, rows in checks.groupby("edu"):
        early = rows[rows["h"].between(1, 3)]
        error_brackets = (early["pay_model"] / early["pay_brackets"] - 1).abs()
        error_cohort = (early["pay_model"] / early["pay_cohort"] - 1).abs()
        lines += [
            f"## {education}",
            "",
            f"- pay, years 1-3: model vs today's brackets: median "
            f"{error_brackets.median():.1%} apart (max {error_brackets.max():.1%}); vs cohort "
            f"benchmark {error_cohort.median():.1%} (max {error_cohort.max():.1%})",
            f"- unemployment: model {rows['unemp_model'].mean():.1f}% vs survey "
            f"{rows['unemp_survey'].mean():.1f}% on average; largest gap "
            f"{(rows['unemp_model'] - rows['unemp_survey']).abs().max():.1f} pp",
            "",
        ]
        lines.append("")
    lines += [
        "Wealth and home ownership are not checked here against today's older "
        "couples (that would mix generations): `python -m econsim.backtest` starts "
        "real SCF couples in past waves and compares with the same birth years in "
        "later waves.",
        "",
    ]
    if table is not None:
        lines += [
            "## Backtest of the cohort method",
            "",
            "| statistic | estimated up to | horizon | phi | error (cohort) | "
            "error (today's brackets) |",
            "|---|---|---|---|---|---|",
        ]
        for statistic in ("earn_ftyr", "hh_income", "own", "fin_assets"):
            for cut in (2014, 2016):
                for result in backtest(table, statistic, cut):
                    lines.append(
                        f"| {statistic} | {cut} | {result['h']} | {result['phi']:.2f} | "
                        f"{result['rmse_cohort']:.3f} | {result['rmse_brackets']:.3f} |"
                    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", default="USA")
    parser.add_argument("--out")
    args = parser.parse_args()
    store = DataStore()
    country_data = store.country(args.country)
    table = store.cohort[store.cohort["iso3"] == args.country]
    text = report(country_data, table)
    if args.out:
        open(args.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
