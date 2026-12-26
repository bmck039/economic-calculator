"""The parts of one simulated household year: price paths, pay, leave and job loss, living
costs, loans and the mortgage, spending cuts, and the summary of a run."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .assumptions import (
    BUDGET_ELASTICITY_HIGH,
    CHILD_DISCRETIONARY,
    DISCRETIONARY,
    HEALTH_INSURANCE_LINES,
    IRELAND_PRIVATE_HEALTH,
    LTC_DEFAULT,
    MAX_SQUEEZE,
    OWNER_MAINTENANCE_PCT,
    REFINANCE_COST,
    REFINANCE_GAP,
    SCALE_BOUNDS,
    SUBSISTENCE_CUT,
    SURVEY_CORRECTION,
    SWISS_STYLE_MORTGAGE,
    VEHICLE_LINES,
)
from .career import STATE_LABEL, career_path
from .inputs import life_expectancy_65, pay_factor_for_education
from .model import CountryData, Plan
from .money import (
    annual_payment,
    loan_for_payment,
    replacement_rate_in_month,
    value_at_age,
    zero_if_missing,
)
from .params import lending_then
from .tax import uk_sdlt_first_time


def pension_contribution(iso3: str, gross: float, age: int, rules: dict) -> float:
    """Employee contribution to compulsory occupational pensions (not in OECD SSC)."""
    rate = zero_if_missing(rules.get("pension_emp_rate"))
    if rate <= 0 or gross <= 0:
        return 0.0
    if iso3 in SWISS_STYLE_MORTGAGE and iso3 == "CHE":
        if gross < 22_680 or age < 25:
            return 0.0
        coordinated_pay = min(max(min(gross, 90_720) - 26_460, 3_780), 64_260)
        credit = 0.07 if age < 35 else 0.10 if age < 45 else 0.15 if age < 55 else 0.18
        return coordinated_pay * credit / 2
    return rate * max(gross - zero_if_missing(rules.get("pension_franchise")), 0.0)


def leave_schedule(n_years: int, birth_t: list, rules: dict, plan: Plan) -> list[list[tuple]]:
    """Per earner, per month: (rr, cap, floor) while on paid leave, else None."""
    months = n_years * 12
    schedule: list[list] = [[None] * months, [None] * months]
    if not rules:
        return schedule
    take_up = plan.leave_scale
    primary = plan.primary_parent if plan.primary_parent in (0, 1) else 1
    other = 1 - primary
    stages = [
        (
            zero_if_missing(rules.get("leave1_months")) * take_up,
            zero_if_missing(rules.get("leave1_rr")),
            zero_if_missing(rules.get("leave1_cap")),
            zero_if_missing(rules.get("leave1_floor")),
        ),
        (
            zero_if_missing(rules.get("leave2_months")) * take_up,
            zero_if_missing(rules.get("leave2_rr")),
            zero_if_missing(rules.get("leave2_cap")),
            zero_if_missing(rules.get("leave2_floor")),
        ),
    ]
    partner = (
        zero_if_missing(rules.get("partner_leave_months")) * take_up,
        zero_if_missing(rules.get("partner_leave_rr")),
        zero_if_missing(rules.get("partner_leave_cap")),
        zero_if_missing(rules.get("partner_leave_floor")),
    )
    for birth in birth_t:
        if birth is None or birth < 0:
            continue
        birth_month = birth * 12 + 6  # births mid-year
        month = birth_month
        for n_months, replacement, cap, floor in stages:
            for k in range(int(round(n_months))):
                if 0 <= month + k < months:
                    schedule[primary][month + k] = (replacement, cap, floor)
            month += int(round(n_months))
        n_months, replacement, cap, floor = partner
        for k in range(int(round(n_months))):
            if 0 <= birth_month + k < months:
                schedule[other][birth_month + k] = (replacement, cap, floor)
    return schedule


def cohort_pay_path(cohort, age0: int, education: str | None, years: int, mode: str):
    """(growth, gap): the cohort's typical pay relative to economy-wide wages, h = 0..
    years-1 (today's age brackets + the gap that lasts; ratio to h = 0), and the lasting
    gap alone as a factor on a cross-sectional profile. None where no cohort data."""
    if cohort is None:
        return None
    if cohort.get("earn_ftyr", education) is not None:  # US: CPS ASEC
        # full-time year-round workers: a pay RATE, like the model's (all earners' annual
        # pay also mixes in part-year work - new graduates, people easing into retirement)
        log_pay = cohort.path("earn_ftyr", education, age0, years, mode)
        ok = ~np.isnan(log_pay)
        if not ok.any():
            return None
        log_pay = np.where(ok, log_pay, log_pay[ok][-1])
        gap = np.exp(
            [
                cohort.adjustment("earn_ftyr", education, age0, years_on, mode)
                for years_on in range(years)
            ]
        )
        return np.exp(log_pay - log_pay[0]), gap
    if cohort.get("earn_ses", "all") is not None:  # Europe: SES (age bands)
        gap = np.exp(
            [
                cohort.adjustment("earn_ses", "all", age0, years_on, mode)
                for years_on in range(years)
            ]
        )
        return None, gap
    return None


def price_paths(
    n_years: int,
    inflation: float,
    near: float | None,
    real_wage_growth: float,
    history,
    home_trend: float | None,
    rent_trend: float | None,
    real_home_growth: float,
):
    """Inflation by year, the price level, economy-wide real wages and the real paths of
    home prices and rents: the forecast, or (backtests) what actually happened."""
    # prices: the market's expectation for the next 5 years (US breakevens), then the
    # long-run rate
    inflation_by_year = [
        near / 100 if near is not None and t < 5 else inflation for t in range(n_years + 2)
    ]
    if history is not None:
        inflation_by_year = [
            history.inflation[t]
            if t < history.n() and history.inflation[t] == history.inflation[t]
            else inflation_by_year[t]
            for t in range(len(inflation_by_year))
        ]
    price_level = [1.0]
    for t in range(n_years + 1):
        price_level.append(price_level[-1] * (1 + inflation_by_year[t]))
    real_wage_level = [1.0]
    for t in range(n_years + 1):
        wage_growth = (
            history.wage_real[t]
            if history is not None
            and t < history.n()
            and history.wage_real[t] == history.wage_real[t]
            else real_wage_growth
        )
        real_wage_level.append(real_wage_level[-1] * (1 + wage_growth))
    real_home_prices, real_rents = [1.0], [1.0]
    for t in range(1, n_years + 1):
        home_growth = home_trend / 100 if home_trend is not None and t <= 10 else real_home_growth
        rent_growth = rent_trend / 100 if rent_trend is not None and t <= 10 else real_home_growth
        if history is not None and t - 1 < history.n():
            # a year the series does not reach: prices kept pace with that year's real
            # wages (not today's trend: that would carry the present into the past)
            wage_growth = history.wage_real[t - 1]
            in_step_with_wages = wage_growth if wage_growth == wage_growth else 0.0
            home_growth = (
                history.home_real[t - 1]
                if history.home_real[t - 1] == history.home_real[t - 1]
                else in_step_with_wages
            )
            rent_growth = (
                history.rent_real[t - 1]
                if history.rent_real[t - 1] == history.rent_real[t - 1]
                else in_step_with_wages
            )
        real_home_prices.append(real_home_prices[-1] * (1 + home_growth))
        real_rents.append(real_rents[-1] * (1 + rent_growth))
    return inflation_by_year, price_level, real_wage_level, real_home_prices, real_rents


def childcare_need(child_ages: list[int], plan: Plan, rules: dict, childcare0: float) -> float:
    """Paid care for this year's children (start-year money), before fewer working
    parents are taken into account: full-time until free pre-school, then after-school
    care (a fifth) to 10 - or the plan's own ages."""
    free_from = zero_if_missing(rules.get("free_childcare_from")) if rules else None
    care = 0.0
    for k in child_ages:
        if plan.childcare_to is not None or not rules:
            last = plan.childcare_to if plan.childcare_to is not None else 5
            care += childcare0 if plan.childcare_from <= k <= last else 0.0
        else:
            if plan.childcare_from <= k < max(free_from, plan.childcare_from):
                care += childcare0
            elif plan.childcare_from <= k <= 10:
                care += 0.2 * childcare0  # after-school / part-day care
    return care


def health_cost(
    rules: dict,
    iso3: str,
    ages,
    child_ages: list[int],
    dependent_to_age: int,
    have_health: bool,
    have_out_of_pocket: bool,
    poverty_line: float,
    earned: float,
    year: int,
    private_health: bool,
    n_dependants: int,
) -> float:
    """Health insurance and out-of-pocket costs for the year (2025 money)."""
    adults_cost = 0.0
    for age in ages:
        if have_health:
            young = rules.get("health_premium_young", float("nan"))
            premium = young if (age < 26 and young == young) else rules["health_premium_adult"]
            adults_cost += zero_if_missing(premium) * 12
        if have_out_of_pocket:
            adults_cost += zero_if_missing(rules.get("health_oop_adult"))
    children_cost = 0.0
    for k in child_ages:
        if k <= dependent_to_age:
            children_cost += (
                zero_if_missing(rules.get("health_premium_child")) * 12 * have_health
                + zero_if_missing(rules.get("health_oop_child")) * have_out_of_pocket
            )
    if iso3 == "USA":
        # means-tested public cover: CHIP for children below 200% of the federal poverty
        # guideline (state limits: median ~250%), Medicaid for adults below 138% (ACA
        # expansion, from 2014; 41 states)
        income_to_poverty_line = earned / poverty_line if poverty_line > 0 else 99.0
        if income_to_poverty_line < 2.0:
            children_cost = 0.0
        if income_to_poverty_line < 1.38 and year >= 2014:
            adults_cost = 0.0
    adults_cost += children_cost
    if private_health and iso3 == "IRL":
        adults_cost += 2 * IRELAND_PRIVATE_HEALTH[0] + n_dependants * IRELAND_PRIVATE_HEALTH[1]
    return adults_cost


def student_loan_year(
    iso3: str,
    balance: float,
    principal0: float,
    rate: float,
    years: int,
    gross: list[float],
    price_level: float,
    t: int,
) -> tuple[float, float]:
    """(payment this year, balance after it). England: 9% of pay above GBP 25,000,
    written off after 40 years; elsewhere a fixed monthly annuity."""
    if iso3 == "GBR":
        pay = sum(0.09 * max(pay - 25_000 * price_level, 0) for pay in gross)
        balance *= 1 + rate
        pay = min(pay, balance)
        balance -= pay
    else:
        monthly_payment, pay = annual_payment(principal0, rate, years) / 12, 0.0
        for _ in range(12):  # monthly, as the payment is computed
            if balance <= 0.005:
                break
            balance *= 1 + rate / 12
            paid = min(monthly_payment, balance)
            pay += paid
            balance -= paid
    if iso3 == "GBR" and t >= 40:
        balance = 0.0
    return pay, balance


def loan_limits(
    rules: dict,
    plan: Plan,
    iso3: str,
    price: float,
    rate: float,
    term: float,
    down_payment_min: float,
    household_gross: float,
    household_net: float,
    swiss_style: bool,
) -> dict:
    """The most a lender would lend under each of the country's rules."""
    limits = {"down payment (LTV)": price * (1 - down_payment_min)}
    stress = max(
        rate + zero_if_missing(rules.get("stress_add")) / 100,
        zero_if_missing(rules.get("stress_floor")) / 100,
    )
    max_payment_share = zero_if_missing(rules.get("dsti_max")) / 100
    other = 0.0
    if iso3 in ("USA", "CAN"):
        other = (
            price
            * (
                zero_if_missing(rules.get("property_tax_pct"))
                + zero_if_missing(rules.get("home_ins_pct"))
            )
            / 100
        )
    if swiss_style:
        # SBA rule: 5% imputed interest + 1% upkeep + amortisation to 2/3 LTV in 15 years
        # <= 1/3 of gross income
        cap = household_gross / 3 - 0.01 * price
        # loan*0.05 + (loan - 2/3 price)/15 <= cap  (amortisation part if > 2/3)
        loan = cap / 0.05
        if loan > 2 / 3 * price:
            loan = (cap + 2 / 3 * price / 15) / (0.05 + 1 / 15)
        limits["affordability (1/3 of gross at 5%)"] = max(loan, 0)
    elif max_payment_share > 0 and rules:
        basis = household_gross if rules.get("dsti_basis") == "gross" else household_net
        limits[
            f"payment-to-income ({max_payment_share * 100:.0f}% of {rules.get('dsti_basis')})"
        ] = loan_for_payment(max_payment_share * basis - other, stress, term)
    if zero_if_missing(rules.get("lti_max")) > 0:
        limits[f"loan-to-income ({rules['lti_max']:g}x gross)"] = (
            rules["lti_max"] * household_gross
        )
    if plan.max_payment_to_income is not None or not rules:
        cap_pct = plan.max_payment_to_income if plan.max_payment_to_income is not None else 40.0
        limits[f"payment-to-income ({cap_pct:g}% of net)"] = loan_for_payment(
            cap_pct / 100 * max(household_net, 0), rate, term
        )
    return limits


def purchase_tax(
    iso3: str,
    rules: dict,
    inputs: dict,
    user_rate: bool,
    price: float,
    price_level: float,
    age1: int,
) -> float:
    """Transfer tax / stamp duty on buying (first-time-buyer reliefs where they exist)."""
    if user_rate or not rules:
        return price * inputs["transfer_tax_pct"]["value"] / 100
    if iso3 == "GBR":
        return uk_sdlt_first_time(price / price_level) * price_level
    if iso3 == "NLD":
        return 0.0 if age1 < 35 and price / price_level <= 555_000 else 0.02 * price
    if iso3 == "PRT":
        return 0.0 if age1 <= 35 and price / price_level <= 330_539 else 0.06 * price
    return price * zero_if_missing(rules.get("transfer_pct")) / 100


def owner_costs(
    plan: Plan,
    rules: dict,
    iso3: str,
    home_value: float,
    mortgage_balance: float,
    buy_price: float,
    original_loan: float,
    interest: float,
    price_level: float,
) -> dict:
    """An owner's yearly costs beyond the mortgage payment: upkeep, property tax,
    insurance, mortgage insurance, and mortgage-interest relief (negative)."""
    if plan.owner_cost_pct is not None or not rules:
        pct = plan.owner_cost_pct if plan.owner_cost_pct is not None else 1.0
        return {"owner_costs": home_value * pct / 100}
    costs = {
        "owner_costs": home_value
        * (
            OWNER_MAINTENANCE_PCT
            + zero_if_missing(rules.get("property_tax_pct"))
            + zero_if_missing(rules.get("home_ins_pct"))
        )
        / 100
    }
    extra = 0.0
    if iso3 == "USA" and mortgage_balance > 0.8 * buy_price:
        extra += 0.005 * mortgage_balance  # PMI
    if zero_if_missing(rules.get("borrower_ins_pct")) and mortgage_balance > 0:
        extra += original_loan * rules["borrower_ins_pct"] / 100  # FR assurance emprunteur
    if extra:
        costs["mortgage_insurance"] = extra
    if iso3 == "NLD":
        relief = 0.3748 * max(interest - 0.0035 * home_value, 0)
    else:
        cap = zero_if_missing(rules.get("relief_cap"))
        relief = zero_if_missing(rules.get("relief_rate")) * (
            min(interest, cap * price_level) if cap else interest
        )
    if relief:
        costs["mortgage_interest_relief"] = -relief
    return costs


def cut_extras(spending: dict, need: float, retired: bool) -> float:
    """A shortfall's first answer: discretionary spending cut by up to MAX_SQUEEZE of it
    (the unrecorded line as discretionary as the recorded basket, children's costs 40%
    discretionary; retirees: the whole basket). Changes `spending`; returns the cut."""
    keys = [k for k in spending if k in DISCRETIONARY or (retired and k.startswith("budget:"))]
    basket = sum(
        amount
        for k, amount in spending.items()
        if k.startswith("budget:") and k != "budget:other_unrecorded"
    )
    discretionary_share = (
        sum(spending[k] for k in keys if k != "budget:other_unrecorded") / basket
        if basket > 0 and not retired
        else 1.0
    )
    unrecorded = spending.get("budget:other_unrecorded", 0.0)
    keys = [k for k in keys if k != "budget:other_unrecorded"]
    pool = (
        sum(spending[k] for k in keys)
        + CHILD_DISCRETIONARY * spending.get("children", 0.0)
        + discretionary_share * unrecorded
    )
    cut = min(need, MAX_SQUEEZE * pool)
    if not cut > 0:
        return 0.0
    cut_share = cut / pool
    for k in keys:
        spending[k] *= 1 - cut_share
    if "children" in spending:
        spending["children"] *= 1 - CHILD_DISCRETIONARY * cut_share
    if unrecorded:
        spending["budget:other_unrecorded"] = unrecorded * (1 - discretionary_share * cut_share)
    return cut


def cut_living_costs(spending: dict, need: float) -> float:
    """Beyond what can be borrowed: everything but housing, care, health and loans cut by
    up to SUBSISTENCE_CUT. Changes `spending`; returns the cut."""
    keys = [
        k
        for k in spending
        if k.startswith("budget:") or k in ("children", "cars", "public_transport", "emergencies")
    ]
    pool = sum(spending[k] for k in keys)
    cut = min(need, SUBSISTENCE_CUT * pool)
    if not (cut > 0 and pool > 0):
        return 0.0
    cut_share = cut / pool
    for k in keys:
        spending[k] *= 1 - cut_share
    return cut


def own_cost_index(rows: list[dict]) -> list[float]:
    """The household's own cost of living, chained with last year's spending as weights."""
    index = [1.0]
    for before, after in zip(rows[:-1], rows[1:]):
        weights = {
            k: amount
            for k, amount in before["_exp"].items()
            if k in before["_pfac"] and k in after["_pfac"] and before["_pfac"][k] > 0
        }
        total = sum(weights.values())
        index.append(
            index[-1]
            * (
                sum(
                    amount * after["_pfac"][k] / before["_pfac"][k]
                    for k, amount in weights.items()
                )
                / total
                if total > 0
                else after["price_factor"] / before["price_factor"]
            )
        )
    return index


def living_budget(
    country_data: CountryData,
    plan: Plan,
    to_start_money,
    have_cars: bool,
    have_health: bool,
    have_out_of_pocket: bool,
) -> dict:
    """The survey basket per year (start-year money), raised to national-accounts totals,
    without the lines the car and health modules replace."""
    survey_correction = (
        plan.survey_correction if plan.survey_correction is not None else SURVEY_CORRECTION
    )
    budget0 = {}
    for k, amount in country_data.budget.items():
        annual = to_start_money(amount.value, amount.year) * 12
        if have_cars and k in VEHICLE_LINES:
            continue
        if have_cars and k in ("transport_all", "cp07_unsplit"):
            annual *= 0.2  # no COICOP 07 split (UK, PT, RO): the transport-services part (~20%)
        if (have_health and k in HEALTH_INSURANCE_LINES) or (
            have_out_of_pocket and k == "health_out_of_pocket"
        ):
            continue
        coverage = (country_data.budget_coverage or {}).get(k, 1.0)
        budget0[k] = annual * plan.budget_scale * max(coverage, 1.0) ** survey_correction
    return budget0


def mortgage_terms(
    rules: dict,
    inputs: dict,
    plan: Plan,
    iso3: str,
    age1: int,
    t: int,
    rate_now: float,
    rate_long_run: float,
    history,
    down_payment_given: bool,
    price: float,
    price_level: float,
) -> tuple[float, float, float, bool]:
    """(minimum down payment share, term, rate, fixed for the whole term) for a home
    bought this year."""
    young = age1 <= zero_if_missing(rules.get("young_max_age"))
    if down_payment_given or not rules:
        down_payment_min = inputs["down_payment_pct"]["value"] / 100
    else:
        # the young buyers' own share applies from the year its scheme began (blank: no
        # start year known, so every year); a past year before it had the general rule
        scheme_start = rules.get("young_down_from", float("nan"))
        scheme_running = (
            history is None or scheme_start != scheme_start or history.year0 + t >= scheme_start
        )
        down_share = rules["down_pct_young"] if young and scheme_running else rules["down_pct"]
        down_payment_min = down_share / 100
    term = (rules.get("term_young") if young else rules.get("term")) if rules else None
    if plan.mortgage_years is not None:
        term = plan.mortgage_years
    elif term is None or term != term:
        term = 25
    if history is not None and not down_payment_given and plan.mortgage_years is None:
        # a past year's lending: buyers' own share and terms as they were then, and any
        # legal cap on the loan
        down_factor, term_factor, max_loan_to_value = lending_then(iso3, history.year0 + t)
        down_payment_min = min(down_payment_min * down_factor, 1.0)
        term = max(round(term * term_factor), 1)
        if max_loan_to_value == max_loan_to_value:
            down_payment_min = max(down_payment_min, 1 - max_loan_to_value / 100)
    rate = new_loan_rate(t, rate_now, rate_long_run, history)
    fixed_all = False
    if iso3 == "HUN" and price / price_level <= 100e6 and age1 < 99:  # Otthon Start
        rate, down_payment_min, term, fixed_all = 0.03, 0.10, 25, True
    return down_payment_min, term, rate, fixed_all


LOW_SPENDING_SHARE = 0.8  # warn below this share of a typical household's spending


def summarise(
    df: pd.DataFrame,
    plan: Plan,
    retirement_age: int,
    horizon: int,
    pension_nrr: dict,
    rules: dict,
    warnings: list[str],
) -> dict:
    """Retirement figures (start-year money) and the warnings that need the whole run."""
    squeezed = df[df["spending_squeeze"] > 0.005 * df["expenses_recurring"]]  # not rounding
    if not squeezed.empty:
        cut = squeezed["spending_squeeze"] / (
            squeezed["expenses_recurring"] + squeezed["spending_squeeze"]
        )
        warnings.append(
            f"Money ran short in {len(squeezed)} year(s) (ages {int(squeezed['age1'].min())}-"
            f"{int(squeezed['age1'].max())}): discretionary spending (recreation, eating "
            "out, clothes, furnishings - then, beyond a small overdraft, other "
            f"living costs) was cut by up to {cut.max():.0%} of the budget."
        )
    if "spending_constrained" in df:
        # the life-cycle plan: years it had nothing left to draw on and spent well below
        # what a typical household with its income spends (living on what comes in is
        # normal for the young: no warning)
        relative = df["consumption"] / df["consumption_norm"].replace(0, float("nan"))
        held = df[df["spending_constrained"].astype(bool) & (relative < LOW_SPENDING_SHARE)]
        if not held.empty:
            warnings.append(
                f"Spending fell to as little as {relative[held.index].min():.0%} of a "
                f"typical household's in {len(held)} year(s) (ages {int(held['age1'].min())}-"
                f"{int(held['age1'].max())}): savings were used up and the regular bills "
                "left little for day-to-day spending."
            )
    if (df["liquid"] < 0).any():
        age = int(df.loc[df["liquid"] < 0, "age1"].iloc[0])
        low = df.loc[df["liquid"].idxmin()]
        warnings.append(
            f"Liquid savings go below zero at age {age} (lowest {low['liquid']:,.0f} "
            f"at age {int(low['age1'])}); the gap is financed at {plan.debt_rate}% "
            "debt. Add current savings, delay big events or trim spending."
        )
    retired = df[df["retired"].astype(bool)]
    work = df[(df["gross"] > 0)]
    summary = {
        "retirement_age": retirement_age,
        "horizon_age": horizon,
        "pension_nrr": pension_nrr.get(1.0, zero_if_missing(rules.get("pension_nrr"))),
    }
    n_years = min(10, len(df) - 1)
    if n_years > 0:  # %/yr over the first (up to) 10 years: own costs vs consumer prices
        summary["own_inflation"] = 100 * (
            (df["cost_index"].iloc[n_years] / df["cost_index"].iloc[0]) ** (1 / n_years) - 1
        )
        summary["cpi_inflation"] = 100 * (
            (df["price_factor"].iloc[n_years] / df["price_factor"].iloc[0]) ** (1 / n_years) - 1
        )
        summary["own_inflation_years"] = n_years
    if not retired.empty:
        first_retired = retired.iloc[0]
        summary["pension_income_real"] = float(
            first_retired["pension_income"] / first_retired["price_factor"]
        )
        summary["net_worth_at_retirement_real"] = float(
            first_retired["net_worth"] / first_retired["price_factor"]
        )
        last_work = work.tail(5)
        if not last_work.empty:
            spending_working = (last_work["expenses_recurring"] / last_work["price_factor"]).mean()
            spending_retired = (retired["expenses_recurring"] / retired["price_factor"]).mean()
            summary["retirement_spending_ratio"] = (
                float(spending_retired / spending_working) if spending_working else None
            )
            income_working = (last_work["net_income"] / last_work["price_factor"]).mean()
            summary["pension_vs_last_net"] = (
                float(summary["pension_income_real"] / income_working) if income_working else None
            )
        short = retired[(retired["liquid"] < 0) | (retired["old_age_assistance"] > 0)]
        if not short.empty:
            age = int(short["age1"].iloc[0])
            summary["savings_run_out_age"] = age
            n_assisted = int((retired["old_age_assistance"] > 0).sum())
            warnings.append(
                f"In retirement, savings run out at age {age}: the pension does "
                "not cover a basic budget"
                + (
                    ", so living costs are cut and the gap is borrowed against the home"
                    if df["owned"].any()
                    else ", so living costs are cut"
                )
                + (
                    f"; in {n_assisted} year(s) the state's minimum income for older "
                    "people would have to fill the rest"
                    if n_assisted
                    else ""
                )
                + "."
            )
    return summary


def earnings_setup(
    plan: Plan,
    country_data: CountryData,
    inputs: dict,
    n_years: int,
    to_start_money,
    warnings: list[str],
):
    """Each earner's pay at the start and how it grows: the country's profile by age (x
    degree), the generation's lasting gap, and (US) careers from today's job market. Adds
    the career and cohort notes to `inputs`. Returns (profiles, cohort paths, career paths,
    career data, factors for a stated current pay)."""

    def education_factor(i: int, age: float) -> float:
        earner = plan.earners[i]
        return (
            pay_factor_for_education(country_data, earner.education, age)
            if plan.education_pay
            else 1.0
        )

    # ---- earnings at the start, per earner (start-year money)
    profiles = []
    for e in plan.earners:
        profile = country_data.earnings.get(e.percentile) or country_data.earnings.get("median")
        if e.percentile not in country_data.earnings:
            warnings.append(
                f"{e.percentile} earnings not available for {country_data.name}; using median"
            )
        profiles.append(profile)
    earnings_year = country_data.earnings_source.year

    # ---- cohorts: each partner's cohort vs the people before it at the same age
    cohort, cohort_mode = country_data.cohort, plan.cohort_effects
    cohort_pay = [
        cohort_pay_path(
            cohort, e.age, e.education if plan.education_pay else None, n_years, cohort_mode
        )
        for e in plan.earners
    ]
    for i, e in enumerate(plan.earners):
        if cohort_pay[i] is None or cohort_pay[i][0] is None:
            # no full-time series by single age: the country's full-time pay by age
            # (today's brackets) x the generation gap that lasts, where measured
            profile = country_data.earnings.get(e.percentile) or country_data.earnings.get(
                "median"
            )
            if profile:
                education = e.education if plan.education_pay else None
                base = value_at_age(profile, e.age) * pay_factor_for_education(
                    country_data, education, e.age
                )
                shape = np.array(
                    [
                        value_at_age(profile, e.age + years_on)
                        * pay_factor_for_education(country_data, education, e.age + years_on)
                        / base
                        if base > 0
                        else 1.0
                        for years_on in range(n_years)
                    ]
                )
                gap = cohort_pay[i][1] if cohort_pay[i] is not None else np.ones(n_years)
                cohort_pay[i] = (shape * gap, gap)
    # ---- careers from today's job market (US): situation mix, moves, raises
    paths = [None, None]
    career_data = country_data.career if plan.career_model else None
    if career_data is not None:
        for i, e in enumerate(plan.earners):
            pay_now = e.pay_now / to_start_money(1.0, career_data.year) if e.pay_now else None
            paths[i] = career_path(
                career_data,
                e.age,
                e.education if plan.education_pay else None,
                n_years,
                percentile=e.percentile,
                job=e.job,
                pay_now=pay_now,
                window="trend" if plan.job_market == "trend" else "current",
                growth=cohort_pay[i][0] if cohort_pay[i] else None,
            )
        for i, path in enumerate(paths):
            mix_now = path.mix[0]
            inputs[f"P{i + 1} situation now"] = {
                "value": round(100 * mix_now.get(path.start_state or "FT_grad", 0.0), 1),
                "unit": "%",
                "year": career_data.year,
                "quality": "A",
                "estimated": False,
                "source": f"{career_data.source} {career_data.window}: "
                + (
                    f"{STATE_LABEL[path.start_state]} (your input)"
                    if path.start_state
                    else "today's mix for this age and degree - "
                    + ", ".join(f"{STATE_LABEL[k]} {share:.0%}" for k, share in mix_now.items())
                ),
                "note": f"pay at the {path.quantile:.0f}th percentile of each situation; "
                "moves between situations as people of this age and degree make them now"
                + (
                    "; the last year's change continues 5 years"
                    if plan.job_market == "trend"
                    else ""
                ),
            }
    for i, e in enumerate(plan.earners):
        if cohort_pay[i] is None or cohort is None:
            continue
        series = "earn_ftyr" if cohort.get("earn_ftyr", None) is not None else "earn_ses"
        degree = e.education if plan.education_pay else None
        gap_now = cohort.gap_now(series, degree, e.age, 10)
        gap_lasting = cohort.adjustment(series, degree, e.age, 10, cohort_mode)
        source = cohort.source.get(series, "")
        inputs[f"P{i + 1} cohort pay gap"] = {
            "value": round(100 * (np.exp(gap_lasting) - 1), 1),
            "unit": "%",
            "quality": "B",
            "estimated": True,
            "year": cohort.latest_year(series),
            "source": f"{source}: people aged {e.age} now earn "
            f"{100 * (np.exp(gap_now) - 1):+.1f}% "
            + ("(full time, year round) " if series == "earn_ftyr" else "")
            + "vs people 10 years older when they were this age (relative to all workers; "
            "last 3 surveys)",
            "note": (
                "in 10 years: this much vs today's people aged "
                f"{e.age + 10}; "
                + (
                    "the whole gap lasts (your choice)"
                    if cohort_mode == "full"
                    else "no gap carried (your choice)"
                    if cohort_mode == "off"
                    else f"{100 * cohort.phi(series, 10):.0f}% of such gaps have lasted 10 years "
                    "in past surveys"
                    + (f" ({cohort.borrowed[series]})" if series in cohort.borrowed else "")
                )
            ),
        }
    # elsewhere: a stated current pay sets the level (the profile keeps its shape)
    pay_factor = [1.0, 1.0]
    for i, e in enumerate(plan.earners):
        if paths[i] is None and e.pay_now:
            base = to_start_money(
                value_at_age(profiles[i], e.age) * education_factor(i, e.age), earnings_year
            )
            pay_factor[i] = e.pay_now * 12 / base if base > 0 else 1.0

    return profiles, cohort_pay, paths, career_data, pay_factor


def life_events(plan: Plan, country_data: CountryData, to_start_money, age0: int, n_years: int):
    """Years (from the start) of a family gift and an inheritance, and the yearly cost of
    university and of long-term care (start-year money) with the year care begins."""
    gift_t = (
        (plan.family_gift_age if plan.family_gift_age is not None else plan.buy_house_age)
        if plan.family_gift
        else None
    )
    gift_t = None if gift_t is None else max(gift_t - age0, 0)
    inheritance_t = None
    if plan.inheritance:
        if plan.inheritance_age is not None:
            inheritance_t = plan.inheritance_age - age0
        else:  # when the parents (30 years older) reach today's life expectancy at 65
            life_expectancy = life_expectancy_65(country_data, plan.start_year) or 85.0
            inheritance_t = int(round(life_expectancy)) - 30 - age0
        inheritance_t = max(inheritance_t, 0)
    university0 = (
        to_start_money(country_data.university_cost.value, country_data.university_cost.year)
        if country_data.university_cost is not None
        else 0.0
    )
    if plan.ltc_cost is not None:
        ltc0 = plan.ltc_cost
    elif country_data.iso3 in LTC_DEFAULT:
        ltc0 = to_start_money(
            LTC_DEFAULT[country_data.iso3][0] * country_data.lcu_per_usd.value
            if country_data.currency != "USD"
            else LTC_DEFAULT[country_data.iso3][0],
            LTC_DEFAULT[country_data.iso3][2],
        )
    else:
        ltc0 = 0.0
    ltc_from = n_years - plan.ltc_years if plan.ltc_years else None
    return gift_t, inheritance_t, university0, ltc0, ltc_from


def spending_scale(
    plan: Plan, income: float, survey_income0: float, real_wage_level: float
) -> float:
    """The living budget vs the survey couple's: income relative to the survey couple's
    (whose income grows with economy-wide real wages - spending norms rise with average
    incomes, so only income RELATIVE to peers moves the budget) to the budget
    elasticity - in proportion below the survey couple's income, less above it."""
    relative_income = income / (survey_income0 * real_wage_level)
    elasticity_above = (
        plan.budget_elasticity_high
        if plan.budget_elasticity_high is not None
        else BUDGET_ELASTICITY_HIGH
    )
    if elasticity_above is None:
        elasticity_above = plan.budget_elasticity
    elasticity = plan.budget_elasticity if relative_income <= 1 else elasticity_above
    return real_wage_level * (
        min(max(relative_income**elasticity, SCALE_BOUNDS[0]), SCALE_BOUNDS[1])
        if income > 0
        else SCALE_BOUNDS[0]
    )


def new_loan_rate(t: int, rate_now: float, rate_long_run: float, history) -> float:
    """What a new mortgage costs t years from now: today's rate moving to the forward rate
    over 5 years - or (backtests) what new loans cost that year."""
    rate = rate_now + (rate_long_run - rate_now) * min(t / 5, 1.0)
    if (
        history is not None
        and t < len(history.years)
        and history.mortgage_rate[t] == history.mortgage_rate[t]
    ):
        rate = history.mortgage_rate[t] / 100
    return rate


def mortgage_year(
    balance: float,
    rate: float,
    years_left: float,
    payment: float,
    fixed_until_age: float,
    age: int,
    *,
    swiss_style: bool,
    buy_price: float,
    original_loan: float,
    can_refinance: bool,
    new_rate: float,
    rate_long_run: float,
):
    """One year of a mortgage: refinancing where loans can be repaid without penalty (US,
    Denmark: when new loans cost REFINANCE_GAP points less, a new 30-year loan at that rate,
    costs added - so equity builds more slowly than the original schedule), the long-run
    rate once the fixed period is over, then twelve monthly payments (Swiss style:
    interest only, the part above 2/3 of the price repaid over 15 years).
    Returns (balance, rate, years left, payment, fixed period, age, interest, principal)."""
    interest = principal = 0.0
    if can_refinance and new_rate < rate - REFINANCE_GAP and years_left < 28:
        balance *= 1 + REFINANCE_COST
        rate, years_left = new_rate, 30
        payment = annual_payment(balance, rate, years_left)
        fixed_until_age = age + 99
    if age >= fixed_until_age and abs(rate - rate_long_run) > 1e-9:
        rate = rate_long_run  # fixed period over: long-run average rate
        if not swiss_style:
            payment = annual_payment(balance, rate, max(years_left, 1))
    if swiss_style:
        interest = balance * rate
        excess = balance - 2 / 3 * buy_price
        principal = min(max(excess, 0), max(original_loan - 2 / 3 * buy_price, 0) / 15)
        balance -= principal
    else:
        for _ in range(12):
            interest_month = balance * rate / 12
            principal_month = min(payment / 12 - interest_month, balance)
            interest += interest_month
            principal += principal_month
            balance -= principal_month
    return balance, rate, years_left - 1, payment, fixed_until_age, age + 1, interest, principal


def leave_months(
    leave: list,
    t: int,
    usual_gross: list[float],
    usual_net: list[float],
    primary_parent: int,
    family_work_factor: float,
    wage_level: float,
):
    """Parental leave this year: (share of the year each earner is paid, leave benefits,
    months on leave per earner). Benefits replace a share of the earner's usual net pay
    (the primary parent's before the child penalty), within the country's cap and floor."""
    paid_share = [1.0, 1.0]
    benefits = 0.0
    months_on_leave = [0, 0]
    for i in (0, 1):
        if usual_gross[i] <= 0:
            continue
        for month in range(t * 12, t * 12 + 12):
            spec = leave[i][month] if month < len(leave[i]) else None
            if spec is None:
                continue
            replacement, cap, floor = spec
            base_net = (
                usual_net[i] / family_work_factor
                if i == primary_parent and family_work_factor > 0
                else usual_net[i]
            )
            benefit = replacement * base_net / 12
            if cap > 0:
                benefit = min(benefit, cap * wage_level)
            benefit = max(benefit, floor * wage_level)
            benefits += benefit
            months_on_leave[i] += 1
        paid_share[i] -= months_on_leave[i] / 12
    return paid_share, benefits, months_on_leave


def job_loss_months(
    job_loss, t: int, job_loss_t: int, nrr: dict, usual_net_income: float, earner_net: float
) -> tuple[int, float]:
    """A simulated job loss: (months out of work this year, benefits). Benefits bring the
    household to the net replacement rate of its usual net income for each month."""
    months_this_year = [
        month
        for month in range(1, job_loss.months + 1)
        if job_loss_t * 12 + month - 1 in range(t * 12, t * 12 + 12)
    ]
    if not months_this_year:
        return 0, 0.0
    household_net_month, earner_net_month = usual_net_income / 12, earner_net / 12
    return len(months_this_year), sum(
        max(
            replacement_rate_in_month(nrr, month) * household_net_month
            - (household_net_month - earner_net_month),
            0,
        )
        for month in months_this_year
    )
