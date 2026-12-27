"""The plan the sidebar describes: for the chosen place, or (with its own data defaults
for local prices) for a place it is compared with."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from econsim.assumptions import OWNING_VALUE, OWNING_VALUE_CHILDREN, PATIENCE
from econsim.model import CountryData, Earner, JobLoss, Plan
from ui.sidebar import BUY_WHEN_IT_PAYS, TYPICAL_BUDGET, buy_house_age


def build_plan(
    choices: SimpleNamespace, iso3: str, override: bool, state: str | None = None
) -> Plan:
    """Plan for iso3 (st_: US state). `override` = use the sidebar's money inputs (the
    place chosen above); comparison places use their own data defaults for local prices."""
    state = choices.state if override else state
    job_loss = (
        JobLoss(
            choices.job_loss_partner - 1, int(choices.job_loss_age), int(choices.job_loss_months)
        )
        if choices.job_loss_on
        else None
    )
    place_data = choices.store.country(iso3, state if iso3 == "USA" else None)
    # money amounts entered for the main country move to others at PPP
    ppp_factor = (
        1.0
        if override
        else place_data.lcu_per_intl.value / choices.country_data.lcu_per_intl.value
    )
    plan = Plan(
        country=iso3,
        earners=(
            Earner(
                int(choices.age1),
                choices.percentile1,
                choices.career_growth1,
                education=choices.degree1,
                job=choices.job1,
                pay_now=float(choices.pay_now1)
                if override and choices.pay_now1 > 0 and choices.job1 != "U"
                else None,
            ),
            Earner(
                int(choices.age2),
                choices.percentile2,
                choices.career_growth2,
                education=choices.degree2,
                job=choices.job2,
                pay_now=float(choices.pay_now2)
                if override and choices.pay_now2 > 0 and choices.job2 != "U"
                else None,
            ),
        ),
        education_pay=choices.pay_follows_degree,
        career_model=bool(choices.careers_follow_market) or choices.career_data is None,
        job_market="trend" if choices.job_market.startswith("Keeps") else "now",
        price_outlook="trend" if choices.costs_outlook.startswith("Each") else "flat",
        horizon_age=int(choices.horizon)
        if override and int(choices.horizon) != choices.horizon_default
        else None,
        retirement_age=int(choices.retirement_age)
        if override and int(choices.retirement_age) != choices.retirement_age_default
        else None,
        equity_share=None
        if choices.savings_mix == "Like typical households"
        else choices.equity_share,
        deposit_share=None
        if choices.savings_mix == "Like typical households"
        else float(choices.deposit_share),
        deposit_return=choices.deposit_return
        if override and abs(choices.deposit_return - choices.deposit_return_default) > 1e-9
        else None,
        wage_outlook="trend" if choices.wage_outlook != "Official projection" else "projection",
        home_outlook="trend" if choices.home_outlook == "Recent trend (10 yrs)" else "incomes",
        rate_outlook="market" if choices.rate_outlook == "Market outlook" else "history",
        spend_down=choices.spend_down,
        protect_savings=choices.protect_savings,
        consumption="budget" if choices.consumption == TYPICAL_BUDGET else "life_cycle",
        patience=float(choices.patience) if abs(choices.patience - PATIENCE) > 1e-9 else None,
        owning_value=choices.owning_value / 100
        if abs(choices.owning_value / 100 - OWNING_VALUE) > 1e-9
        else None,
        owning_value_children=choices.owning_value_children / 100
        if abs(choices.owning_value_children / 100 - OWNING_VALUE_CHILDREN) > 1e-9
        else None,
        single=bool(choices.single),
        down_payment_help=choices.down_payment_help / 100,
        family_gift=float(choices.family_gift) * ppp_factor,
        family_gift_age=int(choices.family_gift_age) or None,
        inheritance=float(choices.inheritance) * ppp_factor,
        inheritance_age=int(choices.inheritance_age)
        if override
        and int(choices.inheritance_age) != max(choices.inheritance_default, int(choices.age1))
        else None,
        university_share=float(choices.university_share),
        university_years=int(choices.university_years),
        child_wage_penalty=float(choices.child_wage_penalty),
        ltc_years=int(choices.care_years),
        ltc_cost=float(choices.care_cost)
        if override and abs(choices.care_cost - choices.care_cost_default) > 1e-9
        else None,
        marriage_age=int(choices.marriage_age) if choices.married else None,
        child_ages=(
            None if choices.child1_age == "none" else int(choices.child1_age),
            None if choices.child2_age == "none" else int(choices.child2_age),
        ),
        childcare_from=choices.childcare_from,
        childcare_to=choices.childcare_to,
        buy_house_age=buy_house_age(choices),
        home_buying="when_it_pays" if choices.tenure == BUY_WHEN_IT_PAYS else "planned_age",
        max_payment_to_income=None
        if choices.use_lending_rules
        else float(choices.max_payment_pct),
        cars=int(choices.cars) if override else None,
        unemployment_risk=choices.unemployment_risk,
        primary_parent=0 if choices.leave_taker == "Partner 1" else 1,
        leave_scale=choices.leave_scale,
        private_health=choices.private_health,
        church_tax=choices.church_tax,
        student_loan=float(choices.student_loan)
        if override and abs(choices.student_loan - choices.student_debt_typical) > 1e-9
        else 0.0,
        typical_student_debt=bool(choices.student_debt_typical)
        and abs(choices.student_loan - choices.student_debt_typical) < 1e-9,
        student_loan_rate=float(choices.student_loan_rate)
        if override and abs(choices.student_loan_rate - choices.student_loan_rate_default) > 1e-9
        else None,
        student_loan_years=int(choices.student_loan_years)
        if int(choices.student_loan_years) != 10
        else None,
        budget_elasticity=choices.spending_elasticity,
        budget_elasticity_high=choices.spending_elasticity_high,
        state=state if iso3 == "USA" else None,
        survey_correction=choices.survey_correction
        if abs(choices.survey_correction - choices.survey_correction_default) > 1e-9
        else None,
        child_penalty=choices.work_mode == "Country typical",
        child_dependent_to=int(choices.leave_home_age)
        if override and int(choices.leave_home_age) != max(choices.leave_home_default, 18)
        else None,
        budget_scale=choices.budget_scale,
        emergency_fund_months=choices.emergency_fund_months,
        job_loss=job_loss,
        return_nominal=choices.return_nominal
        if override and abs(choices.return_nominal - choices.return_default) > 1e-9
        else None,
        cash_return=choices.cash_return
        if override and abs(choices.cash_return - choices.cash_return_default) > 1e-9
        else None,
        inflation=choices.inflation
        if override and abs(choices.inflation - choices.inflation_default) > 1e-9
        else None,
        us_citizens=choices.us_citizens,
        us_employer=choices.us_employer,
        cohort_effects=choices.cohort_mode,
        starting_savings=(
            float(choices.savings_now)
            if abs(choices.savings_now - choices.savings_default) > 1e-9
            else None
        )
        if override
        else float(choices.savings_now)
        / choices.country_data.lcu_per_intl.value
        * place_data.lcu_per_intl.value,
        starting_retirement=(
            float(choices.retirement_now)
            if abs(choices.retirement_now - choices.retirement_default) > 1e-9
            else None
        )
        if override
        else float(choices.retirement_now)
        / choices.country_data.lcu_per_intl.value
        * place_data.lcu_per_intl.value,
        own_home=choices.own_home if override else False,
    )
    if override and choices.own_home:
        plan = replace(
            plan,
            home_value_now=float(choices.home_value_now)
            if abs(choices.home_value_now - choices.home_value_default) > 1e-9
            else None,
            mortgage_now=float(choices.mortgage_now)
            if abs(choices.mortgage_now - choices.mortgage_default) > 1e-9
            else None,
            mortgage_rate_now=float(choices.mortgage_rate_now)
            if abs(
                choices.mortgage_rate_now
                - round(choices.wealth_defaults["mortgage_rate_now"]["value"], 2)
            )
            > 1e-9
            else None,
            mortgage_years_left=int(choices.mortgage_years_left)
            if int(choices.mortgage_years_left)
            != int(choices.wealth_defaults["mortgage_years_left"]["value"])
            else None,
        )
    if override:
        # pass a value only when the user changed it, so provenance stays on defaults
        def changed_or_none(value, default, digits=0):
            return None if abs(value - round(default, digits)) < 1e-9 else value

        plan = replace(
            plan,
            wedding_cost=changed_or_none(
                choices.wedding_cost, choices.country_data.wedding_cost.value, -2
            ),
            home_price=changed_or_none(choices.home_price, choices.home_price_default, -3),
            down_payment_pct=changed_or_none(
                choices.down_payment_pct, choices.country_data.down_payment_pct.value, 1
            ),
            transfer_tax_pct=changed_or_none(
                choices.transfer_tax_pct, choices.country_data.transfer_tax_pct.value, 9
            ),
            mortgage_rate=changed_or_none(
                choices.mortgage_rate, choices.country_data.mortgage_rate.value, 2
            ),
            rent=changed_or_none(choices.rent, choices.country_data.rent.value),
            emergency_annual_cost=changed_or_none(
                choices.emergency_cost, choices.country_data.emergency_expense_size.value
            ),
            real_wage_growth=changed_or_none(
                choices.real_wage_growth, choices.real_wage_growth_default, 2
            ),
            owner_cost_pct=changed_or_none(choices.owner_cost_pct, choices.owner_cost_default, 2),
            home_real_appreciation=choices.home_real_growth
            if choices.home_outlook == "Custom"
            else None,
            mortgage_years=None
            if int(choices.mortgage_years) == choices.term_default
            else int(choices.mortgage_years),
        )
    return plan


def country_with_overrides(
    choices: SimpleNamespace, country_data: CountryData, main: bool = True
) -> CountryData:
    """The main place's data with the sidebar's childcare cost."""
    return (
        replace(
            country_data,
            childcare_per_child=country_data.childcare_per_child.with_value(
                choices.childcare_cost
            ),
        )
        if main and country_data.iso3 == choices.iso3
        else country_data
    )
