"""The page's title, warnings and headline numbers."""

from __future__ import annotations

from types import SimpleNamespace

import streamlit as st


def render(choices: SimpleNamespace) -> None:
    result, display, money_note = choices.result, choices.display, choices.money_note
    st.title(f"🌍 A life in {choices.country_data.name}")
    st.caption(
        f"Couple aged {choices.age1} & {choices.age2}, "
        f"{choices.percentile_labels[choices.percentile1]} / "
        f"{choices.percentile_labels[choices.percentile2]} earners · "
        f"{money_note}"
        " · hover any number's ⓘ for source · ⚠️ = estimate"
    )
    for n in choices.country_data.notes:
        st.warning(n)
    for warning in result.warnings:
        st.warning(warning)

    first_year = display.iloc[0]
    last = display.iloc[-1]
    metric_columns = st.columns(5)
    metric_columns[0].metric(
        "Household net income now",
        f"{first_year['net_income'] / 12:,.0f}/mo",
        help="After local income tax, social security and any US tax.",
    )
    metric_columns[1].metric("Spending now", f"{first_year['expenses_recurring'] / 12:,.0f}/mo")
    metric_columns[2].metric(
        "Saving now",
        f"{first_year['saving'] / 12:,.0f}/mo",
        f"{first_year['saving_rate'] * 100:.0f}% of net",
    )
    if result.summary.get("own_inflation") is not None:
        household_costs = result.inputs.get("household_costs_5y")
        st.caption(
            f"Your own inflation over the next {result.summary['own_inflation_years']} years: "
            f"{result.summary['own_inflation']:.2f}%/yr (your rent or mortgage and each budget "
            "line "
            f"at its own price trend) vs {result.summary['cpi_inflation']:.2f}%/yr consumer "
            "prices."
            + (
                f" Over the last 5 years what US households pay for housing and everything else "
                f"rose {household_costs['value']:.1f}%/yr - see the inputs table."
                if household_costs
                else ""
            )
        )
    currency_rate = {
        "local": 1.0,
        "USD": choices.country_data.lcu_per_usd.value,
        "intl$": choices.country_data.lcu_per_intl.value,
    }[choices.currency]
    summary = result.summary
    retirement_age = summary.get("retirement_age", choices.retirement_age)
    retirement_row = display[display["age1"] == retirement_age]
    net_worth_at_retirement = (
        retirement_row["net_worth"].iloc[0] if not retirement_row.empty else last["net_worth"]
    )
    pension_per_month = (
        (summary.get("pension_income_real", 0.0) / currency_rate / 12)
        if choices.real_terms
        else None
    )
    metric_columns[3].metric(
        f"Net worth at retirement ({retirement_age})",
        f"{net_worth_at_retirement:,.0f}",
        (
            f"pension {pension_per_month:,.0f}/mo"
            + (
                f" ({summary['pension_vs_last_net']:.0%} of last pay)"
                if summary.get("pension_vs_last_net")
                else ""
            )
        )
        if pension_per_month
        else None,
        delta_color="off",
        delta_arrow="off",
        help="Liquid savings + home equity + pension pots. Pension: both partners' "
        "career-average pay relative to the average wage x the OECD net "
        "replacement rate at that pay level (mandatory schemes, full career, "
        f"legislated rules; {summary.get('pension_nrr', 0):.0f}% at the average wage), "
        "today's money."
        + (
            f" Savings run out at {summary['savings_run_out_age']}."
            if summary.get("savings_run_out_age")
            else f" At {int(last['age1'])}: {last['net_worth']:,.0f}."
        ),
    )
    metric_columns[4].metric(
        "Avg tax rate now",
        f"{first_year['local_tax_rate'] * 100:.0f}%",
        f"US residual {first_year['us_tax'] / 12:,.0f}/mo"
        if choices.us_citizens and choices.iso3 != "USA"
        else None,
        delta_color="off",
        delta_arrow="off",
    )
