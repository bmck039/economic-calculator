"""Savings: net worth and its parts, emergency fund, money that ran short."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from ui.charts import PALETTE, add_event_markers, base_layout


def render(choices) -> None:
    display, emergency_fund_months, money_note, result = (
        choices.display,
        choices.emergency_fund_months,
        choices.money_note,
        choices.result,
    )
    figure = go.Figure()
    figure.add_bar(
        x=display["age1"],
        y=display["cash"],
        name="Bank (emergency fund + deposits)",
        marker_color=PALETTE[3],
        hovertemplate="Bank: %{y:,.0f}<extra></extra>",
    )
    figure.add_bar(
        x=display["age1"],
        y=display["invest"],
        name="Investments",
        marker_color=PALETTE[0],
        hovertemplate="Investments: %{y:,.0f}<extra></extra>",
    )
    if display["home_equity"].abs().sum() > 0:
        figure.add_bar(
            x=display["age1"],
            y=display["home_equity"],
            name="Home equity",
            marker_color=PALETTE[1],
            hovertemplate="Home equity: %{y:,.0f}<extra></extra>",
        )
    if (
        display.get("retirement_account") is not None
        and display["retirement_account"].abs().sum() > 0
    ):
        figure.add_bar(
            x=display["age1"],
            y=display["retirement_account"],
            name="Employer pension account",
            marker_color=PALETTE[2],
            hovertemplate="Employer pension: %{y:,.0f}<extra></extra>",
        )
    figure.update_layout(barmode="relative")
    figure.add_scatter(
        x=display["age1"],
        y=display["net_worth"],
        name="Net worth",
        mode="lines",
        line=dict(color="#0b0b0b", width=2.5),
        hovertemplate="Net worth: %{y:,.0f}<extra></extra>",
    )
    add_event_markers(figure, result.events)
    st.plotly_chart(
        base_layout(figure, "Cumulative savings and net worth", money_note), width="stretch"
    )
    st.caption(
        f"Emergency fund ({emergency_fund_months:g} months of spending) is kept in cash at "
        f"{result.inputs['cash_return']['value']:g}%; of the rest "
        f"{result.inputs['deposit_share']['value']:.0f}% stays in bank deposits at "
        f"{result.inputs['deposit_return']['value']:g}% and the remainder is invested "
        f"({result.inputs['equity_share']['value']:.0f}% in shares) at "
        f"{result.inputs['return_nominal']['value']:g}% nominal, rebalanced yearly. "
        "Home equity = home value − "
        "mortgage. Pension pots become spendable at retirement. "
        "Employer pension contributions (UK auto-enrolment is in the state pension "
        "figure instead; US 401(k), Canada) build a retirement account that can't be "
        "used for a deposit."
    )
    if (display.get("spending_squeeze") is not None) and (display["spending_squeeze"] > 0).any():
        squeezed = display[display["spending_squeeze"] > 0]
        squeeze_figure = go.Figure()
        squeeze_figure.add_bar(
            x=squeezed["age1"],
            y=squeezed["spending_squeeze"] / 12,
            marker_color=PALETTE[7],
            name="Spending cut",
            hovertemplate="Cut: %{y:,.0f}/mo<extra></extra>",
        )
        layout = base_layout(
            squeeze_figure, "Money ran short: discretionary spending cut (per month)", money_note
        )
        layout.update_layout(height=280, showlegend=False)
        st.plotly_chart(layout, width="stretch")
        st.caption(
            "When income doesn't cover the survey-typical budget and savings are gone, "
            "the household cuts recreation, eating out, clothes and furnishings (and "
            "some of the children's spending), up to half of them, before borrowing - "
            "what people mean by 'making ends meet with difficulty'."
        )
