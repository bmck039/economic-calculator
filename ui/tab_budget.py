"""The monthly budget: what the household spends, by group, year by year."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.charts import GROUP_ORDER, PALETTE, add_event_markers, base_layout, group_of


def render(choices) -> None:
    country_data, display, result, money_note = (
        choices.country_data,
        choices.display,
        choices.result,
        choices.money_note,
    )
    spending_columns = [
        column
        for column in display.columns
        if column.startswith(("budget:", "oneoff:"))
        or column
        in (
            "rent",
            "mortgage_payment",
            "owner_costs",
            "children",
            "childcare",
            "emergencies",
            "cars",
            "public_transport",
            "health",
            "mortgage_insurance",
            "university",
            "long_term_care",
            "mortgage_interest_relief",
            "wealth_tax",
            "student_loan",
        )
    ]
    grouped = pd.DataFrame({"age": display["age1"]})
    for column in spending_columns:
        group = group_of(column)
        grouped[group] = grouped.get(group, 0) + display[column] / 12
    figure = go.Figure()
    for i, group in enumerate(GROUP_ORDER):
        if group in grouped and grouped[group].abs().sum() > 0:
            figure.add_bar(
                x=grouped["age"],
                y=grouped[group],
                name=group,
                marker_color=PALETTE[i],
                marker_line=dict(width=0.5, color="white"),
                hovertemplate=f"{group}: %{{y:,.0f}}<extra></extra>",
            )
    figure.add_scatter(
        x=display["age1"],
        y=display["net_income"] / 12,
        name="Net income",
        mode="lines",
        line=dict(color="#0b0b0b", width=2.5),
        hovertemplate="Net income: %{y:,.0f}<extra></extra>",
    )
    figure.add_scatter(
        x=display["age1"],
        y=display["saving"] / 12,
        name="Saving (income − spending)",
        mode="lines",
        line=dict(color=PALETTE[2], width=2, dash="dash"),
        hovertemplate="Saving: %{y:,.0f}<extra></extra>",
    )
    figure.update_layout(barmode="relative")
    add_event_markers(figure, result.events)
    st.plotly_chart(
        base_layout(figure, "Where the money goes each month", f"per month ({money_note})"),
        width="stretch",
    )
    st.caption(
        "Bars = spending by category (one-off costs like the wedding and house deposit "
        "show as a spike in their year, spread over 12 months). Sources: "
        + "; ".join(sorted({line.source for line in country_data.budget.values()}))[:400]
        + f". Rent: {country_data.rent.label}."
    )
    with st.expander("Baseline couple budget today (per month, local, before scaling)"):
        budget_table = pd.DataFrame(
            [
                {
                    "category": k,
                    "monthly": line.value,
                    "source": line.source,
                    "price year": line.year,
                    "estimated": line.estimated,
                    "method": line.note,
                }
                for k, line in sorted(country_data.budget.items(), key=lambda item: -item[1].value)
            ]
        )
        st.dataframe(
            budget_table,
            width="stretch",
            hide_index=True,
            column_config={"monthly": st.column_config.NumberColumn(format="%.0f")},
        )
