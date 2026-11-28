"""Income: each partner's pay, taxes and benefits over life."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from ui.charts import PALETTE, add_event_markers, base_layout
from ui.common import flag


def render(choices) -> None:
    country_data, display, store, iso3, money_note, result, real_wage_growth = (
        choices.country_data,
        choices.display,
        choices.store,
        choices.iso3,
        choices.money_note,
        choices.result,
        choices.real_wage_growth,
    )
    figure = go.Figure()
    for column, name, color, dash in (
        ("gross1", "P1 gross", PALETTE[0], "dot"),
        ("net1", "P1 net", PALETTE[0], "solid"),
        ("gross2", "P2 gross", PALETTE[1], "dot"),
        ("net2", "P2 net", PALETTE[1], "solid"),
    ):
        figure.add_scatter(
            x=display["age1"],
            y=display[column] / 12,
            name=name,
            mode="lines",
            line=dict(color=color, width=2, dash=dash),
            hovertemplate=name + ": %{y:,.0f}<extra></extra>",
        )
    if display["pension_income"].abs().sum() > 0:
        figure.add_scatter(
            x=display["age1"],
            y=display["pension_income"] / 12,
            name="Pensions (net)",
            mode="lines",
            line=dict(color=PALETTE[2], width=2.5),
            hovertemplate="Pensions: %{y:,.0f}<extra></extra>",
        )
    figure.add_scatter(
        x=display["age1"],
        y=display["gross"] / 12,
        name="Household gross",
        mode="lines",
        line=dict(color="#0b0b0b", width=2, dash="dot"),
        hovertemplate="Household gross: %{y:,.0f}<extra></extra>",
    )
    figure.add_scatter(
        x=display["age1"],
        y=display["net_income"] / 12,
        name="Household net",
        mode="lines",
        line=dict(color="#0b0b0b", width=2.5),
        hovertemplate="Household net: %{y:,.0f}<extra></extra>",
    )
    add_event_markers(figure, result.events)
    st.plotly_chart(
        base_layout(
            figure,
            "Income over the career: gross (dotted) vs net (solid)",
            f"per month ({money_note})",
        ),
        width="stretch",
    )
    st.caption(
        f"Earnings: {country_data.earnings_source.label}{flag(country_data.earnings_source)}. "
        "Career path = "
        "cross-sectional age-earnings profile at the chosen percentile × career-growth "
        f"exponent, plus {real_wage_growth:.2f}%/yr economy-wide real wage growth. Household net "
        "includes child benefits and any US tax. Person net = gross − own local taxes."
    )
    if not store.mobility.empty:
        mobility = store.mobility[
            (store.mobility["iso3"] == iso3)
            & (store.mobility["metric"] == "pseudo_cohort_real_growth_8y")
        ]
        if not mobility.empty:
            latest = mobility.sort_values("year").iloc[-1]
            st.info(
                f"Reality check — {latest['detail']}: real pay grew ×{latest['value']:.2f} "
                f"({latest['note'].split(';')[-1].strip()}). Source: {latest['source']}."
            )
