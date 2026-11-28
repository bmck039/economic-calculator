"""Taxes: local income tax, social security and US tax for citizens abroad."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.charts import PALETTE, base_layout
from ui.common import flag


def render(choices) -> None:
    (
        currency_label,
        country_data,
        display,
        store,
        iso3,
        money_note,
        result,
        us_params,
        us_citizens,
    ) = (
        choices.currency_label,
        choices.country_data,
        choices.display,
        choices.store,
        choices.iso3,
        choices.money_note,
        choices.result,
        choices.us_params,
        choices.us_citizens,
    )
    figure = go.Figure()
    for i, (column, name) in enumerate(
        (
            ("income_tax_local", "Local income tax"),
            ("ssc_local", "Employee social security"),
            ("us_tax", "Residual US federal tax"),
        )
    ):
        figure.add_bar(
            x=display["age1"],
            y=display[column] / 12,
            name=name,
            marker_color=PALETTE[i],
            hovertemplate=name + ": %{y:,.0f}<extra></extra>",
        )
    figure.add_scatter(
        x=display["age1"],
        y=-display["child_benefits"] / 12,
        name="Child benefits (−)",
        mode="lines",
        line=dict(color=PALETTE[5], width=2),
        hovertemplate="Child benefits: %{y:,.0f}<extra></extra>",
    )
    figure.update_layout(barmode="relative")
    st.plotly_chart(
        base_layout(figure, "Taxes per month", f"per month ({money_note})"), width="stretch"
    )
    st.caption(
        f"Local tax curve: {country_data.tax_source.label}{flag(country_data.tax_source)} — "
        "average income-tax "
        "and employee social-security rates at multiples of the national average "
        f"wage ({country_data.average_wage.value:,.0f} {country_data.currency}/yr); income "
        "splitting for "
        "married couples in DE/LU/PT/PL, quotient familial in FR, youth exemptions "
        "(PL, HU, HR, PT, GR); compulsory occupational pension contributions (CH, NL, "
        "DK, IS, LI). US residents: federal + state + local tax and FICA computed "
        "directly. US citizens abroad: 2026 IRS brackets indexed by inflation; FEIE "
        f"${us_params.feie:,.0f}/person + housing exclusion vs FTC, cheaper route each year."
    )
    if us_citizens and iso3 != "USA":
        methods = result.years["us_method"].replace("", pd.NA).dropna()
        st.write(
            f"**US route chosen:** {methods.mode().iloc[0] if not methods.empty else 'n/a'}. "
            f"Lifetime residual US tax: {display['us_tax'].sum():,.0f} {currency_label}."
        )
    if not store.expat.empty:
        expat = store.expat[(store.expat["iso3"] == iso3) & (store.expat["measure"] == "AV_TW")]
        if not expat.empty:
            st.dataframe(
                expat[
                    ["household_type", "year", "local_value", "usa_value", "local_minus_usa"]
                ].rename(columns={"local_value": "tax wedge %", "usa_value": "USA %"}),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "OECD Taxing Wages tax wedge (income tax + employee & employer SSC as % "
                "of labour cost) for model households vs the US."
            )
