"""Compare: the same plan in other countries and US states."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from econsim.engine import simulate, to_display
from ui.charts import PALETTE, base_layout


def render(choices) -> None:
    (
        places,
        build_plan,
        country_data,
        compare_names,
        country_with_overrides,
        currency,
        store,
        here,
        real_terms,
        us_params,
    ) = (
        choices.places,
        choices.build_plan,
        choices.country_data,
        choices.compare_names,
        choices.country_with_overrides,
        choices.currency,
        choices.store,
        choices.here,
        choices.real_terms,
        choices.us_params,
    )
    selected = [(country_data.name, here)] + [(n, places[n]) for n in compare_names]
    rows, curves = [], []
    for name_place, (place_iso3, place_state) in selected:
        is_main = (place_iso3, place_state) == here
        place_data = store.country(place_iso3, place_state)
        plan = build_plan(place_iso3, is_main, place_state)
        result_place = simulate(plan, country_with_overrides(place_data, is_main), us_params)
        place_display = to_display(
            result_place, place_data, real_terms, "intl$" if currency == "local" else currency
        )
        place_display["country"] = name_place
        place_display.attrs["buys"] = [
            e["age"] for e in result_place.events if e["event"] == "House purchase"
        ]
        curves.append(place_display)
        first_year = place_display.iloc[0]
        rows.append(
            {
                "country": name_place,
                "net income /mo": first_year["net_income"] / 12,
                "spending /mo": first_year["expenses_recurring"] / 12,
                "saving /mo": first_year["saving"] / 12,
                "saving rate": first_year["saving_rate"],
                "avg tax rate": first_year["local_tax_rate"],
                "retires at": result_place.summary.get("retirement_age"),
                "net worth at retirement": float(
                    place_display.loc[
                        place_display["age1"] == result_place.summary.get("retirement_age"),
                        "net_worth",
                    ].iloc[0]
                )
                if (place_display["age1"] == result_place.summary.get("retirement_age")).any()
                else float("nan"),
                f"net worth at end ({int(place_display['age1'].iloc[-1])})": place_display[
                    "net_worth"
                ].iloc[-1],
                "US residual (lifetime)": place_display["us_tax"].sum(),
                # text, so a column of ages and "—" stays one type (Arrow)
                "house bought at": next(
                    (str(e["age"]) for e in result_place.events if e["event"] == "House purchase"),
                    "—",
                ),
                "warnings": len(result_place.warnings),
            }
        )
    compare_currency = "intl $ (PPP)" if currency in ("local", "intl$") else "USD"
    st.caption(
        f"Same life plan in each country, using each country's own data defaults for "
        f"wages, prices, taxes and housing (your sidebar overrides apply to {country_data.name} "
        f"only). Shown in {compare_currency}{', real' if real_terms else ', nominal'} so "
        "countries are "
        "comparable."
    )

    def compare_chart(column, title, ytitle, scale=1.0, mask=None, houses=True):
        """One line per place; 🏠 marks the year each place's household buys its home."""
        figure = go.Figure()
        for i, curve in enumerate(curves):
            curve_name = curve["country"].iloc[0]
            y = curve[column] * scale
            if mask is not None:
                y = y.where(mask(curve))
            figure.add_scatter(
                x=curve["age1"],
                y=y,
                name=curve_name,
                mode="lines",
                legendgroup=curve_name,
                line=dict(color=PALETTE[i % len(PALETTE)], width=2.5),
                hovertemplate=curve_name + ": %{y:,.0f}<extra></extra>",
            )
            at = (
                curve[curve["age1"].isin(curve.attrs.get("buys", []))]
                if houses
                else curve.iloc[:0]
            )
            if len(at):
                figure.add_scatter(
                    x=at["age1"],
                    y=at[column] * scale,
                    mode="markers+text",
                    text=["🏠"] * len(at),
                    textposition="top center",
                    textfont=dict(size=16),
                    legendgroup=curve_name,
                    showlegend=False,
                    marker=dict(
                        color=PALETTE[i % len(PALETTE)],
                        size=10,
                        symbol="diamond",
                        line=dict(color="white", width=1.5),
                    ),
                    hovertemplate=curve_name + " buys a home at %{x}<extra></extra>",
                )
        return base_layout(figure, title, ytitle)

    st.plotly_chart(
        compare_chart("net_worth", "Net worth over life", compare_currency), width="stretch"
    )
    st.caption("🏠 = the year each household buys its home (none if it keeps renting).")
    st.plotly_chart(
        compare_chart("saving", "Monthly saving", f"per month ({compare_currency})", 1 / 12),
        width="stretch",
    )
    left, right = st.columns(2)
    left.plotly_chart(
        compare_chart(
            "gross",
            "Wages over time (household, before tax)",
            f"per month ({compare_currency}{', real' if real_terms else ''})",
            1 / 12,
            mask=lambda curve: curve["gross"] > 0,
        ),
        width="stretch",
    )
    right.plotly_chart(
        compare_chart(
            "price_factor",
            "Consumer prices over time",
            f"index, {int(curves[0]['year'].iloc[0])} = 100",
            100,
            houses=False,
        ),
        width="stretch",
    )
    st.caption(
        "Wages: both partners' pay before tax, in years someone works"
        f"{' - after inflation, so they show buying power' if real_terms else ''}. "
        "Prices: each place's consumer price index as the model projects it (your "
        "inflation setting applies to the main place), always nominal."
    )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format="%.0f")
            for k in (
                "net income /mo",
                "spending /mo",
                "saving /mo",
                "net worth at retirement",
                "US residual (lifetime)",
            )
        }
        | {
            k: st.column_config.NumberColumn(format="percent")
            for k in ("saving rate", "avg tax rate")
        },
    )
