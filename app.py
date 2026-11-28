"""Economic Calculator and Planner - Streamlit UI.

    .venv/bin/streamlit run app.py

All modelling lives in econsim/ (engine, tax, data); the page is drawn by ui/: the sidebar
collects the inputs, ui.plan turns them into a Plan, and each tab draws from the result.
Every default shows its source, year and estimate flag; the 'Sources' tab lists every
number used.
"""

from __future__ import annotations

from functools import partial

import streamlit as st

from econsim.data import DataStore
from econsim.engine import simulate, to_display
from ui import (
    header,
    settings,
    sidebar,
    tab_budget,
    tab_compare,
    tab_context,
    tab_income,
    tab_savings,
    tab_sources,
    tab_taxes,
)
from ui.plan import build_plan, country_with_overrides

st.set_page_config(page_title="Life Abroad Planner", layout="wide", page_icon="🌍")


@st.cache_resource
def load_store() -> DataStore:
    return DataStore()


store = load_store()
countries = store.countries()
if not countries:
    st.error("No data found in econ_data/. Run `python build_econ_dataset.py` first.")
    st.stop()

choices = sidebar.render(store, countries)
# what the header and the tabs draw from (ui/tab_*.py): the choices and the result
choices.us_params = store.us_params()
choices.build_plan = partial(build_plan, choices)
choices.country_with_overrides = partial(country_with_overrides, choices)
choices.plan = choices.build_plan(choices.iso3, True)
country_for_run = choices.country_with_overrides(choices.country_data)
choices.result = simulate(choices.plan, country_for_run, choices.us_params)
choices.display = to_display(
    choices.result, country_for_run, choices.real_terms, choices.currency, choices.deflator
)
choices.currency_label = {"local": choices.country_data.currency, "USD": "USD", "intl$": "intl $"}[
    choices.currency
]
choices.money_note = (
    "today's money" if choices.real_terms else "nominal"
) + f", {choices.currency_label}"

header.render(choices)
TAB_MODULES = {
    "💶 Monthly budget": tab_budget,
    "📈 Savings": tab_savings,
    "💼 Income": tab_income,
    "🧾 Taxes": tab_taxes,
    "🌐 Compare": tab_compare,
    "🧭 Context": tab_context,
    "📚 Sources": tab_sources,
}
for tab_panel, module in zip(st.tabs(list(TAB_MODULES)), TAB_MODULES.values()):
    with tab_panel:
        module.render(choices)

settings.finish(choices.share_box)
