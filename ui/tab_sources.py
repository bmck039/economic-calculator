"""Sources: every number the plan used, with where it comes from."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from econsim import params


def render(choices) -> None:
    childcare_cost, country_data, display, iso3, percentile1, percentile2, plan, result = (
        choices.childcare_cost,
        choices.country_data,
        choices.display,
        choices.iso3,
        choices.percentile1,
        choices.percentile2,
        choices.plan,
        choices.result,
    )
    rows = []

    def add(item, sourced, used=None):
        rows.append(
            {
                "input": item,
                "value used": used if used is not None else sourced.value,
                "unit": sourced.unit,
                "source": sourced.source,
                "year": str(sourced.year or ""),
                "estimated": sourced.estimated,
                "quality": sourced.quality,
                "note": sourced.note,
            }
        )

    for k, value in result.inputs.items():
        rows.append(
            {
                "input": k,
                "value used": value["value"],
                "unit": value.get("unit", ""),
                "source": value["source"],
                "year": str(value.get("year") or ""),
                "estimated": value.get("estimated", False),
                "quality": value.get("quality", ""),
                "note": value.get("note", ""),
            }
        )
    add("earnings profile", country_data.earnings_source, f"{percentile1} / {percentile2}")
    add("tax curve", country_data.tax_source)
    add("average wage (tax curve)", country_data.average_wage)
    add("child benefit per child /yr", country_data.child_benefit_per_child)
    add("childcare per child /yr", country_data.childcare_per_child, childcare_cost)
    add("down payment (data default)", country_data.down_payment_pct)
    add("mortgage rate (data default)", country_data.mortgage_rate)
    add(
        "rent factor with 1 / 2 children",
        country_data.rent_factor_source,
        " / ".join(f"{x:.2f}" for x in country_data.rent_factor_per_child),
    )
    if country_data.rent_elasticity is not None:
        add("new-lease rent vs income (elasticity)", country_data.rent_elasticity)
        add(
            "renters' moves vs the US",
            country_data.rent_elasticity.with_value(country_data.renter_moves),
        )
    if country_data.tenure_discount_source is not None:
        add("sitting tenant's rent vs the rent index (/yr)", country_data.tenure_discount_source)
    add("unemployment rate", country_data.unemployment_rate)
    add("exchange rate", country_data.lcu_per_usd)
    add("PPP", country_data.lcu_per_intl)
    for months, rate in sorted(country_data.nrr.items()):
        add(f"net replacement rate {months} months", rate)
    for k, value in country_data.budget.items():
        add(f"budget: {k} /mo", value)
    sources_table = pd.DataFrame(rows)
    sources_table["value used"] = sources_table["value used"].map(
        lambda value: (
            f"{value:,.2f}" if isinstance(value, float) else ("" if value is None else str(value))
        )
    )
    st.dataframe(sources_table, hide_index=True, width="stretch", height=600)
    st.caption(
        "Quality: A = official statistics, B = industry survey / model, C = rough or "
        "derived. ESTIMATE = not directly observed (nowcast, interpolation, proxy, "
        "assumption). Money values are in the source's price year and are rolled to "
        f"{plan.start_year} with actual CPI, then the inflation assumption. Curated "
        "rules and market levels (rents, home prices, lending rules, health, cars, "
        "leave, pensions, US states) live in econsim/params/*.csv with their sources."
    )
    household_rows = [
        {
            "parameter": k,
            "value": value if isinstance(value, str) else f"{value:,.6g}",
            "source": params.household_sources().get(k, ("", ""))[0],
            "quality": params.household_sources().get(k, ("", ""))[1],
        }
        for k, value in (country_data.household_rules or {}).items()
        if value == value
    ]
    if household_rows:
        st.markdown("**Household rules for this country** (econsim/params/household.csv)")
        st.dataframe(pd.DataFrame(household_rows), hide_index=True, width="stretch")
    st.download_button(
        "Download simulation (CSV)",
        display.to_csv(index=False),
        f"life_plan_{iso3}.csv",
        "text/csv",
    )
