"""One row per country with the headline numbers."""

from __future__ import annotations

import pandas as pd

from econdata.config import COUNTRIES, LOCAL_CURRENCY
from econdata.derive.budget import HOUSING_TENURE_CATS


# ---------- Country snapshot -----------------------------------------------
def derive_snapshot(long, context, budget, life, earnings_ppp) -> pd.DataFrame:
    rows = []
    for iso3, (_, _, name, region) in COUNTRIES.items():
        row = {
            "iso3": iso3,
            "country": name,
            "region": region,
            "currency": LOCAL_CURRENCY.get(iso3, "EUR"),
        }

        def last(measure, statistic, **filters):
            rows = context.measure_for(measure, iso3)  # pre-indexed: no full-table scan per call
            rows = rows[rows["statistic"] == statistic]
            for k, value in filters.items():
                rows = rows[
                    rows[k].astype(str).str.contains(value, case=False, regex=True, na=False)
                ]
            if rows.empty:
                return None, None
            rows = rows.sort_values(["year", "period"]).iloc[-1]
            return rows["value"], rows["period"]

        if not earnings_ppp.empty:
            earnings = earnings_ppp[
                (earnings_ppp["iso3"] == iso3) & (earnings_ppp["statistic"] == "median")
            ]
            for stage in ("early", "mid"):
                stage_rows = earnings[earnings["career_stage"] == stage].sort_values("year")
                if not stage_rows.empty:
                    stage_rows = stage_rows[stage_rows["year"] == stage_rows["year"].max()]
                    row[f"median_ft_earnings_{stage}_intl$"] = stage_rows[
                        "annual_intl_dollars"
                    ].median()
                    row[f"median_ft_earnings_{stage}_year"] = int(stage_rows["year"].iloc[0])
                    row[f"median_ft_earnings_{stage}_estimated"] = bool(
                        stage_rows["estimated"].any()
                    )
        value, period = last(
            "household_income",
            "median",
            unit="^NAC",
            household_type="two adults younger|^two adults$",
        )
        if value is not None:
            row["silc_median_equivalised_2adults"], row["silc_year"] = value, period
            row["silc_couple_household_net_x1.5"] = value * 1.5
        value, period = last("unemployment_rate", "rate", age_band="15-24|15T24")
        row["youth_unemployment_rate"], row["youth_unemployment_year"] = value, period
        value, period = last("job_vacancy_rate", "rate")
        row["job_vacancy_rate"], row["job_vacancy_period"] = value, period
        value, period = last("saving_rate_net", "rate")
        row["household_net_saving_rate"], row["saving_year"] = value, period
        value, period = last("uncertainty", "wui_smoothed")
        row["wui_smoothed"] = value
        value, period = last("uncertainty", "political_stability")
        row["wgi_political_stability"] = value
        if not budget.empty:
            budget_rows = budget[budget["iso3"] == iso3]
            if not budget_rows.empty:
                row["couple_budget_monthly_local_excl_housing"] = budget_rows[
                    ~budget_rows["category"].isin(HOUSING_TENURE_CATS)
                ]["monthly_local"].sum()
                row["couple_budget_source"] = budget_rows["source"].iloc[0]
        if not life.empty:
            life_rows = life[life["iso3"] == iso3]
            for item in (
                "home_price",
                "down_payment_amount",
                "mortgage_rate",
                "mortgage_payment_25y",
                "tenant_total_housing_cost",
                "median_gross_rent",
                "average_private_rent",
                "median_of_centres_avg_rent_2br",
                "share_cannot_cover_unexpected_expense",
                "unexpected_expense_size",
            ):
                stage_rows = life_rows[life_rows["item"] == item]
                if not stage_rows.empty:
                    row[item] = stage_rows["value"].iloc[0]
        ppp, _ = context.world_bank_value("ppp_private_consumption", iso3, context.latest_year)
        row["ppp_lcu_per_intl$"] = ppp
        rows.append(row)
    return pd.DataFrame(rows)
