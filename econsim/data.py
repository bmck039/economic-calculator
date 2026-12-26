"""Build CountryData (with provenance) from the pipeline's derived CSVs.

Only the compact derived tables are read (never econ_long.csv), so the UI starts
in a second or two.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd

from . import params
from .assumptions import RENT_CHILD_FACTOR, RENT_HOME_SQUARE_METRES
from .career import CareerData, from_country
from .cohort import CohortData, fit_all
from .model import CountryData, Sourced, TaxPoint
from .tax import USParams, parse_brackets

DATA_FOLDER = Path(__file__).resolve().parent.parent / "econ_data"

# budget categories that are tenure-specific (handled by the rent/own switch) or
# totals - excluded from the baseline couple budget
TENURE = {
    "rent_actual",
    "rent_imputed_owners",
    "owner_costs_mortgage_tax_maint",
    "other_items_incl_mortgage_interest",
    "housing_net_fuel_power",
    "TOTAL",
}
UTILITY_CATS = {"energy_home", "water_refuse"}
COUNTRY_NAMES: dict[str, str] = {}


def _is_missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


class DataStore:
    def __init__(self, data_folder: Path | str = DATA_FOLDER):
        self.folder = Path(data_folder)

        def read_table(name: str) -> pd.DataFrame:
            path = self.folder / f"{name}.csv"
            return pd.read_csv(path) if path.exists() else pd.DataFrame()

        self.budget = read_table("couple_budget")
        self.life_events = read_table("life_events")
        self.earnings_profiles = read_table("earnings_profile")
        self.tax_curves = read_table("tax_curve")
        self.exchange_rates = read_table("fx_ppp")
        self.context_series = read_table("context_series")
        self.reference_values = read_table("reference_values")
        self.real_wage_history = read_table("real_wage_history")
        self.mobility = read_table("mobility_summary")
        self.expat = read_table("expat_tax")
        self.snapshot = read_table("country_snapshot")
        self.labour = read_table("labour_market")
        self.pay_by_education = read_table("education_pay")
        self.family = (
            pd.read_csv(self.folder / "family.csv", dtype={"n_children": str})
            if (self.folder / "family.csv").exists()
            else pd.DataFrame()
        )
        self.coverage = read_table("budget_coverage")
        self.pensions = read_table("pensions")
        self.market = read_table("market_index")
        self.states_api = read_table("us_states")
        self.mortgage_long_run = read_table("mortgage_longrun")
        self.rates = read_table("rates")
        self.university = read_table("university")
        self.portfolio = read_table("portfolio")
        self.us_career = read_table("us_career")
        self.price_outlook = read_table("price_outlook")
        self.cohort = read_table("cohort")
        self.part_time = read_table("part_time")
        self.start_wealth = read_table("start_wealth")
        self._cohort_fits: dict = {}
        if not self.snapshot.empty:
            COUNTRY_NAMES.update(dict(zip(self.snapshot["iso3"], self.snapshot["country"])))

    # ------------------------------------------------------------ helpers
    def countries(self) -> list[tuple[str, str]]:
        """Countries with at least earnings + tax data, sorted by name."""
        ok = (
            set(self.earnings_profiles["iso3"]) & set(self.tax_curves["iso3"])
            if not self.earnings_profiles.empty
            else set()
        )
        return sorted(
            ((iso3, COUNTRY_NAMES.get(iso3, iso3)) for iso3 in ok), key=lambda pair: pair[1]
        )

    def reference(self, iso3: str, item: str):
        rows = self.reference_values[
            (self.reference_values["iso3"] == iso3) & (self.reference_values["item"] == item)
        ]
        return None if rows.empty else rows.iloc[0]

    def life_item(self, iso3: str, item: str, contains: bool = False) -> Sourced | None:
        rows = self.life_events[self.life_events["iso3"] == iso3]
        rows = (
            rows[rows["item"].astype(str).str.contains(item, regex=False)]
            if contains
            else rows[rows["item"] == item]
        )
        if rows.empty:
            return None
        row = rows.iloc[0]
        quality = str(row.get("quality", "") or "")
        described = str(row.get("source", "")) + " " + str(row.get("method", ""))
        estimated = (
            quality == "C" or "ESTIMATE" in described or described.lower().startswith("assumption")
        )
        return Sourced(
            float(row["value"]),
            str(row["unit"]),
            str(row["source"]),
            None if _is_missing(row["year"]) else str(row["year"])[:7],
            estimated,
            quality,
            str(row.get("method", "") or ""),
        )

    def fx_latest(self, iso3: str, column: str):
        rows = self.exchange_rates[
            (self.exchange_rates["iso3"] == iso3) & self.exchange_rates[column].notna()
        ].sort_values("year")
        if rows.empty:
            return None, None
        return float(rows[column].iloc[-1]), int(rows["year"].iloc[-1])

    def context(self, iso3: str, indicator: str) -> pd.DataFrame:
        if self.context_series.empty:
            return self.context_series
        return self.context_series[
            (self.context_series["iso3"] == iso3) & (self.context_series["indicator"] == indicator)
        ].sort_values("year")

    # ------------------------------------------------------------ US params
    def us_params(self) -> USParams:
        def value(item, default):
            row = self.reference("USA", item)
            return (
                float(row["value"])
                if row is not None and not _is_missing(row["value"])
                else default
            )

        def brackets(item, default):
            row = self.reference("USA", item)
            return parse_brackets(row["note"]) if row is not None else parse_brackets(default)

        feie = value("feie_max_exclusion", 132900)
        return USParams(
            brackets_mfj=brackets(
                "brackets_mfj", "10:0;12:24800;22:100800;24:211400;32:403550;35:512450;37:768700"
            ),
            brackets_single=brackets(
                "brackets_single", "10:0;12:12400;22:50400;24:105700;32:201775;35:256225;37:640600"
            ),
            standard_deduction_mfj=value("std_deduction_mfj", 32200),
            standard_deduction_single=value("std_deduction_single", 16100),
            ctc=value("child_tax_credit", 2200),
            ctc_refundable=value("child_tax_credit_refundable", 1700),
            feie=feie,
            housing_base=value("foreign_housing_base_amount", 0.16 * feie),
            housing_limit=value("foreign_housing_limit_default", 0.30 * feie),
            fica_rate=value("fica_employee_rate", 7.65) / 100,
            social_security_wage_base=value("ss_wage_base", 184500),
        )

    # ------------------------------------------------------------ country
    @lru_cache(maxsize=128)
    def country(self, iso3: str, state: str | None = None) -> CountryData:
        country_data = self._country(iso3)
        country_data = self._apply_params(country_data)
        if iso3 == "USA" and state:
            country_data = self._apply_state(country_data, state)
        return country_data

    # ------------------------------------------------------------ curated parameters
    def _cpi(self, iso3: str) -> dict[int, float]:
        rows = self.exchange_rates[
            (self.exchange_rates["iso3"] == iso3) & self.exchange_rates["cpi_index"].notna()
        ]
        return {int(y): float(index) for y, index in zip(rows["year"], rows["cpi_index"])}

    def _survey_income(self, iso3: str, country_data: CountryData) -> Sourced | None:
        """Net income of the households behind the survey budget, in the budget's price
        year (local currency/year): the budget is scaled to the simulated couple's income
        relative to this (spending rises less than one-for-one with income)."""
        fixed = {  # (value, year, source, quality)
            "USA": (
                104117,
                2023,
                "BLS CE 2023: income after taxes, married couple only (CXUINCAFTTXLB0603M)",
                "A",
            ),
            "CAN": (
                110000,
                2023,
                "ESTIMATE: Canadian Income Survey after-tax income of "
                "couples without children (mean, ~1.15x the median)",
                "C",
            ),
            "GBR": (
                52000,
                2024,
                "ESTIMATE: ONS Family Spending / HBAI mean disposable income "
                "of non-retired two-adult households",
                "C",
            ),
        }
        proxy = {"CHE": "AUT", "LIE": "AUT", "ISL": "NOR"}
        budget = self.budget[self.budget["iso3"] == iso3]
        price_year = (
            int(str(budget["price_year"].iloc[0])[:4])
            if not budget.empty
            else country_data.data_year
        )
        cpi = country_data.cpi
        if iso3 in fixed:
            income, year, source, quality = fixed[iso3]
            cpi_factor = (
                cpi.get(price_year, cpi.get(max(cpi), 1)) / cpi.get(year, 1)
                if cpi and year in cpi
                else 1.0
            )
            return Sourced(
                income * cpi_factor,
                f"{country_data.currency}/year",
                source,
                year,
                quality == "C",
                quality,
                f"rolled to {price_year} prices with CPI",
            )
        survey_iso3 = proxy.get(iso3, iso3)
        survey_budget = self.budget[self.budget["iso3"] == survey_iso3]
        if survey_budget.empty:
            return None
        survey = int(str(survey_budget["survey_year"].iloc[0])[:4])
        rows = self.life_events[
            (self.life_events["iso3"] == survey_iso3)
            & (self.life_events["item"] == "silc_median_equivalised_A2_lt65")
        ]
        if rows.empty:
            return None
        rows = rows.assign(y=pd.to_numeric(rows["year"], errors="coerce"))
        row = rows.iloc[(rows["y"] - (survey + 1)).abs().argsort().iloc[0]]
        year = int(row["y"])
        survey_cpi = self._cpi(survey_iso3)
        roll = (
            survey_cpi.get(price_year, survey_cpi.get(max(survey_cpi), 1))
            / survey_cpi.get(year - 1, 1)
            if survey_cpi
            else 1.0
        )
        income = float(row["value"]) * 1.5 * 1.12 * roll
        legacy = {"HRV": (2023, 7.5345)}  # NAC before the euro changeover
        if survey_iso3 in legacy and year < legacy[survey_iso3][0]:
            income /= legacy[survey_iso3][1]
        note = (
            f"SILC {year} median equivalised net income of two adults <65 (income year {year - 1})"
            f" x1.5 (couple) x1.12 (mean/median), x{roll:.3f} CPI to {price_year}"
        )
        if survey_iso3 != iso3:  # proxy budget: same conversion as the budget itself
            survey_ppp, _ = self.fx_latest(survey_iso3, "lcu_per_intl_dollar")
            ppp, _ = self.fx_latest(iso3, "lcu_per_intl_dollar")
            if iso3 == "LIE":
                ppp, _ = self.fx_latest("CHE", "lcu_per_intl_dollar")
            if survey_ppp and ppp:
                income *= ppp / survey_ppp
                note += f"; proxy budget ({survey_iso3}) converted at PPP"
        return Sourced(
            income,
            f"{country_data.currency}/year",
            "Eurostat EU-SILC ilc_di04",
            year,
            True,
            "B",
            note,
        )

    def _apply_params(self, country_data: CountryData) -> CountryData:
        from dataclasses import replace

        iso3 = country_data.iso3
        rules, lending = params.household(iso3), params.lending(iso3)
        notes = list(country_data.notes)
        updates: dict = {
            "household_rules": rules,
            "lending_rules": lending,
            "cpi": self._cpi("CHE" if iso3 == "LIE" else iso3),
        }
        country_data = replace(country_data, cpi=updates["cpi"])
        rent = self._index_level(iso3, "rent", params.housing_item(iso3, "rent_new_lease"))
        if rent is not None:
            updates["rent"] = rent.with_value(
                rent.value,
                note=(
                    "NEW-lease market rent (~70 m2, 2 bedrooms, excl. utilities). Previous "
                    f"default (all sitting tenants, EU-SILC): {country_data.rent.value:,.0f}"
                ),
            )
        home_price = params.housing_item(iso3, "home_price")
        if home_price is None:
            price_per_square_metre = params.housing_item(iso3, "home_price_m2")
            size = params.housing_item(iso3, "home_m2")
            if price_per_square_metre is not None:
                home_price = price_per_square_metre.with_value(
                    price_per_square_metre.value * size.value,
                    unit=country_data.currency,
                    note=f"{price_per_square_metre.value:,.0f}/m2 x {size.value:.0f} m2 (existing "
                    "family "
                    "flat)",
                )
                if rent is not None:  # new-lease rents are for RENT_HOME_SQUARE_METRES
                    updates["home_rent_ratio"] = size.value / RENT_HOME_SQUARE_METRES
        if "home_rent_ratio" not in updates:
            rent_ratio = params.housing_item(iso3, "home_rent_ratio")
            if rent_ratio is not None:
                updates["home_rent_ratio"] = rent_ratio.value
        if home_price is not None:
            updates["home_price"] = self._index_level(iso3, "home_price", home_price)
        # where the rent of the very kind of home priced is measured (rent / value of the
        # same homes), the rent of the home priced follows from it
        rent_to_price = params.housing_item(iso3, "rent_to_price_same_home")
        if rent_to_price is not None and rent is not None and updates.get("home_price"):
            updates["home_rent_ratio"] = (
                updates["home_price"].value * rent_to_price.value / 12 / rent.value
            )
        if lending:
            source = str(lending.get("source", ""))
            quality = str(lending.get("quality", "B"))
            updates["down_payment_pct"] = Sourced(
                lending["down_pct"],
                "%",
                source,
                "2026",
                quality == "C",
                quality,
                "minimum down payment for a first home; "
                f"{lending['down_pct_young']:g}% up to age "
                f"{lending['young_max_age']:g}"
                if lending.get("young_max_age")
                else "",
            )
            updates["transfer_tax_pct"] = Sourced(
                lending["transfer_pct"], "%", source, "2026", quality == "C", quality
            )
        wedding = params.household_sourced(iso3, "wedding_cost", country_data.currency)
        if wedding is not None:
            updates["wedding_cost"] = wedding
        childcare = rules.get("childcare_override", float("nan"))
        if childcare == childcare:
            updates["childcare_per_child"] = Sourced(
                childcare,
                f"{country_data.currency}/year per child",
                params.household_sources()["childcare_override"][0],
                "2025",
                True,
                "C",
                f"OECD TaxBEN value was {country_data.childcare_per_child.value:,.0f}",
            )
        updates["emergency_expense_size"] = Sourced(
            0.0,
            country_data.currency,
            "stress test only: the survey budgets already include "
            "irregular costs (repairs, dental, replacements)",
            None,
            False,
            "",
            f"size of one unexpected expense (EU-SILC/Fed SHED): "
            f"{country_data.emergency_expense_size.value:,.0f}",
        )
        real_wage_growth = rules.get("real_wage_growth", float("nan"))
        if real_wage_growth == real_wage_growth:
            updates["past_real_wage_growth"] = country_data.past_real_wage_growth.with_value(
                real_wage_growth,
                source=params.household_sources()["real_wage_growth"][0],
                estimated=True,
                quality="C",
                note=f"history: {country_data.past_real_wage_growth.value:.2f}%/yr "
                f"({country_data.past_real_wage_growth.source})",
            )
        snap = (
            self.snapshot[self.snapshot["iso3"] == iso3]
            if not self.snapshot.empty
            else self.snapshot
        )
        if not snap.empty and "youth_unempl" in snap:
            updates["youth_unemployment_pct"] = float(snap["youth_unempl"].iloc[0])
        updates["unemployment_pct"] = country_data.unemployment_rate.value
        updates.update(self._labour(iso3))
        updates.update(self._family(iso3))
        rules = self._pension(iso3, rules)
        updates.update(self._ahead(iso3, country_data))
        if rules and rules.get("fuel_price") == rules.get("fuel_price"):
            fuel_price = self._index_level(
                iso3, "fuel", Sourced(float(rules["fuel_price"]), "", "", "2025")
            )
            if fuel_price is not None and str(fuel_price.year) != "2025":
                rules = dict(rules)
                rules["fuel_price"] = fuel_price.value * float(
                    self._cpi_ratio(iso3, int(fuel_price.year))
                )
        updates["household_rules"] = rules
        if lending and not self.mortgage_long_run.empty:
            rows = self.mortgage_long_run[
                (self.mortgage_long_run["iso3"] == ("CHE" if iso3 == "LIE" else iso3))
                & (self.mortgage_long_run["years"] >= 15)
            ]
            if not rows.empty:
                lending = dict(lending)
                lending["rate_longrun"] = float(rows["rate_longrun"].iloc[0])
                lending["rate_longrun_source"] = (
                    f"{rows['source'].iloc[0]}, mean {rows['from'].iloc[0]}-{rows['to'].iloc[0]}"
                )
                updates["lending_rules"] = lending
        renting = params.renting(iso3)
        if renting is not None:
            updates["rent_elasticity"] = renting.elasticity
            updates["renter_moves"] = renting.mover_scale
            updates["tenure_discount"] = renting.tenure_discount.value
            updates["tenure_discount_source"] = renting.tenure_discount
            updates["rent_factor_per_child"] = list(renting.child_factors.value)
            updates["rent_factor_source"] = renting.child_factors.with_value(
                renting.child_factors.value[0]
            )
        updates["notes"] = notes
        country_data = replace(country_data, **updates)
        country_data = replace(country_data, survey_income=self._survey_income(iso3, country_data))
        country_data = replace(
            country_data, survey_housing_cost=self._survey_housing_cost(iso3, country_data)
        )
        if country_data.career is None and not self.us_career.empty:
            part_time = (
                self.part_time[self.part_time["iso3"] == ("CHE" if iso3 == "LIE" else iso3)]
                if not self.part_time.empty
                else self.part_time
            )
            country_data = replace(
                country_data,
                career=from_country(country_data, self._us_career(), part_time, self.part_time),
            )
        return country_data

    def _us_career(self):
        if not hasattr(self, "_usc"):
            self._us_career_data = CareerData.from_table(self.us_career)
        return self._us_career_data

    def labour_history(self, iso3: str, indicator: str, band: str, education: str) -> pd.DataFrame:
        """Yearly values of one labour_market cell (for charts)."""
        labour = self.labour
        if labour.empty:
            return labour
        return labour[
            (labour["iso3"] == iso3)
            & (labour["indicator"] == indicator)
            & (labour["age_band"] == band)
            & (labour["education"] == education)
        ].sort_values("year")

    def _cpi_ratio(self, iso3: str, year: int) -> float:
        """CPI(2025) / CPI(year): curated household prices are 2025 money and the engine
        rolls them from 2025, so an indexed later price is deflated back to 2025."""
        cpi = self._cpi("CHE" if iso3 == "LIE" else iso3)
        return cpi[2025] / cpi[year] if cpi and 2025 in cpi and year in cpi else 1.0

    def _index_level(self, iso3: str, index: str, level: Sourced | None) -> Sourced | None:
        """Move a curated level from its year to the latest index year (home-price index /
        rent index), instead of rolling it with general CPI."""
        if level is None or self.market.empty:
            return level
        index_rows = self.market[
            (self.market["iso3"] == ("CHE" if iso3 == "LIE" else iso3))
            & (self.market["index"] == index)
        ].set_index("year")
        try:
            year0 = int(str(level.year)[:4])
        except (TypeError, ValueError):
            return level
        if (
            index_rows.empty
            or year0 not in index_rows.index
            or int(index_rows.index.max()) <= year0
        ):
            return level
        year1 = int(index_rows.index.max())
        growth = float(index_rows.loc[year1, "value"] / index_rows.loc[year0, "value"])
        part = " so far" if bool(index_rows.loc[year1, "estimated"]) else ""
        return level.with_value(
            level.value * growth,
            year=str(year1),
            note=(
                (level.note + "; " if level.note else "")
                + f"{level.value:,.0f} in {year0} x{growth:.3f} "
                f"({index.replace('_', ' ')} index {year0} -> {year1}{part}, "
                f"{index_rows.loc[year1, 'source']})"
            ),
        )

    def us_states(self) -> pd.DataFrame:
        """Curated state table with the ACS / BEA columns replaced by the pipeline's latest
        API values where available."""
        curated = params.us_states()
        measured = self.states_api
        if measured.empty:
            return curated
        measured = measured.set_index("name")
        curated = curated.copy()
        for code in curated.index:
            name = "United States" if code == "US" else curated.loc[code, "name"]
            if name not in measured.index:
                continue
            for column in (
                "rent_recent_gross",
                "rent_median_gross",
                "home_value",
                "re_taxes",
                "earn_ft_male",
                "earn_ft_female",
                "hh_income",
                "rpp",
            ):
                if (
                    column in measured.columns
                    and measured.loc[name, column] == measured.loc[name, column]
                ):
                    curated.loc[code, column] = float(measured.loc[name, column])
        curated.attrs["acs_year"] = (
            int(measured["acs_year"].max()) if "acs_year" in measured else None
        )
        return curated

    def _family(self, iso3: str) -> dict:
        out: dict = {
            "family_earnings": {},
            "family_employment": {},
            "family_source": None,
            "leave_home_age": None,
            "budget_coverage": {},
        }
        family = self.family
        if not family.empty:
            rows = family[family["iso3"] == iso3]
            for item, key in (
                ("earnings_factor", "family_earnings"),
                ("employment_ratio", "family_employment"),
            ):
                out[key] = {
                    (str(row.n_children), str(row.youngest), str(row.education)): float(row.value)
                    for row in rows[rows["item"] == item].itertuples()
                }
            e = rows[rows["item"] == "earnings_factor"]
            if not e.empty:
                out["family_source"] = Sourced(
                    float("nan"),
                    "x pay",
                    str(e["source"].iloc[0]),
                    int(e["year"].max()),
                    True,
                    "B",
                    "employment rate x usual hours of women 25-49 with children vs without",
                )
            leave_home = rows[rows["item"] == "age_leave_home"]
            if not leave_home.empty:
                row = leave_home.iloc[0]
                out["leave_home_age"] = Sourced(
                    float(row["value"]),
                    "years",
                    str(row["source"]),
                    int(row["year"]),
                    bool(row["estimated"]),
                    "A",
                    "" if _is_missing(row["method"]) else str(row["method"]),
                )
        coverage = self.coverage
        if not coverage.empty:
            country_rows = coverage[coverage["iso3"] == iso3]
            out["budget_coverage"] = {
                row.category: float(row.ratio) for row in country_rows.itertuples()
            }
        return out

    def _pension_rows(self, iso3: str) -> pd.DataFrame:
        pensions = self.pensions
        if pensions.empty or "item" not in pensions:
            return pd.DataFrame()
        return pensions[pensions["iso3"] == ("CHE" if iso3 == "LIE" else iso3)]

    def _pension(self, iso3: str, rules: dict) -> dict:
        """OECD Pensions at a Glance net replacement rate (mandatory) replaces the curated
        value. Its UK figure counts auto-enrolment as mandatory, so the UK employer match
        (auto-enrolment) is not added to savings as well."""
        rows = self._pension_rows(iso3)
        rows = rows[rows["item"] == "nrr100"] if not rows.empty else rows
        if rows.empty or not rules:
            return rules
        rules = dict(rules)
        rules["pension_nrr"] = float(rows["value"].iloc[0])
        rules["pension_nrr_source"] = f"OECD Pensions at a Glance ({int(rows['year'].iloc[0])})"
        if iso3 == "GBR":
            rules["employer_match_pct"] = 0.0
        return rules

    def _ahead(self, iso3: str, country_data: CountryData) -> dict:
        """Forward-looking inputs: retirement age for today's entrants, projected life
        expectancy, replacement rates by earnings level, market interest rates, university
        costs, typical student debt and recent real price trends."""
        out: dict = {}
        source_iso3 = "CHE" if iso3 == "LIE" else iso3
        pension_rows = self._pension_rows(iso3)
        if not pension_rows.empty:
            it = pension_rows[pension_rows["item"] != "exit_age"].set_index("item")
            if "retirement_age" in it.index:
                x = it.loc["retirement_age"]
                now = (
                    it.loc["retirement_age_now", "value"]
                    if "retirement_age_now" in it.index
                    else None
                )
                out["retirement_age"] = Sourced(
                    float(x["value"]),
                    "age",
                    "OECD Pensions at a Glance: normal retirement "
                    "age for someone who entered the labour market at 22 in "
                    f"{int(x['year'])}",
                    int(x["year"]),
                    False,
                    "A",
                    (f"today's retirees: {now:g}; " if now is not None else "")
                    + "legislated increases (incl. links to life expectancy) applied; men "
                    "and women averaged" + ("; Swiss rules used" if iso3 == "LIE" else ""),
                )
            if "retirement_age_now" in it.index:
                out["retirement_age_now"] = float(it.loc["retirement_age_now", "value"])
            exits = pension_rows[pension_rows["item"] == "exit_age"]
            out["exit_age"] = {int(row.year): float(row.value) for row in exits.itertuples()}
            it = pension_rows[pension_rows["item"] != "exit_age"].set_index("item")
            life_expectancy = {}
            for item, value in it["value"].items():
                if str(item).startswith("le65_"):
                    _, sex, tag = str(item).split("_")
                    year = int(it.loc[item, "year"])
                    life_expectancy[(sex, year)] = float(value)
            out["le65"] = life_expectancy
            nrr = {
                wage_multiple: float(it.loc[k, "value"])
                for wage_multiple, k in ((0.5, "nrr50"), (1.0, "nrr100"), (2.0, "nrr200"))
                if k in it.index
            }
            if nrr:
                year = int(it.loc["nrr100", "year"]) if "nrr100" in it.index else None
                out["pension_nrr"] = nrr
        if not self.rates.empty:
            rows = self.rates[self.rates["iso3"] == iso3]
            if not rows.empty:
                out["rates"] = {
                    k: value
                    for k, value in rows.iloc[0].to_dict().items()
                    if not _is_missing(value)
                }
        if not self.university.empty:
            university = self.university[self.university["iso3"] == source_iso3]
            if not university.empty:
                university = university.iloc[0]
                out["university_cost"] = Sourced(
                    float(university["per_student_year"]),
                    f"{country_data.currency}/year",
                    "OECD Education at a Glance: "
                    + (
                        "household"
                        if university["basis"] == "households"
                        else "private (households + firms)"
                    )
                    + " payments to tertiary "
                    "institutions per full-time student",
                    int(university["year"]),
                    bool(university["estimated"]),
                    "B",
                    "average over all students incl. those "
                    "paying nothing; living costs are separate (children at home)",
                )
        out["student_debt"] = {
            e: Sourced(
                float(value["amount"]),
                country_data.currency,
                str(value["source"]),
                int(value["year"]),
                False,
                "B",
                str(value.get("note", "")),
            )
            for e, value in params.student_debt(iso3).items()
        }
        if not self.portfolio.empty:
            portfolio = self.portfolio[self.portfolio["iso3"] == iso3]
            if not portfolio.empty:
                out["portfolio"] = {
                    k: value
                    for k, value in portfolio.iloc[0].to_dict().items()
                    if not _is_missing(value)
                }
        if iso3 == "USA" and not self.us_career.empty:
            out["career"] = self._us_career()
        if not self.price_outlook.empty:
            price_outlook = self.price_outlook[
                self.price_outlook["iso3"] == ("CHE" if iso3 == "LIE" else iso3)
            ]
            out["price_trends"] = {
                str(row.item)[4:]: (float(row.value), str(row.period), str(row.source))
                for row in price_outlook.itertuples()
                if str(row.item).startswith("rel:")
            }
            out["inflation_outlook"] = {
                str(row.item): (float(row.value), str(row.period), str(row.source))
                for row in price_outlook.itertuples()
                if str(row.item).startswith(("inflation_", "hci_", "cpi_"))
            }
        cohort = self._cohort(iso3)
        if cohort is not None:
            out["cohort"] = cohort
        if not self.start_wealth.empty and (self.start_wealth["iso3"] == iso3).any():
            out["start_wealth"] = self.start_wealth[self.start_wealth["iso3"] == iso3]
        out["wage_trend"] = self._trend_wage(iso3)
        out["home_trend"] = self._trend_index(iso3, "home_price", country_data)
        out["rent_trend"] = self._trend_index(iso3, "rent", country_data)
        return out

    def _cohort(self, iso3: str):
        """Cohort series for the country; how long gaps last (phi) is estimated on the
        US surveys (CPS ASEC every year, SCF every 3 years) and, for Europe's LFS, pooled
        over all European countries. SES earnings (every 4 years, 10-year bands) cannot
        measure it themselves and use the US estimate for earnings."""
        table = self.cohort
        if table.empty:
            return None
        t = table[table["iso3"] == ("CHE" if iso3 == "LIE" else iso3)]
        if t.empty:
            return None
        if "us" not in self._cohort_fits:
            us = table[table["iso3"] == "USA"]
            self._cohort_fits["us"] = fit_all(us) if not us.empty else {}
            eu = table[(table["iso3"] != "USA") & (table["measure"] == "unemp")]
            self._cohort_fits["eu"] = fit_all(eu) if not eu.empty else {}
        if iso3 == "USA":
            return CohortData.from_table(t, fits=self._cohort_fits["us"])
        fits = dict(self._cohort_fits["eu"])
        borrow = {}
        if "earn_ftyr" in self._cohort_fits["us"]:
            borrow["earn_ses"] = (
                "estimated on US CPS ASEC full-time pay: SES waves are "
                "too few and too coarse to measure it",
                self._cohort_fits["us"]["earn_ftyr"],
            )
        return CohortData.from_table(t, fits=fits, borrow=borrow)

    def _trend_wage(self, iso3: str, years: int = 20) -> Optional[Sourced]:
        rows = (
            self.real_wage_history[
                (self.real_wage_history["iso3"] == iso3)
                & (self.real_wage_history["measure"] == "avg_wage")
            ]
            if not self.real_wage_history.empty
            else self.real_wage_history
        )
        if rows.empty:
            return None
        source = (
            "OECD average wages"
            if (rows["source"] == "OECD average wages").any()
            else rows["source"].iloc[0]
        )
        wages = rows[rows["source"] == source].groupby("year")["real_local"].mean().dropna()
        wages = wages[wages.index >= wages.index.max() - years]
        if len(wages) < 10:
            return None
        n_years = wages.index.max() - wages.index.min()
        growth_pct = ((wages.iloc[-1] / wages.iloc[0]) ** (1 / n_years) - 1) * 100
        return Sourced(
            round(float(growth_pct), 2),
            "%/yr",
            f"{source} (real, CPI-deflated)",
            f"{int(wages.index.min())}-{int(wages.index.max())}",
            False,
            "A",
            f"average real growth of the mean wage over {n_years} years",
        )

    def _trend_index(
        self, iso3: str, index: str, country_data: CountryData, years: int = 20
    ) -> Optional[Sourced]:
        index_rows = self.market
        if index_rows.empty or not country_data.cpi:
            return None
        index_rows = index_rows[
            (index_rows["iso3"] == ("CHE" if iso3 == "LIE" else iso3))
            & (index_rows["index"] == index)
        ]
        last_full = max(country_data.cpi)
        index_rows = index_rows[(index_rows["year"] <= last_full)]
        if index_rows.empty:
            return None
        # one source: the one covering the most of the window
        source = index_rows.groupby("source")["year"].count().idxmax()
        levels = index_rows[index_rows["source"] == source].set_index("year")["value"].sort_index()
        levels = levels[levels.index >= last_full - years]
        levels = levels[[y in country_data.cpi for y in levels.index]]
        if len(levels) < 10:
            return None
        real = levels / pd.Series({y: country_data.cpi[y] for y in levels.index})
        n_years = int(real.index.max() - real.index.min())
        growth_pct = ((real.iloc[-1] / real.iloc[0]) ** (1 / n_years) - 1) * 100
        return Sourced(
            round(float(growth_pct), 2),
            "%/yr",
            f"{source} (real, CPI-deflated)",
            f"{int(real.index.min())}-{int(real.index.max())}",
            False,
            "A",
            f"average real growth over {n_years} years",
        )

    def _labour(self, iso3: str) -> dict:
        out: dict = {"labour": {}, "pay_by_education": {}, "pay_by_education_source": None}
        labour = self.labour
        if not labour.empty:
            last = (
                labour[labour["iso3"] == iso3]
                .sort_values("year")
                .groupby(["indicator", "age_band", "education"])
                .tail(1)
            )
            for row in last.itertuples(index=False):
                quality = str(row.quality) if not _is_missing(row.quality) else ""
                out["labour"][(row.indicator, row.age_band, row.education)] = Sourced(
                    float(row.value),
                    str(row.unit),
                    str(row.source),
                    int(row.year),
                    bool(row.estimated),
                    quality,
                    "" if _is_missing(row.method) else str(row.method),
                )
        by_education = self.pay_by_education
        if not by_education.empty:
            rows = by_education[by_education["iso3"] == iso3]
            out["pay_by_education"] = {
                (row.education, row.age_band): float(row.factor)
                for row in rows.itertuples(index=False)
            }
            if not rows.empty:
                row = rows.iloc[0]
                out["pay_by_education_source"] = Sourced(
                    float("nan"),
                    "x all-levels pay",
                    str(row["source"]),
                    None if _is_missing(row["year"]) else int(row["year"]),
                    bool(rows["estimated"].any()),
                    "B",
                    "" if _is_missing(row["method"]) else str(row["method"]),
                )
        return out

    def _survey_housing_cost(self, iso3: str, country_data: CountryData) -> Sourced | None:
        """Monthly housing costs (excl. utilities) of the survey households, same price
        year as the budget: EU-SILC mean total housing cost of two-adult households (all
        tenures) minus the utilities that sit in the budget; CE/SHS/FS shelter lines for
        the US, Canada and the UK."""
        budget = self.budget[self.budget["iso3"] == iso3]
        if budget.empty:
            return None
        price_year = int(str(budget["price_year"].iloc[0])[:4])
        lines = budget.groupby("category")["monthly_local"].sum()
        if iso3 in ("USA", "CAN", "GBR"):
            housing = float(
                lines.get("rent_actual", 0)
                + lines.get("owner_costs_mortgage_tax_maint", 0)
                + 0.5 * lines.get("other_items_incl_mortgage_interest", 0)
            )
            return Sourced(
                housing,
                f"{country_data.currency}/month",
                "survey shelter spending (rent + owner costs incl. mortgage interest)",
                price_year,
                True,
                "B",
            )
        proxy = {"CHE": "AUT", "LIE": "AUT", "ISL": "NOR"}
        survey_iso3 = proxy.get(iso3, iso3)
        survey_budget = self.budget[self.budget["iso3"] == survey_iso3]
        survey = int(str(survey_budget["survey_year"].iloc[0])[:4])
        rows = self.life_events[
            (self.life_events["iso3"] == survey_iso3)
            & (self.life_events["item"] == "silc_A2_mean_housing_cost")
        ]
        if rows.empty:
            return None
        rows = rows.assign(y=pd.to_numeric(rows["year"], errors="coerce"))
        row = rows.iloc[(rows["y"] - (survey + 1)).abs().argsort().iloc[0]]
        survey_cpi = self._cpi(survey_iso3)
        year = int(row["y"])
        roll = (
            survey_cpi.get(price_year, survey_cpi.get(max(survey_cpi), 1))
            / survey_cpi.get(year, 1)
            if survey_cpi
            else 1
        )
        housing = float(row["value"]) * roll
        if survey_iso3 != iso3:
            survey_ppp, _ = self.fx_latest(survey_iso3, "lcu_per_intl_dollar")
            ppp, _ = self.fx_latest("CHE" if iso3 == "LIE" else iso3, "lcu_per_intl_dollar")
            if survey_ppp and ppp:
                housing *= ppp / survey_ppp
        utilities = sum(line.value for k, line in country_data.budget.items() if k in UTILITY_CATS)
        return Sourced(
            max(housing - utilities, 0.0),
            f"{country_data.currency}/month",
            "Eurostat EU-SILC ilc_mded03 (two adults, all tenures)",
            year,
            True,
            "B",
            f"{housing:,.0f} incl. utilities minus {utilities:,.0f} utilities in the budget",
        )

    def _apply_state(self, country_data: CountryData, state: str) -> CountryData:
        """US state: earnings, rents, home prices, prices, property tax and premiums."""
        from dataclasses import replace

        states = self.us_states()
        if state not in states.index:
            return country_data
        state_row, us = states.loc[state], states.loc["US"]
        acs = states.attrs.get("acs_year") or 2025
        earnings_factor = (state_row["earn_ft_male"] + state_row["earn_ft_female"]) / (
            us["earn_ft_male"] + us["earn_ft_female"]
        )
        price_factor = (100 + 0.35 * (state_row["rpp"] - 100)) / 100  # non-housing price level
        earnings = {
            k: [(age, value * earnings_factor) for age, value in points]
            for k, points in country_data.earnings.items()
        }
        budget = {
            k: value.with_value(
                value.value * price_factor,
                note=f"x{price_factor:.3f} state prices (BEA RPP {state_row['rpp']:.1f}, non-rent "
                "share)",
            )
            for k, value in country_data.budget.items()
        }
        utilities = (
            0.75 * country_data.budget["utilities_phone"].value * price_factor
            if "utilities_phone" in country_data.budget
            else 200.0
        )
        rent = Sourced(
            max(state_row["rent_recent_gross"] - utilities, 0.5 * state_row["rent_recent_gross"]),
            "USD/month",
            f"Census ACS {acs} B25113: median gross rent, recent movers",
            str(acs),
            False,
            "A",
            f"gross {state_row['rent_recent_gross']:,.0f} minus utilities {utilities:,.0f}",
        )
        national_home_price_ratio = country_data.home_price.value / us["home_value"]
        home_price = Sourced(
            state_row["home_value"] * national_home_price_ratio,
            "USD",
            f"Census ACS {acs} B25077 median home value "
            f"x {national_home_price_ratio:.3f} (national median sale price / ACS national "
            "median)",
            country_data.home_price.year,
            False,
            "B",
        )
        lend = dict(country_data.lending_rules)
        lend["property_tax_pct"] = round(100 * state_row["re_taxes"] / state_row["home_value"], 3)
        rules = dict(country_data.household_rules)
        for k in ("health_premium_adult", "health_premium_young", "health_premium_child"):
            rules[k] = rules[k] * state_row["health_contrib_factor"]
        rules["car_insurance"] *= state_row["car_ins_factor"]
        if state_row["pfl_weeks"] > 0:
            paid_leave_months = state_row["pfl_weeks"] / 4.33
            rules["leave1_months"], rules["leave1_rr"] = (
                max(paid_leave_months, rules["leave1_months"]),
                state_row["pfl_rr"],
            )
            rules["partner_leave_months"] = max(
                rules["partner_leave_months"], min(paid_leave_months, 2.8)
            )
            rules["partner_leave_rr"] = state_row["pfl_rr"]
        childcare = country_data.childcare_per_child
        childcare_factor = (state_row["rpp"] / 100) ** 1.5
        state_tax = (
            params.us_state_tax().loc[state].to_dict()
            if state in params.us_state_tax().index
            else None
        )
        notes = list(country_data.notes) + [
            f"US state: {state_row['name']}. Earnings x{earnings_factor:.3f} (ACS {acs} "
            "median full-time earnings vs US), prices x"
            f"{price_factor:.3f}, property tax {lend['property_tax_pct']:.2f}%"
            " of value (ACS)."
        ]
        # careers (CPS pay by situation and percentile) move with the state's earnings too
        career = country_data.career
        if career is not None and career.pay_table:
            career = replace(
                career,
                pay_table={
                    k: {
                        band: {
                            quantile: value * earnings_factor
                            for quantile, value in by_quantile.items()
                        }
                        for band, by_quantile in bands.items()
                    }
                    for k, bands in career.pay_table.items()
                },
            )
        return replace(
            country_data,
            name=f"{country_data.name} – {state_row['name']}",
            earnings=earnings,
            budget=budget,
            rent=rent,
            home_price=home_price,
            lending_rules=lend,
            household_rules=rules,
            notes=notes,
            state=state,
            career=career,
            state_tax=state_tax,
            childcare_per_child=childcare.with_value(
                childcare.value * childcare_factor,
                note=(
                    f"national x{childcare_factor:.2f} (state price level^1.5: childcare is "
                    "labour-intensive)"
                ),
            ),
            survey_income=country_data.survey_income.with_value(
                country_data.survey_income.value * earnings_factor
            )
            if country_data.survey_income
            else None,
        )

    def _country(self, iso3: str) -> CountryData:
        notes: list[str] = []
        fields = self._earnings_fields(iso3)
        currency = fields["currency"]
        fields.update(self._tax_fields(iso3, currency))
        fields.update(self._budget_fields(iso3, currency, notes))
        fields.update(self._home_fields(iso3, currency))
        fields.update(self._family_fields(iso3, currency, fields))
        if iso3 == "LIE":  # no own data: borrow Switzerland's (same currency, similar costs)
            switzerland = self.country("CHE")

            def from_switzerland(value: Sourced, other: Sourced) -> Sourced:
                if value.value or not other.value:
                    return value
                return other.with_value(
                    other.value,
                    estimated=True,
                    quality="C",
                    source="ESTIMATE: Swiss value used for Liechtenstein; " + other.source,
                )

            for k in (
                "home_price",
                "wedding_cost",
                "childcare_per_child",
                "emergency_expense_size",
            ):
                fields[k] = from_switzerland(fields[k], getattr(switzerland, k))
        fields.update(self._economy_fields(iso3, currency))
        if iso3 == "BGR":
            notes.append(
                "Bulgaria adopted the euro on 1 Jan 2026; amounts are in lev (BGN) "
                "because all historical statistics are. 1 EUR = 1.95583 BGN."
            )
        totalization = self.reference(iso3, "us_totalization_agreement")
        return CountryData(
            iso3=iso3,
            name=COUNTRY_NAMES.get(iso3, iso3),
            totalization=bool(totalization is not None or iso3 == "USA"),
            notes=notes,
            **fields,
        )

    def _earnings_fields(self, iso3: str) -> dict:
        """Gross earnings by age (narrow age bands where there are enough) per statistic."""
        rows_for_country = self.earnings_profiles[
            (self.earnings_profiles["iso3"] == iso3) & self.earnings_profiles["age_mid"].notna()
        ]
        narrow = rows_for_country[rows_for_country["age_width"] <= 15]
        if narrow["age_band"].nunique() >= 3:
            rows_for_country = narrow
        earnings = {}
        for statistic, rows in rows_for_country.groupby("statistic"):
            points = sorted(
                (float(age), float(value))
                for age, value in zip(rows["age_mid"], rows["annual_gross_local"])
            )
            earnings[statistic] = points
        currency = (
            str(rows_for_country["currency"].iloc[0]) if not rows_for_country.empty else "EUR"
        )
        estimated = (
            bool(rows_for_country["estimated"].any()) if not rows_for_country.empty else True
        )
        earnings_source = Sourced(
            float("nan"),
            f"{currency}/year",
            str(rows_for_country["source"].iloc[0]) if not rows_for_country.empty else "",
            int(rows_for_country["year"].max()) if not rows_for_country.empty else None,
            estimated,
            "B" if estimated else "A",
            "; ".join(sorted(set(rows_for_country["method"].dropna().astype(str))))[:300],
        )
        return {"currency": currency, "earnings": earnings, "earnings_source": earnings_source}

    def _tax_fields(self, iso3: str, currency: str) -> dict:
        """Tax curve, average wage, top marginal rate and child benefits."""
        curve = self.tax_curves[self.tax_curves["iso3"] == iso3].sort_values("aw_multiple")
        points = [
            TaxPoint(row.aw_multiple, row.income_tax_rate, row.employee_ssc_rate)
            for row in curve.itertuples()
        ]
        average_wage = float(curve["avg_wage_local"].iloc[0]) if not curve.empty else float("nan")
        tax_year = int(curve["year"].max()) if not curve.empty else None
        tax_source = Sourced(
            float("nan"),
            "",
            str(curve["source"].iloc[0]) if not curve.empty else "",
            tax_year,
            bool(curve["estimated"].any()) if not curve.empty else True,
            str(curve["quality"].iloc[0]) if not curve.empty else "C",
        )
        marginal_top = curve["marginal_rate_top"].dropna()
        child_benefit_share = curve["child_net_benefit_per_child_frac_aw"].dropna()
        child_benefit = Sourced(
            float(child_benefit_share.iloc[0]) * average_wage
            if not child_benefit_share.empty
            else 0.0,
            f"{currency}/year per child",
            "OECD Taxing Wages: net income of couple (100%+67% AW) with 2 "
            "children minus without, / 2"
            if not child_benefit_share.empty
            else "not available (0)",
            tax_year,
            child_benefit_share.empty,
            "A" if not child_benefit_share.empty else "C",
        )
        return {
            "tax_points": points,
            "average_wage": Sourced(average_wage, f"{currency}/year", tax_source.source, tax_year),
            "marginal_rate_top": float(marginal_top.iloc[0]) if not marginal_top.empty else None,
            "tax_source": tax_source,
            "child_benefit_per_child": child_benefit,
        }

    def _budget_fields(self, iso3: str, currency: str, notes: list[str]) -> dict:
        """The survey budget by category, and the rent (monthly, couple, EXCLUDING
        utilities: they are in the budget) with how it rises with children."""
        rows = self.budget[(self.budget["iso3"] == iso3) & ~self.budget["category"].isin(TENURE)]
        budget = {}
        for cat, category_rows in rows.groupby("category"):
            row = category_rows.iloc[0]
            budget[cat] = Sourced(
                float(category_rows["monthly_local"].sum()),
                f"{currency}/month",
                str(row["source"]),
                str(row["price_year"])[:7],
                bool(category_rows["estimated"].any()),
                "C" if "ESTIMATE" in str(row["method"]) else "B",
                str(row["method"])[:200],
            )
        if not budget:
            notes.append("No household budget survey: budget is empty - enter one manually.")
        utilities = sum(amount.value for k, amount in budget.items() if k in UTILITY_CATS)
        if iso3 == "USA":
            utilities += (
                0.75 * budget["utilities_phone"].value if "utilities_phone" in budget else 0
            )
        rent = None
        for item, includes_utilities in (
            ("average_private_rent", False),
            ("median_of_centres_avg_rent_2br", False),
            ("median_gross_rent", True),
            ("tenant_total_housing_cost", True),
        ):
            rent_item = self.life_item(iso3, item)
            if rent_item is not None:
                if includes_utilities and utilities:
                    value = max(rent_item.value - utilities, 0.5 * rent_item.value)
                    rent = rent_item.with_value(
                        value,
                        estimated=True,
                        note=(
                            f"{rent_item.note}; utilities in the budget "
                            f"({utilities:,.0f}/month) subtracted"
                        ),
                    )
                else:
                    rent = rent_item
                break
        if rent is None and iso3 == "LIE":
            switzerland = self.country("CHE")
            rent = switzerland.rent.with_value(
                switzerland.rent.value,
                estimated=True,
                quality="C",
                source="ESTIMATE: Swiss rent used for Liechtenstein; " + switzerland.rent.source,
            )
        if rent is None:
            rent = Sourced(0.0, f"{currency}/month", "missing - enter rent", None, True, "C")
            notes.append("No rent data: enter a monthly rent.")
        # the US microdata values; each country's own come from params/renting.csv
        default_one, default_two = RENT_CHILD_FACTOR
        rent_factors = [default_one, default_two]
        rent_factor_source = Sourced(
            default_one,
            "ratio",
            f"Census ACS PUMS (US): +{default_one - 1:.0%} / +{default_two - 1:.0%} rent with 1 / "
            "2 children: married renters who moved in the last year, same income and area",
            "2013-2023",
            False,
            "B",
        )
        return {
            "budget": budget,
            "rent": rent,
            "rent_factor_per_child": rent_factors,
            "rent_factor_source": rent_factor_source,
        }

    def _home_fields(self, iso3: str, currency: str) -> dict:
        """Home price, down payment, transfer tax, mortgage rate - and the wedding."""
        home_price = self.life_item(iso3, "home_price") or Sourced(
            0.0, currency, "missing", None, True, "C"
        )
        if "Deloitte" in home_price.source:
            home_price = home_price.with_value(
                home_price.value,
                note="NEW dwellings, city-weighted: a suburban resale "
                "home is usually cheaper - adjust. " + home_price.note,
            )
        down_payment = self.life_item(iso3, "down_payment_pct") or Sourced(
            20.0, "%", "assumption", None, True, "C"
        )
        transfer_tax = self.life_item(iso3, "transfer_tax_pct")
        if transfer_tax is None:
            transfer_tax = {
                "GBR": Sourced(
                    0.0,
                    "%",
                    "Stamp duty: first-time-buyer relief (0% up to "
                    "GBP 300k, 5% to 500k) - England/NI",
                    "2026",
                    False,
                    "B",
                ),
                "USA": Sourced(
                    0.5, "%", "assumption: state/local transfer taxes ~0-2%", None, True, "C"
                ),
                "CAN": Sourced(
                    1.5,
                    "%",
                    "assumption: provincial land transfer tax (~1-2%, Ontario/BC higher)",
                    None,
                    True,
                    "C",
                ),
            }.get(iso3, Sourced(2.0, "%", "assumption: no data (typical 1-4%)", None, True, "C"))
        mortgage_rate = self.life_item(iso3, "mortgage_rate") or Sourced(
            4.0, "%", "assumption: no data", None, True, "C"
        )
        wedding = self.life_item(iso3, "average_cost") or Sourced(
            0.0, currency, "missing", None, True, "C"
        )
        if wedding.source.startswith("derived"):
            wedding = wedding.with_value(wedding.value, estimated=True)
        return {
            "home_price": home_price,
            "down_payment_pct": down_payment,
            "transfer_tax_pct": transfer_tax,
            "mortgage_rate": mortgage_rate,
            "wedding_cost": wedding,
        }

    def _family_fields(self, iso3: str, currency: str, fields: dict) -> dict:
        """Children's extra spending, childcare, the size of an unexpected expense and
        unemployment benefits."""
        child_spending = self.life_item(iso3, "extra_spending_per_child")
        if child_spending is None:
            budget_total = sum(amount.value for amount in fields["budget"].values())
            child_spending = Sourced(
                0.15 * budget_total,
                f"{currency}/month",
                "assumption: +15% of the couple budget per child (no survey split)",
                None,
                True,
                "C",
            )
        childcare = self._childcare(
            iso3, fields["average_wage"].value, currency, fields["average_wage"].year
        )
        emergency = self.life_item(iso3, "unexpected_expense_size") or Sourced(
            0.0, currency, "missing", None, True, "C"
        )
        if emergency.unit.startswith("EUR") and currency != "EUR":
            lcu_per_usd, _ = self.fx_latest(iso3, "lcu_per_usd")
            eur_per_usd, _ = self.fx_latest("EMU", "lcu_per_usd")
            if lcu_per_usd and eur_per_usd:
                emergency = emergency.with_value(
                    emergency.value * lcu_per_usd / eur_per_usd, unit=currency
                )
        return {
            "child_extra_spending": child_spending,
            "childcare_per_child": childcare,
            "emergency_expense_size": emergency,
            "nrr": self._nrr(iso3),
        }

    def _economy_fields(self, iso3: str, currency: str) -> dict:
        """Unemployment, inflation and real wage history, exchange rates and PPPs."""
        unemployment_rows = self.context(iso3, "unemployment_rate")
        unemployment = (
            Sourced(
                float(unemployment_rows["value"].iloc[-1]),
                "%",
                str(unemployment_rows["source"].iloc[-1]),
                int(unemployment_rows["year"].iloc[-1]),
            )
            if not unemployment_rows.empty
            else Sourced(float("nan"))
        )
        inflation_rows = self.context(iso3, "inflation_cpi")
        last_10_years = (
            inflation_rows[inflation_rows["year"] > inflation_rows["year"].max() - 10]
            if not inflation_rows.empty
            else inflation_rows
        )
        inflation = Sourced(
            float(last_10_years["value"].mean()) if not last_10_years.empty else 2.0,
            "%/yr",
            "World Bank CPI, 10-year average",
            f"{int(last_10_years['year'].min())}-{int(last_10_years['year'].max())}"
            if not last_10_years.empty
            else None,
        )
        lcu_per_usd, lcu_per_usd_year = self.fx_latest(iso3, "lcu_per_usd")
        lcu_per_intl, lcu_per_intl_year = self.fx_latest(iso3, "lcu_per_intl_dollar")
        if iso3 == "LIE":
            lcu_per_usd, lcu_per_usd_year = self.fx_latest("CHE", "lcu_per_usd")
            lcu_per_intl, lcu_per_intl_year = (
                lcu_per_intl or self.fx_latest("CHE", "lcu_per_intl_dollar")[0],
                lcu_per_intl_year,
            )
        return {
            "unemployment_rate": unemployment,
            "past_inflation": inflation,
            "past_real_wage_growth": self._real_wage_growth(iso3),
            "data_year": lcu_per_usd_year or 2025,
            "lcu_per_usd": Sourced(
                lcu_per_usd or 1.0,
                f"{currency} per USD",
                "World Bank PA.NUS.FCRF",
                lcu_per_usd_year,
            ),
            "lcu_per_intl": Sourced(
                lcu_per_intl or (lcu_per_usd or 1.0),
                f"{currency} per intl $",
                "World Bank PA.NUS.PRVT.PP (private consumption PPP)",
                lcu_per_intl_year,
            ),
        }

    def _childcare(self, iso3, average_wage, currency, year) -> Sourced:
        """OECD net childcare cost for a couple (100%+67% AW) with two children aged 2-3
        in full-time centre care, per child per year."""
        rows = self.life_events[
            (self.life_events["iso3"] == iso3)
            & self.life_events["item"].astype(str).str.startswith("childcare_net_cost")
        ]
        if rows.empty:
            return Sourced(
                0.0, f"{currency}/year", "missing - enter childcare cost", None, True, "C"
            )
        # prefer an amount in national currency; else a % of AW / of net income
        for unit_pattern, convert, how in (
            (r"^XDC$|NAC|national currency", lambda value: value, "national currency"),
            (
                r"PT_AW|average wage|_AW",
                lambda value: value / 100 * average_wage,
                "% of average wage x AW",
            ),
            (
                r"PT_INC_NET|net.*income|PT_NHI",
                lambda value: value / 100 * average_wage * 1.67 * 0.75,
                "% of net household income x approx. net income (1.67 AW x 0.75)",
            ),
        ):
            matching = rows[
                rows["unit"].astype(str).str.contains(unit_pattern, regex=True, case=False)
            ]
            if not matching.empty:  # OECD XDC values are ANNUAL, for both children
                row = matching.sort_values("value").iloc[
                    len(matching) // 2
                ]  # median across variants
                value = convert(float(row["value"]))
                per_year = value * 12 if "month" in str(row["unit"]).lower() else value
                return Sourced(
                    per_year / 2,
                    f"{currency}/year per child",
                    "OECD TaxBEN net childcare cost (2 children, full-time centre care)",
                    row["year"],
                    how != "national currency",
                    "A",
                    f"{row['item']} [{row['unit']}] -> {how}; / 2 children",
                )
        return Sourced(0.0, f"{currency}/year", "childcare unit not understood", None, True, "C")

    def _nrr(self, iso3) -> dict[int, Sourced]:
        rows = self.life_events[
            (self.life_events["iso3"] == iso3)
            & self.life_events["item"].astype(str).str.startswith("net_replacement_rate")
        ]
        out = {}
        for row in rows.itertuples():
            match = re.search(r"_m(\d+) \((C_C0)[^)]*\)", str(row.item))
            if not match:
                continue
            months = int(match.group(1))
            # several spouse-income variants: keep the 'spouse earns' variant (higher NRR
            # because the spouse's pay continues) if present, else whatever exists
            previous = out.get(months)
            if previous is None or "AW67" in str(row.item):
                out[months] = Sourced(
                    float(row.value),
                    "% of net income",
                    "OECD TaxBEN NRR",
                    row.year,
                    False,
                    "A",
                    str(row.item),
                )
        return out

    def _real_wage_growth(self, iso3) -> Sourced:
        if self.real_wage_history.empty or "real_cagr_pct_last_10y" not in self.real_wage_history:
            return Sourced(0.5, "%/yr", "assumption", None, True, "C")
        rows = self.real_wage_history[
            (self.real_wage_history["iso3"] == iso3)
            & self.real_wage_history["real_cagr_pct_last_10y"].notna()
        ]
        for measure, source in (
            ("avg_wage", "OECD average wages"),
            ("avg_wage", None),
            ("earnings_by_age", None),
            ("household_income", None),
        ):
            matching = rows[rows["measure"] == measure]
            if source:
                matching = matching[matching["source"] == source]
            if not matching.empty:
                x = matching.iloc[0]
                return Sourced(
                    float(x["real_cagr_pct_last_10y"]),
                    "%/yr",
                    f"{x['source']} ({x['measure']}, MEAN wage)"
                    if measure == "avg_wage"
                    else str(x["source"]),
                    int(x["year"]),
                    False,
                    "A",
                    "real CAGR over the last 10 years",
                )
        return Sourced(0.5, "%/yr", "assumption: no wage history", None, True, "C")
