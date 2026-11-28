"""Derived tax tables: the tax curve and US citizens abroad."""

from __future__ import annotations

import re

import pandas as pd

from econdata.config import COUNTRIES, LOCAL_CURRENCY
from econdata.derive.context import DeriveContext
from econdata.tidy import latest


# ---------- Expat tax comparison ------------------------------------------
def derive_expat_tax(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    taxing_wages = long[(long["source"] == "OECD Taxing Wages")]
    out = []
    if not taxing_wages.empty:
        # average personal tax rate measures: pick codes that look like average tax/wedge
        keep = taxing_wages[
            taxing_wages["statistic"].astype(str).str.contains("AV_|NPAV|TW", regex=True)
        ]
        keep = latest(keep, ["iso3", "statistic", "household_type"])
        us = keep[keep["iso3"] == "USA"].set_index(["statistic", "household_type"])["value"]
        for row in keep.itertuples():
            us_value = us.get((row.statistic, row.household_type))
            out.append(
                {
                    "iso3": row.iso3,
                    "country": COUNTRIES.get(row.iso3, ("", "", ""))[2],
                    "measure": row.statistic,
                    "household_type": row.household_type,
                    "year": row.year,
                    "local_value": row.value,
                    "usa_value": us_value,
                    "local_minus_usa": (row.value - us_value) if us_value is not None else None,
                    "flag": (
                        "local burden below US - residual US tax possible "
                        "(FEIE/FTC may not fully offset)"
                    )
                    if us_value is not None and row.value < us_value
                    else "",
                }
            )
    df = pd.DataFrame(out)
    references = context.references[context.references["topic"] == "expat_tax"].copy()
    totalization = references[references["item"] == "us_totalization_agreement"]["iso3"].tolist()
    if not df.empty:
        df["us_totalization_agreement"] = df["iso3"].isin(totalization)
    return df


EUROSTAT_CASE_PATTERN = re.compile(r"P1_NCH_AW(\d+)$")


def derive_tax_curve(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Average income tax and employee social-security rates for a SINGLE person
    without children at several multiples of the national average wage (AW), plus
    the marginal rate at the top point (for extrapolation) and the net cash value of
    two children for a couple. Eurostat net earnings (6 points, 50-167% AW) first;
    OECD Taxing Wages (67/100/167% AW) for countries Eurostat lacks."""
    rows = []
    net_income = context.measure("net_income_tax_model")
    eurostat = net_income[net_income["source"] == "Eurostat net earnings"]
    taxing_wages = net_income[net_income["source"] == "OECD Taxing Wages"]
    for iso3 in COUNTRIES:
        eurostat_rows = eurostat[(eurostat["iso3"] == iso3)]
        points = []
        if not eurostat_rows.empty:
            national_currency = eurostat_rows[
                eurostat_rows["unit"].astype(str).str.startswith("NAC")
            ]
            eurostat_rows = national_currency if not national_currency.empty else eurostat_rows
            year = int(eurostat_rows["year"].max())
            eurostat_rows = eurostat_rows[eurostat_rows["year"] == year]
            for case, case_rows in eurostat_rows.groupby("series"):
                match = EUROSTAT_CASE_PATTERN.search(str(case))
                if not match:
                    continue
                values = case_rows.set_index("statistic")["value"]
                if not values.get("GRS"):
                    continue
                gross_pay = context.to_local(
                    values["GRS"], str(case_rows["unit"].iloc[0]), iso3, year
                )
                points.append(
                    {
                        "aw_multiple": int(match.group(1)) / 100,
                        "gross_local": gross_pay,
                        "income_tax_rate": values.get("TAX", 0) / values["GRS"],
                        "employee_ssc_rate": values.get("SOC", 0) / values["GRS"],
                        "year": year,
                        "source": "Eurostat net earnings (OECD-EC model)",
                    }
                )
        oecd_rows = taxing_wages[
            (taxing_wages["iso3"] == iso3)
            & taxing_wages["household_type"].astype(str).str.startswith("S_C0")
        ]
        stale = (
            bool(points)
            and not oecd_rows.empty
            and points[0]["year"] < int(oecd_rows["year"].max()) - 1
        )
        if len(points) < 3 or stale:  # e.g. UK: Eurostat stops in 2019, OECD has 2025
            if not oecd_rows.empty:
                year = int(oecd_rows["year"].max())
                oecd_rows = oecd_rows[oecd_rows["year"] == year]
                points = []
                for household_type, case_rows_oecd in oecd_rows.groupby("household_type"):
                    level = re.search(r"AW(\d+)", household_type)
                    values = {
                        (row.statistic, row.unit): row.value for row in case_rows_oecd.itertuples()
                    }
                    gross = values.get(("GEBT", "XDC"))
                    if not level or gross is None:
                        continue
                    points.append(
                        {
                            "aw_multiple": int(level.group(1)) / 100,
                            "gross_local": gross,
                            "income_tax_rate": values.get(("AV_ITR", "PT_WG_EARN_G"), 0) / 100,
                            "employee_ssc_rate": values.get(("AV_R_EMPEE_SSC", "PT_WG_EARN_G"), 0)
                            / 100,
                            "year": year,
                            "source": "OECD Taxing Wages",
                        }
                    )
        if not points:
            continue
        average_wage = (
            next((point["gross_local"] for point in points if point["aw_multiple"] == 1.0), None)
            or points[0]["gross_local"] / points[0]["aw_multiple"]
        )
        # marginal net personal tax rate at 167% AW (OECD) for extrapolation
        oecd_rows = taxing_wages[
            (taxing_wages["iso3"] == iso3)
            & (taxing_wages["statistic"] == "NPMTR_PE")
            & taxing_wages["household_type"].astype(str).str.startswith("S_C0|AW167")
        ]
        marginal_top = (
            float(oecd_rows.sort_values("year")["value"].iloc[-1]) / 100
            if not oecd_rows.empty
            else None
        )
        # value of two children for a two-earner couple (100% + 67% AW): net income
        # with 2 kids minus without, as a share of AW (cash benefits + tax credits)
        couple_rows = taxing_wages[
            (taxing_wages["iso3"] == iso3)
            & (taxing_wages["statistic"] == "NIAT")
            & (taxing_wages["unit"] == "XDC")
        ]
        child_benefit = None
        if not couple_rows.empty:
            couple_year = int(couple_rows["year"].max())
            couple_rows = couple_rows[couple_rows["year"] == couple_year].set_index(
                "household_type"
            )["value"]
            with_children, without_children = (
                couple_rows.get("C_C2|AW100+AW67"),
                couple_rows.get("C_C0|AW100+AW67"),
            )
            if with_children is not None and without_children is not None:
                child_benefit = (with_children - without_children) / 2 / average_wage
        if child_benefit is None:  # Eurostat: family allowances, couple 100%+67% with 2 children
            family_rows = eurostat[
                (eurostat["iso3"] == iso3)
                & (eurostat["statistic"] == "FAM")
                & eurostat["series"].astype(str).str.endswith("CPL_CH2_AW100_67")
            ]
            if not family_rows.empty:
                family_rows = family_rows.sort_values("year").iloc[-1]
                child_benefit = (
                    context.to_local(
                        family_rows["value"], family_rows["unit"], iso3, int(family_rows["year"])
                    )
                    / 2
                    / average_wage
                )
        for point in sorted(points, key=lambda point: point["aw_multiple"]):
            rows.append(
                {
                    "iso3": iso3,
                    **point,
                    "avg_wage_local": average_wage,
                    "total_rate": point["income_tax_rate"] + point["employee_ssc_rate"],
                    "marginal_rate_top": marginal_top,
                    "child_net_benefit_per_child_frac_aw": child_benefit,
                    "currency": LOCAL_CURRENCY.get(iso3, "EUR"),
                    "estimated": False,
                    "quality": "A",
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty and "LIE" not in set(df["iso3"]) and "CHE" in set(df["iso3"]):
        liechtenstein = df[df["iso3"] == "CHE"].copy()
        liechtenstein["iso3"], liechtenstein["estimated"], liechtenstein["quality"] = (
            "LIE",
            True,
            "C",
        )
        liechtenstein["source"] = "ESTIMATE: Swiss tax curve used for Liechtenstein"
        df = pd.concat([df, liechtenstein], ignore_index=True)
    return df
