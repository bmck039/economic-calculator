"""Job market by age and degree: CPS definitions, derivation rules, engine use."""

from __future__ import annotations

import pandas as pd
import pytest
from test_engine import country, plan

import econdata.clients
from econdata.derive.earnings import derive_education_pay
from econdata.derive.labour import _cell_europe, _LabourLookup, derive_labour_market
from econdata.sources.income import cpi_us_gap_fill
from econdata.sources.labour import (
    PERCENT_EXTENDED_LABOUR_FORCE,
    annual_from_monthly,
    cps_education,
    cps_rates,
)
from econdata.sources.saving import saving_us_gap_fill
from econdata.tidy import frame
from econsim.engine import simulate
from econsim.inputs import pay_factor_for_education, unemployment_rate_for
from econsim.model import Earner, Sourced, age_band


# ------------------------------------------------------------------ CPS microdata rules
def cps(rows):
    columns = [
        "PRTAGE",
        "PEEDUCA",
        "PEMLR",
        "PRWKSTAT",
        "PRDISC",
        "PEHRWANT",
        "PEHRAVL",
        "PRMJOCC1",
        "PTIO1OCD",
        "PWCMPWGT",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_cps_rates_definitions():
    people = cps(
        [
            [23, 43, 1, 2, -1, -1, -1, 2, 1020, 1.0],  # full time, professional job
            [23, 43, 1, 7, -1, 1, 1, 4, 4760, 1.0],  # part-timer wanting FT, retail sales
            [23, 43, 4, 11, -1, -1, -1, -1, -1, 1.0],  # unemployed
            [23, 43, 7, 1, 1, -1, -1, -1, -1, 1.0],  # discouraged (marginally attached)
            [23, 43, 7, 1, -1, -1, -1, -1, -1, 1.0],  # not in labour force, not counted
        ]
    )
    rates = cps_rates(people)
    assert rates["unemployment"] == pytest.approx(100 / 3)  # 1 of 3 in the LF
    assert rates["functional"] == pytest.approx(300 / 4)  # (1+1+1) / (3+1)
    assert rates["hours_underemployment"] == pytest.approx(25)
    assert rates["u6"] == pytest.approx(50)  # PRWKSTAT 7 is not 'economic reasons'
    assert rates["overqualification"] == pytest.approx(50)  # sales of 2 employed
    assert rates["slack_extra"] == pytest.approx(50)
    # underemployed = too few hours or a job below a graduate's skills, of the employed
    assert rates["time_underemployment"] == pytest.approx(50)
    assert rates["underemployment"] == pytest.approx(50)  # the part-timer, counted once
    people.loc[1, "PTIO1OCD"] = 4810  # insurance agent: ISCO 3321, graduate job
    assert cps_rates(people)["overqualification"] == 0
    people.loc[0, ["PRMJOCC1", "PTIO1OCD"]] = [4, 4760]  # full-time graduate in retail sales
    assert cps_rates(people)["underemployment"] == pytest.approx(100)
    people.loc[0, "PEEDUCA"] = 39  # ... without a degree: not over-qualified
    assert cps_rates(people)["underemployment"] == pytest.approx(50)


def test_underemployment_outside_the_us():
    from econdata.derive.labour import _underemployment_from

    # 5% unemployed; extra slack 4% of the extended labour force, of which 3% part-timers
    country_data = {"unemployment": (5.0, False, ""), "extra": (4.0, 3.0, False, "")}
    employed_share = (1 - 0.01) * (1 - 0.05)
    out = _underemployment_from(country_data, "upper_secondary")
    assert out["time_underemployment"][0] == pytest.approx(3 / employed_share)
    assert out["underemployment"][0] == pytest.approx(3 / employed_share)
    country_data["overqualification"] = (20.0, False, "")
    t = 3 / employed_share
    assert _underemployment_from(country_data, "bachelor")["underemployment"][0] == pytest.approx(
        t + 20 - t * 20 / 100
    )
    assert _underemployment_from({"unemployment": (5.0, False, "")}, "bachelor") == {}


def test_cps_education_mapping():
    levels = cps_education(pd.Series([35, 39, 40, 41, 42, 43, 44, 46]))
    assert list(levels) == [
        "below_upper_secondary",
        "upper_secondary",
        "upper_secondary",
        "short_tertiary",
        "short_tertiary",
        "bachelor",
        "master_plus",
        "master_plus",
    ]


def test_annual_from_monthly_fills_only_missing_years():
    cells = pd.DataFrame(
        {
            "iso3": "USA",
            "age_band": "Y15T24",
            "period": ["2025-01", "2025-02", "2026-01"],
            "value": [9.0, 11.0, 8.0],
        }
    )
    out = annual_from_monthly(cells, {("USA", "Y15T24", "2026")}, ["iso3", "age_band"])
    assert list(out["period"]) == ["2025"]
    assert out["value"].iloc[0] == pytest.approx(10.0) and bool(out["estimated"].iloc[0])
    assert "2 monthly values" in out["method"].iloc[0]


# ------------------------------------------------------------------ derivation (Europe)
def long_rows(rows):
    df = pd.DataFrame(
        rows, columns=["iso3", "series", "statistic", "age_band", "category", "unit", "value"]
    )
    return df.assign(year=2025, estimated=False, method=None)


def test_europe_functional_rate_adds_slack_with_education_gap():
    unit = PERCENT_EXTENDED_LABOUR_FORCE
    rows = [
        ("DEU", "lfsa_urgaed", "rate", "20-24", "all", "%", 8.0),
        ("DEU", "lfsa_urgaed", "rate", "25-29", "all", "%", 4.0),
        ("DEU", "lfsa_urgaed", "rate", "25-29", "tertiary", "%", 2.5),
        ("DEU", "lfsa_urgaed", "rate", "20-24", "tertiary", "%", 5.0),
        ("DEU", "lfsi_sla_a", "uemp_pt", "25-54", "all", unit, 2.0),
        ("DEU", "lfsi_sla_a", "seek_navl", "25-54", "all", unit, 9.0),  # not counted
        ("DEU", "lfsi_sla_a", "nseek_avl", "25-54", "all", unit, 1.0),
        # counts (thousands) + slack %: extended labour force = 100 / 10% = 1000
        ("DEU", "lfsa_sup_edu", "slack", "25-74", "all", unit, 10.0),
        ("DEU", "lfsa_sup_edu", "slack", "25-74", "all", "thousand persons", 100.0),
        ("DEU", "lfsa_sup_edu", "uemp_pt", "25-74", "all", "thousand persons", 30.0),
        ("DEU", "lfsa_sup_edu", "nseek_avl", "25-74", "all", "thousand persons", 10.0),
        ("DEU", "lfsa_sup_edu", "slack", "25-74", "tertiary", unit, 5.0),
        ("DEU", "lfsa_sup_edu", "slack", "25-74", "tertiary", "thousand persons", 20.0),
        ("DEU", "lfsa_sup_edu", "uemp_pt", "25-74", "tertiary", "thousand persons", 6.0),
        ("DEU", "lfsa_sup_edu", "nseek_avl", "25-74", "tertiary", "thousand persons", 2.0),
        ("DEU", "lfsa_eoqgan", "rate", "20-34", "tertiary", "%", 20.0),
        ("DEU", "DF_LSO_NEAC_UNEMP", "rate", "25-34", "tertiary", "%", 4.0),
        ("DEU", "DF_LSO_NEAC_UNEMP", "rate", "25-34", "bachelor", "%", 5.0),
    ]
    lookup = _LabourLookup(long_rows(rows))
    cell_25 = _cell_europe(lookup, "DEU", "DEU", 2025, "25-29", "all")
    assert cell_25["unemployment"][0] == 4.0
    assert cell_25["extra"][:2] == (pytest.approx(3.0), pytest.approx(2.0))  # SEEK_NAVL left out
    t = _cell_europe(lookup, "DEU", "DEU", 2025, "25-29", "tertiary")
    assert t["extra"][0] == pytest.approx(3.0 * 2.0 / 4.0)  # x education gap
    assert "extra" not in _cell_europe(lookup, "DEU", "DEU", 2025, "20-24", "all")
    assert (
        _cell_europe(lookup, "DEU", "DEU", 2025, "20-24", "tertiary")["overqualification"][0]
        == 20.0
    )
    cell_20 = _cell_europe(lookup, "DEU", "DEU", 2025, "20-24", "bachelor")
    assert cell_20["unemployment"][0] == pytest.approx(5.0 * 5.0 / 4.0)  # x EAG degree split
    assert cell_20["unemployment"][1]  # flagged estimate
    # assembled: 20-24 slack = 25-29 slack x (8 / 4) - not the student-heavy 15-24 data
    df = derive_labour_market(long_rows(rows), None)
    functional = df[(df.iso3 == "DEU") & (df.indicator == "functional")].set_index(
        ["age_band", "education"]
    )["value"]
    assert functional[("25-29", "all")] == pytest.approx(7.0)
    assert functional[("20-24", "all")] == pytest.approx(8.0 + 3.0 * 2.0)


def test_europe_slack_before_2021_moves_with_all_ages_slack():
    unit = PERCENT_EXTENDED_LABOUR_FORCE
    rows = [("DEU", "lfsa_urgaed", "rate", "25-29", "all", "%", 4.0, y) for y in (2019, 2021)] + [
        ("DEU", "lfsi_sla_a", "uemp_pt", "25-54", "all", unit, 2.0, 2021),
        ("DEU", "lfsi_sla_a", "nseek_avl", "25-54", "all", unit, 1.0, 2021),
        ("DEU", "lfsi_sla_a", "uemp_pt", "15-74", "all", unit, 4.0, 2021),
        ("DEU", "lfsi_sla_a", "nseek_avl", "15-74", "all", unit, 2.0, 2021),
        ("DEU", "lfsi_sla_a", "uemp_pt", "15-74", "all", unit, 6.0, 2019),  # 1.5x
        ("DEU", "lfsi_sla_a", "nseek_avl", "15-74", "all", unit, 1.0, 2019),  # 0.5x
    ]
    df = pd.DataFrame(
        rows,
        columns=["iso3", "series", "statistic", "age_band", "category", "unit", "value", "year"],
    ).assign(estimated=False, method=None)
    lookup = _LabourLookup(df)
    assert not _cell_europe(lookup, "DEU", "DEU", 2021, "25-29", "all")["extra"][2]
    x = _cell_europe(lookup, "DEU", "DEU", 2019, "25-29", "all")["extra"]
    assert x[:2] == (pytest.approx(2.0 * 1.5 + 1.0 * 0.5), pytest.approx(3.0))
    assert x[2] and "2021" in x[3]  # an estimate, saying from what


def test_education_pay_is_relative_to_employment_weighted_mean():
    rows = []
    for level, relative, share in [
        ("below_upper_secondary", 80, 10),
        ("upper_secondary", 100, 50),
        ("bachelor", 150, 40),
    ]:
        rows += [
            (
                "DEU",
                "DF_LSO_EARN_REL_UPPER",
                "index_upper_secondary_100",
                "25-34",
                level,
                "x",
                relative,
            ),
            ("DEU", "DF_LSO_NEAC_DISTR_EA", "share", "25-34", level, "%", share),
            ("DEU", "DF_LSO_NEAC_EMP", "rate", "25-34", level, "%", 100),
        ]
    df = derive_education_pay(long_rows(rows), None)
    factors = df[df["iso3"] == "DEU"].set_index("education")["factor"]
    mean = (80 * 10 + 100 * 50 + 150 * 40) / 100
    assert factors["bachelor"] == pytest.approx(150 / mean, abs=1e-3)
    assert set(df[df["iso3"] == "CYP"]["education"]) >= {"bachelor"}  # EU-median fallback


# ------------------------------------------------------------------ engine
def labour_country(**options):
    labour = {
        ("unemployment", "20-24", "all"): Sourced(10.0, "%"),
        ("unemployment", "20-24", "bachelor"): Sourced(4.0, "%"),
        ("unemployment", "25-29", "bachelor"): Sourced(3.0, "%"),
    }
    pay = {("bachelor", "25-34"): 1.3, ("bachelor", "35-44"): 1.5, ("bachelor", "55-64"): 1.5}
    return country(labour=labour, pay_by_education=pay, **options)


def test_age_band_and_rate_lookup():
    assert [age_band(age) for age in (19, 24, 25, 29, 30, 34, 35, 60)] == [
        "20-24",
        "20-24",
        "25-29",
        "25-29",
        "30-34",
        "30-34",
        "25-64",
        "25-64",
    ]
    country_data = labour_country()
    assert unemployment_rate_for(country_data, 23, "bachelor")[0] == 4.0
    assert unemployment_rate_for(country_data, 23, None)[0] == 10.0
    assert unemployment_rate_for(country_data, 40, "bachelor")[0] is None  # -> country fallback


def test_education_pay_factor_interpolates_by_age():
    country_data = labour_country()
    assert pay_factor_for_education(country_data, "bachelor", 23) == pytest.approx(1.3)
    assert pay_factor_for_education(country_data, "bachelor", 35) == pytest.approx(1.4)
    assert pay_factor_for_education(country_data, None, 35) == 1.0
    assert pay_factor_for_education(country_data, "master_plus", 35) == 1.0  # no data -> neutral


def test_degree_raises_pay_and_lowers_unemployment_cost():
    country_data = labour_country()
    base = simulate(plan(earners=(Earner(23), Earner(23))), country_data).years
    grad = simulate(
        plan(earners=(Earner(23, education="bachelor"), Earner(23, education="bachelor"))),
        country_data,
    ).years
    assert grad["gross"].iloc[0] == pytest.approx(1.3 * base["gross"].iloc[0], rel=1e-6)
    off = simulate(
        plan(earners=(Earner(23, education="bachelor"),) * 2, education_pay=False), country_data
    ).years
    assert off["gross"].iloc[0] == pytest.approx(base["gross"].iloc[0])
    # same pay, 4% instead of 10% unemployment risk
    assert off["unemployment_risk_cost"].iloc[0] < 0.5 * base["unemployment_risk_cost"].iloc[0]


# ------------------------------------------------------------------ US gap fills
def test_us_cpi_and_saving_gap_fill(monkeypatch):
    months = [
        f"{y}-{month:02d}-01"
        for y in (2024, 2025)
        for month in range(1, 13)
        if (y, month) != (2025, 10)
    ]  # Oct 2025 never collected
    fake = lambda fetcher, series_id: pd.DataFrame(  # noqa: E731
        {"date": months, "value": [100.0 if date < "2025" else 103.0 for date in months]}
    )
    monkeypatch.setattr(econdata.clients, "fred", fake)
    world_bank = frame(
        pd.DataFrame({"iso3": ["USA"], "period": ["2024"], "value": [150.0]}),
        measure="price_level",
        statistic="cpi_index",
        frequency="A",
        source="World Bank WDI",
    )
    fill = cpi_us_gap_fill(None, world_bank)
    assert list(fill["year"]) == [2025] and fill["value"].iloc[0] == pytest.approx(154.5)
    assert bool(fill["estimated"].iloc[0]) and "11 months" in fill["method"].iloc[0]
    saving = saving_us_gap_fill(None, world_bank.assign(value=5.0))
    assert saving["value"].iloc[0] == pytest.approx(5.0 * 103 / 100)
