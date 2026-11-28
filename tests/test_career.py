"""Careers from today's job market (US CPS), inflation path, cost trends, survey gap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_engine import country, plan

from econdata.sources.labour import cps_career_state
from econsim.career import JOB_TYPE_SWITCH, STATES, CareerData, career_path
from econsim.engine import simulate
from econsim.model import Earner


# ------------------------------------------------------------------ CPS classification
def test_cps_career_state_order():
    table = pd.DataFrame(
        {
            "PEMLR": [1, 1, 1, 3, 7, 1, 5],
            "PRDISC": [-1, -1, -1, -1, 1, -1, -1],
            "PEHRUSL1": [40, 40, 20, -1, -1, 40, -1],
            "PRWKSTAT": [2, 2, 6, 11, 1, 2, 1],
            "PRMJOCC1": [2, 5, 2, -1, -1, 2, -1],
            "PTIO1OCD": [1020, 4760, 1020, -1, -1, 1020, -1],
            "PESCHENR": [-1, -1, -1, -1, -1, 1, -1],
        }
    )
    assert list(cps_career_state(table)) == [
        "FT_grad",
        "FT_nongrad",
        "PT",
        "U",
        "U",
        "student",
        "NILF",
    ]


# ------------------------------------------------------------------ career paths
def career_table(pay=(5000.0, 3500.0, 1800.0)):
    rows = []
    for band in ("20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64"):
        for state_rules, value in zip(STATES, (0.5, 0.25, 0.15, 0.10)):
            rows.append(
                dict(
                    kind="share",
                    window="current",
                    age_band=band,
                    education="bachelor",
                    state=state_rules,
                    value=value,
                    n=500,
                )
            )
        for state_rules, base in zip(STATES[:3], pay):
            for quantile, factor in zip((10, 25, 50, 75, 90), (0.6, 0.8, 1.0, 1.25, 1.6)):
                rows.append(
                    dict(
                        kind="earn",
                        window="current",
                        age_band=band,
                        education="bachelor",
                        state=state_rules,
                        q=quantile,
                        value=base * factor,
                        n=200,
                    )
                )
    transitions = {
        "FT_grad": (0.8, 0.15, 0.03, 0.02),
        "FT_nongrad": (0.4, 0.5, 0.05, 0.05),
        "PT": (0.2, 0.3, 0.45, 0.05),
        "U": (0.3, 0.2, 0.2, 0.3),
    }
    for age_band in ("20-24", "25-29", "30-34", "35-44", "45-54", "55-64"):
        for start, paths in transitions.items():
            for later, probability in zip(STATES, paths):
                rows.append(
                    dict(
                        kind="trans",
                        window="current",
                        age_band=age_band,
                        education="bachelor",
                        state=start,
                        to_state=later,
                        value=probability,
                        n=500,
                    )
                )
        rows.append(
            dict(
                kind="growth",
                window="current",
                age_band=age_band,
                education="degree",
                value=6.0 if age_band == "20-24" else 3.0,
                n=500,
            )
        )
    rows.append(
        dict(
            kind="agg_growth", window="current", age_band="total", education="all", value=3.0, n=12
        )
    )
    t = pd.DataFrame(rows)
    t["from"], t["to"] = "2025-10", "2026-09"
    for country_data in ("q", "to_state"):
        if country_data not in t:
            t[country_data] = None
    return CareerData.from_table(t)


def test_career_starts_from_todays_mix_and_situation():
    country_data = career_table()
    career = career_path(country_data, 23, "bachelor", 10)
    assert career.mix[0] == pytest.approx(
        {"FT_grad": 0.5, "FT_nongrad": 0.25, "PT": 0.15, "U": 0.10}
    )
    assert career.unemployment[0] == pytest.approx(0.10)
    # pay when working = today's medians weighted by the working situations
    assert career.pay[0] / 12 == pytest.approx((0.5 * 5000 + 0.25 * 3500 + 0.15 * 1800) / 0.9)
    part_time = career_path(country_data, 23, "bachelor", 10, job="PT", pay_now=1800 * 0.8)
    assert part_time.quantile == pytest.approx(25) and part_time.pay[0] / 12 == pytest.approx(1440)
    # the difference to today's mix closes as people move: M + (start - M) @ moves
    moves = np.array([0.5, 0.25, 0.15, 0.10])
    deviation = (np.array([0, 0, 1.0, 0]) - moves) @ country_data.moves(23, "bachelor")
    assert part_time.mix[0]["PT"] == 1.0 and part_time.mix[1]["PT"] == pytest.approx(
        moves[2] + deviation[2]
    )
    assert part_time.mix[9]["PT"] == pytest.approx(0.15, abs=0.05)  # back toward the mix
    assert career.mix[5] == pytest.approx(career.mix[0])  # default: today's mix


def test_job_type_switching_is_sticky_and_raises_follow_age():
    country_data = career_table()
    transitions = country_data.moves(30, "bachelor")
    assert transitions[1, 0] + transitions[0, 1] == pytest.approx(JOB_TYPE_SWITCH)
    assert transitions[1, 0] / transitions[0, 1] == pytest.approx(0.4 / 0.15)  # ratio kept
    assert np.allclose(transitions.sum(axis=1), 1)
    # raises beyond the economy: 1.06 / 1.03 at 20-24, then 1.03 / 1.03 = none
    assert country_data.raise_beyond_economy(23, "bachelor") == pytest.approx(
        (1.06 / 1.03 - 1) * 100
    )
    assert country_data.raise_beyond_economy(40, "bachelor") == pytest.approx(0.0)


def test_engine_uses_the_career_path():
    country_data = country(career=career_table())
    custom_plan = plan(
        earners=(
            Earner(23, education="bachelor", job="FT_nongrad", pay_now=3000),
            Earner(23, education="bachelor"),
        ),
        unemployment_risk=True,
    )
    result = simulate(custom_plan, country_data)
    y = result.years
    assert y["gross1"].iloc[0] == pytest.approx(3000 * 12)
    assert "P1 situation now" in result.inputs
    off = simulate(
        plan(
            earners=(
                Earner(23, education="bachelor", job="FT_nongrad", pay_now=3000),
                Earner(23, education="bachelor"),
            ),
            career_model=False,
        ),
        country_data,
    ).years
    assert off["gross1"].iloc[0] == pytest.approx(3000 * 12)  # pay_now sets the level
    assert off["gross1"].iloc[5] != pytest.approx(y["gross1"].iloc[5])


# ------------------------------------------------------------------ prices
def test_inflation_path_and_cost_trends():
    country_data = country(
        inflation_outlook={
            "inflation_5y": (3.0, "2026-11", "t"),
            "inflation_5y5y": (2.0, "2026-11", "t"),
        },
        price_trends={"groceries": (2.0, "2015-2025", "t")},
    )
    y = simulate(plan(inflation=None, horizon_age=60), country_data).years
    profile = y["price_factor"]
    assert profile.iloc[5] == pytest.approx(1.03**5)
    assert profile.iloc[8] == pytest.approx(1.03**5 * 1.02**3)
    flat = simulate(plan(inflation=None, horizon_age=60, price_outlook="flat"), country_data).years
    result = y["budget:groceries"] / flat["budget:groceries"]
    assert result.iloc[10] == pytest.approx(1.02**10, rel=1e-6)
    assert result.iloc[20] == pytest.approx(1.02**10, rel=1e-6)


def test_survey_gap_added_back_in_full_by_default():
    coverage = {"groceries": 1.44}
    before = simulate(plan(), country(budget_coverage=coverage)).years
    after = simulate(plan(survey_correction=0.0), country(budget_coverage=coverage)).years
    assert before["budget:groceries"].iloc[0] == pytest.approx(
        1.44 * after["budget:groceries"].iloc[0]
    )
