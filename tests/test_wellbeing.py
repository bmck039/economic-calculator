"""The wellbeing sources (econdata.sources.wellbeing), on canned responses."""

from __future__ import annotations

import json

import pytest

from econdata.sources import wellbeing


class CannedFetcher:
    """Answers each URL with a fixed body."""

    def __init__(self, bodies: dict[str, bytes]):
        self.bodies = bodies

    def get(self, url, params=None, **options) -> bytes:
        return self.bodies[url]


def test_happiness_keeps_the_simulated_countries():
    body = b"entity,code,year,cantril_ladder_score\nGermany,DEU,2023,6.7\nKenya,KEN,2023,4.5\n"
    rows = wellbeing.happiness_world_report(CannedFetcher({wellbeing.HAPPINESS_CSV: body}), None)
    assert list(rows["iso3"]) == ["DEU"] and rows["value"].iloc[0] == pytest.approx(6.7)
    assert set(rows["statistic"]) == {"life_evaluation"}


def test_poverty_is_the_national_share_below_the_prosperity_line():
    body = (
        b"country_code,reporting_year,reporting_level,headcount\n"
        b"USA,2022,national,0.112\nUSA,2022,urban,0.09\nCHN,2022,national,0.5\n"
    )
    rows = wellbeing.poverty_prosperity_line(CannedFetcher({wellbeing.PIP_API: body}), None)
    assert list(rows["iso3"]) == ["USA"]
    assert rows["value"].iloc[0] == pytest.approx(11.2)  # % of people
    assert "$28" in rows["method"].iloc[0]


def test_us_overdose_deaths_join_the_three_cdc_sources():
    history = json.dumps([{"year": "2018", "usageadjrate": "20.7"}]).encode()
    recent = json.dumps(
        [
            {"year_and_quarter": "2023 Q4", "rate_overall": "31.3"},
            {"year_and_quarter": "2024 Q2", "rate_overall": "28.0"},
        ]
    ).encode()
    fetcher = CannedFetcher({wellbeing.OVERDOSE_HISTORY: history, wellbeing.CDC_MORTALITY: recent})
    rows = wellbeing.addiction_deaths_us(fetcher, None)
    by_year = dict(zip(rows["period"].astype(int), rows["value"]))
    assert by_year[2018] == pytest.approx(20.7)
    assert by_year[2021] == wellbeing.OVERDOSE_DATA_BRIEF[2021]  # between the data sets
    assert by_year[2023] == pytest.approx(31.3) and 2024 not in by_year  # full years only
