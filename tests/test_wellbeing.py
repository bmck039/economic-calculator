"""The wellbeing sources (econdata.sources.wellbeing), on canned responses."""

from __future__ import annotations

import json

import pytest

from econdata.fetch import FetchError
from econdata.sources import wellbeing


class CannedFetcher:
    """Answers each URL with a fixed body."""

    def __init__(self, bodies: dict[str, bytes]):
        self.bodies = bodies

    def get(self, url, params=None, **options) -> bytes:
        if url not in self.bodies:
            raise FetchError(f"HTTP 404 {url}")
        return self.bodies[url]


def test_happiness_keeps_the_simulated_countries():
    body = b"entity,code,year,cantril_ladder_score\nGermany,DEU,2023,6.7\nKenya,KEN,2023,4.5\n"
    rows = wellbeing.happiness_world_report(CannedFetcher({wellbeing.HAPPINESS_CSV: body}), None)
    assert list(rows["iso3"]) == ["DEU"] and rows["value"].iloc[0] == pytest.approx(6.7)
    assert set(rows["statistic"]) == {"life_evaluation"}


def test_us_poverty_is_the_weighted_share_below_the_supplemental_measure(monkeypatch):
    monkeypatch.setenv("CENSUS_API_KEY", "test")
    survey = b'[["SPM_POOR","MARSUPWT"],\n["1","300"],\n["0","700"],\n["0","1000"]]'
    rows = wellbeing.poverty_us_supplemental(
        CannedFetcher({wellbeing.ASEC.format(y=wellbeing.SPM_FIRST_SURVEY): survey}), None
    )
    assert list(rows["period"].astype(int)) == [wellbeing.SPM_FIRST_SURVEY - 1]  # income year
    assert rows["value"].iloc[0] == pytest.approx(15.0)


def test_canada_joins_the_two_basket_bases_at_their_overlap():
    def series(values):
        points = [{"refPer": f"{year}-01-01", "value": rate} for year, rate in values.items()]
        return json.dumps([{"object": {"vectorDataPoint": points}}]).encode()

    newer = series({2019: None, 2020: 8.0, 2021: 9.0})
    older = series({2019: 10.0, 2020: 4.0, 2021: 4.5})

    class BasketFetcher:
        def get(self, url, params=None, *, label="", **options):
            return newer if label.endswith("2023") else older

    rows = wellbeing.poverty_canada_basket(BasketFetcher(), None)
    by_year = dict(zip(rows["period"].astype(int), rows["value"]))
    assert by_year[2020] == 8.0 and by_year[2019] == pytest.approx(20.0)  # scaled by 2x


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
