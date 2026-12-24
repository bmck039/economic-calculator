"""Government debt burden, jobs against job seekers, job finding and the cost-of-living
index (econdata), on small hand-made tables."""

from __future__ import annotations

import pandas as pd
import pytest

from econdata.derive.context import DeriveContext
from econdata.derive.cost_of_living import cost_of_living_index
from econdata.derive.labour import _job_finding_cells, job_market_tightness
from econdata.derive.macro import public_debt_burden
from econdata.sources.hiring import matched_three_months_later
from econdata.tidy import TIDY_COLUMNS, frame


def tidy(measure: str, rows: list[dict], **constants) -> pd.DataFrame:
    return frame(pd.DataFrame(rows), measure=measure, **constants)


def context_of(*parts: pd.DataFrame) -> DeriveContext:
    long = pd.concat(parts, ignore_index=True)[TIDY_COLUMNS]
    long["estimated"] = long["estimated"].fillna(False).astype(bool)
    return DeriveContext(long, pd.DataFrame(columns=["iso3", "item", "value"]))


def public_finance(year: int, **values: float) -> list[dict]:
    return [
        {"iso3": "USA", "period": str(year), "statistic": statistic, "value": value}
        for statistic, value in values.items()
    ]


def test_fiscal_gap_is_the_deficit_beyond_what_growth_absorbs():
    rows = []
    for year in range(2020, 2026):  # 4% nominal growth every year (real 2%, inflation ~2%)
        rows += public_finance(
            year,
            net_debt=100.0,
            primary_balance=-3.0,
            overall_balance=-6.0,
            revenue=30.0,
            real_gdp_growth=2.0,
            inflation=100 * (1.04 / 1.02 - 1),
        )
    burden = public_debt_burden(context_of(tidy("public_finance", rows)))
    latest = burden[burden["year"] == 2025].set_index("indicator")["value"]
    assert latest["interest_share_of_revenue"] == pytest.approx(10.0)  # 3 / 30
    # debt 100% of GDP, 4% growth: a deficit of 100 x 0.04 / 1.04 = 3.85% holds it steady
    assert latest["fiscal_gap"] == pytest.approx(6.0 - 100 * 0.04 / 1.04)


def test_fiscal_gap_uses_gross_debt_where_net_is_not_reported():
    rows = []
    for year in range(2020, 2026):
        rows += public_finance(
            year,
            gross_debt=50.0,
            primary_balance=0.0,
            overall_balance=-2.0,
            revenue=40.0,
            real_gdp_growth=0.0,
            inflation=4.0,
        )
    burden = public_debt_burden(context_of(tidy("public_finance", rows)))
    gap = burden[(burden["year"] == 2025) & (burden["indicator"] == "fiscal_gap")]
    assert gap["value"].iloc[0] == pytest.approx(2.0 - 50 * 0.04 / 1.04)


def test_jobs_per_person_counts_filled_and_open_jobs_against_everyone_who_wants_one():
    vacancies = tidy(
        "job_vacancies",
        [{"iso3": "USA", "period": "2025", "value": 7000.0}],
        statistic="count",
    )
    people = tidy(
        "labour_force_count",
        [
            {"iso3": "USA", "period": "2025", "statistic": "emp", "value": 160000.0},
            {"iso3": "USA", "period": "2025", "statistic": "une", "value": 7000.0},
            {
                "iso3": "USA",
                "period": "2025",
                "statistic": "potential_labour_force",
                "value": 1500.0,
            },
        ],
    )
    tightness = job_market_tightness(context_of(vacancies, people)).set_index("indicator")
    assert tightness.loc["open_jobs_per_unemployed", "value"] == pytest.approx(1.0)
    assert tightness.loc["jobs_per_100_wanting_work", "value"] == pytest.approx(
        100 * 167000 / 168500
    )


def test_european_employment_comes_from_the_extended_labour_force():
    slack = tidy(
        "labour_slack",
        [  # 300 unemployed = 5% of an extended labour force of 6000
            {"statistic": "une", "unit": "thousand persons", "value": 300.0},
            {"statistic": "une", "unit": "% of extended labour force", "value": 5.0},
            {"statistic": "seek_navl", "unit": "thousand persons", "value": 50.0},
            {"statistic": "nseek_avl", "unit": "thousand persons", "value": 150.0},
        ],
        iso3="DEU",
        period="2024",
        series="lfsi_sla_a",
        age_band="15-74",
    )
    vacancies = tidy(
        "job_vacancies", [{"iso3": "DEU", "period": "2024", "value": 200.0}], statistic="count"
    )
    tightness = job_market_tightness(context_of(slack, vacancies)).set_index("indicator")
    employed = 6000 - 300 - 50 - 150  # students who cannot start are left out
    assert tightness.loc["jobs_per_100_wanting_work", "value"] == pytest.approx(
        100 * (employed + 200) / (employed + 300 + 150)
    )


def cps_people(rows: list[tuple]) -> pd.DataFrame:
    columns = ["HRHHID", "HRHHID2", "PULINENO", "HRMIS", "PEMLR", "PESEX", "PRTAGE"]
    people = pd.DataFrame(rows, columns=columns)
    return people.assign(PEEDUCA=43, PWCMPWGT=1000.0)


def test_cps_matching_follows_the_unemployed_three_months_on():
    before = cps_people(
        [
            ("1", "a", 1, 1, 3, 1, 23),  # unemployed, interviewed again at month 4
            ("2", "a", 1, 5, 4, 2, 30),  # unemployed, back for month 8
            ("3", "a", 1, 2, 3, 1, 40),  # month 2: three months on it is out of the sample
            ("4", "a", 1, 1, 1, 1, 35),  # employed: not a job seeker
        ]
    )
    after = cps_people(
        [
            ("1", "a", 1, 4, 1, 1, 23),  # found a job
            ("2", "a", 1, 8, 3, 2, 31),  # still looking
            ("4", "a", 1, 4, 1, 1, 35),
        ]
    )
    matched = matched_three_months_later(before, after)
    assert sorted(matched["PEMLR1"]) == [1, 3]


def test_cps_matching_rejects_a_different_person_on_the_same_line():
    before = cps_people([("1", "a", 1, 1, 3, 1, 23)])
    after = cps_people([("1", "a", 1, 4, 1, 2, 51)])  # other sex and age: a new household
    assert matched_three_months_later(before, after).empty


def consumption(rows: dict[tuple[str, str, int], float]) -> pd.DataFrame:
    return tidy(
        "household_consumption",
        [
            {"iso3": "DEU", "statistic": statistic, "category": category, "period": str(year)}
            | {"value": value}
            for (statistic, category, year), value in rows.items()
        ],
    )


def test_housing_spending_per_person_replaces_its_price_index():
    # housing is 30% of spending; its price index rises 2% but spending on it per person
    # 10% (people pushed into better homes); all other prices rise 2%
    spending = {
        ("spending", "TOTAL", 2020): 1000.0,
        ("spending", "TOTAL", 2021): 1050.0,
        ("spending", "CP041", 2020): 300.0,
        ("spending", "CP041", 2021): 330.0,
        ("price_index", "TOTAL", 2020): 100.0,
        ("price_index", "TOTAL", 2021): 102.0,
        ("price_index", "CP041", 2020): 100.0,
        ("price_index", "CP041", 2021): 102.0,
    }
    population = tidy(
        "population",
        [{"iso3": "DEU", "period": str(year), "value": 80.0} for year in (2020, 2021)],
        statistic="persons",
    )
    index = cost_of_living_index(context_of(consumption(spending), population), "DEU")
    inflation = index.set_index("year").loc[2021, "inflation_pct"]
    assert inflation == pytest.approx(100 * (0.3 * 1.10 + 0.7 * 1.02 - 1))


def test_cost_of_living_counts_spending_per_person_not_population_growth():
    spending = {
        ("spending", "TOTAL", 2020): 1000.0,
        ("spending", "TOTAL", 2021): 1100.0,
        ("spending", "CP041", 2020): 300.0,
        ("spending", "CP041", 2021): 330.0,  # +10%, all of it from 10% more people
        ("price_index", "TOTAL", 2020): 100.0,
        ("price_index", "TOTAL", 2021): 100.0,
        ("price_index", "CP041", 2020): 100.0,
        ("price_index", "CP041", 2021): 100.0,
    }
    population = tidy(
        "population",
        [
            {"iso3": "DEU", "period": "2020", "value": 80.0},
            {"iso3": "DEU", "period": "2021", "value": 88.0},
        ],
        statistic="persons",
    )
    index = cost_of_living_index(context_of(consumption(spending), population), "DEU")
    assert index.set_index("year").loc[2021, "inflation_pct"] == pytest.approx(0.0)


def test_smaller_households_are_not_a_higher_price_of_housing():
    """Housing spending per person rises 10% only because the same people now live in 10%
    more (smaller) households: per home, nothing changed."""
    spending = {
        ("spending", "TOTAL", 2020): 1000.0,
        ("spending", "TOTAL", 2021): 1030.0,
        ("spending", "CP041", 2020): 300.0,
        ("spending", "CP041", 2021): 330.0,
        ("price_index", "TOTAL", 2020): 100.0,
        ("price_index", "TOTAL", 2021): 100.0,
        ("price_index", "CP041", 2020): 100.0,
        ("price_index", "CP041", 2021): 100.0,
    }
    population = tidy(
        "population",
        [{"iso3": "DEU", "period": str(year), "value": 80.0} for year in (2020, 2021)],
        statistic="persons",
    )
    households = tidy(
        "private_households",
        [
            {"iso3": "DEU", "period": "2020", "value": 40.0},
            {"iso3": "DEU", "period": "2021", "value": 44.0},
        ],
        statistic="households",
    )
    with_households = cost_of_living_index(
        context_of(consumption(spending), population, households), "DEU"
    ).set_index("year")
    without = cost_of_living_index(context_of(consumption(spending), population), "DEU")
    assert with_households.loc[2021, "inflation_pct"] == pytest.approx(0.0)
    assert without.set_index("year").loc[2021, "inflation_pct"] == pytest.approx(3.0)
    assert "per person" in without.set_index("year").loc[2021, "method"]


def test_a_thin_us_degree_cell_takes_all_graduates_rate():
    job_finding = tidy(
        "job_finding",
        [
            {"age_band": "20-24", "category": "tertiary", "value": 47.0},
            {"age_band": "20-24", "category": "master_plus", "value": 50.0},
        ],
        iso3="USA",
        period="2024",
        unit="% of the unemployed in work 3 months later",
        source="Census/BLS CPS microdata",
        method="4 month pairs",
    )
    cells = pd.DataFrame(_job_finding_cells(job_finding)).set_index("education")
    assert cells.loc["bachelor", "value"] == pytest.approx(47.0)
    assert bool(cells.loc["bachelor", "estimated"])
    assert cells.loc["master_plus", "value"] == pytest.approx(50.0)  # its own sample
