"""Backtests against what actually happened, the calibration they set, and the pieces that
make every country run the same model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_engine import country, plan

from econsim.career import STATES
from econsim.engine import simulate
from econsim.history import from_table
from econsim.model import Earner
from econsim.tax import eitc


# ------------------------------------------------------------------ US EITC (2026)
def test_eitc_2026_schedule():
    assert eitc(18_290, 2, True) == pytest.approx(7316, abs=1)  # plateau
    assert eitc(65_899, 2, True) == pytest.approx(0, abs=1)  # completed phase-out
    assert eitc(58_863, 1, True) == pytest.approx(0, abs=1)
    assert eitc(26_820, 0, True) == pytest.approx(0, abs=1)
    assert eitc(40_000, 1, False) < eitc(40_000, 1, True)  # joint filers later


# ------------------------------------------------------------------ history
def history_table():
    rows = []
    for y in range(2000, 2026):
        k = y - 2000
        for series, value in (
            ("cpi", 100 * 1.02**k),
            ("wage", 20 * 1.03**k),
            ("hpi", 100 * 1.05**k),
            ("rent", 100 * 1.03**k),
            ("mortgage30", 6.0),
            ("y10", 4.0),
            ("equity_return", 10.0),
            ("tbill_return", 2.0),
            ("tbill3m", 2.0),
            ("unemployment", 5.0),
            ("cpi:groceries", 100 * 1.01**k),
        ):
            rows.append({"series": series, "year": y, "value": value})
    return pd.DataFrame(rows)


def test_history_drives_the_simulation():
    history = from_table(history_table(), 2010, 2025)
    assert history.inflation[0] == pytest.approx(0.02)
    assert history.wage_real[0] == pytest.approx(1.03 / 1.02 - 1)
    assert history.cpi_level == pytest.approx(1.02**-15)
    custom_plan = plan(start_year=2010, horizon_age=40)
    y = simulate(custom_plan, country(), history=history).years
    assert y["price_factor"].iloc[5] == pytest.approx(1.02**5)
    # groceries fall 1%/yr vs all prices: their line does too
    year0 = simulate(custom_plan, country()).years
    assert (y["budget:groceries"] / y["price_factor"]).iloc[10] < (
        year0["budget:groceries"] / year0["price_factor"]
    ).iloc[10]


def test_the_outlook_carries_home_price_trends_only_so_far():
    """A household extrapolates the last 10 years' real rise in home prices and rents for
    as long, then expects them to keep pace with inflation (a boom is not forever)."""
    expected = from_table(history_table(), 2010, 2025).expected(40)
    rise = 1.05 / 1.02 - 1
    assert expected.home_real[0] == pytest.approx(rise, rel=0.05)
    assert expected.home_real[9] == pytest.approx(rise, rel=0.05)
    assert expected.home_real[10] == 0.0 and expected.rent_real[-1] == 0.0
    assert expected.wage_real[-1] == pytest.approx(expected.wage_real[0])


def test_the_plan_sees_given_pay_at_the_prices_it_expected():
    """Backtests give pay in each year's money; the plan, expecting other inflation (8%
    a year, as in the decade before), counts on the same real pay - not on pay shrinking
    by the gap to the 2% that came."""
    from econsim.engine import _Simulation

    table = history_table()
    table.loc[table["series"] == "cpi", "value"] = [
        100 * (1.08 ** min(y - 2000, 10)) * 1.02 ** max(y - 2010, 0) for y in range(2000, 2026)
    ]
    history = from_table(table, 2010, 2025)
    earner = Earner(30, pay_path=tuple(50_000.0 * 1.02**t for t in range(15)))
    simulation = _Simulation(
        plan(
            start_year=2010,
            horizon_age=44,
            earners=(earner, Earner(30, works=False)),
            consumption="life_cycle",
        ),
        country(),
        None,
        history,
    )
    expected = simulation.expected_income[:15]
    assert 0.8 < expected[-1] / expected[0] < 1.25


def test_a_missing_year_in_a_price_series_is_harmless():
    t = history_table()
    t = t[~((t["series"] == "cpi:groceries") & (t["year"] == 2025))]  # the latest missing
    history = from_table(t, 2010, 2026)
    assert (
        history.relative_price_level["groceries"] == history.relative_price_level["groceries"]
    )  # not NaN
    assert all(value == value for value in history.relative_price["groceries"])
    y = simulate(plan(start_year=2010, horizon_age=40), country(), history=history).years
    assert y["expenses_total"].iloc[0] > 0 and y["liquid"].notna().all()


def test_pay_path_overrides_profile():
    earner = Earner(30, pay_path=tuple(50_000.0 * 1.1**t for t in range(40)))
    y = simulate(plan(earners=(earner, Earner(30, works=False))), country()).years
    assert y["gross1"].iloc[3] == pytest.approx(50_000 * 1.1**3)


def test_owned_homes_follow_the_index():
    custom_plan = plan(
        buy_house_age=29,
        starting_savings=150_000,
        home_real_appreciation=0.0,
        home_outlook="incomes",
        real_wage_growth=0.0,
        horizon_age=60,
    )
    y = simulate(custom_plan, country()).years
    value = y["home_value"] / y["price_factor"]
    i = int(y.index[y["owned"]][0])
    # flat real prices: the home keeps its real value (the index includes its ageing)
    assert value.iloc[i + 15] == pytest.approx(value.iloc[i + 1], rel=0.02)


# ------------------------------------------------------------------ against real data
@pytest.fixture(scope="module")
def store():
    from econsim.data import DataStore

    store = DataStore()
    if not (store.folder / "scf_households.csv").exists() or store.cohort.empty:
        pytest.skip("backtest data not built")
    return store


def test_every_country_runs_the_same_career_model(store):
    for iso3, _ in store.countries():
        country_data = store.country(iso3)
        assert country_data.career is not None, iso3
        mix = country_data.career.mix_at(23, "bachelor")
        assert mix.sum() == pytest.approx(1) and (mix >= 0).all(), iso3
        result = simulate(
            plan(
                country=iso3,
                earners=(Earner(23, education="bachelor"), Earner(23, education="bachelor")),
                us_citizens=False,
            ),
            country_data,
        )
        assert "P1 situation now" in result.inputs, iso3
        assert result.career and len(result.career[0].mix[0]) == len(STATES), iso3


def test_typical_households_hold_more_in_the_bank(store):
    portfolio = store.portfolio.set_index("iso3")
    assert (portfolio["deposit_share_typical"] >= portfolio["deposit_share"] - 1e-9).mean() > 0.9
    assert (portfolio["equity_share_typical"] <= portfolio["equity_share"] + 1e-9).mean() > 0.9


def test_richer_couples_save_a_larger_share(store):
    """Spending follows income in proportion below the survey couple's income and less
    above it: the saving rate rises with income above the middle."""
    from econsim.model import Plan

    country_data, us_values = store.country("USA"), store.us_params()

    def rate(percent, **options):
        custom_plan = Plan(
            "USA",
            (Earner(35, percent), Earner(35, percent)),
            horizon_age=40,
            buy_house_age=None,
            child_ages=(None, None),
            **options,
        )
        result = simulate(custom_plan, country_data, us_values).years.iloc[2]
        return result["saving"] / result["net_income"]

    # the life-cycle plan: richer couples save a larger share (their pension replaces
    # less of their pay)
    assert rate("p90") > rate("median")
    # spending set by the budget: below-the-middle elasticity 1, 0.4 above it
    assert rate("p90", consumption="budget") > rate("median", consumption="budget") + 0.05
    # one elasticity for all incomes (the old model): the top saves less
    assert (
        rate("p90", consumption="budget", budget_elasticity_high=1.0)
        < rate("p90", consumption="budget") - 0.05
    )


def test_portfolio_moves_toward_the_sector_as_savings_grow(store):
    from econsim.model import Plan

    country_data, us_values = store.country("USA"), store.us_params()

    def share(**options):
        custom_plan = Plan(
            "USA",
            (Earner(45), Earner(45)),
            horizon_age=48,
            buy_house_age=None,
            starting_savings=1_500_000.0,
            **options,
        )
        y = simulate(custom_plan, country_data, us_values).years
        return (y["invest"] / y["liquid"]).iloc[1]

    assert share() > share(portfolio_wealth_k=0.0) + 0.05


def test_backtest_wealth_and_ownership(store):
    """SCF couples started in past waves, run through what happened, against the same
    birth years later (small sample here; the full one is in the README)."""
    from econsim.backtest import Backtest, score

    backtest = Backtest(store)
    country_data = backtest.compare(
        backtest.run(sample=600, waves=(2010, 2016), workers=12), min_model=15
    )
    assert len(country_data) >= 10
    scores = score(country_data)
    # years of the cohort's median wages: the US saves too much, by about 1.2 (README,
    # Known limitations: the survey's wealth leaves out businesses and other property);
    # this guards against it getting worse
    assert abs(scores["wealth_bias"]) < 1.0
    # ownership about 5 points short (README, Known limitations); this guards against it
    # getting worse
    assert abs(scores["own_bias_pp"]) < 12
    # the spread within each generation, not only its middle
    for k in ("p25", "p75", "low", "high"):
        assert country_data[f"{k}_err"].notna().mean() > 0.9, k
    assert abs(scores["p75_bias"]) < 2.5 and abs(scores["high_bias"]) < 2.0


# ------------------------------------------------------------------ Europe: HFCS tables
def test_hfcs_pdf_parser():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import hfcs_tables

    page = (
        " Table A3 Net wealth medians - breakdowns\n"
        "                       euro\n"
        "                       area     BE     DE     ES     FR\n"
        "Age of RP     16-34    21.2   69.1   16.3   N      22.4\n"
        "                        (2.4)  (13.4)  (2.7)  (7.6)  (2.7)\n"
        "              35-44    86.8  173.8 <0.1   82.7   84.0\n"
    )
    rows = pd.DataFrame(hfcs_tables.parse_tables([page], 2021))
    value = rows.set_index(["iso3", "row"])["value"]
    assert value[("DEU", "16-34")] == 16.3 and value[("EA", "35-44")] == 86.8
    assert np.isnan(value[("ESP", "16-34")]) and value[("DEU", "35-44")] == 0.0
    assert rows.set_index(["iso3", "row"])["se"][("BEL", "16-34")] == 13.4


def test_hfcs_tables_compiled():
    from pathlib import Path

    t = pd.read_csv(Path(__file__).resolve().parents[1] / "reference" / "hfcs_tables.csv")
    assert set(t["wave"]) == {2010, 2014, 2017, 2021}
    net_worth_rows = t[(t["table"] == "A3") & (t["group"] == "Age of RP")].set_index(
        ["wave", "iso3", "row"]
    )["value"]
    assert (
        net_worth_rows[(2021, "DEU", "16-34")] == 16.3
        and net_worth_rows[(2010, "ESP", "16-34")] == 72.3
    )
    reference = t[(t["table"] == "REF") & (t["indicator"] == "fieldwork_mid")]
    assert reference.groupby("wave")["iso3"].nunique().min() >= 15


def test_synthetic_population_matches_the_survey():
    from pathlib import Path

    from econsim.backtest_eu import Tables, population

    t = pd.read_csv(Path(__file__).resolve().parents[1] / "reference" / "hfcs_tables.csv")
    tables = Tables(t, "DEU")
    for wave in (2010, 2021):
        couples = population(tables, wave, 40)
        assert couples.attrs["start_nw_fit"] == pytest.approx(couples.attrs["nw"], rel=0.02)
        owners = couples.loc[couples["own"], "w"].sum()
        assert owners == pytest.approx(tables.at("B3", wave, 40, log=False) / 100, abs=0.01)


def test_scf_waves_in_their_own_dollars(store):
    households = pd.read_csv(store.folder / "scf_households.csv")
    median = households.groupby("year")["income"].median()
    assert median[2004] < 0.75 * median[2025]  # not all in 2025 dollars


def test_eu_history_and_starting_wealth(store):
    from econsim.engine import simulate
    from econsim.model import Plan

    history = pd.read_csv(store.folder / "eu_history.csv")
    history = from_table(history, 2012, 2025, iso3="ESP")
    assert (
        "groceries" in history.relative_price and history.home_real[0] < 0
    )  # Spain's prices still falling
    result = simulate(Plan("DEU", (Earner(40), Earner(40)), horizon_age=42), store.country("DEU"))
    assert "HFCS" in result.inputs["starting_savings"]["source"]
    assert result.inputs["home_value_now"]["value"] > 100_000


def test_table_backtest_europe_and_its_us_check(store):
    """The same table method on the US agrees with the household backtest; Europe's
    cells are scored like the US's (small run here; the full one is in the README)."""
    from econsim import backtest_eu as BE

    simulated, tables = BE.run(store, BE.load_tables(store), ["DEU", "FRA"], workers=12)
    scores = BE.score(BE.compare(simulated, tables))
    assert scores["cells"] >= 20 and abs(scores["wealth_bias"]) < 1.0
    assert abs(scores["own_bias_pp"]) < 12


def test_couples_have_the_children_their_cohort_had():
    """Births are drawn so that a cohort's couples go from the share with children the
    survey found at the start to the share it found later."""
    import numpy as np
    import pandas as pd

    from econsim.backtest import CohortChildren

    rows = []
    for wave, share in ((2000, 0.2), (2010, 0.8)):
        for k in range(200):
            rows.append(
                {
                    "year": wave,
                    "age": 30 + (wave - 2000),
                    "edcl": 4,
                    "type": "couple",
                    "kids": 1 if k < share * 200 else 0,
                    "wgt": 1.0,
                }
            )
    cohort = CohortChildren(pd.DataFrame(rows))
    random = np.random.default_rng(0)
    draws = [cohort.births_drawn(random, "degree", 2000, 30, 0, 20) for _ in range(4000)]
    by_2010 = np.mean([bool(births) and births[0] <= 40 for births in draws])
    assert by_2010 == pytest.approx((0.8 - 0.2) / (1 - 0.2), abs=0.03)
    assert all(age <= 45 for births in draws for age in births)
    assert cohort.births_drawn(random, "degree", 2000, 30, 2, 20) == []  # two already
