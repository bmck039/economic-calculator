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


def test_an_outlook_seen_after_the_history_ends_runs_its_length():
    """A household planning in a year after the recorded history ends still sees rates
    and prices for every year of its plan: the last ones recorded, held."""
    history = from_table(history_table(), 2020, 2025)  # 2020-2025 recorded
    outlook = history.expected_in(8, 40)
    assert len(outlook.mortgage_rate) == 40 and outlook.mortgage_rate[-1] == 6.0
    assert all(len(values) == 40 for values in outlook.relative_price.values())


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


def test_the_plan_expects_pay_it_could_see_not_the_pay_that_came():
    """With an expected path (backtests: its pay then, rising as its older peers' did),
    the plan counts on that, not on the cut its pay later took."""
    from econsim.engine import _Simulation

    history = from_table(history_table(), 2010, 2025)
    came = tuple(50_000.0 * (0.5 if t >= 5 else 1.0) for t in range(15))
    expected = tuple(1.0 for _ in range(15))
    for path, flat in ((None, False), (expected, True)):
        earner = Earner(30, pay_path=came, expected_pay_path=path)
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
        income = simulation.expected_income
        assert (income[8] / income[2] > 0.9) == flat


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
    # years of the cohort's median wages: the US saves too much, by about 0.8 (README,
    # Known limitations); this guards against it getting worse
    assert abs(scores["wealth_bias"]) < 1.0
    # ownership about 2.4 points short (README, Known limitations); this guards against
    # it getting worse
    assert abs(scores["own_bias_pp"]) < 12
    # the spread within each generation, not only its middle
    for k in ("p25", "p75", "low", "high"):
        assert country_data[f"{k}_err"].notna().mean() > 0.9, k
    # the top third by wages about 2.9 years short since survey wealth counts businesses
    # and other property (README, Known limitations); guards against it getting worse
    assert abs(scores["p75_bias"]) < 2.5 and abs(scores["high_bias"]) < 3.5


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
    # where most own, the median household is an owner: renters keep the savings the survey
    # found (fitting the median to owners' homes once left them with none), and some
    # owners own outright, as many as the survey found without debts
    couples = population(Tables(t, "HUN"), 2014, 30)
    renters, owners = couples[~couples["own"]], couples[couples["own"]]
    assert (renters["fin"] == renters["fin0"]).all() and (renters["fin"] > 0).all()
    outright = owners.loc[owners["mort"] == 0, "w"].sum() / owners["w"].sum()
    assert 0 < outright < 1


def test_a_cells_owners_sell_as_often_as_the_chances_say():
    """Each owner sells as often as its chance; weighted, a cell's owners sell about that
    often between them (owners of very different weights, as a cell's are)."""
    from econsim.backtest_eu import owner_exit_phases

    owns = [True, True, False] * 5
    weights = [0.15, 0.01, 0.04] * 5
    chance = 0.1  # five years at 2% a year: a sale once the phase passes 0.9
    sold_shares, first_owner_sold = [], []
    for cell in range(400):
        phases = owner_exit_phases(owns, weights, seed=(2014, 40, cell))
        assert all(phase == 0.0 for phase, own in zip(phases, owns) if not own)
        sold = [own and phase + chance >= 1.0 for phase, own in zip(phases, owns)]
        sold_shares.append(np.dot(sold, weights) / np.dot(owns, weights))
        first_owner_sold.append(sold[0])
        assert sold_shares[-1] < 2 * chance  # never much too much of it
    assert np.mean(sold_shares) == pytest.approx(chance, abs=0.01)
    assert np.mean(first_owner_sold) == pytest.approx(chance, abs=0.04)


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


def test_unemployment_by_education_against_everyone(store):
    """How often each education level is out of work at an age, against all levels (the
    CPS ratios): more often without upper secondary schooling, less with a degree."""
    from econsim.backtest import unemployment_relative

    relative = unemployment_relative(store.cohort, "USA")
    if not relative:
        pytest.skip("needs the built data")
    assert relative[1][40] > 1.0 > relative[4][40] > 0


def test_survey_wealth_is_what_the_model_can_hold(store):
    """The surveys' wealth is net worth less durables the model does not hold (vehicles
    net of their loans, collectibles; Italy: valuables), and its savings what is left
    beside the home and pension accounts."""
    from econsim.backtest import italy_households, us_households

    us = us_households(store)
    if us.empty:
        pytest.skip("needs the built data")
    home_equity = us["home"].clip(lower=0) - us["mortgage"].clip(lower=0)
    rebuilt = us["savings"] + home_equity + us["retirement"] - us["other_debt"]
    assert np.allclose(rebuilt, us["wealth"])
    italy = italy_households(store)
    italy_equity = italy["home"].clip(lower=0) - italy["mortgage"].clip(lower=0)
    assert np.allclose(italy["savings"] + italy_equity, italy["wealth"])


def test_only_jobs_with_a_workplace_pension_pay_into_one():
    """The employer's pension contribution goes into the retirement account only in the
    years the household's jobs have a workplace pension."""
    rules = {"employer_match_pct": 4.5}
    covered = simulate(plan(), country(household_rules=rules)).years
    never = simulate(plan(workplace_pension=(False,) * 40), country(household_rules=rules)).years
    later = simulate(
        plan(workplace_pension=(False,) * 5 + (True,) * 35), country(household_rules=rules)
    ).years
    assert covered["retirement_account"].iloc[3] > 0
    assert (never["retirement_account"] == 0).all()
    assert later["retirement_account"].iloc[4] == 0 < later["retirement_account"].iloc[6]


def test_workplace_pensions_as_common_as_in_the_survey():
    """Who has a workplace pension follows the survey's shares (by year, household type,
    education and age), and a household with an account at the start has one then."""
    from econsim.backtest import PensionCoverage

    rows = [
        {
            "year": year,
            "type": "single",
            "edcl": level,
            "age": age,
            "wgt": 1.0,
            "retirement": 1000.0 if i < int(share * 100) else 0.0,
        }
        for year, low, high in ((1990, 0.1, 0.5), (2010, 0.3, 0.8))
        for level, share in ((1, low), (4, high))
        for age in (30, 40, 50, 60)
        for i in range(100)
    ]
    coverage = PensionCoverage(pd.DataFrame(rows))
    assert coverage.share(2000, "single", 1, 42) == pytest.approx(0.2)
    assert coverage.share(1980, "single", 4, 42) == pytest.approx(0.5)
    random = np.random.default_rng(0)
    drawn = [coverage.years_covered(random, False, "single", 4, 40, 1990, 21) for _ in range(2000)]
    assert np.mean([years[0] for years in drawn]) == 0
    assert np.mean([years[20] for years in drawn]) == pytest.approx((0.8 - 0.5) / 0.5, abs=0.04)
    assert all(
        coverage.years_covered(random, True, "single", 1, 40, 1990, 21)[0] for _ in range(50)
    )


def test_singles_pair_up_as_often_as_their_cohort_did():
    """A cohort whose adults living as couples go from 40% to 70% in ten years: half its
    singles (0.3 / 0.6), and as many more as make up for the couples who part on the
    way, move in with a partner by then; where the share stays flat, only those."""
    from econsim.backtest import CohortCoupling

    def survey(later_share):
        rows = []
        for year, share in ((2000, 0.4), (2010, later_share)):
            # adults in couples: two per couple household, so couples are share / (2 - share)
            couples = int(round(100 * share / (2 - share)))
            rows += [
                {
                    "year": year,
                    "age": 30 + year - 2000,
                    "edcl": 4,
                    "wgt": 1.0,
                    "type": "couple" if i < couples else "single",
                }
                for i in range(100)
            ]
        return CohortCoupling(pd.DataFrame(rows), "USA")

    random = np.random.default_rng(0)
    rising = survey(0.7)
    assert rising.shares("degree", 1970) == {
        2000: pytest.approx(0.4, abs=0.01),
        2010: pytest.approx(0.7, abs=0.01),
    }
    joins = [rising.joins_drawn(random, "degree", 2000, 30, 20, "bachelor") for _ in range(4000)]
    paired = np.mean([join is not None and join <= 10 for join in joins])
    parted = rising.parted_by(2000, 30, 10, "bachelor")
    assert 0.1 < parted < 0.3  # US divorces and deaths at 30-40
    assert paired == pytest.approx(1 - (0.3 - 0.4 * parted) / 0.6, abs=0.03)
    flat = survey(0.4)
    joins = [flat.joins_drawn(random, "degree", 2000, 30, 20, "bachelor") for _ in range(4000)]
    # a flat share: only as many as make up for the couples who part
    assert np.mean([join is not None for join in joins]) == pytest.approx(
        0.4 * parted / 0.6, abs=0.03
    )


def test_households_counted_as_they_now_are():
    """Two singles who move in together are one couple (a half each); a couple who
    divorce are two singles; a widow stays one household."""
    from econsim.backtest import _households_now

    joined = plan(partner_joins_age=32)
    assert _households_now(joined, 31) == 1.0 and _households_now(joined, 32) == 0.5
    divorced = plan(partner_leaves_age=45, partner_leaves_by="divorce")
    assert _households_now(divorced, 44) == 1.0 and _households_now(divorced, 45) == 2.0
    widowed = plan(partner_leaves_age=45, partner_leaves_by="death")
    assert _households_now(widowed, 50) == 1.0


def test_homes_from_family_as_often_as_measured():
    """A household lent a home receives one, or has it taken back, about as often a year
    as the survey's households do; a renter receives one far less often; the share of
    young heads lent a home is the nearest wave's."""
    from econsim.inheritance import HomeTransfers

    rows = [
        ("received", "rent_free", 0, 18, 64, 0.05),
        ("received", "renter", 0, 18, 64, 0.01),
        ("free_ends", "rent_free", 0, 18, 64, 0.03),
        ("free_share", "rent_free", 2000, 18, 34, 0.2),
        ("free_share", "rent_free", 2010, 18, 34, 0.1),
    ]
    transfers = HomeTransfers(
        pd.DataFrame(rows, columns=["kind", "tenure", "year", "age_from", "age_to", "value"])
    )
    random = np.random.default_rng(0)
    lent = [transfers.drawn(random, "rent_free", 30, 2) for _ in range(20000)]
    assert np.mean([received is not None for received, _ in lent]) == pytest.approx(0.05, abs=0.01)
    assert np.mean([ends is not None for _, ends in lent]) == pytest.approx(0.03, abs=0.01)
    renting = [transfers.drawn(random, "renter", 30, 2)[0] for _ in range(20000)]
    assert np.mean([received is not None for received in renting]) == pytest.approx(
        0.01, abs=0.004
    )
    assert transfers.drawn(random, "renter", 70, 5) == (None, None)  # no rates measured
    assert transfers.free_share(2003, 25) == 0.2 and transfers.free_share(2008, 25) == 0.1
    assert transfers.free_share(2008, 50) == 0.0


def test_new_couples_have_children_as_measured():
    """A couple formed childless has a first child at the chance its couples come to have
    one, on average UNION_TO_FIRST_BIRTH years after moving in (never before the next
    year, nor past LAST_BIRTH_AGE), and a second at the share of parents with two."""
    from econsim.assumptions import LAST_BIRTH_AGE, UNION_TO_FIRST_BIRTH
    from econsim.backtest import new_couple_births

    random = np.random.default_rng(1)
    drawn = [new_couple_births(random.random, (0.8, 0.4), 0, 28) for _ in range(20000)]
    firsts = [births[0] for births in drawn if births]
    assert len(firsts) / len(drawn) == pytest.approx(0.8, abs=0.01)
    assert np.mean(firsts) - 28 == pytest.approx(UNION_TO_FIRST_BIRTH, abs=0.15)
    assert min(firsts) == 29
    seconds = sum(len(births) == 2 for births in drawn) / len(firsts)
    assert seconds == pytest.approx(0.5, abs=0.02)
    assert new_couple_births(lambda: 0.5, (0.8, 0.4), 0, LAST_BIRTH_AGE) == []
    assert new_couple_births(lambda: 0.5, (0.4, 0.3), 0, 28) == []  # most have none
    assert new_couple_births(lambda: 0.5, (0.8, 0.4), 2, 28) == []  # two already


def test_singles_at_home_in_europe_pair_up_and_leave_as_measured(tmp_path):
    """The European backtest's young adults at home: the share at home is the nearest
    year's Eurostat measure; they pair up by the census shares living in a couple, their
    own cohort's path from census to census, and expect a partner by their elders'."""
    from econsim.backtest_eu import CensusCoupling, WithParents

    home = tmp_path / "home.csv"
    pd.DataFrame(
        [("XXX", 2005, 25, 29, 0.6, ""), ("XXX", 2015, 25, 29, 0.4, "")],
        columns=["iso3", "year", "age_from", "age_to", "share", "source"],
    ).to_csv(home, index=False)
    with_parents = WithParents("XXX", home)
    assert with_parents.share(25, 2001) == 0.6 and with_parents.share(25, 2014) == 0.4
    assert with_parents.share(30, 2010) is None
    couples = tmp_path / "couples.csv"
    rows = [
        ("XXX", year, age, age + 4, share, "")
        for year, shares in ((2001, (0.2, 0.5, 0.7, 0.75)), (2011, (0.1, 0.4, 0.6, 0.7)))
        for age, share in zip((20, 25, 30, 35), shares)
    ]
    pd.DataFrame(rows, columns=["iso3", "year", "age_from", "age_to", "share", "source"]).to_csv(
        couples, index=False
    )
    coupling = CensusCoupling("XXX", couples)
    assert coupling.share(27, 2001) == pytest.approx(0.5)
    assert coupling.share(27, 2006) == pytest.approx(0.45)
    random = np.random.default_rng(2)
    joins = [coupling.joins_drawn(random, 27, 2001, 15, "upper_secondary") for _ in range(4000)]
    paired = np.mean([years is not None for years in joins])
    # half of its singles at 27 have paired by 37 (0.5 -> 0.725 in a couple, before partings)
    assert 0.4 < paired < 0.8
    expected = coupling.expected(27, 2001, "upper_secondary")
    assert expected[0][0] == 28 and all(
        later[1] >= earlier[1] for earlier, later in zip(expected, expected[1:])
    )
