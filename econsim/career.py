"""Careers from the current US job market (CPS microdata, last 12 months).

Each partner is, in any year, in one of four situations: full time in a graduate-level
job, full time in another job, part time, or unemployed (incl. discouraged). The model
starts from today's mix for the partner's age and degree (or the situation they enter),
moves it forward with the year-on-year moves people of that age and degree make NOW
(the same CPS households matched a year apart), and pays each situation what it pays now
at that age, at the partner's place in the pay distribution. Pay then grows with the
raises workers of each age get now (the same workers matched a year apart) beyond
economy-wide wage growth, plus the chosen economy-wide outlook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .inputs import pay_factor_for_education, unemployment_rate_for
from .money import value_at_age

STATES = ("FT_grad", "FT_nongrad", "PT", "U")
WORK = STATES[:3]
STATE_LABEL = {
    "FT_grad": "full time, job needs a degree",
    "FT_nongrad": "full time, job doesn't need a degree",
    "PT": "part time",
    "U": "looking for work",
}
BAND_MIDPOINT = {
    "20-24": 22,
    "25-29": 27,
    "30-34": 32,
    "35-39": 37,
    "40-44": 42,
    "45-49": 47,
    "50-54": 52,
    "55-59": 57,
    "60-64": 62,
}
GROUPS = (
    ("20-24", 20, 24),
    ("25-29", 25, 29),
    ("30-34", 30, 34),
    ("35-44", 35, 44),
    ("45-54", 45, 54),
    ("55-64", 55, 64),
)
EDUCATION_FALLBACK = {
    "bachelor": ("bachelor", "degree", "all"),
    "master_plus": ("master_plus", "degree", "all"),
    "short_tertiary": ("short_tertiary", "all"),
    "upper_secondary": ("upper_secondary", "no_degree", "all"),
    "below_upper_secondary": ("below_upper_secondary", "no_degree", "all"),
    None: ("all",),
    "all": ("all",),
}
QUANTILES = (10, 25, 50, 75, 90)
QUANTILE_OF_PERCENTILE = {"p10": 10, "p25": 25, "median": 50, "p75": 75, "p90": 90}
# A pay level stated today says less about pay in 10 years - but mostly because of new
# shocks, not because the gap to the median closes: the persistent part of household
# earnings has an autocorrelation of 0.95-0.99 a year (Storesletten, Telmer & Yaron 2004:
# 0.95; Guvenen 2009: 0.99 with profiles shared; Floden & Linde 2001: 0.91-0.96). The
# expected distance from the median shrinks by this much a year. (The ~0.6 decade rank
# correlation of Kopczuk, Saez & Song 2010 mixes in the passing part and new shocks.)
RANK_PERSISTENCE = 0.97
TREND_YEARS = 5  # "keeps changing": how long the last year's change continues
MIN_MATCHED_PEOPLE = 100  # matched people needed in a row of moves (else a broader group)
# The CPS codes occupation afresh each year, so matched records show far more switching
# between graduate-level and other jobs than really happens. Persistence is calibrated to
# Strada & Burning Glass Institute, Talent Disrupted (2024): 73% of graduates who start
# underemployed still are 10 years later, vs ~21% (73% / 3.5) of those who start in
# college-level jobs => the two-state chain's 10-year memory 0.73 - 0.21 = 0.52, i.e.
# only ~6.3% of full-time workers switch between the two kinds of job each year.
JOB_TYPE_SWITCH = 1 - 0.52**0.1


def _group(age: float) -> str:
    for group, youngest, oldest in GROUPS:
        if age <= oldest:
            return group
    return GROUPS[-1][0]


def _sticky(moves: np.ndarray) -> np.ndarray:
    """Shrink graduate <-> non-graduate switches to the measured persistence, keeping their
    ratio (so today's mix of the two kinds of job is what the chain tends to)."""
    moves = moves.copy()
    to_graduate, to_other = moves[1, 0], moves[0, 1]
    if to_graduate + to_other > JOB_TYPE_SWITCH:
        shrink = JOB_TYPE_SWITCH / (to_graduate + to_other)
        moves[1, 1] += moves[1, 0] * (1 - shrink)
        moves[1, 0] *= shrink
        moves[0, 0] += moves[0, 1] * (1 - shrink)
        moves[0, 1] *= shrink
    return moves


@dataclass
class CareerData:
    """us_career.csv, indexed for lookups."""

    shares: dict = field(default_factory=dict)  # (window, band, edu) -> {state: p}
    pay_table: dict = field(default_factory=dict)  # (edu, state) -> {band: {q: $/month}}
    moves_table: dict = field(default_factory=dict)  # (window, group, edu, s0) -> ({s1: p}, n)
    growth: dict = field(default_factory=dict)  # (group, edu) -> % nominal, (value, n)
    economy_wage_growth: Optional[float] = None  # economy-wide nominal wage growth, %
    cpi: Optional[float] = None
    window: str = ""
    year: Optional[int] = None
    source: str = "CPS microdata"
    measured_moves: bool = True  # moves from this country's own panel data

    @classmethod
    def from_table(cls, table: pd.DataFrame) -> Optional["CareerData"]:
        if table is None or table.empty:
            return None
        data = cls()
        current = table[table["window"] == "current"]
        if not current.empty:
            data.window = (
                f"{current['from'].dropna().iloc[0]} to {current['to'].dropna().iloc[0]}"
                if current["from"].notna().any()
                else ""
            )
            to = str(current["to"].dropna().iloc[0]) if current["to"].notna().any() else ""
            data.year = int(to[:4]) if to[:4].isdigit() else None
        for row in table.itertuples(index=False):
            kind = row.kind
            if kind == "share":
                data.shares.setdefault((row.window, row.age_band, row.education), {})[
                    row.state
                ] = row.value
            elif kind == "earn" and row.window == "current":
                data.pay_table.setdefault((row.education, row.state), {}).setdefault(
                    row.age_band, {}
                )[int(row.q)] = row.value
            elif kind == "trans":
                row_moves, n_matched = data.moves_table.get(
                    (row.window, row.age_band, row.education, row.state), ({}, 0)
                )
                row_moves[row.to_state] = row.value
                data.moves_table[(row.window, row.age_band, row.education, row.state)] = (
                    row_moves,
                    int(row.n or 0),
                )
            elif kind == "growth":
                data.growth[(row.age_band, row.education)] = (row.value, int(row.n or 0))
            elif kind == "agg_growth":
                data.economy_wage_growth = row.value
            elif kind == "cpi":
                data.cpi = row.value
        return data

    # ------------------------------------------------------------ lookups
    def mix(self, age: float, education: Optional[str], window: str = "current") -> dict:
        band = next(
            (band for band, midpoint in BAND_MIDPOINT.items() if age <= midpoint + 2), "60-64"
        )
        for level in EDUCATION_FALLBACK.get(education, ("all",)):
            shares = self.shares.get((window, band, level))
            if shares and sum(shares.values()) > 0:
                total = sum(shares.get(state, 0.0) for state in STATES)
                return {state: shares.get(state, 0.0) / total for state in STATES}
        return {"FT_grad": 0.0, "FT_nongrad": 1.0, "PT": 0.0, "U": 0.0}

    def mix_at(self, age: float, education: Optional[str], window: str = "current"):
        """Today's mix at an exact age: interpolated between age-band midpoints."""
        points = []
        for band, midpoint in BAND_MIDPOINT.items():
            for level in EDUCATION_FALLBACK.get(education, ("all",)):
                shares = self.shares.get((window, band, level))
                if shares and sum(shares.values()) > 0:
                    mix = np.array([shares.get(state, 0.0) for state in STATES], float)
                    points.append((midpoint, mix / mix.sum()))
                    break
        if not points:
            return (
                None
                if window != "current"
                else np.array([self.mix(age, education)[state] for state in STATES])
            )
        ages = [point_age for point_age, _ in points]
        interpolated = np.array(
            [np.interp(age, ages, [point_mix[i] for _, point_mix in points]) for i in range(4)]
        )
        return interpolated / interpolated.sum()

    def pay(
        self, age: float, education: Optional[str], state: str, quantile: float
    ) -> Optional[float]:
        """Monthly pay now (survey-period dollars) in `state` at `age`, quantile q."""
        for level in EDUCATION_FALLBACK.get(education, ("all",)):
            by_band = self.pay_table.get((level, state))
            if not by_band:
                continue
            points = sorted(
                (BAND_MIDPOINT[band], pay_by_quantile)
                for band, pay_by_quantile in by_band.items()
                if band in BAND_MIDPOINT
            )
            if len(points) < 2:
                continue
            ages = [point_age for point_age, _ in points]
            at_quantile = [
                float(
                    np.interp(
                        quantile,
                        QUANTILES,
                        [pay_by_quantile[point_quantile] for point_quantile in QUANTILES],
                    )
                )
                for _, pay_by_quantile in points
            ]
            return float(np.interp(age, ages, at_quantile))
        return None

    def quantile_of(
        self, pay_month: float, age: float, education: Optional[str], state: str
    ) -> float:
        """Where a monthly pay sits in today's distribution for that situation."""
        pays = [self.pay(age, education, state, quantile) for quantile in QUANTILES]
        if any(pay is None for pay in pays):
            return 50.0
        return float(np.clip(np.interp(pay_month, pays, QUANTILES), 5, 95))

    def moves(
        self, age: float, education: Optional[str], window: str = "current", trend_years: int = 0
    ) -> np.ndarray:
        """Year-on-year moves between situations (rows sum to 1). trend_years > 0: the
        change from the prior 12 months to the last 12 continues for that many years."""
        now = self._moves_raw(age, education, "current")
        if trend_years > 0:
            prior = self._moves_raw(age, education, "prior")
            now = np.clip(now + trend_years * (now - prior), 0.0, None)
            now = now / now.sum(axis=1, keepdims=True)
        return _sticky(now)

    def _moves_raw(self, age: float, education: Optional[str], window: str) -> np.ndarray:
        group = _group(age)
        moves = np.zeros((4, 4))
        for i, state in enumerate(STATES):
            row = None
            for level in EDUCATION_FALLBACK.get(education, ("all",)):
                found, n_matched = self.moves_table.get((window, group, level, state), ({}, 0))
                if n_matched >= MIN_MATCHED_PEOPLE:
                    row = found
                    break
            if row is None:
                row = {state: 1.0}
            row_values = np.array([row.get(next_state, 0.0) for next_state in STATES])
            moves[i] = row_values / row_values.sum() if row_values.sum() > 0 else np.eye(4)[i]
        return moves

    def raise_beyond_economy(self, age: float, education: Optional[str]) -> float:
        """Yearly pay growth of a continuing worker of this age, beyond economy-wide wage
        growth (%): the same people's median raise now / average wage growth now."""
        if self.economy_wage_growth is None:
            return 0.0
        group = _group(age)
        chain = (
            "degree"
            if education in ("bachelor", "master_plus")
            else "no_degree"
            if education in ("upper_secondary", "below_upper_secondary")
            else education or "all",
            "all",
        )
        for level in chain:
            raise_and_count = self.growth.get((group, level))
            if raise_and_count and raise_and_count[1] >= 150:
                return (
                    (1 + raise_and_count[0] / 100) / (1 + self.economy_wage_growth / 100) - 1
                ) * 100
        return 0.0


@dataclass
class CareerPath:
    """Expected situation mix, pay when working and unemployment rate, per year."""

    pay: list  # yearly gross when working (survey-period money, real terms)
    unemployment: list  # share of the year unemployed
    mix: list  # [{state: p}]
    quantile: float
    start_state: Optional[str]
    note: str = ""


def career_path(
    data: CareerData,
    age0: int,
    education: Optional[str],
    years: int,
    *,
    percentile: str = "median",
    job: Optional[str] = None,
    pay_now: Optional[float] = None,
    window: str = "current",
    growth: Optional[np.ndarray] = None,
) -> CareerPath:
    """Expected career for someone aged age0 (pay per YEAR in the data's money, real terms;
    economy-wide wage growth and inflation are added by the engine).

    Situations: someone starting from the typical mix has, at each age, the mix of the
    people at that age today (the surveys show no lasting generation gaps in unemployment
    or full-time work: econsim.cohort). Someone who states their situation starts there,
    and the difference to the typical mix closes at the pace people really move
    (the same CPS households a year apart, underemployment made as sticky as measured).
    "Keeps changing": the last year's change in the mix continues for 5 years.

    growth: the typical full-time year-round pay of this person's cohort, relative to
    economy-wide wages (econsim.cohort: today's age brackets plus the gap that lasts).
    Pay within each situation grows so that full-time pay of someone with the typical mix
    follows it (moves between graduate and other full-time jobs are part of that path, so
    they are taken out). Without it: the raises workers of each age get now."""
    trend = window == "trend"

    def typical_mix(t: int) -> np.ndarray:
        mix_now = data.mix_at(age0 + t, education, "current")
        if trend:
            prior = data.mix_at(age0 + t, education, "prior")
            if prior is not None:
                mix_now = np.clip(mix_now + min(t + 1, TREND_YEARS) * (mix_now - prior), 0.0, None)
                mix_now = mix_now / mix_now.sum()
        return mix_now

    mix = [typical_mix(t) for t in range(years)]
    mix0 = (
        np.array([1.0 if state == job else 0.0 for state in STATES]) if job in STATES else mix[0]
    )
    difference = mix0 - mix[0]
    quantile = quantile0 = float(QUANTILE_OF_PERCENTILE.get(percentile, 50))
    stated = bool(pay_now and job in WORK)
    if stated:
        quantile = quantile0 = data.quantile_of(pay_now, age0, education, job)
    quantile_default = float(QUANTILE_OF_PERCENTILE.get(percentile, 50))
    pay_default = [data.pay(age0, education, state, quantile_default) or 0.0 for state in WORK]
    lifts = [1.0] * years
    if growth is not None and len(growth) and growth[0] == growth[0]:
        full_time_pay0 = None
        for t in range(years):  # full-time pay (the growth is full-time year-round)
            mix_now = mix[t]
            full_time = mix_now[:2].sum()
            full_time_pay = (
                sum(share * pay for share, pay in zip(mix_now[:2], pay_default[:2])) / full_time
                if full_time > 0
                else 0.0
            )
            full_time_pay0 = full_time_pay if full_time_pay0 is None else full_time_pay0
            cohort_growth = growth[min(t, len(growth) - 1)]
            cohort_growth = (
                cohort_growth if cohort_growth == cohort_growth else growth[~np.isnan(growth)][-1]
            )
            lifts[t] = (
                (cohort_growth / growth[0]) / (full_time_pay / full_time_pay0)
                if full_time_pay > 0 and full_time_pay0
                else 1.0
            )
    else:
        lift = 1.0
        for t in range(years):
            lifts[t] = lift
            lift *= 1 + data.raise_beyond_economy(age0 + t, education) / 100
    pays, unemployment, mixes = [], [], []
    for t in range(years):
        mix_now_own = np.clip(mix[t] + difference, 0.0, None)
        mix_now_own = mix_now_own / mix_now_own.sum() if mix_now_own.sum() > 0 else mix[t]
        work = mix_now_own[:3].sum()
        # levels: today's pay for that situation at the START age, then raised as the
        # cohort's pay grows (not to what older cohorts earn today)
        if stated:  # today's stated pay fades toward the chosen percentile
            quantile = quantile_default + (quantile0 - quantile_default) * RANK_PERSISTENCE**t
        base = [data.pay(age0, education, state, quantile) or 0.0 for state in WORK]
        pay_month = (
            sum(share * pay for share, pay in zip(mix_now_own[:3], base)) / work
            if work > 0
            else 0.0
        )
        pays.append(pay_month * 12 * lifts[t])
        unemployment.append(float(mix_now_own[3]))
        mixes.append(dict(zip(STATES, map(float, mix_now_own))))
        difference = difference @ data.moves(
            age0 + t, education
        )  # the difference closes as people move
    return CareerPath(pays, unemployment, mixes, quantile0, job if job in STATES else None)


# ---------------------------------------------------------------- other countries
PART_TIME_EDUCATION = {
    "bachelor": "tertiary",
    "master_plus": "tertiary",
    "short_tertiary": "tertiary",
    "upper_secondary": "upper_secondary",
    "below_upper_secondary": "below_upper_secondary",
    "all": "all",
}
EDUCATION_KEYS = (
    "bachelor",
    "master_plus",
    "short_tertiary",
    "upper_secondary",
    "below_upper_secondary",
    "all",
)
PART_TIME_AGE_BAND = {
    "20-24": "25-49",
    "25-29": "25-49",
    "30-34": "25-49",
    "35-39": "25-49",
    "40-44": "25-49",
    "45-49": "25-49",
    "50-54": "50-64",
    "55-59": "50-64",
    "60-64": "50-64",
}


def from_country(
    country_data, us: CareerData, part_time: pd.DataFrame, part_time_all: pd.DataFrame
) -> CareerData:
    """The same four situations for a country without matched panel data, from its own
    statistics: unemployment by age and degree, the share working part time (Eurostat
    LFS; under 25 the 25-49 share raised as in the US, where students are left out),
    graduates in jobs below their level (LFS over-qualification), and pay from the
    country's own earnings by age, percentile and degree. Borrowed from the US CPS, where
    no country measures them: pay in non-graduate and part-time jobs relative to
    full-time graduate jobs, and how fast people move between situations."""
    data = CareerData()
    data.moves_table, data.growth, data.economy_wage_growth = us.moves_table, {}, None
    data.year = (
        int(str(country_data.earnings_source.year)[:4])
        if str(country_data.earnings_source.year)[:4].isdigit()
        else us.year
    )
    data.source = (
        "national statistics (unemployment, part time, over-qualification: "
        "Eurostat LFS / national LFS); pay ratios and moves from the US CPS"
    )
    data.window = f"{data.year}"
    data.measured_moves = False

    def part_time_share(band: str, education: str) -> float:
        level, survey_band = PART_TIME_EDUCATION.get(education, "all"), PART_TIME_AGE_BAND[band]
        for table in (part_time, part_time_all):
            if table is None or table.empty:
                continue
            rows = table[(table["age_band"] == survey_band) & (table["education"] == level)]
            if not rows.empty:
                share = float(rows["value"].median()) / 100
                if band == "20-24":  # young: as much more as in the US
                    young_mix, prime_age_mix = us.mix_at(22, education), us.mix_at(37, education)
                    if (
                        young_mix is not None
                        and prime_age_mix is not None
                        and prime_age_mix[:3].sum() > 0
                    ):
                        young_factor = (young_mix[2] / young_mix[:3].sum()) / max(
                            prime_age_mix[2] / prime_age_mix[:3].sum(), 1e-3
                        )
                        share = min(share * young_factor, 0.9)
                return share
        return 0.2

    for band, midpoint in BAND_MIDPOINT.items():
        for education in EDUCATION_KEYS:
            degree = None if education == "all" else education
            unemployment, _ = unemployment_rate_for(country_data, midpoint, degree)
            unemployment = (
                unemployment if unemployment is not None else country_data.unemployment_rate.value
            ) / 100
            part_time_rate = part_time_share(band, education)
            us_mix = us.mix_at(midpoint, education)
            if education in ("bachelor", "master_plus", "short_tertiary"):
                overqualified = (
                    country_data.labour.get(
                        ("overqualification", labour_market_age_band(midpoint), education)
                    )
                    if country_data.labour
                    else None
                )
                overqualified = (
                    overqualified.value / 100
                    if overqualified is not None
                    else (us_mix[1] / us_mix[:2].sum() if us_mix is not None else 0.3)
                )
            else:  # share of full-time jobs below graduate level: as in the US
                overqualified = us_mix[1] / us_mix[:2].sum() if us_mix is not None else 0.8
            full_time = (1 - unemployment) * (1 - part_time_rate)
            data.shares[("current", band, education)] = {
                "FT_grad": full_time * (1 - overqualified),
                "FT_nongrad": full_time * overqualified,
                "PT": (1 - unemployment) * part_time_rate,
                "U": unemployment,
            }
            # pay: the country's full-time pay at that age, split by situation with the
            # US ratios (so full-time pay on average is the country's)
            non_graduate_ratio = _ratio(us, midpoint, education, "FT_nongrad", "FT_grad", 0.7)
            part_time_ratio = _ratio(us, midpoint, education, "PT", "FT_nongrad", 0.5)
            for quantile, percentile in zip(QUANTILES, ("p10", "p25", "median", "p75", "p90")):
                profile = country_data.earnings.get(percentile) or country_data.earnings.get(
                    "median"
                )
                base = (
                    value_at_age(profile, midpoint)
                    / 12
                    * pay_factor_for_education(country_data, degree, midpoint)
                )
                if percentile not in country_data.earnings:  # log-normal from the median
                    normal_quantile = {
                        "p10": -1.2816,
                        "p25": -0.6745,
                        "p75": 0.6745,
                        "p90": 1.2816,
                    }[percentile]
                    base *= float(np.exp(0.45 * normal_quantile))
                grad = base / ((1 - overqualified) + overqualified * non_graduate_ratio)
                for state, pay in (
                    ("FT_grad", grad),
                    ("FT_nongrad", grad * non_graduate_ratio),
                    ("PT", grad * non_graduate_ratio * part_time_ratio),
                ):
                    data.pay_table.setdefault((education, state), {}).setdefault(band, {})[
                        quantile
                    ] = pay
    return data


def labour_market_age_band(age: float) -> str:
    return "20-24" if age < 25 else "25-29" if age < 30 else "30-34" if age < 35 else "25-64"


def _ratio(
    us: CareerData,
    age: float,
    education: str,
    numerator_state: str,
    denominator_state: str,
    default: float,
) -> float:
    x, y = (
        us.pay(age, education, numerator_state, 50),
        us.pay(age, education, denominator_state, 50),
    )
    return float(x / y) if x and y else default
