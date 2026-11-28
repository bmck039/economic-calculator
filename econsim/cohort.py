"""Cohorts: how the people now at each age compare with the people who were that age before
them, and how much of such a gap has lasted historically.

Today's 35-year-olds are not a forecast of today's 33-year-olds in two years: if the
33-year-olds have been doing worse than the 35-year-olds did at the same age, for several
years running, they will most likely still be behind at 35. The data say how much:

  r(a, y)    a statistic at age a in survey year y, relative to all 25-64-year-olds in y
             (log for money and rates, log-odds for shares, a ratio for wealth)
  gap_h      how the cohort now aged a compares with the cohort h years older at the same
             age, averaged over the cohort's last few surveys (so a one-off bad year is not
             taken for a lasting gap):
               gap_h(a, y) = mean_j [ r(a - j, y - j) - r(a - j, y - j - h) ]
  forecast   r(a + h, y + h) = r(a + h, y) + phi_h * gap_h(a, y)
             phi_h = 1: the gap lasts in full; 0: the cohort ends up where the older one
             is now (the cross-section)
  phi_h      estimated from history by least squares over every age and survey year where
             the outcome is known: target r(a + h, y + h) - r(a + h, y) on gap_h(a, y).

The adjustment phi_h * gap_h is added to today's cross-section at a + h: in the first years
everyone moves roughly as people moving up today's age brackets, except by gaps that have
lasted. Beyond the horizon the history can test, the last estimated phi and the longest
measurable gap are held.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# how each statistic is compared across ages and years
TRANSFORM = {
    "earn": "log",
    "earn_ftyr": "log",
    "hh_income": "log",
    "unemp": "logit",
    "ftyr_share": "logit",
    "own": "logit",
    "scf_own": "logit",
    "networth": "slog",
    "fin_assets": "slog",
    "earn_ses": "log",
}
FIT_AGES = (20, 64)  # cohorts used to estimate phi
GAP_SURVEYS = 3  # surveys averaged into a cohort's gap
PHI_BOUNDS = (0.0, 1.0)
WEALTH_LOG_FLOOR = 0.02  # wealth below 2% of the reference counts as 2%
# education keys of the simulator -> groups in the cohort tables (most specific first)
EDUCATION_FALLBACK = {
    "bachelor": ("bachelor", "degree", "tertiary", "all"),
    "master_plus": ("master_plus", "degree", "tertiary", "all"),
    "short_tertiary": ("short_tertiary", "no_degree", "tertiary", "all"),
    "upper_secondary": ("upper_secondary", "no_degree", "all"),
    "below_upper_secondary": ("below_upper_secondary", "no_degree", "all"),
    None: ("all",),
    "all": ("all",),
}


def to_relative(value, reference, kind: str):
    value, reference = np.asarray(value, float), np.asarray(reference, float)
    if kind == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(value / reference)
    if kind == "logit":
        value, reference = np.clip(value, 1e-3, 1 - 1e-3), np.clip(reference, 1e-3, 1 - 1e-3)
        return np.log(value / (1 - value)) - np.log(reference / (1 - reference))
    if kind == "slog":
        return np.log(np.maximum(value, WEALTH_LOG_FLOOR * reference) / reference)
    return value / reference


def from_relative(relative, reference, kind: str):
    relative, reference = np.asarray(relative, float), np.asarray(reference, float)
    if kind == "log":
        return reference * np.exp(relative)
    if kind == "logit":
        reference = np.clip(reference, 1e-3, 1 - 1e-3)
        log_odds = relative + np.log(reference / (1 - reference))
        return 1 / (1 + np.exp(-log_odds))
    if kind == "slog":
        return reference * np.exp(relative)
    return relative * reference


def _shift(matrix: np.ndarray, down: int, right: int) -> np.ndarray:
    """out[i, j] = R[i - di, j - dj] (NaN outside)."""
    out = np.full_like(matrix, np.nan)
    n_rows, n_columns = matrix.shape
    row_from, row_to = max(down, 0), min(n_rows + down, n_rows)
    column_from, column_to = max(right, 0), min(n_columns + right, n_columns)
    if row_from < row_to and column_from < column_to:
        out[row_from:row_to, column_from:column_to] = matrix[
            row_from - down : row_to - down, column_from - right : column_to - right
        ]
    return out


@dataclass
class Series:
    """One statistic for one group: r(a, y) on a regular grid of single years of age x
    survey years (one survey every `step` years; missing surveys are NaN rows)."""

    measure: str
    education: str
    kind: str
    years: np.ndarray
    ages: np.ndarray
    relative: np.ndarray  # (len(years), len(ages)) relative level
    level: np.ndarray  # the statistic itself
    reference: dict  # year -> all-ages reference
    step: int = 1
    span: int = 1  # ages pooled into one value (window / band width):
    #                              at horizons below it, gap and outcome share people
    _gaps: dict = field(default_factory=dict, repr=False)

    def gaps(self, k: int) -> np.ndarray:
        """gap matrix for a horizon of k surveys (h = k x step years)."""
        if k not in self._gaps:
            parts = [
                _shift(self.relative, back, back * self.step)
                - _shift(self.relative, back + k, back * self.step)
                for back in range(GAP_SURVEYS)
            ]
            with warnings.catch_warnings():  # all-NaN cells stay NaN
                warnings.simplefilter("ignore", RuntimeWarning)
                self._gaps[k] = np.nanmean(np.stack(parts), axis=0)
        return self._gaps[k]

    def targets(self, k: int) -> np.ndarray:
        horizon = k * self.step
        return _shift(self.relative, -k, -horizon) - _shift(self.relative, 0, -horizon)

    def grid_position(self, age: int, year: int):
        if (year - self.years[0]) % self.step:
            return None
        i, j = (year - int(self.years[0])) // self.step, age - int(self.ages[0])
        if 0 <= i < len(self.years) and 0 <= j < len(self.ages):
            return i, j
        return None

    def relative_at(self, age: int, year: int) -> float:
        position = self.grid_position(age, year)
        return float(self.relative[position]) if position else float("nan")

    def gap(self, age: int, year: int, horizon: int) -> float:
        """The cohort aged a in y vs the cohort h years older, at the same ages."""
        if horizon % self.step:
            return float("nan")
        position = self.grid_position(age, year)
        return float(self.gaps(horizon // self.step)[position]) if position else float("nan")

    def horizons(self) -> list[int]:
        span = int(self.years[-1] - self.years[0]) if len(self.years) else 0
        return [horizon for horizon in range(self.step, span + 1, self.step)]


@dataclass
class Fit:
    phi: float
    standard_error: float
    n: int
    rmse_cohort: float  # in-sample check of the forecast...
    rmse_cross: float  # ...vs simply today's older bracket (phi = 0)
    rmse_full: float  # ...vs gaps lasting in full (phi = 1)


def fit_phi(series: list[Series], horizon: int) -> Optional[Fit]:
    """phi_h pooled over groups (education x countries) and ages 20-64."""
    all_gaps, all_targets = [], []
    for one in series:
        if horizon % one.step or horizon < one.span:
            continue
        k = horizon // one.step
        gaps, targets = one.gaps(k), one.targets(k)
        fit_ages = (one.ages >= FIT_AGES[0]) & (one.ages <= FIT_AGES[1] - horizon)
        gap, target = gaps[:, fit_ages].ravel(), targets[:, fit_ages].ravel()
        ok = ~np.isnan(gap) & ~np.isnan(target)
        all_gaps.append(gap[ok])
        all_targets.append(target[ok])
    if not all_gaps:
        return None
    gap, target = np.concatenate(all_gaps), np.concatenate(all_targets)
    if len(gap) < 30 or (gap * gap).sum() <= 0:
        return None
    phi = float((gap * target).sum() / (gap * gap).sum())
    residuals = target - phi * gap
    standard_error = float(
        np.sqrt((residuals**2).sum() / max(len(gap) - 1, 1) / (gap * gap).sum())
    )
    phi_bounded = float(np.clip(phi, *PHI_BOUNDS))
    return Fit(
        phi_bounded,
        standard_error,
        len(gap),
        float(np.sqrt(np.mean((target - phi_bounded * gap) ** 2))),
        float(np.sqrt(np.mean(target**2))),
        float(np.sqrt(np.mean((target - gap) ** 2))),
    )


@dataclass
class CohortData:
    """All cohort series for one country, with phi pooled as the data allow."""

    series: dict = field(default_factory=dict)  # (measure, edu) -> Series
    fits: dict = field(default_factory=dict)  # measure -> {h: Fit}
    source: dict = field(default_factory=dict)  # measure -> text
    borrowed: dict = field(default_factory=dict)  # measure -> where its phi comes from

    @classmethod
    def from_table(
        cls,
        table: pd.DataFrame,
        fits: Optional[dict] = None,
        max_year: Optional[int] = None,
        borrow: Optional[dict] = None,
    ) -> Optional["CohortData"]:
        """t: rows measure, education, age, year, value, ref, span, source for one
        country. fits: {measure: {h: Fit}} estimated elsewhere (pooled), else on t.
        borrow: measure -> (label, {h: Fit}) for statistics whose surveys cannot measure
        persistence themselves (too few or too coarse)."""
        if table is None or table.empty:
            return None
        data = cls()
        data.series = build_series(table, max_year)
        fits = fit_all(table, max_year) if fits is None else fits
        for measure in {k[0] for k in data.series}:
            measure_fits = fits.get(measure) or {}
            if not measure_fits and borrow and measure in borrow:
                data.borrowed[measure], measure_fits = borrow[measure]
            data.fits[measure] = measure_fits
            source = table.loc[table["measure"] == measure, "source"]
            data.source[measure] = str(source.iloc[0]) if len(source) else ""
        return data

    def get(self, measure: str, education: Optional[str]) -> Optional[Series]:
        for level in EDUCATION_FALLBACK.get(education, (education, "all")):
            found = self.series.get((measure, level))
            if found is not None:
                return found
        return None

    def latest_year(self, measure: str) -> Optional[int]:
        found = self.get(measure, "all")
        return int(found.years[-1]) if found is not None else None

    def phi(self, measure: str, horizon: int) -> float:
        """Share of a gap that lasts h years: estimated where the history measures it;
        below the first measured horizon it builds up linearly from 0, beyond the last
        one it is held."""
        fits = self.fits.get(measure, {})
        if not fits or horizon <= 0:
            return 0.0
        horizons = sorted(fits)
        if horizon in fits:
            return fits[horizon].phi
        if horizon > horizons[-1]:
            return fits[horizons[-1]].phi
        below = max([0] + [x for x in horizons if x < horizon])
        above = min(x for x in horizons if x > horizon)
        phi_below = 0.0 if below == 0 else fits[below].phi
        return phi_below + (fits[above].phi - phi_below) * (horizon - below) / (above - below)

    def gap_now(self, measure: str, education: Optional[str], age0: int, horizon: int) -> float:
        """The cohort now aged a0 vs the cohort h years older at the same ages (the
        longest measurable horizon up to h, between surveys interpolated)."""
        found = self.get(measure, education)
        if found is None or horizon <= 0:
            return 0.0
        year = int(found.years[-1])
        measurable = [
            x for x in found.horizons() if found.gap(age0, year, x) == found.gap(age0, year, x)
        ]
        if not measurable:
            return 0.0
        if horizon >= measurable[-1]:
            return found.gap(age0, year, measurable[-1])
        if horizon in measurable:
            return found.gap(age0, year, horizon)
        below = max([0] + [x for x in measurable if x < horizon])
        above = min(x for x in measurable if x > horizon)
        gap_below = 0.0 if below == 0 else found.gap(age0, year, below)
        return gap_below + (found.gap(age0, year, above) - gap_below) * (horizon - below) / (
            above - below
        )

    def adjustment(
        self,
        measure: str,
        education: Optional[str],
        age0: int,
        horizon: int,
        mode: str = "history",
    ) -> float:
        """phi_h x gap_h: how far the cohort now aged a0 will be from today's people
        aged a0 + h, when it gets there (relative units of the statistic).
        mode "full": the whole gap lasts (phi = 1); "off": none of it."""
        if mode == "off" or horizon <= 0:
            return 0.0
        gap = self.gap_now(measure, education, age0, horizon)
        if gap != gap:
            return 0.0
        return gap if mode == "full" else self.phi(measure, horizon) * gap

    def path(
        self, measure: str, education: Optional[str], age0: int, years: int, mode: str = "history"
    ) -> Optional[np.ndarray]:
        """The statistic relative to the all-ages reference for h = 0..years-1: today's
        level at a0 + h plus the lasting gap. NaN beyond the surveyed ages."""
        found = self.get(measure, education)
        if found is None:
            return None
        year = int(found.years[-1])
        return np.array(
            [
                _relative_at_age(found, age0 + horizon, year)
                + self.adjustment(measure, education, age0, horizon, mode)
                for horizon in range(years)
            ]
        )

    def level(self, measure: str, education: Optional[str], age: float) -> float:
        """The statistic itself at age a in the latest survey."""
        found = self.get(measure, education)
        if found is None:
            return float("nan")
        i = len(found.years) - 1
        row = found.level[i]
        ok = ~np.isnan(row)
        return float(np.interp(age, found.ages[ok], row[ok])) if ok.any() else float("nan")


def fit_all(table: pd.DataFrame, max_year: Optional[int] = None) -> dict:
    """{measure: {h: Fit}} pooled over every group (education, countries) in t."""
    series = build_series(table, max_year)
    fits_by_measure = {}
    for measure in {k[0] for k in series}:
        group_series = [one for k, one in series.items() if k[0] == measure]
        fits = {}
        for horizon in sorted({horizon for one in group_series for horizon in one.horizons()}):
            fit = fit_phi(group_series, horizon)
            if fit is not None:
                fits[horizon] = fit
        fits_by_measure[measure] = fits
    return fits_by_measure


def _relative_at_age(series: Series, age: float, year: int) -> float:
    i = (year - int(series.years[0])) // series.step
    row = series.relative[i]
    ok = ~np.isnan(row)
    if not ok.any() or age > series.ages[ok][-1] or age < series.ages[ok][0]:
        return float("nan")
    return float(np.interp(age, series.ages[ok], row[ok]))


def build_series(table: pd.DataFrame, max_year: Optional[int] = None) -> dict:
    """(measure, edu[, iso3]) -> Series on a regular grid. Age bands become single years
    by interpolating between band midpoints."""
    series = {}
    if max_year is not None:
        table = table[table["year"] <= max_year]
    multi = "iso3" in table and table["iso3"].nunique() > 1
    keys = ["measure", "education"] + (["iso3"] if multi else [])
    for key, rows in table.groupby(keys):
        measure, education = key[0], key[1]
        kind = TRANSFORM.get(measure, "log")
        survey_years = np.array(sorted(rows["year"].unique()), int)
        if len(survey_years) < 2:
            continue
        step = int(np.min(np.diff(survey_years)))
        years = np.arange(survey_years[0], survey_years[-1] + 1, step)
        all_ages = rows["age"].to_numpy(float)
        ages = np.arange(int(np.ceil(all_ages.min())), int(np.floor(all_ages.max())) + 1)
        relative = np.full((len(years), len(ages)), np.nan)
        level = np.full_like(relative, np.nan)
        reference = {}
        for year, year_rows in rows.groupby("year"):
            if (year - years[0]) % step:
                continue
            i = (int(year) - int(years[0])) // step
            year_rows = year_rows.sort_values("age")
            relative_values = to_relative(
                year_rows["value"].to_numpy(float), year_rows["ref"].to_numpy(float), kind
            )
            ok = ~np.isnan(relative_values) & np.isfinite(relative_values)
            if ok.sum() < 2:
                continue
            row_ages = year_rows["age"].to_numpy(float)[ok]
            inside = (ages >= row_ages.min()) & (ages <= row_ages.max())
            relative[i, inside] = np.interp(ages[inside], row_ages, relative_values[ok])
            level[i, inside] = np.interp(
                ages[inside], row_ages, year_rows["value"].to_numpy(float)[ok]
            )
            reference[int(year)] = float(year_rows["ref"].iloc[0])
        span = int(rows["span"].iloc[0]) if "span" in rows and rows["span"].notna().any() else 1
        series[tuple(key) if multi else (measure, education)] = Series(
            measure, education, kind, years, ages, relative, level, reference, step, span
        )
    return series
