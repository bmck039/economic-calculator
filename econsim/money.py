"""Money arithmetic: rolling values between years, annuities, interpolation."""

from __future__ import annotations

import numpy as np


def value_at_age(points: list[tuple[float, float]], age: float) -> float:
    ages = [age for age, _ in points]
    values = [value for _, value in points]
    return float(np.interp(age, ages, values))


def replacement_rate_in_month(nrr: dict[int, float], month: int) -> float:
    """Household net replacement rate (fraction) in the m-th month of unemployment,
    from OECD TaxBEN values at 2, 6, 12 and 24 months."""
    for months in sorted(nrr):
        if month <= months:
            return nrr[months] / 100
    return nrr[max(nrr)] / 100 if nrr else 0.0


def zero_if_missing(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if x != x else x


def replacement_rate_at(rate_by_wage_multiple: dict, wage_multiple: float) -> float:
    """Net replacement rate (%) at `rel` x the average wage: linear in log(earnings)
    between the OECD's 0.5 / 1 / 2 x AW points, flat outside them."""
    points = sorted(rate_by_wage_multiple.items())
    if wage_multiple <= points[0][0]:
        return points[0][1]
    for (low_multiple, low_rate), (high_multiple, high_rate) in zip(points, points[1:]):
        if wage_multiple <= high_multiple:
            weight = (np.log(wage_multiple) - np.log(low_multiple)) / (
                np.log(high_multiple) - np.log(low_multiple)
            )
            return low_rate + (high_rate - low_rate) * weight
    return points[-1][1]


def roll_to_year(
    value: float, from_year, to_year: int, inflation: float, cpi: dict | None = None
) -> float:
    """Move a money value from its data year to the start year: actual CPI where it is
    known, `inflation` after that."""
    try:
        year = int(str(from_year)[:4])
    except (TypeError, ValueError):
        return value
    cpi_growth = 1.0
    if cpi and to_year < year and to_year in cpi:  # back in time: actual CPI
        top = min(year, max(cpi))
        return value * cpi[to_year] / cpi[top] / (1 + inflation / 100) ** (year - top)
    if cpi and year in cpi:
        last = min(max(cpi), to_year)
        if last > year:
            cpi_growth = cpi[last] / cpi[year]
            year = last
    return value * cpi_growth * (1 + inflation / 100) ** max(to_year - year, 0)


def annual_payment(principal: float, rate: float, years: float) -> float:
    """Yearly payment (rate as a fraction)."""
    if years <= 0:
        return principal * rate
    if rate <= 0:
        return principal / years
    monthly_rate = rate / 12
    months = years * 12
    return principal * monthly_rate / (1 - (1 + monthly_rate) ** -months) * 12


def loan_for_payment(payment_year: float, rate: float, years: float) -> float:
    """Loan supported by a yearly payment."""
    if payment_year <= 0:
        return 0.0
    if years <= 0:
        return payment_year / rate if rate > 0 else float("inf")
    if rate <= 0:
        return payment_year * years
    monthly_rate = rate / 12
    months = years * 12
    return payment_year / 12 * (1 - (1 + monthly_rate) ** -months) / monthly_rate
