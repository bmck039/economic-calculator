"""Inputs of a simulation: every default resolved with its source (resolve), starting
wealth, the horizon, pay and unemployment by age and degree."""

from __future__ import annotations

import numpy as np

from .assumptions import LAST_SURVIVOR_YEARS, PAY_BANDS, START_WEALTH_EDUCATION
from .model import EDUCATION, CountryData, Plan, Sourced, age_band
from .money import zero_if_missing


def pay_factor_for_education(
    country_data: CountryData, education: str | None, age: float
) -> float:
    """Full-time pay for `education` relative to all education levels at `age` (OECD EAG
    relative earnings), interpolated between age-band midpoints; 1 if unknown."""
    if not education or not country_data.pay_by_education:
        return 1.0
    factor_by_age = [
        (midpoint, country_data.pay_by_education[(education, band)])
        for midpoint, band in PAY_BANDS
        if (education, band) in country_data.pay_by_education
    ]
    if not factor_by_age:
        return 1.0
    return float(
        np.interp(age, [age for age, _ in factor_by_age], [factor for _, factor in factor_by_age])
    )


def unemployment_rate_for(country_data: CountryData, age: int, education: str | None):
    """Unemployment rate (%) for the age band and degree, with its Sourced (or None)."""
    rate = (
        country_data.labour.get(("unemployment", age_band(age), education or "all"))
        if country_data.labour
        else None
    )
    return (rate.value, rate) if rate is not None else (None, None)


def resolve(plan: Plan, country_data: CountryData) -> dict:
    """Merge plan overrides with data defaults; returns value + provenance."""
    out: dict = {}
    for part in (
        _prices_and_costs,
        _earners,
        _price_outlook,
        _years_ahead,
        _savings,
        _student_loans,
        _mortgage_outlook,
        _household_costs,
    ):
        part(plan, country_data, out)
    out.update(start_wealth_inputs(plan, country_data, out))
    return out


def _pick(override, sourced, unit=""):
    """A plan's own value (user input), else the data default with its source."""
    if override is not None:
        return {
            "value": float(override),
            "source": "user input",
            "estimated": False,
            "year": None,
            "quality": "",
            "unit": unit or sourced.unit,
        }
    return {
        "value": float(sourced.value),
        "source": sourced.source,
        "estimated": sourced.estimated,
        "year": sourced.year,
        "quality": sourced.quality,
        "unit": sourced.unit,
        "note": sourced.note,
    }


def _prices_and_costs(plan: Plan, country_data: CountryData, out: dict) -> None:
    """Inflation, real wage growth and the plan's main costs (wedding, home, rent,
    emergencies)."""
    rates = country_data.rates or {}
    inflation_default = float(rates.get("inflation_target", 2.0))
    real_wage_growth = country_data.past_real_wage_growth.value
    if country_data.household_rules.get(
        "real_wage_growth", float("nan")
    ) == country_data.household_rules.get("real_wage_growth", 0):
        real_wage_growth_default = float(real_wage_growth)  # curated projection
    else:
        real_wage_growth_default = (
            float(min(max(real_wage_growth, 0.0), 1.0))
            if real_wage_growth == real_wage_growth
            else 0.5
        )
    outlook = country_data.inflation_outlook or {}
    if plan.inflation is None and "inflation_5y5y" in outlook:
        value, per, source = outlook["inflation_5y5y"]
        inflation_source = country_data.past_inflation.with_value(
            round(value, 2),
            source=f"what bond markets expect after the next 5 years: 5-year, "
            f"5-year-forward inflation {value:.2f}% ({source}, {per}); CPI-linked Treasuries vs "
            f"nominal ones",
            estimated=True,
        )
    else:
        inflation_source = country_data.past_inflation.with_value(
            inflation_default,
            source=f"central-bank inflation target ({inflation_default:g}%); "
            f"10-year history {country_data.past_inflation.value:.1f}%/yr",
            estimated=True,
        )
    out.update(
        {
            "inflation": _pick(plan.inflation, inflation_source, "%"),
            "real_wage_growth": _pick(
                plan.real_wage_growth,
                (
                    country_data.wage_trend
                    if plan.wage_outlook == "trend" and country_data.wage_trend is not None
                    else country_data.past_real_wage_growth.with_value(
                        real_wage_growth_default, estimated=True
                    )
                ),
                "%",
            ),
            "wedding_cost": _pick(plan.wedding_cost, country_data.wedding_cost),
            "home_price": _pick(plan.home_price, country_data.home_price),
            "down_payment_pct": _pick(plan.down_payment_pct, country_data.down_payment_pct, "%"),
            "transfer_tax_pct": _pick(plan.transfer_tax_pct, country_data.transfer_tax_pct, "%"),
            "mortgage_rate": _pick(plan.mortgage_rate, country_data.mortgage_rate, "%"),
            "rent": _pick(plan.rent, country_data.rent),
            "emergency_annual_cost": _pick(
                plan.emergency_annual_cost, country_data.emergency_expense_size
            ),
        }
    )


def _earners(plan: Plan, country_data: CountryData, out: dict) -> None:
    """Each earner's pay factor for their degree and unemployment rate."""
    for i, e in enumerate(plan.earners):
        if e.education:
            label = f"P{i + 1} degree"
            out[f"{label}: pay vs all degrees"] = {
                "value": pay_factor_for_education(country_data, e.education, e.age)
                if plan.education_pay
                else 1.0,
                "unit": "x",
                "source": (
                    country_data.pay_by_education_source.source
                    if country_data.pay_by_education_source and plan.education_pay
                    else "not applied (pay = all-degree profile)"
                ),
                "year": country_data.pay_by_education_source.year
                if country_data.pay_by_education_source
                else None,
                "estimated": bool(
                    country_data.pay_by_education_source
                    and country_data.pay_by_education_source.estimated
                ),
                "quality": "B",
                "note": f"{EDUCATION.get(e.education, e.education)}, at age {e.age}; "
                + (
                    country_data.pay_by_education_source.note
                    if country_data.pay_by_education_source
                    else ""
                ),
            }
        rate, source = unemployment_rate_for(country_data, e.age, e.education)
        if source is not None:
            out[
                f"P{i + 1} unemployment rate (age {age_band(e.age)}, "
                f"{(e.education or 'all degrees').replace('_', ' ')})"
            ] = {
                "value": rate,
                "unit": "%",
                "source": source.source,
                "year": source.year,
                "estimated": source.estimated,
                "quality": source.quality,
                "note": source.note,
            }


def _price_outlook(plan: Plan, country_data: CountryData, out: dict) -> None:
    """Home prices and rents vs incomes, their recent trends, near-term inflation."""
    outlook = country_data.inflation_outlook or {}
    real_wage_growth = out["real_wage_growth"]["value"]
    out["home_real_appreciation"] = (
        {"value": float(plan.home_real_appreciation), "source": "user input", "unit": "%"}
        if plan.home_real_appreciation is not None
        else {
            "value": real_wage_growth,
            "source": "= real wage growth (house prices and rents keep pace with "
            "incomes; long-run price-to-income ratios are stable)",
            "unit": "%",
            "estimated": True,
        }
    )
    if plan.home_real_appreciation is None and plan.home_outlook == "trend":
        for key, trend in (
            ("home_trend_10y", country_data.home_trend),
            ("rent_trend_10y", country_data.rent_trend),
        ):
            if trend is not None:
                out[key] = {
                    "value": trend.value,
                    "unit": "%",
                    "source": trend.source,
                    "year": trend.year,
                    "estimated": False,
                    "quality": "A",
                    "note": f"{trend.note}; for the next 10 years, then with incomes",
                }
    if plan.inflation is None and "inflation_5y" in outlook:
        value, per, source = outlook["inflation_5y"]
        out["inflation_next_5y"] = {
            "value": round(value, 2),
            "unit": "%",
            "year": per,
            "estimated": True,
            "quality": "B",
            "source": f"5-year breakeven inflation ({source}, {per}): "
            "what bond markets expect for the next 5 years",
        }


def _years_ahead(plan: Plan, country_data: CountryData, out: dict) -> None:
    """Retirement age and the horizon."""
    retirement_age = country_data.retirement_age
    default = (
        retirement_age
        if retirement_age is not None
        else Sourced(67.0, "age", "assumption: no OECD data", None, True, "C")
    )
    exits, normal_now = country_data.exit_age, country_data.retirement_age_now
    if retirement_age is not None and exits and normal_now:
        # people leave work as far before the normal age as they do now (early
        # retirement, disability, unemployment near the end of a career)
        latest = max(exits)
        gap = max(normal_now - exits[latest], 0.0)
        default = Sourced(
            round(retirement_age.value - gap, 1),
            "age",
            f"OECD Pensions at a Glance: the normal age for today's entrants "
            f"({retirement_age.value:g}) less how far before the normal age people leave "
            f"work now ({gap:.1f} years: average exit age {exits[latest]:.1f} in {latest}, "
            f"normal age {normal_now:g})",
            retirement_age.year,
            False,
            "B",
            "men and women averaged",
        )
    out["retirement_age"] = _pick(plan.retirement_age, default, "age")
    out["horizon_age"] = _pick(plan.horizon_age, horizon_default(plan, country_data), "age")


def _savings(plan: Plan, country_data: CountryData, out: dict) -> None:
    """How households hold their savings, and what each part earns."""
    rates = country_data.rates or {}
    portfolio = country_data.portfolio or {}
    portfolio_source = (
        f"{portfolio.get('source', 'OECD')} {portfolio.get('year', '')}".strip()
        + "; whole-household-sector totals, so weighted toward wealthier savers"
    )
    if plan.equity_share is not None:
        out["equity_share"] = {
            "value": round(float(plan.equity_share) * 100, 1),
            "unit": "% of investments",
            "source": "user input",
        }
    elif portfolio.get("equity_share_typical") is not None:
        out["equity_share"] = {
            "value": round(float(portfolio["equity_share_typical"]) * 100, 1),
            "unit": "% of investments",
            "quality": "B",
            "estimated": False,
            "year": portfolio.get("year"),
            "source": "typical households (bottom 70% by wealth): "
            + str(portfolio.get("equity_share_typical_source", "")),
            "note": "the whole household sector holds "
            f"{100 * float(portfolio['equity_share']):.0f}% "
            "(OECD), led by the wealthiest",
        }
    elif portfolio.get("equity_share") is not None:
        out["equity_share"] = {
            "value": round(float(portfolio["equity_share"]) * 100, 1),
            "unit": "% of investments",
            "source": portfolio_source,
            "year": portfolio.get("year"),
            "quality": "B",
            "estimated": bool(portfolio.get("estimated")),
            "note": "listed shares + investment funds (counted as shares) vs bonds + life "
            "insurance (insurers hold mostly bonds)",
        }
    else:
        out["equity_share"] = {
            "value": 60.0,
            "unit": "% of investments",
            "source": "assumption: no balance-sheet data",
            "estimated": True,
            "quality": "C",
        }
    equity_share = out["equity_share"]["value"] / 100
    if plan.deposit_share is not None:
        out["deposit_share"] = {
            "value": float(plan.deposit_share),
            "unit": "% of savings",
            "source": "user input",
        }
    elif portfolio.get("deposit_share_typical") is not None:
        out["deposit_share"] = {
            "value": round(float(portfolio["deposit_share_typical"]) * 100, 1),
            "unit": "% of savings",
            "quality": "B",
            "estimated": False,
            "year": portfolio.get("year"),
            "source": "typical households (bottom 70% by wealth): "
            + str(portfolio.get("deposit_share_typical_source", "")),
            "note": f"the whole household sector: {100 * float(portfolio['deposit_share']):.0f}% "
            "(OECD)",
        }
    elif portfolio.get("deposit_share") is not None:
        out["deposit_share"] = {
            "value": round(float(portfolio["deposit_share"]) * 100, 1),
            "unit": "% of savings above the emergency fund",
            "source": portfolio_source,
            "year": portfolio.get("year"),
            "quality": "B",
            "estimated": bool(portfolio.get("estimated")),
            "note": "bank deposits as a share of households' free financial savings "
            "(deposits, bonds, listed shares, funds, life insurance; not pensions or own "
            "businesses); a typical household holds even more in deposits",
        }
    else:
        out["deposit_share"] = {
            "value": 0.0,
            "unit": "% of savings",
            "source": "assumption: no balance-sheet data (all invested)",
            "estimated": True,
            "quality": "C",
        }
    yield_10_year = rates.get("y10")
    if plan.return_nominal is not None:
        out["return_nominal"] = _pick(plan.return_nominal, Sourced(0.0), "%")
    elif yield_10_year is not None:
        expected_return = yield_10_year + equity_share * plan.equity_premium - plan.fund_fees
        out["return_nominal"] = {
            "value": round(expected_return, 2),
            "unit": "%",
            "year": rates.get("y10_period"),
            "estimated": True,
            "quality": "B",
            "source": f"today's 10-year government yield {yield_10_year:.2f}% "
            f"({rates.get('y10_source')}, "
            f"{rates.get('y10_period')}) + {equity_share:.0%} in shares x "
            f"{plan.equity_premium:g}% equity premium - {plan.fund_fees:g}% fees",
            "note": "the yield is the market's price for the next decade; the premium is "
            "between the long-run world equity premium over bonds since 1900 (~3%, "
            "Dimson-Marsh-Staunton) and current implied estimates (~4%)",
        }
    else:
        out["return_nominal"] = {
            "value": 5.0,
            "unit": "%",
            "source": "assumption: no yield data",
            "estimated": True,
            "quality": "C",
        }
    short_rate = rates.get("short_rate")
    on, term = rates.get("deposit_overnight"), rates.get("deposit_term")
    if plan.cash_return is not None:
        out["cash_return"] = _pick(plan.cash_return, Sourced(0.0), "%")
    elif on is not None:
        out["cash_return"] = {
            "value": round(float(on), 2),
            "unit": "%",
            "year": rates.get("deposit_overnight_period"),
            "estimated": bool(rates.get("deposit_overnight_estimated")),
            "quality": "B",
            "source": "what banks pay households on overnight / savings deposits now: "
            f"{rates.get('deposit_overnight_source')} ({rates.get('deposit_overnight_period')})",
            "note": "the emergency fund sits in an instant-access account",
        }
    else:
        out["cash_return"] = (
            {
                "value": round(max(short_rate - 0.5, 0.0), 2),
                "unit": "%",
                "estimated": True,
                "year": rates.get("short_rate_period"),
                "quality": "B",
                "source": f"today's 3-month rate {short_rate:.2f}% "
                f"({rates.get('short_rate_source')}, "
                f"{rates.get('short_rate_period')}) - 0.5 bank margin",
            }
            if short_rate is not None
            else {"value": 2.0, "unit": "%", "source": "assumption", "estimated": True}
        )
    if plan.deposit_return is not None:
        out["deposit_return"] = _pick(plan.deposit_return, Sourced(0.0), "%")
    elif on is not None and term is not None:
        overnight_share = portfolio.get("overnight_share")
        overnight_share = 0.6 if overnight_share is None else float(overnight_share)
        out["deposit_return"] = {
            "value": round(overnight_share * on + (1 - overnight_share) * term, 2),
            "unit": "%",
            "quality": "B",
            "year": rates.get("deposit_term_period"),
            "estimated": bool(rates.get("deposit_term_estimated")),
            "source": f"{overnight_share:.0%} overnight at {on:.2f}% + {1 - overnight_share:.0%} "
            "fixed-term at "
            f"{term:.2f}% ({rates.get('deposit_term_source')}); mix of households' deposits "
            "from the OECD balance sheets",
            "note": "banks pass on only part of market rates to savers",
        }
    else:
        out["deposit_return"] = dict(out["cash_return"])


def _student_loans(plan: Plan, country_data: CountryData, out: dict) -> None:
    """Student-loan interest rate and repayment years."""
    yield_10_year = (country_data.rates or {}).get("y10")
    us_rate = (
        6.52,
        "US federal Direct Loans for undergraduates 2026-27 (May 2026 10-year "
        "Treasury auction 4.47% + 2.05; fixed for the life of the loan)",
        2026,
    )
    if plan.student_loan_rate is not None:
        out["student_loan_rate"] = {
            "value": float(plan.student_loan_rate),
            "unit": "%",
            "source": "user input",
        }
    elif country_data.iso3 == "USA":
        out["student_loan_rate"] = {
            "value": us_rate[0],
            "unit": "%",
            "source": us_rate[1],
            "year": us_rate[2],
            "quality": "A",
            "note": "graduate loans 8.07%, PLUS 9.07%",
        }
    elif country_data.iso3 == "GBR":
        out["student_loan_rate"] = {
            "value": out["inflation"]["value"],
            "unit": "%",
            "source": "England Plan 5 loans (from 2023): RPI "
            "inflation (here: the inflation input)",
            "quality": "A",
            "note": "repaid at 9% of pay above GBP 25,000; written off after 40 years",
        }
    elif country_data.iso3 == "CAN":
        out["student_loan_rate"] = {
            "value": 0.0,
            "unit": "%",
            "quality": "B",
            "source": "federal Canada Student Loans: interest-free since April 2023",
            "note": "provincial parts vary; set the rate if yours has one",
        }
    else:
        out["student_loan_rate"] = {
            "value": round(float(yield_10_year), 2) if yield_10_year is not None else 3.0,
            "unit": "%",
            "estimated": True,
            "quality": "C",
            "source": "assumption: state student loans track "
            "government borrowing costs (= today's 10-year yield; "
            "e.g. NL DUO uses the 5-year bond rate)",
        }
    out["student_loan_years"] = (
        {"value": int(plan.student_loan_years), "unit": "years", "source": "user input"}
        if plan.student_loan_years is not None
        else {
            "value": 10,
            "unit": "years",
            "source": "US standard repayment plan (10 years)"
            + (
                "; in the UK repayments are income-based instead"
                if country_data.iso3 == "GBR"
                else ""
            ),
        }
    )


def _mortgage_outlook(plan: Plan, country_data: CountryData, out: dict) -> None:
    """What mortgages cost once today's fixed period is over."""
    rates = country_data.rates or {}
    yield_10_year = rates.get("y10")
    future_rate = rates.get("mortgage_rate_future")
    if plan.rate_outlook == "market" and future_rate is not None:
        out["mortgage_rate_after_fixation"] = {
            "value": float(future_rate),
            "unit": "%",
            "year": rates.get("y10_period"),
            "quality": "B",
            "estimated": True,
            "source": "today's mortgage rate moved by the change in short "
            "rates the market expects: "
            + (
                f"{rates['mortgage_rate_now']:.2f}% + ({yield_10_year:.2f}% 10-year yield - 0.5 "
                "term "
                f"premium - {rates['short_rate']:.2f}% 3-month rate)"
                if {"mortgage_rate_now", "short_rate"} <= set(rates) and yield_10_year is not None
                else "rates.csv"
            ),
        }
    else:
        long_run_rate = zero_if_missing((country_data.lending_rules or {}).get("rate_longrun"))
        out["mortgage_rate_after_fixation"] = {
            "value": long_run_rate or out["mortgage_rate"]["value"],
            "unit": "%",
            "estimated": True,
            "source": (country_data.lending_rules or {}).get(
                "rate_longrun_source", "lending.csv long-run average"
            )
            if long_run_rate
            else "= today's rate",
        }


def _household_costs(plan: Plan, country_data: CountryData, out: dict) -> None:
    """What households pay (incl. housing) vs the CPI: shown, not simulated."""
    outlook = country_data.inflation_outlook or {}
    if "hci_5y" in outlook:
        household_costs_5_years, cpi_5_years = (
            outlook["hci_5y"],
            outlook.get("cpi_5y", (float("nan"),)),
        )
        household_costs_12_months, cpi_12_months = (
            outlook.get("hci_12m", (float("nan"),)),
            outlook.get("cpi_12m", (float("nan"),)),
        )
        household_costs_10_years, cpi_10_years = (
            outlook.get("hci_10y", (float("nan"),)),
            outlook.get("cpi_10y", (float("nan"),)),
        )
        out["household_costs_5y"] = {
            "value": round(household_costs_5_years[0], 2),
            "unit": "%/yr",
            "year": household_costs_5_years[1],
            "quality": "B",
            "estimated": True,
            "source": household_costs_5_years[2],
            "note": f"what households pay rose {household_costs_12_months[0]:.1f}% in the last 12 "
            "months, "
            f"{household_costs_5_years[0]:.1f}%/yr over 5 years and "
            f"{household_costs_10_years[0]:.1f}%/yr over 10 (CPI: {cpi_12_months[0]:.1f}%, "
            f"{cpi_5_years[0]:.1f}%, {cpi_10_years[0]:.1f}%). The gap is housing: the CPI counts "
            "owners' "
            "costs as an imputed rent, not home prices and mortgage interest. The "
            "simulation prices your own housing, rent and each budget line directly - "
            "see 'your own inflation' in the results - so this is shown, not added again",
        }


def start_wealth_value(country_data: CountryData, statistic: str, age: int, education: str | None):
    """What couples of this age (head) and degree hold now (US: SCF), with its year."""
    table = country_data.start_wealth
    if table is None or len(table) == 0:
        return None
    for e, household_type in (
        (START_WEALTH_EDUCATION.get(education or "", "all"), "couple"),
        ("all", "couple"),
        (START_WEALTH_EDUCATION.get(education or "", "all"), "all"),
        ("all", "all"),
    ):
        rows = table[
            (table["statistic"] == statistic)
            & (table["education"] == e)
            & (table["household_type"] == household_type)
        ]
        # only where families of about this age were surveyed (no extrapolation)
        if len(rows) >= 2 and rows["age"].min() - 1 <= age <= rows["age"].max() + 1:
            rows = rows.sort_values("age")
            value = float(np.interp(age, rows["age"], rows["value"]))
            source = str(rows["source"].iloc[0]) if "source" in rows else ""
            return value, int(rows["year"].iloc[0]), e, household_type, source
    return None


def owns_at_start(plan: Plan, country_data: CountryData) -> bool:
    if plan.with_parents:  # at its parents': no home of its own yet
        return False
    if plan.own_home is not None:
        return bool(plan.own_home)
    earner1 = plan.earners[0]
    return (
        plan.buy_house_age is not None
        and earner1.age >= plan.buy_house_age
        and start_wealth_value(country_data, "owner_home", earner1.age, earner1.education)
        is not None
    )


def start_wealth_inputs(plan: Plan, country_data: CountryData, out: dict) -> dict:
    """Starting balances: what you enter, else what families like yours hold at your age
    (US: Survey of Consumer Finances; euro area: ECB HFCS; elsewhere none - enter yours)."""
    earner1 = plan.earners[0]
    balances = {}
    own = owns_at_start(plan, country_data)

    def add_balance(key, override, statistic, note):
        if override is not None:
            balances[key] = {
                "value": float(override),
                "unit": country_data.currency,
                "source": "user input",
            }
            return
        found = start_wealth_value(country_data, statistic, earner1.age, earner1.education)
        if found is None:
            balances[key] = {
                "value": 0.0,
                "unit": country_data.currency,
                "estimated": True,
                "source": "none assumed (no survey of household wealth by age "
                "loaded for this country): enter yours",
            }
            return
        value, year, education, household_type, source = found
        if "HFCS" in source:
            text = (
                f"{source}: median for households with the reference person aged "
                f"{earner1.age} (between the survey's 10-year age bands)"
            )
        else:
            text = (
                f"Federal Reserve SCF {year}: median for "
                f"{'couples' if household_type == 'couple' else 'families'} with the head aged "
                f"{earner1.age} (7-year window)"
                + (
                    ""
                    if education == "all"
                    else f", {'with' if education == 'degree' else 'without'} a bachelor's degree"
                )
            )
        balances[key] = {
            "value": round(value, -2),
            "unit": country_data.currency,
            "year": year,
            "quality": "A" if "HFCS" not in source else "B",
            "estimated": False,
            "source": text,
            "note": note,
        }

    balances["own_home"] = {
        "value": float(own),
        "unit": "",
        "source": "user input"
        if plan.own_home is not None
        else "planned buying age reached: owning, as the owners of this age surveyed"
        if own
        else "renting at the start",
    }
    if own:
        add_balance(
            "starting_savings",
            plan.starting_savings,
            "owner_fin",
            "home owners' financial assets (incl. retirement accounts, which are split off)",
        )
        add_balance(
            "starting_retirement",
            plan.starting_retirement,
            "owner_retirement",
            "home owners' retirement accounts (401k, IRA)",
        )
        add_balance("home_value_now", plan.home_value_now, "owner_home", "owners' primary home")
        add_balance(
            "mortgage_now",
            plan.mortgage_now,
            "owner_mortgage",
            "owners' mortgage and home-equity debt (0 for the many who have paid off)",
        )
        if balances["home_value_now"]["value"] <= 0:
            balances["home_value_now"] = {
                "value": out["home_price"]["value"],
                "unit": country_data.currency,
                "estimated": True,
                "source": "the typical home price (enter your home's value)",
            }
            if plan.mortgage_now is None:
                balances["mortgage_now"] = {
                    "value": 0.5 * out["home_price"]["value"],
                    "unit": country_data.currency,
                    "estimated": True,
                    "source": "assumption: half the value still owed (enter your balance)",
                }
        long_run_rate = zero_if_missing((country_data.lending_rules or {}).get("rate_longrun"))
        balances["mortgage_rate_now"] = (
            {"value": float(plan.mortgage_rate_now), "unit": "%", "source": "user input"}
            if plan.mortgage_rate_now is not None
            else {
                "value": long_run_rate or out["mortgage_rate"]["value"],
                "unit": "%",
                "estimated": True,
                "quality": "B",
                "source": "average rate on new loans over the last 20 years ("
                + (country_data.lending_rules or {}).get("rate_longrun_source", "")
                + "): existing loans were "
                "taken out and refinanced over many years (FHFA reports ~4% on outstanding US "
                "mortgages)",
            }
        )
        balance, home_value = (
            balances["mortgage_now"]["value"],
            max(balances["home_value_now"]["value"], 1.0),
        )
        balances["mortgage_years_left"] = (
            {"value": int(plan.mortgage_years_left), "unit": "years", "source": "user input"}
            if plan.mortgage_years_left is not None
            else {
                "value": int(min(max(round(30 * balance / (0.85 * home_value)), 5), 30))
                if balance > 0
                else 0,
                "unit": "years",
                "estimated": True,
                "quality": "C",
                "source": "assumption: a 30-year loan for 85% of the value, paid down in "
                "proportion to the balance left",
            }
        )
    else:
        add_balance(
            "starting_savings",
            plan.starting_savings,
            "renter_fin",
            "renters' financial assets incl. retirement accounts (split off below)",
        )
        add_balance(
            "starting_retirement",
            plan.starting_retirement,
            "renter_retirement",
            "renters' retirement accounts (401k, IRA)",
        )
    # the medians of a total and of a part do not subtract exactly; the part is capped
    savings = balances["starting_savings"]
    retirement = balances["starting_retirement"]
    if savings.get("source") != "user input" and retirement.get("source") != "user input":
        in_retirement_accounts = min(retirement["value"], savings["value"])
        balances["starting_retirement"] = dict(retirement, value=round(in_retirement_accounts, -2))
        balances["starting_savings"] = dict(
            savings,
            value=round(max(savings["value"] - in_retirement_accounts, 0.0), -2),
            note=savings.get("note", "") + " - less the retirement accounts",
        )
    return balances


def life_expectancy_65(country_data: CountryData, year: int, sex: str = "female") -> float | None:
    """Age a 65-year-old is expected to reach in `year`, interpolated between today's value
    and the 2065 projection (OECD Pensions at a Glance / UN WPP); flat outside."""
    points = sorted(
        (year, value) for (sex_, year), value in (country_data.le65 or {}).items() if sex_ == sex
    )
    if not points:
        return None
    if year <= points[0][0]:
        return points[0][1]
    for (year0, value0), (year1, value1) in zip(points, points[1:]):
        if year <= year1:
            return value0 + (value1 - value0) * (year - year0) / (year1 - year0)
    return points[-1][1]


def horizon_default(plan: Plan, country_data: CountryData) -> Sourced:
    """P1 age to plan to: the longer-living partner's projected age at death (women's
    life expectancy at 65 in the year each partner turns 65) + a last-survivor margin."""
    best, how = None, ""
    adults = plan.earners[:1] if plan.single else plan.earners
    margin = 0.0 if plan.single else LAST_SURVIVOR_YEARS
    for e in adults:
        life_expectancy = life_expectancy_65(country_data, plan.start_year + 65 - e.age)
        if life_expectancy is None:
            continue
        horizon = life_expectancy + margin + (plan.earners[0].age - e.age)
        if best is None or horizon > best:
            best = horizon
            how = (
                f"women's life expectancy at 65 in {plan.start_year + 65 - e.age} = "
                f"{life_expectancy:.1f}"
            )
    if best is None:
        return Sourced(90.0, "age", "assumption: no life-expectancy data", None, True, "C")
    return Sourced(
        float(min(round(best), 105)),
        "age",
        "OECD Pensions at a Glance (UN World "
        "Population Prospects): projected life expectancy at 65",
        None,
        True,
        "B",
        how
        if plan.single
        else f"{how}, + {LAST_SURVIVOR_YEARS:g} years because a couple"
        " plans for the longer-living partner",
    )
