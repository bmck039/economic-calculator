"""Tax calculations.

Local tax: average income-tax and employee social-security rates for a single
person at several multiples of the national average wage (OECD / Eurostat tax-benefit
models), interpolated linearly in income and extrapolated above the top point with
the published marginal rate. Each partner is taxed individually (joint-filing /
income-splitting countries such as Germany or France will be slightly overstated for
unequal couples).

US citizens abroad: federal income tax still applies. We compute the two standard
routes and keep the cheaper one each year:
  A) Foreign Earned Income Exclusion (FEIE, per spouse) + foreign housing exclusion,
     with the "stacking" rule, plus a Foreign Tax Credit (FTC) for local income tax on
     the non-excluded part. The refundable child tax credit is not allowed with FEIE.
  B) FTC only: US tax on all income minus a credit for local income tax (excess
     credits are not carried forward here - conservative).
Local social security is not creditable; with a totalization agreement it replaces
US Social Security. A local employer does not withhold US FICA; a US employer in a
country without an agreement does (option `us_employer`).
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import TaxPoint
from .params import parse_rate_brackets, us_federal_rules, us_standard_deduction


def local_rates(
    gross: float, average_wage: float, points: list[TaxPoint], marginal_top: float | None
) -> tuple[float, float]:
    """(income tax, employee SSC) in currency for one earner's annual gross."""
    if gross <= 0 or not points:
        return 0.0, 0.0
    sorted_points = sorted(points, key=lambda point: point.average_wage_multiple)
    x = gross / average_wage
    if x <= sorted_points[0].average_wage_multiple:
        point = sorted_points[0]
        # below the lowest modelled wage, scale the average rate down linearly to 0
        # at zero income (allowances make low incomes pay proportionally less)
        k = x / point.average_wage_multiple
        return gross * point.income_tax_rate * k, gross * point.ssc_rate * (0.5 + 0.5 * k)
    if x >= sorted_points[-1].average_wage_multiple:
        point = sorted_points[-1]
        top_gross = point.average_wage_multiple * average_wage
        it, ssc = top_gross * point.income_tax_rate, top_gross * point.ssc_rate
        if marginal_top is not None:
            # NPMTR includes employee SSC; SSC is often capped, so put all of the
            # extra into income tax and keep SSC at its top-point level
            it += max(marginal_top - point.ssc_rate * 0.5, 0) * (gross - top_gross)
            ssc += point.ssc_rate * 0.5 * (gross - top_gross)
        else:
            it, ssc = gross * point.income_tax_rate, gross * point.ssc_rate
        return it, ssc
    for lower, upper in zip(sorted_points, sorted_points[1:]):
        if lower.average_wage_multiple <= x <= upper.average_wage_multiple:
            weight = (x - lower.average_wage_multiple) / (
                upper.average_wage_multiple - lower.average_wage_multiple
            )
            income_tax_rate = lower.income_tax_rate + weight * (
                upper.income_tax_rate - lower.income_tax_rate
            )
            ssc_rate = lower.ssc_rate + weight * (upper.ssc_rate - lower.ssc_rate)
            return gross * income_tax_rate, gross * ssc_rate
    raise AssertionError("unreachable")


# ---------------------------------------------------------------- US federal
@dataclass
class USParams:
    brackets_mfj: list[tuple[float, float]]  # (rate, lower threshold)
    brackets_single: list[tuple[float, float]]
    standard_deduction_mfj: float
    standard_deduction_single: float
    ctc: float
    ctc_refundable: float
    feie: float
    housing_base: float
    housing_limit: float
    fica_rate: float
    social_security_wage_base: float
    eitc_scale: float = 1.0  # EITC dollar amounts vs 2026 (indexed like the rest)

    def indexed(self, price_factor: float) -> "USParams":
        """All dollar amounts scaled by an inflation factor f (IRS indexes yearly)."""
        return USParams(
            [(rate, threshold * price_factor) for rate, threshold in self.brackets_mfj],
            [(rate, threshold * price_factor) for rate, threshold in self.brackets_single],
            self.standard_deduction_mfj * price_factor,
            self.standard_deduction_single * price_factor,
            self.ctc * price_factor,  # OBBBA: indexed after 2025
            self.ctc_refundable * price_factor,
            self.feie * price_factor,
            self.housing_base * price_factor,
            self.housing_limit * price_factor,
            self.fica_rate,
            self.social_security_wage_base * price_factor,
            self.eitc_scale * price_factor,
        )


# Earned income tax credit, tax year 2026 (IRS Rev. Proc. 2025-32 s.4.06; rates: IRC s.32):
# children 0 / 1 / 2 / 3+ -> phase-in rate, maximum credit, phase-out rate; the phase-out
# starts at 18,140 (no children) / 31,160 (children) for joint filers, 7,280 less for
# others (the completed phase-outs 26,820 / 58,863 / 65,899 / 70,244 follow)
EITC = (
    (0.0765, 664.0, 0.0765),
    (0.34, 4427.0, 0.1598),
    (0.40, 7316.0, 0.2106),
    (0.45, 8231.0, 0.2106),
)
EITC_START_MFJ = (18_140.0, 31_160.0)
EITC_MFJ_EXTRA = 7_280.0


def eitc(earned: float, n_children: int, married: bool, scale: float = 1.0) -> float:
    phase_in_rate, max_credit, phase_out_rate = EITC[min(max(n_children, 0), 3)]
    start = (EITC_START_MFJ[1 if n_children else 0] - (0 if married else EITC_MFJ_EXTRA)) * scale
    credit = min(phase_in_rate * earned, max_credit * scale)
    return max(credit - phase_out_rate * max(earned - start, 0.0), 0.0)


def parse_brackets(note: str) -> list[tuple[float, float]]:
    """'10:0;12:24800;...' -> [(0.10, 0), (0.12, 24800), ...]"""
    brackets = []
    for part in str(note).split(";"):
        rate, threshold = part.split(":")
        brackets.append((float(rate) / 100, float(threshold)))
    return sorted(brackets, key=lambda x: x[1])


def bracket_tax(taxable: float, brackets: list[tuple[float, float]]) -> float:
    if taxable <= 0:
        return 0.0
    tax = 0.0
    for i, (rate, lower) in enumerate(brackets):
        upper = brackets[i + 1][1] if i + 1 < len(brackets) else float("inf")
        if taxable > lower:
            tax += (min(taxable, upper) - lower) * rate
    return tax


@dataclass
class USResult:
    residual: float  # USD owed to the IRS after credits (negative = refund)
    method: str  # "FEIE+FTC" or "FTC"
    feie_residual: float
    ftc_residual: float
    us_tax_before_credits: float


def us_expat_tax(
    earned: list[float],
    foreign_income_tax: list[float],
    married: bool,
    n_children: int,
    housing_cost: float,
    params: USParams,
) -> USResult:
    """All amounts in USD for one year. `earned`/`foreign_income_tax` per spouse."""
    earned = [max(e, 0.0) for e in earned]
    total = sum(earned)
    if total <= 0:
        return USResult(0.0, "none", 0.0, 0.0, 0.0)
    units = (
        [(earned, foreign_income_tax)]
        if married
        else [([e], [t]) for e, t in zip(earned, foreign_income_tax)]
    )
    total_feie = total_ftc = total_before = 0.0
    for k, (incomes, foreign_tax) in enumerate(units):
        brackets = params.brackets_mfj if married else params.brackets_single
        standard_deduction = (
            params.standard_deduction_mfj if married else params.standard_deduction_single
        )
        n_children_here = n_children if (married or k == 0) else 0
        agi = sum(incomes)
        if agi <= 0:
            continue
        ctc = params.ctc * n_children_here
        # ---- B) FTC only. Order matters: the FTC is applied first (Schedule 8812's
        # credit-limit worksheet subtracts it), the child credit only uses what is left,
        # and the unused part is refundable (ACTC) up to the per-child cap. So in a
        # high-tax country the whole child credit becomes a refund.
        tax_on_all = bracket_tax(agi - standard_deduction, brackets)
        total_before += tax_on_all
        ftc_only_credit = min(sum(foreign_tax), tax_on_all)
        ftc_only_tax = tax_on_all - ftc_only_credit
        credit_nonrefundable = min(ctc, ftc_only_tax)
        refundable = min(
            params.ctc_refundable * n_children_here,
            ctc - credit_nonrefundable,
            max(0.15 * (agi - 2500), 0),
        )
        ftc_only_residual = ftc_only_tax - credit_nonrefundable - refundable
        # ---- A) FEIE (+ housing exclusion on the first earner) + FTC on the rest
        excluded_pay = [min(e, params.feie) for e in incomes]
        housing = 0.0
        if housing_cost > params.housing_base and k == 0:
            housing = min(
                housing_cost - params.housing_base, params.housing_limit - params.housing_base
            )
            housing = min(housing, max(incomes[0] - excluded_pay[0], 0))
        excluded_total = sum(excluded_pay) + housing
        taxable_rest = max(agi - excluded_total - standard_deduction, 0)
        # stacking rule: rates as if the excluded income were still there
        feie_tax = (
            bracket_tax(taxable_rest + excluded_total, brackets)
            - bracket_tax(excluded_total, brackets)
            if taxable_rest > 0
            else 0.0
        )
        share_taxed = (agi - excluded_total) / agi if agi else 0
        feie_ftc = min(sum(foreign_tax) * share_taxed, feie_tax)
        feie_tax -= feie_ftc
        feie_residual = feie_tax - min(ctc, feie_tax)  # no refundable ACTC when claiming the FEIE
        total_feie += feie_residual
        total_ftc += ftc_only_residual
    if total_feie <= total_ftc:
        return USResult(total_feie, "FEIE+FTC", total_feie, total_ftc, total_before)
    return USResult(total_ftc, "FTC", total_feie, total_ftc, total_before)


def us_fica(earned_usd: float, params: USParams) -> float:
    """Employee FICA (6.2% up to the wage base + 1.45% Medicare)."""
    return min(earned_usd, params.social_security_wage_base) * 0.062 + earned_usd * 0.0145


# ---------------------------------------------------------------- local refinements
# Income-splitting countries: a married couple pays twice the tax on half the joint
# income (Germany Ehegattensplitting, Luxembourg class 2, Portugal/Poland joint
# filing). Applied to the income-tax part of the OECD single-person curve.
SPLITTING = {"DEU", "LUX", "PRT", "POL"}
FRANCE_HALF_PART_CAP = 1807.0  # quotient familial: max advantage per child half-part (2026)


def income_tax_only(
    gross: float, average_wage: float, points: list[TaxPoint], marginal_top: float | None
) -> float:
    return local_rates(gross, average_wage, points, marginal_top)[0]


def household_income_tax(
    iso3: str,
    gross: list[float],
    married: bool,
    n_children: int,
    average_wage: float,
    points: list[TaxPoint],
    marginal_top: float | None,
) -> list[float]:
    """Income tax per earner, after joint-taxation rules (split back pro rata)."""
    individual = [income_tax_only(pay, average_wage, points, marginal_top) for pay in gross]
    total = sum(gross)
    if not married or total <= 0:
        return individual
    if iso3 in SPLITTING:
        joint = 2 * income_tax_only(total / 2, average_wage, points, marginal_top)
    elif iso3 == "FRA":
        parts = 2 + 0.5 * min(n_children, 2) + 1.0 * max(n_children - 2, 0)
        couple = 2 * income_tax_only(total / 2, average_wage, points, marginal_top)
        joint = parts * income_tax_only(total / parts, average_wage, points, marginal_top)
        joint = max(joint, couple - FRANCE_HALF_PART_CAP * (parts - 2) * 2)
    else:
        return individual
    joint = min(joint, sum(individual))
    return [joint * pay / total for pay in gross]


def uk_sdlt_first_time(price: float) -> float:
    """England stamp duty land tax for a first-time buyer (from April 2025)."""
    if price <= 500_000:
        return 0.05 * max(price - 300_000, 0)
    bands = [
        (125_000, 0.0),
        (250_000, 0.02),
        (925_000, 0.05),
        (1_500_000, 0.10),
        (float("inf"), 0.12),
    ]
    tax, lower = 0.0, 0.0
    for upper, rate in bands:
        if price > lower:
            tax += (min(price, upper) - lower) * rate
        lower = upper
    return tax


# ---------------------------------------------------------------- US residents
# State and local tax deduction cap (OBBBA s.70120): 40,000 in 2025, 40,400 in 2026, then
# +1% a year to 2029; back to 10,000 from 2030 (as in 2018-2024; no cap before 2018). In
# 2025-2029 it falls by 30% of income above 500,000 (2025; 505,000 in 2026, then +1% a
# year), never below 10,000.
SALT_CAP_BEFORE_2025 = 10_000.0
SALT_CAP_2026 = 40_400.0
SALT_PHASE_DOWN_FROM_2026 = 505_000.0
SALT_PHASE_DOWN_RATE = 0.3
SALT_CAP_GROWTH = 0.01


def salt_cap(year: int, agi: float) -> float:
    """The most state and local tax that can be deducted in a tax year (USD)."""
    if year < 2018:
        return float("inf")
    if year <= 2024 or year >= 2030:
        return SALT_CAP_BEFORE_2025
    if year == 2025:
        cap, phase_down_from = 40_000.0, 500_000.0
    else:
        growth = (1 + SALT_CAP_GROWTH) ** (year - 2026)
        cap, phase_down_from = SALT_CAP_2026 * growth, SALT_PHASE_DOWN_FROM_2026 * growth
    return max(cap - SALT_PHASE_DOWN_RATE * max(agi - phase_down_from, 0.0), SALT_CAP_BEFORE_2025)


@dataclass
class USResidentTax:
    federal: float
    state: float
    local: float
    fica: float
    state_payroll: float

    @property
    def income_tax(self) -> float:
        return self.federal + self.state + self.local

    @property
    def ssc(self) -> float:
        return self.fica + self.state_payroll


def _number(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def state_income_tax(
    wages: float, married: bool, n_dependants: int, state_rules: dict | None
) -> float:
    if not state_rules or not str(state_rules.get("brackets_single", "")).strip():
        return 0.0
    brackets = parse_rate_brackets(state_rules["brackets_mfj" if married else "brackets_single"])
    standard_deduction = _number(state_rules["std_mfj" if married else "std_single"])
    exemptions = _number(
        state_rules["exempt_mfj" if married else "exempt_single"]
    ) + n_dependants * _number(state_rules["exempt_dep"])
    tax = bracket_tax(max(wages - standard_deduction - exemptions, 0), brackets)
    tax -= _number(
        state_rules["credit_mfj" if married else "credit_single"]
    ) + n_dependants * _number(state_rules["credit_dep"])
    return max(tax, 0.0)


def us_resident_tax(
    wages: list[float],
    married: bool,
    n_ctc: int,
    n_dependants: int,
    params: USParams,
    state_rules: dict | None,
    mortgage_interest: float = 0.0,
    property_tax: float = 0.0,
    year: int = 2026,
    rules_of_the_year: bool = False,
) -> USResidentTax:
    """Federal + state + local income tax and employee payroll taxes for a US-resident
    couple (USD/year). Itemises when mortgage interest + SALT beat the standard
    deduction; child tax credit with the refundable part; earned income tax credit.
    rules_of_the_year (backtests): the federal tax of that year - its brackets, personal
    exemptions, standard deduction and child tax credit (econsim.params.us_federal_rules)
    - where the tables reach it; otherwise today's schedule, itemised deductions counting
    beyond that year's own standard deduction. State and local taxes are today's."""
    wages = [max(wage, 0.0) for wage in wages]
    fica = sum(us_fica(wage, params) for wage in wages)
    payroll = sum(wages) * _number(state_rules.get("payroll_pct")) / 100 if state_rules else 0.0
    local_rate = _number(state_rules.get("local_rate")) / 100 if state_rules else 0.0
    units = (
        [(wages, n_ctc, n_dependants)]
        if married
        else [([wages[0]], n_ctc, n_dependants), ([wages[1]], 0, 0)]
    )
    federal = state = local = 0.0
    for incomes, n_children, dependants in units:
        agi = sum(incomes)
        if agi <= 0:
            continue
        share = agi / max(sum(wages), 1e-9)
        state_tax = state_income_tax(agi, married, dependants, state_rules)
        local_tax = agi * local_rate
        salt = min(state_tax + local_tax + property_tax * share, salt_cap(year, agi))
        itemized = salt + mortgage_interest * share
        past = us_federal_rules(year, married) if rules_of_the_year else None
        if past is not None:  # that year's own schedule, exemptions and child credit
            standard_deduction = us_standard_deduction(year, married, agi)
            people = (2 if married else 1) + dependants
            if past.zero_bracket:  # the 0% bracket is the standard deduction
                deduction = max(itemized - standard_deduction, 0.0)
            else:
                deduction = max(standard_deduction, itemized)
            tax = bracket_tax(max(agi - deduction - people * past.exemption, 0), past.brackets)
            ctc = past.child_credit * n_children
            if year >= 2018:
                phase = 400_000 if married else 200_000
            else:
                phase = 110_000 if married else 75_000
            ctc = max(ctc - 0.05 * max(agi - phase, 0), 0)
            credit_nonrefundable = min(ctc, tax)
            # refundable from 2001 (EGTRRA: a share of earnings over a floor)
            refund = 0.0
            if year >= 2001:
                refund = min(ctc - credit_nonrefundable, 0.15 * max(agi - 2500, 0))
        else:
            standard_deduction = (
                params.standard_deduction_mfj if married else params.standard_deduction_single
            )
            brackets = params.brackets_mfj if married else params.brackets_single
            if rules_of_the_year:
                deduction = standard_deduction + max(
                    itemized - us_standard_deduction(year, married, agi), 0.0
                )
            else:
                deduction = max(standard_deduction, itemized)
            tax = bracket_tax(max(agi - deduction, 0), brackets)
            ctc = params.ctc * n_children
            phase = 400_000 if married else 200_000
            ctc = max(ctc - 0.05 * max(agi - phase, 0), 0)
            credit_nonrefundable = min(ctc, tax)
            refund = min(
                params.ctc_refundable * n_children,
                ctc - credit_nonrefundable,
                max(0.15 * (agi - 2500), 0),
            )
        federal += (
            tax
            - credit_nonrefundable
            - refund
            # the EITC began in 1975 (later years: today's, at that year's prices)
            - (0.0 if past is not None and year < 1975 else 1.0)
            * eitc(agi, dependants, married, params.eitc_scale)
        )
        state += state_tax
        local += local_tax
    return USResidentTax(federal, state, local, fica, payroll)


def youth_tax_factor(
    iso3: str,
    age: int,
    gross: float,
    average_wage: float,
    years_working: int,
    mother_of_two: bool = False,
) -> float:
    """Share of the income tax still due after age-based exemptions (2026 rules):
    PL PIT-0 under 26 (to PLN 85,528); HU under 25 (to the average wage) and mothers of
    two under 40 (2026); HR under 25 exempt, 25-30 half; PT IRS Jovem (<=35, first 10
    working years: 100/75/50/25% of income up to ~EUR 28,700 exempt); GR 0% on the first
    EUR 20k up to 25 and 9% (vs 22%) on the 10-20k band at 26-30."""
    if gross <= 0:
        return 1.0
    if iso3 == "POL" and age < 26:
        return 1 - min(1.0, 85_528 / gross)
    if iso3 == "HUN":
        if mother_of_two and age < 40:
            return 0.0
        if age < 25:
            return 1 - min(1.0, average_wage / gross)
    if iso3 == "HRV":
        return 0.0 if age < 25 else 0.5 if age <= 30 else 1.0
    if iso3 == "PRT" and age <= 35 and years_working < 10:
        pct = (
            1.0
            if years_working < 1
            else 0.75
            if years_working < 4
            else 0.5
            if years_working < 7
            else 0.25
        )
        return 1 - pct * min(1.0, 28_737 / gross)
    if iso3 == "GRC":
        if age <= 25:
            return 1 - min(1.0, 20_000 / gross)
        if age <= 30:
            return 0.8
    return 1.0
