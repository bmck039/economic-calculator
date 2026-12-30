"""Data model for the life-plan simulator.

`Sourced` carries every number together with its provenance so the UI can show
source, year, estimated flag and quality next to each default. `CountryData` is
everything the engine needs for one country (built from the pipeline CSVs by
econsim.data); `Plan` is what the user chooses.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

from .assumptions import TENURE_DISCOUNT


@dataclass(frozen=True)
class Sourced:
    value: float
    unit: str = ""
    source: str = ""
    year: object = None
    estimated: bool = False
    quality: str = ""  # A official, B survey/industry, C rough/derived
    note: str = ""

    def with_value(self, value: float, **changes) -> "Sourced":
        return replace(self, value=value, **changes)

    @property
    def label(self) -> str:
        bits = [self.source or "?"]
        if self.year not in (None, ""):
            bits.append(str(self.year))
        if self.estimated:
            bits.append("ESTIMATE")
        if self.quality:
            bits.append(f"quality {self.quality}")
        return " · ".join(bits)


USER = "user input"

# Highest completed education (ISCED 2011), as used by labour_market / education_pay.
EDUCATION = {
    "below_upper_secondary": "No high-school diploma / below upper secondary",
    "upper_secondary": "High school / upper secondary (incl. some college, vocational)",
    "short_tertiary": "Associate's / short-cycle tertiary",
    "bachelor": "Bachelor's degree",
    "master_plus": "Master's, professional degree or doctorate",
}
TERTIARY = {"short_tertiary", "bachelor", "master_plus"}


def age_band(age: int) -> str:
    """labour_market age band for an age."""
    return "20-24" if age < 25 else "25-29" if age < 30 else "30-34" if age < 35 else "25-64"


def user(value: float, unit: str = "") -> Sourced:
    return Sourced(value, unit, USER, None, False, "", "")


@dataclass
class TaxPoint:
    average_wage_multiple: float
    income_tax_rate: float  # fraction of gross
    ssc_rate: float  # employee social security, fraction of gross


@dataclass
class CountryData:
    iso3: str
    name: str
    currency: str
    data_year: int  # price year all money is expressed in
    # earnings: percentile -> sorted [(age, annual gross local)]
    earnings: dict[str, list[tuple[float, float]]]
    earnings_source: Sourced
    tax_points: list[TaxPoint]
    average_wage: Sourced  # AW for the tax curve (annual, local)
    marginal_rate_top: Optional[float]
    tax_source: Sourced
    child_benefit_per_child: Sourced  # annual, local
    budget: dict[str, Sourced]  # monthly, local, baseline couple (no housing)
    rent: Sourced  # monthly couple rent excl. utilities
    rent_factor_per_child: list[float]  # multiplier for 1, 2 children
    rent_factor_source: Sourced
    home_price: Sourced
    down_payment_pct: Sourced
    transfer_tax_pct: Sourced
    mortgage_rate: Sourced
    wedding_cost: Sourced
    child_extra_spending: Sourced  # monthly per child, local
    childcare_per_child: Sourced  # annual per child in care, local
    emergency_expense_size: Sourced  # one unexpected expense, local
    nrr: dict[int, Sourced]  # months -> household net replacement %
    unemployment_rate: Sourced
    past_inflation: Sourced  # % per year, 10y CPI average
    past_real_wage_growth: Sourced  # % per year
    lcu_per_usd: Sourced
    lcu_per_intl: Sourced
    totalization: bool
    notes: list[str] = field(default_factory=list)
    # ---- curated rules (econsim/params) -------------------------------------------
    household_rules: dict = field(default_factory=dict)  # household.csv row (cars, health, ...)
    lending_rules: dict = field(default_factory=dict)  # lending.csv row (limits, taxes, ...)
    survey_income: Optional[Sourced] = None  # net income of the survey households
    survey_housing_cost: Optional[Sourced] = None  # their housing costs excl. utilities
    # renting (params/renting.csv): new-lease rent vs income, how often renters move
    # relative to the US (None / 1: the US values in econsim.assumptions), and how far a
    # sitting tenant's rent falls behind the rent index each year (fraction)
    rent_elasticity: Optional[Sourced] = None
    renter_moves: float = 1.0
    # rent of the home priced (home_price) vs the default rent's home: its size over the
    # rent's 70 m2 where prices are per m2; else params/housing.csv's home_rent_ratio
    home_rent_ratio: float = 1.0
    tenure_discount: float = TENURE_DISCOUNT
    tenure_discount_source: Optional[Sourced] = None
    youth_unemployment_pct: float = float("nan")  # % of labour force, 15-24
    unemployment_pct: float = float("nan")  # %, 15-74
    cpi: dict = field(default_factory=dict)  # year -> CPI index (rolls old data)
    state: Optional[str] = None  # US state code (USA only)
    state_tax: Optional[dict] = None  # us_state_tax.csv row
    # job market by age band and education (labour_market.csv), latest year:
    # (indicator, age_band, education) -> Sourced; indicators: unemployment, functional,
    # hours_underemployment, overqualification
    labour: dict = field(default_factory=dict)
    # full-time pay by education relative to all levels (education_pay.csv):
    # (education, age_band) -> factor; bands 25-34 / 35-44 / 45-54 / 55-64
    pay_by_education: dict = field(default_factory=dict)
    pay_by_education_source: Optional[Sourced] = None
    # child penalty for the primary parent (family.csv): (n_children "1"/"2"/"3",
    # youngest "lt6"/"6-11"/"ge12", education) -> factor vs women without children
    family_earnings: dict = field(default_factory=dict)  # employment x hours
    family_employment: dict = field(default_factory=dict)  # employment only (childcare need)
    family_source: Optional[Sourced] = None
    leave_home_age: Optional[Sourced] = None  # children stop being dependants
    # survey under-recording: budget category -> national accounts / HBS ratio (>= 1)
    budget_coverage: dict = field(default_factory=dict)
    # ---- the years ahead (forward-looking) ------------------------------------------
    retirement_age: Optional[Sourced] = None  # normal age for today's entrants
    retirement_age_now: Optional[float] = None  # normal age for today's retirees
    exit_age: dict = field(default_factory=dict)  # year -> average age people actually
    #                                               left the labour market (OECD)
    le65: dict = field(default_factory=dict)  # (sex, year) -> age reached at 65
    pension_nrr: dict = field(default_factory=dict)  # x average wage -> net repl. %
    rates: dict = field(default_factory=dict)  # rates.csv row (10y yield, ...)
    university_cost: Optional[Sourced] = None  # household pays per student-year
    student_debt: dict = field(default_factory=dict)  # education -> Sourced (borrowers)
    wage_trend: Optional[Sourced] = None  # real avg-wage growth, ~20 years
    home_trend: Optional[Sourced] = None  # real house-price growth, ~20 years
    rent_trend: Optional[Sourced] = None  # real rent growth, ~20 years
    career: Optional[object] = None  # career.CareerData (US: CPS today)
    price_trends: dict = field(default_factory=dict)  # budget line -> relative %/yr (10 y)
    inflation_outlook: dict = field(default_factory=dict)  # 5y breakeven, 5y5y forward
    portfolio: dict = field(default_factory=dict)  # portfolio.csv row: deposit_share,
    #                                                   equity_share, overnight_share
    cohort: Optional[object] = None  # cohort.CohortData (same birth years
    #                                                   followed across surveys)
    spending_level: Optional[Sourced] = None  # calibrated level of the survey
    #                                                   basket (econsim.calibrate)
    start_wealth: Optional[object] = None  # DataFrame: what families of each
    #                                                   age hold now (US: SCF)


@dataclass
class Earner:
    age: int
    percentile: str = "median"  # p25 / median / p75 (p10, p90 where available)
    career_growth: float = 1.0  # 1 = follow the data's age-earnings profile
    works: bool = True
    education: Optional[str] = None  # highest degree (see EDUCATION); None = all levels
    job: Optional[str] = None  # situation now: FT_grad (full time, job needs the
    #                                  degree) / FT_nongrad / PT / U (looking); None ->
    #                                  today's mix for the age and degree (US: CPS)
    pay_path: Optional[tuple] = None  # gross pay per YEAR, nominal, from the start
    #                                  (backtests: what it actually was); overrides all
    expected_pay_path: Optional[tuple] = None  # with pay_path: the pay the household
    #                                  expects, per year from the start, in real terms (only
    #                                  its rise matters); the plan's outlook follows it from
    #                                  the pay it has when it plans. None: it foresees
    #                                  pay_path
    pay_now: Optional[float] = None  # gross pay per month now (local); sets the place in
    #                                  the pay distribution, kept over the career


@dataclass
class JobLoss:
    earner: int  # 0 or 1
    age: int  # partner-1 age when it starts
    months: int = 6


@dataclass
class Plan:
    country: str
    earners: tuple[Earner, Earner]
    start_year: int = 2026
    horizon_age: Optional[int] = None  # partner-1 age at which the simulation ends; None
    #                                  -> the longer-living partner's projected lifespan
    retirement_age: Optional[int] = None  # earnings stop, pension starts (own age); None ->
    #                                  the country's normal age for today's entrants
    marriage_age: Optional[int] = 30
    wedding_cost: Optional[float] = None  # None -> data default
    child_ages: tuple[Optional[int], Optional[int]] = (32, 34)  # partner-1 age at birth
    childcare_from: int = 1  # child age childcare starts
    childcare_to: Optional[int] = None  # last child age in full-time paid care; None ->
    #                                  country (until free pre-school, then after-school care)
    child_dependent_to: Optional[int] = None  # last age living at home (extra spending);
    #                                  None -> the country's average age of leaving home
    buy_house_age: Optional[int] = 35  # None -> rent forever
    home_buying: str = "planned_age"  # "planned_age": from buy_house_age (as soon as the
    #                                  lenders and savings allow) | "when_it_pays": once
    #                                  owning costs less than renting the same home
    #                                  (econsim.tenure) and lenders and savings allow -
    #                                  in a year the household moves anyway
    renter_move_phase: float = 0.5  # "when_it_pays": how far (0-1) into its wait for the
    #                                  next move a renter starts (backtests spread them)
    owner_exits: bool = False  # owners sell and rent as often as owners of their age do
    #                                  (assumptions.OWNER_EXITS, less the divorces drawn on
    #                                  their own; backtests) - not in a forecast for one
    #                                  household
    owner_exit_phase: float = 0.5  # how far (0-1) into its wait for that an owner starts
    partner_leaves_age: Optional[int] = None  # P1's age the year a partner dies or the
    #                                  couple divorces (backtests draw it); unforeseen: the
    #                                  plan is redone then, for the one left
    partner_leaving: int = 1  # which earner leaves (0 or 1)
    partner_leaves_by: str = "death"  # "death" (survivor pension) or "divorce" (savings
    #                                  and debts split in two)
    partner_joins_age: Optional[int] = None  # P1's age the year a partner moves in
    #                                  (backtests draw it for singles): alone until then,
    #                                  unforeseen - the plan is redone then, for the couple
    partner_expected: tuple = ()  # a single's outlook of a partner moving in: (P1's
    #                                  age, the chance one has by then), as the singles of
    #                                  its age then fared (backtests). It plans for one at
    #                                  the age it expects one given it is still single
    #                                  (half the chance left); none: it plans to stay single
    children_expected: tuple = ()  # and the children it expects with them: years after
    #                                  the partner moves in (up to two; none past
    #                                  assumptions.LAST_BIRTH_AGE)
    divorce_keeps_home: bool = False  # after a divorce, the one followed keeps the home
    #                                  (and its mortgage, buying out half the equity); else
    #                                  it is sold
    home_price: Optional[float] = None
    down_payment_pct: Optional[float] = None
    transfer_tax_pct: Optional[float] = None
    closing_cost_pct: float = 1.5  # notary, valuation, fees on top of transfer tax
    mortgage_rate: Optional[float] = None
    mortgage_years: Optional[int] = None  # None -> country typical term (25 without rules)
    max_payment_to_income: Optional[float] = None  # % of net; None -> country lending rules
    owner_cost_pct: Optional[float] = None  # upkeep+property tax+insurance %/yr; None -> country
    home_real_appreciation: Optional[float] = None  # %/yr above inflation (homes AND rents);
    #                                  None -> the real wage growth (constant price-to-income)
    rent: Optional[float] = None  # monthly, local; None -> data default
    budget_scale: float = 1.0  # lifestyle multiplier on the survey budget
    spending_level: Optional[float] = None  # the country's calibrated level of the survey
    #                                  basket (None -> spending_level.csv; 1 without)
    spending_fit: bool = True  # use the calibrated level (False while fitting it)
    emergency_annual_cost: Optional[float] = None  # None -> 1 unexpected expense / yr
    emergency_fund_months: float = 6.0
    job_loss: Optional[JobLoss] = None
    return_nominal: Optional[float] = None  # % per year on invested savings, after fees,
    #                                  BEFORE tax (the country's tax drag is subtracted);
    #                                  None -> today's 10-year yield + equity_share x
    #                                  equity_premium - fund_fees
    equity_share: Optional[float] = None  # share of invested savings in shares (rest:
    #                                  bonds); None -> the country's households (OECD)
    deposit_share: Optional[float] = None  # % of savings above the emergency fund kept in
    #                                  bank deposits; None -> the country's households
    #                                  (OECD balance sheets); 0 = invest everything
    deposit_return: Optional[float] = None  # % per year on those deposits; None -> what
    #                                  banks pay households now (ECB / FDIC)
    equity_premium: float = 3.5  # expected return of shares over 10-year govt bonds
    fund_fees: float = 0.2  # % per year (index funds)
    glide_path: bool = True  # shares fall to half of equity_share by retirement
    cash_return: Optional[float] = None  # % per year on the emergency fund; None -> the
    #                                  overnight-deposit rate banks pay households now
    debt_rate: float = 9.0  # % per year if savings go negative
    inflation: Optional[float] = None  # None -> 2.0
    real_wage_growth: Optional[float] = None  # None -> see wage_outlook
    # ---- outlook: how today's conditions carry forward ---------------------------------
    wage_outlook: str = "trend"  # "projection" (official long-run productivity
    #                                  projections) | "trend" (last ~20 years continue)
    home_outlook: str = "trend"  # "incomes" (prices and rents keep pace with wages) |
    #                                  "trend" (last ~20 years' real trend for 10 years,
    #                                  then with incomes)
    rate_outlook: str = "market"  # rate a fixed mortgage resets to: "market" (today's
    #                                  10-year yield + usual mortgage spread) | "history"
    #                                  (20-year average mortgage rate)
    spend_down: bool = True  # True: retirees spend pension + savings / years left;
    #                                  False: only the pension (savings left to heirs)
    budget_constraint: bool = True  # cut spending when money runs short (False: what
    #                                  households plan to spend, e.g. for calibration)
    protect_savings: bool = False  # cut optional spending as soon as a working year's
    #                                  income does not cover its regular costs, rather than
    #                                  only once savings run out (retirees still draw down)
    # ---- optional life factors (off by default) ----------------------------------------
    family_gift: float = 0.0  # help from family (today's money), e.g. a deposit
    family_gift_age: Optional[int] = None  # P1 age; None -> the planned buying age
    inheritance: float = 0.0  # after inheritance tax (today's money)
    inheritance_age: Optional[int] = None  # P1 age; None -> when the parents (30 years
    #                                  older) reach today's life expectancy at 65
    inheritances_received: tuple = ()  # (P1 age, amount in today's money) each, NOT
    #                                  expected in the spending plan (backtests draw them)
    home_received_age: Optional[int] = None  # P1 age the year family hands it a home
    #                                  (inherited or given: it moves in; an owner sells
    #                                  it), NOT expected (backtests draw it)
    rent_free: bool = False  # it lives rent-free in a home family lends it (from the
    #                                  start, or from leaving its parents'), until it
    #                                  buys, receives one, or the loan ends
    rent_free_ends_age: Optional[int] = None  # P1 age the year family takes the lent
    #                                  home back (it rents then), NOT expected
    university_share: float = 0.0  # % of each child's university costs the parents pay
    university_years: int = 4
    university_from: int = 18  # child age at the start
    typical_student_debt: bool = False  # start with the country's typical debt for each
    #                                  partner's degree (borrowers' average; aged <= 30)
    child_wage_penalty: float = 0.0  # % lasting cut in the main parent's hourly pay after
    #                                  the first child (Kleven et al.: ~1/3 of a ~20% gap)
    ltc_years: int = 0  # years of paid long-term care for one partner at the end
    ltc_cost: Optional[float] = None  # per year, today's money; None -> country default
    us_citizens: bool = True
    us_employer: bool = False  # True -> US FICA where no totalization agreement
    workplace_pension: Optional[tuple] = None  # by year from the start: whether its jobs
    #                                    pay into a workplace pension where those are
    #                                    voluntary (employer_match_pct); None: every year
    starting_savings: Optional[float] = None  # bank + investments now (local); None ->
    #                                  what renting couples of P1's age and degree typically
    #                                  hold (US: SCF; elsewhere 0)
    starting_retirement: Optional[float] = None  # retirement accounts now (401k, IRA);
    #                                  None -> typical for the age (US: SCF; elsewhere 0)
    own_home: Optional[bool] = None  # already own the home at the start; None -> yes if
    #                                  the planned buying age is reached and owners
    #                                  of that age are surveyed (US: SCF), else no
    home_value_now: Optional[float] = None  # None -> owners of that age (US: SCF median)
    mortgage_now: Optional[float] = None  # balance; None -> owners of that age (SCF)
    mortgage_rate_now: Optional[float] = None  # % on the existing loan; None -> the
    #                                  average rate on outstanding US mortgages
    mortgage_years_left: Optional[int] = None  # None -> term less years since a typical
    #                                  purchase
    cohort_effects: str = "history"  # how far a cohort's gap to the people before it at
    #                                  the same age lasts: "history" (as much as it has
    #                                  lasted in past surveys) | "full" | "off" (each age
    #                                  bracket's people today show where you'll be)
    # ---- realism options --------------------------------------------------------------
    cars: Optional[int] = None  # cars owned; None -> country typical
    unemployment_risk: bool = True  # deduct the expected cost of unemployment each year
    primary_parent: int = 1  # earner index (0/1) taking the main parental leave
    leave_scale: float = 1.0  # x the country's typical leave take-up
    private_health: bool = False  # optional private cover (e.g. Ireland)
    church_tax: bool = False  # Germany: 8-9% of income tax for church members
    student_loan: float = 0.0  # balance at the start (local currency, per household)
    student_loan_rate: Optional[float] = None  # %/yr; None -> the country's main scheme
    student_loan_years: Optional[int] = None  # repayment term; None -> the scheme's
    #                                  (US standard plan 10; UK: 9% above the threshold)
    housing_elasticity: Optional[float] = None  # rent and home price vs income relative
    #                                  to the survey couple; None -> calibrated
    car_elasticity: Optional[float] = None  # car costs vs the same; None -> calibrated
    wealth_mpc: Optional[float] = None  # share of savings above the emergency fund spent
    #                                  each year before retirement; None -> calibrated
    budget_elasticity: float = 1.0  # spending rises with income^elasticity relative to the
    #                                  survey couple, below its income (backtest: 1.0 -
    #                                  below the middle, saving does not rise with income)
    budget_elasticity_high: Optional[float] = None  # the same above the survey couple's
    #                                  income; None -> calibrated (0.4: richer households
    #                                  save a larger share - Dynan, Skinner & Zeldes 2004)
    portfolio_wealth_k: Optional[float] = None  # savings (years of income) at which the
    #                                  mix is halfway from typical households' to the whole
    #                                  sector's; None -> calibrated
    wealth_mpc_decline: Optional[float] = None  # how fast the share of savings spent
    #                                  falls as savings grow vs income; None -> calibrated
    survey_correction: Optional[float] = None  # share (exponent) of the national-
    #                                  accounts gap in survey spending added back; None ->
    #                                  all of it (fits what US couples accumulated and the
    #                                  national saving rates: econsim.backtest, .calibrate)
    child_penalty: bool = True  # primary parent works the country's typical hours
    #                                  while children are young (employment x hours of
    #                                  mothers vs women without children)
    state: Optional[str] = None  # US state (USA only); None -> national averages
    education_pay: bool = True  # scale pay to each earner's degree (if one is set)
    career_model: bool = True  # US: careers from today's CPS job market (situations,
    #                                  moves between them, raises by age); False -> the
    #                                  full-time earnings profile
    job_market: str = "now"  # "now": today's moves between situations continue |
    #                                  "trend": the last year's change continues 5 years
    consumption: str = "life_cycle"  # "life_cycle": spend as a forward-looking household
    #                                  would (econsim.consumption) | "budget": as peers with
    #                                  this income spend (the survey basket), cut only when
    #                                  money runs short
    patience: Optional[float] = None  # beta of the life-cycle plan; None -> estimated
    owning_value: Optional[float] = None  # what owning the home is worth beyond its money,
    #                                  a share of its rent a year; None -> estimated
    owning_value_children: Optional[float] = None  # on top while children live at home;
    #                                  None -> estimated
    down_payment_help: float = 0.0  # share of the first home's up-front costs (down
    #                                  payment, taxes, fees) family pays when it is bought
    single: bool = False  # one adult (earner 1); earner 2 is ignored
    with_parents: bool = False  # a single living with its parents at the start: no
    #                                  rent until it moves out, in the year its plan expects
    #                                  to live best with (Plan.independence_value)
    independence_value: Optional[float] = None  # what a home of its own is worth beyond
    #                                  the money: the share by which spending at its
    #                                  parents' is worth less; None -> estimated
    price_outlook: str = "trend"  # "trend": each cost's last-10-year price trend vs all
    #                                  prices continues 10 years; "flat": all with prices
