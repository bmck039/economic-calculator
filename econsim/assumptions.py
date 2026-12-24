"""The model's assumptions in one place: behaviour calibrated on the backtests, fixed rules,
and the categories of the living budget the rules work on."""

from __future__ import annotations

# ---------------------------------------------------------------- how households plan
# Consumption follows a life-cycle plan under income risk (econsim.consumption). Every
# household in every country and decade shares these preferences and risks; saving rates
# are not fitted to any country or period.
RISK_AVERSION = 2.0  # relative risk aversion rho (inverse of the intertemporal elasticity
#                      of substitution, 0.5): Attanasio & Weber 1995, Gourinchas & Parker
#                      2002 (0.5-1.4), the standard value in buffer-stock models
PATIENCE = 0.96  # beta: weight on next year's wellbeing - the one preference estimated,
#                 jointly on the household backtests (US SFCC/SCF 1963-2025, Italy SHIW
#                 1989-2022; econsim.estimate, 300 households a wave, renters deciding
#                 whether and when to buy): the loss (mean absolute median-wealth error,
#                 years of wages) is 1.966 at 0.95, 1.943 at 0.96, 1.983 at 0.97; at 0.96
#                 US wealth is unbiased (-0.01), Italy's 1.2 years low; home ownership
#                 hardly moves with it (US -10, Italy -5 points at all three)
PERMANENT_SHOCK_DEVIATION = 0.1  # sd of lasting yearly changes in a household's pay (log):
#                            Carroll 1992, Blundell, Pistaferri & Preston 2008 (0.10-0.14)
TRANSITORY_SHOCK_DEVIATION = 0.1  # sd of passing yearly changes (log), beyond unemployment:
#                             Carroll 1992 (0.1); BPP's 0.17-0.2 includes measurement error
SUBSISTENCE_SHARE = 0.1  # the least a household spends per equivalent adult, x its
#                          expected income, whatever happens (beyond: borrowing or help)
REPLAN_YEARS = 5  # households revise what they expect from interest rates this often
PURCHASE_YEARS_TRIED = (0, 1, 2, 3, 4, 6, 8, 11, 15, 20)  # years after the earliest
#                             at which the plan weighs buying (against renting for good)
BUYER_RESERVE_MONTHS = 2.0  # spending kept back after buying a home (lenders' reserve
#                             rules: Fannie Mae 0-6 months of payments, 2 typical)
STARTER_HOME_STEPS = (1.0, 0.9, 0.8, 0.7)  # share of the planned home's price a buyer
#                             settles for when the planned one is out of reach (NAR:
#                             first-time buyers pay ~80% of what repeat buyers pay)

# ---------------------------------------------------------------- calibrated behaviour
# Calibrated in econsim.backtest (SCF couples 2004-2022 run through what happened, vs the
# same birth years in later waves) and econsim.calibrate (national saving rates):
SURVEY_CORRECTION = 1.0  # the survey basket raised to national-accounts totals
WEALTH_MPC = 0.04  # share of free savings spent per year before retirement
#                                   (not by renters saving for a home); Carroll, Otsuka &
#                                   Slacalek 2011: 2-6 cents per dollar of wealth - the
#                                   backtest cannot tell values apart (few couples hold
#                                   much above the emergency fund)
BUDGET_ELASTICITY_HIGH = 0.4  # spending vs income above the survey couple's (below:
#                                   Plan.budget_elasticity, 1.0); both fitted on the US and
#                                   euro-area backtests incl. the spread within cohorts
PORTFOLIO_HALFWAY_WEALTH = 1.0  # free savings (years of income) at which a household's
#                                   mix is halfway from typical households' (bottom 70%) to
#                                   the whole household sector's (led by the wealthiest)
WEALTH_MPC_DECLINE = 0.0  # share of savings spent x (1 + savings/income)^-this
HOUSING_ELASTICITY = 0.75  # home price vs income relative to the survey couple (owners'
#                                   permanent-income elasticity 0.5-0.7 in the literature,
#                                   Mayo 1981; ~1 with education as the instrument, ACS)
CAR_ELASTICITY = 0.25  # car costs vs the same
SCALE_BOUNDS = (0.25, 4.0)  # spending vs the survey couple's, at the extremes of income
HOME_DRIFT = ((999, 0.0),)  # owned home vs the price index, by age: none - a repeat-
#                                   sales index follows the same houses, so it already
#                                   includes their ageing; SCF owner cohorts' homes kept pace
#                                   with it (or gained, trading up), 1989-2025, nominal

# ---------------------------------------------------------------- when money runs short
# A household that would run out of money cuts discretionary spending (up to MAX_SQUEEZE
# of it) before borrowing - liquidity constraints (Deaton 1991, Zeldes 1989); children's
# costs count CHILD_DISCRETIONARY. Beyond BORROW_LIMIT, living costs are cut by up to
# SUBSISTENCE_CUT.
DISCRETIONARY = {
    "budget:recreation",
    "budget:restaurants_hotels",
    "budget:clothing",
    "budget:furnishings_household",
    "budget:alcohol_tobacco",
    "budget:personal_misc",
}
MAX_SQUEEZE = 0.5
CHILD_DISCRETIONARY = 0.4
BORROW_LIMIT = 0.25  # unsecured debt a household can carry, x a year's net income
#                      (budget spending: the overdraft before cuts)
PLAN_BORROW_LIMIT = 0.0  # the life-cycle plan does not count on unsecured borrowing (the
#                      buffer-stock model's usual constraint: Deaton 1991, Carroll 1997);
#                      a shortfall still runs into the overdraft above
SUBSISTENCE_CUT = 0.3  # beyond it, living costs are cut by up to this share

# ---------------------------------------------------------------- living budget
VEHICLE_LINES = {
    "vehicle_purchase",
    "fuel_vehicle",
    "vehicle_maintenance",
    "vehicle_other",
    "insurance_vehicle",
    "vehicle_running",
    "vehicle_all",
}
HEALTH_INSURANCE_LINES = {"insurance_health", "health_insurance_mandatory"}
# spending per person (scaled for children): food, clothes, recreation, ... - energy,
# internet, furnishings, insurance or council tax barely change with children
PER_PERSON_LINES = {
    "groceries",
    "clothing",
    "recreation",
    "restaurants_hotels",
    "personal_misc",
    "transport_services",
    "transport_all",
    "cp07_unsplit",
    "education",
    "health_out_of_pocket",
    "cp01_unsplit",
}
PRICE_TREND_YEARS = 10  # how long today's relative price trends continue
YOUNG_DRIVER = ((25, 1.7), (30, 1.25))  # car insurance x this below these ages
FPL_2025 = (10_150.0, 5_500.0)  # HHS poverty guideline 2025: 10,150 + 5,500 per person
IRELAND_PRIVATE_HEALTH = (1600.0, 400.0)  # EUR/yr adult, child (VHI/Laya/Irish Life mid plan)
LTC_DEFAULT = {
    "USA": (
        74_400,
        "CareScout Cost of Care 2025: national median assisted "
        "living (private nursing-home room: 129,575)",
        2025,
    )
}
CHURCH_TAX = {"DEU": 0.085}  # share of income tax (8% BY/BW, 9% elsewhere)

# ---------------------------------------------------------------- renting
# Measured on US microdata (tools/rent_research.py: Census ACS PUMS 2013/2018/2023, married
# renters, within the same area; CPS ASEC 2023-2025). Each country's elasticity and how
# often its renters move relative to the US: params/renting.csv (OECD, EU-SILC).
RENT_ELASTICITY = 0.4  # US: rent of a new lease vs (permanent) income: 0.41-0.43 with
#                        education x age as the instrument (0.2 on one year's income);
#                        renter-movers 0.38 (Goodman & Kawai 1986), most studies 0.3-0.5
#                        (Mayo 1981)
TENURE_DISCOUNT = 0.015  # US: sitting tenants' rent rises this much less a year than the
#                          rent index (Knell 2025; ACS 2013/2018: -7 to -8% after 2-4 years,
#                          -13 to -17% after 5-9, same size of home, area and income).
#                          Countries without a row in renting.csv; each country's own
#                          value (measured in DEU, AUT; elsewhere by how often renters
#                          move) is in renting.csv (tools/rent_research.py)
RENTER_MOVES = (  # US: married renters who moved in the last year, by age (CPS ASEC);
    #               x the country's renting.csv mover_scale
    (25, 0.35),
    (30, 0.285),
    (35, 0.19),
    (40, 0.163),
    (45, 0.116),
    (55, 0.096),
    (65, 0.102),
    (999, 0.054),
)
RENT_BURDEN_MAX = 0.6  # rent above this share of net income (HUD's "severe" burden: half
#                        of gross income) and a cheaper place is found: move
RENT_CHILD_FACTOR = (1.07, 1.16)  # US: new lease with 1 / 2+ children vs none, same income
#                                   and area (ACS: +5-8% / +11-16%); each country's own
#                                   (Eurostat tables, at the same income) in renting.csv

# ---------------------------------------------------------------- homes and mortgages
SWISS_STYLE_MORTGAGE = {"CHE", "LIE"}  # interest-only first mortgage, 2nd tranche amortised
OWNER_MAINTENANCE_PCT = 0.7  # upkeep beyond the minor repairs already in the budget
MOVING_PCT = 1.0  # removals + furnishing a bigger home, % of the price
RENT_HOME_SQUARE_METRES = 70  # size of the new-lease rents in params/housing.csv (rent_new_lease)
OWNER_MOVES = (  # owners who move to another owned home each year, by age: people in owner-
    #             occupied homes who moved in the last year (US CPS ASEC 2019, table 6:
    #             25-29 11.1%, 30-44 6.9%, 45-64 3.6%, 65-74 2.4%, 75+ 1.9%) less first-time
    #             buyers (33% of buyers: NAR Profile of Home Buyers and Sellers 2019);
    #             x the country's renting.csv mover_scale (all households' moves vs the US)
    (30, 0.074),
    (45, 0.046),
    (65, 0.024),
    (75, 0.016),
    (999, 0.013),
)
SELLING_PCT = 3.0  # seller's agent fee, % of the price: the European average (EUI and
#                    DNotI 2005, 3%; UNECE 2019 cost survey, 3.1% across 14 countries)
SELLING_PCT_BY_COUNTRY = {  # where the seller's usual fee is published
    "USA": 6.0,  # both agents, paid by the seller (Miller et al., Real Estate Issues 45(2)
    "DNK": 2.0,  # 2021: Q1 2020 survey of seller / buyer commission rates)
    "NLD": 2.0,
    "GBR": 1.5,
    "SWE": 2.7,
    "BEL": 3.0,
    "FIN": 3.5,
    "NOR": 1.8,
    "IRL": 1.5,  # EU consumer market study on real estate services 2018, Ireland fiche
    "ITA": 2.5,  # each party 2-3% (Delcoure and Miller 2002, in OECD 2008, Improving
    #              Competition in Real Estate Transactions, table 1)
}
REFINANCE_COUNTRIES = {"USA", "DNK"}  # loans repaid without penalty: refinanced when cheaper
REFINANCE_GAP = 0.01  # refinance when new loans cost this much less
REFINANCE_COST = 0.01  # closing costs, added to the balance

# ---------------------------------------------------------------- people
PAY_BANDS = ((30, "25-34"), (40, "35-44"), (50, "45-54"), (60, "55-64"))  # band midpoints
START_WEALTH_EDUCATION = {
    "bachelor": "degree",
    "master_plus": "degree",
    "short_tertiary": "no_degree",
    "upper_secondary": "no_degree",
    "below_upper_secondary": "no_degree",
}
# one adult living alone vs a couple (the surveys' budgets, rents and homes are couples'):
SINGLE_PER_PERSON = 1 / 1.5  # food, clothes, recreation, ... and the income they go with
#                              (OECD-modified scale: a couple 1.5, one adult 1)
SINGLE_SHARED = 0.8  # energy, furnishings, insurance, ... (shared costs fall less: the
#                      square-root scale, 1 / sqrt(2) ~ 0.7, to per-household 1)
SINGLE_HOME = 0.75  # rent and home price: a smaller home (one bedroom fewer; the square-
#                     root scale, 1 / sqrt(2))
CAREER_START_AGE = {  # age people with this education start work (pension years before
    #                    the simulation starts)
    "below_upper_secondary": 17,
    "upper_secondary": 19,
    "short_tertiary": 21,
    "bachelor": 22,
    "master_plus": 24,
}
OECD_CAREER_START = 22  # the OECD's replacement rates assume a career from 22 to the
#                         normal pension age
EXIT_DECISION_AGE = 60  # backtests: households leave work at the average exit age of the
#                         year they turn this (OECD, by year)
LAST_SURVIVOR_YEARS = 2.0  # a couple's second death comes ~2-4 years after the longer
#                             single life expectancy (independent lives); 2 is conservative
