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
# The four preferences, estimated jointly on the backtests (econsim.estimate: the US and
# Italian household backtests, with who lives with their parents, and the euro-area HFCS
# tables, equally; 300 households a wave; loss = absolute errors of median wealth, of the
# share owning, of how much more families with children own and of the share of young
# adults at their parents', each over the survey cells' own spread), by a coordinate
# line search with three refining rounds (data version 24: marriage for singles,
# mortality and divorce by education, young adults at their parents' as the census
# counts them, each country's lending rules), 60 evaluations:
#   values of owning (general, children) at patience 0.968, independence 0.2: 0, 3 /
#   0, 6 / 0.75, 3 / 0.75, 6 / 0.07, 3 / 0.07, 6: loss 1.733 / 1.750 / 2.036 / 2.007 /
#   1.688 / 1.677 - a small general value (US share owning -3.1 points at 0.07 against
#   -4.1 at 0); more overshoots in the US and Europe alike (+0.8 at 0.75)
#   the part for children: nearly flat from 4.5 (loss 1.681 / 1.677 / 1.675 / 1.676 at
#   4.5 / 6 / 7.5 / 9): past it every family that can buy does, and the rest lack the
#   money, so the backtests fix a floor, not the value
#   independence at 0.1 / 0.15 / 0.2 / 0.25: loss 1.516 / 1.581 / 1.675 / 1.880; Italian
#   young adults at their parents' +6.5 / +2.2 / -3.6 / -11.5 points against the census,
#   but leaving earlier costs Italian ownership (-3.5 / -4.3 / -5.2 / -6.0) and doubles
#   the families' gap (+5.3 / +7.3 / +8.9 / +10.6, survey 5.3)
#   patience 0.9657 / 0.9669 / 0.9682 / 0.9694 / 0.9707 (0.07, 6.316, 0.113): loss
#   1.542 / 1.534 / 1.512 / 1.509 / 1.515
# Left at the best point (loss 1.509), the median wealth by birth year and age is +0.80
# years of wages off in the US (mean miss 2.62), -0.40 in Italy (1.29) and +0.11 in the
# euro-area tables (0.88); the share owning -2.4, -3.6 and -1.7 points; families with
# children own 10.4 points more in the US (survey 10.6) and 5.2 in Italy (5.3); young
# adults at their parents' -0.4 points in the US, +5.4 in Italy
PATIENCE = 0.9694  # beta: weight on next year's wellbeing
OWNING_VALUE = 0.07  # what owning its home is worth to a household beyond the money, as a
#                      share of the home's rent a year (security of tenure, a payment that
#                      does not follow rents, control of the home)
OWNING_VALUE_CHILDREN = 6.316  # on top of it while children live at home (stability for
#                                 them: no forced moves, the same school, room of their
#                                 own)
INDEPENDENCE_VALUE = 0.113  # what a home of its own is worth beyond the money to a young
#                             adult living with its parents: the share by which what it
#                             spends at home is worth less than on its own (privacy, a
#                             life of its own; Kaplan 2012's form) - one leaves once rent
#                             is a small enough share of what it spends
LEAVING_YEARS_TRIED = (0, 1, 2, 4, 7, 11)  # years from now at which the plan of one
#                             living with its parents weighs moving out (weighed again
#                             each year, so the later ones need not be close)
HOME_PURCHASE_YEARS_TRIED = (0, 2, 5, 10)  # and, for each, the years after moving out at
#                             which it weighs buying (0: straight from its parents' home)
PERMANENT_SHOCK_DEVIATION = 0.1  # sd of lasting yearly changes in a household's pay (log):
#                            Carroll 1992, Blundell, Pistaferri & Preston 2008 (0.10-0.14)
TRANSITORY_SHOCK_DEVIATION = 0.1  # sd of passing yearly changes (log), beyond unemployment:
#                             Carroll 1992 (0.1); BPP's 0.17-0.2 includes measurement error
SUBSISTENCE_SHARE = 0.1  # the least a household spends per equivalent adult, x its
#                          expected income, whatever happens (beyond: borrowing or help)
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
BUDGET_ELASTICITY_HIGH = 0.4  # spending vs income above the survey couple's (below:
#                                   Plan.budget_elasticity, 1.0): how the living budget is
#                                   split (and, in the "budget" spending option, its size);
#                                   with the life-cycle plan (the default) the total comes
#                                   from the plan, so it moves no saving. Fitted when the
#                                   budget set saving (US and euro-area backtests)
PORTFOLIO_HALFWAY_WEALTH = 1.0  # free savings (years of income) at which a household's
#                                   mix is halfway from typical households' (bottom 70%) to
#                                   the whole household sector's (led by the wealthiest)
HOUSING_ELASTICITY = 0.75  # home price vs income relative to the survey couple (owners'
#                                   permanent-income elasticity 0.5-0.7 in the literature,
#                                   Mayo 1981; ~1 with education as the instrument, ACS)
CAR_ELASTICITY = 0.25  # car costs vs the same (unsourced; with the life-cycle plan only
#                        the split of spending between cars and the rest)
SCALE_BOUNDS = (0.25, 4.0)  # spending vs the survey couple's, at the extremes of income
HOME_DRIFT = ((999, 0.0),)  # owned home vs the price index, by age: none - a repeat-
#                                   sales index follows the same houses, so it already
#                                   includes their ageing; SCF owner cohorts' homes kept pace
#                                   with it (or gained, trading up), 1989-2025, nominal

# ---------------------------------------------------------------- when money runs short
# A household that would run out of money cuts discretionary spending (up to MAX_SQUEEZE
# of it) before borrowing - liquidity constraints (Deaton 1991, Zeldes 1989); children's
# costs count CHILD_DISCRETIONARY. Beyond BORROW_LIMIT, living costs are cut by up to
# SUBSISTENCE_CUT. The first cut is the "budget" spending option's only (the life-cycle
# plan already spends within its means); MAX_SQUEEZE, CHILD_DISCRETIONARY and
# SUBSISTENCE_CUT are unsourced rules of thumb.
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
BORROW_LIMIT = 0.23  # unsecured debt a household can carry, x a year's net income: US
#                      credit card limits USD 5.08tn (NY Fed Household Debt and Credit,
#                      2024 Q4) over disposable income USD 21.9tn (BEA 2024); beyond it,
#                      living costs are cut (Europe's card credit is smaller: an upper bound)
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
OWNER_CHILD_FACTOR = {  # home value with 1 / 2+ children at home vs none, owners at the
    #                    same income: married owners 25-55, log home value on log income,
    #                    children, 10-year age bands and survey years (tools/
    #                    owner_child_factors.py; bootstrap se 0.014-0.016)
    "USA": (1.058, 1.151),  # SCF 1963-2025, 19,117 owners (income elasticity 0.73)
    "ITA": (1.069, 1.097),  # SHIW 1989-2022, 28,328 owners (disposable income, 0.70)
}
OWNER_CHILD_FACTOR_ELSEWHERE = (1.063, 1.124)  # the mean of the two (the HFCS tables give
#                                             home values by household size only, mixed
#                                             with age: no measure at the same income)
DOWN_PAYMENT_HELP_CHANCE = 0.22  # share of first-time buyers whose family helps with the
#                                  down payment (NAR Profile of Home Buyers and Sellers
#                                  2025: a gift or loan from relatives or friends, 22%;
#                                  Engelhardt & Mayer 1998: about a fifth, 1988-1993)
DOWN_PAYMENT_HELP_SHARE = 0.5  # of what buying costs up front, where family helps
#                                (Engelhardt & Mayer 1998: over half the down payment);
#                                elsewhere x what older households own there vs the US
RENT_CHILD_FACTOR = (1.07, 1.16)  # US: new lease with 1 / 2+ children vs none, same income
#                                   and area (ACS: +5-8% / +11-16%); each country's own
#                                   (Eurostat tables, at the same income) in renting.csv

# ---------------------------------------------------------------- homes and mortgages
SWISS_STYLE_MORTGAGE = {"CHE", "LIE"}  # interest-only first mortgage, 2nd tranche amortised
OWNER_MAINTENANCE_PCT = 0.76  # upkeep, % of the home's value a year: what keeps a home as
#                               it is - US owners' routine maintenance ($105bn), necessary
#                               replacements (roofs, systems, windows: $197bn) and disaster
#                               repairs ($24bn) in 2023 (JCHS, Improving America's Housing
#                               2025, from the AHS) over owner-occupied real estate ($42.9tn,
#                               Fed Z.1 B.101, end-2023); remodels and additions are
#                               upgrades, not upkeep
MOVING_PCT = 0.7  # removals, % of the home's price: the average move cost USD 3,020 (This
#                   Old House 2025 survey of 1,000 movers) over the median existing-home
#                   price (NAR 2025, ~USD 414k); paid by owners and renters on each move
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
OWNER_EXITS = (  # owners who sell and rent instead each year, by age (backtests: life's
    #              upheavals - divorce, a job elsewhere, debts): under 50, first-time buyers
    #              2003-2020 leaving homeownership, 3.8% a year (FHFA Working Paper 24-02,
    #              Park, Liu, Avery & Costa 2024, National Mortgage Database: 15% within 5
    #              years, a third within 10; median buyer about 30); 50 and over, a quarter
    #              over 20 years (JCHS 2023 from the PSID, 1995-2015: 1.4%/yr); x the
    #              country's renting.csv mover_scale. (AHS "previous home owned" rates, 12-14%
    #              under 35, count young adults leaving their parents' home.)
    (50, 0.038),
    (999, 0.014),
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
DIVORCE_BY_AGE_YEARS = (1990, 2023)  # the years of the two profiles below
DIVORCE_BY_AGE = (  # how often couples of an age divorce, against all married couples:
    #               (age limit, 1990, 2023) - divorces per 1,000 married people by age over
    #               all ages, US (NCFMR FP-25-24: 1990 vital statistics 19.0 overall; 15-24
    #               47.2, 25-34 33.3, 35-44 22.6, 45-54 13.1, 55-64 5.1, 65+ 1.8; 2023 ACS
    #               13.7; 19.2, 18.7, 18.3, 16.7, 11.4, 6.1); linear between the years,
    #               the nearest outside them; every country's own level (params/divorce.csv)
    (25, 2.484, 1.401),
    (35, 1.753, 1.365),
    (45, 1.189, 1.336),
    (55, 0.689, 1.219),
    (65, 0.268, 0.832),
    (999, 0.095, 0.445),
)
SURVIVOR_PENSION_SHARE = {  # a widow's or widower's pension: this share of the late
    #                          partner's, on top of their own (income tests left out). The
    #                          US: the larger of the two (Social Security survivor benefit,
    #                          100% of the deceased's when larger; None here). Italy 60%
    #                          (pensione di reversibilita, L. 335/1995), Germany 55% (grosse
    #                          Witwenrente, SGB VI s. 67), France 54% (pension de reversion,
    #                          regime general), Spain 52% (pension de viudedad), Portugal 60%
    #                          (pensao de sobrevivencia)
    "USA": None,
    "ITA": 0.60,
    "DEU": 0.55,
    "FRA": 0.54,
    "ESP": 0.52,
    "PRT": 0.60,
}
SPOUSE_PENSION_SHARE = {  # a married partner's pension while both live: at least this
    #                         share of the other partner's (the US Social Security spouse's
    #                         benefit, up to 50% of the worker's primary insurance amount at
    #                         full retirement age, 42 U.S.C. 402(b)); countries not listed
    #                         pay none on a partner's record
    "USA": 0.5,
}
SURVIVOR_PENSION_SHARE_ELSEWHERE = 0.5  # unsourced: about the countries above, a little
#                                         less (several pay only with children or a low
#                                         income, e.g. the Netherlands' ANW)
LAST_BIRTH_AGE = 45  # the head's age: no births drawn or expected after (US 2023: 4.1% of
#                     births to mothers 40 and older, CDC NCHS Data Brief, Births in the US
#                     2023)
UNION_TO_FIRST_BIRTH = 4.5  # years from a couple moving in together to a first child, on
#                             average: GGS-II, born 1970-89, men and women, northern,
#                             western and central-eastern Europe 3.7-5.3 (Compans,
#                             Trimarchi & Beaujouan 2026, Vienna Yearbook of Population
#                             Research, Table 1); US medians first union to first birth 6-7
#                             (Andersson, Thomson & Duntava 2017, Table 4) count those who
#                             never have one
