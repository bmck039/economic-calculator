"""The sidebar: every input of the plan, one function per section. Each section reads
what earlier sections chose from one namespace, `v`, and adds its own choices to it."""

from __future__ import annotations

from types import SimpleNamespace

import streamlit as st

from econsim import params
from econsim.assumptions import OWNING_VALUE, OWNING_VALUE_CHILDREN, PATIENCE
from econsim.inputs import horizon_default, resolve
from econsim.model import EDUCATION, Earner, Plan
from ui import settings
from ui.common import DEGREE_SHORT, flag, source_label
from ui.names import global_key, place_key
from ui.settings import follow

LIFE_CYCLE = "Planned over a lifetime"
BUY_WHEN_IT_PAYS = "Buy when it pays"  # the household decides (Plan.home_buying)
BUY_AT_AGE = "Buy a home"  # from the age chosen


def buy_house_age(choices: SimpleNamespace):
    """The age the plan may buy from: the age chosen, today (deciding for itself) or
    never (renting)."""
    if choices.tenure == BUY_AT_AGE:
        return int(choices.buy_age)
    if choices.tenure == BUY_WHEN_IT_PAYS:
        return int(choices.age1)
    return None


TYPICAL_BUDGET = "A typical household's budget"


def render(store, countries: list[tuple[str, str]]) -> SimpleNamespace:
    """Draw the sidebar; returns every choice (and the defaults they were compared with)."""
    choices = SimpleNamespace(
        store=store,
        countries=countries,
        names=dict(countries),
        iso_by_name={name: iso3 for iso3, name in countries},
    )
    st.sidebar.title("Life plan")
    choices.share_box = settings.restore(st.sidebar)
    for section in (
        _place,
        _partners,
        _family,
        _housing,
        _emergencies,
        _wealth_now,
        _student_debt,
        _other_costs,
        _later_life,
        _returns,
        _us_abroad,
    ):
        section(choices)
    return choices


def _place(choices: SimpleNamespace) -> None:
    """Country (and US state), and the places to compare with."""
    default_country = (
        "Netherlands" if "Netherlands" in choices.iso_by_name else choices.countries[0][1]
    )
    country_name = st.sidebar.selectbox(
        "Country",
        [n for _, n in choices.countries],
        index=[n for _, n in choices.countries].index(default_country),
        key=global_key("country"),
    )
    choices.iso3 = choices.iso_by_name[country_name]
    choices.state = None
    if choices.iso3 == "USA":
        state_names = params.us_state_names()
        state_codes = [None] + sorted(state_names, key=state_names.get)
        choices.state = st.sidebar.selectbox(
            "US state",
            state_codes,
            format_func=lambda code: "National average" if code is None else state_names[code],
            help="State earnings, rents, home prices, property tax, state income "
            "tax, price level, health premiums, car insurance and paid "
            "family leave.",
            key=global_key("us_state"),
        )
    choices.country_data = choices.store.country(choices.iso3, choices.state)
    # places to compare: every country, and (US) every state - except the one chosen above
    all_state_names = params.us_state_names()
    choices.places = {n: (i, None) for i, n in choices.countries}
    if "USA" in choices.names:
        for code in sorted(all_state_names, key=all_state_names.get):
            choices.places[f"{choices.names['USA']} – {all_state_names[code]}"] = ("USA", code)
    choices.here = (choices.iso3, choices.state)
    choices.compare_names = st.sidebar.multiselect(
        "Compare with (up to 3 total)",
        [n for n, place in choices.places.items() if place != choices.here],
        default=[
            n
            for n in ("United States", "Germany")
            if n in choices.places and choices.places[n] != choices.here
        ][:2],
        max_selections=2,
        key=global_key("compare_with"),
        help="Countries, or US states (type a state's name).",
    )
    choices.compare_names = [
        n
        for n in choices.compare_names
        if n in choices.places and choices.places[n] != choices.here
    ]

    def place_key_for(name: str) -> str:
        """Session key of a per-place setting (its default differs by country and state)."""
        return place_key(name, choices.iso3, choices.state)

    choices.place_key = place_key_for


def _partners(choices: SimpleNamespace) -> None:
    """Ages, pay, degrees, jobs, careers, retirement and the horizon."""
    with st.sidebar.expander("👫 Partners & career", expanded=True):
        choices.single = st.checkbox(
            "One person living alone",
            False,
            key=global_key("living_alone"),
            help="A single adult (with or without children): only partner 1 earns, one "
            "car, a smaller home and the living costs of a one-adult household. "
            "Partner 2's settings are then ignored.",
        )
        left, right = st.columns(2)
        choices.age1 = left.number_input("Partner 1 age", 18, 70, 23, key=global_key("p1_age"))
        choices.age2 = right.number_input(
            "Partner 2 age", 18, 70, 24, key=global_key("p2_age"), disabled=choices.single
        )
        percentile_options = [
            percentile
            for percentile in ("p10", "p25", "median", "p75", "p90")
            if percentile in choices.country_data.earnings
        ] or ["median"]
        choices.percentile_labels = {
            "p10": "10th pct",
            "p25": "25th pct",
            "median": "Median",
            "p75": "75th pct",
            "p90": "90th pct",
        }
        choices.percentile1 = left.selectbox(
            "P1 income",
            percentile_options,
            index=percentile_options.index("median") if "median" in percentile_options else 0,
            format_func=choices.percentile_labels.get,
            key=global_key("p1_pay_level"),
        )
        choices.percentile2 = right.selectbox(
            "P2 income",
            percentile_options,
            index=percentile_options.index("median") if "median" in percentile_options else 0,
            format_func=choices.percentile_labels.get,
            key=global_key("p2_pay_level"),
        )
        degree_options = [None] + list(EDUCATION)
        degree_help = (
            "Highest completed education. Sets the unemployment risk (and the Context "
            "tab's job-market figures) for people of that age and degree, and - if 'Pay "
            "follows the degree' is on - scales pay by the country's full-time earnings "
            "gap for that degree (OECD Education at a Glance). "
            + "; ".join(f"{DEGREE_SHORT[k]} = {label}" for k, label in EDUCATION.items())
        )
        choices.degree1 = left.selectbox(
            "P1 highest degree",
            degree_options,
            format_func=lambda k: DEGREE_SHORT[k or "all"],
            help=degree_help,
            key=global_key("p1_degree"),
        )
        choices.degree2 = right.selectbox(
            "P2 highest degree",
            degree_options,
            format_func=lambda k: DEGREE_SHORT[k or "all"],
            help=degree_help,
            key=global_key("p2_degree"),
        )
        choices.career_data = choices.country_data.career
        job_labels = {
            None: "Typical for our age & degree",
            "FT_grad": "Full time, job needs my degree",
            "FT_nongrad": "Full time, job doesn't need a degree",
            "PT": "Part time",
            "U": "Looking for work",
        }
        job_options = list(job_labels) if choices.career_data is not None else [None]
        mix_help = ""
        if choices.career_data is not None:

            def typical_mix(age, degree):
                mix = choices.career_data.mix(age, degree)
                return ", ".join(
                    f"{job_labels[k].lower()} {share:.0%}" for k, share in mix.items()
                )

            survey = (
                "CPS " + choices.career_data.window
                if choices.career_data.measured_moves
                else "national LFS"
            )
            mix_help = (
                f" Today ({survey})"
                ", people your age with your degree who work "
                f"or look for work: P1 {typical_mix(int(choices.age1), choices.degree1)}; P2 "
                f"{typical_mix(int(choices.age2), choices.degree2)}."
            )
        choices.job1 = left.selectbox(
            "P1 now",
            job_options,
            format_func=job_labels.get,
            key=choices.place_key("p1_job_now"),
            help="Your situation today. 'Typical' = today's mix for people of your "
            "age and degree (students excluded)." + mix_help,
        )
        choices.job2 = right.selectbox(
            "P2 now", job_options, format_func=job_labels.get, key=choices.place_key("p2_job_now")
        )
        choices.pay_now1 = left.number_input(
            f"P1 gross pay now ({choices.country_data.currency}/month)",
            0.0,
            1e6,
            0.0,
            100.0,
            key=choices.place_key("p1_pay_now"),
            disabled=choices.job1 == "U",
            help="Optional (0 = typical). Before tax, all jobs. Sets where you "
            "are in the pay distribution for your situation, age and "
            "degree; you keep that place as you move on.",
        )
        choices.pay_now2 = right.number_input(
            f"P2 gross pay now ({choices.country_data.currency}/month)",
            0.0,
            1e6,
            0.0,
            100.0,
            key=choices.place_key("p2_pay_now"),
            disabled=choices.job2 == "U",
        )
        choices.careers_follow_market = choices.career_data is not None and st.checkbox(
            "Careers follow today's job market",
            True,
            help="Each year a partner can be full time in a job that needs a degree, full time "
            "in one that doesn't, part time, or looking for work - the same model in every "
            "country. Starting from the typical mix you have, at each age, the mix of "
            "people that age today (surveys show no lasting generation gaps in "
            "unemployment or full-time work). Starting from your own situation, the "
            "difference closes as fast as people really move (US CPS households a year "
            "apart; underemployment as sticky as Strada / Burning Glass measured: 73% of "
            "graduates who start underemployed still are 10 years later). Mix: US CPS; "
            "elsewhere unemployment by age and degree, the part-time share and graduates "
            "in lower-level jobs from the national LFS. Pay grows as your generation's "
            "full-time pay (today's age brackets + the gap that lasts). Off: full-time "
            "earnings by age.",
            key=global_key("careers_follow_market"),
        )
        choices.job_market = st.radio(
            "Job market ahead",
            ["Stays as it is now", "Keeps changing as in the last year (5 more years)"],
            disabled=not choices.careers_follow_market,
            help="Keeps changing: the change in year-on-year moves between the prior "
            "12 months and the last 12 continues for 5 more years, then holds.",
            key=global_key("job_market_ahead"),
        )
        choices.pay_follows_degree = st.checkbox(
            "Pay follows the degree",
            True,
            disabled=not (choices.degree1 or choices.degree2),
            help="On: earnings = the country's age profile for all workers x "
            "the full-time pay of that degree relative to all degrees, by "
            "age (e.g. a bachelor's in the US ~1.3x at 25-34). Off: the "
            "all-degree profile (use the income percentile instead).",
            key=global_key("pay_follows_degree"),
        )
        choices.career_growth1 = left.slider(
            "P1 career growth",
            0.0,
            2.0,
            1.0,
            0.1,
            disabled=bool(choices.careers_follow_market),
            help="1.0 = follow the country's age-earnings profile (cross-section of "
            "today's workers by age). 0 = flat career; 2 = twice as steep. (Not "
            "used when careers follow today's job market.)",
            key=global_key("p1_career_growth"),
        )
        choices.career_growth2 = right.slider(
            "P2 career growth",
            0.0,
            2.0,
            1.0,
            0.1,
            disabled=bool(choices.careers_follow_market),
            key=global_key("p2_career_growth"),
        )
        retirement_age = choices.country_data.retirement_age
        choices.retirement_age_default = (
            int(round(retirement_age.value)) if retirement_age is not None else 67
        )
        choices.retirement_age = st.slider(
            "Retirement age (pay stops, pension starts)",
            50,
            80,
            choices.retirement_age_default,
            key=choices.place_key("retirement_age"),
            help=(
                source_label(retirement_age, "{:g}")
                if retirement_age is not None
                else "No OECD data: 67."
            )
            + " Today's young workers "
            "retire later than today's retirees where the retirement age is "
            "linked to life expectancy (e.g. Denmark, Estonia, Italy, Sweden).",
        )
        horizon = horizon_default(
            Plan(
                country=choices.iso3,
                earners=(Earner(int(choices.age1)), Earner(int(choices.age2))),
            ),
            choices.country_data,
        )
        choices.horizon_default = max(int(horizon.value), int(choices.age1) + 5)
        choices.horizon = st.slider(
            "Simulate until P1 age",
            int(choices.age1) + 5,
            105,
            choices.horizon_default,
            key=choices.place_key("horizon_age"),
            help=source_label(horizon, "{:g}") + " The pension is paid from the retirement age, "
            "indexed to prices; savings are drawn down slowly.",
        )
        cohort_options = {
            "history": "As much as gaps have lasted in past surveys",
            "full": "The whole gap lasts",
            "off": "None (today's age brackets)",
        }
        choices.cohort_mode = st.radio(
            "How far our generation's gap to the one before us lasts",
            list(cohort_options),
            format_func=cohort_options.get,
            key=choices.place_key("generation_gap"),
            help="People of your age now vs people 10 years older when they were your age "
            "(pay relative to all workers; wealth; unemployment). History (US: CPS ASEC "
            "every year since 2003, SCF since 1989) says how much of such a gap is still "
            "there years later; the rest closes as you reach today's older brackets.",
        )
        if choices.careers_follow_market:
            st.caption(
                f"Careers: {choices.career_data.source} ({choices.career_data.window}) - "
                "situations and pay for your "
                "age and degree."
            )
        else:
            earnings_source = choices.country_data.earnings_source
            st.caption(
                f"Earnings: {earnings_source.label}{flag(earnings_source)}. "
                f"{earnings_source.note[:160]}"
            )


def _family(choices: SimpleNamespace) -> None:
    """Marriage, children, parental leave, childcare."""
    with st.sidebar.expander("💍 Marriage & kids"):
        choices.married = st.checkbox(
            "Get married", True, key=global_key("get_married"), disabled=choices.single
        )
        choices.marriage_age = st.number_input(
            "Marriage at P1 age",
            18,
            80,
            max(int(choices.age1), 28),
            disabled=not choices.married,
            key=follow(global_key("marriage_age"), max(int(choices.age1), 28)),
        )
        choices.wedding_cost = st.number_input(
            f"Wedding cost ({choices.country_data.currency})",
            0.0,
            1e7,
            float(round(choices.country_data.wedding_cost.value, -2)),
            500.0,
            key=choices.place_key("wedding_cost"),
            help=source_label(choices.country_data.wedding_cost),
            disabled=not choices.married,
        )
        child_age_options = ["none"] + list(range(int(choices.age1), 56))
        choices.child1_age = st.selectbox(
            "Child 1 born at P1 age",
            child_age_options,
            index=child_age_options.index(max(int(choices.age1), 30))
            if max(int(choices.age1), 30) in child_age_options
            else 0,
            key=follow(
                global_key("child1_age"),
                max(int(choices.age1), 30)
                if max(int(choices.age1), 30) in child_age_options
                else "none",
            ),
        )
        choices.child2_age = st.selectbox(
            "Child 2 born at P1 age",
            child_age_options,
            index=child_age_options.index(max(int(choices.age1), 33))
            if max(int(choices.age1), 33) in child_age_options
            else 0,
            key=follow(
                global_key("child2_age"),
                max(int(choices.age1), 33)
                if max(int(choices.age1), 33) in child_age_options
                else "none",
            ),
        )
        choices.household_rules = choices.country_data.household_rules or {}
        choices.childcare_from = st.slider(
            "Paid childcare from child age",
            0,
            3,
            1,
            help="Usually when paid parental leave ends.",
            key=global_key("childcare_from_age"),
        )
        st.caption(
            f"Full-time paid care until free pre-school at age "
            f"{choices.household_rules.get('free_childcare_from', 5):g}, then after-school care "
            f"(20%) to 10; school from {choices.household_rules.get('school_age', 6):g}. Child "
            "living "
            "costs: OECD-modified equivalence scale (+20% of the couple budget per child, +33% "
            "from 14)."
        )
        choices.childcare_to = None
        choices.leave_taker = st.radio(
            "Main parental leave taken by",
            ["Partner 1", "Partner 2"],
            index=1,
            horizontal=True,
            key=global_key("main_leave_taker"),
        )
        leave_months = choices.household_rules.get(
            "leave1_months", 0
        ) + choices.household_rules.get("leave2_months", 0)
        family_earnings = choices.country_data.family_earnings or {}
        work_with_young_children = family_earnings.get(("2", "lt6", "all"))
        choices.work_mode = st.radio(
            "Main parent's work while children are young",
            ["Country typical", "Full time"],
            horizontal=True,
            help="Country typical: the main parent's pay follows the employment "
            "rate x usual hours of mothers aged 25-49 relative to women "
            "without children, by the youngest child's age (Eurostat LFS; "
            "US: CPS microdata; Canada: StatCan), until the youngest is 18. "
            "Childcare falls with it. Full time: both keep working full "
            "time (only parental leave).",
            key=global_key("main_parent_work"),
        )
        if work_with_young_children is not None:
            family_source = choices.country_data.family_source
            st.caption(
                f"{choices.country_data.name}: with 2 children and the youngest under 6, mothers' "
                f"paid work is {min(work_with_young_children, 1.0):.0%} of women without children "
                f"({family_source.source if family_source else ''} "
                f"{family_source.year if family_source else ''})."
            )
        leave_home = choices.country_data.leave_home_age
        choices.leave_home_default = (
            int(round(leave_home.value))
            if leave_home is not None and leave_home.value == leave_home.value
            else 18
        )
        choices.leave_home_age = st.number_input(
            "Children live at home (and cost money) until age",
            16,
            35,
            max(choices.leave_home_default, 18),
            key=choices.place_key("children_home_until"),
            help=(
                f"Default: average age of leaving the parental home in "
                f"{choices.country_data.name}, {leave_home.value:.1f} ({leave_home.source}, "
                f"{leave_home.year})."
                if leave_home is not None
                else "No data: 18."
            )
            + " Child benefits and tax allowances still end at 18.",
        )
        choices.leave_scale = st.slider(
            "Parental leave vs country typical",
            0.0,
            2.0,
            1.0,
            0.1,
            help=f"Typical: {leave_months:.1f} months for the main parent, "
            f"{choices.household_rules.get('partner_leave_months', 0):.1f} for the other "
            "(OECD Family Database; national rules).",
            key=global_key("parental_leave_scale"),
        )
        choices.childcare_cost = st.number_input(
            f"Childcare per child in care ({choices.country_data.currency}/year)",
            0.0,
            1e7,
            float(round(choices.country_data.childcare_per_child.value)),
            100.0,
            key=choices.place_key("childcare_cost"),
            help=source_label(choices.country_data.childcare_per_child),
        )


def _housing(choices: SimpleNamespace) -> None:
    """Renting or buying, the home, the mortgage, lending rules, cars, lifestyle."""
    with st.sidebar.expander("🏡 Housing"):
        choices.tenure = st.radio(
            "Tenure",
            [BUY_WHEN_IT_PAYS, BUY_AT_AGE, "Rent forever"],
            horizontal=True,
            key=global_key("tenure"),
            help="Buy when it pays: you rent until, in a year you move, owning would cost "
            "less than renting the same home and your plan expects to live better for it "
            "(and lenders and savings allow). Buy a home: as soon as you can from the age "
            "you choose.",
        )
        choices.owning_value = st.slider(
            "What owning is worth beyond the money (% of the rent)",
            0,
            100,
            int(round(100 * OWNING_VALUE)),
            5,
            disabled=choices.tenure != BUY_WHEN_IT_PAYS,
            key=global_key("owning_value"),
            help="What owning your home is worth to you for itself - security of tenure, "
            "a payment that does not follow rents, a home you control - as a share of "
            "what renting it would cost a year. Buying when it pays counts it with the "
            "money. The default is the value at which real households, started from past "
            "wealth surveys, end up owning their homes as often as their generation "
            "really did (the same for every country): small - what owning is worth "
            "beyond the money is mostly a family matter (next). Higher: buy sooner.",
        )
        choices.owning_value_children = st.slider(
            "...and more while children live at home (% of the rent)",
            0,
            200,
            int(round(100 * OWNING_VALUE_CHILDREN)),
            5,
            disabled=choices.tenure != BUY_WHEN_IT_PAYS,
            key=global_key("owning_value_children"),
            help="What owning is worth on top while children live at home - stability "
            "for them: no forced moves, the same school, room of their own. The default "
            "is the value at which real households with children own as much more often "
            "than those without as they really did, and their generation's ownership "
            "comes closest (US about 11 points more, Italy about 4).",
        )
        choices.down_payment_help = st.slider(
            "Family pays of the first home's up-front costs (%)",
            0,
            100,
            0,
            5,
            disabled=choices.tenure not in (BUY_WHEN_IT_PAYS, BUY_AT_AGE),
            key=global_key("down_payment_help"),
            help="The share of the down payment, taxes and fees of your first home that "
            "family pays when you buy. About a fifth of US first-time buyers get such "
            "help, on average about half of the down payment (NAR 2025; Engelhardt & "
            "Mayer 1998); the backtests draw it at that chance.",
        )
        choices.rent = st.number_input(
            f"Rent before buying ({choices.country_data.currency}/month, excl. utilities)",
            0.0,
            1e6,
            float(round(choices.country_data.rent.value)),
            25.0,
            key=choices.place_key("rent"),
            help=source_label(choices.country_data.rent)
            + ". That is a new lease for a couple like you. Later years: you stay and "
            "your rent rises a little less than market rents, or (as often as renting "
            "couples your age move) you take a new lease that follows your income and "
            "children. The rent shown is the expected one.",
        )
        choices.buy_age = st.number_input(
            "Buy at P1 age",
            18,
            90,
            max(int(choices.age1), 30),
            disabled=choices.tenure != BUY_AT_AGE,
            key=follow(global_key("buy_age"), max(int(choices.age1), 30)),
        )
        price_inputs = resolve(
            Plan(
                country=choices.iso3,
                earners=(
                    Earner(int(choices.age1), education=choices.degree1),
                    Earner(int(choices.age2), education=choices.degree2),
                ),
                buy_house_age=int(choices.buy_age),
            ),
            choices.country_data,
        )["home_price"]
        choices.home_price_default = float(round(price_inputs["value"], -3))
        choices.home_price = st.number_input(
            f"Home price today ({choices.country_data.currency})",
            0.0,
            1e9,
            choices.home_price_default,
            5000.0,
            key=follow(choices.place_key("home_price"), choices.home_price_default),
            help=price_inputs["source"]
            + " Prices follow the house-price outlook below until you buy.",
        )
        left, right = st.columns(2)
        choices.down_payment_pct = left.number_input(
            "Down payment %",
            0.0,
            100.0,
            float(round(choices.country_data.down_payment_pct.value, 1)),
            0.5,
            key=choices.place_key("down_payment_pct"),
            help=source_label(choices.country_data.down_payment_pct, "{:.1f}"),
        )
        choices.transfer_tax_pct = right.number_input(
            "Transfer tax %",
            0.0,
            20.0,
            float(choices.country_data.transfer_tax_pct.value),
            0.25,
            key=choices.place_key("transfer_tax_pct"),
            help=source_label(choices.country_data.transfer_tax_pct, "{:.2f}"),
        )
        choices.mortgage_rate = left.number_input(
            "Mortgage rate %",
            0.0,
            25.0,
            float(round(choices.country_data.mortgage_rate.value, 2)),
            0.05,
            key=choices.place_key("mortgage_rate"),
            help=source_label(choices.country_data.mortgage_rate, "{:.2f}"),
        )
        lending_rules = choices.country_data.lending_rules or {}
        choices.term_default = int(lending_rules.get("term") or 0) or 25
        choices.mortgage_years = right.number_input(
            "Term (years)",
            5,
            50,
            choices.term_default,
            key=choices.place_key("mortgage_term"),
            help="Country typical maximum. Switzerland: the first mortgage is "
            "interest-only; the part above 2/3 of the price is repaid in 15y.",
        )
        choices.owner_cost_default = (
            round(
                0.7
                + (lending_rules.get("property_tax_pct") or 0)
                + (lending_rules.get("home_ins_pct") or 0),
                2,
            )
            if lending_rules
            else 1.0
        )
        choices.owner_cost_pct = left.number_input(
            "Upkeep + property tax + insurance %/yr",
            0.0,
            5.0,
            choices.owner_cost_default,
            0.05,
            key=choices.place_key("owner_costs_pct"),
            help=f"Default: 0.7% upkeep + "
            f"{lending_rules.get('property_tax_pct', 0):g}% property tax + "
            f"{lending_rules.get('home_ins_pct', 0):g}% home insurance.",
        )
        home_outlook_options = ["With incomes", "Recent trend (10 yrs)", "Custom"]
        home_trend, rent_trend = choices.country_data.home_trend, choices.country_data.rent_trend
        choices.home_outlook = st.radio(
            "House prices & rents",
            home_outlook_options,
            index=1 if (home_trend or rent_trend) else 0,
            horizontal=True,
            key=choices.place_key("home_outlook"),
            help="With incomes: prices and rents grow with real wages (constant "
            "price-to-income, the long-run norm). Recent trend: the last ~20 "
            "years' real growth continues for 10 years, then with incomes"
            + (
                f" (homes {home_trend.value:+.1f}%/yr, {home_trend.year}"
                if home_trend
                else " (no index"
            )
            + (f"; rents {rent_trend.value:+.1f}%/yr)." if rent_trend else ").")
            + " Custom: your own rate for both.",
        )
        real_growth_default = float(round(choices.country_data.past_real_wage_growth.value, 2))
        choices.home_real_growth = right.number_input(
            "Real house-price & rent growth %/yr",
            -5.0,
            5.0,
            real_growth_default,
            0.1,
            key=choices.place_key("home_growth"),
            disabled=choices.home_outlook != "Custom",
            help="Custom only. Default = real wage growth.",
        )
        choices.rate_outlook = st.radio(
            "After the fixed period, the mortgage rate is",
            ["Market outlook", "20-year average"],
            horizontal=True,
            help="Market outlook: today's mortgage rate moved by "
            "the change in short rates the market expects (10-year yield - 0.5 term "
            "premium vs today's 3-month rate)"
            + (
                f": {rates['mortgage_rate_future']:.2f}%"
                if (rates := choices.country_data.rates or {}).get("mortgage_rate_future")
                is not None
                else " (no data here)"
            )
            + ". 20-year average: the mean rate on new mortgages since ~2005"
            + (
                f": {lending_rules['rate_longrun']:g}%."
                if (lending_rules := choices.country_data.lending_rules or {}).get("rate_longrun")
                else "."
            ),
            key=global_key("mortgage_rate_after_fixed"),
        )
        choices.use_lending_rules = st.checkbox(
            "Use the country's lending rules",
            True,
            help=str(lending_rules.get("source", "")) or "No curated rules: 40% of net income.",
            key=global_key("country_lending_rules"),
        )
        choices.max_payment_pct = st.slider(
            "Max mortgage payment, % of net income",
            20,
            60,
            40,
            disabled=choices.use_lending_rules,
            key=global_key("max_payment_pct"),
        )
        if lending_rules:
            st.caption(
                f"Lending: min. down {lending_rules['down_pct']:g}%"
                + (
                    f" ({lending_rules['down_pct_young']:g}% to age "
                    f"{lending_rules['young_max_age']:g})"
                    if lending_rules.get("young_max_age")
                    and lending_rules["down_pct_young"] != lending_rules["down_pct"]
                    else ""
                )
                + (
                    f", payment ≤ {lending_rules['dsti_max']:g}% of {lending_rules['dsti_basis']} "
                    "income"
                    if lending_rules.get("dsti_max")
                    else ""
                )
                + (
                    f", loan ≤ {lending_rules['lti_max']:g}× gross"
                    if lending_rules.get("lti_max")
                    else ""
                )
                + f"; rate fixed {lending_rules['fixation_years']:g}y."
            )
        cars_default = (
            int(choices.household_rules.get("cars", 1) or 1) if choices.household_rules else 1
        )
        choices.cars = st.number_input(
            "Cars owned",
            0,
            3,
            cars_default,
            key=choices.place_key("cars"),
            help="Depreciation, insurance (young-driver surcharge), road tax, "
            "fuel, maintenance, tolls; adults without a car get a "
            "public-transport pass.",
        )
        choices.budget_scale = st.slider(
            "Lifestyle vs survey average couple",
            0.5,
            2.0,
            1.0,
            0.05,
            help="Scales the survey budget (food, transport, leisure, ...).",
            key=global_key("lifestyle_scale"),
        )


def _emergencies(choices: SimpleNamespace) -> None:
    """Unexpected costs, unemployment, the emergency fund, a job loss."""
    with st.sidebar.expander("🚨 Emergencies & job loss"):
        choices.emergency_cost = st.number_input(
            f"Extra unexpected costs ({choices.country_data.currency}/year)",
            0.0,
            1e7,
            float(round(choices.country_data.emergency_expense_size.value)),
            50.0,
            key=choices.place_key("unexpected_costs"),
            help=source_label(choices.country_data.emergency_expense_size)
            + " Stress test: e.g. one such shock per year.",
        )
        choices.unemployment_risk = st.checkbox(
            "Deduct the average cost of unemployment",
            True,
            help="Each year: unemployment rate for the partner's age band and "
            "degree (headline ILO rate: people who lose all pay) x net pay x "
            "(1 - benefit replacement). See the Context tab.",
            key=global_key("unemployment_risk"),
        )
        choices.emergency_fund_months = st.slider(
            "Emergency fund target (months of spending)",
            0.0,
            24.0,
            6.0,
            0.5,
            key=global_key("emergency_fund_months"),
        )
        choices.protect_savings = st.checkbox(
            "Cut optional spending before using savings",
            False,
            key=global_key("cut_before_savings"),
            help="Only when spending follows a typical household's budget (Other costs & "
            "options). In any working year when income doesn't cover the regular bills "
            "(a job loss, a new baby, rent rising faster than pay), cut eating out, recreation, "
            "clothing, furnishings and similar - by up to half - before touching savings. "
            "Off: like most households, keep spending and use savings, and cut only once "
            "they run out (then borrow a little, then cut everything else).",
        )
        choices.job_loss_on = st.checkbox("Simulate a job loss", key=global_key("job_loss"))
        first, second, third = st.columns(3)
        choices.job_loss_partner = first.selectbox(
            "Who", [1, 2], disabled=not choices.job_loss_on, key=global_key("job_loss_partner")
        )
        choices.job_loss_age = second.number_input(
            "At P1 age",
            18,
            90,
            int(choices.age1) + 10,
            disabled=not choices.job_loss_on,
            key=follow(global_key("job_loss_age"), int(choices.age1) + 10),
        )
        choices.job_loss_months = third.number_input(
            "Months", 1, 36, 6, disabled=not choices.job_loss_on, key=global_key("job_loss_months")
        )
        if choices.country_data.nrr:
            st.caption(
                "Net replacement rates (OECD TaxBEN, couple, latest): "
                + ", ".join(
                    f"{months} mo {rate.value:.0f}%"
                    for months, rate in sorted(choices.country_data.nrr.items())
                )
            )


def _wealth_now(choices: SimpleNamespace) -> None:
    """Savings, retirement accounts and a home already owned."""
    # defaults the engine would use for the primary country (rates, portfolio, loans)
    buy_age = buy_house_age(choices)
    earners = (
        Earner(
            int(choices.age1),
            choices.percentile1,
            choices.career_growth1,
            education=choices.degree1,
        ),
        Earner(
            int(choices.age2),
            choices.percentile2,
            choices.career_growth2,
            education=choices.degree2,
        ),
    )
    choices.defaults = resolve(
        Plan(country=choices.iso3, earners=earners, buy_house_age=buy_age), choices.country_data
    )

    with st.sidebar.expander("💰 What we have now"):
        own_default = bool(choices.defaults["own_home"]["value"])
        choices.own_home = st.checkbox(
            "We already own our home",
            own_default,
            key=follow(choices.place_key("own_home"), own_default),
            help=choices.defaults["own_home"]["source"],
        )
        choices.wealth_defaults = resolve(
            Plan(
                country=choices.iso3,
                earners=earners,
                buy_house_age=buy_age,
                own_home=choices.own_home,
            ),
            choices.country_data,
        )

        def wealth_input(label, key, step=1000.0):
            default = float(choices.wealth_defaults[key]["value"])
            value = st.number_input(
                label,
                0.0,
                1e9,
                default,
                step,
                key=follow(choices.place_key(key), default),
                help=choices.wealth_defaults[key]["source"]
                + (
                    f" ({choices.wealth_defaults[key]['note']})"
                    if choices.wealth_defaults[key].get("note")
                    else ""
                ),
            )
            return value, default

        choices.savings_now, choices.savings_default = wealth_input(
            f"Savings: bank + investments ({choices.country_data.currency})", "starting_savings"
        )
        choices.retirement_now, choices.retirement_default = wealth_input(
            f"Retirement accounts ({choices.country_data.currency})", "starting_retirement"
        )
        if choices.own_home:
            choices.home_value_now, choices.home_value_default = wealth_input(
                f"Home value ({choices.country_data.currency})", "home_value_now", 5000.0
            )
            choices.mortgage_now, choices.mortgage_default = wealth_input(
                f"Mortgage left ({choices.country_data.currency})", "mortgage_now", 5000.0
            )
            rate_default = float(round(choices.wealth_defaults["mortgage_rate_now"]["value"], 2))
            years_left_default = int(choices.wealth_defaults["mortgage_years_left"]["value"])
            choices.mortgage_rate_now = st.number_input(
                "Rate on our mortgage %",
                0.0,
                20.0,
                rate_default,
                0.05,
                key=follow(choices.place_key("own_mortgage_rate"), rate_default),
                help=choices.wealth_defaults["mortgage_rate_now"]["source"],
            )
            choices.mortgage_years_left = st.number_input(
                "Years left on it",
                0,
                40,
                years_left_default,
                1,
                key=follow(choices.place_key("own_mortgage_years"), years_left_default),
                help=choices.wealth_defaults["mortgage_years_left"]["source"],
            )
        wealth_source = choices.wealth_defaults["starting_savings"].get("source", "")
        st.caption(
            "Defaults: what families of your age "
            + (
                "and degree hold now (Federal Reserve Survey of Consumer Finances, "
                f"{choices.wealth_defaults['starting_savings'].get('year', '')})."
                if choices.iso3 == "USA"
                and choices.wealth_defaults["starting_savings"].get("year")
                else f"hold (ECB Household Finance and Consumption Survey, "
                f"{choices.wealth_defaults['starting_savings'].get('year', '')}; all households, "
                "by age only)."
                if "HFCS" in wealth_source
                else "- no survey of wealth by age is loaded for this country, so enter yours."
            )
        )


def _student_debt(choices: SimpleNamespace) -> None:
    """Student debt, its rate and term."""
    with st.sidebar.expander("🎓 Student debt"):
        typical_debt = choices.country_data.student_debt or {}
        # typical borrower's debt per partner's degree (the engine moves it to today's money;
        # only partners up to 30 are assumed to still owe it)
        choices.student_debt_typical = round(
            sum(
                typical_debt[e].value
                for e, age in ((choices.degree1, choices.age1), (choices.degree2, choices.age2))
                if e in typical_debt and age <= 30
            ),
            -2,
        )
        choices.student_loan = st.number_input(
            f"Student debt at the start ({choices.country_data.currency}, both of us)",
            0.0,
            1e7,
            float(choices.student_debt_typical),
            1000.0,
            key=follow(choices.place_key("student_debt"), float(choices.student_debt_typical)),
            help=(
                "Default: the typical borrower's debt for each partner's "
                "degree - "
                + "; ".join(
                    f"{DEGREE_SHORT.get(k, k)}: {debt.value:,.0f} ({debt.source}, {debt.year})"
                    for k, debt in typical_debt.items()
                )
                + ". Not everyone "
                "borrows: set 0 if you have none."
            )
            if typical_debt
            else "No national figure: tuition is low and loans small or absent.",
        )
        left, right = st.columns(2)
        choices.student_loan_rate_default = float(choices.defaults["student_loan_rate"]["value"])
        choices.student_loan_rate = left.number_input(
            "Interest %/yr",
            0.0,
            20.0,
            choices.student_loan_rate_default,
            0.05,
            key=choices.place_key("student_loan_rate"),
            disabled=choices.student_loan == 0,
            help=choices.defaults["student_loan_rate"]["source"]
            + (
                f" ({choices.defaults['student_loan_rate']['note']})"
                if choices.defaults["student_loan_rate"].get("note")
                else ""
            ),
        )
        choices.student_loan_years = right.number_input(
            "Repaid over (years)",
            1,
            30,
            10,
            key=choices.place_key("student_loan_years"),
            disabled=choices.student_loan == 0 or choices.iso3 == "GBR",
            help="Fixed monthly payments (US standard plan: 10 years; "
            "income-driven plans run 20-25). UK: 9% of pay above "
            "GBP 25,000 instead, written off after 40 years.",
        )


def _other_costs(choices: SimpleNamespace) -> None:
    """Church tax, private health insurance, how spending follows income."""
    with st.sidebar.expander("🧾 Other costs & options"):
        choices.church_tax = st.checkbox(
            "Church members (Germany: +8-9% of income tax)",
            False,
            disabled=choices.iso3 != "DEU",
            key=global_key("church_tax"),
        )
        choices.private_health = st.checkbox(
            "Private health insurance (Ireland)",
            False,
            disabled=choices.iso3 != "IRL",
            key=global_key("private_health"),
        )
        choices.consumption = st.radio(
            "How day-to-day spending is decided",
            [LIFE_CYCLE, TYPICAL_BUDGET],
            key=global_key("spending_decided"),
            help="Planned over a lifetime: each year the household spends what is best "
            "for it given its income, savings, what it expects to earn and pay later, "
            "interest rates and the risk of losing income (a life-cycle consumption "
            "plan; the same patience everywhere, estimated on historical backtests "
            "in the US, Italy and the euro area). Saving then differs between countries "
            "because their pay, prices, pensions and rates differ - it is not tuned per "
            "country. "
            "Typical budget: spend what a typical household with this income spends "
            "(budget surveys), cutting only when money runs short.",
        )
        budget = choices.consumption == TYPICAL_BUDGET
        choices.patience = st.slider(
            "Patience (weight on next year vs this year)",
            0.90,
            1.0,
            float(PATIENCE),
            0.005,
            format="%.3f",
            disabled=budget,
            key=global_key("patience"),
            help="How much a year of spending later counts against one now, in the "
            "lifetime plan. The default is the value at which real households, started "
            "from past wealth surveys, end up with the wealth their generation really "
            "had. Higher: save more.",
        )
        choices.spending_elasticity = st.slider(
            "How much spending follows income (below a typical couple's)",
            0.0,
            1.5,
            1.0,
            0.05,
            help="Living costs = survey couple's budget x (your income after housing"
            " / theirs, both growing with average wages)^this. 0 = always "
            "the survey average; 1 = proportional. The defaults (1.0 below a "
            "typical couple's income, 0.4 above it) fit best what couples "
            "actually accumulated in both backtests (US: SCF households, "
            "including the spread within each generation; euro area: HFCS "
            "tables).",
            key=global_key("spending_elasticity"),
            disabled=not budget,
        )
        choices.spending_elasticity_high = st.slider(
            "... and above a typical couple's income",
            0.0,
            1.5,
            0.4,
            0.05,
            help="Richer households save a larger share of each extra dollar "
            "(Dynan, Skinner & Zeldes 2004): with one elasticity for all "
            "incomes, the top third of earners in the backtest ended up "
            "with too little.",
            key=global_key("spending_elasticity_high"),
            disabled=not budget,
        )
        choices.survey_correction_default = 1.0
        choices.survey_correction = st.slider(
            "Add back spending that surveys miss",
            0.0,
            1.0,
            choices.survey_correction_default,
            0.05,
            key=choices.place_key("survey_correction"),
            disabled=not budget,
            help="Household budget surveys record less than national accounts "
            "(e.g. food ~65-80%, clothes, alcohol and eating out about half; "
            "Eurostat budget surveys vs national accounts, US Consumer "
            "Expenditure Survey vs BEA consumption). 1 = scale each category up "
            "to the national-accounts level; 0 = raw survey. Part of the gap is "
            "the very rich, non-profits and the informal economy, but the "
            "default adds back all of it. Only when spending follows a typical "
            "budget.",
        )


def _later_life(choices: SimpleNamespace) -> None:
    """Family gifts, inheritance, university, pay penalty, care, retirement."""
    with st.sidebar.expander("👪 Family help & later life"):
        left, right = st.columns(2)
        choices.family_gift = left.number_input(
            f"Gift from family ({choices.country_data.currency}, today's money)",
            0.0,
            1e9,
            0.0,
            5000.0,
            key=choices.place_key("family_gift"),
            help="E.g. help with a deposit. Arrives at the age on the right "
            "(default: the planned buying age). Common in Southern and "
            "Eastern Europe, where many young people buy with family help.",
        )
        choices.family_gift_age = right.number_input(
            "Gift at P1 age (0 = buying age)", 0, 100, 0, key=choices.place_key("gift_age")
        )
        choices.inheritance = left.number_input(
            f"Inheritance ({choices.country_data.currency}, after tax)",
            0.0,
            1e9,
            0.0,
            10000.0,
            key=choices.place_key("inheritance"),
        )
        life_expectancy = (
            choices.country_data.le65.get(
                (
                    "female",
                    max(
                        (y for sex_, y in choices.country_data.le65 if sex_ == "female"), default=0
                    ),
                )
            )
            if choices.country_data.le65
            else None
        )
        choices.inheritance_default = int(round(life_expectancy)) - 30 if life_expectancy else 55
        choices.inheritance_age = right.number_input(
            "Inheritance at P1 age",
            18,
            100,
            max(choices.inheritance_default, int(choices.age1)),
            key=choices.place_key("inheritance_age"),
            help="Default: when parents ~30 years older "
            "reach today's life expectancy at 65 (women).",
        )
        university_cost = choices.country_data.university_cost
        choices.university_share = st.slider(
            "Parents pay this share of children's university",
            0,
            100,
            0,
            10,
            help=(
                f"{source_label(university_cost)}. "
                if university_cost is not None
                else "No OECD data. "
            )
            + "Paid per child for the years below from age 18; living costs while "
            "at home are already counted (children live at home until the leaving "
            "age).",
            key=global_key("university_share"),
        )
        choices.university_years = st.number_input(
            "University years per child", 1, 8, 4, key=global_key("university_years")
        )
        choices.child_wage_penalty = st.slider(
            "Main parent's lasting pay penalty after children (%)",
            0,
            20,
            0,
            help="Hourly pay that never catches up (missed promotions, more family-"
            "friendly jobs) on top of the hours and employment effect above. In "
            "Denmark the long-run earnings gap after children is ~20%, about a "
            "third each from participation, hours and wage rates (Kleven, "
            "Landais & Søgaard 2019) - i.e. ~7%.",
            key=global_key("child_pay_penalty"),
        )
        left, right = st.columns(2)
        choices.care_years = left.number_input(
            "Years of paid long-term care",
            0,
            15,
            0,
            help="For one partner, at the end of the plan.",
            key=global_key("care_years"),
        )
        choices.care_cost_default = (
            74_400 * choices.country_data.lcu_per_usd.value if choices.iso3 == "USA" else 0.0
        )
        choices.care_cost = right.number_input(
            f"Care cost per year ({choices.country_data.currency})",
            0.0,
            1e7,
            float(choices.care_cost_default),
            1000.0,
            key=choices.place_key("care_cost"),
            disabled=choices.care_years == 0,
            help="US default: CareScout 2025 median assisted living ($74,400; "
            "private nursing-home room $129,575). Elsewhere public "
            "long-term care covers most of the cost: enter the local "
            "out-of-pocket amount.",
        )
        choices.spend_down = (
            st.radio(
                "In retirement we spend",
                ["Pension + savings", "Only the pension"],
                horizontal=True,
                help="Pension + savings: spending = pension + savings / years "
                "left, as US minimum distributions (which most retirees' "
                "withdrawals track). Only the pension: savings are left "
                "untouched (to heirs, or for care) unless the pension can't "
                "cover basic costs.",
                key=global_key("retirement_spending"),
            )
            == "Pension + savings"
        )


def _returns(choices: SimpleNamespace) -> None:
    """Savings mix, returns, inflation, outlooks and how results are shown."""
    with st.sidebar.expander("📈 Returns, growth & display"):
        left, right = st.columns(2)
        rates = choices.country_data.rates or {}
        deposit_share_households, equity_share_households = (
            choices.defaults["deposit_share"]["value"],
            choices.defaults["equity_share"]["value"],
        )
        choices.savings_mix = st.radio(
            "How we hold our savings",
            ["Like typical households", "Invest everything", "Custom"],
            help="Above the emergency fund. Typical: the split households in "
            f"{choices.country_data.name} actually hold - {deposit_share_households:.0f}% in bank "
            "deposits; of the "
            f"rest {equity_share_households:.0f}% in shares and funds (OECD financial balance "
            "sheets; national totals lean toward wealthier households, so a "
            "typical family holds even more in the bank). Invest everything: no "
            "deposits beyond the emergency fund.",
            key=global_key("savings_mix"),
        )
        lower_left, lower_right = st.columns(2)
        typical = choices.savings_mix.startswith("Like")
        deposit_default = int(round(deposit_share_households)) if typical else 0
        equity_default = int(round(equity_share_households)) if typical else 60
        choices.deposit_share = lower_left.slider(
            "% kept in bank deposits",
            0,
            100,
            deposit_default,
            5,
            disabled=choices.savings_mix != "Custom",
            key=follow(choices.place_key("deposit_pct"), deposit_default),
        )
        choices.equity_share = (
            lower_right.slider(
                "% of investments in shares",
                0,
                100,
                equity_default,
                5,
                disabled=choices.savings_mix == "Like typical households",
                key=follow(choices.place_key("equity_pct"), equity_default),
                help="The rest in bonds. Default return = today's 10-year government yield (the "
                "market's price for the next decade) + this share x a 3.5% equity premium - "
                "0.2% fees. 3.5% lies between the world equity premium over bonds since 1900 "
                "(~3%, Dimson-Marsh-Staunton) and current implied estimates (~4%).",
            )
            / 100
        )
        yield_10_year = rates.get("y10")
        choices.return_default = (
            round(yield_10_year + choices.equity_share * 3.5 - 0.2, 2)
            if yield_10_year is not None
            else 5.0
        )
        choices.return_nominal = left.number_input(
            "Investments %/yr (nominal, after fees, before tax)",
            -5.0,
            15.0,
            choices.return_default,
            0.25,
            key=follow(choices.place_key("investment_return"), choices.return_default),
            help=(
                f"10-year yield {yield_10_year:.2f}% ({rates.get('y10_source')}, "
                f"{rates.get('y10_period')}). "
                if yield_10_year is not None
                else "No yield data: 5%. "
            )
            + f"Tax drag for {choices.country_data.name}: "
            f"{(choices.country_data.household_rules or {}).get('invest_tax_drag', 0):g} pp/yr "
            "(main tax-"
            "advantaged route).",
        )
        choices.cash_return_default = round(float(choices.defaults["cash_return"]["value"]), 2)
        choices.cash_return = right.number_input(
            "Emergency fund %/yr",
            0.0,
            10.0,
            choices.cash_return_default,
            0.05,
            key=choices.place_key("cash_return"),
            help=choices.defaults["cash_return"]["source"],
        )
        choices.deposit_return_default = round(
            float(choices.defaults["deposit_return"]["value"]), 2
        )
        choices.deposit_return = right.number_input(
            "Bank deposits %/yr",
            0.0,
            10.0,
            choices.deposit_return_default,
            0.05,
            key=choices.place_key("deposit_return"),
            disabled=choices.savings_mix == "Invest everything",
            help=choices.defaults["deposit_return"]["source"],
        )
        choices.inflation_default = round(float(choices.defaults["inflation"]["value"]), 2)
        inflation_next_5_years = choices.defaults.get("inflation_next_5y")
        choices.inflation = left.number_input(
            "Inflation %/yr" + (" (after 5 years)" if inflation_next_5_years else ""),
            -2.0,
            15.0,
            choices.inflation_default,
            0.1,
            key=choices.place_key("inflation"),
            help=choices.defaults["inflation"]["source"]
            + (
                f". Next 5 years: {inflation_next_5_years['value']:.2f}% "
                f"({inflation_next_5_years['source']})."
                " Changing this sets one rate for all years."
                if inflation_next_5_years
                else ""
            ),
        )
        price_trends = choices.country_data.price_trends or {}
        choices.costs_outlook = st.radio(
            "Costs ahead",
            ["Each cost's recent trend", "All rise with prices"],
            horizontal=True,
            disabled=not price_trends,
            help="Recent trend: each budget line's price trend relative to all "
            "prices over the last 10 years continues for the next 10 "
            "(HICP by category in Europe, CPI components in the US), "
            "then moves with prices and incomes like the rest. Costs that "
            "already rise with wages (childcare, health premiums, cars) "
            "only take the part beyond wage growth."
            + (
                " Here: "
                + ", ".join(
                    f"{k.replace('_', ' ')} {trend[0]:+.1f}%/yr"
                    for k, trend in sorted(price_trends.items(), key=lambda item: -item[1][0])[:6]
                )
                + "."
                if price_trends
                else ""
            ),
            key=global_key("costs_outlook"),
        )
        wage_trend = choices.country_data.wage_trend
        choices.wage_outlook = st.radio(
            "Wage growth outlook",
            ["Official projection", "Recent 20-year trend"],
            index=1 if wage_trend is not None else 0,
            horizontal=True,
            disabled=wage_trend is None,
            help="Official projection: long-run productivity growth assumed by the EC "
            "Ageing Report / OBR / CBO / PBO (expert forecasts that include "
            "convergence of poorer countries). Trend: the last ~20 years of "
            "real average-wage growth continue"
            + (
                f" ({wage_trend.value:.2f}%/yr, {wage_trend.year})."
                if wage_trend is not None
                else "."
            ),
            key=choices.place_key("wage_outlook"),
        )
        wage_growth_source = (
            wage_trend
            if (choices.wage_outlook != "Official projection" and wage_trend is not None)
            else choices.country_data.past_real_wage_growth
        )
        choices.real_wage_growth_default = (
            float(wage_growth_source.value)
            if wage_growth_source.value == wage_growth_source.value
            else 0.5
        )
        choices.real_wage_growth = right.number_input(
            "Real wage growth %/yr (economy-wide)",
            -3.0,
            5.0,
            round(choices.real_wage_growth_default, 2),
            0.05,
            key=follow(
                choices.place_key("real_wage_growth"), round(choices.real_wage_growth_default, 2)
            ),
            help=source_label(wage_growth_source, "{:.2f}"),
        )
        choices.real_terms = st.toggle(
            "Show in today's money (real)", True, key=global_key("real_terms")
        )
        choices.deflator = st.radio(
            "Today's money means",
            ["cpi", "own"],
            horizontal=True,
            key=choices.place_key("deflator"),
            format_func={"cpi": "Consumer prices (CPI)", "own": "What our own spending costs"}.get,
            disabled=not choices.real_terms,
            help="CPI: the national basket. Own: your household's own basket "
            "year by year - your rent at market trends, your mortgage (fixed "
            "payments do not rise), and each budget line at its own price "
            "trend - like the UK's Household Costs Indices.",
        )
        choices.currency = st.radio(
            "Currency",
            ["local", "USD", "intl$"],
            horizontal=True,
            format_func={
                "local": f"Local ({choices.country_data.currency})",
                "USD": "USD",
                "intl$": "Intl $ (PPP)",
            }.get,
            key=global_key("currency"),
        )


def _us_abroad(choices: SimpleNamespace) -> None:
    """US citizens abroad."""
    with st.sidebar.expander("🇺🇸 US citizens abroad"):
        choices.us_citizens = st.checkbox(
            "We are US citizens (citizenship-based taxation)", True, key=global_key("us_citizens")
        )
        choices.us_employer = st.checkbox(
            "Employed by a US employer / self-employed",
            False,
            help="Adds US FICA where there is no totalization agreement.",
            key=global_key("us_employer"),
        )
        st.caption(
            (
                "✅ US totalization agreement in force — pay social security in one country only."
                if choices.country_data.totalization
                else "⚠️ No US totalization agreement."
            )
            + " FEIE vs FTC is chosen each year (whichever is cheaper); electing and "
            "revoking FEIE has a 5-year lock-in in reality. Also: FBAR above $10k, "
            "FATCA Form 8938, and PFIC rules for non-US funds (not modelled)."
        )
