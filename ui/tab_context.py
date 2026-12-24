"""Context: how the places compare beyond the plan - jobs, pay by degree, prices, safety
and more."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from econsim.model import TERTIARY, age_band
from ui.charts import PALETTE, base_layout
from ui.common import DEGREE_SHORT


def render(choices) -> None:
    places_iso3 = list(
        dict.fromkeys([choices.iso3] + [choices.places[n][0] for n in choices.compare_names])
    )
    who = [
        (int(choices.age1), choices.degree1 or "all"),
        (int(choices.age2), choices.degree2 or "all"),
    ]
    st.subheader("Job market for your age and degree")
    st.caption(
        "**Functional unemployment** counts everyone who wants a job and can't get "
        "one: the unemployed + part-timers who want full-time hours + people who want "
        "work but have stopped looking (Eurostat 'labour-market slack', the "
        "international version of the US U-6). **Headline** is the official ILO rate. "
        "**Underemployed** counts people with a job that falls short of what they "
        "want or can do: working fewer hours than they want, or (graduates) in a job "
        "that does not need their degree, as a share of the employed. "
        "Rates are for people of the partner's age band and highest degree (e.g. a "
        "bachelor's at 23 = 20-24-year-old graduates, i.e. recent graduates). "
        "Same definitions in every country; the US is computed from Census/BLS CPS "
        "microdata, Europe from Eurostat's labour-force survey, Canada and the UK "
        "from OECD + StatCan."
    )

    for column, (i, (age, degree)) in zip(st.columns(2), enumerate(who)):
        _partner_job_market(column, i, age, degree, choices.country_data)
    age1, degree1 = who[0]
    left, right = st.columns(2)
    _labour_chart(
        choices,
        places_iso3,
        "functional",
        f"Functional unemployment — ages {age_band(age1)}, "
        f"{DEGREE_SHORT[degree1].lower()} (dotted: headline)",
        age1,
        degree1,
        "unemployment",
        left,
    )
    _labour_chart(
        choices,
        places_iso3,
        "underemployment",
        f"Underemployed — ages {age_band(age1)}, {DEGREE_SHORT[degree1].lower()} (dotted: too few "
        "hours)",
        age1,
        degree1,
        "time_underemployment",
        right,
        dashed_name="too few hours",
    )
    if degree1 in TERTIARY:
        lower_left, _ = st.columns(2)
        _labour_chart(
            choices,
            places_iso3,
            "overqualification",
            f"Graduates in non-graduate jobs — ages {age_band(age1)}",
            age1,
            degree1,
            None,
            lower_left,
        )
    with st.expander("Why youth unemployment looks so different across countries"):
        st.markdown(
            "All countries use the same ILO definition (no work, looked in the last 4 weeks, "
            "can start within 2 weeks), but who is in the 15-24 labour force differs:\n\n"
            "* **Students.** A full-time student looking for a part-time or summer job counts "
            "as unemployed. In Sweden about 60% of unemployed 15-24-year-olds are full-time "
            "students (SCB: 102,000 of 170,000 in 2025); in the US about 30% (CPS 2026).\n"
            "* **Rate vs share of all young people.** The rate divides by the youth labour "
            "force, not all young people. As a share of ALL 15-24-year-olds, ~14% of Swedes "
            "and ~5% of Americans are unemployed (2.7x); counting only those who are not "
            "students, ~5.5% vs ~3.4% (1.6x). Sweden's youth market is weaker, but far less "
            "than 24% vs 9% suggests.\n"
            "* **Apprenticeships.** In Germany, Austria and Switzerland apprentices are "
            "employed, which lowers youth rates.\n\n"
            "That is why this section uses ages 20-24 / 25-29 / 30-34 and the partner's "
            "degree: it compares people like you rather than all teenagers."
        )
    _jobs_and_seekers(choices, places_iso3, age1, degree1)

    _real_wages(choices, places_iso3)
    left, right = st.columns(2)
    for k, (indicator, title, ytitle) in enumerate(
        [
            ("unemployment_rate", "Unemployment rate", "% of labour force"),
            ("job_vacancy_rate", "Job vacancy rate", "%"),
            ("saving_rate_net", "Household net saving rate", "% of disposable income"),
            ("world_uncertainty_index", "World Uncertainty Index", "index"),
            ("inflation_cpi", "Inflation (CPI)", "% per year"),
            ("political_stability", "Political stability (WGI)", "-2.5 … 2.5"),
        ]
    ):
        _context_chart(choices, places_iso3, indicator, title, ytitle, (left, right)[k % 2])
    _government_debt(choices, places_iso3)
    _wellbeing(choices, places_iso3)


WELLBEING_CHARTS = (  # (indicator, title, axis, what it measures)
    (
        "life_evaluation",
        "Happiness: life evaluation",
        "0-10",
        "How people rate their life on a ladder from 0 (worst possible) to 10 (best), "
        "Gallup World Poll as in the World Happiness Report: comparable across countries.",
    ),
    (
        "poverty_cost_of_living",
        "Poverty at the cost of living",
        "% of people",
        "Each country's own measure of who cannot meet its cost of living, so levels are "
        "not comparable across countries. US: the Supplemental Poverty Measure (a line "
        "set from the cost of food, clothing, shelter and utilities, adjusted for local "
        "rents; income after taxes, benefits, medical and childcare costs). Canada: the "
        "Market Basket Measure. UK: absolute low income after housing costs (from 2021/22, "
        "when the series was rebased). Europe: people who cannot afford at least 5 of 13 "
        "necessities, such as bills on time, heating or an unexpected expense.",
    ),
    (
        "depression",
        "Depression",
        "% of people",
        "National surveys, comparable over time within a country but not across them. "
        "Europe: current depressive symptoms, ages 15+ (EHIS, 2014 and 2019). US: adults "
        "ever told they have a form of depression (BRFSS), a broader question.",
    ),
    (
        "addiction_deaths",
        "Addiction: deaths from alcohol and drugs",
        "per 100,000",
        "Age-standardised. Europe: deaths from alcohol and drug use disorders (ICD-10 "
        "F10-F19). US: drug overdose deaths, the way US drug deaths are recorded; it leaves "
        "out alcohol, so it is not the same measure. No country publishes how many people "
        "are addicted each year on a common definition.",
    ),
    (
        "suicide_rate",
        "Suicide rate",
        "per 100,000",
        "Age-standardised, both sexes (WHO): the most comparable yearly measure of mental "
        "health across countries.",
    ),
)


def _wellbeing(choices, places_iso3) -> None:
    """Wellbeing over time: happiness, poverty, depression, addiction and suicide."""
    st.subheader("Wellbeing")
    left, right = st.columns(2)
    for k, (indicator, title, axis, explanation) in enumerate(WELLBEING_CHARTS):
        column = (left, right)[k % 2]
        _context_chart(choices, places_iso3, indicator, title, axis, column)
        column.caption(explanation)


def _percent(value):
    return "—" if value is None else f"{value.value:.1f}%" + (" ⚠️" if value.estimated else "")


def _labour_help(value, what):
    if value is None:
        return f"No comparable {what} data for this group."
    return (
        f"{value.source}, {value.year}"
        + (" — ESTIMATE" if value.estimated else "")
        + (f". {value.note}" if value.note else "")
    )


def _partner_job_market(column, i: int, age: int, degree: str, country_data) -> None:
    """One partner's unemployment, underemployment and over-qualification now."""
    band = age_band(age)
    labour = country_data.labour or {}
    functional = labour.get(("functional", band, degree))
    unemployment = labour.get(("unemployment", band, degree))
    time_underemployed = labour.get(("time_underemployment", band, degree))
    underemployed = labour.get(("underemployment", band, degree))
    overqualified = labour.get(("overqualification", band, degree)) if degree in TERTIARY else None
    column.markdown(
        f"**Partner {i + 1}** — ages {band}, {DEGREE_SHORT[degree].lower()}"
        + (f" · {unemployment.year}" if unemployment is not None else "")
    )
    first, second = column.columns(2)
    first.metric(
        "Functional unemployment", _percent(functional), help=_labour_help(functional, "slack")
    )
    second.metric(
        "Headline unemployment",
        _percent(unemployment),
        help=_labour_help(unemployment, "unemployment"),
    )
    third, fourth, fifth = column.columns(3)
    third.metric(
        "Underemployed",
        _percent(underemployed),
        help=_labour_help(underemployed, "underemployment")
        + " Employed people working fewer hours than they want"
        + (", or in a job that does not need their degree" if degree in TERTIARY else "")
        + "; % of the employed.",
    )
    fourth.metric(
        "Too few hours",
        _percent(time_underemployed),
        help=_labour_help(time_underemployed, "hours")
        + " Part-timers who want and can work more hours; % of the employed.",
    )
    fifth.metric(
        "Non-graduate job",
        _percent(overqualified) if degree in TERTIARY else "n/a",
        help=(
            _labour_help(overqualified, "over-qualification")
            + " Over-qualification: employed graduates in jobs that do not "
            "usually need a degree (clerical, sales, service, trades, "
            "operators). US: outside management/business/financial/"
            "professional occupations (approximation of the EU's ISCO 4-9)."
        )
        if degree in TERTIARY
        else "Applies to degree holders.",
    )


def _labour_chart(
    choices,
    places_iso3,
    indicator,
    title,
    age,
    degree,
    dashed=None,
    column=None,
    dashed_name="headline",
    any_degree_fallback=False,
):
    """One labour-market indicator over time, for each place (dashed: a second indicator,
    dotted). any_degree_fallback: a place with no figures for this degree shows all
    degrees together, marked in its name."""
    store, names = choices.store, choices.names
    band, figure, sources = age_band(age), go.Figure(), set()
    for i, iso3 in enumerate(places_iso3):
        for indicator_now, dash in [(indicator, None)] + ([(dashed, "dot")] if dashed else []):
            history = store.labour_history(iso3, indicator_now, band, degree)
            label = ""
            if history.empty and any_degree_fallback and degree != "all":
                history = store.labour_history(iso3, indicator_now, band, "all")
                label = " (all degrees)"
            if history.empty:
                continue
            sources.add(str(history["source"].iloc[-1]))
            name = names[iso3] + label + ("" if dash is None else f" ({dashed_name})")
            figure.add_scatter(
                x=history["year"],
                y=history["value"],
                name=name,
                mode="lines+markers",
                line=dict(color=PALETTE[i], width=2, dash=dash),
                marker=dict(size=5),
                showlegend=dash is None or i == 0,
                hovertemplate=name + ": %{y:.1f}%<extra></extra>",
            )
    layout = base_layout(figure, title, "%")
    layout.update_layout(height=340, xaxis_title=None)
    (column or st).plotly_chart(layout, width="stretch")
    (column or st).caption(
        ("Sources: " + "; ".join(sorted(sources)))
        if sources
        else "No data for this age band and degree."
    )


def _context_chart(choices, places_iso3, indicator, title, ytitle, column=None):
    """One context series over time, for each place."""
    store, names = choices.store, choices.names
    figure = go.Figure()
    sources = set()
    for i, iso3 in enumerate(places_iso3):
        series = store.context(iso3, indicator)
        series = series[series["year"] >= 2005]
        if series.empty:
            continue
        sources |= set(series["source"].astype(str))
        figure.add_scatter(
            x=series["year"],
            y=series["value"],
            name=names[iso3],
            mode="lines+markers",
            line=dict(color=PALETTE[i], width=2),
            marker=dict(size=5),
            hovertemplate=names[iso3] + ": %{y:.1f}<extra></extra>",
        )
    layout = base_layout(figure, title, ytitle)
    layout.update_layout(height=320, xaxis_title=None)
    (column or st).plotly_chart(layout, width="stretch")
    (column or st).caption("Source: " + ", ".join(sorted(sources)) if sources else "No data.")


def _real_wages(choices, places_iso3) -> None:
    """Real average wages, indexed: deflated by the cost of living (solid) and by the CPI
    (dotted), both from the first year the cost-of-living index covers."""
    store, names = choices.store, choices.names
    wages = store.real_wage_history
    figure = go.Figure()
    sources = set()
    has_cost_of_living = "index_cost_of_living_first_year_100" in wages
    for i, iso3 in enumerate(places_iso3):
        rows = wages[
            (wages["iso3"] == iso3)
            & (wages["measure"] == "avg_wage")
            & (wages["source"] == "OECD average wages")
        ]
        if rows.empty:
            rows = wages[(wages["iso3"] == iso3) & (wages["measure"] == "avg_wage")]
        if rows.empty:
            continue
        rows = rows[rows["unit_nominal"] == rows["unit_nominal"].iloc[0]].sort_values("year")
        sources.add(str(rows["source"].iloc[0]))
        lines = [("real_local", "CPI", "dot")]
        if has_cost_of_living and rows["real_local_cost_of_living"].notna().any():
            rows = rows[rows["real_local_cost_of_living"].notna()]
            lines.insert(0, ("real_local_cost_of_living", "cost of living", None))
        for column, deflator, dash in lines:
            # rebased to the first year shown, so both lines start at 100 together
            index = rows[column] / rows[column].iloc[0] * 100
            name = f"{names[iso3]} ({deflator})"
            figure.add_scatter(
                x=rows["year"],
                y=index,
                name=name,
                mode="lines",
                line=dict(color=PALETTE[i], width=2, dash=dash),
                hovertemplate=name + ": %{y:.0f}<extra></extra>",
            )
    layout = base_layout(
        figure,
        "Real average wage (first year = 100): cost of living (solid) vs CPI (dotted)",
        "index",
    )
    layout.update_layout(height=380, xaxis_title="Year")
    st.plotly_chart(layout, width="stretch")
    st.caption(
        "MEAN wages per full-time equivalent. **Solid: deflated by the cost of living.** "
        "The costs people have little control over are counted at what households "
        "actually spend on them: rent and owners' housing, water and energy per household "
        "(Eurostat / US Census household counts; per person where they are not published), "
        "health care and insurance per person (national accounts; US health care from the BLS "
        "Consumer Expenditure Survey, because US national accounts count what Medicare and "
        "insurers pay). That includes being pushed up the quality ladder when cheaper homes "
        "disappear, which the CPI leaves out. Everything people can cut back on (food, "
        "clothing, transport, leisure, ...) keeps its price index. **Dotted: deflated by "
        "the CPI**, which prices the same basket at constant quality. Caveat: housing "
        "spending per household also rises when people choose bigger homes, so the solid line "
        "overstates the squeeze by however much of that was a choice. Years after the "
        "national accounts end move with the CPI. Wages: " + ", ".join(sorted(sources))
    )


GOVERNMENT_DEBT_CHARTS = (  # (indicator, dotted indicator, title, axis, what it measures)
    (
        "net_debt",
        "gross_debt",
        "Government debt (dotted: gross)",
        "% of GDP",
        "Debt relative to the economy that has to carry it. Net debt subtracts what the "
        "government owns in financial assets (Norway's oil fund makes its net debt "
        "negative). The ratio alone says little: Japan has carried over 200% for years, "
        "while countries have hit crises below 100%. What makes debt a problem is what it "
        "costs to carry and whether it keeps outgrowing the economy (the next two charts).",
    ),
    (
        "interest_share_of_revenue",
        None,
        "Interest as a share of government revenue",
        "% of revenue",
        "Net interest paid (interest paid less interest received) as a share of everything "
        "the government collects: how much of each tax dollar goes to carrying the debt "
        "before any services. Rating agencies watch this ratio; it rises when old cheap "
        "debt is refinanced at higher rates, even if the debt ratio stands still.",
    ),
    (
        "fiscal_gap",
        None,
        "Fiscal gap: budget change needed to stop debt outgrowing the economy",
        "% of GDP",
        "The deficit, less the deficit at which debt would grow only as fast as the "
        "economy (debt x nominal GDP growth, averaged over the 5 years around it, IMF "
        "projections included). Above zero, debt is on "
        "course to keep rising relative to GDP unless taxes rise or spending falls by that "
        "much of GDP every year; below zero, it is falling. This is the main reason "
        "economists worry about the US: a large deficit in good times, with interest rates "
        "no longer below growth.",
    ),
)


def _government_debt(choices, places_iso3) -> None:
    """Government debt: its size, what it costs to carry and where it is heading."""
    st.subheader("Government debt")
    st.caption(
        "General government (all levels), IMF definitions, the same in every country. "
        "Dashed: IMF projections (Fiscal Monitor / World Economic Outlook), which assume "
        "today's policies."
    )
    left, right = st.columns(2)
    for k, (indicator, dotted, title, axis, explanation) in enumerate(GOVERNMENT_DEBT_CHARTS):
        column = (left, right)[k % 2]
        _projected_chart(choices, places_iso3, indicator, title, axis, column, dotted)
        column.caption(explanation)


def _projected_chart(choices, places_iso3, indicator, title, ytitle, column, dotted=None):
    """A context series over time for each place: outturns solid, projections (rows flagged
    estimated) dashed; an optional second indicator dotted."""
    store, names = choices.store, choices.names
    figure, sources = go.Figure(), set()
    for i, iso3 in enumerate(places_iso3):
        for indicator_now, is_dotted in [(indicator, False)] + (
            [(dotted, True)] if dotted else []
        ):
            series = store.context(iso3, indicator_now)
            series = series[series["year"] >= 2005]
            if series.empty:
                continue
            sources |= set(series["source"].astype(str))
            projected = series["estimated"].astype(bool)
            outturn = series[~projected]
            # the projection starts at the last outturn, so the line joins up
            projection = series[projected | (series["year"] == outturn["year"].max())]
            suffix = " (gross)" if is_dotted else ""
            for part, dash, show in (
                (outturn, "dot" if is_dotted else None, True),
                (projection, "dot" if is_dotted else "dash", outturn.empty),
            ):
                if part.empty:
                    continue
                name = names[iso3] + suffix
                figure.add_scatter(
                    x=part["year"],
                    y=part["value"],
                    name=name,
                    legendgroup=iso3 + suffix,
                    showlegend=show and not is_dotted,
                    mode="lines",
                    line=dict(color=PALETTE[i], width=1.5 if is_dotted else 2, dash=dash),
                    opacity=0.75 if dash == "dash" else 1.0,
                    hovertemplate=name + ": %{y:.1f}<extra></extra>",
                )
    layout = base_layout(figure, title, ytitle)
    layout.update_layout(height=340, xaxis_title=None)
    column.plotly_chart(layout, width="stretch")
    column.caption("Source: " + ", ".join(sorted(sources)) if sources else "No data.")


def _jobs_and_seekers(choices, places_iso3, age: int, degree: str) -> None:
    """Open jobs against job seekers, all jobs against everyone who wants one, and the odds
    that someone at the partner's stage who is looking finds work."""
    st.markdown("**Jobs and the people who want them**")
    left, right = st.columns(2)
    _context_chart(
        choices,
        places_iso3,
        "open_jobs_per_unemployed",
        "Open jobs per unemployed person",
        "openings per person looking",
        left,
    )
    left.caption(
        "Jobs employers are trying to fill now, divided by the people looking for work: "
        "above 1, more openings than people looking. Openings: BLS JOLTS, Eurostat, "
        "StatCan, ONS; some European countries count only firms with 10+ employees, which "
        "lowers their ratio. No statistical office counts openings by career level, so "
        "this is for the whole economy; the hiring chart below is by career stage."
    )
    _context_chart(
        choices,
        places_iso3,
        "jobs_per_100_wanting_work",
        "All jobs (filled + open) per 100 people who want one",
        "jobs per 100 people",
        right,
    )
    right.caption(
        "Filled jobs plus openings, per 100 people who have a job or want one (the "
        "employed + the unemployed + people who want work and could start but are not "
        "searching). Below 100, there would not be enough jobs to go round even if every "
        "opening were filled (in practice openings and seekers rarely match up). A person "
        "with two jobs counts once. UK: only discouraged workers count among those not "
        "searching, a narrower group."
    )
    lower_left, _ = st.columns(2)
    _labour_chart(
        choices,
        places_iso3,
        "job_finding",
        f"Hired within 3 months: unemployed people, ages {age_band(age)}, "
        f"{DEGREE_SHORT[degree].lower()}",
        age,
        degree,
        None,
        lower_left,
        any_degree_fallback=True,
    )
    lower_left.caption(
        "Share of unemployed people who are in work three months later: how hard it is to "
        "get hired at this stage. US: the same people three months apart in the CPS, by age "
        "and degree. Europe: Eurostat labour-market transitions, by age only (20-24 uses "
        "15-24; older bands use 25-54). Canada and the UK publish no comparable figure."
    )
