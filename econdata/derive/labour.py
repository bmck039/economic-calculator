"""Derived job-market table by age and degree."""

from __future__ import annotations

import pandas as pd

from econdata.config import COUNTRIES
from econdata.derive.context import DeriveContext
from econdata.sources.labour import PERCENT_EXTENDED_LABOUR_FORCE

# ---------- Job market by age and education ----------------------------------------
LABOUR_BANDS = ["20-24", "25-29", "30-34", "25-64"]


LABOUR_EDUCATION = [
    "all",
    "below_upper_secondary",
    "upper_secondary",
    "short_tertiary",
    "bachelor",
    "master_plus",
]


TERTIARY_LEVELS = {"short_tertiary", "bachelor", "master_plus"}


LABOUR_SERIES = {
    "lfsa_urgaed",
    "lfsi_sla_a",
    "lfsa_sup_edu",
    "lfsa_eoqgan",
    "DF_LSO_NEAC_UNEMP",
    "DF_INVPT_I",
    "14-10-0077-01",
    "CPS basic monthly",
    "DF_IALFS_UNE_M",
    "DF_LSO_NEAC_EMP",
    "DF_LSO_NEAC_DISTR_EA",
    "DF_LSO_EARN_REL_UPPER",
    "ONS LF8B",
}


# Functional unemployment = unemployed + part-timers who want and can work more hours +
# people who want a job and could start but are not searching (U-6-like). People who are
# searching but cannot start (Eurostat SEEK_NAVL: mostly students) are left out, as in U-6.
SLACK_EXTRA = ["uemp_pt", "nseek_avl"]


class _LabourLookup:
    """(iso3, series, statistic, age, education, unit) -> {year: value} lookups."""

    def __init__(self, long: pd.DataFrame):
        rows = long[long["series"].isin(LABOUR_SERIES)].dropna(subset=["year", "value"])
        self.values_by_key: dict[tuple, dict[str, dict[int, float]]] = {}
        self.meta: dict[tuple, tuple[bool, str]] = {}
        text_or = lambda x, default="all": (
            default if pd.isna(x) or str(x) in ("", "nan") else str(x)
        )  # noqa
        for row in rows.itertuples(index=False):
            key = (
                row.iso3,
                row.series,
                text_or(row.statistic),
                text_or(row.age_band),
                text_or(row.category),
            )
            self.values_by_key.setdefault(key, {}).setdefault(text_or(row.unit, ""), {})[
                int(row.year)
            ] = float(row.value)
            self.meta[key + (int(row.year),)] = (
                bool(row.estimated),
                "" if pd.isna(row.method) else str(row.method),
            )

    def get(self, iso3, series, statistic, age, education="all", year=None, back=0, unit=None):
        for row_unit, by_year in self.values_by_key.get(
            (iso3, series, statistic, age, education), {}
        ).items():
            if unit is not None and row_unit != unit:
                continue
            years = [y for y in by_year if year is None or year - back <= y <= year]
            if years:
                y = max(years)
                return by_year[y], y
        return None, None

    def years(self, iso3, series, statistic, age, education="all"):
        found = set()
        for by_year in self.values_by_key.get(
            (iso3, series, statistic, age, education), {}
        ).values():
            found |= set(by_year)
        return sorted(found)


def _ratio(numerator, denominator):
    return (
        numerator / denominator if numerator is not None and denominator not in (None, 0) else None
    )


def _slack_by_education(
    lookup: _LabourLookup, source_iso3: str, education: str, year: int
) -> list[float] | None:
    """[part-timers wanting more hours, available but not seeking] for ages 25-74 and an
    education level, % of its extended labour force (Eurostat publishes the components as
    counts only; extended labour force = slack count / slack %)."""
    thousands = [
        lookup.get(
            source_iso3,
            "lfsa_sup_edu",
            statistic,
            "25-74",
            education,
            year,
            unit="thousand persons",
        )[0]
        for statistic in SLACK_EXTRA + ["slack"]
    ]
    percent = lookup.get(
        source_iso3,
        "lfsa_sup_edu",
        "slack",
        "25-74",
        education,
        year,
        unit=PERCENT_EXTENDED_LABOUR_FORCE,
    )[0]
    if thousands[-1] is None or not percent or all(t is None for t in thousands[:-1]):
        return None
    extended_labour_force = thousands[-1] / percent * 100
    return [100 * (t or 0.0) / extended_labour_force for t in thousands[:-1]]


def _band_slack(
    lookup: _LabourLookup, source_iso3: str, band: str, year: int
) -> tuple[dict | None, str]:
    """Eurostat slack beyond unemployment for an age band, % of its extended labour force:
    {'uemp_pt': part-timers wanting more hours, 'nseek_avl': available, not seeking}."""
    if band == "25-29":  # 25-29 = (15-29) - (15-24), in persons
        by_band = {}
        for age_band in ("15-29", "15-24"):
            thousands = [
                lookup.get(
                    source_iso3,
                    "lfsi_sla_a",
                    statistic,
                    age_band,
                    "all",
                    year,
                    unit="thousand persons",
                )[0]
                for statistic in SLACK_EXTRA + ["une"]
            ]
            percent = lookup.get(
                source_iso3,
                "lfsi_sla_a",
                "une",
                age_band,
                "all",
                year,
                unit=PERCENT_EXTENDED_LABOUR_FORCE,
            )[0]
            if thousands[0] is None or thousands[-1] is None or not percent:
                by_band = None
                break
            by_band[age_band] = ([t or 0.0 for t in thousands], thousands[-1] / percent * 100)
        if by_band and by_band["15-29"][1] > by_band["15-24"][1]:
            extended_labour_force = by_band["15-29"][1] - by_band["15-24"][1]
            slack = {
                statistic: 100
                * (by_band["15-29"][0][i] - by_band["15-24"][0][i])
                / extended_labour_force
                for i, statistic in enumerate(SLACK_EXTRA)
            }
            return slack, "ages 25-29 (15-29 minus 15-24)"
    slack = {
        statistic: lookup.get(
            source_iso3,
            "lfsi_sla_a",
            statistic,
            "25-54",
            "all",
            year,
            unit=PERCENT_EXTENDED_LABOUR_FORCE,
        )[0]
        for statistic in SLACK_EXTRA
    }
    if slack["uemp_pt"] is None and slack["nseek_avl"] is None:
        return None, ""
    return slack, "ages 25-54"


def _band_slack_backcast(
    lookup: _LabourLookup, source_iso3: str, band: str, year: int
) -> tuple[dict | None, str]:
    """Slack by age before Eurostat published it (2021): the earliest published year,
    moved with the all-ages (15-74) slack, which goes back to 2010."""
    first = [y for y in lookup.years(source_iso3, "lfsi_sla_a", "uemp_pt", "25-54") if y > year]
    if not first:
        return None, ""
    reference_year = min(first)
    slack, note = _band_slack(lookup, source_iso3, band, reference_year)
    if slack is None:
        return None, ""
    out = {}
    for statistic in SLACK_EXTRA:
        now = lookup.get(
            source_iso3,
            "lfsi_sla_a",
            statistic,
            "15-74",
            "all",
            year,
            unit=PERCENT_EXTENDED_LABOUR_FORCE,
        )[0]
        reference = lookup.get(
            source_iso3,
            "lfsi_sla_a",
            statistic,
            "15-74",
            "all",
            reference_year,
            unit=PERCENT_EXTENDED_LABOUR_FORCE,
        )[0]
        if now is None or not reference:
            return None, ""
        out[statistic] = (slack[statistic] or 0.0) * now / reference
    return (
        out,
        f"{note} in {reference_year}, moved with all-ages slack "
        f"(no age split before {reference_year})",
    )


def _cell_europe(
    lookup: _LabourLookup, iso3: str, source_iso3: str, year: int, band: str, education: str
) -> dict:
    """One cell for a Eurostat country (src = the country whose data is used). Returns
    {'unemployment': (v, est, note), 'extra': (slack beyond unemployment, of which hours,
    est, note), 'overqualification': (...)}; 20-24 slack is filled in afterwards."""
    out, notes, estimated = {}, [], source_iso3 != iso3
    if source_iso3 != iso3:
        notes.append(f"proxy: {source_iso3} data")
    education_group = (
        education
        if education in ("all", "below_upper_secondary", "upper_secondary")
        else "tertiary"
    )
    unemployment, _ = lookup.get(source_iso3, "lfsa_urgaed", "rate", band, education_group, year)
    if unemployment is None:  # small sample: band rate x the education gap at 25-64
        ratio = _ratio(
            lookup.get(source_iso3, "lfsa_urgaed", "rate", "25-64", education_group, year)[0],
            lookup.get(source_iso3, "lfsa_urgaed", "rate", "25-64", "all", year)[0],
        )
        band_rate, _ = lookup.get(source_iso3, "lfsa_urgaed", "rate", band, "all", year)
        if ratio is None or band_rate is None:
            return {}
        unemployment, estimated = band_rate * ratio, True
        notes.append(
            f"{band} rate x {education_group.replace('_', ' ')} gap at 25-64 (cell not published)"
        )
    if education in TERTIARY_LEVELS:
        ratio = _ratio(
            lookup.get(source_iso3, "DF_LSO_NEAC_UNEMP", "rate", "25-34", education, year, back=4)[
                0
            ],
            lookup.get(
                source_iso3, "DF_LSO_NEAC_UNEMP", "rate", "25-34", "tertiary", year, back=4
            )[0],
        )
        if ratio is not None:
            unemployment, estimated = unemployment * ratio, True
            notes.append(
                f"x{ratio:.2f} OECD EAG ({education.replace('_', ' ')} vs all tertiary, 25-34)"
            )
        else:
            notes.append("all tertiary (no split by degree)")
    out["unemployment"] = (unemployment, estimated, "; ".join(notes))
    if band != "20-24":
        slack_extra, slack_note = _band_slack(lookup, source_iso3, band, year)
        if slack_extra is None:  # before the 2021 survey reform: no slack by age
            slack_extra, slack_note = _band_slack_backcast(lookup, source_iso3, band, year)
            estimated = estimated or slack_extra is not None
        if slack_extra is not None:
            slack_extra = {k: max(value or 0.0, 0.0) for k, value in slack_extra.items()}
            ratio_all = ratio_part_time = 1.0
            if education_group != "all":
                slack_estimated, slack_all_education = (
                    _slack_by_education(lookup, source_iso3, education_group, year),
                    _slack_by_education(lookup, source_iso3, "all", year),
                )
                if slack_estimated and slack_all_education:
                    ratio_all = _ratio(sum(slack_estimated), sum(slack_all_education)) or 1.0
                    ratio_part_time = (
                        _ratio(slack_estimated[0], slack_all_education[0]) or ratio_all
                    )
                    slack_note += (
                        f", x{ratio_all:.2f} {education_group.replace('_', ' ')} gap at 25-74"
                    )
                else:
                    slack_note += " (no education split)"
            out["extra"] = (
                sum(slack_extra.values()) * ratio_all,
                slack_extra["uemp_pt"] * ratio_part_time,
                estimated or education_group != "all",
                f"Eurostat slack ({slack_note})",
            )
    if education_group == "tertiary":
        overqualified_band = {
            "20-24": "20-34",
            "25-29": "25-34",
            "30-34": "25-34",
            "25-64": "20-64",
        }[band]
        overqualified, _ = lookup.get(
            source_iso3, "lfsa_eoqgan", "rate", overqualified_band, "tertiary", year
        )
        if overqualified is not None:
            out["overqualification"] = (
                overqualified,
                source_iso3 != iso3,
                f"Eurostat, ages {overqualified_band}, all tertiary",
            )
    return out


def _cell_us(lookup: _LabourLookup, year: int, band: str, education: str) -> dict:
    out = {}

    def cps_value(statistic, band=band, level=education):
        return lookup.get("USA", "CPS basic monthly", statistic, band, level, year)[0]

    n_labour_force = cps_value("n_lf") or 0
    estimated, method = lookup.meta.get(
        ("USA", "CPS basic monthly", "unemployment", band, education, year), (False, "")
    )
    is_thin = n_labour_force < 150 and education != "all"

    def for_thin_cell(statistic):  # band rate x education gap at 25-64
        ratio = _ratio(
            cps_value(statistic, "25-64", education), cps_value(statistic, "25-64", "all")
        )
        band_rate = cps_value(statistic, band, "all")
        return band_rate * ratio if ratio is not None and band_rate is not None else None

    unemployment = for_thin_cell("unemployment") if is_thin else cps_value("unemployment")
    note = method + (
        f"; {band} rate x education gap at 25-64 (only {int(n_labour_force)} sample members)"
        if is_thin
        else ""
    )
    if unemployment is None:
        return out
    out["unemployment"] = (unemployment, estimated or is_thin, note)
    if band != "20-24":
        slack_extra = for_thin_cell("slack_extra") if is_thin else cps_value("slack_extra")
        hours_short = (
            for_thin_cell("hours_underemployment")
            if is_thin
            else cps_value("hours_underemployment")
        )
        if slack_extra is not None and hours_short is not None:
            out["extra"] = (
                slack_extra,
                hours_short,
                estimated or is_thin,
                "CPS: part-timers wanting full-time + marginally attached",
            )
    if education in TERTIARY_LEVELS:
        overqualified = (
            cps_value("overqualification", "25-34") if is_thin else cps_value("overqualification")
        )
        if overqualified is not None:
            out["overqualification"] = (
                overqualified,
                estimated or is_thin,
                method + ("; ages 25-34" if is_thin else ""),
            )
    underemployed = for_thin_cell("underemployment") if is_thin else cps_value("underemployment")
    time_underemployed = (
        for_thin_cell("time_underemployment") if is_thin else cps_value("time_underemployment")
    )
    if (
        underemployed is not None
        and time_underemployed is not None
        and underemployed == underemployed
    ):
        out["under"] = (underemployed, time_underemployed, estimated or is_thin, note)
    return out


def _cell_canada_uk(
    lookup: _LabourLookup, iso3: str, year: int, band: str, education: str
) -> dict:
    """Canada / UK: OECD EAG by education (25-34, 25-64) and OECD youth unemployment;
    slack = OECD involuntary part-time + StatCan R6-R4 (Canada) / ONS discouraged (UK)."""
    out, notes, estimated = {}, [], False

    def rate_from_eag(band_now: str, level: str):
        return lookup.get(iso3, "DF_LSO_NEAC_UNEMP", "rate", band_now, level, year, back=2)[0]

    band_for_eag = "25-64" if band == "25-64" else "25-34"
    unemployment = rate_from_eag(band_for_eag, education)
    if education != "all" and rate_from_eag("25-34", education) is None:
        return {}  # level not published: derive_labour_market uses the nearest level
    education_ratio = (
        (_ratio(rate_from_eag("25-34", education), rate_from_eag("25-34", "all")) or 1.0)
        if education != "all"
        else 1.0
    )
    if band == "20-24":
        youth_rate, _ = lookup.get(iso3, "DF_IALFS_UNE_M", "rate", "Y15T24", "all", year)
        if youth_rate is None:
            return {}
        unemployment, estimated = youth_rate * education_ratio, True
        notes.append(
            "OECD 15-24 rate"
            + (
                f" x{education_ratio:.2f} {education.replace('_', ' ')} gap at 25-34"
                if education != "all"
                else ""
            )
        )
    elif band in ("25-29", "30-34"):
        notes.append("OECD EAG ages 25-34")
    if unemployment is None:
        return {}
    out["unemployment"] = (unemployment, estimated, "; ".join(notes))
    if band != "20-24":
        involuntary_part_time, _ = lookup.get(
            iso3, "DF_INVPT_I", "rate", "25-54", "all", year, back=2
        )
        if iso3 == "CAN":
            canada_band = {"25-29": "25-44", "30-34": "25-44", "25-64": "25-54"}[band]
            statcan_broad_rate, _ = lookup.get(
                iso3, "14-10-0077-01", "r6", canada_band, "all", year
            )
            statcan_official_rate, _ = lookup.get(
                iso3, "14-10-0077-01", "r4", canada_band, "all", year
            )
            discouraged = (
                statcan_broad_rate - statcan_official_rate
                if statcan_broad_rate is not None and statcan_official_rate is not None
                else None
            )
            discouraged_note = f"StatCan R6-R4 discouraged + waiting ({canada_band})"
        elif iso3 == "GBR":
            discouraged, _ = lookup.get(
                "GBR", "ONS LF8B", "discouraged", "16-64", "all", year, back=2
            )
            discouraged_note = "ONS discouraged workers 16-64 (narrow UK definition)"
        else:
            discouraged, discouraged_note = None, ""
        if involuntary_part_time is not None and discouraged is not None:
            out["extra"] = (
                (involuntary_part_time + discouraged) * education_ratio,
                involuntary_part_time * education_ratio,
                True,
                f"OECD involuntary part-time 25-54 + {discouraged_note}"
                + (f", x{education_ratio:.2f} education gap" if education != "all" else ""),
            )
    return out


def _underemployment_from(cell: dict, education: str) -> dict:
    """Underemployed (ILO): employed people working fewer hours than they want, or -
    graduates - in a job that does not need their degree, % of the employed. US: counted
    person by person in the CPS. Elsewhere: the part-timers wanting more hours, moved from
    the extended labour force to the employed, and for graduates combined with
    over-qualification as if the two were independent (the surveys publish no overlap)."""
    if "under" in cell:
        underemployed, time_underemployed, estimated, note = cell["under"]
        return {
            "underemployment": (underemployed, estimated, note),
            "time_underemployment": (time_underemployed, estimated, note),
        }
    if "unemployment" not in cell or "extra" not in cell:
        return {}
    unemployment, unemployment_estimated, _ = cell["unemployment"]
    slack_extra, hours_short, slack_estimated, slack_note = cell["extra"]
    employed_share = (1 - max(slack_extra - hours_short, 0.0) / 100) * (
        1 - unemployment / 100
    )  # employed / extended labour force
    if employed_share <= 0:
        return {}
    time_underemployed = hours_short / employed_share
    out = {
        "time_underemployment": (
            time_underemployed,
            slack_estimated,
            slack_note + "; as % of the employed",
        )
    }
    if education in TERTIARY_LEVELS:
        if "overqualification" not in cell:
            return out
        overqualified, overqualified_estimated, overqualified_note = cell["overqualification"]
        out["underemployment"] = (
            time_underemployed + overqualified - time_underemployed * overqualified / 100,
            True,
            f"part-timers wanting more hours ({slack_note}) + graduates in non-graduate jobs "
            f"({overqualified_note}), overlap assumed independent",
        )
    elif education == "all":  # over-qualification is published for graduates only
        out["underemployment"] = (
            time_underemployed,
            True,
            slack_note + "; part-timers wanting more hours only (graduates' over-qualification "
            "not included)",
        )
    else:
        out["underemployment"] = (
            time_underemployed,
            slack_estimated or unemployment_estimated,
            slack_note + "; part-timers wanting more hours",
        )
    return out


def derive_labour_market(long: pd.DataFrame, context: DeriveContext) -> pd.DataFrame:
    """Unemployment, functional unemployment (U-6-like slack), hours underemployment,
    over-qualification and underemployment (either) by age band and education, on one
    definition for every country.

    functional = unemployment + 'extra' slack (part-timers wanting more hours + people who
    want work and could start but are not searching). For ages 20-24 the extra slack is
    the 25-29 extra x (20-24 / 25-29 unemployment): 15-24 slack data are dominated by
    students (who want part-time jobs or can't start), the group this comparison avoids."""
    lookup = _LabourLookup(long)
    rows = []
    sources = {
        "EU": "Eurostat LFS (lfsa_urgaed, lfsi_sla_a, lfsa_sup_edu, lfsa_eoqgan) + OECD EAG",
        "USA": "CPS microdata (Census API), computed",
        "CAN": "OECD EAG + OECD involuntary part-time + StatCan 14-10-0077",
        "GBR": "OECD EAG + OECD involuntary part-time + ONS LF8B",
    }
    sources["USA_OECD"] = "OECD EAG (no CENSUS_API_KEY: no CPS microdata)"
    units = {
        "unemployment": "% of labour force",
        "functional": PERCENT_EXTENDED_LABOUR_FORCE,
        "hours_underemployment": PERCENT_EXTENDED_LABOUR_FORCE,
        "overqualification": "% of employed graduates in non-graduate jobs",
        "time_underemployment": "% of employed",
        "underemployment": "% of employed",
    }
    for iso3 in COUNTRIES:
        if iso3 == "USA" and lookup.years("USA", "CPS basic monthly", "unemployment", "25-29"):
            years = lookup.years("USA", "CPS basic monthly", "unemployment", "25-29", "all")
            cell_for = lambda year, band, education: _cell_us(lookup, year, band, education)  # noqa: E731
            source = sources["USA"]
        elif iso3 in ("CAN", "GBR", "USA"):  # USA without CPS microdata: OECD, no slack
            years = [
                y
                for y in lookup.years(iso3, "DF_LSO_NEAC_UNEMP", "rate", "25-34", "all")
                if y >= 2015
            ]
            cell_for = lambda year, band, education, iso3=iso3: _cell_canada_uk(
                lookup, iso3, year, band, education
            )  # noqa: E731
            source = sources["USA_OECD" if iso3 == "USA" else iso3]
        else:
            source_iso3 = "CHE" if iso3 == "LIE" else iso3
            years = [
                y
                for y in lookup.years(source_iso3, "lfsa_urgaed", "rate", "25-29", "all")
                if y >= 2015
            ]
            cell_for = lambda year, band, education, iso3=iso3, source_iso3=source_iso3: (
                _cell_europe(lookup, iso3, source_iso3, year, band, education)
            )  # noqa: E731
            source = sources["EU"]
        for year in years:
            cells = {
                (band, education): cell_for(year, band, education)
                for band in LABOUR_BANDS
                for education in LABOUR_EDUCATION
            }
            unemployment_25 = (cells[("25-29", "all")].get("unemployment") or (None,))[0]
            unemployment_20 = (cells[("20-24", "all")].get("unemployment") or (None,))[0]
            youth_factor = _ratio(unemployment_20, unemployment_25)
            for (
                band,
                education,
            ), cell in cells.items():  # degree level not published: nearest level
                if education in TERTIARY_LEVELS and "unemployment" not in cell:
                    for alt in ("bachelor", "short_tertiary", "master_plus"):
                        if "unemployment" in cells[(band, alt)]:
                            cells[(band, education)] = cell = {
                                indicator: cell_value[:-2]
                                + (
                                    True,
                                    cell_value[-1] + f"; {alt.replace('_', ' ')} "
                                    "rate (this degree level not published)",
                                )
                                for indicator, cell_value in cells[(band, alt)].items()
                            }
                            break
            for (band, education), cell in cells.items():
                if (
                    band == "20-24"
                    and youth_factor is not None
                    and "extra" in cells[("25-29", education)]
                ):
                    slack_extra, hours_short, estimated, note = cells[("25-29", education)][
                        "extra"
                    ]
                    cell["extra"] = (
                        slack_extra * youth_factor,
                        hours_short * youth_factor,
                        True,
                        note + f"; scaled x{youth_factor:.2f} (20-24 vs "
                        "25-29 unemployment): 15-24 slack data are mostly students",
                    )
                out = {}
                if "unemployment" in cell:
                    out["unemployment"] = cell["unemployment"]
                    if "extra" in cell:
                        unemployment, unemployment_estimated, unemployment_note = cell[
                            "unemployment"
                        ]
                        slack_extra, hours_short, slack_estimated, slack_note = cell["extra"]
                        out["functional"] = (
                            unemployment + slack_extra,
                            unemployment_estimated or slack_estimated,
                            "; ".join(t for t in (unemployment_note, "+ " + slack_note) if t),
                        )
                        out["hours_underemployment"] = (hours_short, slack_estimated, slack_note)
                if "overqualification" in cell:
                    out["overqualification"] = cell["overqualification"]
                out.update(_underemployment_from(cell, education))
                for indicator, (value, estimated, note) in out.items():
                    if value is None or value != value:
                        continue
                    rows.append(
                        {
                            "iso3": iso3,
                            "indicator": indicator,
                            "age_band": band,
                            "education": education,
                            "year": year,
                            "value": round(value, 2),
                            "unit": units[indicator],
                            "source": source,
                            "method": note,
                            "estimated": bool(estimated),
                            "quality": "A"
                            if not estimated and indicator == "unemployment"
                            else "B",
                        }
                    )
    return pd.DataFrame(rows)
