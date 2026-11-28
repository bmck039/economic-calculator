"""Labels and formatting for sourced values."""

from __future__ import annotations

DEGREE_SHORT = {
    "all": "Not specified (all)",
    "below_upper_secondary": "No high-school diploma",
    "upper_secondary": "High school",
    "short_tertiary": "Associate's",
    "bachelor": "Bachelor's",
    "master_plus": "Master's or higher",
}


def source_label(sourced, number_format="{:,.0f}") -> str:
    """Help text for a sourced default."""
    try:
        value = number_format.format(sourced.value)
    except (TypeError, ValueError):
        value = str(sourced.value)
    estimate = " ⚠️ ESTIMATE" if sourced.estimated else ""
    return (
        f"Default {value} {sourced.unit} — {sourced.source}"
        + (f" ({sourced.year})" if sourced.year else "")
        + (f", quality {sourced.quality}" if sourced.quality else "")
        + estimate
        + (f". {sourced.note}" if sourced.note else "")
    )


def flag(sourced) -> str:
    return " ⚠️" if sourced.estimated else ""
