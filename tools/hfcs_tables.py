"""Compile the ECB's HFCS statistical tables (PDF only) into reference/hfcs_tables.csv.

The Household Finance and Consumption Survey publishes country tables by age of the
household's reference person only as PDFs (the microdata need an application). This
script downloads the four waves' tables, extracts their text with poppler's `pdftotext
-layout`, and parses every "breakdowns" table into long rows:

    wave, iso3, table, indicator, group, row, value, se

plus the fieldwork periods (table "REF": the survey's reference year for assets per
country). Values are as published: EUR thousands (nominal, survey year) or % of
households. The CSV is committed so the data build needs neither the PDFs nor poppler.

    python tools/hfcs_tables.py [--pdf-dir DIR]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://www.ecb.europa.eu/home/pdf/research/hfcn/"
WAVES = {  # wave -> file (the ECB's file names do not follow the waves)
    2010: "HFCS_Statistical_Tables_Wave2010.pdf",
    2014: "HFCS_Statistical_Tables_Wave1.pdf",
    2017: "HFCS_Statistical_Tables_Wave_2017_July2023.pdf",
    2021: "HFCS_Statistical_Tables_Wave_2021_June_2026.pdf",
}
# breakdown tables kept: id -> indicator
TABLES = {
    "A3": "networth_median",
    "B3": "own_hmr_pct",
    "B5": "realestate_median",
    "C4": "financial_median",
    "E5": "has_debt_pct",
    "E6": "debt_median",
    "I1": "income_median",
}
ISO2 = {
    "BE": "BEL",
    "CZ": "CZE",
    "DE": "DEU",
    "EE": "EST",
    "IE": "IRL",
    "GR": "GRC",
    "ES": "ESP",
    "FR": "FRA",
    "HR": "HRV",
    "IT": "ITA",
    "CY": "CYP",
    "LV": "LVA",
    "LT": "LTU",
    "LU": "LUX",
    "HU": "HUN",
    "MT": "MLT",
    "NL": "NLD",
    "AT": "AUT",
    "PL": "POL",
    "PT": "PRT",
    "SI": "SVN",
    "SK": "SVK",
    "FI": "FIN",
    "EA": "EA",
}
COUNTRY_NAMES = {
    "Belgium": "BEL",
    "Czech Republic": "CZE",
    "Czechia": "CZE",
    "Germany": "DEU",
    "Estonia": "EST",
    "Ireland": "IRL",
    "Greece": "GRC",
    "Spain": "ESP",
    "France": "FRA",
    "Croatia": "HRV",
    "Italy": "ITA",
    "Cyprus": "CYP",
    "Latvia": "LVA",
    "Lithuania": "LTU",
    "Luxembourg": "LUX",
    "Hungary": "HUN",
    "Malta": "MLT",
    "Netherlands": "NLD",
    "Austria": "AUT",
    "Poland": "POL",
    "Portugal": "PRT",
    "Slovenia": "SVN",
    "Slovakia": "SVK",
    "Finland": "FIN",
}
VALUE_PATTERN = re.compile(r"^(-?\d[\d,]*\.?\d*|M|N|<0\.1|-)$")
TITLE = re.compile(r"^\s*Table ([A-Z]\d+) (.+?)\s*$")


def text_pages(pdf: Path) -> list[str]:
    out = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True
    ).stdout
    return out.split("\f")


def _number(token: str):
    if token in ("M", "N", "-"):
        return None
    if token == "<0.1":
        return 0.0
    return float(token.replace(",", ""))


def parse_tables(pages: list[str], wave: int) -> list[dict]:
    rows, table, columns, group = [], None, None, None
    pending_values = None
    for page in pages:
        for line in page.splitlines():
            if "...." in line:  # table of contents
                continue
            match = TITLE.match(line)
            if match:
                table, columns, group, pending_values = match.group(1), None, None, None
                continue
            if table not in TABLES:
                continue
            tokens = line.split()
            if not tokens:
                continue
            codes = [t for t in tokens if t in ISO2 and t != "EA"]
            if len(codes) >= 4 and len(codes) >= len(tokens) - 2:  # column header
                columns = (["EA"] if "area" in tokens else []) + codes
                continue
            if columns is None:
                continue
            stripped = line.strip()
            if stripped.startswith("("):  # standard errors of the row above
                if pending_values is not None:
                    ses = [t.strip("()") for t in stripped.split()]
                    for pending_row, standard_error in zip(pending_values, ses):
                        try:
                            pending_row["se"] = float(standard_error)
                        except ValueError:
                            pass
                pending_values = None
                continue
            line2 = line.replace("< 0.1", "<0.1")
            tokens = line2.split()
            values = []
            while tokens and VALUE_PATTERN.match(tokens[-1]) and len(values) < len(columns):
                values.insert(0, tokens.pop())
            if len(values) != len(columns):
                pending_values = None
                continue
            label = line2[: len(line2.rstrip()) - len(" ".join(values))]
            # the label part: "Group   row" or "   row" (group carried on)
            left = line2[: line2.find(values[0]) if values else len(line2)]
            parts = [part for part in re.split(r"\s{2,}", left.strip()) if part]
            if not parts:
                continue
            indent = len(left) - len(left.lstrip())
            if len(parts) >= 2:
                group, row = parts[0], " ".join(parts[1:])
            elif indent < 8 and group is None:
                group, row = parts[0], parts[0]
            elif indent < 8:
                group, row = parts[0], parts[0]
            else:
                row = parts[0]
            new = []
            for column, value in zip(columns, values):
                new.append(
                    {
                        "wave": wave,
                        "iso3": ISO2[column],
                        "table": table,
                        "indicator": TABLES[table],
                        "group": group,
                        "row": row,
                        "value": _number(value),
                        "se": None,
                    }
                )
            rows += new
            pending_values = new
            del label
    return rows


def parse_reference(pages: list[str], wave: int) -> list[dict]:
    """Fieldwork periods: the year assets refer to (fieldwork midpoint)."""
    rows = []
    on = False
    for page in pages:
        for line in page.splitlines():
            if re.match(r"^\s*Reference periods\s*$", line):
                on = True
                continue
            if not on:
                continue
            match = re.match(
                r"^\s*([A-Z][a-z]+(?: [A-Z][a-z]+)?)\s+(\d{2})/(\d{4})\s*[–-]?\s*"
                r"(\d{2})/(\d{4})(.*)$",
                line,
            )
            if match and match.group(1) in COUNTRY_NAMES:
                fieldwork_from = int(match.group(3)) + (int(match.group(2)) - 0.5) / 12
                fieldwork_to = int(match.group(5)) + (int(match.group(4)) - 0.5) / 12
                fieldwork_midpoint = (fieldwork_from + fieldwork_to) / 2
                # income: a stated calendar year (its middle), else the 12 months before
                # the interview / the last calendar year
                rest = re.split(r"\s{2,}", match.group(6).strip())
                income_text = rest[-1] if rest else ""
                years = re.findall(r"\b(\d{4})\b", income_text)
                if years and "/" not in income_text:
                    income_year = int(years[-1]) + 0.5
                elif "calendar" in income_text.lower():
                    income_year = int(fieldwork_midpoint) - 0.5
                else:
                    income_year = fieldwork_midpoint - 0.5
                iso3 = COUNTRY_NAMES[match.group(1)]
                for indicator, value in (
                    ("fieldwork_mid", fieldwork_midpoint),
                    ("income_year_mid", income_year),
                ):
                    rows.append(
                        {
                            "wave": wave,
                            "iso3": iso3,
                            "table": "REF",
                            "indicator": indicator,
                            "group": "",
                            "row": "",
                            "value": round(value, 2),
                            "se": None,
                        }
                    )
        if on and rows:
            break
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", default=None)
    parser.add_argument(
        "--out", default=str(Path(__file__).resolve().parents[1] / "reference" / "hfcs_tables.csv")
    )
    args = parser.parse_args()
    folder = Path(args.pdf_dir) if args.pdf_dir else Path.cwd() / "hfcs_pdf"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for wave, file_name in WAVES.items():
        path = folder / file_name
        if not path.exists():
            print("downloading", file_name, file=sys.stderr)
            urllib.request.urlretrieve(BASE + file_name, path)
        pages = text_pages(path)
        t = parse_tables(pages, wave)
        reference = parse_reference(pages, wave)
        print(wave, len(t), "values,", len(reference), "reference periods", file=sys.stderr)
        rows += t + reference
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("wrote", args.out, len(df), file=sys.stderr)


if __name__ == "__main__":
    main()
