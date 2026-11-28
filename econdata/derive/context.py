"""Lookups over the tidy table shared by the derived tables."""

from __future__ import annotations

import pandas as pd

from econdata.config import EURO_DATA, EUROPE

PER_YEAR = {"month": 12, "week": 52, "year": 1}


class DeriveContext:
    """Lookup helpers over the long table."""

    def __init__(self, long: pd.DataFrame, references: pd.DataFrame):
        # Everything is indexed ONCE here. The old helpers re-filtered the full
        # (3M-row) table on every call, thousands of times: that was most of the hour.
        self.long = long
        self.references = references
        self.by_measure: dict[str, pd.DataFrame] = {
            measure: rows for measure, rows in long.groupby("measure", sort=False)
        }
        self.by_measure_and_country: dict[tuple[str, str], pd.DataFrame] = {}
        for measure, rows in self.by_measure.items():
            for iso3, country_rows in rows.groupby("iso3", sort=False):
                self.by_measure_and_country[(measure, iso3)] = country_rows
        prices = self.measure("price_level")
        world_bank = prices[prices["source"].astype(str).str.startswith("World Bank WDI")]
        self._world_bank = {
            statistic: {
                (row.iso3, int(row.year)): row.value
                for row in rows.itertuples()
                if pd.notna(row.year)
            }
            for statistic, rows in world_bank.groupby("statistic")
        }
        for statistic in (
            "ppp_private_consumption",
            "exchange_rate",
            "cpi_index",
            "price_level_ratio",
        ):
            self._world_bank.setdefault(statistic, {})
        self.latest_year = max([y for (_, y) in self._world_bank["cpi_index"]] or [2024])
        # HICP sub-indices: (iso3, coicop) -> {year: index}
        hicp_rows = prices[prices["statistic"] == "hicp_index"]
        self._hicp: dict[tuple[str, str], dict[int, float]] = {}
        for row in hicp_rows.itertuples():
            if pd.notna(row.year):
                self._hicp.setdefault((row.iso3, row.category), {})[int(row.year)] = row.value
        # Eurostat PPP (NAC per PPS): iso3 -> {year: value}, household consumption
        ppp = prices[prices["statistic"] == "ppp_eu27_2020"]
        self._local_per_pps: dict[str, dict[int, float]] = {}
        self._ppp_cat: dict[tuple[str, str], dict[int, float]] = {}
        for pattern in ("actual individual consumption", "household final consumption"):
            statistic = ppp[
                ppp["category"].astype(str).str.contains(pattern, case=False, na=False)
            ]
            for row in statistic.itertuples():
                self._local_per_pps.setdefault(row.iso3, {})[int(row.year)] = row.value
        for row in ppp.itertuples():
            code = str(row.series).split(":")[-1]
            self._ppp_cat.setdefault((row.iso3, code), {})[int(row.year)] = row.value

    def measure(self, measure: str) -> pd.DataFrame:
        return self.by_measure.get(measure, self.long.iloc[0:0])

    def measure_for(self, measure: str, iso3: str) -> pd.DataFrame:
        return self.by_measure_and_country.get((measure, iso3), self.long.iloc[0:0])

    def hicp_factor(self, iso3: str, code: str, from_year: int):
        """Price change from `from_year` to the latest year for COICOP `code`, falling
        back to its parents and finally the all-items index (CP00)."""
        for coicop in [code[:k] for k in range(len(code), 3, -1)] + ["CP00"]:
            index = self._hicp.get((iso3, coicop))
            if not index or from_year not in index:
                continue
            last_year = max(index)
            return index[last_year] / index[from_year], last_year, coicop
        return 1.0, from_year, None

    def ppp_category(self, iso3: str, coicop2: str, year: int):
        """NAC per PPS for a COICOP division (CP01..CP12 -> A0101..A0112)."""
        code = "A01" + coicop2[2:4] if coicop2.startswith("CP") and len(coicop2) >= 4 else "A01"
        for coicop in (code, "A01"):
            ppp = self._ppp_cat.get((iso3, coicop))
            if ppp:
                y = year if year in ppp else max(ppp)
                return ppp[y]
        return None

    def world_bank_value(self, statistic, iso3, year, back=6, ahead=2):
        t = self._world_bank.get(statistic, {})
        for y in range(int(year), int(year) - back - 1, -1):
            if (iso3, y) in t:
                return t[(iso3, y)], y
        for y in range(int(year) + 1, int(year) + ahead + 1):  # small look-ahead
            if (iso3, y) in t:
                return t[(iso3, y)], y
        return None, None

    def cpi(self, iso3, year):
        index, _ = self.world_bank_value("cpi_index", iso3, year, back=0, ahead=0)
        return index

    def local_per_pps(self, iso3, year):
        """Eurostat PPP (national currency per PPS) for household consumption."""
        ppp = self._local_per_pps.get(iso3)
        if not ppp:
            return None
        return ppp[year] if year in ppp else ppp[max(ppp)]

    def lcu_per_eur(self, iso3, year):
        """Local currency per EUR, from World Bank LCU/USD ratios (euro members -> ~1)."""
        if iso3 in EURO_DATA:
            return 1.0
        rate, _ = self.world_bank_value("exchange_rate", iso3, year)
        e, _ = self.world_bank_value("exchange_rate", "EMU", year)
        return rate / e if rate and e else None

    def to_local(self, value, unit, iso3, year):
        """Convert 'EUR...' units to local currency; pass through local units."""
        currency = str(unit).split("/")[0].split(" ")[0]
        if currency == "EUR":
            rate = self.lcu_per_eur(iso3, year)
            return value * rate if rate else None
        return value

    def to_intl_dollars(self, value_local, iso3, year):
        ppp, ppp_year = self.world_bank_value("ppp_private_consumption", iso3, year)
        return (value_local / ppp, ppp_year) if ppp else (None, None)

    def reference(self, iso3, item):
        rows = self.references[
            (self.references["iso3"] == iso3) & (self.references["item"] == item)
        ]
        if rows.empty and iso3 in EUROPE:
            rows = self.references[
                (self.references["iso3"] == "_EUROPE_DEFAULT") & (self.references["item"] == item)
            ]
        return None if rows.empty else rows.iloc[0]
