"""Clients for the statistical APIs (Eurostat, OECD, FRED, World Bank, StatCan, IMF)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import zipfile
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd
import requests

from econdata.config import COUNTRIES, EUROPE, EUROSTAT_TO_ISO3
from econdata.fetch import CachedFetcher, FetchError, is_json, is_zip

log = logging.getLogger("econ")


def parse_jsonstat(raw: bytes) -> pd.DataFrame:
    """Eurostat JSON-stat 2.0 -> long DataFrame: one column per dimension, plus
    '<dim>_label' columns, 'value' and 'flag'."""
    document = json.loads(raw)
    if "error" in document:
        raise FetchError(f"Eurostat error: {document['error']}")
    ids: list[str] = document["id"]
    sizes: list[int] = document["size"]
    cats, labels = [], []
    for dimension in ids:
        cat = document["dimension"][dimension]["category"]
        index = cat.get("index")
        if index is None:
            codes = list(cat.get("label", {}).keys())
        elif isinstance(index, list):
            codes = index
        else:
            codes = [code for code, _ in sorted(index.items(), key=lambda item: item[1])]
        cats.append(codes)
        labels.append(cat.get("label", {}))
    values = document.get("value", {})
    items = (
        values.items()
        if isinstance(values, dict)
        else ((i, value) for i, value in enumerate(values) if value is not None)
    )
    status = document.get("status", {}) if isinstance(document.get("status"), dict) else {}
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]
    rows = []
    for k, value in items:
        k = int(k)
        record, remainder = {}, k
        for dimension, stride, codes, dimension_labels in zip(ids, strides, cats, labels):
            position, remainder = divmod(remainder, stride)
            record[dimension] = codes[position]
            record[dimension + "_label"] = dimension_labels.get(codes[position], codes[position])
        record["value"] = value
        record["flag"] = status.get(str(k), "")
        rows.append(record)
    columns = [column for dimension in ids for column in (dimension, dimension + "_label")] + [
        "value",
        "flag",
    ]
    return pd.DataFrame(rows, columns=columns)


EUROSTAT_API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"


def eurostat(
    fetcher: CachedFetcher,
    dataset: str,
    required: dict[str, list[str]] | None = None,
    optional: dict[str, list[str]] | None = None,
    since: int | None = None,
    countries: list[str] | None = None,
) -> pd.DataFrame:
    """Query Eurostat. `optional` filters are dropped (and applied locally) if the
    server rejects them, e.g. because a code doesn't exist in that dataset."""
    required = dict(required or {})
    optional = dict(optional or {})

    def build(filters: dict[str, list[str]], country_codes):
        params: list[tuple[str, str]] = [("format", "JSON"), ("lang", "EN")]
        for k, values in filters.items():
            params += [(k, value) for value in values]
        params += [("geo", code) for code in (country_codes or [])]
        if since:
            params.append(("sinceTimePeriod", str(since)))
        return params

    try:
        df = parse_jsonstat(
            fetcher.get(
                EUROSTAT_API + dataset,
                build({**required, **optional}, countries),
                label=f"eurostat:{dataset}",
                validate=is_json,
            )
        )
    except FetchError as e:
        if "HTTP 400" not in str(e):
            raise
        # Ask the dataset for its real structure (one tiny request), then keep only the
        # filters that exist. The country filter is never dropped: dropping it used to
        # download every country in the world.
        dimensions = eurostat_dimensions(fetcher, dataset)
        unknown_required = {
            k: codes
            for k, codes in required.items()
            if k not in dimensions or not set(codes) & dimensions[k]
        }
        if unknown_required:
            structure = ", ".join(f"{k}: {sorted(codes)[:8]}" for k, codes in dimensions.items())
            raise FetchError(
                f"Eurostat {dataset}: required filters {unknown_required} not in "
                f"structure {{{structure}}}"
            )
        pruned = {
            k: [code for code in codes if code in dimensions[k]]
            for k, codes in optional.items()
            if k in dimensions
        }
        pruned = {k: codes for k, codes in pruned.items() if codes}
        dropped = sorted(set(optional) - set(pruned))
        known_countries = [
            code for code in (countries or []) if code in dimensions.get("geo", set())
        ] or None
        log.warning(
            "Eurostat %s rejected the query; dimensions are %s. Dropping filters %s "
            "and retrying (country filter kept)",
            dataset,
            list(dimensions),
            dropped,
        )
        df = parse_jsonstat(
            fetcher.get(
                EUROSTAT_API + dataset,
                build({**required, **pruned}, known_countries),
                label=f"eurostat:{dataset}:pruned",
                validate=is_json,
            )
        )
    if "geo" in df:
        df = df.assign(iso3=df["geo"].map(EUROSTAT_TO_ISO3)).dropna(subset=["iso3"])
    return df


def eurostat_dimensions(fetcher: CachedFetcher, dataset: str) -> dict[str, set[str]]:
    """Dimension -> set of codes, from a 1-period, 1-country query."""
    document = json.loads(
        fetcher.get(
            EUROSTAT_API + dataset,
            [("format", "JSON"), ("lang", "EN"), ("lastTimePeriod", "1"), ("geo", "DE")],
            label=f"eurostat:{dataset}:structure",
            validate=is_json,
        )
    )
    dimensions = {}
    for dimension in document["id"]:
        cat = document["dimension"][dimension]["category"]
        dimensions[dimension] = set(cat.get("label", {}).keys()) | set(
            cat["index"] if isinstance(cat.get("index"), list) else cat.get("index", {})
        )
    dimensions["geo"] = set(EU_EUROSTAT_CODES)  # the probe only had DE; geo codes are standard
    return dimensions


def dimension_column(df: pd.DataFrame, *names: str) -> str:
    """First of `names` that is a column (Eurostat renames dimensions, e.g.
    indic_il -> statinfo, hhtyp -> hhcomp, quantile -> quant_inc)."""
    for n in names:
        if n in df.columns:
            return n
    columns = [column for column in df.columns if not column.endswith("_label")]
    raise FetchError(f"none of {names} in columns {columns}")


EU_EUROSTAT_CODES = [COUNTRIES[iso3][1] for iso3 in EUROPE]


OECD_API = "https://sdmx.oecd.org/public/rest/data/"


def sdmx_filter_key(dimensions: list[str], filters: dict[str, list[str]]) -> str:
    return ".".join("+".join(filters.get(dimension, [])) for dimension in dimensions)


def oecd(
    fetcher: CachedFetcher,
    flow: str,
    dimensions: list[str],
    filters: dict[str, list[str]],
    since: int | None,
    version: str = "latest",
) -> pd.DataFrame:
    """OECD SDMX query. On rejection, retries with only REF_AREA filtered and
    applies the other filters locally."""

    def run(filters_now):
        flow_reference = flow if version == "latest" else f"{flow},{version}"
        key = sdmx_filter_key(dimensions, filters_now)
        url = f"{OECD_API}{flow_reference}/{key if key.strip('.') else 'all'}"
        params = {"format": "csvfile", "dimensionAtObservation": "AllDimensions"}
        if since:
            params["startPeriod"] = str(since)
        raw = fetcher.get(url, params, label=f"oecd:{flow}")
        if not raw.strip() or raw.lstrip().startswith(b"<"):
            raise FetchError(f"OECD {flow}: non-CSV response")
        return pd.read_csv(io.BytesIO(raw), dtype=str)

    try:
        return run(filters)
    except FetchError as e:
        minimal = {k: codes for k, codes in filters.items() if k == "REF_AREA"}
        if minimal == filters:
            raise
        log.warning("OECD %s rejected key (%s); retrying with REF_AREA only", flow, str(e)[:120])
        try:
            df = run(minimal)
        except FetchError:
            log.warning("OECD %s: retrying with no key at all (larger download)", flow)
            df = run({})
        for k, values in filters.items():
            if k in df.columns and df[k].isin(values).any():
                df = df[df[k].isin(values)]
        return df


def oecd_rows(df: pd.DataFrame, columns: dict) -> pd.DataFrame:
    """An OECD SDMX table's country, period and value, plus `cols` (other tidy columns)."""
    return pd.DataFrame(
        {"iso3": df["REF_AREA"], "period": df["TIME_PERIOD"], "value": df["OBS_VALUE"], **columns}
    )


FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


FRED_API = "https://api.stlouisfed.org/fred/series/observations"


# fred.stlouisfed.org's edge can hold a request open until the read times out depending on
# the User-Agent: from one home network, this pipeline's UA and "Mozilla/5.0" stalled every
# time while requests' default UA (and curl) got a 200 in <1 s. So the CSV endpoint gets the
# default UA, and a short read timeout so a stall costs seconds, not the whole FRED budget.
FRED_CSV_HEADERS = {"User-Agent": requests.utils.default_user_agent()}


FRED_CSV_TIMEOUT = 20


def fred(fetcher: CachedFetcher, series_id: str) -> pd.DataFrame:
    """One FRED series as date/value. Uses the official API when FRED_API_KEY is set (falls
    back to the CSV endpoint if the API fails), otherwise the fredgraph.csv endpoint."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    api_host = urlparse(FRED_API).netloc
    if key and fetcher._host_fails.get(api_host, 0) < fetcher.host_fail_limit:
        try:
            raw = fetcher.get(
                FRED_API,
                {"series_id": series_id, "api_key": key, "file_type": "json"},
                label=f"fred-api:{series_id}",
                validate=is_json,
                timeout=30,
            )
            return fred_api_frame(raw, series_id)
        except FetchError as e:
            if "api_key" in str(e):  # bad key: say so once, then use the CSV endpoint
                log.error("FRED_API_KEY was rejected (%s); using the CSV endpoint", str(e)[:200])
                fetcher._host_fails[api_host] = fetcher.host_fail_limit
            else:
                log.warning("FRED API %s failed (%s); trying the CSV endpoint", series_id, e)
    raw = fetcher.get(
        FRED_CSV,
        {"id": series_id},
        label=f"fred:{series_id}",
        headers=FRED_CSV_HEADERS,
        timeout=FRED_CSV_TIMEOUT,
    )
    return fred_csv_frame(raw, series_id)


def fred_api_frame(raw: bytes, series_id: str) -> pd.DataFrame:
    observations = json.loads(raw).get("observations")
    if observations is None:
        raise FetchError(f"FRED API {series_id}: no observations in the response")
    df = (
        pd.DataFrame(observations, columns=["date", "value"])
        if observations
        else pd.DataFrame(columns=["date", "value"])
    )
    df = df[["date", "value"]].astype({"date": str})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # FRED uses "." for NA
    return df.dropna()


def fred_csv_frame(raw: bytes, series_id: str) -> pd.DataFrame:
    head = raw[:40].lstrip(b"\xef\xbb\xbf").lower()
    if not (head.startswith(b"observation_date") or head.startswith(b"date")):
        raise FetchError(f"FRED {series_id}: not a CSV (series may not exist)")
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # FRED uses "." for NA
    return df.dropna()


def _annual(rows: pd.DataFrame) -> pd.Series:
    """Monthly (or weekly / daily) FRED values -> calendar-year means; a year counts when
    at least 11 months are there (October 2025 was not collected: federal shutdown)."""
    x = (
        pd.Series(
            pd.to_numeric(rows["value"], errors="coerce").to_numpy(),
            index=pd.to_datetime(rows["date"]),
        )
        .dropna()
        .resample("MS")
        .mean()
    )
    x = x.interpolate(limit=1, limit_area="inside")
    n = x.groupby(x.index.year).count()
    annual = x.groupby(x.index.year).mean()
    return annual[n >= 12]


def fred_annual_chained(
    fetcher: CachedFetcher, series_id: str, annual: pd.Series
) -> tuple[pd.DataFrame, int, float]:
    """A monthly FRED series as calendar-year means ("mean", with "size" = months), the
    last complete year it shares with `annual` (year -> value), and the factor that chains
    the series to `annual` in that year."""
    monthly = fred(fetcher, series_id)
    monthly["year"] = monthly["date"].str[:4].astype(int)
    annual_from_monthly = monthly.groupby("year")["value"].agg(["mean", "size"])
    base = int(
        max(
            y
            for y in annual.index
            if y in annual_from_monthly.index and annual_from_monthly.loc[y, "size"] == 12
        )
    )
    return annual_from_monthly, base, annual.loc[base] / annual_from_monthly.loc[base, "mean"]


WORLD_BANK_API = "https://api.worldbank.org/v2/country/{c}/indicator/{i}"


def worldbank(
    fetcher: CachedFetcher,
    indicator: str,
    iso3: list[str],
    since: int | None,
    sources: tuple[str | None, ...] = (None,),
) -> pd.DataFrame:
    last = None
    for source in sources:
        params = {"format": "json", "per_page": "20000"}
        if since:
            params["date"] = f"{since}:{datetime.now().year}"
        if source:
            params["source"] = source
        url = WORLD_BANK_API.format(c=";".join(iso3), i=indicator)
        try:
            document = json.loads(
                fetcher.get(
                    url,
                    params,
                    label=f"worldbank:{indicator}:{source}",
                    validate=is_json,
                    timeout=120,  # all countries at once: slow at times
                )
            )
        except FetchError as e:
            last = e
            continue
        if not isinstance(document, list) or len(document) < 2 or document[1] is None:
            last = FetchError(f"World Bank {indicator} source={source}: {str(document)[:200]}")
            continue
        rows = [
            {"iso3": record["countryiso3code"], "date": record["date"], "value": record["value"]}
            for record in document[1]
            if record.get("value") is not None
        ]
        if rows:
            return pd.DataFrame(rows)
        last = FetchError(f"World Bank {indicator}: no data")
    raise FetchError(str(last))


def worldbank_indicators(
    fetcher: CachedFetcher,
    indicators: dict[str, tuple[str, str]],
    iso3: list[str],
    since: int | None,
    sources: tuple[str | None, ...] = (None,),
) -> list[pd.DataFrame]:
    """Several World Bank indicators ({code: (statistic, unit)}) as rows with period,
    statistic, unit and series; one that fails is skipped (with a warning)."""
    parts = []
    for indicator, (statistic, unit) in indicators.items():
        try:
            rows = worldbank(fetcher, indicator, iso3, since, sources=sources)
        except FetchError as e:
            log.warning("WB %s skipped: %s", indicator, e)
            continue
        parts.append(
            rows.rename(columns={"date": "period"}).assign(
                statistic=statistic, unit=unit, series=indicator
            )
        )
    return parts


STATCAN_ZIP = "https://www150.statcan.gc.ca/n1/tbl/csv/{pid}-eng.zip"


STATCAN_STANDARD_COLUMNS = {
    "REF_DATE",
    "GEO",
    "DGUID",
    "UOM",
    "UOM_ID",
    "SCALAR_FACTOR",
    "SCALAR_ID",
    "VECTOR",
    "COORDINATE",
    "VALUE",
    "STATUS",
    "SYMBOL",
    "TERMINATED",
    "DECIMALS",
}


def statcan(
    fetcher: CachedFetcher,
    product_id: str,
    places: str | list[str] | None = "Canada",
    match: dict[str, str | list[str] | None] | None = None,
    since: int | None = None,
) -> pd.DataFrame:
    """Download a full StatCan table and filter it.

    `match` maps a keyword found in a dimension column's name (case-insensitive)
    to a substring (or list of substrings) its value must contain; None keeps all."""
    raw = fetcher.get(
        STATCAN_ZIP.format(pid=product_id),
        label=f"statcan:{product_id}",
        timeout=900,
        validate=is_zip,
    )
    match = match or {}
    place_list = [places] if isinstance(places, str) else places
    # Parsing a multi-million-row CSV costs 1-2 minutes even from cache: keep the
    # filtered result, keyed by the zip's content hash and the filters.
    key = hashlib.sha256(
        raw[: 1 << 20]
        + str(len(raw)).encode()
        + json.dumps([place_list, match, since], sort_keys=True, default=str).encode()
    ).hexdigest()[:24]
    filtered = fetcher.cache_folder / f"statcan_{product_id}_{key}.pkl"
    if filtered.exists() and not fetcher.refresh:
        return pd.read_pickle(filtered)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        name = next(
            n
            for n in archive.namelist()
            if n.lower().endswith(".csv") and "metadata" not in n.lower()
        )
        out = []
        with archive.open(name) as handle:
            for chunk in pd.read_csv(handle, dtype=str, chunksize=200_000, encoding="utf-8-sig"):
                if place_list is not None:
                    chunk = chunk[chunk["GEO"].isin(place_list)]
                if since:
                    chunk = chunk[
                        pd.to_numeric(chunk["REF_DATE"].str[:4], errors="coerce") >= since
                    ]
                dimensions = [
                    column for column in chunk.columns if column not in STATCAN_STANDARD_COLUMNS
                ]
                for keyword, want in match.items():
                    columns = [
                        column for column in dimensions if keyword.lower() in column.lower()
                    ]
                    if not columns:
                        raise FetchError(
                            f"StatCan {product_id}: no column matching '{keyword}' in {dimensions}"
                        )
                    if want is None:
                        continue
                    wants = [want] if isinstance(want, str) else want
                    values = chunk[columns[0]].str.lower()
                    keep = pd.Series(False, index=chunk.index)
                    for wanted in wants:
                        keep |= values.str.contains(wanted.lower(), regex=False, na=False)
                    chunk = chunk[keep]
                out.append(chunk)
    df = pd.concat(out, ignore_index=True)
    df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
    df.to_pickle(filtered)
    return df


def statcan_dimensions(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in STATCAN_STANDARD_COLUMNS]


def column_like(df: pd.DataFrame, *keywords: str) -> str | None:
    for keyword in keywords:
        for column in df.columns:
            if keyword.lower() in column.lower():
                return column
    return None


IMF_DATAMAPPER = "https://www.imf.org/external/datamapper/api/v1/"


def imf_publication_years(fetcher: CachedFetcher) -> dict[str, int]:
    """IMF DataMapper indicator -> the year of the edition it comes from (the "source" text,
    e.g. "World Economic Outlook (October 2026)"). The IMF's projections start in that year:
    an October edition has the year before as its last outturn."""
    document = json.loads(
        fetcher.get(IMF_DATAMAPPER + "indicators", label="imf:indicators", validate=is_json)
    )
    years = {}
    for code, description in (document.get("indicators") or {}).items():
        match = re.search(r"(19|20)\d{2}", str((description or {}).get("source") or ""))
        if match:
            years[code] = int(match.group(0))
    return years


def imf_datamapper(fetcher: CachedFetcher, indicator: str) -> pd.DataFrame:
    """One IMF DataMapper indicator for the covered countries as iso3 / period / value (the
    API returns every country, history and projections together)."""
    document = json.loads(
        fetcher.get(
            IMF_DATAMAPPER + indicator, label=f"imf:{indicator}", validate=is_json, timeout=120
        )
    )
    by_country = (document.get("values") or {}).get(indicator) or {}
    rows = [
        {"iso3": iso3, "period": str(year), "value": value}
        for iso3, by_year in by_country.items()
        if iso3 in COUNTRIES
        for year, value in by_year.items()
        if value is not None
    ]
    if not rows:
        raise FetchError(f"IMF DataMapper {indicator}: no rows for the covered countries")
    return pd.DataFrame(rows)
