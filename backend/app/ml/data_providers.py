from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import io
import logging
import socket
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

_DNS_LOCK = threading.Lock()
_DNS_CACHE: Dict[str, tuple[float, bool]] = {}


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ProviderResult:
    provider_name: str
    data_source: str
    df: pd.DataFrame
    latency_ms: float
    publication_lag_days: int = 0
    adjusted: bool = True
    retrieval_timestamp_utc: str = field(default_factory=_utc_iso_now)
    revision_status: str = "final_or_market_close"
    provider_limitation: str = ""
    notes: str = ""
    raw_warnings: Optional[List[str]] = None


_PROVIDER_HOSTS: List[Dict[str, Any]] = [
    {
        "provider_id": "yahoo_finance",
        "name": "Yahoo Finance (OHLCV & Yields)",
        "host": "query2.finance.yahoo.com",
        "asset_classes": ["equity", "index", "forex", "commodity", "crypto", "fixed_income"],
        "auth_required": False,
        "limitation": "Unofficial feed; dividend/split auto-adjustment via auto_adjust=True.",
    },
    {
        "provider_id": "stooq_csv",
        "name": "Stooq Daily CSV Feed",
        "host": "stooq.com",
        "asset_classes": ["equity", "index", "forex", "commodity"],
        "auth_required": False,
        "limitation": "Daily EOD CSV proxy; adjustment rules vary by market; verify vs primary exchange.",
    },
    {
        "provider_id": "frankfurter_fx",
        "name": "Frankfurter ECB Reference FX",
        "host": "api.frankfurter.app",
        "asset_classes": ["forex"],
        "auth_required": False,
        "limitation": "ECB daily reference mid-rates (~16:00 CET); NOT executable interbank FX quotes.",
    },
    {
        "provider_id": "coingecko_crypto",
        "name": "CoinGecko Spot Crypto API",
        "host": "api.coingecko.com",
        "asset_classes": ["crypto"],
        "auth_required": False,
        "limitation": "Spot composite daily proxy (~00:00 UTC); free-tier rate limits apply.",
    },
    {
        "provider_id": "fred_macro",
        "name": "St. Louis Fed FRED Macro CSV",
        "host": "fred.stlouisfed.org",
        "asset_classes": ["fixed_income", "macro"],
        "auth_required": False,
        "limitation": "fredgraph.csv reflects latest revised observations, not ALFRED unrevised real-time vintages.",
    },
]

_STOOQ_MAP: Dict[str, str] = {
    "SPY": "spy.us",
    "QQQ": "qqq.us",
    "NVDA": "nvda.us",
    "AAPL": "aapl.us",
    "MSFT": "msft.us",
    "TSLA": "tsla.us",
    "^GSPC": "^spx",
    "^IXIC": "^ndq",
    "^DJI": "^dji",
    "USDINR=X": "usdinr",
    "EURUSD=X": "eurusd",
    "GBPUSD=X": "gbpusd",
    "USDJPY=X": "usdjpy",
    "GC=F": "xauusd",
    "SI=F": "xagusd",
    "CL=F": "cl.f",
}

_COINGECKO_MAP: Dict[str, str] = {
    "BTC-USD": "bitcoin",
    "ETH-USD": "ethereum",
    "SOL-USD": "solana",
}

FRED_MACRO_META: Dict[str, Dict[str, Any]] = {
    "CPIAUCSL": {"name": "US Consumer Price Index (All Urban)", "lag_days": 13, "schedule": "BLS_CPI_MIDMONTH", "unit": "Index 1982-84=100"},
    "UNRATE": {"name": "US Unemployment Rate (%)", "lag_days": 7, "schedule": "BLS_FIRST_FRIDAY", "unit": "Percent"},
    "FEDFUNDS": {"name": "Effective Federal Funds Rate (%)", "lag_days": 5, "schedule": "FIXED_LAG", "unit": "Percent"},
    "T10Y2Y": {"name": "10Y-2Y Treasury Yield Spread (%)", "lag_days": 1, "schedule": "FIXED_LAG", "unit": "Percentage Points"},
    "DGS10": {"name": "10Y US Treasury Constant Maturity Yield (%)", "lag_days": 1, "schedule": "FIXED_LAG", "unit": "Percent"},
    "DEXINUS": {"name": "USD/INR Reference Spot (FRED)", "lag_days": 2, "schedule": "FIXED_LAG", "unit": "INR per USD"},
}


def _host_reachable(host: str, ttl_sec: float = 30.0) -> bool:
    """Thread-safe TTL-cached DNS reachability check preventing offline timeout stalls."""
    now = time.monotonic()
    with _DNS_LOCK:
        cached = _DNS_CACHE.get(host)
        if cached is not None and (now - cached[0]) < ttl_sec:
            return cached[1]
    try:
        socket.getaddrinfo(host, 443)
        ok = True
    except OSError:
        ok = False
    with _DNS_LOCK:
        _DNS_CACHE[host] = (now, ok)
    return ok


def _http_get_with_retry(url: str, timeout: float = 6.0, max_retries: int = 2) -> Optional[httpx.Response]:
    """
    Execute HTTP GET with explicit retry/backoff on transient 429 rate limits, 5xx errors, or timeouts.
    """
    backoffs = [0.25, 0.65]
    with httpx.Client(timeout=timeout) as client:
        for attempt in range(max_retries + 1):
            try:
                resp = client.get(url)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_retries:
                    time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                    continue
                resp.raise_for_status()
                return resp
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt < max_retries:
                    time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                    continue
                logger.debug("Provider HTTP request failed after retries (%s): %s", url, exc)
                return None
    return None


def compute_macro_release_date(obs_date: pd.Timestamp, schedule: str, lag_days: int) -> pd.Timestamp:
    """
    Compute realistic point-in-time economic release availability date from reference `obs_date`:
    - BLS_CPI_MIDMONTH: reference month-end + 13 calendar days (~13th of following month; avoids premature 30d leak from 1st of month).
    - BLS_FIRST_FRIDAY: first Friday strictly after reference month-end.
    - FIXED_LAG: obs_date + lag_days.
    """
    dt = pd.Timestamp(obs_date).normalize()
    if schedule == "BLS_CPI_MIDMONTH":
        month_end = dt + pd.offsets.MonthEnd(0)
        return month_end + pd.Timedelta(days=13)
    if schedule == "BLS_FIRST_FRIDAY":
        month_end = dt + pd.offsets.MonthEnd(0)
        candidate = month_end + pd.Timedelta(days=1)
        while candidate.weekday() != 4:  # 4 == Friday
            candidate += pd.Timedelta(days=1)
        return candidate
    return dt + pd.Timedelta(days=int(lag_days))


def check_all_providers_health() -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []
    for p in _PROVIDER_HOSTS:
        t0 = time.perf_counter()
        ok = _host_reachable(p["host"])
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        reports.append(
            {
                "provider_id": p["provider_id"],
                "name": p["name"],
                "status": "ONLINE" if ok else "OFFLINE_UNREACHABLE",
                "reachable": ok,
                "probe_latency_ms": ms,
                "asset_classes": p["asset_classes"],
                "auth_required": p["auth_required"],
                "limitation": p["limitation"],
            }
        )
    return reports


def fetch_stooq_csv(symbol: str) -> Optional[ProviderResult]:
    stooq_sym = _STOOQ_MAP.get(symbol.upper().strip())
    if not stooq_sym:
        return None
    t0 = time.perf_counter()
    url = f"https://stooq.com/q/d/l/?s={stooq_sym}&i=d"
    resp = _http_get_with_retry(url)
    if resp is None:
        return None
    df = pd.read_csv(io.StringIO(resp.text))
    if df.empty or "Date" not in df.columns or "Close" not in df.columns:
        return None
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    for col in ("Open", "High", "Low", "Close"):
        if col not in df.columns:
            df[col] = df["Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    out = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna(subset=["Close"])
    if len(out) < 30:
        return None
    return ProviderResult(
        provider_name="stooq_csv",
        data_source="stooq_csv_live",
        df=out,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        adjusted=False,
        revision_status="exchange_eod_unadjusted_or_partial",
        provider_limitation="Stooq daily CSV feed; corporate action adjustment differs from Yahoo auto_adjust=True.",
        notes=f"Secondary OHLCV via Stooq ({stooq_sym})",
    )


def fetch_frankfurter_fx(symbol: str, days: int = 1825) -> Optional[ProviderResult]:
    clean = symbol.upper().strip()
    if not clean.endswith("=X") or len(clean) < 7:
        return None
    base_ccy = clean[:3]
    quote_ccy = clean[3:6]
    start_dt = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    url = f"https://api.frankfurter.app/{start_dt}..?from={base_ccy}&to={quote_ccy}"
    t0 = time.perf_counter()
    resp = _http_get_with_retry(url)
    if resp is None:
        return None
    payload = resp.json()
    rates = payload.get("rates") or {}
    rows = [
        {"Date": pd.Timestamp(dt_str), "Close": float(val_dict[quote_ccy])}
        for dt_str, val_dict in rates.items()
        if isinstance(val_dict, dict) and quote_ccy in val_dict
    ]
    if len(rows) < 30:
        return None
    df = pd.DataFrame(rows).set_index("Date").sort_index()
    df["Open"] = df["Close"]
    df["High"] = df["Close"]
    df["Low"] = df["Close"]
    df["Volume"] = 0.0
    return ProviderResult(
        provider_name="frankfurter_fx",
        data_source="frankfurter_ecb_live",
        df=df[["Open", "High", "Low", "Close", "Volume"]],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        publication_lag_days=1,
        adjusted=False,
        revision_status="ecb_official_reference",
        provider_limitation="Frankfurter ECB rates are daily reference mid-rates (~16:00 CET), not executable FX quotes.",
        notes=f"ECB daily FX reference rate {base_ccy}/{quote_ccy}",
    )


def fetch_coingecko_crypto(symbol: str) -> Optional[ProviderResult]:
    cg_id = _COINGECKO_MAP.get(symbol.upper().strip())
    if not cg_id:
        return None
    url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart?vs_currency=usd&days=365&interval=daily"
    t0 = time.perf_counter()
    resp = _http_get_with_retry(url)
    if resp is None:
        return None
    payload = resp.json()
    prices = payload.get("prices") or []
    vols = payload.get("total_volumes") or []
    if len(prices) < 30:
        return None
    vol_map = {int(v[0]): float(v[1]) for v in vols if len(v) >= 2}
    rows = []
    for ts_ms, px in prices:
        dt = pd.Timestamp(int(ts_ms), unit="ms").normalize()
        rows.append({"Date": dt, "Close": float(px), "Volume": vol_map.get(int(ts_ms), 0.0)})
    df = pd.DataFrame(rows).drop_duplicates(subset=["Date"], keep="last").set_index("Date").sort_index()
    df["Open"] = df["Close"].shift(1).fillna(df["Close"])
    df["High"] = df[["Open", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "Close"]].min(axis=1)
    return ProviderResult(
        provider_name="coingecko_crypto",
        data_source="coingecko_live",
        df=df[["Open", "High", "Low", "Close", "Volume"]],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        adjusted=False,
        revision_status="spot_composite_close",
        provider_limitation="CoinGecko spot composite daily close (~00:00 UTC); subject to free-tier rate limits.",
        notes=f"CoinGecko spot daily close for {cg_id}",
    )


def fetch_fred_macro(series_id: str) -> Optional[ProviderResult]:
    sid = series_id.upper().strip()
    if sid not in FRED_MACRO_META:
        return None
    meta = FRED_MACRO_META[sid]
    lag_days = int(meta["lag_days"])
    schedule = str(meta.get("schedule", "FIXED_LAG"))
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    t0 = time.perf_counter()
    resp = _http_get_with_retry(url)
    if resp is None:
        return None
    raw = pd.read_csv(io.StringIO(resp.text))
    if raw.empty or len(raw.columns) < 2:
        return None
    date_col, val_col = raw.columns[0], raw.columns[1]
    raw[date_col] = pd.to_datetime(raw[date_col])
    raw[val_col] = pd.to_numeric(raw[val_col], errors="coerce")
    raw = raw.dropna(subset=[val_col]).copy()
    if len(raw) < 24:
        return None

    # Release-calendar-aware PIT availability date (observation_date != publication_date)
    raw["available_date"] = [compute_macro_release_date(dt, schedule, lag_days) for dt in raw[date_col]]
    series = raw.set_index("available_date")[val_col].sort_index()
    series = series[~series.index.duplicated(keep="last")]
    end_dt = pd.Timestamp.now().normalize()
    start_dt = max(series.index[0], end_dt - pd.DateOffset(years=5))
    b_idx = pd.bdate_range(start=start_dt, end=end_dt)
    aligned = series.reindex(series.index.union(b_idx)).ffill().reindex(b_idx).dropna()
    if len(aligned) < 30:
        return None
    df = pd.DataFrame(
        {
            "Open": aligned.values,
            "High": aligned.values,
            "Low": aligned.values,
            "Close": aligned.values,
            "Volume": 0.0,
        },
        index=aligned.index,
    )
    return ProviderResult(
        provider_name="fred_macro",
        data_source="fred_macro_live",
        df=df,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        publication_lag_days=lag_days,
        adjusted=False,
        revision_status="revised_latest_vintage_warning",
        provider_limitation=(
            f"FRED fredgraph.csv serves latest revised values (not ALFRED unrevised vintage); "
            f"observations shifted to {schedule} release calendar."
        ),
        notes=f"{meta['name']} ({meta['unit']}, release={schedule})",
    )


def fetch_secondary_provider_ohlcv(symbol: str) -> Optional[ProviderResult]:
    """
    Attempt asset-appropriate secondary market data providers only when DNS is reachable.
    Fast-fails instantaneously via TTL-cached DNS checks when offline.
    """
    clean = symbol.upper().strip()
    if clean in FRED_MACRO_META and _host_reachable("fred.stlouisfed.org"):
        res = fetch_fred_macro(clean)
        if res is not None:
            return res

    if clean.endswith("=X") and _host_reachable("api.frankfurter.app"):
        res = fetch_frankfurter_fx(clean)
        if res is not None:
            return res

    if clean in _COINGECKO_MAP and _host_reachable("api.coingecko.com"):
        res = fetch_coingecko_crypto(clean)
        if res is not None:
            return res

    if clean in _STOOQ_MAP and _host_reachable("stooq.com"):
        res = fetch_stooq_csv(clean)
        if res is not None:
            return res

    return None
