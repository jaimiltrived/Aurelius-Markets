import hashlib
import json
import logging
import os
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from app.core.config import CACHE_DIR

logger = logging.getLogger(__name__)
_YF_OFFLINE_UNTIL: float = 0.0
_WRITE_LOCKS_GUARD = threading.Lock()
_WRITE_LOCKS: Dict[str, threading.Lock] = {}
_MEM_CACHE_LOCK = threading.Lock()
_MEM_MARKET_CACHE: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}
_MEM_CROSS_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_MEM_MARKET_TTL_SEC = 120.0


def _get_symbol_lock(ticker: str) -> threading.Lock:
    with _WRITE_LOCKS_GUARD:
        if ticker not in _WRITE_LOCKS:
            _WRITE_LOCKS[ticker] = threading.Lock()
        return _WRITE_LOCKS[ticker]


def _atomic_persist_cache(cache_path: Path, meta_path: Path, df: pd.DataFrame, meta: Dict[str, Any]) -> None:
    """Safely persist Parquet and JSON provenance sidecar atomically under concurrent writes."""
    tmp_pq = cache_path.with_name(f"{cache_path.name}.tmp.{uuid.uuid4().hex[:8]}")
    tmp_meta = meta_path.with_name(f"{meta_path.name}.tmp.{uuid.uuid4().hex[:8]}")
    df.to_parquet(tmp_pq)
    os.replace(tmp_pq, cache_path)
    tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp_meta, meta_path)


def _yahoo_reachable() -> bool:
    """Fast fail-fast DNS probe so offline runs don't stall on 50+ sequential curl timeouts."""
    global _YF_OFFLINE_UNTIL
    if not getattr(yf.download, "__module__", "").startswith("yfinance"):
        return True
    now = time.monotonic()
    if now < _YF_OFFLINE_UNTIL:
        return False
    try:
        socket.getaddrinfo("query2.finance.yahoo.com", 443)
        return True
    except OSError:
        _YF_OFFLINE_UNTIL = now + 30.0
        return False

_EXCHANGE_CLOSE_TZ: Dict[str, tuple[str, dt_time]] = {
    "INDIA": ("Asia/Kolkata", dt_time(15, 30)),
    "US": ("America/New_York", dt_time(16, 0)),
    "EUROPE": ("Europe/London", dt_time(16, 30)),
    "ASIA": ("Asia/Tokyo", dt_time(15, 0)),
}


def exchange_cutoff_utc(date_like: Any, exchange: str) -> datetime:
    """Convert an exchange session date into its real market-close UTC timestamp."""
    tz_name, close_t = _EXCHANGE_CLOSE_TZ.get(exchange, ("America/New_York", dt_time(16, 0)))
    session_date = pd.Timestamp(date_like).date()
    local_dt = datetime.combine(session_date, close_t, tzinfo=ZoneInfo(tz_name))
    return local_dt.astimezone(timezone.utc)


def next_exchange_session_utc(date_like: Any, exchange: str) -> datetime:
    """Compute the next weekday market-close UTC timestamp for the target exchange."""
    next_bday = pd.Timestamp(date_like) + pd.offsets.BDay(1)
    return exchange_cutoff_utc(next_bday, exchange)


@dataclass
class MarketSnapshot:
    symbol: str
    exchange: str
    as_of_timestamp: datetime
    data_cutoff_timestamp: datetime
    ingestion_timestamp: datetime
    adjusted: bool
    data_source: str  # "yahoo_finance_live" | "parquet_cache" | "synthetic_fallback"
    integrity_passed: bool
    integrity_warnings: list[str]
    raw_integrity_warnings: list[str] = field(default_factory=list)


def sanitize_ticker_for_filename(ticker: str) -> str:
    """Convert index/exchange symbols (e.g. ^GSPC, RELIANCE.NS) into safe filenames."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", ticker.upper().strip().replace("^", "IDX_"))


_INDIAN_INDEX_PREFIXES = ("^NSE", "^BSE", "^CNX", "^INDIAVIX", "^NSMIDCP", "^CRSLDX")


def infer_exchange(ticker: str) -> str:
    t = ticker.upper().strip()
    if t.endswith((".NS", ".BO", ".NSI", ".BSE")) or t.startswith(_INDIAN_INDEX_PREFIXES):
        return "INDIA"
    if t.endswith(".L") or t in {"^FTSE", "^GDAXI", "^FCHI"}:
        return "EUROPE"
    if t.endswith((".T", ".HK")) or t in {"^N225", "^HSI"}:
        return "ASIA"
    return "US"


def infer_currency(ticker: str) -> tuple[str, str]:
    """Return (currency_code, currency_symbol) based on exchange listing."""
    t = ticker.upper().strip()
    ex = infer_exchange(t)
    if ex == "INDIA":
        return "INR", "₹"
    if t.endswith(".L") or t == "^FTSE":
        return "GBP", "£"
    if t.endswith(".T") or t == "^N225":
        return "JPY", "¥"
    return "USD", "$"


def validate_ohlcv_integrity(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate OHLCV structural invariants:
    - Monotonic unique index
    - High >= Low
    - Low <= Close <= High (within 1e-6 float tolerance)
    - Positive prices and non-negative volume
    """
    warnings: list[str] = []
    if df.empty:
        return {"passed": False, "warnings": ["Empty OHLCV dataframe"], "duplicate_dates": 0}

    dup_count = int(df.index.duplicated().sum())
    if dup_count > 0:
        warnings.append(f"{dup_count} duplicate date rows detected")

    if not df.index.is_monotonic_increasing:
        warnings.append("Timestamps not monotonically increasing")

    bad_hl = int((df["High"] < df["Low"] - 1e-6).sum())
    if bad_hl > 0:
        warnings.append(f"{bad_hl} bars with High < Low")

    bad_close = int(((df["Close"] > df["High"] + 1e-4) | (df["Close"] < df["Low"] - 1e-4)).sum())
    if bad_close > 0:
        warnings.append(f"{bad_close} bars with Close outside [Low, High]")

    bad_prices = int(((df["Open"] <= 0) | (df["Close"] <= 0)).sum())
    if bad_prices > 0:
        warnings.append(f"{bad_prices} bars with non-positive prices")

    neg_vol = int((df["Volume"] < 0).sum())
    if neg_vol > 0:
        warnings.append(f"{neg_vol} bars with negative volume")

    return {
        "passed": len(warnings) == 0,
        "warnings": warnings,
        "duplicate_dates": dup_count,
    }


def _generate_synthetic_ohlcv(ticker: str, days: int = 1200) -> pd.DataFrame:
    """Deterministic fallback generator when offline or rate-limited."""
    seed = int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    end_date = datetime.now(timezone.utc).date()
    dates = pd.bdate_range(end=end_date, periods=days)

    returns = np.zeros(days)
    vol = 0.011
    drift = 0.0004
    for i in range(days):
        if i % 180 == 0 and i > 0:
            if rng.random() < 0.35:
                vol = 0.024
                drift = -0.0006
            else:
                vol = 0.010
                drift = 0.0005
        returns[i] = drift + vol * rng.standard_normal()

    base_price = 4500.0 if ticker.startswith("^") else 100.0
    close = base_price * np.exp(np.cumsum(returns))
    high = close * (1.0 + np.abs(rng.normal(0.004, 0.005, days)))
    low = close * (1.0 - np.abs(rng.normal(0.004, 0.005, days)))
    open_p = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.002, days))
    open_p[0] = close[0]
    high = np.maximum.reduce([open_p, close, high])
    low = np.minimum.reduce([open_p, close, low])
    volume = rng.integers(15_000_000, 85_000_000, size=days).astype(float)

    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


def fetch_market_data_with_meta(
    ticker: str,
    period: str = "5y",
    cache_ttl_hours: int = 4,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, str, MarketSnapshot]:
    """
    Fetch point-in-time adjusted daily OHLCV data for any stock, ETF, or market index,
    validate structural integrity BEFORE repair, preserve source provenance, and return
    (DataFrame, dataset_hash, MarketSnapshot). Synthetic data is NEVER written to the
    production Parquet cache and can never masquerade as real market data.
    """
    clean_ticker = ticker.upper().strip()
    safe_name = sanitize_ticker_for_filename(clean_ticker)
    cache_path: Path = CACHE_DIR / f"{safe_name}_{period}.parquet"
    meta_path: Path = cache_path.with_suffix(".meta.json")
    exchange = infer_exchange(clean_ticker)

    yf_unpatched = getattr(yf.download, "__module__", "").startswith("yfinance")
    mem_key = (str(CACHE_DIR), clean_ticker, period, int(cache_ttl_hours))
    if not force_refresh and yf_unpatched:
        with _MEM_CACHE_LOCK:
            mem_hit = _MEM_MARKET_CACHE.get(mem_key)
        if mem_hit is not None and (time.monotonic() - float(mem_hit["ts"])) < _MEM_MARKET_TTL_SEC:
            expected_mtime = mem_hit.get("mtime_ns")
            cur_mtime = cache_path.stat().st_mtime_ns if cache_path.exists() else None
            if expected_mtime == cur_mtime and mem_hit["snapshot"].data_source != "synthetic_fallback":
                return mem_hit["df"].copy(), mem_hit["hash"], mem_hit["snapshot"]

    df: pd.DataFrame | None = None
    stale_fallback_df: pd.DataFrame | None = None
    data_source = "yahoo_finance_live"
    raw_warnings: list[str] = []

    if cache_path.exists():
        cached_meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                cached_meta = {}

        # P0 Guard: Reject any cache entry marked as synthetic
        is_synthetic_cache = (
            cached_meta.get("data_source") == "synthetic_fallback"
            or bool(cached_meta.get("synthetic", False))
        )
        if not is_synthetic_cache:
            try:
                cand_df = pd.read_parquet(cache_path)
                mtime = datetime.fromtimestamp(cache_path.stat().st_mtime, tz=timezone.utc)
                is_fresh = datetime.now(timezone.utc) - mtime < timedelta(hours=cache_ttl_hours)
                if not force_refresh and is_fresh:
                    df = cand_df
                    data_source = "parquet_cache"
                    raw_warnings = list(cached_meta.get("raw_integrity_warnings", []))
                else:
                    stale_fallback_df = cand_df
            except Exception as exc:
                logger.warning("Failed to read parquet cache for %s: %s", clean_ticker, exc)

    if (df is None or df.empty) and (force_refresh or _yahoo_reachable()):
        try:
            raw = yf.download(clean_ticker, period=period, interval="1d", progress=False, auto_adjust=True)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if not raw.empty:
                raw_subset = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
                pre_repair = validate_ohlcv_integrity(raw_subset)
                raw_warnings.extend(pre_repair["warnings"])
                nan_rows = int(raw_subset.isna().any(axis=1).sum())
                if nan_rows > 0:
                    raw_warnings.append(f"Dropped {nan_rows} rows containing NaN OHLCV fields")
                raw_clean = raw_subset.dropna()
                if len(raw_clean) >= 60:
                    df = raw_clean
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    data_source = "yahoo_finance_live"
                    try:
                        with _get_symbol_lock(clean_ticker):
                            _atomic_persist_cache(
                                cache_path,
                                meta_path,
                                df,
                                {
                                    "ticker": clean_ticker,
                                    "exchange": exchange,
                                    "provider": "yahoo_finance",
                                    "data_source": "yahoo_finance_live",
                                    "synthetic": False,
                                    "adjusted": True,
                                    "revision_status": "exchange_adjusted_close",
                                    "provider_limitation": "Yahoo Finance auto_adjust=True corporate-action close",
                                    "raw_integrity_warnings": raw_warnings,
                                    "retrieval_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                                },
                            )
                    except Exception as exc:
                        logger.warning("Failed to persist market cache for %s: %s", clean_ticker, exc)
        except Exception as exc:
            logger.warning("yfinance download failed for %s: %s", clean_ticker, exc)

    if df is None or df.empty:
        try:
            from app.ml.data_providers import fetch_secondary_provider_ohlcv

            sec_res = fetch_secondary_provider_ohlcv(clean_ticker)
            if sec_res is not None and not sec_res.df.empty:
                raw_sec = sec_res.df[["Open", "High", "Low", "Close", "Volume"]].copy()
                pre_sec = validate_ohlcv_integrity(raw_sec)
                raw_warnings.extend(pre_sec["warnings"])
                raw_sec = raw_sec.dropna()
                if len(raw_sec) >= 30:
                    df = raw_sec
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    data_source = sec_res.data_source
                    try:
                        with _get_symbol_lock(clean_ticker):
                            _atomic_persist_cache(
                                cache_path,
                                meta_path,
                                df,
                                {
                                    "ticker": clean_ticker,
                                    "exchange": exchange,
                                    "provider": sec_res.provider_name,
                                    "data_source": sec_res.data_source,
                                    "synthetic": False,
                                    "adjusted": sec_res.adjusted,
                                    "publication_lag_days": sec_res.publication_lag_days,
                                    "revision_status": sec_res.revision_status,
                                    "provider_limitation": sec_res.provider_limitation,
                                    "retrieval_timestamp_utc": sec_res.retrieval_timestamp_utc,
                                    "raw_integrity_warnings": raw_warnings,
                                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                                },
                            )
                    except Exception as exc:
                        logger.warning("Failed to persist secondary cache for %s: %s", clean_ticker, exc)
        except Exception as exc:
            logger.debug("Secondary provider fallback skipped for %s: %s", clean_ticker, exc)

    if (df is None or df.empty) and stale_fallback_df is not None and not stale_fallback_df.empty:
        df = stale_fallback_df
        data_source = "stale_parquet_cache"
        raw_warnings.append("Live feed unavailable; serving last verified real market cache")

    if df is None or df.empty:
        logger.info("Using in-memory synthetic fallback for %s (never cached as real data)", clean_ticker)
        df = _generate_synthetic_ohlcv(clean_ticker)
        data_source = "synthetic_fallback"
        raw_warnings.append("Synthetic fallback data generated; unverified for live trading signals")
    elif data_source in {"parquet_cache", "stale_parquet_cache"} and not raw_warnings:
        pre_cache = validate_ohlcv_integrity(df)
        raw_warnings.extend(pre_cache["warnings"])

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    # Enforce OHLCV bounds after corporate-action adjustments
    df["High"] = np.maximum.reduce([df["Open"], df["Close"], df["High"]])
    df["Low"] = np.minimum.reduce([df["Open"], df["Close"], df["Low"]])
    df["Volume"] = df["Volume"].clip(lower=0.0)

    integrity = validate_ohlcv_integrity(df)
    all_warnings = list(dict.fromkeys(raw_warnings + integrity["warnings"]))
    cutoff_ts = exchange_cutoff_utc(df.index[-1], exchange)
    now_utc = datetime.now(timezone.utc)

    # Fast deterministic hash over complete normalized dataset + provenance metadata (avoids slow CSV serialization)
    full_bytes = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    meta_prefix = f"{clean_ticker}:{exchange}:{data_source}:adj=True:v2:{len(df)}:".encode("utf-8")
    dataset_hash = hashlib.sha256(meta_prefix + full_bytes).hexdigest()[:16]

    snapshot = MarketSnapshot(
        symbol=clean_ticker,
        exchange=exchange,
        as_of_timestamp=now_utc,
        data_cutoff_timestamp=cutoff_ts,
        ingestion_timestamp=now_utc,
        adjusted=True,
        data_source=data_source,
        integrity_passed=integrity["passed"] and data_source != "synthetic_fallback",
        integrity_warnings=all_warnings,
        raw_integrity_warnings=raw_warnings,
    )
    if data_source != "synthetic_fallback" and yf_unpatched:
        with _MEM_CACHE_LOCK:
            _MEM_MARKET_CACHE[mem_key] = {
                "ts": time.monotonic(),
                "mtime_ns": cache_path.stat().st_mtime_ns if cache_path.exists() else None,
                "df": df.copy(),
                "hash": dataset_hash,
                "snapshot": snapshot,
            }
            _MEM_CROSS_CACHE.clear() if clean_ticker in {"SPY", "^VIX", "^TNX", "HYG", "IEF"} and force_refresh else None
    return df, dataset_hash, snapshot


def fetch_market_data(
    ticker: str,
    period: str = "5y",
    cache_ttl_hours: int = 4,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, str]:
    df, dataset_hash, _ = fetch_market_data_with_meta(
        ticker=ticker,
        period=period,
        cache_ttl_hours=cache_ttl_hours,
        force_refresh=force_refresh,
    )
    return df, dataset_hash


def fetch_vix_series(period: str = "5y") -> pd.Series:
    """Fetch VIX index close series as macro volatility proxy."""
    try:
        vix_df, _ = fetch_market_data("^VIX", period=period)
        return vix_df["Close"].rename("vix_close")
    except Exception:
        return pd.Series(dtype=float, name="vix_close")


def fetch_cross_asset_context(period: str = "5y") -> Dict[str, pd.Series]:
    """
    Fetch cross-asset benchmark & macro series (SPY equity beta, ^VIX volatility,
    ^TNX 10Y Treasury yield, HYG/IEF credit spread proxies) with local & RAM caching.
    """
    yf_unpatched = getattr(yf.download, "__module__", "").startswith("yfinance")
    ck = (str(CACHE_DIR), period)
    if yf_unpatched:
        with _MEM_CACHE_LOCK:
            hit = _MEM_CROSS_CACHE.get(ck)
        if hit is not None and (time.monotonic() - float(hit["ts"])) < _MEM_MARKET_TTL_SEC:
            return {k: s.copy() for k, s in hit["data"].items()}

    from concurrent.futures import ThreadPoolExecutor

    targets = [("spy", "SPY"), ("vix", "^VIX"), ("tnx", "^TNX"), ("hyg", "HYG"), ("ief", "IEF")]
    context: Dict[str, pd.Series] = {}

    def _load_one(item: tuple[str, str]) -> tuple[str, pd.Series]:
        key, sym = item
        try:
            cdf, _ = fetch_market_data(sym, period=period)
            return key, cdf["Close"].rename(key)
        except Exception:
            return key, pd.Series(dtype=float, name=key)

    with ThreadPoolExecutor(max_workers=5) as pool:
        for key, series in pool.map(_load_one, targets):
            context[key] = series

    if yf_unpatched:
        with _MEM_CACHE_LOCK:
            _MEM_CROSS_CACHE[ck] = {"ts": time.monotonic(), "data": {k: s.copy() for k, s in context.items()}}
    return context
