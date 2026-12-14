import json
from dataclasses import asdict, dataclass
from datetime import datetime, time as dt_time, timedelta, timezone
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from app.core.config import CACHE_DIR
from app.ml.data_pipeline import (
    MarketSnapshot,
    _yahoo_reachable,
    exchange_cutoff_utc,
    fetch_market_data_with_meta,
    infer_currency,
    infer_exchange,
    sanitize_ticker_for_filename,
)
from app.ml.symbol_search import normalize_ticker_input


ASSET_CLASS_HORIZONS: Dict[str, int] = {
    "1D": 1,
    "5D": 5,
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "1Y": 252,
}

ETF_SYMBOLS: frozenset[str] = frozenset(
    {
        "SPY",
        "QQQ",
        "DIA",
        "IWM",
        "IEF",
        "HYG",
        "TLT",
        "TIP",
        "VTI",
        "VOO",
        "NIFTYBEES.NS",
        "BANKBEES.NS",
    }
)

_CANONICAL_CACHE_ALIASES: Dict[str, str] = {
    "M_M.NS": "M&M.NS",
    "MM.NS": "M&M.NS",
}


def is_etf_symbol(symbol: str) -> bool:
    return (symbol or "").upper().strip() in ETF_SYMBOLS


def canonicalize_equity_symbol(raw_symbol: str) -> str:
    s = (raw_symbol or "").upper().strip()
    if s in _CANONICAL_CACHE_ALIASES:
        return _CANONICAL_CACHE_ALIASES[s]
    return s


@dataclass(frozen=True)
class AssetAdapterSpec:
    instrument_id: str
    canonical_symbol: str
    display_name: str
    asset_class: str  # equity | index | forex | commodity | crypto | fixed_income | macro
    quote_currency: str
    currency_symbol: str
    exchange_or_source: str
    trading_calendar: str  # MON_FRI_SESSION | FX_24X5 | CRYPTO_24X7
    timezone: str
    data_frequency: str
    corporate_action_or_roll_treatment: str
    minimum_history_bars: int = 90
    publication_lag_days: int = 0


_UNIVERSAL_CATALOG: List[AssetAdapterSpec] = [
    # Equities (US & India)
    AssetAdapterSpec("EQ:SPY", "SPY", "SPDR S&P 500 ETF Trust", "equity", "USD", "$", "NYSE Arca", "MON_FRI_SESSION", "America/New_York", "1d", "Split & dividend adjusted close (Yahoo auto_adjust=True)"),
    AssetAdapterSpec("EQ:QQQ", "QQQ", "Invesco QQQ Trust", "equity", "USD", "$", "NASDAQ", "MON_FRI_SESSION", "America/New_York", "1d", "Split & dividend adjusted close (Yahoo auto_adjust=True)"),
    AssetAdapterSpec("EQ:NVDA", "NVDA", "NVIDIA Corporation", "equity", "USD", "$", "NASDAQ", "MON_FRI_SESSION", "America/New_York", "1d", "Split & dividend adjusted close (Yahoo auto_adjust=True)"),
    AssetAdapterSpec("EQ:AAPL", "AAPL", "Apple Inc.", "equity", "USD", "$", "NASDAQ", "MON_FRI_SESSION", "America/New_York", "1d", "Split & dividend adjusted close (Yahoo auto_adjust=True)"),
    AssetAdapterSpec("EQ:RELIANCE.NS", "RELIANCE.NS", "Reliance Industries Ltd.", "equity", "INR", "₹", "NSE India", "MON_FRI_SESSION", "Asia/Kolkata", "1d", "Split & dividend adjusted close (Yahoo auto_adjust=True)"),
    AssetAdapterSpec("EQ:TCS.NS", "TCS.NS", "Tata Consultancy Services Ltd.", "equity", "INR", "₹", "NSE India", "MON_FRI_SESSION", "Asia/Kolkata", "1d", "Split & dividend adjusted close (Yahoo auto_adjust=True)"),
    AssetAdapterSpec("EQ:HDFCBANK.NS", "HDFCBANK.NS", "HDFC Bank Ltd.", "equity", "INR", "₹", "NSE India", "MON_FRI_SESSION", "Asia/Kolkata", "1d", "Split & dividend adjusted close (Yahoo auto_adjust=True)"),
    # Indices
    AssetAdapterSpec("IDX:^NSEI", "^NSEI", "NIFTY 50 Index", "index", "INR", "₹", "NSE India", "MON_FRI_SESSION", "Asia/Kolkata", "1d", "Price return index; constituent rebalances handled by exchange"),
    AssetAdapterSpec("IDX:^BSESN", "^BSESN", "BSE SENSEX Index", "index", "INR", "₹", "BSE India", "MON_FRI_SESSION", "Asia/Kolkata", "1d", "Price return index; constituent rebalances handled by exchange"),
    AssetAdapterSpec("IDX:^GSPC", "^GSPC", "S&P 500 Index", "index", "USD", "$", "S&P Dow Jones", "MON_FRI_SESSION", "America/New_York", "1d", "Price return index; constituent rebalances handled by index provider"),
    AssetAdapterSpec("IDX:^IXIC", "^IXIC", "NASDAQ Composite", "index", "USD", "$", "NASDAQ", "MON_FRI_SESSION", "America/New_York", "1d", "Price return index"),
    # Forex
    AssetAdapterSpec("FX:USDINR=X", "USDINR=X", "USD / INR Spot FX", "forex", "INR", "₹", "Global FX Interbank", "FX_24X5", "UTC", "1d", "Spot mid-rate proxy (21:00/22:00 UTC daily snapshot); zero-volume normalized"),
    AssetAdapterSpec("FX:EURUSD=X", "EURUSD=X", "EUR / USD Spot FX", "forex", "USD", "$", "Global FX Interbank", "FX_24X5", "UTC", "1d", "Spot mid-rate proxy; zero-volume normalized"),
    AssetAdapterSpec("FX:GBPUSD=X", "GBPUSD=X", "GBP / USD Spot FX", "forex", "USD", "$", "Global FX Interbank", "FX_24X5", "UTC", "1d", "Spot mid-rate proxy; zero-volume normalized"),
    AssetAdapterSpec("FX:USDJPY=X", "USDJPY=X", "USD / JPY Spot FX", "forex", "JPY", "¥", "Global FX Interbank", "FX_24X5", "UTC", "1d", "Spot mid-rate proxy; zero-volume normalized"),
    # Commodities
    AssetAdapterSpec("COM:GC=F", "GC=F", "COMEX Gold Futures", "commodity", "USD", "$", "CME COMEX", "MON_FRI_SESSION", "America/New_York", "1d", "Continuous front-month futures roll proxy; excludes physical storage carry"),
    AssetAdapterSpec("COM:SI=F", "SI=F", "COMEX Silver Futures", "commodity", "USD", "$", "CME COMEX", "MON_FRI_SESSION", "America/New_York", "1d", "Continuous front-month futures roll proxy"),
    AssetAdapterSpec("COM:CL=F", "CL=F", "WTI Crude Oil Futures", "commodity", "USD", "$", "CME NYMEX", "MON_FRI_SESSION", "America/New_York", "1d", "Continuous front-month futures roll proxy; sensitive to roll yield"),
    AssetAdapterSpec("COM:BZ=F", "BZ=F", "Brent Crude Oil Futures", "commodity", "USD", "$", "ICE Futures", "MON_FRI_SESSION", "Europe/London", "1d", "Continuous front-month futures roll proxy"),
    # Cryptocurrencies
    AssetAdapterSpec("CRY:BTC-USD", "BTC-USD", "Bitcoin (BTC / USD)", "crypto", "USD", "$", "Composite Spot", "CRYPTO_24X7", "UTC", "1d", "24x7 UTC daily midnight close; no weekend session halts"),
    AssetAdapterSpec("CRY:ETH-USD", "ETH-USD", "Ethereum (ETH / USD)", "crypto", "USD", "$", "Composite Spot", "CRYPTO_24X7", "UTC", "1d", "24x7 UTC daily midnight close; no weekend session halts"),
    AssetAdapterSpec("CRY:SOL-USD", "SOL-USD", "Solana (SOL / USD)", "crypto", "USD", "$", "Composite Spot", "CRYPTO_24X7", "UTC", "1d", "24x7 UTC daily midnight close; shorter listing coverage window"),
    # Fixed Income & Yields
    AssetAdapterSpec("FI:^TNX", "^TNX", "US 10-Year Treasury Yield (%)", "fixed_income", "USD", "%", "CBOE / US Treasury", "MON_FRI_SESSION", "America/New_York", "1d", "Quoted in yield percentage points (e.g. 4.20 = 4.20% p.a.), not bond price"),
    AssetAdapterSpec("FI:^TYX", "^TYX", "US 30-Year Treasury Yield (%)", "fixed_income", "USD", "%", "CBOE / US Treasury", "MON_FRI_SESSION", "America/New_York", "1d", "Quoted in yield percentage points"),
    AssetAdapterSpec("FI:IEF", "IEF", "iShares 7-10Y Treasury Bond ETF", "fixed_income", "USD", "$", "NASDAQ", "MON_FRI_SESSION", "America/New_York", "1d", "Dividend/coupon adjusted total-return ETF proxy"),
    AssetAdapterSpec("FI:HYG", "HYG", "iShares High Yield Corporate Bond ETF", "fixed_income", "USD", "$", "NYSE Arca", "MON_FRI_SESSION", "America/New_York", "1d", "Distribution-adjusted high-yield credit ETF proxy"),
    AssetAdapterSpec("FI:TLT", "TLT", "iShares 20+ Year Treasury Bond ETF", "fixed_income", "USD", "$", "NASDAQ", "MON_FRI_SESSION", "America/New_York", "1d", "Distribution-adjusted long duration Treasury proxy"),
    # Macroeconomic Proxies
    AssetAdapterSpec("MAC:^VIX", "^VIX", "CBOE Implied Volatility Regime Index", "macro", "USD", "pts", "CBOE", "MON_FRI_SESSION", "America/New_York", "1d", "Implied 30-day volatility index level proxy"),
    AssetAdapterSpec("MAC:TIP", "TIP", "iShares TIPS Inflation-Linked Bond Proxy", "macro", "USD", "$", "NYSE Arca", "MON_FRI_SESSION", "America/New_York", "1d", "Market-implied CPI inflation protection proxy (not official BLS lagged CPI release)"),
    AssetAdapterSpec("MAC:CPIAUCSL", "CPIAUCSL", "US CPI All Urban Consumers (FRED)", "macro", "USD", "idx", "St. Louis Fed FRED", "MON_FRI_SESSION", "America/New_York", "1d", "Official BLS CPI index released ~13d after month-end via FRED revised series", publication_lag_days=13),
    AssetAdapterSpec("MAC:UNRATE", "UNRATE", "US Unemployment Rate % (FRED)", "macro", "USD", "%", "St. Louis Fed FRED", "MON_FRI_SESSION", "America/New_York", "1d", "Monthly BLS unemployment rate released first Friday after month-end", publication_lag_days=7),
    AssetAdapterSpec("MAC:FEDFUNDS", "FEDFUNDS", "Effective Federal Funds Rate % (FRED)", "macro", "USD", "%", "St. Louis Fed FRED", "MON_FRI_SESSION", "America/New_York", "1d", "Federal Reserve policy rate series (+5d lag)", publication_lag_days=5),
    AssetAdapterSpec("MAC:T10Y2Y", "T10Y2Y", "10Y-2Y Treasury Yield Curve Spread (FRED)", "macro", "USD", "%", "St. Louis Fed FRED", "MON_FRI_SESSION", "America/New_York", "1d", "Daily Treasury yield curve slope (+1d settlement lag)", publication_lag_days=1),
    AssetAdapterSpec("FI:DGS10", "DGS10", "US 10Y Constant Maturity Yield (FRED)", "fixed_income", "USD", "%", "St. Louis Fed FRED", "MON_FRI_SESSION", "America/New_York", "1d", "Daily constant maturity Treasury yield (+1d lag)", publication_lag_days=1),
]

_CATALOG_BY_SYMBOL: Dict[str, AssetAdapterSpec] = {s.canonical_symbol: s for s in _UNIVERSAL_CATALOG}

_UNIVERSAL_ALIASES: Dict[str, str] = {
    "USD/INR": "USDINR=X",
    "USDINR": "USDINR=X",
    "INR=X": "USDINR=X",
    "EUR/USD": "EURUSD=X",
    "EURUSD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "USDJPY": "USDJPY=X",
    "GOLD": "GC=F",
    "XAU": "GC=F",
    "XAUUSD": "GC=F",
    "SILVER": "SI=F",
    "XAG": "SI=F",
    "CRUDE": "CL=F",
    "WTI": "CL=F",
    "OIL": "CL=F",
    "CRUDE OIL": "CL=F",
    "BRENT": "BZ=F",
    "BTC": "BTC-USD",
    "BITCOIN": "BTC-USD",
    "ETH": "ETH-USD",
    "ETHEREUM": "ETH-USD",
    "SOL": "SOL-USD",
    "SOLANA": "SOL-USD",
    "US10Y": "^TNX",
    "10Y YIELD": "^TNX",
    "TNX": "^TNX",
    "US30Y": "^TYX",
    "TREASURY": "IEF",
    "INFLATION": "TIP",
    "CPI": "CPIAUCSL",
    "CPIAUCSL": "CPIAUCSL",
    "UNRATE": "UNRATE",
    "UNEMPLOYMENT": "UNRATE",
    "FEDFUNDS": "FEDFUNDS",
    "T10Y2Y": "T10Y2Y",
    "YIELD CURVE": "T10Y2Y",
    "DGS10": "DGS10",
    "CPI PROXY": "TIP",
    "VIX": "^VIX",
}


def resolve_universal_adapter(raw_query: str) -> AssetAdapterSpec:
    """
    Resolve any raw ticker or natural asset alias into a strongly typed AssetAdapterSpec
    with explicit asset class, trading calendar, timezone, and corporate-action/roll metadata.
    """
    q = (raw_query or "").upper().strip()
    mapped = _UNIVERSAL_ALIASES.get(q)
    if mapped and mapped in _CATALOG_BY_SYMBOL:
        return _CATALOG_BY_SYMBOL[mapped]

    if q in _CATALOG_BY_SYMBOL:
        return _CATALOG_BY_SYMBOL[q]

    # Reject sanitized FX filenames (e.g. INRUSD_X) from misclassifying as equities
    if q.endswith("=X") or q.endswith("_X"):
        norm_fx = q[:-2] + "=X" if q.endswith("_X") else q
        quote_ccy = norm_fx[3:6] if len(norm_fx) >= 6 else "USD"
        sym_ccy = "₹" if quote_ccy == "INR" else "¥" if quote_ccy == "JPY" else "£" if quote_ccy == "GBP" else "$"
        return AssetAdapterSpec(
            f"FX:{norm_fx}", norm_fx, f"{norm_fx} Spot FX", "forex", quote_ccy, sym_ccy,
            "Global FX Interbank", "FX_24X5", "UTC", "1d", "Spot FX rate; zero-volume normalized",
        )
    if q.endswith("=F"):
        return AssetAdapterSpec(
            f"COM:{q}", q, f"{q} Futures", "commodity", "USD", "$",
            "Futures Exchange", "MON_FRI_SESSION", "America/New_York", "1d", "Continuous futures contract roll proxy",
        )
    if q.endswith("-USD") or q.endswith("-INR"):
        quote_ccy = "INR" if q.endswith("-INR") else "USD"
        sym_ccy = "₹" if quote_ccy == "INR" else "$"
        return AssetAdapterSpec(
            f"CRY:{q}", q, f"{q} Crypto Spot", "crypto", quote_ccy, sym_ccy,
            "Composite Spot", "CRYPTO_24X7", "UTC", "1d", "24x7 UTC daily close; no weekend halts",
        )

    q = canonicalize_equity_symbol(q)
    norm_sym = canonicalize_equity_symbol(normalize_ticker_input(q))
    if norm_sym in _CATALOG_BY_SYMBOL:
        return _CATALOG_BY_SYMBOL[norm_sym]

    ccy_code, ccy_sym = infer_currency(norm_sym)
    ex = infer_exchange(norm_sym)
    tz_map = {"INDIA": "Asia/Kolkata", "US": "America/New_York", "EUROPE": "Europe/London", "ASIA": "Asia/Tokyo"}
    tz = tz_map.get(ex, "America/New_York")

    if norm_sym.startswith("^"):
        return AssetAdapterSpec(
            f"IDX:{norm_sym}", norm_sym, f"{norm_sym} Market Index", "index",
            ccy_code, ccy_sym, f"{ex} Exchange", "MON_FRI_SESSION", tz, "1d",
            "Price index series",
        )

    return AssetAdapterSpec(
        f"EQ:{norm_sym}", norm_sym, norm_sym, "equity",
        ccy_code, ccy_sym, f"{ex} Exchange", "MON_FRI_SESSION", tz, "1d",
        "Split & dividend adjusted close (Yahoo auto_adjust=True)",
    )


def probe_adapter_coverage(spec: AssetAdapterSpec) -> Dict[str, Any]:
    """
    Inspect verified non-synthetic cache availability and live reachability for an adapter
    without silently fabricating coverage or triggering network timeouts.
    """
    safe_name = sanitize_ticker_for_filename(spec.canonical_symbol)
    cache_path = CACHE_DIR / f"{safe_name}_5y.parquet"
    meta_path = cache_path.with_suffix(".meta.json")

    if cache_path.exists():
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        is_syn = meta.get("data_source") == "synthetic_fallback" or bool(meta.get("synthetic", False))
        if not is_syn:
            try:
                df = pd.read_parquet(cache_path)
                if not df.empty:
                    bars = int(len(df))
                    start_s = pd.Timestamp(df.index[0]).strftime("%Y-%m-%d")
                    end_s = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d")
                    return {
                        "data_available": True,
                        "data_source": "verified_local_cache",
                        "history_bars": bars,
                        "available_start": start_s,
                        "available_end": end_s,
                        "forecast_ready": bars >= spec.minimum_history_bars,
                    }
            except Exception:
                pass

    online = _yahoo_reachable()
    return {
        "data_available": bool(online),
        "data_source": "yahoo_live_pending_fetch" if online else "unavailable_offline",
        "history_bars": 0,
        "available_start": None,
        "available_end": None,
        "forecast_ready": False,
    }


def list_universal_adapters() -> List[Dict[str, Any]]:
    enriched: List[Dict[str, Any]] = []
    for spec in _UNIVERSAL_CATALOG:
        row = asdict(spec)
        row.update(probe_adapter_coverage(spec))
        enriched.append(row)
    return enriched


def adapter_cutoff_utc(date_like: Any, spec: AssetAdapterSpec) -> datetime:
    session_date = pd.Timestamp(date_like).date()
    if spec.trading_calendar == "CRYPTO_24X7":
        return datetime.combine(session_date, dt_time(23, 59), tzinfo=timezone.utc)
    if spec.trading_calendar == "FX_24X5":
        return datetime.combine(session_date, dt_time(22, 0), tzinfo=timezone.utc)
    ex = infer_exchange(spec.canonical_symbol)
    return exchange_cutoff_utc(session_date, ex)


def adapter_target_utc(cutoff_date_like: Any, horizon_sessions: int, spec: AssetAdapterSpec) -> datetime:
    base_dt = pd.Timestamp(cutoff_date_like)
    if spec.trading_calendar == "CRYPTO_24X7":
        target_d = (base_dt + timedelta(days=int(horizon_sessions))).date()
        return datetime.combine(target_d, dt_time(23, 59), tzinfo=timezone.utc)
    target_bday = base_dt + pd.offsets.BDay(int(horizon_sessions))
    return adapter_cutoff_utc(target_bday, spec)


def load_adapted_asset_history(
    raw_query: str,
    period: str = "5y",
) -> Tuple[AssetAdapterSpec, pd.DataFrame, str, MarketSnapshot]:
    """
    Fetch point-in-time OHLCV data through the appropriate asset adapter,
    preserving full provenance and coverage dates without fabricating history.
    """
    spec = resolve_universal_adapter(raw_query)
    df, dataset_hash, snap = fetch_market_data_with_meta(spec.canonical_symbol, period=period)
    return spec, df, dataset_hash, snap
