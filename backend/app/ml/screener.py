import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

_SCREENER_LOCK = threading.Lock()
_SCREENER_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}

import numpy as np
import pandas as pd

from app.ml.data_pipeline import (
    fetch_market_data,
    infer_currency,
    infer_exchange,
)

logger = logging.getLogger(__name__)

SCREENER_UNIVERSE: List[Dict[str, str]] = [
    # Major Indices
    {"ticker": "^GSPC", "name": "S&P 500 Index", "category": "Index", "sector": "Index"},
    {"ticker": "^IXIC", "name": "NASDAQ Composite", "category": "Index", "sector": "Index"},
    {"ticker": "^DJI", "name": "Dow Jones Industrial", "category": "Index", "sector": "Index"},
    {"ticker": "^NSEI", "name": "NIFTY 50", "category": "Index", "sector": "Index"},
    {"ticker": "^BSESN", "name": "BSE SENSEX", "category": "Index", "sector": "Index"},
    {"ticker": "^NSEBANK", "name": "NIFTY Bank", "category": "Index", "sector": "Index"},
    {"ticker": "^CNXIT", "name": "NIFTY IT", "category": "Index", "sector": "Index"},
    # US Stocks & ETFs
    {"ticker": "SPY", "name": "SPDR S&P 500 ETF", "category": "US Stock", "sector": "Broad ETF"},
    {"ticker": "QQQ", "name": "Invesco QQQ Trust", "category": "US Stock", "sector": "Broad ETF"},
    {"ticker": "NVDA", "name": "NVIDIA Corp.", "category": "US Stock", "sector": "Tech & AI"},
    {"ticker": "AAPL", "name": "Apple Inc.", "category": "US Stock", "sector": "Tech & AI"},
    {"ticker": "MSFT", "name": "Microsoft Corp.", "category": "US Stock", "sector": "Tech & AI"},
    {"ticker": "TSLA", "name": "Tesla Inc.", "category": "US Stock", "sector": "Consumer & EV"},
    {"ticker": "AMZN", "name": "Amazon.com Inc.", "category": "US Stock", "sector": "Consumer & EV"},
    {"ticker": "META", "name": "Meta Platforms", "category": "US Stock", "sector": "Tech & AI"},
    # Indian Stocks
    {"ticker": "RELIANCE.NS", "name": "Reliance Industries", "category": "Indian Stock", "sector": "Energy & Telecom"},
    {"ticker": "TCS.NS", "name": "Tata Consultancy Services", "category": "Indian Stock", "sector": "IT & Services"},
    {"ticker": "HDFCBANK.NS", "name": "HDFC Bank Ltd.", "category": "Indian Stock", "sector": "Banking & Finance"},
    {"ticker": "INFY.NS", "name": "Infosys Ltd.", "category": "Indian Stock", "sector": "IT & Services"},
    {"ticker": "ICICIBANK.NS", "name": "ICICI Bank Ltd.", "category": "Indian Stock", "sector": "Banking & Finance"},
    {"ticker": "SBIN.NS", "name": "State Bank of India", "category": "Indian Stock", "sector": "Banking & Finance"},
    {"ticker": "M&M.NS", "name": "Mahindra & Mahindra Ltd.", "category": "Indian Stock", "sector": "Auto & EV"},
    {"ticker": "BHARTIARTL.NS", "name": "Bharti Airtel Ltd.", "category": "Indian Stock", "sector": "Telecom"},
    {"ticker": "ITC.NS", "name": "ITC Ltd.", "category": "Indian Stock", "sector": "Consumer FMCG"},
    {"ticker": "LT.NS", "name": "Larsen & Toubro Ltd.", "category": "Indian Stock", "sector": "Infrastructure"},
    {"ticker": "BEL.NS", "name": "Bharat Electronics Ltd.", "category": "Indian Stock", "sector": "Defence & PSU"},
    {"ticker": "HAL.NS", "name": "Hindustan Aeronautics Ltd.", "category": "Indian Stock", "sector": "Defence & PSU"},
    {"ticker": "ETERNAL.NS", "name": "Eternal Ltd. (Zomato)", "category": "Indian Stock", "sector": "Consumer Tech"},
]


def _quick_rsi(close: pd.Series, window: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty and np.isfinite(rsi.iloc[-1]) else 50.0


def build_market_screener(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Scan the multi-market universe (US Stocks, Indian Stocks, Global Indices)
    and rank Top Trending, Top Gainers, Top Losers, and Unusual Volume Leaders.
    Uses a 60s single-flight TTL cache so concurrent UI requests never rescan all tickers repeatedly.
    """
    with _SCREENER_LOCK:
        now = time.monotonic()
        if not force_refresh and _SCREENER_CACHE["data"] is not None and (now - float(_SCREENER_CACHE["ts"])) < 60.0:
            return _SCREENER_CACHE["data"]
        res = _compute_market_screener_uncached(force_refresh=force_refresh)
        _SCREENER_CACHE["ts"] = time.monotonic()
        _SCREENER_CACHE["data"] = res
        return res


def _compute_market_screener_uncached(force_refresh: bool = False) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []

    for item in SCREENER_UNIVERSE:
        sym = item["ticker"]
        try:
            df, _ = fetch_market_data(sym, period="5y", force_refresh=force_refresh)
            if len(df) < 25:
                continue

            close = df["Close"].astype(float)
            vol = df["Volume"].astype(float)
            last_close = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            close_5d = float(close.iloc[-6]) if len(close) >= 6 else prev_close

            chg_1d = (last_close / max(1e-6, prev_close) - 1.0) * 100.0
            chg_5d = (last_close / max(1e-6, close_5d) - 1.0) * 100.0

            last_vol = float(vol.iloc[-1])
            avg_vol_20 = float(vol.rolling(20).mean().iloc[-1])
            vol_spike = (last_vol / avg_vol_20) if avg_vol_20 > 0 else 1.0

            rsi_14 = _quick_rsi(close, 14)
            sma_20 = float(close.rolling(20).mean().iloc[-1])
            above_sma20 = last_close >= sma_20

            # Composite trending score: absolute momentum + unusual volume surge
            trend_score = abs(chg_1d) * 1.5 + max(0.0, vol_spike - 1.0) * 4.0 + abs(chg_5d) * 0.4

            if vol_spike >= 1.5 and chg_1d > 0:
                tag = "SURGING BREAKOUT"
            elif vol_spike >= 1.5 and chg_1d < 0:
                tag = "HEAVY DISTRIBUTION"
            elif chg_1d >= 1.5:
                tag = "TOP GAINER"
            elif chg_1d <= -1.5:
                tag = "SHARP PULLBACK"
            elif above_sma20 and chg_5d > 0:
                tag = "UPTREND"
            else:
                tag = "CONSOLIDATING"

            ccy_code, ccy_sym = infer_currency(sym)
            rows.append(
                {
                    "ticker": sym,
                    "name": item["name"],
                    "category": item["category"],
                    "sector": item.get("sector", "Equities"),
                    "exchange": infer_exchange(sym),
                    "currency_code": ccy_code,
                    "currency_symbol": ccy_sym,
                    "last_close": round(last_close, 2),
                    "change_1d_pct": round(chg_1d, 2),
                    "change_5d_pct": round(chg_5d, 2),
                    "volume": round(last_vol, 0),
                    "avg_volume_20d": round(avg_vol_20, 0),
                    "volume_spike_ratio": round(vol_spike, 2),
                    "rsi_14": round(rsi_14, 1),
                    "above_sma20": above_sma20,
                    "trend_score": round(trend_score, 2),
                    "trend_tag": tag,
                    "as_of_date": pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d"),
                }
            )
        except Exception as exc:
            logger.warning("Screener skipped %s: %s", sym, exc)

    indices_pulse = [r for r in rows if r["category"] == "Index"]
    equities = [r for r in rows if r["category"] != "Index"]

    top_gainers = sorted(equities, key=lambda x: x["change_1d_pct"], reverse=True)[:6]
    top_losers = sorted(equities, key=lambda x: x["change_1d_pct"])[:6]
    volume_leaders = sorted(equities, key=lambda x: (x["volume_spike_ratio"], x["volume"]), reverse=True)[:6]
    top_trending = sorted(rows, key=lambda x: x["trend_score"], reverse=True)[:8]

    return {
        "generated_at": datetime.now(timezone.utc),
        "total_scanned": len(rows),
        "indices_pulse": indices_pulse,
        "top_trending": top_trending,
        "top_gainers": top_gainers,
        "top_losers": top_losers,
        "volume_leaders": volume_leaders,
        "all_symbols": rows,
    }
