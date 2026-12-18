import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.ml.data_pipeline import fetch_market_data_with_meta, infer_currency, infer_exchange
from app.ml.screener import SCREENER_UNIVERSE

logger = logging.getLogger(__name__)

_OB_LOCK = threading.Lock()
_OB_BOARD_CACHE: Dict[str, Dict[str, Any]] = {}
_OB_CACHE_TTL_SECONDS = 60.0


def _compute_atr14(df: pd.DataFrame) -> pd.Series:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=3).mean().bfill().clip(lower=1e-6)


def detect_order_blocks(df: pd.DataFrame, lookback: int = 90) -> Dict[str, Any]:
    """
    Detect institutional Smart Money Concepts (SMC) Bullish & Bearish Order Blocks,
    displacement strength (ATR multiples), invalidation levels, and BSL/SSL liquidity pools.
    """
    if df is None or df.empty or len(df) < 20:
        return {
            "order_blocks": [],
            "active_bullish_ob": None,
            "active_bearish_ob": None,
            "bsl_level": None,
            "ssl_level": None,
            "ob_bias": "NEUTRAL",
        }

    tail_df = df.tail(max(30, lookback)).copy()
    opens = tail_df["Open"].astype(float).values
    highs = tail_df["High"].astype(float).values
    lows = tail_df["Low"].astype(float).values
    closes = tail_df["Close"].astype(float).values
    atr = _compute_atr14(tail_df).values
    dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in tail_df.index]

    n = len(tail_df)
    last_close = float(closes[-1])
    bsl_level = round(float(np.max(highs[max(0, n - 25) :])), 2)
    ssl_level = round(float(np.min(lows[max(0, n - 25) :])), 2)

    zones: List[Dict[str, Any]] = []
    for i in range(1, n - 2):
        candle_atr = max(float(atr[i]), last_close * 0.003, 1e-6)
        is_bear_candle = closes[i] < opens[i]
        is_bull_candle = closes[i] > opens[i]

        # Bullish Order Block: last down candle before impulsive upward displacement
        if is_bear_candle:
            disp_up = max(closes[i + 1], closes[i + 2]) - lows[i]
            broke_high = max(highs[i + 1], highs[i + 2]) > highs[i] and closes[i + 1] > highs[i]
            if broke_high and disp_up >= 1.25 * candle_atr:
                z_low = round(float(lows[i]), 2)
                z_high = round(float(max(opens[i], highs[i] if (highs[i] - lows[i]) <= 1.5 * candle_atr else opens[i])), 2)
                z_high = max(z_high, z_low + round(0.05 * candle_atr, 2))
                mitigated = bool(np.min(closes[i + 2 :]) < z_low)
                inv_price = round(z_low * 0.996, 2)
                tgt_price = round(max(bsl_level, z_high + 2.2 * (z_high - inv_price)), 2)
                risk = max(abs(last_close - inv_price), candle_atr * 0.5)
                reward = max(0.0, tgt_price - last_close)
                dist_pct = ((last_close - z_high) / max(1e-6, last_close)) * 100.0
                zones.append(
                    {
                        "id": f"bull-{dates[i]}",
                        "type": "BULLISH_OB",
                        "start_date": dates[i],
                        "end_date": dates[-1],
                        "zone_low": z_low,
                        "zone_high": z_high,
                        "invalidation_price": inv_price,
                        "target_price": tgt_price,
                        "risk_reward": round(reward / max(1e-6, risk), 2),
                        "displacement_atr": round(float(disp_up / candle_atr), 2),
                        "mitigated": mitigated,
                        "inside_zone": bool(z_low <= last_close <= z_high),
                        "distance_pct": round(float(dist_pct), 2),
                    }
                )

        # Bearish Order Block: last up candle before impulsive downward displacement
        if is_bull_candle:
            disp_dn = highs[i] - min(closes[i + 1], closes[i + 2])
            broke_low = min(lows[i + 1], lows[i + 2]) < lows[i] and closes[i + 1] < lows[i]
            if broke_low and disp_dn >= 1.25 * candle_atr:
                z_high = round(float(highs[i]), 2)
                z_low = round(float(min(opens[i], lows[i] if (highs[i] - lows[i]) <= 1.5 * candle_atr else opens[i])), 2)
                z_low = min(z_low, z_high - round(0.05 * candle_atr, 2))
                mitigated = bool(np.max(closes[i + 2 :]) > z_high)
                inv_price = round(z_high * 1.004, 2)
                tgt_price = round(min(ssl_level, z_low - 2.2 * (inv_price - z_low)), 2)
                risk = max(abs(inv_price - last_close), candle_atr * 0.5)
                reward = max(0.0, last_close - tgt_price)
                dist_pct = ((z_low - last_close) / max(1e-6, last_close)) * 100.0
                zones.append(
                    {
                        "id": f"bear-{dates[i]}",
                        "type": "BEARISH_OB",
                        "start_date": dates[i],
                        "end_date": dates[-1],
                        "zone_low": z_low,
                        "zone_high": z_high,
                        "invalidation_price": inv_price,
                        "target_price": tgt_price,
                        "risk_reward": round(reward / max(1e-6, risk), 2),
                        "displacement_atr": round(float(disp_dn / candle_atr), 2),
                        "mitigated": mitigated,
                        "inside_zone": bool(z_low <= last_close <= z_high),
                        "distance_pct": round(float(dist_pct), 2),
                    }
                )

    unmit_bull = [z for z in zones if z["type"] == "BULLISH_OB" and not z["mitigated"]]
    unmit_bear = [z for z in zones if z["type"] == "BEARISH_OB" and not z["mitigated"]]
    active_bull = unmit_bull[-1] if unmit_bull else ([z for z in zones if z["type"] == "BULLISH_OB"][-1] if any(z["type"] == "BULLISH_OB" for z in zones) else None)
    active_bear = unmit_bear[-1] if unmit_bear else ([z for z in zones if z["type"] == "BEARISH_OB"][-1] if any(z["type"] == "BEARISH_OB" for z in zones) else None)

    recent_zones = zones[-8:]
    if active_bull and active_bull.get("inside_zone"):
        ob_bias = "INSIDE_BULLISH_OB"
    elif active_bear and active_bear.get("inside_zone"):
        ob_bias = "INSIDE_BEARISH_OB"
    elif unmit_bull and (not unmit_bear or unmit_bull[-1]["start_date"] >= unmit_bear[-1]["start_date"]):
        ob_bias = "BULLISH_OB"
    elif unmit_bear:
        ob_bias = "BEARISH_OB"
    else:
        ob_bias = "NEUTRAL"

    return {
        "order_blocks": recent_zones,
        "active_bullish_ob": active_bull,
        "active_bearish_ob": active_bear,
        "bsl_level": bsl_level,
        "ssl_level": ssl_level,
        "ob_bias": ob_bias,
    }

