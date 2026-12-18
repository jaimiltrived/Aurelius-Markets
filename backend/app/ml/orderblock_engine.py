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


def _score_single_equity(item: Dict[str, str]) -> Optional[Dict[str, Any]]:
    sym = item["ticker"]
    try:
        df, _, snap = fetch_market_data_with_meta(sym, period="5y", force_refresh=False)
        if df is None or df.empty or len(df) < 25 or not snap.integrity_passed or snap.data_source == "synthetic_fallback":
            return None

        close = df["Close"].astype(float)
        open_p = df["Open"].astype(float)
        vol = df["Volume"].astype(float)
        atr = _compute_atr14(df)

        c_now = float(close.iloc[-1])
        c_prev = float(close.iloc[-2])
        o_now = float(open_p.iloc[-1])
        atr_now = max(float(atr.iloc[-1]), c_now * 0.004, 1e-6)

        chg_1d = ((c_now / max(1e-6, c_prev)) - 1.0) * 100.0
        prev_chg_1d = ((c_prev / max(1e-6, float(close.iloc[-3]))) - 1.0) * 100.0 if len(close) >= 3 else 0.0

        # Clean one-directional intraday drive relative to ATR + volume acceleration
        body_drive = (c_now - o_now) / atr_now
        vol_now = float(vol.iloc[-1])
        avg_vol_20 = float(vol.rolling(20).mean().iloc[-1])
        vol_spike = (vol_now / avg_vol_20) if avg_vol_20 > 0 else 1.0

        strength_score = (chg_1d * 1.35) + (body_drive * 1.25) + (np.sign(chg_1d) * max(0.0, vol_spike - 1.0) * 1.1)

        prev_body_drive = (c_prev - float(open_p.iloc[-2])) / max(float(atr.iloc[-2]), c_prev * 0.004, 1e-6)
        prev_strength = (prev_chg_1d * 1.35) + (prev_body_drive * 1.25)

        ob_info = detect_order_blocks(df, lookback=90)
        ccy_code, ccy_sym = infer_currency(sym)

        active_ob = ob_info["active_bullish_ob"] if strength_score >= 0 else ob_info["active_bearish_ob"]
        if active_ob is None:
            active_ob = ob_info["active_bullish_ob"] or ob_info["active_bearish_ob"]

        prev_h = float(df["High"].astype(float).iloc[-2])
        prev_l = float(df["Low"].astype(float).iloc[-2])
        pp = (prev_h + prev_l + c_prev) / 3.0
        r1 = round(2.0 * pp - prev_l, 2)
        s1 = round(2.0 * pp - prev_h, 2)
        r2 = round(pp + (prev_h - prev_l), 2)
        s2 = round(pp - (prev_h - prev_l), 2)
        r3 = round(prev_h + 2.0 * (pp - prev_l), 2)
        s3 = round(prev_l - 2.0 * (prev_h - pp), 2)

        ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        typical_20 = (
            df["High"].astype(float).tail(20)
            + df["Low"].astype(float).tail(20)
            + close.tail(20)
        ) / 3.0
        vol_20 = vol.tail(20).clip(lower=0.0)
        vol_20_sum = float(vol_20.sum())
        vwap_20 = float((typical_20 * vol_20).sum() / vol_20_sum) if vol_20_sum > 0 else ema20

        inv_p = active_ob["invalidation_price"] if active_ob else round(s1, 2)
        risk_pct = round(abs((c_now - inv_p) / max(1e-6, c_now)) * 100.0, 2)
        is_bull_side = strength_score >= 0
        if is_bull_side:
            buildup_tag = "LONG BUILD-UP" if (chg_1d >= 0 and vol_spike >= 1.05) else "DEMAND BUILD-UP"
        else:
            buildup_tag = "SHORT BUILD-UP" if (chg_1d < 0 and vol_spike >= 1.05) else "SUPPLY BUILD-UP"

        disp_bonus = float(active_ob["displacement_atr"]) * 8.0 if active_ob else 0.0
        conviction_pct = int(np.clip(round(32.0 + abs(strength_score) * 7.5 + max(0.0, vol_spike - 1.0) * 14.0 + disp_bonus), 18, 99))
        ob_label = (
            "INSIDE DEMAND OB"
            if ob_info["ob_bias"] == "INSIDE_BULLISH_OB"
            else "INSIDE SUPPLY OB"
            if ob_info["ob_bias"] == "INSIDE_BEARISH_OB"
            else ob_info["ob_bias"].replace("_", " ")
        )
        rule_label = f"{buildup_tag} · {ob_label}"

        spark = [round(float(x), 2) for x in close.tail(28).values]
        v_tail = vol.tail(12).values / max(1.0, avg_vol_20)
        vol_bars = [round(float(np.clip(v / 2.2, 0.14, 1.0)), 2) for v in v_tail]

        return {
            "ticker": sym,
            "name": item["name"],
            "sector": item.get("sector", "Equities"),
            "category": item.get("category", "Equity"),
            "exchange": infer_exchange(sym),
            "currency_code": ccy_code,
            "currency_symbol": ccy_sym,
            "last_close": round(c_now, 2),
            "change_1d_pct": round(chg_1d, 2),
            "volume_spike_ratio": round(vol_spike, 2),
            "strength_score": round(float(strength_score), 2),
            "prev_strength_score": round(float(prev_strength), 2),
            "ob_bias": ob_info["ob_bias"],
            "buildup_tag": buildup_tag,
            "rule_label": rule_label,
            "conviction_pct": conviction_pct,
            "active_ob_type": active_ob["type"] if active_ob else "NONE",
            "active_ob_low": active_ob["zone_low"] if active_ob else None,
            "active_ob_high": active_ob["zone_high"] if active_ob else None,
            "invalidation_price": active_ob["invalidation_price"] if active_ob else None,
            "risk_reward": active_ob["risk_reward"] if active_ob else None,
            "displacement_atr": active_ob["displacement_atr"] if active_ob else None,
            "inside_ob": bool(active_ob.get("inside_zone")) if active_ob else False,
            "bsl_level": ob_info["bsl_level"],
            "ssl_level": ob_info["ssl_level"],
            "s1": s1,
            "s2": s2,
            "s3": s3,
            "r1": r1,
            "r2": r2,
            "r3": r3,
            "ema20": round(ema20, 2),
            "vwap_20": round(vwap_20, 2),
            "risk_pct": risk_pct,
            "sparkline": spark,
            "vol_bars": vol_bars,
            "as_of_date": pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d"),
        }
    except Exception as exc:
        logger.debug("OrderBlock scanner skipped %s: %s", sym, exc)
        return None


def build_orderblock_terminal_board(
    exchange_filter: str = "ALL",
    sector_filter: Optional[str] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Build the OrderBlock-style terminal payload:
    - Top Market Picture scatter & bullish/bearish breadth ratio
    - Sector Flow leading/lagging breakdown
    - Ranked Bullish & Bearish Momentum + Order Block boards with rank deltas
    """
    ex_key = (exchange_filter or "ALL").upper().strip()
    sec_key = (sector_filter or "").strip()
    cache_key = f"{ex_key}:{sec_key}"

    with _OB_LOCK:
        cached = _OB_BOARD_CACHE.get(cache_key)
        if not force_refresh and cached is not None and (time.monotonic() - float(cached["ts"])) < _OB_CACHE_TTL_SECONDS:
            return cached["data"]

    equities = [item for item in SCREENER_UNIVERSE if item.get("category") != "Index"]
    if ex_key == "INDIA":
        equities = [item for item in equities if item["ticker"].endswith((".NS", ".BO"))]
    elif ex_key == "US":
        equities = [item for item in equities if not item["ticker"].endswith((".NS", ".BO"))]

    with ThreadPoolExecutor(max_workers=6) as pool:
        scored_raw = list(pool.map(_score_single_equity, equities))
    rows = [r for r in scored_raw if r is not None]

    # Attach non-blocking cached global ML probability where already present in RAM/disk
    try:
        from app.ml.global_equity_engine import get_cached_or_disk_global_equity_signal, _GLOBAL_HORIZON_BUNDLES
        if _GLOBAL_HORIZON_BUNDLES:
            for r in rows:
                try:
                    sig = get_cached_or_disk_global_equity_signal(r["ticker"], horizons=["1D"])
                    if sig and sig.get("horizons"):
                        h1 = sig["horizons"][0]
                        if h1.get("supported"):
                            r["ml_up_prob_pct"] = round(float(h1["calibrated_exceed_hurdle_prob"]) * 100.0, 1)
                            r["ml_signal"] = h1.get("direction_signal")
                except Exception:
                    pass
    except Exception:
        pass

    # Compute previous-session ranks to emit authentic climb/drop rank deltas
    bull_prev = sorted([r for r in rows], key=lambda x: x["prev_strength_score"], reverse=True)
    bull_prev_rank = {r["ticker"]: idx + 1 for idx, r in enumerate(bull_prev)}
    bear_prev = sorted([r for r in rows], key=lambda x: x["prev_strength_score"])
    bear_prev_rank = {r["ticker"]: idx + 1 for idx, r in enumerate(bear_prev)}

    # Sector flow across the unfiltered exchange universe
    sec_map: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        sec_map.setdefault(r["sector"], []).append(r)

    sector_flow: List[Dict[str, Any]] = []
    for sec_name, grp in sec_map.items():
        avg_chg = float(np.mean([g["change_1d_pct"] for g in grp]))
        bull_cnt = sum(1 for g in grp if g["change_1d_pct"] > 0)
        net_str = float(np.mean([g["strength_score"] for g in grp]))
        lead = max(grp, key=lambda g: abs(g["change_1d_pct"]))
        sector_flow.append(
            {
                "sector": sec_name,
                "stock_count": len(grp),
                "avg_change_pct": round(avg_chg, 2),
                "bullish_pct": round((bull_cnt / max(1, len(grp))) * 100.0, 1),
                "net_strength": round(net_str, 2),
                "top_ticker": lead["ticker"],
                "top_change_pct": lead["change_1d_pct"],
            }
        )
    sector_flow.sort(key=lambda s: s["avg_change_pct"], reverse=True)

    filtered_rows = [r for r in rows if not sec_key or r["sector"].lower() == sec_key.lower()]

    bull_candidates = sorted(
        [r for r in filtered_rows if r["strength_score"] >= 0 or r["change_1d_pct"] > 0],
        key=lambda x: x["strength_score"],
        reverse=True,
    )
    bear_candidates = sorted(
        [r for r in filtered_rows if r["strength_score"] < 0 or r["change_1d_pct"] < 0],
        key=lambda x: x["strength_score"],
    )

    bullish_board: List[Dict[str, Any]] = []
    for idx, r in enumerate(bull_candidates, start=1):
        item = dict(r)
        item["rank"] = idx
        item["rank_delta"] = bull_prev_rank.get(r["ticker"], idx) - idx
        bullish_board.append(item)

    bearish_board: List[Dict[str, Any]] = []
    for idx, r in enumerate(bear_candidates, start=1):
        item = dict(r)
        item["rank"] = idx
        item["rank_delta"] = bear_prev_rank.get(r["ticker"], idx) - idx
        bearish_board.append(item)

    bullish_count = sum(1 for r in filtered_rows if r["change_1d_pct"] >= 0)
    bearish_count = sum(1 for r in filtered_rows if r["change_1d_pct"] < 0)
    total_cnt = max(1, len(filtered_rows))

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "exchange_filter": ex_key,
        "sector_filter": sec_key or None,
        "total_scanned": len(filtered_rows),
        "market_picture": {
            "bullish_count": bullish_count,
            "bearish_count": bearish_count,
            "bullish_breadth_pct": round((bullish_count / total_cnt) * 100.0, 1),
            "bearish_breadth_pct": round((bearish_count / total_cnt) * 100.0, 1),
            "points": sorted(filtered_rows, key=lambda x: x["change_1d_pct"], reverse=True),
        },
        "sector_flow": sector_flow,
        "bullish_board": bullish_board,
        "bearish_board": bearish_board,
    }

    with _OB_LOCK:
        _OB_BOARD_CACHE[cache_key] = {"ts": time.monotonic(), "data": payload}
    return payload


def get_orderblock_chart_detail(ticker: str, days: int = 90) -> Dict[str, Any]:
    """Return clean OHLCV candlesticks, EMA20, detected SMC Order Block boxes, and liquidity levels."""
    df, _, snap = fetch_market_data_with_meta(ticker, period="5y", force_refresh=False)
    if df is None or df.empty:
        raise ValueError(f"No verified market data found for '{ticker}'.")

    work = df.tail(max(30, min(250, days))).copy()
    close = work["Close"].astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean()
    ob = detect_order_blocks(df, lookback=max(90, days))
    ccy_code, ccy_sym = infer_currency(ticker)

    candles = [
        {
            "date": pd.Timestamp(idx).strftime("%Y-%m-%d"),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": round(float(row["Volume"]), 0),
            "ema20": round(float(e_val), 2),
        }
        for (idx, row), e_val in zip(work.iterrows(), ema20.values)
    ]

    last_c = candles[-1]["close"]
    prev_c = candles[-2]["close"] if len(candles) >= 2 else last_c
    chg_1d = ((last_c / max(1e-6, prev_c)) - 1.0) * 100.0

    return {
        "ticker": ticker,
        "exchange": infer_exchange(ticker),
        "currency_code": ccy_code,
        "currency_symbol": ccy_sym,
        "data_source": snap.data_source,
        "last_close": last_c,
        "change_1d_pct": round(chg_1d, 2),
        "candles": candles,
        **ob,
    }
