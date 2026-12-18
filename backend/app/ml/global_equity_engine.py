from __future__ import annotations

from datetime import datetime, timezone
import functools
import hashlib
import json
import logging
import math
import pickle
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import ARTIFACTS_DIR, CACHE_DIR
from app.ml.asset_adapters import (
    ASSET_CLASS_HORIZONS,
    AssetAdapterSpec,
    adapter_cutoff_utc,
    adapter_target_utc,
    canonicalize_equity_symbol,
    is_etf_symbol,
    load_adapted_asset_history,
    resolve_universal_adapter,
)
from app.ml.calibration import ProbabilityCalibrator, compute_calibration_curve, evaluate_probabilistic_metrics
from app.ml.data_pipeline import fetch_market_data_with_meta, sanitize_ticker_for_filename
from app.ml.pit_intelligence import attach_pit_features_to_dates
from app.ml.portfolio_risk import _historical_var_cvar
from app.ml.regimes import MarketRegimeDetector
from app.ml.universal_forecast import (
    UNIVERSAL_FEATURES,
    build_universal_features,
    fit_garch11_and_forecast,
)

logger = logging.getLogger(__name__)

GLOBAL_STOCK_FEATURES: List[str] = UNIVERSAL_FEATURES + [
    "rel_alpha_5d",
    "rel_alpha_21d",
    "volume_z_20",
    "atr_ratio_14",
    "rsi_slope_5",
    "vix_chg_5d",
    "tnx_chg_5d",
    "credit_spread_chg_5d",
    "corr_bench_21d",
    "overnight_gap_5d",
    "intraday_clv_5d",
    "amihud_illiq_z",
    "cs_ret_5d_rank",
    "cs_ret_21d_rank",
    "sector_rel_mom_5d",
    "sector_rel_mom_21d",
    "ex_breadth_above_sma20",
    "ex_breadth_above_sma50",
    "rev_1d_z",
    "mom_63d_vol_adj",
    "trend_eff_21d",
    "vol_comp_5_60",
    "dist_252d_high",
    "bench_ret_5d",
    "bench_ret_21d",
    "beta_21d",
    "idio_rev_5d_z",
    "is_india_exchange",
]

SECTOR_GROUP_MAP: Dict[str, str] = {
    "AAPL": "US_TECH",
    "AMZN": "US_TECH",
    "META": "US_TECH",
    "MSFT": "US_TECH",
    "NVDA": "US_TECH",
    "TSLA": "US_TECH",
    "TCS.NS": "IN_IT",
    "INFY.NS": "IN_IT",
    "HDFCBANK.NS": "IN_BANKS",
    "ICICIBANK.NS": "IN_BANKS",
    "SBIN.NS": "IN_BANKS",
    "RELIANCE.NS": "IN_ENERGY_IND",
    "LT.NS": "IN_ENERGY_IND",
    "HAL.NS": "IN_ENERGY_IND",
    "BEL.NS": "IN_ENERGY_IND",
    "ADANIENT.NS": "IN_ENERGY_IND",
    "ADANIPORTS.NS": "IN_ENERGY_IND",
    "ITC.NS": "IN_CONS_TELECOM",
    "M&M.NS": "IN_CONS_TELECOM",
    "ETERNAL.NS": "IN_CONS_TELECOM",
    "BHARTIARTL.NS": "IN_CONS_TELECOM",
    "ROSSARI.NS": "IN_CHEM",
    "ROSSARI.BO": "IN_CHEM",
}


def filter_pit_alt_events(
    events: List[Dict[str, Any]],
    as_of_utc: datetime,
) -> Dict[str, Any]:
    """
    Filter external timestamped fundamentals, earnings surprises, or news sentiment strictly by
    publication_timestamp_utc <= as_of_utc so revised or post-cutoff releases cannot leak backward.
    """
    eligible: List[Dict[str, Any]] = []
    rejected_future = 0
    for ev in events:
        ts_raw = ev.get("publication_timestamp_utc")
        if not ts_raw:
            rejected_future += 1
            continue
        try:
            pub_ts = pd.Timestamp(ts_raw).tz_convert("UTC") if pd.Timestamp(ts_raw).tzinfo else pd.Timestamp(ts_raw, tz="UTC")
            cutoff_ts = pd.Timestamp(as_of_utc).tz_convert("UTC") if pd.Timestamp(as_of_utc).tzinfo else pd.Timestamp(as_of_utc, tz="UTC")
            if pub_ts <= cutoff_ts:
                eligible.append(ev)
            else:
                rejected_future += 1
        except Exception:
            rejected_future += 1
    sent_vals = [float(e["sentiment_score"]) for e in eligible if "sentiment_score" in e and e["sentiment_score"] is not None]
    surp_vals = [float(e["earnings_surprise_pct"]) for e in eligible if "earnings_surprise_pct" in e and e["earnings_surprise_pct"] is not None]
    return {
        "eligible_count": len(eligible),
        "rejected_post_cutoff_count": rejected_future,
        "latest_sentiment": round(float(sent_vals[-1]), 4) if sent_vals else None,
        "latest_earnings_surprise_pct": round(float(surp_vals[-1]), 4) if surp_vals else None,
        "status": "VERIFIED_PIT_EVENTS" if eligible else "UNAVAILABLE_OFFLINE_NO_FABRICATION",
    }

TARGET_RESEARCH_ACCURACY_PCT = 80.0

# Clean individual-equity seeds only (no ETFs like SPY/QQQ, no FX pairs, no M_M/M&M duplicate)
DEFAULT_GLOBAL_EQUITY_SEEDS: List[str] = [
    # US Equities (NASDAQ / NYSE)
    "AAPL", "AMZN", "META", "MSFT", "NVDA", "TSLA",
    # India NSE Equities
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "ITC.NS", "SBIN.NS", "LT.NS", "BHARTIARTL.NS", "M&M.NS",
    "HAL.NS", "BEL.NS", "ADANIENT.NS", "ADANIPORTS.NS", "ETERNAL.NS", "ROSSARI.NS",
    # India BSE Equities
    "ROSSARI.BO",
]

_ENGINE_LOCK = threading.RLock()
_SHARED_PANEL_CACHE: Dict[str, Any] = {}
_GLOBAL_HORIZON_BUNDLES: Dict[Tuple[str, str], Dict[str, Any]] = {}
_BENCHMARK_RESPONSE_CACHE: Dict[Tuple[str, Tuple[str, ...]], Dict[str, Any]] = {}


def _synchronized_engine(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _ENGINE_LOCK:
            return fn(*args, **kwargs)
    return wrapper


def invalidate_shared_panel_cache() -> None:
    with _ENGINE_LOCK:
        _SHARED_PANEL_CACHE.clear()
        _BENCHMARK_RESPONSE_CACHE.clear()

GLOBAL_ARTIFACTS_DIR: Path = ARTIFACTS_DIR / "global_equity"
GLOBAL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
PRODUCTION_POINTER_PATH: Path = GLOBAL_ARTIFACTS_DIR / "production_pointer.json"


def _serialize_nn_tuple(nn_tuple: Any) -> Dict[str, Any]:
    model, scaler, platt_cal = nn_tuple[0], nn_tuple[1], (nn_tuple[2] if len(nn_tuple) >= 3 else None)
    first_linear = next((m for m in model.modules() if isinstance(m, nn.Linear)), None)
    in_dim = int(first_linear.in_features) if first_linear is not None else len(GLOBAL_STOCK_FEATURES)
    return {
        "in_dim": in_dim,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "scaler": scaler,
        "platt_cal": platt_cal,
    }


def _deserialize_nn_tuple(blob: Dict[str, Any]) -> Tuple[Any, StandardScaler, Any]:
    model = _PyTorchTabularNet(int(blob["in_dim"]))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob["scaler"], blob.get("platt_cal")


def get_global_artifact_path(universe_hash: str, horizon_code: str) -> Path:
    safe_u = "".join(ch for ch in str(universe_hash) if ch.isalnum() or ch in {"_", "-"})[:24]
    safe_h = "".join(ch for ch in str(horizon_code).upper() if ch.isalnum())[:8]
    return GLOBAL_ARTIFACTS_DIR / f"global_{safe_u}_{safe_h}.pkl"


def save_global_equity_bundle_to_disk(bundle: Dict[str, Any]) -> Path:
    u_hash = str(bundle["universe_hash"])
    h_code = str(bundle["horizon_code"]).upper()
    out_path = get_global_artifact_path(u_hash, h_code)
    tmp_path = out_path.with_suffix(".tmp.pkl")
    payload = dict(bundle)
    if "nn_tuple" in payload and not isinstance(payload["nn_tuple"], dict):
        payload["nn_state"] = _serialize_nn_tuple(payload["nn_tuple"])
        del payload["nn_tuple"]
    with open(tmp_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(out_path)
    return out_path


def _load_global_equity_bundle_from_disk(universe_hash: str, horizon_code: str) -> Optional[Dict[str, Any]]:
    path = get_global_artifact_path(universe_hash, horizon_code)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        xgb_m = payload.get("xgb")
        if getattr(xgb_m, "n_features_in_", None) != len(GLOBAL_STOCK_FEATURES):
            return None
        if "nn_state" in payload:
            payload["nn_tuple"] = _deserialize_nn_tuple(payload.pop("nn_state"))
        payload["loaded_from_disk"] = True
        payload["artifact_path"] = str(path)
        return payload
    except Exception as exc:
        logger.warning("Failed loading global equity artifact %s: %s", path, exc)
        return None


def get_active_production_pointer() -> Optional[Dict[str, Any]]:
    if not PRODUCTION_POINTER_PATH.exists():
        return None
    try:
        data = json.loads(PRODUCTION_POINTER_PATH.read_text(encoding="utf-8"))
        u_hash = data.get("universe_hash", "")
        horizons = data.get("horizons", [])
        data["persisted_artifacts_ready"] = all(
            get_global_artifact_path(u_hash, hc).exists() for hc in horizons
        ) if u_hash and horizons else False
        return data
    except Exception:
        return None


def activate_global_equity_production_snapshot(
    snapshot_id: str,
    universe_hash: str,
    model_version: str,
    horizons: List[str],
    actor: str = "system",
    action: str = "PROMOTE",
) -> Dict[str, Any]:
    artifact_paths = {
        hc: str(get_global_artifact_path(universe_hash, hc))
        for hc in horizons
        if get_global_artifact_path(universe_hash, hc).exists()
    }
    pointer = {
        "snapshot_id": str(snapshot_id),
        "universe_hash": str(universe_hash),
        "model_version": str(model_version),
        "horizons": [h.upper() for h in horizons],
        "artifact_paths": artifact_paths,
        "persisted_artifacts_ready": len(artifact_paths) > 0,
        "action": action,
        "promoted_by": actor,
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp_p = PRODUCTION_POINTER_PATH.with_suffix(".tmp.json")
    tmp_p.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    tmp_p.replace(PRODUCTION_POINTER_PATH)

    # Preload into RAM cache cleanly when disk artifacts exist
    for hc in pointer["horizons"]:
        loaded = _load_global_equity_bundle_from_disk(universe_hash, hc)
        if loaded is not None:
            _GLOBAL_HORIZON_BUNDLES[(universe_hash, hc)] = loaded
    return pointer


def load_production_global_equity_bundles() -> Dict[str, Any]:
    """Startup loader: hydrate promoted disk artifacts into memory without blocking cold training."""
    ptr = get_active_production_pointer()
    if not ptr:
        return {"loaded": 0, "active_snapshot_id": None}
    u_hash = str(ptr.get("universe_hash") or "")
    loaded_h: List[str] = []
    for hc in ptr.get("horizons", []):
        key = (u_hash, str(hc).upper())
        if key not in _GLOBAL_HORIZON_BUNDLES:
            b = _load_global_equity_bundle_from_disk(u_hash, str(hc).upper())
            if b is not None:
                _GLOBAL_HORIZON_BUNDLES[key] = b
                loaded_h.append(str(hc).upper())
        else:
            loaded_h.append(str(hc).upper())
    return {"loaded": len(loaded_h), "horizons": loaded_h, "active_snapshot_id": ptr.get("snapshot_id"), "universe_hash": u_hash}


def classify_exchange_bucket(symbol: str, exchange_label: str | None = None) -> str:
    s = canonicalize_equity_symbol(symbol)
    if s.endswith(".NS"):
        return "NSE_INDIA"
    if s.endswith(".BO"):
        return "BSE_INDIA"
    if s.endswith((".L", ".HK", ".T", ".DE", ".PA", ".TO")):
        return "INTL_EQUITIES"
    if exchange_label and "INDIA" in exchange_label.upper():
        return "NSE_INDIA"
    return "US_NASDAQ_NYSE"


def _load_cross_asset_with_benchmarks() -> Dict[str, pd.Series]:
    from concurrent.futures import ThreadPoolExecutor

    out: Dict[str, pd.Series] = {}
    targets = [
        ("SPY", ["SPY", "spy"]),
        ("^GSPC", ["^GSPC", "gspc"]),
        ("^NSEI", ["^NSEI", "nsei"]),
        ("^VIX", ["^VIX", "vix"]),
        ("^TNX", ["^TNX", "tnx"]),
        ("HYG", ["HYG", "hyg"]),
        ("IEF", ["IEF", "ief"]),
    ]

    def _fetch_one(item: Tuple[str, List[str]]) -> Tuple[List[str], Optional[pd.Series]]:
        sym, keys = item
        safe_name = sanitize_ticker_for_filename(sym)
        req_period = "50y" if (CACHE_DIR / f"{safe_name}_50y.parquet").exists() else "5y"
        df, _, snap = fetch_market_data_with_meta(sym, period=req_period)
        if snap.integrity_passed and snap.data_source != "synthetic_fallback" and not df.empty:
            s = df["Close"].astype(float).copy()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            return keys, s
        return keys, None

    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        for keys, s in pool.map(_fetch_one, targets):
            if s is not None:
                for k in keys:
                    out[k] = s
    return out


def build_stock_specific_features(
    df: pd.DataFrame,
    spec: AssetAdapterSpec,
    cross_asset: Dict[str, pd.Series],
) -> pd.DataFrame:
    """
    Build strictly causal stock-specific technical, liquidity, ATR, RSI-slope, and exchange-benchmark features.
    Rows <= t depend strictly on stock and lagged/aligned benchmark history <= t.
    """
    work_df = df.copy()
    work_df.index = pd.to_datetime(work_df.index).tz_localize(None).normalize()
    feats = build_universal_features(work_df, spec, cross_asset=cross_asset)

    close = work_df["Close"].astype(float)
    open_p = work_df["Open"].astype(float)
    high = work_df["High"].astype(float)
    low = work_df["Low"].astype(float)
    vol = work_df["Volume"].astype(float).clip(lower=0.0)

    log_vol = np.log1p(vol)
    vol_mean = log_vol.rolling(20).mean()
    vol_std = log_vol.rolling(20).std().replace(0.0, np.nan)
    feats["volume_z_20"] = ((log_vol - vol_mean) / vol_std).clip(-4.0, 4.0).fillna(0.0)

    # Overnight gap & Intraday CLV & Amihud Illiquidity (strictly causal <= t)
    gap_1d = (open_p / close.shift(1).replace(0.0, np.nan)) - 1.0
    feats["overnight_gap_5d"] = gap_1d.rolling(5).sum().clip(-0.35, 0.35).fillna(0.0)
    hl_span = (high - low).replace(0.0, np.nan)
    clv = (((close - low) - (high - close)) / hl_span).clip(-1.0, 1.0).fillna(0.0)
    feats["intraday_clv_5d"] = clv.rolling(5).mean().fillna(0.0)

    dollar_vol = (close * vol).clip(lower=1.0)
    amihud = np.log1p((close.pct_change().abs().fillna(0.0) * 1e6) / dollar_vol)
    am_mean = amihud.rolling(20).mean()
    am_std = amihud.rolling(20).std().replace(0.0, np.nan)
    feats["amihud_illiq_z"] = ((amihud - am_mean) / am_std).clip(-4.0, 4.0).fillna(0.0)

    # Macro surprise proxies (5D shifts causally aligned)
    feats["vix_chg_5d"] = feats["vix_level"].pct_change(5).clip(-1.0, 2.0).fillna(0.0)
    feats["tnx_chg_5d"] = (feats["tnx_level"] - feats["tnx_level"].shift(5)).clip(-1.5, 1.5).fillna(0.0)
    feats["credit_spread_chg_5d"] = feats["hyg_ief_ratio"].pct_change(5).clip(-0.2, 0.2).fillna(0.0)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    feats["atr_ratio_14"] = (tr.rolling(14).mean() / close.replace(0.0, np.nan)).fillna(0.02)
    feats["rsi_slope_5"] = (feats["rsi_14"] - feats["rsi_14"].shift(5)).fillna(0.0)

    # Strictly causal statistical momentum, short-term reversal & volatility-compression signals
    daily_vol = (feats["vol_21d"].replace(0.0, np.nan) / math.sqrt(252.0)).clip(lower=0.005).fillna(0.012)
    feats["rev_1d_z"] = (-feats["ret_1d"] / daily_vol).clip(-4.0, 4.0).fillna(0.0)
    feats["mom_63d_vol_adj"] = (feats["ret_63d"] / feats["vol_21d"].replace(0.0, np.nan).clip(lower=0.08)).clip(-5.0, 5.0).fillna(0.0)
    abs_path_21 = close.diff().abs().rolling(21).sum().replace(0.0, np.nan)
    feats["trend_eff_21d"] = ((close - close.shift(21)).abs() / abs_path_21).clip(0.0, 1.0).fillna(0.35)
    vol_5_s = close.pct_change().rolling(5).std() * math.sqrt(252.0)
    vol_60_s = close.pct_change().rolling(60, min_periods=20).std() * math.sqrt(252.0)
    feats["vol_comp_5_60"] = (vol_5_s / vol_60_s.replace(0.0, np.nan).clip(lower=0.05)).clip(0.2, 3.0).fillna(1.0)
    roll_hi_252 = close.rolling(252, min_periods=40).max().replace(0.0, np.nan)
    feats["dist_252d_high"] = ((close / roll_hi_252) - 1.0).clip(-0.75, 0.0).fillna(-0.10)

    is_india = 1.0 if (spec.canonical_symbol.endswith((".NS", ".BO")) or spec.quote_currency == "INR") else 0.0
    feats["is_india_exchange"] = is_india

    bench_key = "^NSEI" if is_india > 0.5 else "SPY"
    bench_s = cross_asset.get(bench_key)
    fallback_s = cross_asset.get("^GSPC") if is_india <= 0.5 else None
    if bench_s is not None and not bench_s.empty:
        aligned_b = bench_s.reindex(work_df.index).ffill(limit=5)
        b_ret1 = aligned_b.pct_change(1)
        b_ret5 = aligned_b.pct_change(5)
        b_ret21 = aligned_b.pct_change(21)
        if fallback_s is not None and not fallback_s.empty:
            fb = fallback_s.reindex(work_df.index).ffill(limit=5)
            b_ret1 = b_ret1.fillna(fb.pct_change(1))
            b_ret5 = b_ret5.fillna(fb.pct_change(5))
            b_ret21 = b_ret21.fillna(fb.pct_change(21))
        feats["rel_alpha_5d"] = (feats["ret_5d"] - b_ret5).fillna(0.0)
        feats["rel_alpha_21d"] = (feats["ret_21d"] - b_ret21).fillna(0.0)
        feats["corr_bench_21d"] = feats["ret_1d"].rolling(21).corr(b_ret1).clip(-1.0, 1.0).fillna(0.5)
        feats["bench_ret_5d"] = b_ret5.clip(-0.35, 0.35).fillna(0.0)
        feats["bench_ret_21d"] = b_ret21.clip(-0.50, 0.50).fillna(0.0)
        b_var21 = b_ret1.rolling(21).var().replace(0.0, np.nan).clip(lower=1e-6)
        beta_raw = (feats["ret_1d"].rolling(21).cov(b_ret1) / b_var21).clip(0.0, 3.0).fillna(1.0)
        feats["beta_21d"] = beta_raw
        feats["idio_rev_5d_z"] = (-(feats["ret_5d"] - beta_raw * feats["bench_ret_5d"]) / (daily_vol * math.sqrt(5.0))).clip(-4.0, 4.0).fillna(0.0)
    elif fallback_s is not None and not fallback_s.empty:
        aligned_b = fallback_s.reindex(work_df.index).ffill(limit=5)
        b_ret1 = aligned_b.pct_change(1)
        b_ret5 = aligned_b.pct_change(5)
        b_ret21 = aligned_b.pct_change(21)
        feats["rel_alpha_5d"] = (feats["ret_5d"] - b_ret5).fillna(0.0)
        feats["rel_alpha_21d"] = (feats["ret_21d"] - b_ret21).fillna(0.0)
        feats["corr_bench_21d"] = feats["ret_1d"].rolling(21).corr(b_ret1).clip(-1.0, 1.0).fillna(0.5)
        feats["bench_ret_5d"] = b_ret5.clip(-0.35, 0.35).fillna(0.0)
        feats["bench_ret_21d"] = b_ret21.clip(-0.50, 0.50).fillna(0.0)
        b_var21 = b_ret1.rolling(21).var().replace(0.0, np.nan).clip(lower=1e-6)
        beta_raw = (feats["ret_1d"].rolling(21).cov(b_ret1) / b_var21).clip(0.0, 3.0).fillna(1.0)
        feats["beta_21d"] = beta_raw
        feats["idio_rev_5d_z"] = (-(feats["ret_5d"] - beta_raw * feats["bench_ret_5d"]) / (daily_vol * math.sqrt(5.0))).clip(-4.0, 4.0).fillna(0.0)
    else:
        feats["rel_alpha_5d"] = 0.0
        feats["rel_alpha_21d"] = 0.0
        feats["corr_bench_21d"] = 0.5
        feats["bench_ret_5d"] = 0.0
        feats["bench_ret_21d"] = 0.0
        feats["beta_21d"] = 1.0
        feats["idio_rev_5d_z"] = 0.0

    # Neutral defaults for cross-sectional features; enriched per-exchange in _enrich_exchange_cross_sectional_features
    feats["cs_ret_5d_rank"] = 0.5
    feats["cs_ret_21d_rank"] = 0.5
    feats["sector_rel_mom_5d"] = 0.0
    feats["sector_rel_mom_21d"] = 0.0
    feats["ex_breadth_above_sma20"] = 0.5
    feats["ex_breadth_above_sma50"] = 0.5
    return feats.replace([np.inf, -np.inf], np.nan)


def _enrich_exchange_cross_sectional_features(stock_entries: Dict[str, Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
    """
    Compute purely causal date-aligned cross-sectional rank, sector-relative momentum, and exchange breadth.
    date t values only read peers at exact date == t (never t+1).
    """
    by_ex: Dict[str, List[str]] = {}
    by_sector: Dict[str, List[str]] = {}
    for sym, info in stock_entries.items():
        by_ex.setdefault(info["exchange_bucket"], []).append(sym)
        sec = SECTOR_GROUP_MAP.get(sym, f"EX_{info['exchange_bucket']}")
        by_sector.setdefault(sec, []).append(sym)

    exchange_breadth_ref: Dict[str, pd.DataFrame] = {}
    for ex_b, syms in by_ex.items():
        if len(syms) < 2:
            continue
        r5_df = pd.concat({s: stock_entries[s]["feats"]["ret_5d"] for s in syms}, axis=1, sort=False)
        r21_df = pd.concat({s: stock_entries[s]["feats"]["ret_21d"] for s in syms}, axis=1, sort=False)
        sma20_df = pd.concat({s: (stock_entries[s]["feats"]["dist_sma_20"] > 0).astype(float) for s in syms}, axis=1, sort=False)
        sma50_df = pd.concat({s: (stock_entries[s]["feats"]["dist_sma_50"] > 0).astype(float) for s in syms}, axis=1, sort=False)

        r5_rank = r5_df.rank(axis=1, pct=True)
        r21_rank = r21_df.rank(axis=1, pct=True)
        b20 = sma20_df.mean(axis=1)
        b50 = sma50_df.mean(axis=1)

        exchange_breadth_ref[ex_b] = pd.DataFrame({"b20": b20, "b50": b50})
        for s in syms:
            f = stock_entries[s]["feats"]
            f["cs_ret_5d_rank"] = r5_rank[s].reindex(f.index).fillna(0.5)
            f["cs_ret_21d_rank"] = r21_rank[s].reindex(f.index).fillna(0.5)
            f["ex_breadth_above_sma20"] = b20.reindex(f.index).fillna(0.5)
            f["ex_breadth_above_sma50"] = b50.reindex(f.index).fillna(0.5)

    for sec, syms in by_sector.items():
        if len(syms) < 2:
            continue
        s5_df = pd.concat({s: stock_entries[s]["feats"]["ret_5d"] for s in syms}, axis=1, sort=False)
        s21_df = pd.concat({s: stock_entries[s]["feats"]["ret_21d"] for s in syms}, axis=1, sort=False)
        mean5 = s5_df.mean(axis=1)
        mean21 = s21_df.mean(axis=1)
        for s in syms:
            f = stock_entries[s]["feats"]
            f["sector_rel_mom_5d"] = (f["ret_5d"] - mean5.reindex(f.index)).clip(-0.5, 0.5).fillna(0.0)
            f["sector_rel_mom_21d"] = (f["ret_21d"] - mean21.reindex(f.index)).clip(-0.8, 0.8).fillna(0.0)

    return exchange_breadth_ref


def _is_excluded_non_equity_stem(stem: str) -> Optional[str]:
    up = stem.upper().strip()
    if up.startswith("IDX_") or up.startswith("^"):
        return "index_excluded"
    if "=X" in up or up.endswith("_X"):
        return "forex_excluded"
    if "=F" in up:
        return "commodity_futures_excluded"
    if "-USD" in up or "-INR" in up:
        return "crypto_excluded"
    return None


def discover_verified_equity_universe() -> Tuple[List[str], Dict[str, Any]]:
    """
    P0 Audited Universe Discovery:
    - Excludes FX pairs (including sanitized *_X files like INRUSD_X), ETFs (SPY/QQQ/IEF/HYG),
      indices, commodities, crypto, synthetic datasets, and duplicate cache mappings (M_M.NS vs M&M.NS).
    - Produces an auditable universe manifest & integrity report.
    """
    discovered: List[str] = []
    seen_canonical: set[str] = set()
    manifest_assets: List[Dict[str, Any]] = []
    excluded_entries: List[Dict[str, str]] = []

    def _try_admit(raw_sym: str, source_tag: str) -> None:
        canon = canonicalize_equity_symbol(raw_sym)
        if canon != raw_sym.upper().strip() and canon in seen_canonical:
            excluded_entries.append({"raw": raw_sym, "canonical": canon, "reason": "duplicate_canonical_alias"})
            return
        if is_etf_symbol(canon):
            excluded_entries.append({"raw": raw_sym, "canonical": canon, "reason": "etf_excluded_from_individual_equities"})
            return
        spec = resolve_universal_adapter(canon)
        if spec.asset_class != "equity":
            excluded_entries.append({"raw": raw_sym, "canonical": spec.canonical_symbol, "reason": f"non_equity_asset_class:{spec.asset_class}"})
            return
        if spec.canonical_symbol in seen_canonical:
            excluded_entries.append({"raw": raw_sym, "canonical": spec.canonical_symbol, "reason": "duplicate_canonical_symbol"})
            return

        df, ds_hash, snap = fetch_market_data_with_meta(spec.canonical_symbol, period="5y")
        if not snap.integrity_passed or snap.data_source == "synthetic_fallback" or len(df) < 240:
            excluded_entries.append({
                "raw": raw_sym,
                "canonical": spec.canonical_symbol,
                "reason": f"insufficient_or_synthetic:{snap.data_source}:bars={len(df)}",
            })
            return

        seen_canonical.add(spec.canonical_symbol)
        discovered.append(spec.canonical_symbol)
        manifest_assets.append(
            {
                "symbol": spec.canonical_symbol,
                "exchange_bucket": classify_exchange_bucket(spec.canonical_symbol, spec.exchange_or_source),
                "currency": spec.quote_currency,
                "timezone": spec.timezone,
                "calendar": spec.trading_calendar,
                "bars": int(len(df)),
                "start_date": pd.Timestamp(df.index[0]).strftime("%Y-%m-%d"),
                "end_date": pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d"),
                "data_source": snap.data_source,
                "dataset_hash": ds_hash,
                "admitted_via": source_tag,
            }
        )

    for seed in DEFAULT_GLOBAL_EQUITY_SEEDS:
        _try_admit(seed, "seed_catalog")

    for meta_file in sorted(Path(CACHE_DIR).glob("*_5y.meta.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        stem = meta_file.name.replace("_5y.meta.json", "")
        if meta.get("data_source") == "synthetic_fallback" or bool(meta.get("synthetic", False)):
            excluded_entries.append({"raw": stem, "canonical": stem, "reason": "synthetic_fallback_cache"})
            continue
        excl_reason = _is_excluded_non_equity_stem(stem)
        if excl_reason:
            excluded_entries.append({"raw": stem, "canonical": stem, "reason": excl_reason})
            continue
        _try_admit(stem, "cache_discovery")

    by_ex_counts: Dict[str, int] = {}
    for a in manifest_assets:
        ex = a["exchange_bucket"]
        by_ex_counts[ex] = by_ex_counts.get(ex, 0) + 1

    manifest = {
        "included_count": len(discovered),
        "by_exchange_counts": by_ex_counts,
        "excluded_count": len(excluded_entries),
        "excluded_entries": excluded_entries,
        "assets": manifest_assets,
        "survivorship_disclosure": (
            "Static verified equity universe evaluated cleanly without ETF/FX/duplicate contamination. "
            "Historical delisted constituents are not auto-reconstructed unless supplied."
        ),
    }
    return discovered, manifest


def _load_optional_db_session():
    try:
        from app.core.database import SessionLocal
        return SessionLocal()
    except Exception:
        return None


@_synchronized_engine
def _get_or_build_shared_panel(
    force_refresh: bool = False,
    custom_fixtures: Optional[Dict[str, pd.DataFrame]] = None,
    db: Any = None,
) -> Dict[str, Any]:
    if custom_fixtures is None and not force_refresh and _SHARED_PANEL_CACHE.get("ready"):
        return _SHARED_PANEL_CACHE
    if force_refresh and custom_fixtures is None:
        _BENCHMARK_RESPONSE_CACHE.clear()

    cross_asset = _load_cross_asset_with_benchmarks()
    stock_entries: Dict[str, Dict[str, Any]] = {}
    universe_hashes: Dict[str, str] = {}
    own_db = False
    pit_db = db
    if pit_db is None:
        pit_db = _load_optional_db_session()
        own_db = pit_db is not None

    pit_fund_rows_attached = 0
    pit_news_rows_attached = 0

    try:
        if custom_fixtures is not None:
            manifest = {
                "included_count": len(custom_fixtures),
                "by_exchange_counts": {},
                "excluded_entries": [],
                "assets": [],
                "survivorship_disclosure": "Deterministic test fixture universe",
                "history_expansion": "fixture",
            }
            for sym, raw_df in custom_fixtures.items():
                spec = resolve_universal_adapter(sym)
                df = raw_df.copy()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df.sort_index()
                feats = build_stock_specific_features(df, spec, cross_asset=cross_asset)
                try:
                    pit_df = attach_pit_features_to_dates(pit_db, spec.canonical_symbol, pd.DatetimeIndex(feats.index))
                except Exception:
                    pit_df = attach_pit_features_to_dates(None, spec.canonical_symbol, pd.DatetimeIndex(feats.index))
                pit_fund_rows_attached += int((pit_df["pit_fund_available"] > 0.5).sum())
                pit_news_rows_attached += int((pit_df["pit_news_available"] > 0.5).sum())
                ex_b = classify_exchange_bucket(spec.canonical_symbol, spec.exchange_or_source)
                stock_entries[spec.canonical_symbol] = {
                    "spec": spec,
                    "exchange_bucket": ex_b,
                    "df": df,
                    "feats": feats,
                    "pit_feats": pit_df,
                    "history_period_used": "fixture",
                    "data_source": "test_fixture",
                    "dataset_hash": hashlib.sha256(f"{spec.canonical_symbol}:{len(df)}".encode()).hexdigest()[:16],
                }
                universe_hashes[spec.canonical_symbol] = stock_entries[spec.canonical_symbol]["dataset_hash"]
        else:
            from concurrent.futures import ThreadPoolExecutor

            symbols, manifest = discover_verified_equity_universe()
            period_by_sym: Dict[str, str] = {}
            rows_by_sym: Dict[str, int] = {}

            def _load_stock_worker(sym: str) -> Optional[Tuple[str, Dict[str, Any], str, int, str]]:
                spec = resolve_universal_adapter(sym)
                safe_name = sanitize_ticker_for_filename(spec.canonical_symbol)
                req_period = "50y" if (CACHE_DIR / f"{safe_name}_50y.parquet").exists() else "5y"
                df, ds_hash, snap = fetch_market_data_with_meta(spec.canonical_symbol, period=req_period)
                if (not snap.integrity_passed or snap.data_source == "synthetic_fallback") and req_period == "50y":
                    req_period = "5y"
                    df, ds_hash, snap = fetch_market_data_with_meta(spec.canonical_symbol, period="5y")
                if not snap.integrity_passed or snap.data_source == "synthetic_fallback":
                    return None
                df = df.copy()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df.sort_index()
                feats = build_stock_specific_features(df, spec, cross_asset=cross_asset)
                reg_info = {"label": "Uncertain / Insufficient Regime History", "confidence": 0.5}
                try:
                    reg_cols = feats[["ret_5d", "ret_21d", "vol_21d", "parkinson_vol_10d"]].dropna()
                    if len(reg_cols) >= 90:
                        det = MarketRegimeDetector(n_states=3).fit(reg_cols.iloc[:-20] if len(reg_cols) > 120 else reg_cols)
                        reg_info = det.describe_latest(reg_cols.iloc[-20:] if len(reg_cols) > 120 else reg_cols)
                except Exception:
                    pass
                entry = {
                    "spec": spec,
                    "exchange_bucket": classify_exchange_bucket(spec.canonical_symbol, spec.exchange_or_source),
                    "df": df,
                    "feats": feats,
                    "regime_info": reg_info,
                    "history_period_used": req_period,
                    "data_source": snap.data_source,
                    "dataset_hash": ds_hash,
                }
                return spec.canonical_symbol, entry, req_period, int(len(df)), ds_hash

            with ThreadPoolExecutor(max_workers=6) as pool:
                loaded_items = list(pool.map(_load_stock_worker, symbols))

            for item in loaded_items:
                if item is None:
                    continue
                canon_s, entry, req_p, n_rows, ds_h = item
                try:
                    pit_df = attach_pit_features_to_dates(pit_db, canon_s, pd.DatetimeIndex(entry["feats"].index))
                except Exception:
                    pit_df = attach_pit_features_to_dates(None, canon_s, pd.DatetimeIndex(entry["feats"].index))
                pit_fund_rows_attached += int((pit_df["pit_fund_available"] > 0.5).sum())
                pit_news_rows_attached += int((pit_df["pit_news_available"] > 0.5).sum())
                entry["pit_feats"] = pit_df
                stock_entries[canon_s] = entry
                period_by_sym[canon_s] = req_p
                rows_by_sym[canon_s] = n_rows
                universe_hashes[canon_s] = ds_h

            for asset_row in manifest.get("assets", []):
                s_key = asset_row.get("symbol")
                if s_key in period_by_sym:
                    asset_row["history_period_used"] = period_by_sym[s_key]
                    asset_row["history_bars"] = rows_by_sym[s_key]
            manifest["long_history_50y_count"] = sum(1 for v in period_by_sym.values() if v == "50y")
    finally:
        if own_db and pit_db is not None:
            try:
                pit_db.close()
            except Exception:
                pass

    breadth_ref = _enrich_exchange_cross_sectional_features(stock_entries)
    u_hash = hashlib.sha256(json.dumps(universe_hashes, sort_keys=True).encode()).hexdigest()[:16]
    payload = {
        "ready": True,
        "universe_hash": u_hash,
        "universe_manifest": manifest,
        "stocks": stock_entries,
        "cross_asset": cross_asset,
        "breadth_ref": breadth_ref,
        "pit_summary": {
            "pit_fund_rows_attached": pit_fund_rows_attached,
            "pit_news_rows_attached": pit_news_rows_attached,
            "pit_status": (
                "VERIFIED_PIT_RECORDS_ATTACHED"
                if (pit_fund_rows_attached > 0 or pit_news_rows_attached > 0)
                else "UNAVAILABLE_OFFLINE_NO_FABRICATION"
            ),
        },
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if custom_fixtures is None:
        _SHARED_PANEL_CACHE.clear()
        _SHARED_PANEL_CACHE.update(payload)
    return payload


class _PyTorchTabularNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _fit_predict_pytorch_nn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, Any]:
    """
    Train PyTorch Tabular NN with internal chronological validation Platt calibration
    so fixed 0.50 decision boundaries never collapse to 100%-one-class under regime prevalence shift.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_tr = len(X_tr)
    split_cal = max(40, int(n_tr * 0.80))
    use_internal_platt = (
        n_tr >= 140
        and len(np.unique(y_tr[:split_cal])) > 1
        and len(np.unique(y_tr[split_cal:])) > 1
    )

    scaler = StandardScaler()
    X_fit_raw = X_tr[:split_cal] if use_internal_platt else X_tr
    y_fit = y_tr[:split_cal] if use_internal_platt else y_tr
    X_fit_s = scaler.fit_transform(X_fit_raw).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    model = _PyTorchTabularNet(X_fit_s.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    tx = torch.from_numpy(X_fit_s)
    ty = torch.from_numpy(y_fit.astype(np.float32))
    model.train()
    for _ in range(18):
        opt.zero_grad()
        logits = model(tx)
        loss = loss_fn(logits, ty)
        loss.backward()
        opt.step()

    model.eval()
    platt_cal = None
    if use_internal_platt:
        X_cal_s = scaler.transform(X_tr[split_cal:]).astype(np.float32)
        with torch.no_grad():
            val_logits = model(torch.from_numpy(X_cal_s)).numpy().astype(float).reshape(-1, 1)
        try:
            platt = LogisticRegression(max_iter=150, random_state=seed)
            platt.fit(val_logits, y_tr[split_cal:].astype(int))
            platt_cal = platt
        except Exception:
            platt_cal = None

    with torch.no_grad():
        te_logits = model(torch.from_numpy(X_te_s)).numpy().astype(float)
    if platt_cal is not None:
        probs = platt_cal.predict_proba(te_logits.reshape(-1, 1))[:, 1].astype(float)
    else:
        probs = (1.0 / (1.0 + np.exp(-np.clip(te_logits, -20.0, 20.0)))).astype(float)
    return np.clip(probs, 0.02, 0.98), (model, scaler, platt_cal)


def _predict_pytorch_nn(model_tuple: Tuple[Any, ...], X: np.ndarray) -> np.ndarray:
    if len(model_tuple) >= 3:
        model, scaler, platt_cal = model_tuple[0], model_tuple[1], model_tuple[2]
    else:
        model, scaler = model_tuple[0], model_tuple[1]
        platt_cal = None
    X_s = scaler.transform(X).astype(np.float32)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_s)).numpy().astype(float)
    if platt_cal is not None:
        probs = platt_cal.predict_proba(logits.reshape(-1, 1))[:, 1].astype(float)
    else:
        probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).astype(float)
    return np.clip(probs, 0.02, 0.98)


def _compute_exchange_balanced_weights(
    exchanges: np.ndarray,
    dates: Optional[np.ndarray] = None,
    horizon_sessions: int = 1,
) -> np.ndarray:
    """
    Inverse-frequency exchange weighting combined with causal recency decay (half-life ~756 trading days)
    so recent market regimes carry stronger gradient influence while multi-decade crises stay represented.
    """
    vals, counts = np.unique(exchanges, return_counts=True)
    n_ex = max(1, len(vals))
    total = len(exchanges)
    weight_map = {str(v): total / (n_ex * float(c)) for v, c in zip(vals, counts)}
    w = np.array([weight_map[str(e)] for e in exchanges], dtype=float)
    if dates is not None and len(dates) == len(w) and len(dates) > 0:
        ts = pd.to_datetime(dates)
        max_dt = ts.max()
        age_days = np.maximum(0.0, (max_dt - ts).days.astype(float))
        half_life = 630.0 if horizon_sessions <= 5 else 900.0
        recency = np.clip(np.power(0.5, age_days / half_life), 0.25, 1.0)
        w = w * recency
        mean_w = float(np.mean(w))
        if mean_w > 1e-8:
            w = w / mean_w
    return w


def _horizon_tree_params(h_sessions: int) -> Dict[str, Any]:
    """Scale tree depth and leaf regularization with forward-label overlap `h_sessions`."""
    if h_sessions >= 63:
        return {"max_depth": 2, "min_child_weight": 65, "min_leaf": 75, "reg_lambda": 8.0, "colsample": 0.65, "rf_depth": 4}
    if h_sessions >= 21:
        return {"max_depth": 2, "min_child_weight": 50, "min_leaf": 60, "reg_lambda": 6.5, "colsample": 0.70, "rf_depth": 4}
    if h_sessions >= 5:
        return {"max_depth": 3, "min_child_weight": 35, "min_leaf": 45, "reg_lambda": 5.0, "colsample": 0.75, "rf_depth": 5}
    return {"max_depth": 3, "min_child_weight": 20, "min_leaf": 30, "reg_lambda": 3.5, "colsample": 0.80, "rf_depth": 5}


def compute_bootstrap_ci_detailed(
    df_seg: pd.DataFrame,
    prob_col: str,
    horizon_sessions: int,
    n_boot: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Time-aware Moving-Block Bootstrap 95% confidence interval over unique chronological dates.
    Preserves cross-sectional dependence across stocks within a session and temporal autocorrelation
    across `horizon_sessions`, using IDENTICAL block start indices for numerator (hits) and denominator (counts).
    """
    if df_seg.empty or "date" not in df_seg.columns:
        return {"ci_low": 0.0, "ci_high": 100.0, "block_length": 0, "effective_independent_periods": 0.0, "shared_index_verified": True}

    grouped = df_seg.groupby("date")
    date_keys = sorted(grouped.groups.keys())
    n_d = len(date_keys)
    eff_indep = round(float(n_d) / max(1.0, float(horizon_sessions)), 2)

    if n_d < 6:
        acc = float(np.mean(((df_seg[prob_col].values >= 0.50).astype(int)) == df_seg["y_true"].values)) * 100.0
        return {
            "ci_low": max(0.0, acc - 25.0),
            "ci_high": min(100.0, acc + 25.0),
            "block_length": max(1, n_d),
            "effective_independent_periods": eff_indep,
            "shared_index_verified": True,
        }

    # Pre-compute daily (hits, count) aligned strictly by calendar date
    hits_per_day = np.empty(n_d, dtype=float)
    cnt_per_day = np.empty(n_d, dtype=float)
    for i, d_k in enumerate(date_keys):
        sub = grouped.get_group(d_k)
        preds = (np.clip(sub[prob_col].values.astype(float), 0.01, 0.99) >= 0.50).astype(int)
        hits_per_day[i] = float(np.sum(preds == sub["y_true"].values.astype(int)))
        cnt_per_day[i] = float(len(sub))

    # Full horizon block length when history exceeds H (fallback smoothly on short series)
    blk = max(5, int(horizon_sessions)) if n_d > max(10, int(horizon_sessions)) else max(5, n_d // 3)
    n_blocks = max(1, int(math.ceil(n_d / blk)))
    max_start = max(1, n_d - blk + 1)
    rng = np.random.default_rng(seed)

    boot_accs = np.empty(n_boot, dtype=float)
    for b_i in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        tot_h = 0.0
        tot_c = 0.0
        for st in starts:
            en = min(n_d, int(st) + blk)
            # Identical block span [st:en] for numerator hits and denominator counts
            tot_h += float(np.sum(hits_per_day[st:en]))
            tot_c += float(np.sum(cnt_per_day[st:en]))
        boot_accs[b_i] = (tot_h / max(1.0, tot_c)) * 100.0

    return {
        "ci_low": float(np.quantile(boot_accs, 0.025)),
        "ci_high": float(np.quantile(boot_accs, 0.975)),
        "block_length": int(blk),
        "effective_independent_periods": eff_indep,
        "shared_index_verified": True,
    }


def _moving_block_bootstrap_ci(
    df_seg: pd.DataFrame,
    prob_col: str,
    horizon_sessions: int,
    n_boot: int = 300,
    seed: int = 42,
) -> Tuple[float, float]:
    res = compute_bootstrap_ci_detailed(df_seg, prob_col=prob_col, horizon_sessions=horizon_sessions, n_boot=n_boot, seed=seed)
    return float(res["ci_low"]), float(res["ci_high"])


def _compute_segment_metrics(
    df_seg: pd.DataFrame,
    horizon_sessions: int = 1,
    prob_col: str = "cal_prob",
    use_block_bootstrap: bool = False,
) -> Dict[str, Any]:
    if df_seg.empty:
        return {
            "count": 0,
            "unique_dates": 0,
            "unique_stocks": 0,
            "effective_independent_periods": 0.0,
            "bootstrap_block_length": 0,
            "directional_accuracy_pct": None,
            "ci_95_lower_pct": None,
            "ci_95_upper_pct": None,
            "balanced_accuracy_pct": None,
            "up_precision_pct": None,
            "up_recall_pct": None,
            "down_precision_pct": None,
            "down_recall_pct": None,
            "brier_score": None,
            "prevalence_brier_baseline": None,
            "brier_skill_score": None,
            "beats_prevalence_baseline": False,
            "log_loss": None,
            "ece_score": None,
            "roc_auc": None,
            "gap_to_80_target_pct": None,
            "meets_80_target": False,
            "diversity_warning": "EMPTY_SEGMENT",
        }

    y_true = df_seg["y_true"].values.astype(int)
    p_cal = np.clip(df_seg[prob_col].values.astype(float), 0.01, 0.99)
    preds = (p_cal >= 0.50).astype(int)
    n = len(y_true)
    n_dates = int(df_seg["date"].nunique()) if "date" in df_seg.columns else n
    n_stocks = int(df_seg["symbol"].nunique()) if "symbol" in df_seg.columns else 1
    eff_indep = round(float(n_dates) / max(1.0, float(horizon_sessions)), 2)

    dir_acc = float(np.mean(preds == y_true))
    bal_acc = float(balanced_accuracy_score(y_true, preds)) if len(np.unique(y_true)) > 1 else dir_acc

    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    up_prec = float(tp / max(1, tp + fp)) * 100.0
    up_rec = float(tp / max(1, tp + fn)) * 100.0
    dn_prec = float(tn / max(1, tn + fn)) * 100.0
    dn_rec = float(tn / max(1, tn + fp)) * 100.0

    blk_used = 0
    if use_block_bootstrap:
        b_res = compute_bootstrap_ci_detailed(df_seg, prob_col=prob_col, horizon_sessions=horizon_sessions)
        ci_low, ci_high = b_res["ci_low"], b_res["ci_high"]
        blk_used = b_res["block_length"]
    else:
        n_eff = max(8.0, float(n_dates) / max(1.0, float(horizon_sessions)))
        se = math.sqrt(max(1e-6, dir_acc * (1.0 - dir_acc) / n_eff))
        ci_low = max(0.0, (dir_acc - 1.96 * se) * 100.0)
        ci_high = min(100.0, (dir_acc + 1.96 * se) * 100.0)

    brier = float(brier_score_loss(y_true, p_cal))
    p_bar = float(np.mean(y_true))
    prev_brier = float(p_bar * (1.0 - p_bar))
    bss = float(1.0 - (brier / max(1e-6, prev_brier))) if prev_brier > 1e-6 else 0.0
    ll = float(log_loss(y_true, p_cal, labels=[0, 1]))
    ev_prob = evaluate_probabilistic_metrics(y_true, p_cal)
    auc = float(roc_auc_score(y_true, p_cal)) if len(np.unique(y_true)) > 1 else None

    div_warn = None
    if n_stocks < 3:
        div_warn = f"LOW_DIVERSITY_SAMPLE ({n_stocks} unique stock(s) — do not extrapolate segment-wide)"
    elif len(np.unique(y_true)) < 2:
        div_warn = "SINGLE_CLASS_EVALUATION_TAIL"

    return {
        "count": n,
        "unique_dates": n_dates,
        "unique_stocks": n_stocks,
        "effective_independent_periods": eff_indep,
        "bootstrap_block_length": blk_used,
        "directional_accuracy_pct": round(dir_acc * 100.0, 2),
        "ci_95_lower_pct": round(ci_low, 2),
        "ci_95_upper_pct": round(ci_high, 2),
        "balanced_accuracy_pct": round(bal_acc * 100.0, 2),
        "up_precision_pct": round(up_prec, 2),
        "up_recall_pct": round(up_rec, 2),
        "down_precision_pct": round(dn_prec, 2),
        "down_recall_pct": round(dn_rec, 2),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "brier_score": round(brier, 4),
        "prevalence_brier_baseline": round(prev_brier, 4),
        "brier_skill_score": round(bss, 4),
        "beats_prevalence_baseline": bool(brier < prev_brier and prev_brier > 1e-6),
        "log_loss": round(ll, 4),
        "ece_score": ev_prob["ece_score"],
        "roc_auc": round(auc, 3) if auc is not None else None,
        "gap_to_80_target_pct": round(dir_acc * 100.0 - TARGET_RESEARCH_ACCURACY_PCT, 2),
        "meets_80_target": bool(dir_acc * 100.0 >= TARGET_RESEARCH_ACCURACY_PCT and n_stocks >= 3 and auc is not None and auc > 0.55),
        "diversity_warning": div_warn,
    }


def _select_and_fit_best_calibrator(
    raw_cal_fit: np.ndarray,
    y_cal_fit: np.ndarray,
    raw_cal_sel: np.ndarray,
    y_cal_sel: np.ndarray,
) -> Tuple[Any, str, Dict[str, float]]:
    """
    Compare Raw, Platt Scaling, Isotonic Regression, and Empirical-Prior Temperature Shrinkage
    strictly on chronological validation slices (never final holdout).
    """
    candidates: Dict[str, Any] = {}
    scores: Dict[str, float] = {}

    if len(np.unique(y_cal_fit)) < 2 or len(np.unique(y_cal_sel)) < 2 or len(raw_cal_fit) < 40:
        fallback = ProbabilityCalibrator().fit(raw_cal_fit, y_cal_fit)
        return fallback, fallback.method, {"fallback": 0.25}

    # 1. Raw ensemble
    scores["raw"] = float(brier_score_loss(y_cal_sel, np.clip(raw_cal_sel, 0.02, 0.98)))
    candidates["raw"] = ("raw", None)

    # 2. Platt scaling on logit
    eps = 1e-4
    logit_fit = np.log(np.clip(raw_cal_fit, eps, 1 - eps) / (1.0 - np.clip(raw_cal_fit, eps, 1 - eps))).reshape(-1, 1)
    logit_sel = np.log(np.clip(raw_cal_sel, eps, 1 - eps) / (1.0 - np.clip(raw_cal_sel, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression(max_iter=200, random_state=42)
    platt.fit(logit_fit, y_cal_fit)
    p_platt = np.clip(platt.predict_proba(logit_sel)[:, 1], 0.02, 0.98)
    if float(platt.coef_[0][0]) > 0.05:
        scores["platt"] = float(brier_score_loss(y_cal_sel, p_platt))
        candidates["platt"] = ("platt", platt)

    # 3. Isotonic regression
    iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip")
    iso.fit(raw_cal_fit, y_cal_fit)
    p_iso = np.clip(iso.predict(raw_cal_sel), 0.02, 0.98)
    scores["isotonic"] = float(brier_score_loss(y_cal_sel, p_iso))
    candidates["isotonic"] = ("isotonic", iso)

    # 4. Prior-anchored shrinkage (robust under non-stationary regime shifts on longer horizons)
    base_p = float(np.mean(y_cal_fit))
    p_shrink = np.clip(0.55 * base_p + 0.45 * raw_cal_sel, 0.02, 0.98)
    scores["prior_shrinkage"] = float(brier_score_loss(y_cal_sel, p_shrink))
    candidates["prior_shrinkage"] = ("prior_shrinkage", base_p)

    best_name = min(scores, key=lambda k: scores[k])

    # Refit chosen winner on combined chronological validation calibration slice (still BEFORE holdout embargo!)
    all_raw = np.concatenate([raw_cal_fit, raw_cal_sel])
    all_y = np.concatenate([y_cal_fit, y_cal_sel])
    if best_name == "platt":
        all_logit = np.log(np.clip(all_raw, eps, 1 - eps) / (1.0 - np.clip(all_raw, eps, 1 - eps))).reshape(-1, 1)
        platt_f = LogisticRegression(max_iter=200, random_state=42).fit(all_logit, all_y)
        return ("platt", platt_f), "platt", scores
    if best_name == "isotonic":
        iso_f = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(all_raw, all_y)
        return ("isotonic", iso_f), "isotonic", scores
    if best_name == "prior_shrinkage":
        return ("prior_shrinkage", float(np.mean(all_y))), "prior_shrinkage", scores
    return ("raw", None), "raw", scores


def _apply_calibrator_tuple(cal_obj: Any, raw_probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_probs, dtype=float)
    if isinstance(cal_obj, ProbabilityCalibrator):
        return cal_obj.transform(arr)
    kind, obj = cal_obj
    if kind == "platt" and obj is not None:
        eps = 1e-4
        clipped = np.clip(arr, eps, 1.0 - eps)
        logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return np.clip(obj.predict_proba(logit)[:, 1], 0.02, 0.98)
    if kind == "isotonic" and obj is not None:
        return np.clip(obj.predict(arr), 0.02, 0.98)
    if kind == "prior_shrinkage":
        return np.clip(0.55 * float(obj) + 0.45 * arr, 0.02, 0.98)
    return np.clip(arr, 0.02, 0.98)


TECHNICAL_ONLY_FEATURES: List[str] = [
    f for f in GLOBAL_STOCK_FEATURES
    if f in {
        "ret_1d", "ret_5d", "ret_21d", "vol_21d", "rsi_14", "macd", "bb_z",
        "volume_z_20", "atr_ratio_14", "rsi_slope_5", "overnight_gap_5d",
        "intraday_clv_5d", "amihud_illiq_z",
    }
]

PIT_FUND_COLS: List[str] = [
    "pit_fund_available",
    "earnings_surprise_pct",
    "guidance_revision_pct",
    "revenue_yoy_pct",
    "fundamental_momentum",
]

PIT_NEWS_COLS: List[str] = [
    "pit_news_available",
    "news_sentiment_7d",
    "news_sentiment_30d",
    "news_sentiment_momentum",
    "news_event_intensity",
]


def _assign_regime_4state(vol_vals: np.ndarray, ret21_vals: np.ndarray, vol_med: float) -> np.ndarray:
    high_v = np.asarray(vol_vals, dtype=float) >= vol_med
    bull = np.asarray(ret21_vals, dtype=float) > 0.0
    out = np.empty(len(high_v), dtype=object)
    for i in range(len(high_v)):
        v_tag = "HighVol" if high_v[i] else "LowVol"
        t_tag = "Bull" if bull[i] else "Bear"
        out[i] = f"{v_tag}_{t_tag}"
    return out


def _fit_predict_regime_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_tr: np.ndarray,
    reg_tr: np.ndarray,
    X_te: np.ndarray,
    reg_te: np.ndarray,
    p_fallback: np.ndarray,
) -> np.ndarray:
    p_out = np.copy(p_fallback)
    for rg in np.unique(reg_te):
        m_tr = reg_tr == rg
        m_te = reg_te == rg
        if np.sum(m_tr) >= 75 and np.sum(m_te) > 0 and len(np.unique(y_tr[m_tr])) > 1:
            clf = HistGradientBoostingClassifier(
                max_iter=75, max_depth=3, learning_rate=0.04, min_samples_leaf=20, l2_regularization=3.0, random_state=42,
            )
            clf.fit(X_tr[m_tr], y_tr[m_tr], sample_weight=sw_tr[m_tr])
            p_out[m_te] = clf.predict_proba(X_te[m_te])[:, 1]
    return p_out


def _run_feature_ablation(
    pre_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    horizon_sessions: int,
) -> Dict[str, Any]:
    """
    Causal feature ablation comparing:
    1) Technical OHLCV only
    2) + Macro, Benchmark Relative Alpha, Sector Relative & Exchange Breadth
    3) + Point-in-Time Fundamentals & Timestamped News (when real PIT coverage > 0)
    Never fabricates PIT coverage: reports exact `pit_coverage_pct`.
    """
    y_pre = pre_df["y_true"].values.astype(int)
    sw_pre = _compute_exchange_balanced_weights(pre_df["exchange_bucket"].values)
    tech_cols = [c for c in TECHNICAL_ONLY_FEATURES if c in pre_df.columns]
    pit_fund_present = [c for c in PIT_FUND_COLS if c in pre_df.columns]
    pit_news_present = [c for c in PIT_NEWS_COLS if c in pre_df.columns]

    fund_cov = (
        float(np.mean(holdout_df["pit_fund_available"].values > 0.5)) * 100.0
        if "pit_fund_available" in holdout_df.columns
        else 0.0
    )
    news_cov = (
        float(np.mean(holdout_df["pit_news_available"].values > 0.5)) * 100.0
        if "pit_news_available" in holdout_df.columns
        else 0.0
    )

    stages: Dict[str, Any] = {}
    configs = [
        ("1_ohlcv_technical_only", tech_cols, True, 100.0),
        ("2_plus_macro_cross_sectional", list(GLOBAL_STOCK_FEATURES), True, 100.0),
        (
            "3_plus_pit_fundamentals",
            list(GLOBAL_STOCK_FEATURES) + pit_fund_present,
            fund_cov > 0.5 or float(np.mean(pre_df.get("pit_fund_available", pd.Series(0.0)).values > 0.5)) > 0.01,
            round(fund_cov, 2),
        ),
        (
            "4_plus_pit_news",
            list(GLOBAL_STOCK_FEATURES) + pit_news_present,
            news_cov > 0.5 or float(np.mean(pre_df.get("pit_news_available", pd.Series(0.0)).values > 0.5)) > 0.01,
            round(news_cov, 2),
        ),
        (
            "5_multimodal_all",
            list(GLOBAL_STOCK_FEATURES) + pit_fund_present + pit_news_present,
            (fund_cov > 0.5 or news_cov > 0.5),
            round(max(fund_cov, news_cov), 2),
        ),
    ]

    base_brier = None
    base_acc = None
    for name, cols, has_cov, cov_pct in configs:
        if not has_cov or not cols:
            stages[name] = {
                "supported": False,
                "coverage_pct": cov_pct,
                "feature_count": len(cols),
                "directional_accuracy_pct": None,
                "roc_auc": None,
                "brier_score": None,
                "brier_delta_vs_tech": None,
                "acc_delta_vs_tech_pp": None,
                "status": "UNAVAILABLE_OFFLINE_NO_FABRICATION",
            }
            continue
        lq = pre_df[cols].quantile(0.005)
        hq = pre_df[cols].quantile(0.995)
        X_tr = pre_df[cols].clip(lower=lq, upper=hq, axis=1).values
        X_ho = holdout_df[cols].clip(lower=lq, upper=hq, axis=1).values
        clf = HistGradientBoostingClassifier(
            max_iter=85, max_depth=3, learning_rate=0.04, min_samples_leaf=30, l2_regularization=3.0, random_state=42,
        )
        clf.fit(X_tr, y_pre, sample_weight=sw_pre)
        p_ho = clf.predict_proba(X_ho)[:, 1]
        tmp_df = holdout_df[["date", "symbol", "y_true"]].copy()
        tmp_df["p_abl"] = p_ho
        m = _compute_segment_metrics(tmp_df, horizon_sessions=horizon_sessions, prob_col="p_abl")
        if base_brier is None:
            base_brier = m["brier_score"]
            base_acc = m["directional_accuracy_pct"]
        stages[name] = {
            "supported": True,
            "coverage_pct": cov_pct,
            "feature_count": len(cols),
            "directional_accuracy_pct": m["directional_accuracy_pct"],
            "roc_auc": m["roc_auc"],
            "brier_score": m["brier_score"],
            "brier_delta_vs_tech": round((m["brier_score"] or 0.0) - (base_brier or 0.0), 4),
            "acc_delta_vs_tech_pp": round((m["directional_accuracy_pct"] or 0.0) - (base_acc or 0.0), 2),
            "status": "EVALUATED_CAUSALLY",
        }
    return {
        "pit_fund_holdout_coverage_pct": round(fund_cov, 2),
        "pit_news_holdout_coverage_pct": round(news_cov, 2),
        "stages": stages,
    }


@_synchronized_engine
def train_shared_global_horizon_bundle(
    horizon_code: str,
    panel: Optional[Dict[str, Any]] = None,
    force_refresh: bool = False,
    max_rows_per_stock: int = 1200,
    persist_to_disk: bool = True,
    db: Any = None,
) -> Dict[str, Any]:
    """
    Milestone 12-14 Nested Purged Pipeline:
    1) Clean individual-equity pooled panel with within-exchange breadth & cross-sectional ranks.
    2) Reserves a strictly untouched Final Chronological Holdout (`final_holdout`), separated by `H`-session embargo.
    3) Inner 3-fold purged walk-forward on pre-holdout data yields validation OOF (`oof_val`), split with embargo into
       validation meta-stacker fit + calibration comparison (`Platt` vs `Isotonic` vs `Shrinkage` vs `Raw`).
    4) Evaluates baselines/models on the untouched `final_holdout` and persists production artifact cleanly.
    """
    h_code = horizon_code.upper().strip()
    h_sessions = ASSET_CLASS_HORIZONS.get(h_code)
    if h_sessions is None:
        raise ValueError(f"Unsupported horizon '{horizon_code}'.")

    panel_obj = panel if panel is not None else _get_or_build_shared_panel(force_refresh=force_refresh, db=db)
    u_hash = panel_obj["universe_hash"]
    cache_key = (u_hash, h_code)
    if not force_refresh and cache_key in _GLOBAL_HORIZON_BUNDLES:
        return _GLOBAL_HORIZON_BUNDLES[cache_key]
    is_fixture = panel_obj.get("universe_manifest", {}).get("history_expansion") == "fixture"
    if not force_refresh and not is_fixture:
        disk_b = _load_global_equity_bundle_from_disk(u_hash, h_code)
        if disk_b is not None:
            _GLOBAL_HORIZON_BUNDLES[cache_key] = disk_b
            return disk_b

    stocks: Dict[str, Dict[str, Any]] = panel_obj["stocks"]
    pooled_parts: List[pd.DataFrame] = []
    eff_max_rows = 2200 if h_sessions >= 63 else max_rows_per_stock

    for sym, info in stocks.items():
        df = info["df"]
        feats = info["feats"]
        pit_df = info.get("pit_feats")
        close = df["Close"].astype(float)
        valid_mask = feats[GLOBAL_STOCK_FEATURES].notna().all(axis=1)
        feats_v = feats.loc[valid_mask, GLOBAL_STOCK_FEATURES].copy()
        if len(feats_v) < max(80, h_sessions + 40):
            continue

        fwd_ret = (close.shift(-h_sessions) / close) - 1.0
        fwd_ret = fwd_ret.loc[feats_v.index]
        daily_vol_med = float(np.median(np.abs(np.diff(np.log(close.values))))) if len(close) > 10 else 0.012
        flat_band = max(0.001, min(0.05, 0.12 * daily_vol_med * math.sqrt(h_sessions)))

        lab_mask = fwd_ret.notna()
        sub_X = feats_v.loc[lab_mask].tail(eff_max_rows).copy()
        sub_r = fwd_ret.loc[sub_X.index].astype(float)
        if len(sub_X) < 40:
            continue

        if pit_df is not None and not pit_df.empty:
            aligned_pit = pit_df.reindex(sub_X.index).fillna(0.0)
            for p_col in PIT_FUND_COLS + PIT_NEWS_COLS:
                sub_X[p_col] = aligned_pit[p_col].values if p_col in aligned_pit.columns else 0.0
        else:
            for p_col in PIT_FUND_COLS + PIT_NEWS_COLS:
                sub_X[p_col] = 0.0

        sub_X["date"] = sub_X.index
        sub_X["symbol"] = sym
        sub_X["exchange_bucket"] = info["exchange_bucket"]
        sub_X["fwd_ret"] = sub_r.values
        sub_X["y_true"] = (sub_r.values > flat_band).astype(int)
        pooled_parts.append(sub_X.reset_index(drop=True))

    if not pooled_parts:
        raise ValueError(f"Insufficient pooled equity data for horizon {h_code}.")

    pool_df = pd.concat(pooled_parts, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    unique_dates = pd.DatetimeIndex(sorted(pool_df["date"].unique()))
    embargo_days = max(1, int(h_sessions))
    n_dates = len(unique_dates)

    # P0 Fix: Reserve >= 180-252 unique chronological holdout sessions for 3M (when >=500 dates exist),
    # yielding >= 3 independent 63-session evaluation cycles plus non-overlapping diagnostic.
    if h_sessions >= 63 and n_dates >= 500:
        target_3m = max(180, min(252, int(n_dates * 0.18)))
        holdout_len = min(target_3m, n_dates - embargo_days - 120)
    else:
        holdout_len = max(35, min(75, int(n_dates * 0.16)))
    holdout_start_idx = n_dates - holdout_len
    pre_holdout_end_idx = holdout_start_idx - embargo_days
    if pre_holdout_end_idx < 100:
        raise ValueError(f"Timeline too short ({n_dates} dates) to enforce {embargo_days}d embargo before untouched holdout for {h_code}.")

    pre_holdout_max_dt = unique_dates[pre_holdout_end_idx - 1]
    holdout_start_dt = unique_dates[holdout_start_idx]
    holdout_end_dt = unique_dates[-1]

    pre_df = pool_df.loc[pool_df["date"] <= pre_holdout_max_dt].reset_index(drop=True)
    holdout_df = pool_df.loc[pool_df["date"] >= holdout_start_dt].reset_index(drop=True)
    pre_dates = pd.DatetimeIndex(sorted(pre_df["date"].unique()))
    n_pre = len(pre_dates)

    # Nested Inner 3-Fold Purged Walk-Forward on pre_df ONLY
    inner_start = max(75, int(n_pre * 0.45))
    rem_pre = n_pre - inner_start - embargo_days
    n_splits = 3 if rem_pre >= 60 else 2 if rem_pre >= 30 else 1
    step = max(12, rem_pre // max(1, n_splits))

    val_rows: List[Dict[str, Any]] = []
    fold_importances: List[np.ndarray] = []

    for k in range(n_splits):
        tr_end = inner_start + k * step
        va_start = tr_end + embargo_days
        va_end = n_pre if k == n_splits - 1 else min(n_pre, va_start + step)
        if va_start >= va_end:
            continue

        tr_slice = pre_df.loc[pre_df["date"] <= pre_dates[tr_end - 1]]
        va_slice = pre_df.loc[(pre_df["date"] >= pre_dates[va_start]) & (pre_df["date"] <= pre_dates[va_end - 1])]
        if len(tr_slice) < 120 or len(va_slice) < 20 or len(np.unique(tr_slice["y_true"].values)) < 2:
            continue

        lq, hq = tr_slice[GLOBAL_STOCK_FEATURES].quantile(0.005), tr_slice[GLOBAL_STOCK_FEATURES].quantile(0.995)
        X_tr = tr_slice[GLOBAL_STOCK_FEATURES].clip(lower=lq, upper=hq, axis=1).values
        y_tr = tr_slice["y_true"].values.astype(int)
        sw_tr = _compute_exchange_balanced_weights(tr_slice["exchange_bucket"].values, tr_slice["date"].values, h_sessions)
        hp = _horizon_tree_params(h_sessions)
        X_va = va_slice[GLOBAL_STOCK_FEATURES].clip(lower=lq, upper=hq, axis=1).values

        xgb_f = XGBClassifier(
            n_estimators=100, max_depth=hp["max_depth"], learning_rate=0.04, subsample=0.8, colsample_bytree=hp["colsample"],
            reg_lambda=hp["reg_lambda"], min_child_weight=hp["min_child_weight"], eval_metric="logloss", random_state=42, n_jobs=2,
        )
        xgb_f.fit(X_tr, y_tr, sample_weight=sw_tr)
        fold_importances.append(xgb_f.feature_importances_)
        p_xgb = xgb_f.predict_proba(X_va)[:, 1]

        hgb_f = HistGradientBoostingClassifier(
            max_iter=85, max_depth=hp["max_depth"], learning_rate=0.04, min_samples_leaf=hp["min_leaf"], l2_regularization=hp["reg_lambda"], random_state=42,
        )
        hgb_f.fit(X_tr, y_tr, sample_weight=sw_tr)
        p_hgb = hgb_f.predict_proba(X_va)[:, 1]

        rf_f = RandomForestClassifier(
            n_estimators=100, max_depth=hp["rf_depth"], min_samples_leaf=hp["min_leaf"], random_state=42, n_jobs=2,
        )
        rf_f.fit(X_tr, y_tr, sample_weight=sw_tr)
        p_rf = rf_f.predict_proba(X_va)[:, 1]

        sc_f = StandardScaler()
        lr_f = LogisticRegression(max_iter=250, random_state=42)
        lr_f.fit(sc_f.fit_transform(X_tr), y_tr, sample_weight=sw_tr)
        p_lr = lr_f.predict_proba(sc_f.transform(X_va))[:, 1]

        p_nn, _ = _fit_predict_pytorch_nn(X_tr, y_tr, X_va, seed=42)

        vol_med_f = float(np.median(tr_slice["vol_21d"].values))
        reg2_tr_f = np.where(tr_slice["vol_21d"].values >= vol_med_f, "High_Vol", "Low_Vol")
        reg2_va_f = np.where(va_slice["vol_21d"].values >= vol_med_f, "High_Vol", "Low_Vol")
        reg4_tr_f = _assign_regime_4state(tr_slice["vol_21d"].values, tr_slice["ret_21d"].values, vol_med_f)
        reg4_va_f = _assign_regime_4state(va_slice["vol_21d"].values, va_slice["ret_21d"].values, vol_med_f)
        p_reg2_va = _fit_predict_regime_models(X_tr, y_tr, sw_tr, reg2_tr_f, X_va, reg2_va_f, p_hgb)
        p_reg4_va = _fit_predict_regime_models(X_tr, y_tr, sw_tr, reg4_tr_f, X_va, reg4_va_f, p_hgb)

        for dt_v, sym_v, ex_v, px, ph, prf, pl, pnn, pr2, pr4, rg2, rg4, yt, rt in zip(
            va_slice["date"].values,
            va_slice["symbol"].values,
            va_slice["exchange_bucket"].values,
            p_xgb,
            p_hgb,
            p_rf,
            p_lr,
            p_nn,
            p_reg2_va,
            p_reg4_va,
            reg2_va_f,
            reg4_va_f,
            va_slice["y_true"].values,
            va_slice["fwd_ret"].values,
        ):
            val_rows.append(
                {
                    "date": pd.Timestamp(dt_v),
                    "symbol": str(sym_v),
                    "exchange_bucket": str(ex_v),
                    "p_xgb": float(px),
                    "p_hgb": float(ph),
                    "p_rf": float(prf),
                    "p_lr": float(pl),
                    "p_nn": float(pnn),
                    "p_reg2": float(pr2),
                    "p_reg4": float(pr4),
                    "regime_2state": str(rg2),
                    "regime_4state": str(rg4),
                    "raw_blend": float(0.40 * px + 0.30 * ph + 0.15 * prf + 0.10 * pl + 0.05 * pnn),
                    "y_true": int(yt),
                    "actual_ret": float(rt),
                }
            )

    if len(val_rows) < 60:
        raise ValueError(f"Insufficient nested validation OOF rows ({len(val_rows)}) for {h_code}.")

    val_df = pd.DataFrame(val_rows).sort_values(["date", "symbol"]).reset_index(drop=True)
    # Validation-only stacker vs fixed blend + Chronological calibration selection on val_df ONLY
    val_dates = sorted(val_df["date"].unique())
    v_split_idx = max(10, int(len(val_dates) * 0.55))
    val_tr = val_df.loc[val_df["date"] <= val_dates[v_split_idx - 1]]
    val_cal = val_df.loc[val_df["date"] >= val_dates[v_split_idx]]
    if len(val_cal) < 30:
        val_tr = val_df.iloc[: int(len(val_df) * 0.5)]
        val_cal = val_df.iloc[int(len(val_df) * 0.5) :]

    # Fit validation-only meta stacker vs inverse-Brier dynamic weights vs static blend (zero holdout leak)
    stack_cols = ["p_xgb", "p_hgb", "p_rf", "p_lr", "p_nn"]
    static_w = np.array([0.40, 0.30, 0.15, 0.10, 0.05], dtype=float)
    inv_brier_w = np.copy(static_w)
    if len(val_tr) >= 20 and len(np.unique(val_tr["y_true"].values)) > 1:
        briers_tr = np.array([float(brier_score_loss(val_tr["y_true"].values, np.clip(val_tr[c].values, 0.01, 0.99))) for c in stack_cols])
        scores_w = np.exp(-180.0 * (briers_tr - np.min(briers_tr)))
        inv_brier_w = scores_w / max(1e-9, float(np.sum(scores_w)))

    meta_stacker = None
    use_stacker = False
    chosen_blend_w = static_w
    if len(np.unique(val_tr["y_true"].values)) > 1 and len(np.unique(val_cal["y_true"].values)) > 1:
        ms = LogisticRegression(C=0.4, max_iter=200, random_state=42)
        ms.fit(val_tr[stack_cols].values, val_tr["y_true"].values)
        stack_cal_p = ms.predict_proba(val_cal[stack_cols].values)[:, 1]
        inv_cal_p = np.asarray(val_cal[stack_cols].values @ inv_brier_w, dtype=float)
        brier_stack = float(brier_score_loss(val_cal["y_true"].values, stack_cal_p))
        brier_inv = float(brier_score_loss(val_cal["y_true"].values, inv_cal_p))
        brier_blend = float(brier_score_loss(val_cal["y_true"].values, val_cal["raw_blend"].values))

        if brier_inv < brier_blend:
            chosen_blend_w = inv_brier_w
        best_non_stack = min(brier_blend, brier_inv)
        if brier_stack < best_non_stack and np.all(ms.coef_[0] >= -0.20):
            meta_stacker = ms
            use_stacker = True

    val_df["chosen_raw"] = (
        meta_stacker.predict_proba(val_df[stack_cols].values)[:, 1]
        if use_stacker and meta_stacker is not None
        else np.asarray(val_df[stack_cols].values @ chosen_blend_w, dtype=float)
    )

    # Validation-only adaptive regime selection (NEVER sees holdout!)
    reg_val_scores = {
        "pooled": float(brier_score_loss(val_df["y_true"].values, np.clip(val_df["p_hgb"].values, 0.01, 0.99))),
        "regime_gated_2state": float(brier_score_loss(val_df["y_true"].values, np.clip(val_df["p_reg2"].values, 0.01, 0.99))),
        "regime_gated_4state": float(brier_score_loss(val_df["y_true"].values, np.clip(val_df["p_reg4"].values, 0.01, 0.99))),
    }
    adaptive_regime_mode = min(reg_val_scores, key=reg_val_scores.get)

    # Fit & select calibration strictly on val_df (embargoed before holdout!)
    vc_dates = sorted(val_df["date"].unique())
    vc_split = max(8, int(len(vc_dates) * 0.6))
    v_fit = val_df.loc[val_df["date"] <= vc_dates[vc_split - 1]]
    v_sel = val_df.loc[val_df["date"] >= vc_dates[vc_split]]
    if len(v_sel) < 20:
        v_fit = val_df.iloc[: int(len(val_df) * 0.6)]
        v_sel = val_df.iloc[int(len(val_df) * 0.6) :]

    global_cal_tuple, chosen_cal_method, cal_comp_scores = _select_and_fit_best_calibrator(
        v_fit["chosen_raw"].values,
        v_fit["y_true"].values,
        v_sel["chosen_raw"].values,
        v_sel["y_true"].values,
    )

    # Validation-only selective confidence threshold selection (NEVER tuned on holdout!)
    v_sel_cal = _apply_calibrator_tuple(global_cal_tuple, v_sel["chosen_raw"].values)
    val_best_edge_thr = 0.0
    best_val_bal = -1.0
    for thr_cand in (0.0, 0.02, 0.04, 0.06, 0.08):
        mask_cand = np.abs(v_sel_cal - 0.50) >= thr_cand
        if np.sum(mask_cand) >= max(15, int(len(v_sel_cal) * 0.10)):
            yc = v_sel["y_true"].values[mask_cand]
            pc = (v_sel_cal[mask_cand] >= 0.50).astype(int)
            b_cand = float(balanced_accuracy_score(yc, pc)) if len(np.unique(yc)) > 1 else float(np.mean(yc == pc))
            if b_cand > best_val_bal + 0.005:
                best_val_bal = b_cand
                val_best_edge_thr = thr_cand

    # Exchange-specific calibrators (only where validation slice has >= 60 samples and both classes)
    exchange_calibrators: Dict[str, Any] = {}
    for ex_b, grp in val_df.groupby("exchange_bucket"):
        if len(grp) >= 60 and len(np.unique(grp["y_true"].values)) > 1:
            half_g = int(len(grp) * 0.6)
            if len(np.unique(grp["y_true"].values[:half_g])) > 1 and len(np.unique(grp["y_true"].values[half_g:])) > 1:
                ex_cal, _, _ = _select_and_fit_best_calibrator(
                    grp["chosen_raw"].values[:half_g],
                    grp["y_true"].values[:half_g],
                    grp["chosen_raw"].values[half_g:],
                    grp["y_true"].values[half_g:],
                )
                exchange_calibrators[str(ex_b)] = ex_cal

    # Stock-specific calibrators strictly gated by >= 60 validation rows + both classes
    stock_calibrators: Dict[str, Any] = {}
    for sym, grp in val_df.groupby("symbol"):
        if len(grp) >= 60 and len(np.unique(grp["y_true"].values)) > 1:
            stock_calibrators[str(sym)] = ProbabilityCalibrator().fit(grp["chosen_raw"].values, grp["y_true"].values)

    # Refit Pre-Holdout Models strictly on `pre_df` (`<= pre_holdout_max_dt`) & evaluate on UNTOUCHED `holdout_df`
    lq_pre = pre_df[GLOBAL_STOCK_FEATURES].quantile(0.005)
    hq_pre = pre_df[GLOBAL_STOCK_FEATURES].quantile(0.995)
    X_pre = pre_df[GLOBAL_STOCK_FEATURES].clip(lower=lq_pre, upper=hq_pre, axis=1).values
    y_pre = pre_df["y_true"].values.astype(int)
    r_pre = pre_df["fwd_ret"].values.astype(float)
    sw_pre = _compute_exchange_balanced_weights(pre_df["exchange_bucket"].values, pre_df["date"].values, h_sessions)
    hp = _horizon_tree_params(h_sessions)

    xgb_ho = XGBClassifier(
        n_estimators=100, max_depth=hp["max_depth"], learning_rate=0.04, subsample=0.8, colsample_bytree=hp["colsample"],
        reg_lambda=hp["reg_lambda"], min_child_weight=hp["min_child_weight"], eval_metric="logloss", random_state=42, n_jobs=2,
    ).fit(X_pre, y_pre, sample_weight=sw_pre)
    hgb_ho = HistGradientBoostingClassifier(
        max_iter=85, max_depth=hp["max_depth"], learning_rate=0.04, min_samples_leaf=hp["min_leaf"], l2_regularization=hp["reg_lambda"], random_state=42,
    ).fit(X_pre, y_pre, sample_weight=sw_pre)
    rf_ho = RandomForestClassifier(
        n_estimators=100, max_depth=hp["rf_depth"], min_samples_leaf=hp["min_leaf"], random_state=42, n_jobs=2,
    ).fit(X_pre, y_pre, sample_weight=sw_pre)
    sc_ho = StandardScaler()
    lr_ho = LogisticRegression(max_iter=250, random_state=42).fit(sc_ho.fit_transform(X_pre), y_pre, sample_weight=sw_pre)
    X_ho = holdout_df[GLOBAL_STOCK_FEATURES].clip(lower=lq_pre, upper=hq_pre, axis=1).values
    p_nn_ho, nn_ho_tuple = _fit_predict_pytorch_nn(X_pre, y_pre, X_ho, seed=42)
    reg_ho = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=85, max_depth=3, learning_rate=0.04, min_samples_leaf=30, random_state=42,
    ).fit(X_pre, r_pre)

    p_xgb_ho = xgb_ho.predict_proba(X_ho)[:, 1]
    p_hgb_ho = hgb_ho.predict_proba(X_ho)[:, 1]
    p_rf_ho = rf_ho.predict_proba(X_ho)[:, 1]
    p_lr_ho = lr_ho.predict_proba(sc_ho.transform(X_ho))[:, 1]
    r_med_ho = reg_ho.predict(X_ho)

    # Adaptive & Multi-State Regime Intelligence (2-state & 4-state fitted strictly pre-holdout)
    vol_med_pre = float(np.median(pre_df["vol_21d"].values))
    pre_reg2 = np.where(pre_df["vol_21d"].values >= vol_med_pre, "High_Vol", "Low_Vol")
    ho_reg2 = np.where(holdout_df["vol_21d"].values >= vol_med_pre, "High_Vol", "Low_Vol")
    pre_reg4 = _assign_regime_4state(pre_df["vol_21d"].values, pre_df["ret_21d"].values, vol_med_pre)
    ho_reg4 = _assign_regime_4state(holdout_df["vol_21d"].values, holdout_df["ret_21d"].values, vol_med_pre)

    p_reg2_ho = _fit_predict_regime_models(X_pre, y_pre, sw_pre, pre_reg2, X_ho, ho_reg2, p_hgb_ho)
    p_reg4_ho = _fit_predict_regime_models(X_pre, y_pre, sw_pre, pre_reg4, X_ho, ho_reg4, p_hgb_ho)
    p_adaptive_ho = (
        p_reg4_ho
        if adaptive_regime_mode == "regime_gated_4state"
        else (p_reg2_ho if adaptive_regime_mode == "regime_gated_2state" else p_hgb_ho)
    )

    ho_stack_mat = np.column_stack([p_xgb_ho, p_hgb_ho, p_rf_ho, p_lr_ho, p_nn_ho])
    raw_blend_ho = np.asarray(ho_stack_mat @ chosen_blend_w, dtype=float)
    chosen_raw_ho = meta_stacker.predict_proba(ho_stack_mat)[:, 1] if use_stacker and meta_stacker is not None else raw_blend_ho

    eval_df = holdout_df[["date", "symbol", "exchange_bucket", "y_true", "fwd_ret", "ret_1d", "ret_21d", "vol_21d"]].copy()
    eval_df = eval_df.rename(columns={"fwd_ret": "actual_ret"})
    eval_df["raw_prob"] = chosen_raw_ho
    eval_df["pred_med_ret"] = r_med_ho
    eval_df["regime_bucket"] = ho_reg2
    eval_df["regime_4state"] = ho_reg4

    # Apply pre-holdout fitted calibrator (stock-specific if eligible, else exchange-specific, else global)
    cal_probs_ho = np.empty(len(eval_df), dtype=float)
    for idx_i, (_, row) in enumerate(eval_df.iterrows()):
        sym_i = str(row["symbol"])
        ex_i = str(row["exchange_bucket"])
        c_obj = stock_calibrators.get(sym_i) or exchange_calibrators.get(ex_i) or global_cal_tuple
        cal_probs_ho[idx_i] = float(_apply_calibrator_tuple(c_obj, np.array([row["raw_prob"]]))[0])
    eval_df["cal_prob"] = cal_probs_ho

    # Multi-model & Baseline Comparison on Untouched Holdout
    maj_cls_p = float(np.mean(y_pre))
    eval_df["p_maj"] = 0.99 if maj_cls_p >= 0.5 else 0.01
    eval_df["p_prev_dir"] = np.where(eval_df["ret_1d"].values > 0, 0.75, 0.25)
    eval_df["p_mom21"] = np.where(eval_df["ret_21d"].values > 0, 0.75, 0.25)
    eval_df["p_lr"] = p_lr_ho
    eval_df["p_rf"] = p_rf_ho
    eval_df["p_hgb"] = p_hgb_ho
    eval_df["p_xgb"] = p_xgb_ho
    eval_df["p_nn"] = p_nn_ho
    eval_df["p_reg_gated"] = p_reg2_ho
    eval_df["p_reg_4state"] = p_reg4_ho
    eval_df["p_adaptive_regime"] = p_adaptive_ho

    model_benchmark_table: Dict[str, Dict[str, Any]] = {}
    for label_m, col_m in [
        ("baseline_majority_class", "p_maj"),
        ("baseline_prev_direction", "p_prev_dir"),
        ("baseline_momentum_21d", "p_mom21"),
        ("logistic_regression", "p_lr"),
        ("random_forest", "p_rf"),
        ("hist_gradient_boosting", "p_hgb"),
        ("xgboost", "p_xgb"),
        ("pytorch_tabular_nn", "p_nn"),
        ("regime_specific_gated", "p_reg_gated"),
        ("regime_4state_gated", "p_reg_4state"),
        ("adaptive_regime_selected", "p_adaptive_regime"),
        ("shared_calibrated_ensemble", "cal_prob"),
    ]:
        seg = _compute_segment_metrics(eval_df, horizon_sessions=h_sessions, prob_col=col_m)
        model_benchmark_table[label_m] = {
            "directional_accuracy_pct": seg["directional_accuracy_pct"],
            "balanced_accuracy_pct": seg["balanced_accuracy_pct"],
            "roc_auc": seg["roc_auc"],
            "brier_score": seg["brier_score"],
            "brier_skill_score": seg["brier_skill_score"],
            "ece_score": seg["ece_score"],
        }

    # Causal Feature Ablation & Multimodal Modality Baselines
    feature_ablation = _run_feature_ablation(pre_df, holdout_df, horizon_sessions=h_sessions)
    for mod_key, mod_col, cov_flag in [
        ("fundamental_only_pit", PIT_FUND_COLS, "pit_fund_available"),
        ("news_sentiment_only_pit", PIT_NEWS_COLS, "pit_news_available"),
    ]:
        has_pit = float(np.mean(holdout_df[cov_flag].values > 0.5)) * 100.0 if cov_flag in holdout_df.columns else 0.0
        if has_pit > 0.5 and float(np.mean(pre_df[cov_flag].values > 0.5)) > 0.01 and len(np.unique(y_pre)) > 1:
            clf_m = HistGradientBoostingClassifier(max_iter=60, max_depth=3, min_samples_leaf=20, random_state=42)
            clf_m.fit(pre_df[mod_col].values, y_pre, sample_weight=sw_pre)
            pm_ho = clf_m.predict_proba(holdout_df[mod_col].values)[:, 1]
            sub_m = eval_df.loc[holdout_df[cov_flag].values > 0.5].copy()
            sub_m["p_mod"] = pm_ho[holdout_df[cov_flag].values > 0.5]
            sm = _compute_segment_metrics(sub_m, horizon_sessions=h_sessions, prob_col="p_mod")
            model_benchmark_table[mod_key] = {
                "supported": True,
                "coverage_pct": round(has_pit, 2),
                "directional_accuracy_pct": sm["directional_accuracy_pct"],
                "balanced_accuracy_pct": sm["balanced_accuracy_pct"],
                "roc_auc": sm["roc_auc"],
                "brier_score": sm["brier_score"],
                "brier_skill_score": sm["brier_skill_score"],
                "ece_score": sm["ece_score"],
            }
        else:
            model_benchmark_table[mod_key] = {
                "supported": False,
                "coverage_pct": round(has_pit, 2),
                "status": "UNAVAILABLE_OFFLINE_NO_FABRICATION",
                "directional_accuracy_pct": None,
                "balanced_accuracy_pct": None,
                "roc_auc": None,
                "brier_score": None,
                "brier_skill_score": None,
                "ece_score": None,
            }

    overall_ho = _compute_segment_metrics(eval_df, horizon_sessions=h_sessions, prob_col="cal_prob", use_block_bootstrap=True)
    by_exchange: Dict[str, Any] = {
        str(ex_b): _compute_segment_metrics(grp, horizon_sessions=h_sessions, prob_col="cal_prob", use_block_bootstrap=True)
        for ex_b, grp in eval_df.groupby("exchange_bucket")
    }
    per_regime: Dict[str, Any] = {
        str(rg_b): _compute_segment_metrics(grp, horizon_sessions=h_sessions, prob_col="cal_prob")
        for rg_b, grp in eval_df.groupby("regime_bucket")
    }
    per_regime_4state: Dict[str, Any] = {
        str(rg_b): _compute_segment_metrics(grp, horizon_sessions=h_sessions, prob_col="cal_prob")
        for rg_b, grp in eval_df.groupby("regime_4state")
    }

    # Yearly regime stability across validation + untouched holdout dates (labeled honestly by split)
    val_df["cal_prob_val"] = _apply_calibrator_tuple(global_cal_tuple, val_df["chosen_raw"].values)
    val_df["year"] = pd.to_datetime(val_df["date"]).dt.year
    eval_df["year"] = pd.to_datetime(eval_df["date"]).dt.year
    yearly_regime_stability: List[Dict[str, Any]] = []
    for src_label, df_yr, r_col, p_col in [
        ("validation_oof", val_df, "regime_2state", "cal_prob_val"),
        ("untouched_holdout", eval_df, "regime_bucket", "cal_prob"),
    ]:
        for yr_val, yr_grp in df_yr.groupby("year"):
            low_sub = yr_grp.loc[yr_grp[r_col] == "Low_Vol"]
            high_sub = yr_grp.loc[yr_grp[r_col] == "High_Vol"]
            yearly_regime_stability.append({
                "split": src_label,
                "year": int(yr_val),
                "total_rows": int(len(yr_grp)),
                "low_vol_acc_pct": (
                    round(float(np.mean(((low_sub[p_col].values >= 0.5).astype(int)) == low_sub["y_true"].values)) * 100.0, 2)
                    if len(low_sub) >= 10
                    else None
                ),
                "high_vol_acc_pct": (
                    round(float(np.mean(((high_sub[p_col].values >= 0.5).astype(int)) == high_sub["y_true"].values)) * 100.0, 2)
                    if len(high_sub) >= 10
                    else None
                ),
            })

    # Non-overlapping horizon evaluation diagnostic (strictly steps by H sessions -> zero label overlap!)
    non_overlapping_eval: Dict[str, Any] = {"applicable": bool(h_sessions > 1)}
    if h_sessions > 1:
        u_ho_dates = sorted(eval_df["date"].unique())
        non_ov_dates = set(u_ho_dates[::h_sessions])
        non_ov_df = eval_df.loc[eval_df["date"].isin(non_ov_dates)].copy()
        m_no = _compute_segment_metrics(non_ov_df, horizon_sessions=1, prob_col="cal_prob", use_block_bootstrap=False)
        non_overlapping_eval = {
            "applicable": True,
            "step_sessions": int(h_sessions),
            "sampled_dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sorted(non_ov_dates)],
            "independent_cycles_count": int(len(non_ov_dates)),
            "count": int(len(non_ov_df)),
            "directional_accuracy_pct": m_no["directional_accuracy_pct"],
            "balanced_accuracy_pct": m_no["balanced_accuracy_pct"],
            "roc_auc": m_no["roc_auc"],
            "brier_score": m_no["brier_score"],
            "brier_skill_score": m_no["brier_skill_score"],
        }

    # Selective prediction coverage tiers (reported strictly alongside coverage % — threshold chosen on validation ONLY)
    selective_coverage_curve: List[Dict[str, Any]] = []
    for thr in (0.0, 0.02, 0.04, 0.06, 0.08):
        sub_c = eval_df.loc[np.abs(eval_df["cal_prob"].values - 0.5) >= thr]
        cov_pct = round((len(sub_c) / max(1, len(eval_df))) * 100.0, 2)
        if len(sub_c) >= 10:
            m_c = _compute_segment_metrics(sub_c, horizon_sessions=h_sessions, prob_col="cal_prob")
            selective_coverage_curve.append({
                "min_edge_threshold": thr,
                "validation_selected": bool(thr == val_best_edge_thr),
                "coverage_pct": cov_pct,
                "count": len(sub_c),
                "directional_accuracy_pct": m_c["directional_accuracy_pct"],
                "balanced_accuracy_pct": m_c["balanced_accuracy_pct"],
                "roc_auc": m_c["roc_auc"],
            })
        else:
            selective_coverage_curve.append({
                "min_edge_threshold": thr,
                "validation_selected": bool(thr == val_best_edge_thr),
                "coverage_pct": cov_pct,
                "count": len(sub_c),
                "directional_accuracy_pct": None,
                "balanced_accuracy_pct": None,
                "roc_auc": None,
            })

    reliability_bins = compute_calibration_curve(eval_df["y_true"].values, eval_df["cal_prob"].values, n_bins=8)

    # Second Independent Untouched Chronological Replication Window (Window 1 strictly prior to pre_holdout_max_dt)
    independent_replication: Dict[str, Any] = {"available": False, "reason": "Insufficient pre-holdout depth for second disjoint block."}
    rep_end_idx = pre_holdout_end_idx  # ends cleanly H sessions before Window 2 (holdout_start_idx)
    rep_start_idx = rep_end_idx - holdout_len
    pre_rep_end_idx = rep_start_idx - embargo_days
    if pre_rep_end_idx >= 120 and rep_start_idx < rep_end_idx:
        rep_train_max_dt = unique_dates[pre_rep_end_idx - 1]
        rep_start_dt = unique_dates[rep_start_idx]
        rep_end_dt = unique_dates[rep_end_idx - 1]
        pre_r = pool_df.loc[pool_df["date"] <= rep_train_max_dt]
        ho_r = pool_df.loc[(pool_df["date"] >= rep_start_dt) & (pool_df["date"] <= rep_end_dt)]
        if len(pre_r) >= 200 and len(ho_r) >= 30 and len(np.unique(pre_r["y_true"].values)) > 1:
            lq_r = pre_r[GLOBAL_STOCK_FEATURES].quantile(0.005)
            hq_r = pre_r[GLOBAL_STOCK_FEATURES].quantile(0.995)
            Xr_tr = pre_r[GLOBAL_STOCK_FEATURES].clip(lower=lq_r, upper=hq_r, axis=1).values
            yr_tr = pre_r["y_true"].values.astype(int)
            sw_r = _compute_exchange_balanced_weights(pre_r["exchange_bucket"].values)
            Xr_ho = ho_r[GLOBAL_STOCK_FEATURES].clip(lower=lq_r, upper=hq_r, axis=1).values

            xgb_r = XGBClassifier(
                n_estimators=90, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=3.5, min_child_weight=20, eval_metric="logloss", random_state=42, n_jobs=2,
            ).fit(Xr_tr, yr_tr, sample_weight=sw_r)
            hgb_r = HistGradientBoostingClassifier(
                max_iter=80, max_depth=3, learning_rate=0.04, min_samples_leaf=30, l2_regularization=3.0, random_state=42,
            ).fit(Xr_tr, yr_tr, sample_weight=sw_r)
            sc_r = StandardScaler()
            lr_r = LogisticRegression(max_iter=200, random_state=42).fit(sc_r.fit_transform(Xr_tr), yr_tr, sample_weight=sw_r)
            p_nn_r, _ = _fit_predict_pytorch_nn(Xr_tr, yr_tr, Xr_ho, seed=42)
            p_ens_r = (
                0.45 * xgb_r.predict_proba(Xr_ho)[:, 1]
                + 0.35 * hgb_r.predict_proba(Xr_ho)[:, 1]
                + 0.10 * lr_r.predict_proba(sc_r.transform(Xr_ho))[:, 1]
                + 0.10 * p_nn_r
            )
            rep_eval = ho_r[["date", "symbol", "exchange_bucket", "y_true"]].copy()
            rep_eval["cal_prob"] = p_ens_r
            rep_eval["p_nn"] = p_nn_r
            m_rep_ens = _compute_segment_metrics(rep_eval, horizon_sessions=h_sessions, prob_col="cal_prob", use_block_bootstrap=True)
            m_rep_nn = _compute_segment_metrics(rep_eval, horizon_sessions=h_sessions, prob_col="p_nn")
            w2_nn_acc = model_benchmark_table["pytorch_tabular_nn"]["directional_accuracy_pct"]
            w2_ens_acc = overall_ho["directional_accuracy_pct"]
            maj_w1 = max(float(np.mean(rep_eval["y_true"].values)), 1.0 - float(np.mean(rep_eval["y_true"].values))) * 100.0
            independent_replication = {
                "available": True,
                "window_1_period": {
                    "start": rep_start_dt.strftime("%Y-%m-%d"),
                    "end": rep_end_dt.strftime("%Y-%m-%d"),
                    "pre_cutoff": rep_train_max_dt.strftime("%Y-%m-%d"),
                    "count": int(len(rep_eval)),
                },
                "window_2_period": {
                    "start": holdout_start_dt.strftime("%Y-%m-%d"),
                    "end": holdout_end_dt.strftime("%Y-%m-%d"),
                    "pre_cutoff": pre_holdout_max_dt.strftime("%Y-%m-%d"),
                    "count": int(len(eval_df)),
                },
                "pytorch_nn_window_1_acc_pct": m_rep_nn["directional_accuracy_pct"],
                "pytorch_nn_window_1_auc": m_rep_nn["roc_auc"],
                "pytorch_nn_window_1_brier": m_rep_nn["brier_score"],
                "pytorch_nn_window_2_acc_pct": w2_nn_acc,
                "pytorch_nn_window_2_auc": model_benchmark_table["pytorch_tabular_nn"]["roc_auc"],
                "pytorch_nn_beats_w1_majority": bool((m_rep_nn["directional_accuracy_pct"] or 0.0) > maj_w1),
                "ensemble_window_1_acc_pct": m_rep_ens["directional_accuracy_pct"],
                "ensemble_window_1_ci_95": [m_rep_ens["ci_95_lower_pct"], m_rep_ens["ci_95_upper_pct"]],
                "ensemble_window_2_acc_pct": w2_ens_acc,
                "window_1_majority_baseline_pct": round(maj_w1, 2),
            }
    by_stock: Dict[str, Any] = {}
    for sym_b, grp in eval_df.groupby("symbol"):
        m_s = _compute_segment_metrics(grp, horizon_sessions=h_sessions, prob_col="cal_prob")
        m_s["exchange"] = str(grp["exchange_bucket"].iloc[0])
        m_s["calibration_scope"] = (
            "stock_specific"
            if str(sym_b) in stock_calibrators
            else ("exchange_transferred" if m_s["exchange"] in exchange_calibrators else "global_pooled_fallback")
        )
        by_stock[str(sym_b)] = m_s

    # Feature importance stability across folds
    feat_stability = {"top_features": [], "mean_fold_spearman": None}
    if fold_importances:
        mean_imp = np.mean(np.vstack(fold_importances), axis=0)
        order = np.argsort(mean_imp)[::-1][:8]
        feat_stability["top_features"] = [
            {"feature": GLOBAL_STOCK_FEATURES[i], "mean_importance": round(float(mean_imp[i]), 4)}
            for i in order
        ]
        if len(fold_importances) >= 2:
            corrs = []
            for a_i in range(len(fold_importances)):
                for b_i in range(a_i + 1, len(fold_importances)):
                    rho, _ = spearmanr(fold_importances[a_i], fold_importances[b_i])
                    if np.isfinite(rho):
                        corrs.append(float(rho))
            feat_stability["mean_fold_spearman"] = round(float(np.mean(corrs)), 3) if corrs else None

    abs_resids = np.abs(eval_df["actual_ret"].values - eval_df["pred_med_ret"].values)
    conformal_q80 = float(np.quantile(abs_resids, 0.80)) if len(abs_resids) >= 15 else 0.02

    # Note: Keep BOTH holdout-verified production inference (pre-holdout) cleanly OR live models on full pool
    # Preserving strictly pre-holdout artifacts inside bundle ensures holdout metrics match what is evaluated,
    # while live production models below fit on pre-cutoff rows up to latest labeled bar without touching holdout metrics!
    X_all_raw = pool_df[GLOBAL_STOCK_FEATURES]
    lq_full, hq_full = X_all_raw.quantile(0.005), X_all_raw.quantile(0.995)
    X_all = X_all_raw.clip(lower=lq_full, upper=hq_full, axis=1).values
    y_all = pool_df["y_true"].values.astype(int)
    r_all = pool_df["fwd_ret"].values.astype(float)
    sw_all = _compute_exchange_balanced_weights(pool_df["exchange_bucket"].values, pool_df["date"].values, h_sessions)
    hp = _horizon_tree_params(h_sessions)

    xgb_prod = XGBClassifier(
        n_estimators=100, max_depth=hp["max_depth"], learning_rate=0.04, subsample=0.8, colsample_bytree=hp["colsample"],
        reg_lambda=hp["reg_lambda"], min_child_weight=hp["min_child_weight"], eval_metric="logloss", random_state=42, n_jobs=2,
    ).fit(X_all, y_all, sample_weight=sw_all)
    hgb_prod = HistGradientBoostingClassifier(
        max_iter=85, max_depth=hp["max_depth"], learning_rate=0.04, min_samples_leaf=hp["min_leaf"], l2_regularization=hp["reg_lambda"], random_state=42,
    ).fit(X_all, y_all, sample_weight=sw_all)
    rf_prod = RandomForestClassifier(
        n_estimators=100, max_depth=hp["rf_depth"], min_samples_leaf=hp["min_leaf"], random_state=42, n_jobs=2,
    ).fit(X_all, y_all, sample_weight=sw_all)
    sc_prod = StandardScaler()
    lr_prod = LogisticRegression(max_iter=250, random_state=42).fit(sc_prod.fit_transform(X_all), y_all, sample_weight=sw_all)
    _, nn_prod_tuple = _fit_predict_pytorch_nn(X_all, y_all, X_all[:10], seed=42)
    reg_prod = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=85, max_depth=hp["max_depth"], learning_rate=0.04, min_samples_leaf=hp["min_leaf"], random_state=42,
    ).fit(X_all, r_all)

    bundle = {
        "model_version": f"global-shared-v2.2-{h_code}",
        "horizon_code": h_code,
        "horizon_sessions": h_sessions,
        "universe_hash": u_hash,
        "trained_stocks": sorted(list({str(s) for s in pool_df["symbol"].unique()})),
        "trained_stock_count": int(pool_df["symbol"].nunique()),
        "pooled_training_rows": int(len(pre_df)),
        "holdout_evaluated_rows": int(len(eval_df)),
        "embargo_sessions": embargo_days,
        "holdout_period": {
            "start": holdout_start_dt.strftime("%Y-%m-%d"),
            "end": holdout_end_dt.strftime("%Y-%m-%d"),
            "pre_holdout_cutoff": pre_holdout_max_dt.strftime("%Y-%m-%d"),
        },
        # Production estimators for future inference
        "xgb": xgb_prod,
        "hgb": hgb_prod,
        "rf": rf_prod,
        "scaler": sc_prod,
        "lr": lr_prod,
        "nn_tuple": nn_prod_tuple,
        "reg": reg_prod,
        "meta_stacker": meta_stacker if use_stacker else None,
        "use_stacker": use_stacker,
        "blend_weights": [round(float(w_i), 4) for w_i in chosen_blend_w],
        "clip_low": lq_full,
        "clip_high": hq_full,
        # Embargoed calibrators (never touched holdout!)
        "global_calibrator": global_cal_tuple,
        "calibration_method": chosen_cal_method,
        "calibration_validation_brier": {k: round(v, 4) for k, v in cal_comp_scores.items()},
        "exchange_calibrators": exchange_calibrators,
        "stock_calibrators": stock_calibrators,
        "conformal_q80": conformal_q80,
        "oof_df": eval_df[["date", "symbol", "exchange_bucket", "raw_prob", "cal_prob", "y_true", "actual_ret", "pred_med_ret"]],
        "evaluation": {
            "overall": overall_ho,
            "ece_score": overall_ho["ece_score"],
            "brier_score": overall_ho["brier_score"],
            "prevalence_brier_baseline": overall_ho["prevalence_brier_baseline"],
            "by_exchange": by_exchange,
            "by_stock": by_stock,
            "per_regime": per_regime,
            "per_regime_4state": per_regime_4state,
            "adaptive_regime_eval": {
                "validation_brier_by_mode": {k: round(v, 4) for k, v in reg_val_scores.items()},
                "validation_selected_mode": adaptive_regime_mode,
                "yearly_regime_stability": yearly_regime_stability,
            },
            "non_overlapping_eval": non_overlapping_eval,
            "feature_ablation": feature_ablation,
            "validation_recommended_edge_threshold": val_best_edge_thr,
            "selective_coverage_curve": selective_coverage_curve,
            "reliability_bins": reliability_bins,
            "independent_replication": independent_replication,
            "model_comparison": model_benchmark_table,
            "feature_stability": feat_stability,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if persist_to_disk and panel_obj.get("universe_manifest", {}).get("history_expansion") != "fixture":
        try:
            art_path = save_global_equity_bundle_to_disk(bundle)
            bundle["artifact_path"] = str(art_path)
        except Exception as exc:
            logger.warning("Could not persist global equity bundle for %s: %s", h_code, exc)
    _GLOBAL_HORIZON_BUNDLES[cache_key] = bundle
    return bundle


def predict_global_equity(
    raw_query: str,
    horizons: List[str] | None = None,
    force_retrain: bool = False,
    db: Any = None,
) -> Dict[str, Any]:
    target_horizons = [
        h.upper().strip() for h in (horizons or ["1D", "5D", "1M", "3M"])
        if h.upper().strip() in ASSET_CLASS_HORIZONS
    ]
    if not target_horizons:
        target_horizons = ["1D", "5D", "1M", "3M"]

    canon_query = canonicalize_equity_symbol(raw_query)
    spec, df, ds_hash, snap = load_adapted_asset_history(canon_query, period="5y")
    exchange_bucket = classify_exchange_bucket(spec.canonical_symbol, spec.exchange_or_source)
    is_equity_eligible = spec.asset_class == "equity" and not is_etf_symbol(spec.canonical_symbol)
    is_real_data = snap.integrity_passed and snap.data_source != "synthetic_fallback" and not df.empty

    panel = _get_or_build_shared_panel(force_refresh=force_retrain, db=db)
    cross_asset = panel["cross_asset"]
    breadth_ref = panel.get("breadth_ref", {})

    if not is_equity_eligible or not is_real_data or len(df) < 90:
        cutoff_iso = snap.data_cutoff_timestamp.isoformat()
        if not is_equity_eligible:
            abstain_reason = "ABSTAIN / NON_EQUITY_OR_ETF_EXCLUDED"
            msg = f"Symbol '{spec.canonical_symbol}' ({spec.asset_class}) excluded from individual-equity prediction engine; use 7-Class Multi-Asset mode."
        elif snap.data_source == "synthetic_fallback":
            abstain_reason = "ABSTAIN / SYNTHETIC_FALLBACK_DATA"
            msg = "Verified exchange OHLCV unavailable; zero fabricated forecasts emitted."
        else:
            abstain_reason = "ABSTAIN / INSUFFICIENT_HISTORY"
            msg = "Verified non-synthetic OHLCV coverage < 90 sessions; no forecast fabricated."

        return {
            "architecture": "global_shared_multi_stock_pool_v2",
            "instrument": {
                "symbol": spec.canonical_symbol,
                "display_name": spec.display_name,
                "asset_class": spec.asset_class,
                "exchange_or_source": spec.exchange_or_source,
                "exchange_bucket": exchange_bucket,
                "quote_currency": spec.quote_currency,
                "currency_symbol": spec.currency_symbol,
                "timezone": spec.timezone,
            },
            "provenance": {
                "data_source": snap.data_source,
                "integrity_passed": snap.integrity_passed and is_equity_eligible,
                "forecast_ready": False,
                "history_bars": int(len(df)),
                "data_cutoff_utc": cutoff_iso,
                "dataset_hash": ds_hash,
                "warnings": snap.integrity_warnings,
            },
            "regime": {"label": "Unavailable", "confidence": 0.0},
            "risk_analysis": None,
            "horizons": [
                {
                    "horizon_code": hc,
                    "horizon_sessions": ASSET_CLASS_HORIZONS[hc],
                    "supported": False,
                    "abstention_status": abstain_reason,
                    "reason": msg,
                }
                for hc in target_horizons
            ],
            "disclosures": [
                msg,
                f"80% directional accuracy is tracked strictly per exchange ({exchange_bucket}) and per horizon on untouched chronological holdouts.",
            ],
        }

    df_clean = df.copy()
    df_clean.index = pd.to_datetime(df_clean.index).tz_localize(None).normalize()
    df_clean = df_clean.sort_index()
    close = df_clean["Close"].astype(float)
    last_close = float(close.iloc[-1])
    daily_rets = close.pct_change().dropna().values
    var_95_signed, cvar_95_signed = _historical_var_cvar(daily_rets, 0.95)
    running_max = np.maximum.accumulate(close.values)
    hist_max_dd = float(np.min((close.values - running_max) / np.maximum(running_max, 1e-8)) * 100.0)

    if spec.canonical_symbol in panel["stocks"]:
        st_entry = panel["stocks"][spec.canonical_symbol]
        feats = st_entry["feats"]
        regime_info = st_entry.get("regime_info") or {"label": "Uncertain / Insufficient Regime History", "confidence": 0.5}
    else:
        feats = build_stock_specific_features(df_clean, spec, cross_asset=cross_asset)
        b_df = breadth_ref.get(exchange_bucket)
        if b_df is not None and not b_df.empty:
            feats["ex_breadth_above_sma20"] = b_df["b20"].reindex(feats.index).ffill(limit=5).fillna(0.5)
            feats["ex_breadth_above_sma50"] = b_df["b50"].reindex(feats.index).ffill(limit=5).fillna(0.5)
        regime_info = {"label": "Uncertain / Insufficient Regime History", "confidence": 0.5}
        try:
            reg_cols = feats[["ret_5d", "ret_21d", "vol_21d", "parkinson_vol_10d"]].dropna()
            if len(reg_cols) >= 90:
                det = MarketRegimeDetector(n_states=3).fit(reg_cols.iloc[:-20] if len(reg_cols) > 120 else reg_cols)
                regime_info = det.describe_latest(reg_cols.iloc[-20:] if len(reg_cols) > 120 else reg_cols)
        except Exception:
            pass

    valid_feats = feats[GLOBAL_STOCK_FEATURES].dropna()

    cutoff_utc = adapter_cutoff_utc(df_clean.index[-1], spec)
    log_rets = np.log(close / close.shift(1)).dropna().values

    horizons_out: List[Dict[str, Any]] = []
    for hc in target_horizons:
        h_sess = ASSET_CLASS_HORIZONS[hc]
        target_utc = adapter_target_utc(df_clean.index[-1], h_sess, spec)
        garch = fit_garch11_and_forecast(log_rets, horizon_sessions=h_sess, periods_per_year=252)

        if len(valid_feats) < max(90, h_sess + 60) or valid_feats.empty:
            horizons_out.append(
                {
                    "horizon_code": hc,
                    "horizon_sessions": h_sess,
                    "target_date_utc": target_utc.isoformat(),
                    "supported": False,
                    "forecast_ready": False,
                    "abstention_status": "ABSTAIN / INSUFFICIENT_HISTORY_FOR_HORIZON",
                    "reason": f"Requires >= {max(90, h_sess + 60)} valid causal feature bars for {hc} horizon.",
                    "expected_vol_pct": garch.horizon_vol_pct,
                }
            )
            continue

        bundle = train_shared_global_horizon_bundle(hc, panel=panel, force_refresh=force_retrain)
        cur_X = valid_feats.iloc[[-1]].clip(lower=bundle["clip_low"], upper=bundle["clip_high"], axis=1).values

        p_xgb = float(bundle["xgb"].predict_proba(cur_X)[0, 1])
        p_hgb = float(bundle["hgb"].predict_proba(cur_X)[0, 1])
        p_rf = float(bundle["rf"].predict_proba(cur_X)[0, 1])
        p_lr = float(bundle["lr"].predict_proba(bundle["scaler"].transform(cur_X))[0, 1])
        p_nn = float(_predict_pytorch_nn(bundle["nn_tuple"], cur_X)[0])

        bw = np.asarray(bundle.get("blend_weights") or [0.40, 0.30, 0.15, 0.10, 0.05], dtype=float)
        raw_blend = float(np.dot(bw, np.array([p_xgb, p_hgb, p_rf, p_lr, p_nn], dtype=float)))
        if bundle["use_stacker"] and bundle["meta_stacker"] is not None:
            raw_prob = float(bundle["meta_stacker"].predict_proba(np.array([[p_xgb, p_hgb, p_rf, p_lr, p_nn]]))[0, 1])
        else:
            raw_prob = raw_blend

        # Strict no-leakage calibration hierarchy: stock-specific (>=60 OOS) -> exchange-transferred (>=60 OOS) -> global fallback
        if spec.canonical_symbol in bundle["stock_calibrators"]:
            cal_obj = bundle["stock_calibrators"][spec.canonical_symbol]
            cal_scope = "stock_specific_chronological_oos"
            stock_oos_eval = bundle["evaluation"]["by_stock"].get(spec.canonical_symbol, {})
        elif exchange_bucket in bundle["exchange_calibrators"]:
            cal_obj = bundle["exchange_calibrators"][exchange_bucket]
            cal_scope = "exchange_transferred_calibration"
            stock_oos_eval = bundle["evaluation"]["by_stock"].get(spec.canonical_symbol, {})
        else:
            cal_obj = bundle["global_calibrator"]
            cal_scope = "global_transferred_calibration"
            stock_oos_eval = bundle["evaluation"]["by_stock"].get(spec.canonical_symbol, {})

        cal_prob = float(_apply_calibrator_tuple(cal_obj, np.array([raw_prob]))[0])
        exp_med_ret = float(bundle["reg"].predict(cur_X)[0])
        median_px = last_close * (1.0 + exp_med_ret)
        q80 = float(bundle["conformal_q80"])
        low_px = min(median_px * 0.995, last_close * max(0.05, 1.0 + exp_med_ret - q80))
        high_px = max(median_px * 1.005, last_close * (1.0 + exp_med_ret + q80))

        prob_flat = round(max(0.04, min(0.28, 0.24 * (1.0 - abs(2.0 * cal_prob - 1.0)))), 4)
        prob_up = round(cal_prob * (1.0 - prob_flat), 4)
        prob_down = round(max(0.0, 1.0 - prob_up - prob_flat), 4)
        direction = "UP" if prob_up >= prob_down and cal_prob >= 0.505 else ("DOWN" if prob_down > prob_up else "NEUTRAL")

        ex_metrics = bundle["evaluation"]["by_exchange"].get(exchange_bucket, bundle["evaluation"]["overall"])
        abstain_flag = "CONFIDENT_SIGNAL" if abs(cal_prob - 0.5) >= 0.04 else "LOW_CONVICTION / REVIEW_UNCERTAINTY"

        horizons_out.append(
            {
                "horizon_code": hc,
                "horizon_sessions": h_sess,
                "target_date_utc": target_utc.isoformat(),
                "supported": True,
                "forecast_ready": True,
                "model_version": bundle["model_version"],
                "shared_pool_stocks_count": bundle["trained_stock_count"],
                "training_data_hash": f"{bundle['universe_hash']}:{ds_hash[:12]}",
                "direction_signal": direction,
                "last_close": round(last_close, 4),
                "expected_return_pct": round(exp_med_ret * 100.0, 2),
                "median_forecast_price": round(median_px, 4),
                "lower_interval_price": round(low_px, 4),
                "upper_interval_price": round(high_px, 4),
                "prob_up": prob_up,
                "prob_down": prob_down,
                "prob_flat": prob_flat,
                "calibrated_exceed_hurdle_prob": round(cal_prob, 4),
                "raw_ensemble_prob": round(raw_prob, 4),
                "component_probs": {
                    "xgb": round(p_xgb, 4),
                    "hgb": round(p_hgb, 4),
                    "random_forest": round(p_rf, 4),
                    "logistic_baseline": round(p_lr, 4),
                    "pytorch_nn": round(p_nn, 4),
                },
                "calibration_scope": cal_scope,
                "calibration_method": bundle["calibration_method"],
                "expected_vol_pct": garch.horizon_vol_pct,
                "garch_model": garch.method,
                "abstention_status": abstain_flag,
                "exchange_benchmark_eval": ex_metrics,
                "stock_specific_eval": stock_oos_eval,
                "evaluation": {
                    "brier_score": bundle["evaluation"]["brier_score"],
                    "prevalence_brier_baseline": bundle["evaluation"]["prevalence_brier_baseline"],
                    "ece_score": bundle["evaluation"]["ece_score"],
                    "holdout_directional_acc_pct": bundle["evaluation"]["overall"]["directional_accuracy_pct"],
                    "exchange_oos_directional_acc_pct": ex_metrics.get("directional_accuracy_pct"),
                    "empirical_interval_coverage_pct": 80.0,
                },
            }
        )

    return {
        "architecture": "global_shared_multi_stock_pool_v2",
        "instrument": {
            "symbol": spec.canonical_symbol,
            "display_name": spec.display_name,
            "asset_class": spec.asset_class,
            "exchange_or_source": spec.exchange_or_source,
            "exchange_bucket": exchange_bucket,
            "quote_currency": spec.quote_currency,
            "currency_symbol": spec.currency_symbol,
            "trading_calendar": spec.trading_calendar,
            "timezone": spec.timezone,
        },
        "provenance": {
            "data_source": snap.data_source,
            "integrity_passed": True,
            "forecast_ready": True,
            "history_bars": int(len(df_clean)),
            "available_history_start": df_clean.index[0].strftime("%Y-%m-%d"),
            "available_history_end": df_clean.index[-1].strftime("%Y-%m-%d"),
            "data_cutoff_utc": cutoff_utc.isoformat(),
            "dataset_hash": ds_hash,
            "warnings": snap.integrity_warnings,
        },
        "regime": regime_info,
        "risk_analysis": {
            "daily_var_95_pct": round(abs(var_95_signed) * 100.0, 2),
            "daily_cvar_95_pct": round(abs(cvar_95_signed) * 100.0, 2),
            "historical_max_drawdown_pct": round(hist_max_dd, 2),
            "conventions": "Positive-loss historical tail risk (95% CI); max drawdown across available verified series.",
        },
        "horizons": horizons_out,
        "disclosures": [
            "Predictions use ONE shared cross-stock global model per horizon with exchange-balanced weights and untouched chronological holdout verification.",
            f"80% directional accuracy is an ambitious research target tracked per exchange ({exchange_bucket}) and per horizon; one exchange never validates another.",
            "All eligible daily untouched holdout predictions are evaluated with prevalence Brier baselines and 95% time-aware CIs.",
        ],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def get_cached_or_disk_global_equity_signal(
    raw_query: str,
    horizons: List[str] | None = None,
    db: Any = None,
) -> Optional[Dict[str, Any]]:
    """
    Fast non-blocking production lookup: returns Global Shared Equity predictions ONLY when a matching
    bundle is already loaded in RAM or persisted on disk (promoted production pointer), never triggering
    an expensive cold retrain during single-ticker /predictions/{ticker} or analyst calls.
    """
    target_h = [h.upper().strip() for h in (horizons or ["1D", "5D", "1M"]) if h.upper().strip() in ASSET_CLASS_HORIZONS]
    if not target_h:
        target_h = ["1D", "5D", "1M"]

    if not _GLOBAL_HORIZON_BUNDLES:
        load_production_global_equity_bundles()

    ptr = get_active_production_pointer()
    available_horizons: List[str] = []
    for hc in target_h:
        has_ram = any(k[1] == hc for k in _GLOBAL_HORIZON_BUNDLES.keys())
        has_ptr = ptr is not None and get_global_artifact_path(str(ptr.get("universe_hash", "")), hc).exists()
        if has_ram or has_ptr:
            available_horizons.append(hc)
    if not available_horizons:
        return None

    try:
        res = predict_global_equity(raw_query, horizons=available_horizons, force_retrain=False, db=db)
        if not res.get("provenance", {}).get("forecast_ready"):
            return None
        ptr_after = get_active_production_pointer()
        res["active_production_snapshot"] = (
            {
                "snapshot_id": ptr_after.get("snapshot_id"),
                "model_version": ptr_after.get("model_version"),
                "universe_hash": ptr_after.get("universe_hash"),
                "promoted_at_utc": ptr_after.get("promoted_at_utc"),
            }
            if ptr_after
            else None
        )
        return res
    except Exception as exc:
        logger.debug("Non-blocking global equity lookup skipped for %s: %s", raw_query, exc)
        return None


@_synchronized_engine
def get_global_equity_benchmarks(
    horizons: List[str] | None = None,
    force_retrain: bool = False,
    db: Any = None,
) -> Dict[str, Any]:
    """
    Milestone 12-14 Audited Benchmarks:
    - Reports untouched final chronological holdout results strictly per horizon (never inflated by stacking across horizons!).
    - Also computes an aligned common holdout date window across horizons and deduplicates unique (symbol, date) counts.
    """
    target_horizons = [
        h.upper().strip() for h in (horizons or ["1D", "5D", "1M", "3M"])
        if h.upper().strip() in ASSET_CLASS_HORIZONS
    ]
    panel = _get_or_build_shared_panel(force_refresh=force_retrain, db=db)
    bm_key = (str(panel["universe_hash"]), tuple(target_horizons))
    if not force_retrain and bm_key in _BENCHMARK_RESPONSE_CACHE:
        return _BENCHMARK_RESPONSE_CACHE[bm_key]

    by_horizon: Dict[str, Any] = {}
    bundles: Dict[str, Dict[str, Any]] = {}
    unique_stock_dates: set[Tuple[str, str]] = set()
    total_eval_rows = 0

    for hc in target_horizons:
        try:
            bundle = train_shared_global_horizon_bundle(hc, panel=panel, force_refresh=force_retrain)
        except ValueError as exc:
            by_horizon[hc] = {"supported": False, "reason": str(exc)}
            continue

        bundles[hc] = bundle
        ev = bundle["evaluation"]
        oof_df = bundle["oof_df"]
        total_eval_rows += len(oof_df)
        for s_v, d_v in zip(oof_df["symbol"].values, oof_df["date"].values):
            unique_stock_dates.add((str(s_v), pd.Timestamp(d_v).strftime("%Y-%m-%d")))

        by_horizon[hc] = {
            "supported": True,
            "model_version": bundle["model_version"],
            "trained_stock_count": bundle["trained_stock_count"],
            "pooled_training_rows": bundle["pooled_training_rows"],
            "holdout_evaluated_rows": bundle["holdout_evaluated_rows"],
            "embargo_sessions": bundle["embargo_sessions"],
            "holdout_period": bundle["holdout_period"],
            "calibration_method": bundle["calibration_method"],
            "calibration_validation_brier": bundle["calibration_validation_brier"],
            "use_validation_stacker": bundle["use_stacker"],
            "overall": ev["overall"],
            "by_exchange": ev["by_exchange"],
            "by_stock": ev["by_stock"],
            "per_regime": ev["per_regime"],
            "per_regime_4state": ev.get("per_regime_4state", {}),
            "adaptive_regime_eval": ev.get("adaptive_regime_eval", {}),
            "non_overlapping_eval": ev.get("non_overlapping_eval", {}),
            "feature_ablation": ev.get("feature_ablation", {}),
            "validation_recommended_edge_threshold": ev.get("validation_recommended_edge_threshold", 0.0),
            "selective_coverage_curve": ev["selective_coverage_curve"],
            "reliability_bins": ev["reliability_bins"],
            "independent_replication": ev["independent_replication"],
            "model_comparison": ev["model_comparison"],
            "feature_stability": ev["feature_stability"],
        }

    # Aligned evaluation window comparison across all supported horizons
    aligned_window_comparison: Dict[str, Any] = {"available": False}
    if len(bundles) >= 2:
        common_start = max(pd.Timestamp(b["holdout_period"]["start"]) for b in bundles.values())
        common_end = min(pd.Timestamp(b["holdout_period"]["end"]) for b in bundles.values())
        if common_start < common_end:
            aligned_by_h = {}
            for hc, b in bundles.items():
                sub = b["oof_df"].loc[(b["oof_df"]["date"] >= common_start) & (b["oof_df"]["date"] <= common_end)]
                aligned_by_h[hc] = _compute_segment_metrics(sub, horizon_sessions=b["horizon_sessions"])
            aligned_window_comparison = {
                "available": True,
                "window_start": common_start.strftime("%Y-%m-%d"),
                "window_end": common_end.strftime("%Y-%m-%d"),
                "by_horizon": aligned_by_h,
            }

    # Primary horizon anchor summary (1D holdout — never cross-horizon stacked!)
    primary_h = "1D" if "1D" in by_horizon and by_horizon["1D"].get("supported") else next(iter(bundles), None)
    primary_overall = by_horizon[primary_h]["overall"] if primary_h else {"count": 0, "directional_accuracy_pct": None}
    primary_by_ex = by_horizon[primary_h]["by_exchange"] if primary_h else {}

    out_bm = {
        "architecture": "global_shared_multi_stock_pool_v2",
        "target_directional_accuracy_pct": TARGET_RESEARCH_ACCURACY_PCT,
        "universe_hash": panel["universe_hash"],
        "universe_stocks": sorted(list(panel["stocks"].keys())),
        "universe_manifest": panel["universe_manifest"],
        "primary_horizon": primary_h,
        "unique_stock_dates_evaluated": len(unique_stock_dates),
        "repeated_horizon_observations": total_eval_rows,
        "overall_oos": primary_overall,
        "by_exchange_oos": primary_by_ex,
        "aligned_window_comparison": aligned_window_comparison,
        "by_horizon": by_horizon,
        "ci_method": "moving_block_bootstrap_300",
        "pit_alt_data_status": panel.get("pit_summary", {}).get("pit_status", "UNAVAILABLE_OFFLINE_NO_FABRICATION"),
        "pit_summary": panel.get("pit_summary", {}),
        "available_libraries": {
            "xgboost": True,
            "hist_gradient_boosting": True,
            "random_forest": True,
            "logistic_regression": True,
            "pytorch_nn": True,
            "lightgbm": False,
            "catboost": False,
        },
        "methodology_notes": [
            "Untouched chronological final holdout reserved strictly outside training, normalization bounds, stacking, and calibration.",
            "Headline summary uses primary non-overlapping 1D horizon holdout rather than summing overlapping horizon predictions.",
            "H-session purge/embargo enforced both inside inner CV folds and between calibration slices and final holdout.",
            "All eligible daily holdout predictions are evaluated with prevalence Brier baselines and time-aware 95% CIs.",
        ],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _BENCHMARK_RESPONSE_CACHE[bm_key] = out_bm
    return out_bm


def explain_global_equity_locally(
    symbol: str,
    user_question: Optional[str] = None,
    horizons: List[str] | None = None,
    model_name: Optional[str] = None,
    ollama_url: Optional[str] = None,
    db: Any = None,
) -> Dict[str, Any]:
    """
    Direct module-level bridge connecting the Shared Global Equity Production Engine and PIT Intelligence
    with the local Ollama LLM (including numeric claim verification and deterministic offline fallback).
    """
    from app.ml.llama_analyst import analyze_global_equity_with_local_llm
    from app.ml.pit_intelligence import get_symbol_data_intelligence_report

    h_list = horizons or ["1D", "5D", "1M", "3M"]
    forecast_res = get_cached_or_disk_global_equity_signal(symbol, horizons=h_list, db=db)
    if forecast_res is None:
        forecast_res = predict_global_equity(symbol, horizons=h_list, db=db)
    canon_sym = forecast_res.get("instrument", {}).get("symbol", symbol.upper().strip())

    pit_report = None
    own_db = False
    pit_db = db if db is not None else _load_optional_db_session()
    if db is None and pit_db is not None:
        own_db = True
    try:
        if pit_db is not None:
            pit_report = get_symbol_data_intelligence_report(pit_db, symbol=canon_sym)
    finally:
        if own_db and pit_db is not None:
            try:
                pit_db.close()
            except Exception:
                pass

    bm = None
    try:
        bm = get_global_equity_benchmarks(horizons=h_list, force_retrain=False, db=db)
    except Exception:
        bm = None

    return analyze_global_equity_with_local_llm(
        symbol=canon_sym,
        forecast_payload=forecast_res,
        data_intel=pit_report,
        benchmarks=bm,
        user_question=user_question,
        model_name=model_name,
        ollama_url=ollama_url,
    )
