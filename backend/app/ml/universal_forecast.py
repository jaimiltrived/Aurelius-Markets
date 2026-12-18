from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Dict, List, Tuple

_UNIV_CACHE_LOCK = threading.Lock()
_UNIVERSAL_FORECAST_CACHE: Dict[Tuple[str, str, Tuple[str, ...]], Dict[str, Any]] = {}

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import settings
from app.ml.asset_adapters import (
    ASSET_CLASS_HORIZONS,
    AssetAdapterSpec,
    adapter_cutoff_utc,
    adapter_target_utc,
    load_adapted_asset_history,
)
from app.ml.calibration import ProbabilityCalibrator, evaluate_probabilistic_metrics
from app.ml.data_pipeline import fetch_cross_asset_context
from app.ml.regimes import MarketRegimeDetector

logger = logging.getLogger(__name__)


UNIVERSAL_FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "vol_10d",
    "vol_21d",
    "vol_63d",
    "vol_ratio_10_63",
    "dist_sma_20",
    "dist_sma_50",
    "dist_sma_100",
    "rsi_14",
    "bb_zscore_20",
    "intraday_range_pct",
    "vix_level",
    "tnx_level",
    "hyg_ief_ratio",
]


@dataclass
class GarchForecast:
    omega: float
    alpha: float
    beta: float
    unconditional_vol_ann_pct: float
    next_1d_vol_ann_pct: float
    horizon_vol_pct: float
    method: str


def fit_garch11_and_forecast(log_returns: np.ndarray, horizon_sessions: int, periods_per_year: int = 252) -> GarchForecast:
    """
    Estimate stationary GARCH(1,1) conditional variance recursion on strictly historical returns
    and project multi-step conditional volatility without multiplying 1D volatility naively when mean reversion applies.
    """
    r = np.asarray(log_returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 40:
        emp_std = float(np.std(r)) if len(r) > 1 else 0.015
        ann = emp_std * np.sqrt(periods_per_year) * 100.0
        h_vol = emp_std * np.sqrt(max(1, horizon_sessions)) * 100.0
        return GarchForecast(1e-6, 0.05, 0.90, round(ann, 2), round(ann, 2), round(h_vol, 2), "sample_std_fallback")

    r_centered = r - np.mean(r)
    sample_var = max(1e-8, float(np.var(r_centered)))
    scale = 100.0  # fit in percentage returns for numerical stability
    rs = r_centered * scale
    var_s = max(1e-4, float(np.var(rs)))

    def _neg_ll(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-6 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.995:
            return 1e9
        h = var_s
        nll = 0.0
        for val in rs:
            nll += 0.5 * (np.log(2.0 * np.pi * h) + (val * val) / h)
            h = max(1e-6, omega + alpha * (val * val) + beta * h)
        return float(nll)

    best_params = (0.05 * var_s, 0.06, 0.90)
    method = "ewma_garch_fallback"
    try:
        res = minimize(
            _neg_ll,
            x0=np.array([0.04 * var_s, 0.06, 0.90]),
            bounds=[(1e-5, var_s * 0.5), (0.005, 0.30), (0.50, 0.985)],
            method="L-BFGS-B",
            options={"maxiter": 60},
        )
        if res.success and (res.x[1] + res.x[2]) < 0.995:
            best_params = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
            method = "garch11_mle"
    except Exception:
        pass

    omega_s, alpha, beta = best_params
    persistence = min(0.994, alpha + beta)
    h_t = var_s
    for val in rs:
        h_t = max(1e-6, omega_s + alpha * (val * val) + beta * h_t)

    # Convert back from %^2 to decimal^2
    omega = omega_s / (scale * scale)
    h_next = h_t / (scale * scale)
    uncond_var = omega / max(1e-4, 1.0 - persistence)

    # Multi-step cumulative conditional variance sum_{k=1..H} E_t[h_{t+k}]
    H = max(1, int(horizon_sessions))
    cum_var = H * uncond_var + ((1.0 - persistence ** H) / max(1e-6, 1.0 - persistence)) * (h_next - uncond_var)
    cum_var = max(1e-8, float(cum_var))

    return GarchForecast(
        omega=round(omega, 8),
        alpha=round(alpha, 4),
        beta=round(beta, 4),
        unconditional_vol_ann_pct=round(float(np.sqrt(uncond_var * periods_per_year) * 100.0), 2),
        next_1d_vol_ann_pct=round(float(np.sqrt(h_next * periods_per_year) * 100.0), 2),
        horizon_vol_pct=round(float(np.sqrt(cum_var) * 100.0), 2),
        method=method,
    )


def build_universal_features(
    df: pd.DataFrame,
    spec: AssetAdapterSpec,
    cross_asset: Dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """
    Construct strictly causal technical, volatility, and cross-asset features
    without relying on 200-day warmup so multi-horizon models retain full training depth.
    """
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    log_ret = np.log(close / close.shift(1))

    periods_yr = 365 if spec.trading_calendar == "CRYPTO_24X7" else 252
    feats = pd.DataFrame(index=df.index)
    feats["ret_1d"] = close.pct_change(1)
    feats["ret_5d"] = close.pct_change(5)
    feats["ret_21d"] = close.pct_change(21)
    feats["ret_63d"] = close.pct_change(63)

    feats["vol_10d"] = log_ret.rolling(10).std() * np.sqrt(periods_yr)
    feats["vol_21d"] = log_ret.rolling(21).std() * np.sqrt(periods_yr)
    feats["vol_63d"] = log_ret.rolling(63).std() * np.sqrt(periods_yr)
    feats["vol_ratio_10_63"] = feats["vol_10d"] / feats["vol_63d"].replace(0.0, np.nan)

    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma100 = close.rolling(100).mean()
    feats["dist_sma_20"] = (close / sma20) - 1.0
    feats["dist_sma_50"] = (close / sma50) - 1.0
    feats["dist_sma_100"] = (close / sma100) - 1.0

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    feats["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    feats["bb_zscore_20"] = (close - sma20) / close.rolling(20).std().replace(0.0, np.nan)
    feats["intraday_range_pct"] = (high - low) / close.replace(0.0, np.nan)

    # Cross-asset context aligned causally (lagged 1d for non-US calendars so US evening closes never leak!)
    ca = cross_asset if cross_asset is not None else fetch_cross_asset_context(period="5y")
    use_lag = spec.trading_calendar == "MON_FRI_SESSION" and spec.timezone != "America/New_York"

    _key_aliases = {
        "^VIX": ("^VIX", "vix"),
        "^TNX": ("^TNX", "tnx"),
        "HYG": ("HYG", "hyg"),
        "IEF": ("IEF", "ief"),
        "SPY": ("SPY", "spy"),
    }

    def _align_ctx(name: str, default: float) -> pd.Series:
        s = None
        for k in _key_aliases.get(name, (name, name.lower())):
            cand = ca.get(k)
            if cand is not None and not cand.empty:
                s = cand
                break
        if s is None or s.empty:
            return pd.Series(default, index=df.index)
        s = s.copy()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        s_shifted = s.shift(1) if use_lag else s
        return s_shifted.reindex(df.index).ffill(limit=5).fillna(default)

    feats["vix_level"] = _align_ctx("^VIX", 18.0)
    feats["tnx_level"] = _align_ctx("^TNX", 4.0)
    hyg = _align_ctx("HYG", 78.0)
    ief = _align_ctx("IEF", 94.0)
    feats["hyg_ief_ratio"] = hyg / ief.replace(0.0, np.nan)

    # Compatibility columns for MarketRegimeDetector
    hl_ratio = np.log((high / low.replace(0.0, np.nan)).clip(lower=1.0))
    feats["parkinson_vol_10d"] = np.sqrt((hl_ratio ** 2).rolling(10).mean() / (4.0 * np.log(2.0))) * np.sqrt(periods_yr)

    return feats.replace([np.inf, -np.inf], np.nan)


def _evaluate_single_horizon(
    spec: AssetAdapterSpec,
    df: pd.DataFrame,
    feats_all: pd.DataFrame,
    horizon_code: str,
    horizon_sessions: int,
    data_source: str,
    dataset_hash: str,
    integrity_passed: bool,
    cutoff_utc: datetime,
) -> Dict[str, Any]:
    """
    Train & evaluate an independent purged walk-forward ensemble for one horizon H.
    Never multiplies 1D forecasts by H.
    """
    close = df["Close"].astype(float)
    last_close = float(close.iloc[-1])
    periods_yr = 365 if spec.trading_calendar == "CRYPTO_24X7" else 252
    log_rets = np.log(close / close.shift(1)).dropna().values
    garch = fit_garch11_and_forecast(log_rets, horizon_sessions=horizon_sessions, periods_per_year=periods_yr)
    target_utc = adapter_target_utc(df.index[-1], horizon_sessions, spec)

    valid_feat_mask = feats_all[UNIVERSAL_FEATURES].notna().all(axis=1)
    feats_valid = feats_all.loc[valid_feat_mask].copy()

    # Exact H-step forward return target: (C_{t+H} / C_t) - 1
    fwd_ret = (close.shift(-horizon_sessions) / close) - 1.0
    fwd_ret = fwd_ret.loc[feats_valid.index]

    # Horizon flat/hurdle threshold anchored to asset empirical daily vol * sqrt(H)
    daily_vol_med = float(np.median(np.abs(np.diff(np.log(close.values))))) if len(close) > 10 else 0.01
    flat_band = max(0.001, min(0.05, 0.20 * daily_vol_med * np.sqrt(horizon_sessions)))

    labeled_mask = fwd_ret.notna()
    X_lab = feats_valid.loc[labeled_mask, UNIVERSAL_FEATURES]
    r_lab = fwd_ret.loc[labeled_mask]
    y_lab = (r_lab > flat_band).astype(int)

    min_train = 120
    embargo = int(horizon_sessions)
    min_oof = 40
    required_labeled = min_train + embargo + min_oof

    if len(X_lab) < required_labeled or len(np.unique(y_lab.values[:min_train])) < 2:
        return {
            "horizon_code": horizon_code,
            "horizon_sessions": horizon_sessions,
            "target_date_utc": target_utc.isoformat(),
            "supported": False,
            "abstention_status": "ABSTAIN / INSUFFICIENT_HISTORY_FOR_HORIZON",
            "reason": f"Requires >= {required_labeled} non-overlapping labeled bars (found {len(X_lab)}) after {embargo}d embargo.",
            "expected_vol_pct": garch.horizon_vol_pct,
            "garch_model": garch.method,
        }

    # Chronological purged walk-forward splits (3 expanding folds preserving full H-session embargo)
    n_lab = len(X_lab)
    train_start_end = max(min_train, int(n_lab * 0.42))
    rem = n_lab - train_start_end - embargo
    if rem < min_oof:
        train_start_end = n_lab - embargo - min_oof
        rem = min_oof

    n_splits = 3 if rem >= 90 else 2 if rem >= 60 else 1
    step = max(20, rem // n_splits)

    oof_rows: List[Dict[str, Any]] = []
    for k in range(n_splits):
        train_end = train_start_end + k * step
        test_start = train_end + embargo
        test_end = n_lab if k == n_splits - 1 else min(n_lab, test_start + step)
        if test_start >= test_end or len(np.unique(y_lab.iloc[:train_end].values)) < 2:
            continue

        X_tr_raw = X_lab.iloc[:train_end]
        lq, hq = X_tr_raw.quantile(0.005), X_tr_raw.quantile(0.995)
        X_tr = X_tr_raw.clip(lower=lq, upper=hq, axis=1)
        y_tr = y_lab.iloc[:train_end].values
        r_tr = r_lab.iloc[:train_end].values
        X_te = X_lab.iloc[test_start:test_end].clip(lower=lq, upper=hq, axis=1)
        y_te = y_lab.iloc[test_start:test_end].values
        r_te = r_lab.iloc[test_start:test_end].values

        xgb = XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.5,
            min_child_weight=10,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
        xgb.fit(X_tr, y_tr)
        p_xgb = xgb.predict_proba(X_te)[:, 1]

        hgb = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=3,
            learning_rate=0.04,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=42,
        )
        hgb.fit(X_tr.values, y_tr)
        p_hgb = hgb.predict_proba(X_te.values)[:, 1]

        sc_lr = StandardScaler()
        lr = LogisticRegression(alpha=2.0, max_iter=300, random_state=42)
        lr.fit(sc_lr.fit_transform(X_tr.values), y_tr)
        p_lr = lr.predict_proba(sc_lr.transform(X_te.values))[:, 1]

        reg_med = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.50, max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=20, random_state=42
        )
        reg_med.fit(X_tr.values, r_tr)
        r_pred_med = reg_med.predict(X_te.values)

        blend = 0.55 * p_xgb + 0.45 * p_hgb
        for idx_dt, rp, lrp, yt, rt, rm in zip(X_te.index, blend, p_lr, y_te, r_te, r_pred_med):
            oof_rows.append(
                {
                    "date": idx_dt,
                    "raw_prob": float(rp),
                    "lr_prob": float(lrp),
                    "y_true": int(yt),
                    "actual_ret": float(rt),
                    "pred_med_ret": float(rm),
                }
            )

    if len(oof_rows) < min_oof:
        return {
            "horizon_code": horizon_code,
            "horizon_sessions": horizon_sessions,
            "target_date_utc": target_utc.isoformat(),
            "supported": False,
            "abstention_status": "ABSTAIN / INSUFFICIENT_OOF_SAMPLES",
            "reason": f"Only {len(oof_rows)} purged OOF samples available.",
            "expected_vol_pct": garch.horizon_vol_pct,
            "garch_model": garch.method,
        }

    oof_df = pd.DataFrame(oof_rows)
    cal_split = max(25, int(len(oof_df) * 0.6))
    if cal_split >= len(oof_df) - 10:
        cal_split = len(oof_df) - 10

    cal_part = oof_df.iloc[:cal_split]
    eval_part = oof_df.iloc[cal_split:]

    calibrator = ProbabilityCalibrator().fit(cal_part["raw_prob"].values, cal_part["y_true"].values)
    eval_probs = calibrator.transform(eval_part["raw_prob"].values)

    cls_metrics = evaluate_probabilistic_metrics(eval_part["y_true"].values, eval_probs)
    lr_metrics = evaluate_probabilistic_metrics(eval_part["y_true"].values, eval_part["lr_prob"].values)

    mae_pct = float(mean_absolute_error(eval_part["actual_ret"].values, eval_part["pred_med_ret"].values) * 100.0)
    rmse_pct = float(root_mean_squared_error(eval_part["actual_ret"].values, eval_part["pred_med_ret"].values) * 100.0)

    # Split-Conformal prediction interval width from earlier residual quantiles (80% target coverage)
    cal_res = np.abs(cal_part["actual_ret"].values - cal_part["pred_med_ret"].values)
    n_c = len(cal_res)
    q_lvl = min(0.99, np.ceil((n_c + 1) * 0.80) / n_c)
    conformal_rad = float(np.quantile(cal_res, q_lvl))

    eval_cov = float(
        np.mean(np.abs(eval_part["actual_ret"].values - eval_part["pred_med_ret"].values) <= conformal_rad) * 100.0
    )

    # Fit final production horizon models on all labeled rows cleanly
    lq_f, hq_f = X_lab.quantile(0.005), X_lab.quantile(0.995)
    X_full = X_lab.clip(lower=lq_f, upper=hq_f, axis=1)
    y_full = y_lab.values
    r_full = r_lab.values

    xgb_f = XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=2.5, min_child_weight=10,
        eval_metric="logloss", random_state=42, n_jobs=1,
    )
    xgb_f.fit(X_full, y_full)
    hgb_f = HistGradientBoostingClassifier(
        max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=20, l2_regularization=2.0, random_state=42
    )
    hgb_f.fit(X_full.values, y_full)
    q10_f = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=20, random_state=42).fit(X_full.values, r_full)
    q50_f = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=20, random_state=42).fit(X_full.values, r_full)
    q90_f = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=20, random_state=42).fit(X_full.values, r_full)

    X_live = feats_valid.iloc[[-1]][UNIVERSAL_FEATURES].clip(lower=lq_f, upper=hq_f, axis=1)
    raw_p = 0.55 * float(xgb_f.predict_proba(X_live)[:, 1][0]) + 0.45 * float(hgb_f.predict_proba(X_live.values)[:, 1][0])
    cal_p = float(calibrator.transform(np.array([raw_p]))[0])

    p10_r, p50_r, p90_r = sorted([
        float(q10_f.predict(X_live.values)[0]),
        float(q50_f.predict(X_live.values)[0]),
        float(q90_f.predict(X_live.values)[0]),
    ])
    low_r = min(p10_r, p50_r - conformal_rad)
    high_r = max(p90_r, p50_r + conformal_rad)

    # Empirical flat band probability from training history (bounded cleanly)
    flat_rate = float(np.clip(np.mean(np.abs(r_full) <= flat_band), 0.03, 0.35))
    prob_up = round(cal_p * (1.0 - flat_rate), 4)
    prob_down = round((1.0 - cal_p) * (1.0 - flat_rate), 4)
    prob_flat = round(max(0.0, 1.0 - prob_up - prob_down), 4)

    abstention_status = "ACTIVE"
    if data_source == "synthetic_fallback":
        abstention_status = "ABSTAIN / SYNTHETIC_FALLBACK_DATA"
    elif not integrity_passed:
        abstention_status = "ABSTAIN / INVALID_MARKET_DATA"
    elif not calibrator.is_fitted:
        abstention_status = "ABSTAIN / UNCALIBRATED"
    elif abs(cal_p - 0.50) < 0.03:
        abstention_status = "ABSTAIN / LOW_EDGE"

    model_version = f"univ-{spec.asset_class}-{horizon_code.lower()}-v1"
    return {
        "horizon_code": horizon_code,
        "horizon_sessions": horizon_sessions,
        "target_date_utc": target_utc.isoformat(),
        "supported": True,
        "forecast_ready": (data_source != "synthetic_fallback") and integrity_passed and not abstention_status.startswith("ABSTAIN / SYNTHETIC"),
        "abstention_status": abstention_status,
        "model_version": model_version,
        "training_data_hash": dataset_hash,
        "last_close": round(last_close, 4),
        "median_forecast_price": round(last_close * (1.0 + p50_r), 4),
        "lower_interval_price": round(last_close * (1.0 + low_r), 4),
        "upper_interval_price": round(last_close * (1.0 + high_r), 4),
        "expected_return_pct": round(p50_r * 100.0, 2),
        "downside_p10_return_pct": round(p10_r * 100.0, 2),
        "upside_p90_return_pct": round(p90_r * 100.0, 2),
        "interval_width_pct": round((high_r - low_r) * 100.0, 2),
        "prob_up": prob_up,
        "prob_down": prob_down,
        "prob_flat": prob_flat,
        "calibrated_exceed_hurdle_prob": round(cal_p, 4),
        "hurdle_band_pct": round(flat_band * 100.0, 3),
        "expected_vol_pct": garch.horizon_vol_pct,
        "garch_1d_ann_vol_pct": garch.next_1d_vol_ann_pct,
        "garch_method": garch.method,
        "evaluation": {
            "untouched_oof_samples": int(len(eval_part)),
            "embargo_sessions": embargo,
            "brier_score": cls_metrics["brier_score"],
            "ece_score": cls_metrics["ece_score"],
            "roc_auc": cls_metrics["roc_auc"],
            "directional_accuracy_pct": round(cls_metrics["accuracy"] * 100.0, 1),
            "baseline_lr_brier": lr_metrics["brier_score"],
            "beats_logistic_baseline": cls_metrics["brier_score"] <= lr_metrics["brier_score"],
            "mae_pct": round(mae_pct, 2),
            "rmse_pct": round(rmse_pct, 2),
            "empirical_interval_coverage_pct": round(eval_cov, 1),
            "calibrator_method": calibrator.method,
        },
    }


def generate_universal_multi_horizon_forecast(
    raw_query: str,
    horizons: List[str] | None = None,
) -> Dict[str, Any]:
    """
    Universal Multi-Asset, Multi-Horizon Forecasting Pipeline.
    Adapts data per asset class, detects causal HMM market regime, fits GARCH(1,1)
    volatility + purged independent horizon ML ensembles, and discloses coverage/abstention honestly.
    """
    spec, df, dataset_hash, snap = load_adapted_asset_history(raw_query, period="5y")
    req_horizons = [h.upper().strip() for h in (horizons or ["1D", "5D", "1M", "3M", "6M", "1Y"])]
    valid_horizons = [h for h in req_horizons if h in ASSET_CLASS_HORIZONS]
    if not valid_horizons:
        valid_horizons = ["1D", "5D", "1M"]

    u_key = (spec.canonical_symbol, dataset_hash, tuple(valid_horizons))
    with _UNIV_CACHE_LOCK:
        cached = _UNIVERSAL_FORECAST_CACHE.get(u_key)
        if cached is not None and (time.monotonic() - float(cached["ts"])) < 180.0:
            return cached["data"]

    cross_asset = fetch_cross_asset_context(period="5y")
    feats = build_universal_features(df, spec, cross_asset=cross_asset)
    cutoff_utc = adapter_cutoff_utc(df.index[-1], spec)

    # Causal regime detection on the asset's valid feature slice
    regime_info = {"label": "Sideways / Mean-Reverting", "confidence": 0.5, "transition_warning": True}
    valid_feats = feats.dropna(subset=["ret_5d", "vol_21d", "parkinson_vol_10d"])
    if len(valid_feats) >= 120:
        fit_end = int(len(valid_feats) * 0.7)
        det = MarketRegimeDetector(n_states=3).fit(valid_feats.iloc[:fit_end])
        regime_info = det.describe_latest(valid_feats.iloc[fit_end:])

    forecasts: List[Dict[str, Any]] = []
    for h_code in valid_horizons:
        h_sessions = ASSET_CLASS_HORIZONS[h_code]
        forecasts.append(
            _evaluate_single_horizon(
                spec=spec,
                df=df,
                feats_all=feats,
                horizon_code=h_code,
                horizon_sessions=h_sessions,
                data_source=snap.data_source,
                dataset_hash=dataset_hash,
                integrity_passed=snap.integrity_passed,
                cutoff_utc=cutoff_utc,
            )
        )

    avail_start = pd.Timestamp(df.index[0]).strftime("%Y-%m-%d") if not df.empty else "N/A"
    avail_end = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d") if not df.empty else "N/A"

    res_out = {
        "instrument": {
            "instrument_id": spec.instrument_id,
            "symbol": spec.canonical_symbol,
            "canonical_symbol": spec.canonical_symbol,
            "display_name": spec.display_name,
            "asset_class": spec.asset_class,
            "quote_currency": spec.quote_currency,
            "currency_symbol": spec.currency_symbol,
            "exchange_or_source": spec.exchange_or_source,
            "trading_calendar": spec.trading_calendar,
            "timezone": spec.timezone,
            "data_frequency": spec.data_frequency,
            "corporate_action_or_roll_treatment": spec.corporate_action_or_roll_treatment,
        },
        "provenance": {
            "data_source": snap.data_source,
            "integrity_passed": snap.integrity_passed,
            "forecast_ready": (snap.data_source != "synthetic_fallback") and snap.integrity_passed and len(df) >= spec.minimum_history_bars,
            "data_cutoff_utc": cutoff_utc.isoformat(),
            "dataset_hash": dataset_hash,
            "available_history_start": avail_start,
            "available_history_end": avail_end,
            "history_bars": int(len(df)),
        },
        "regime": regime_info,
        "horizons": forecasts,
        "disclosure": (
            "Each horizon is trained and evaluated independently with horizon-scaled chronological purging; "
            "no guarantees of future returns are implied, and unsupported or synthetic-fallback series abstain automatically."
        ),
    }
    with _UNIV_CACHE_LOCK:
        _UNIVERSAL_FORECAST_CACHE[u_key] = {"ts": time.monotonic(), "data": res_out}
    return res_out
