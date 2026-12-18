import hashlib
import json
import logging
import pickle
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import ARTIFACTS_DIR, settings
from app.ml.calibration import (
    ProbabilityCalibrator,
    compute_calibration_curve,
    compute_psi,
    evaluate_probabilistic_metrics,
)
from app.ml.data_pipeline import (
    exchange_cutoff_utc,
    fetch_cross_asset_context,
    fetch_market_data,
    fetch_market_data_with_meta,
    infer_currency,
    infer_exchange,
    next_exchange_session_utc,
    sanitize_ticker_for_filename,
)
from app.ml.explainers import explain_prediction_shap, format_feature_value
from app.ml.features import FEATURE_COLUMNS, build_features
from app.ml.gru_model import GRUSequenceWrapper
from app.ml.market_intelligence import check_event_risk
from app.ml.regimes import MarketRegimeDetector

logger = logging.getLogger(__name__)
_BUNDLE_LOCK_GUARD = threading.Lock()
_TICKER_LOCKS: Dict[str, threading.Lock] = {}
_BUNDLE_RAM_CACHE: Dict[Tuple[str, str, str], "TrainedModelBundle"] = {}


def _get_bundle_lock(ticker: str) -> threading.Lock:
    with _BUNDLE_LOCK_GUARD:
        if ticker not in _TICKER_LOCKS:
            _TICKER_LOCKS[ticker] = threading.Lock()
        return _TICKER_LOCKS[ticker]


REGIME_DYNAMIC_WEIGHTS: Dict[str, Dict[str, float]] = {
    "Low-Vol Bullish": {"xgb": 0.55, "hgb": 0.25, "gru": 0.20},
    "High-Vol Bullish": {"xgb": 0.45, "hgb": 0.30, "gru": 0.25},
    "High-Vol Choppy": {"xgb": 0.35, "hgb": 0.35, "gru": 0.30},
    "Sideways / Mean-Reverting": {"xgb": 0.35, "hgb": 0.25, "gru": 0.40},
    "High-Vol Bearish": {"xgb": 0.40, "hgb": 0.35, "gru": 0.25},
}


def _resolve_weights(regime_label: str, base_weights: Dict[str, float], use_dynamic: bool) -> Dict[str, float]:
    if not use_dynamic:
        return base_weights
    reg_w = REGIME_DYNAMIC_WEIGHTS.get(regime_label, base_weights)
    blended = {
        k: 0.5 * base_weights.get(k, 0.33) + 0.5 * reg_w.get(k, 0.33)
        for k in ("xgb", "hgb", "gru")
    }
    return _normalize_weights(blended)


DEFAULT_PIPELINE_CONFIG: Dict[str, Any] = {
    "xgb_max_depth": 3,
    "xgb_n_estimators": 160,
    "xgb_learning_rate": 0.035,
    "gru_hidden_dim": 24,
    "gru_epochs": 8,
    "gru_seq_len": 15,
    "embargo_days": 5,
    "n_splits": 4,
    "dynamic_regime_weights": True,
    "weights": {"xgb": 0.50, "hgb": 0.25, "gru": 0.25},
}


@dataclass
class TrainedModelBundle:
    ticker: str
    model_version: str
    dataset_hash: str
    config_hash: str
    config: Dict[str, Any]
    xgb_model: XGBClassifier
    hgb_model: HistGradientBoostingClassifier
    gru_model: GRUSequenceWrapper
    calibrator: ProbabilityCalibrator
    regime_detector: MarketRegimeDetector
    oof_df: pd.DataFrame
    metrics: Dict[str, Any]
    calibration_curve: List[Dict[str, Any]]
    psi_score: float
    training_duration_sec: float = 0.0
    model_family: str = "XGBoost + HistGB + TemporalGRU"
    component_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    baseline_benchmarks: Dict[str, Dict[str, float]] = field(default_factory=dict)
    low_q: Any = None
    high_q: Any = None
    q_reg_p10: Any = None
    q_reg_p50: Any = None
    q_reg_p90: Any = None
    high_reg: Any = None
    low_reg: Any = None


def decide_signal(
    probability: float,
    calibrated: bool,
    data_valid: bool,
    model_disagreement: bool,
    data_source: str = "yahoo_finance_live",
) -> tuple[str, str]:
    """
    Abstention & Signal Decision Engine:
    Gates directional calls on real market provenance, data integrity, calibration fit,
    model agreement, and edge. Synthetic fallback data MUST abstain.
    """
    if data_source == "synthetic_fallback":
        return "ABSTAIN / SYNTHETIC FALLBACK DATA", "ABSTAIN"
    if not data_valid:
        return "ABSTAIN / INVALID MARKET DATA", "ABSTAIN"
    if not calibrated:
        return "ABSTAIN / UNCALIBRATED", "ABSTAIN"
    if model_disagreement and 0.42 <= probability <= 0.58:
        return "ABSTAIN / MODEL DISAGREEMENT", "ABSTAIN"
    if probability >= 0.62:
        return "STRONG BULLISH", "HIGH"
    if probability >= 0.535:
        return "MODERATE BULLISH", "MEDIUM"
    if probability <= 0.38:
        return "STRONG BEARISH", "HIGH"
    if probability <= 0.465:
        return "MODERATE BEARISH", "MEDIUM"
    return "ABSTAIN / LOW EDGE — NO TRADE", "ABSTAIN"


def _build_xgb_classifier(cfg: Dict[str, Any]) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=int(cfg.get("xgb_n_estimators", 160)),
        max_depth=int(cfg.get("xgb_max_depth", 3)),
        learning_rate=float(cfg.get("xgb_learning_rate", 0.035)),
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.5,
        min_child_weight=10,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
    )


def _build_hgb_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=140,
        max_depth=4,
        learning_rate=0.04,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=42,
    )


def _normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = max(1e-6, sum(max(0.0, float(v)) for v in weights.values()))
    return {k: max(0.0, float(v)) / total for k, v in weights.items()}


def _config_digest(cfg: Dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:10]


def train_walk_forward_bundle(
    ticker: str,
    force_retrain: bool = False,
    custom_config: Dict[str, Any] | None = None,
    artifact_path_override: Path | None = None,
) -> TrainedModelBundle:
    """
    Train or load a purged walk-forward validated ensemble:
    XGBoost + HistGradientBoosting + PyTorch Temporal GRU + Gaussian HMM + Isotonic Calibrator.
    """
    t0 = time.perf_counter()
    clean_ticker = ticker.upper().strip()

    cfg = json.loads(json.dumps(DEFAULT_PIPELINE_CONFIG))
    if custom_config:
        for k, v in custom_config.items():
            if k == "weights" and isinstance(v, dict):
                cfg["weights"].update(v)
            else:
                cfg[k] = v
    cfg["weights"] = _normalize_weights(cfg["weights"])
    cfg_hash = _config_digest(cfg)

    df, dataset_hash = fetch_market_data(clean_ticker, period="5y")
    safe_name = sanitize_ticker_for_filename(clean_ticker)
    bundle_path: Path = artifact_path_override or (
        ARTIFACTS_DIR / f"{safe_name}_{dataset_hash}_{cfg_hash}.pkl"
    )
    ram_key = (str(bundle_path), dataset_hash, cfg_hash)

    with _get_bundle_lock(clean_ticker):
        if not force_retrain and ram_key in _BUNDLE_RAM_CACHE:
            return _BUNDLE_RAM_CACHE[ram_key]

        if bundle_path.exists() and not force_retrain:
            try:
                with open(bundle_path, "rb") as f:
                    loaded = pickle.load(f)
                    trained_cols = list(getattr(loaded.xgb_model, "feature_names_in_", []))
                    if (
                        hasattr(loaded, "gru_model")
                        and hasattr(loaded, "q_reg_p50")
                        and loaded.q_reg_p50 is not None
                        and getattr(getattr(loaded, "calibrator", None), "cal_version", None) == "v3"
                        and trained_cols == FEATURE_COLUMNS
                    ):
                        _BUNDLE_RAM_CACHE[ram_key] = loaded
                        return loaded
            except Exception as exc:
                logger.warning("Failed to load cached bundle for %s: %s", clean_ticker, exc)

        return _train_walk_forward_bundle_locked(
            clean_ticker=clean_ticker,
            df=df,
            dataset_hash=dataset_hash,
            cfg=cfg,
            cfg_hash=cfg_hash,
            bundle_path=bundle_path,
            ram_key=ram_key,
        )


def _train_walk_forward_bundle_locked(
    clean_ticker: str,
    df: pd.DataFrame,
    dataset_hash: str,
    cfg: Dict[str, Any],
    cfg_hash: str,
    bundle_path: Path,
    ram_key: Tuple[str, str, str],
) -> TrainedModelBundle:
    t0 = time.perf_counter()

    exchange = infer_exchange(clean_ticker)
    cross_asset = fetch_cross_asset_context(period="5y")
    feats_df, target, next_returns = build_features(
        df,
        threshold_bps=settings.TRANSACTION_COST_BPS,
        cross_asset=cross_asset,
        vol_normalized_target=True,
        target_exchange=exchange,
    )

    labeled_mask = target.notna()
    X_all = feats_df.loc[labeled_mask, FEATURE_COLUMNS]
    y_all = target.loc[labeled_mask].astype(int)
    ret_all = next_returns.loc[labeled_mask]
    open_to_close_series = (df["Close"].shift(-1) / df["Open"].shift(-1) - 1.0).reindex(X_all.index).fillna(ret_all)
    daily_vol_all = (feats_df.loc[labeled_mask, "vol_21d"] / np.sqrt(252.0)).fillna(0.01)
    hurdle_all = np.maximum(settings.TRANSACTION_COST_BPS / 10_000.0, 0.10 * daily_vol_all)

    n_samples = len(X_all)
    embargo_days = int(cfg.get("embargo_days", 5))
    if n_samples < 150:
        embargo_days = min(embargo_days, 2)
    n_splits = int(cfg.get("n_splits", 5))
    seq_len = int(cfg.get("gru_seq_len", 20))
    w = cfg["weights"]

    min_train = max(35, min(250, int(n_samples * 0.45)))
    if n_samples - min_train - embargo_days < 15:
        min_train = max(25, n_samples - max(12, n_samples // 4) - embargo_days)
    fold_size = max(12, (n_samples - min_train) // n_splits)

    oof_records: List[Dict[str, Any]] = []

    def _run_split(train_end: int, test_start: int, test_end: int) -> None:
        # Leakage-free winsorization (clip extreme 0.5%-99.5% outliers using ONLY train quantiles)
        X_train_raw = X_all.iloc[:train_end]
        low_q = X_train_raw.quantile(0.005)
        high_q = X_train_raw.quantile(0.995)
        X_train = X_train_raw.clip(lower=low_q, upper=high_q, axis=1)
        y_train = y_all.iloc[:train_end]
        X_test = X_all.iloc[test_start:test_end].clip(lower=low_q, upper=high_q, axis=1)
        y_test = y_all.iloc[test_start:test_end]
        ret_test = ret_all.iloc[test_start:test_end]

        # Exponential recency sample weights (half-life ~ 252 trading days)
        ages = np.arange(len(X_train) - 1, -1, -1, dtype=float)
        sample_weights = np.exp(-ages / 360.0)
        sample_weights = sample_weights / np.mean(sample_weights)

        regime_det = MarketRegimeDetector(n_states=3)
        regime_det.fit(feats_df.iloc[:train_end])
        test_regimes, _ = regime_det.predict_series(feats_df.loc[X_test.index])

        # 1. XGBoost (recency weighted)
        xgb_clf = _build_xgb_classifier(cfg)
        xgb_clf.fit(X_train, y_train, sample_weight=sample_weights)
        xgb_probs = xgb_clf.predict_proba(X_test)[:, 1]

        # 2. HistGradientBoosting (recency weighted)
        hgb_clf = _build_hgb_classifier()
        hgb_clf.fit(X_train.values, y_train.values, sample_weight=sample_weights)
        hgb_probs = hgb_clf.predict_proba(X_test.values)[:, 1]

        # 3. PyTorch Temporal GRU
        gru_clf = GRUSequenceWrapper(
            seq_len=seq_len,
            hidden_dim=int(cfg.get("gru_hidden_dim", 24)),
            epochs=int(cfg.get("gru_epochs", 8)),
        )
        gru_clf.fit(X_train.values, y_train.values)
        ctx_start = max(0, test_start - seq_len + 1)
        X_ctx = X_all.iloc[ctx_start:test_end].clip(lower=low_q, upper=high_q, axis=1).values
        gru_probs = gru_clf.predict_proba_aligned(X_ctx, target_len=len(X_test))

        # 4. Simple Baselines (Majority Class, 1D Momentum, Logistic Regression)
        lr_scaler = StandardScaler()
        X_tr_lr = lr_scaler.fit_transform(X_train.values)
        X_te_lr = lr_scaler.transform(X_test.values)
        lr_clf = LogisticRegression(max_iter=300, alpha=2.0, random_state=42)
        lr_clf.fit(X_tr_lr, y_train.values)
        lr_probs = lr_clf.predict_proba(X_te_lr)[:, 1]
        maj_prob = float(y_train.mean())
        mom_probs = np.where(X_test["ret_1d"].values > 0, 0.55, 0.45)

        use_dyn = bool(cfg.get("dynamic_regime_weights", True))
        raw_blend = np.array([
            _resolve_weights(str(reg), w, use_dyn)["xgb"] * xp
            + _resolve_weights(str(reg), w, use_dyn)["hgb"] * hp
            + _resolve_weights(str(reg), w, use_dyn)["gru"] * gp
            for xp, hp, gp, reg in zip(xgb_probs, hgb_probs, gru_probs, test_regimes.values)
        ])

        otc_test = open_to_close_series.iloc[test_start:test_end]
        hurdle_test = hurdle_all.iloc[test_start:test_end]
        for dt, rp, xp, hp, gp, lrp, mp, momp, yt, nr, otc, hdl, reg in zip(
            X_test.index,
            raw_blend,
            xgb_probs,
            hgb_probs,
            gru_probs,
            lr_probs,
            np.full(len(X_test), maj_prob),
            mom_probs,
            y_test.values,
            ret_test.values,
            otc_test.values,
            hurdle_test.values,
            test_regimes.values,
        ):
            oof_records.append(
                {
                    "date": dt,
                    "raw_prob": float(rp),
                    "xgb_prob": float(xp),
                    "hgb_prob": float(hp),
                    "gru_prob": float(gp),
                    "lr_prob": float(lrp),
                    "maj_prob": float(mp),
                    "mom_prob": float(momp),
                    "y_true": int(yt),
                    "next_return": float(nr),
                    "next_open_to_close": float(otc),
                    "target_hurdle": float(hdl),
                    "regime": str(reg),
                }
            )

    for split_idx in range(n_splits):
        train_end = min_train + split_idx * fold_size
        test_start = train_end + embargo_days
        test_end = min(test_start + fold_size, n_samples)
        if split_idx == n_splits - 1:
            test_end = n_samples

        if test_start >= n_samples or test_end - test_start < 10:
            break
        _run_split(train_end, test_start, test_end)

    if not oof_records and n_samples >= 20:
        fallback_train_end = max(12, int(n_samples * 0.7))
        fallback_test_start = min(n_samples - 5, fallback_train_end + 1)
        _run_split(fallback_train_end, fallback_test_start, n_samples)

    oof_df = pd.DataFrame(oof_records)
    calibrator = ProbabilityCalibrator()
    if len(oof_df) >= 80:
        split_cal = int(len(oof_df) * 0.55)
        embargo_cal = min(5, max(1, len(oof_df) // 40))
        eval_start = min(len(oof_df) - 10, split_cal + embargo_cal)

        # Strictly causal prefix calibration for rows before eval_start (zero future label access)
        cal_vals = oof_df["raw_prob"].values.copy()
        block_size = 40
        for b_start in range(block_size, eval_start, block_size):
            b_end = min(b_start + block_size, eval_start)
            prefix_end = max(0, b_start - embargo_cal)
            if prefix_end >= 40:
                prefix_cal = ProbabilityCalibrator().fit(
                    oof_df["raw_prob"].iloc[:prefix_end].values,
                    oof_df["y_true"].iloc[:prefix_end].values,
                )
                cal_vals[b_start:b_end] = prefix_cal.transform(oof_df["raw_prob"].iloc[b_start:b_end].values)

        # Final calibrator fitted ONLY on [:split_cal], evaluated on untouched [eval_start:]
        calibrator.fit(
            oof_df["raw_prob"].iloc[:split_cal].values,
            oof_df["y_true"].iloc[:split_cal].values,
        )
        cal_vals[eval_start:] = calibrator.transform(oof_df["raw_prob"].iloc[eval_start:].values)
        oof_df["calibrated_prob"] = cal_vals
        eval_df = oof_df.iloc[eval_start:]
    elif len(oof_df) >= 50:
        split_cal = int(len(oof_df) * 0.6)
        calibrator.fit(
            oof_df["raw_prob"].iloc[:split_cal].values,
            oof_df["y_true"].iloc[:split_cal].values,
        )
        cal_vals = oof_df["raw_prob"].values.copy()
        cal_vals[split_cal:] = calibrator.transform(oof_df["raw_prob"].iloc[split_cal:].values)
        oof_df["calibrated_prob"] = cal_vals
        eval_df = oof_df.iloc[split_cal:]
    else:
        oof_df["calibrated_prob"] = oof_df["raw_prob"]
        eval_df = oof_df

    metrics = evaluate_probabilistic_metrics(
        eval_df["y_true"].values, eval_df["calibrated_prob"].values
    )
    component_metrics = {
        "xgboost": evaluate_probabilistic_metrics(eval_df["y_true"].values, eval_df["xgb_prob"].values),
        "hist_gb": evaluate_probabilistic_metrics(eval_df["y_true"].values, eval_df["hgb_prob"].values),
        "temporal_gru": evaluate_probabilistic_metrics(eval_df["y_true"].values, eval_df["gru_prob"].values),
    }
    baseline_benchmarks = {
        "majority_class": evaluate_probabilistic_metrics(eval_df["y_true"].values, eval_df["maj_prob"].values),
        "momentum_1d": evaluate_probabilistic_metrics(eval_df["y_true"].values, eval_df["mom_prob"].values),
        "logistic_regression": evaluate_probabilistic_metrics(eval_df["y_true"].values, eval_df["lr_prob"].values),
    }

    cal_curve = compute_calibration_curve(
        eval_df["y_true"].values, eval_df["calibrated_prob"].values
    )

    half = max(15, len(eval_df) // 2)
    psi_score = compute_psi(
        eval_df["calibrated_prob"].iloc[:half].values,
        eval_df["calibrated_prob"].iloc[-min(60, len(eval_df)):].values,
    )

    # Final production models on all labeled rows with recency weighting & winsorization
    final_regime_det = MarketRegimeDetector(n_states=3)
    final_regime_det.fit(feats_df.loc[labeled_mask])

    all_low_q = X_all.quantile(0.005)
    all_high_q = X_all.quantile(0.995)
    X_all_clipped = X_all.clip(lower=all_low_q, upper=all_high_q, axis=1)
    all_ages = np.arange(len(X_all_clipped) - 1, -1, -1, dtype=float)
    all_weights = np.exp(-all_ages / 360.0)
    all_weights = all_weights / np.mean(all_weights)

    final_xgb = _build_xgb_classifier(cfg)
    final_xgb.fit(X_all_clipped, y_all, sample_weight=all_weights)

    final_hgb = _build_hgb_classifier()
    final_hgb.fit(X_all_clipped.values, y_all.values, sample_weight=all_weights)

    final_gru = GRUSequenceWrapper(
        seq_len=seq_len,
        hidden_dim=int(cfg.get("gru_hidden_dim", 24)),
        epochs=int(cfg.get("gru_epochs", 8)),
    )
    final_gru.fit(X_all_clipped.values, y_all.values)

    # Fit quantile close & intraday High/Low regressors once inside bundle (zero training at inference)
    r_lab = ret_all.values
    q_reg_p10 = GradientBoostingRegressor(loss="quantile", alpha=0.10, n_estimators=70, max_depth=3, learning_rate=0.04, min_samples_leaf=15, subsample=0.85, random_state=42).fit(X_all_clipped.values, r_lab)
    q_reg_p50 = GradientBoostingRegressor(loss="quantile", alpha=0.50, n_estimators=70, max_depth=3, learning_rate=0.04, min_samples_leaf=15, subsample=0.85, random_state=42).fit(X_all_clipped.values, r_lab)
    q_reg_p90 = GradientBoostingRegressor(loss="quantile", alpha=0.90, n_estimators=70, max_depth=3, learning_rate=0.04, min_samples_leaf=15, subsample=0.85, random_state=42).fit(X_all_clipped.values, r_lab)

    next_high_ret = (df["High"].shift(-1) / df["Close"] - 1.0).reindex(X_all_clipped.index)
    next_low_ret = (df["Low"].shift(-1) / df["Close"] - 1.0).reindex(X_all_clipped.index)
    hl_valid = next_high_ret.notna() & next_low_ret.notna()
    high_reg = GradientBoostingRegressor(loss="quantile", alpha=0.65, n_estimators=60, max_depth=3, learning_rate=0.04, min_samples_leaf=15, random_state=42).fit(X_all_clipped.loc[hl_valid].values, next_high_ret.loc[hl_valid].values)
    low_reg = GradientBoostingRegressor(loss="quantile", alpha=0.35, n_estimators=60, max_depth=3, learning_rate=0.04, min_samples_leaf=15, random_state=42).fit(X_all_clipped.loc[hl_valid].values, next_low_ret.loc[hl_valid].values)

    elapsed = round(time.perf_counter() - t0, 2)

    bundle = TrainedModelBundle(
        ticker=clean_ticker,
        model_version=f"ens-v2-{dataset_hash[:6]}-{cfg_hash[:4]}",
        dataset_hash=dataset_hash,
        config_hash=cfg_hash,
        config=cfg,
        xgb_model=final_xgb,
        hgb_model=final_hgb,
        gru_model=final_gru,
        calibrator=calibrator,
        regime_detector=final_regime_det,
        oof_df=oof_df,
        metrics=metrics,
        calibration_curve=cal_curve,
        psi_score=round(psi_score, 4),
        training_duration_sec=elapsed,
        component_metrics=component_metrics,
        baseline_benchmarks=baseline_benchmarks,
        low_q=all_low_q,
        high_q=all_high_q,
        q_reg_p10=q_reg_p10,
        q_reg_p50=q_reg_p50,
        q_reg_p90=q_reg_p90,
        high_reg=high_reg,
        low_reg=low_reg,
    )

    try:
        with open(bundle_path, "wb") as f:
            pickle.dump(bundle, f)
    except Exception as exc:
        logger.warning("Could not cache model bundle: %s", exc)

    _BUNDLE_RAM_CACHE[ram_key] = bundle
    return bundle


def generate_live_prediction(
    ticker: str,
    force_retrain: bool = False,
    bundle_override: TrainedModelBundle | None = None,
) -> Dict[str, Any]:
    """
    Generate a calibrated ensemble forecast with component breakdown, TreeSHAP attribution,
    market regime classification, and anomaly detection.
    """
    clean_ticker = ticker.upper().strip()
    bundle = bundle_override or train_walk_forward_bundle(clean_ticker, force_retrain=force_retrain)

    df, _, snapshot = fetch_market_data_with_meta(clean_ticker, period="5y")
    cross_asset = fetch_cross_asset_context(period="5y")
    feats_df, target_series, next_returns = build_features(
        df,
        threshold_bps=settings.TRANSACTION_COST_BPS,
        cross_asset=cross_asset,
        vol_normalized_target=True,
        target_exchange=snapshot.exchange,
    )

    # Apply exact training winsorization bounds for training/inference parity
    if bundle.low_q is not None and bundle.high_q is not None:
        X_infer_df = feats_df[FEATURE_COLUMNS].clip(lower=bundle.low_q, upper=bundle.high_q, axis=1)
    else:
        X_infer_df = feats_df[FEATURE_COLUMNS]

    latest_row = X_infer_df.iloc[[-1]]
    latest_date = feats_df.index[-1]
    last_close = float(df["Close"].iloc[-1])

    regime_info = bundle.regime_detector.describe_latest(feats_df)

    xgb_prob = float(bundle.xgb_model.predict_proba(latest_row)[:, 1][0])
    hgb_prob = float(bundle.hgb_model.predict_proba(latest_row.values)[:, 1][0])

    seq_len = int(bundle.config.get("gru_seq_len", 15))
    gru_ctx = X_infer_df.iloc[-seq_len:].values
    gru_prob = float(bundle.gru_model.predict_proba_aligned(gru_ctx, target_len=1)[0])

    disagreement_std = float(np.std([xgb_prob, hgb_prob, gru_prob]))
    model_disagreement = disagreement_std > 0.12

    base_w = bundle.config.get("weights", {"xgb": 0.5, "hgb": 0.25, "gru": 0.25})
    w = _resolve_weights(regime_info["label"], base_w, bool(bundle.config.get("dynamic_regime_weights", True)))
    raw_prob = float(w["xgb"] * xgb_prob + w["hgb"] * hgb_prob + w["gru"] * gru_prob)
    cal_prob = float(bundle.calibrator.transform(np.array([raw_prob]))[0])
    predicted_dir = 1 if cal_prob >= 0.5 else 0

    signal_label, confidence_tier = decide_signal(
        probability=cal_prob,
        calibrated=bundle.calibrator.is_fitted,
        data_valid=snapshot.integrity_passed,
        model_disagreement=model_disagreement,
        data_source=snapshot.data_source,
    )

    anomaly_score = float(feats_df["anomaly_score"].iloc[-1])
    is_anomaly = anomaly_score >= 2.2
    anomaly_reason = (
        "Unusual price/volume/range shock detected (>2.2σ composite)"
        if is_anomaly
        else "Market microstructure within normal statistical bounds"
    )

    base_val, top_drivers, shap_err = explain_prediction_shap(bundle.xgb_model, latest_row, top_n=8)

    # Pure inference on pre-trained bundle quantile & High/Low models (no training per request!)
    latest_np = latest_row.values
    p10_r, p50_r, p90_r = sorted([
        float(bundle.q_reg_p10.predict(latest_np)[0]),
        float(bundle.q_reg_p50.predict(latest_np)[0]),
        float(bundle.q_reg_p90.predict(latest_np)[0]),
    ])

    raw_high_r = float(bundle.high_reg.predict(latest_np)[0])
    raw_low_r = float(bundle.low_reg.predict(latest_np)[0])

    event_risk = check_event_risk(clean_ticker)
    if event_risk["event_risk_active"]:
        raw_high_r *= 1.25
        raw_low_r *= 1.25

    # Enforce strict structural & quantile monotonicity invariants:
    # predicted_low <= bear_p10 <= expected_median <= bull_p90 <= predicted_high
    pred_high_r = max(raw_high_r, p90_r, p50_r, 0.001)
    pred_low_r = min(raw_low_r, p10_r, p50_r, -0.001)

    close_s = df["Close"].astype(float)
    daily_vol = np.log(close_s / close_s.shift(1)).rolling(21, min_periods=5).std().iloc[-1]
    base_hurdle = settings.TRANSACTION_COST_BPS / 10_000.0
    target_hurdle = float(max(base_hurdle, 0.10 * float(daily_vol if not pd.isna(daily_vol) else 0.01)))
    prob_exceed_hurdle = round(cal_prob, 4)
    prob_below_or_flat = round(1.0 - cal_prob, 4)
    hurdle_definition = (
        f"Binary class 1 = Next close return > +{target_hurdle * 100.0:.2f}% volatility hurdle; "
        f"Class 0 (P={prob_below_or_flat * 100.0:.1f}%) covers flat/below-hurdle outcomes as well as negative returns."
    )

    # 14-day ATR in dollars & %
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = float(tr.rolling(14).mean().iloc[-1])

    sma_20 = float(df["Close"].rolling(20).mean().iloc[-1])
    sma_50 = float(df["Close"].rolling(50).mean().iloc[-1])
    support_20d = float(df["Low"].tail(20).min())
    resistance_20d = float(df["High"].tail(20).max())
    last_high = float(df["High"].iloc[-1])
    last_low = float(df["Low"].iloc[-1])
    pivot_point = (last_high + last_low + last_close) / 3.0
    pred_high_p = last_close * (1.0 + pred_high_r)
    pred_low_p = last_close * (1.0 + pred_low_r)
    risk_reward_ratio = max(0.0, pred_high_p - last_close) / max(1e-6, last_close - pred_low_p)
    last_vol = float(df["Volume"].iloc[-1])
    avg_vol_20 = float(df["Volume"].rolling(20).mean().iloc[-1]) or 1.0

    oof = bundle.oof_df
    hist_up_rate = float(oof["y_true"].mean() * 100.0) if not oof.empty else 50.0
    sim_mask = (oof["calibrated_prob"] - cal_prob).abs() <= 0.06
    sim_count = int(sim_mask.sum())
    if sim_count >= 5:
        sim_hits = (
            (oof.loc[sim_mask, "calibrated_prob"] >= 0.5).astype(int)
            == oof.loc[sim_mask, "y_true"]
        ).mean() * 100.0
    else:
        sim_hits = float(bundle.metrics["accuracy"] * 100.0)

    # Human-readable, fact-grounded reasons to go Higher vs Lower
    bullish_reasons: List[str] = []
    bearish_reasons: List[str] = []

    for drv in top_drivers:
        val_fmt = format_feature_value(drv["feature"], drv["value"])
        sv = float(drv["shap_value"])
        if drv["impact"] == "bullish":
            bullish_reasons.append(
                f"{drv['label']} ({val_fmt}) pushes forecast UP ({sv:+.3f} TreeSHAP log-odds)."
            )
        else:
            bearish_reasons.append(
                f"{drv['label']} ({val_fmt}) pulls forecast DOWN ({sv:+.3f} TreeSHAP log-odds)."
            )

    currency_code, currency_symbol = infer_currency(clean_ticker)
    if last_close > sma_20 and sma_20 > sma_50:
        bullish_reasons.append(
            f"Trend alignment: Close ({currency_symbol}{last_close:.2f}) trades above SMA-20 ({currency_symbol}{sma_20:.2f}) and SMA-50 ({currency_symbol}{sma_50:.2f})."
        )
    elif last_close < sma_20 and sma_20 < sma_50:
        bearish_reasons.append(
            f"Downtrend pressure: Close ({currency_symbol}{last_close:.2f}) sits below SMA-20 ({currency_symbol}{sma_20:.2f}) and SMA-50 ({currency_symbol}{sma_50:.2f})."
        )

    if regime_info["label"] == "Low-Vol Bullish":
        bullish_reasons.append(
            f"HMM Market Regime is Low-Vol Bullish ({regime_info['confidence']*100:.0f}% confidence), supporting upward follow-through."
        )
    elif regime_info["label"] == "High-Vol Bearish":
        bearish_reasons.append(
            f"HMM Market Regime is High-Vol Bearish ({regime_info['confidence']*100:.0f}% confidence), increasing downside tail risk."
        )

    rsi_val = float(feats_df["rsi_14"].iloc[-1])
    if rsi_val <= 35.0:
        bullish_reasons.append(f"RSI-14 is oversold at {rsi_val:.1f}, favoring a mean-reversion bounce.")
    elif rsi_val >= 70.0:
        bearish_reasons.append(f"RSI-14 is overbought at {rsi_val:.1f}, raising pullback risk.")

    if not bullish_reasons:
        bullish_reasons.append(
            f"20-day support holds at {currency_symbol}{support_20d:.2f} with {hist_up_rate:.1f}% historical up-day base rate."
        )
    if not bearish_reasons:
        bearish_reasons.append(
            f"20-day resistance sits near {currency_symbol}{resistance_20d:.2f} with ±{currency_symbol}{atr_14:.2f} ({atr_14 / max(1e-6, last_close) * 100.0:.2f}%) typical daily swing."
        )

    if event_risk["event_risk_active"]:
        bearish_reasons.insert(0, event_risk["event_label"])

    direction_verdict = (
        "TOMORROW LIKELY ABOVE HURDLE (BULLISH)"
        if cal_prob >= 0.535
        else "TOMORROW LIKELY SUB-HURDLE / WEAK"
        if cal_prob <= 0.465
        else "ABSTAIN / LOW EDGE — NO CLEAR DIRECTION"
    )

    tomorrow_facts = {
        "direction_verdict": direction_verdict,
        "target_hurdle_pct": round(target_hurdle * 100.0, 3),
        "prob_exceed_hurdle": prob_exceed_hurdle,
        "prob_below_or_flat": prob_below_or_flat,
        "hurdle_definition": hurdle_definition,
        "predicted_high_price": round(last_close * (1.0 + pred_high_r), 2),
        "predicted_high_pct": round(pred_high_r * 100.0, 2),
        "predicted_low_price": round(last_close * (1.0 + pred_low_r), 2),
        "predicted_low_pct": round(pred_low_r * 100.0, 2),
        "expected_median_price": round(last_close * (1.0 + p50_r), 2),
        "expected_return_pct": round(p50_r * 100.0, 2),
        "bear_p10_price": round(last_close * (1.0 + p10_r), 2),
        "bear_p10_return_pct": round(p10_r * 100.0, 2),
        "bull_p90_price": round(last_close * (1.0 + p90_r), 2),
        "bull_p90_return_pct": round(p90_r * 100.0, 2),
        "atr_14_dollar": round(atr_14, 2),
        "atr_14_pct": round(atr_14 / max(1e-6, last_close) * 100.0, 2),
        "ret_1d_pct": round(float(feats_df["ret_1d"].iloc[-1] * 100.0), 2),
        "ret_5d_pct": round(float(feats_df["ret_5d"].iloc[-1] * 100.0), 2),
        "ret_21d_pct": round(float(feats_df["ret_21d"].iloc[-1] * 100.0), 2),
        "rsi_14": round(float(feats_df["rsi_14"].iloc[-1]), 1),
        "sma_20": round(sma_20, 2),
        "sma_50": round(sma_50, 2),
        "dist_sma_20_pct": round(float(feats_df["dist_sma_20"].iloc[-1] * 100.0), 2),
        "dist_sma_50_pct": round(float(feats_df["dist_sma_50"].iloc[-1] * 100.0), 2),
        "support_20d": round(support_20d, 2),
        "resistance_20d": round(resistance_20d, 2),
        "pivot_point": round(pivot_point, 2),
        "risk_reward_ratio": round(risk_reward_ratio, 2),
        "realized_vol_21d_pct": round(float(feats_df["vol_21d"].iloc[-1] * 100.0), 2),
        "vix_level": round(float(feats_df["vix_level"].iloc[-1]), 2),
        "volume_vs_20d_avg": round(last_vol / avg_vol_20, 2),
        "last_volume": round(last_vol, 0),
        "oof_brier_score": bundle.metrics["brier_score"],
        "oof_roc_auc": bundle.metrics["roc_auc"],
        "oof_accuracy_pct": round(float(bundle.metrics["accuracy"] * 100.0), 1),
        "historical_up_rate_pct": round(hist_up_rate, 1),
        "similar_signal_hit_rate_pct": round(float(sim_hits), 1),
        "similar_signal_count": sim_count,
        "event_risk_active": event_risk["event_risk_active"],
        "event_label": event_risk["event_label"],
        "bullish_reasons": bullish_reasons[:4],
        "bearish_reasons": bearish_reasons[:4],
    }

    return {
        "ticker": clean_ticker,
        "exchange": snapshot.exchange,
        "currency_code": currency_code,
        "currency_symbol": currency_symbol,
        "data_source": snapshot.data_source,
        "integrity_passed": snapshot.integrity_passed,
        "data_cutoff_timestamp": exchange_cutoff_utc(latest_date, snapshot.exchange),
        "target_date": next_exchange_session_utc(latest_date, snapshot.exchange),
        "model_version": bundle.model_version,
        "dataset_hash": bundle.dataset_hash,
        "raw_probability": round(raw_prob, 4),
        "calibrated_probability": round(cal_prob, 4),
        "prob_exceed_hurdle": prob_exceed_hurdle,
        "prob_below_or_flat": prob_below_or_flat,
        "target_hurdle_pct": round(target_hurdle * 100.0, 3),
        "hurdle_definition": hurdle_definition,
        "predicted_direction": predicted_dir,
        "signal_label": signal_label,
        "confidence_tier": confidence_tier,
        "model_disagreement": model_disagreement,
        "shap_reconstruction_error": shap_err,
        "model_components": {
            "xgboost_prob": round(xgb_prob, 4),
            "hist_gb_prob": round(hgb_prob, 4),
            "temporal_gru_prob": round(gru_prob, 4),
            "weights": w,
        },
        "tomorrow_facts": tomorrow_facts,
        "regime": regime_info,
        "anomaly": {
            "score": round(anomaly_score, 3),
            "is_anomaly": is_anomaly,
            "reason": anomaly_reason,
        },
        "top_drivers": top_drivers,
        "base_value": base_val,
        "last_close": round(last_close, 2),
        "bundle": bundle,
    }
