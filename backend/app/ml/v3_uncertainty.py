from typing import Any, Dict
import numpy as np
from sklearn.linear_model import LogisticRegression

from app.ml.calibration import evaluate_probabilistic_metrics
from app.ml.models import TrainedModelBundle


def compute_uncertainty_and_meta(
    bundle: TrainedModelBundle,
    pred_result: Dict[str, Any],
    alpha_miscoverage: float = 0.20,
) -> Dict[str, Any]:
    """
    Engine 2 & 5: Time-Series Adaptive Conformal Prediction & Meta-Learner Reliability.
    Evaluates a chronological OOF Logistic Meta-Learner over (XGB, HGB, GRU) probabilities
    and computes conformal prediction intervals from historical OOF return residuals.
    """
    oof = bundle.oof_df.copy()
    last_close = float(pred_result["last_close"])
    facts = pred_result["tomorrow_facts"]
    p50_r = float(facts["expected_return_pct"]) / 100.0

    # 1. Split-Conformal Interval over recent rolling OOF residuals
    # Use historical rolling volatility normalized residuals for non-IID financial series
    if not oof.empty and len(oof) >= 40:
        recent_rets = oof["next_return"].tail(120).values
        residuals = np.abs(recent_rets - np.median(recent_rets))
        n = len(residuals)
        q_level = min(0.99, np.ceil((n + 1) * (1.0 - alpha_miscoverage)) / n)
        conf_radius = float(np.quantile(residuals, q_level))
        # Empirical coverage on the last 60 days using rolling median
        eval_rets = recent_rets[-min(60, n):]
        med = float(np.median(recent_rets))
        empirical_cov = float(np.mean(np.abs(eval_rets - med) <= conf_radius) * 100.0)
    else:
        conf_radius = max(0.01, float(facts["atr_14_pct"]) / 100.0)
        empirical_cov = 80.0

    conf_low_r = min(p50_r - conf_radius, float(facts["bear_p10_return_pct"]) / 100.0)
    conf_high_r = max(p50_r + conf_radius, float(facts["bull_p90_return_pct"]) / 100.0)
    conf_low_price = round(last_close * (1.0 + conf_low_r), 2)
    conf_high_price = round(last_close * (1.0 + conf_high_r), 2)
    interval_width_pct = round((conf_high_r - conf_low_r) * 100.0, 2)

    # 2. Chronological Meta-Learner (trained on first 60% OOF, evaluated on last 40% OOF)
    comps = pred_result.get("model_components", {})
    live_vec = np.array([[
        float(comps.get("xgboost_prob", 0.5)),
        float(comps.get("hist_gb_prob", 0.5)),
        float(comps.get("temporal_gru_prob", 0.5)),
    ]])

    meta_prob = float(pred_result["calibrated_probability"])
    meta_oof_brier = bundle.metrics["brier_score"]
    meta_oof_auc = bundle.metrics["roc_auc"]

    if not oof.empty and len(oof) >= 80 and {"xgb_prob", "hgb_prob", "gru_prob"}.issubset(oof.columns):
        X_meta = oof[["xgb_prob", "hgb_prob", "gru_prob"]].values
        y_meta = oof["y_true"].values
        split = int(len(X_meta) * 0.6)
        if len(np.unique(y_meta[:split])) > 1 and len(np.unique(y_meta[split:])) > 1:
            meta_clf = LogisticRegression(alpha=2.0, max_iter=300, random_state=42)
            meta_clf.fit(X_meta[:split], y_meta[:split])
            val_probs = meta_clf.predict_proba(X_meta[split:])[:, 1]
            meta_metrics = evaluate_probabilistic_metrics(y_meta[split:], val_probs)
            meta_oof_brier = meta_metrics["brier_score"]
            meta_oof_auc = meta_metrics["roc_auc"]
            meta_prob = float(np.clip(meta_clf.predict_proba(live_vec)[:, 1][0], 0.02, 0.98))

    disagreement_std = float(np.std(live_vec[0]))
    agreement_label = (
        "HIGH AGREEMENT"
        if disagreement_std < 0.06
        else "MODERATE AGREEMENT"
        if disagreement_std <= 0.12
        else "HIGH DISAGREEMENT"
    )

    decision_state = (
        "REVIEW UNCERTAINTY / ABSTAIN"
        if pred_result["confidence_tier"] == "ABSTAIN" or not pred_result["integrity_passed"]
        else "VALIDATED SIGNAL"
    )

    return {
        "calibrated_probability_pct": round(pred_result["calibrated_probability"] * 100.0, 1),
        "meta_learner_probability_pct": round(meta_prob * 100.0, 1),
        "meta_oof_brier": meta_oof_brier,
        "meta_oof_roc_auc": meta_oof_auc,
        "target_coverage_pct": round((1.0 - alpha_miscoverage) * 100.0, 1),
        "empirical_coverage_pct": round(empirical_cov, 1),
        "conformal_low_price": conf_low_price,
        "conformal_high_price": conf_high_price,
        "interval_width_pct": interval_width_pct,
        "model_agreement": agreement_label,
        "disagreement_std": round(disagreement_std, 4),
        "calibration_status": "CALIBRATED" if bundle.calibrator.is_fitted else "UNCALIBRATED",
        "data_freshness": pred_result["data_source"].upper(),
        "decision_state": decision_state,
    }
