from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from app.ml.features import FEATURE_COLUMNS, FEATURE_LABELS


def _feature_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    if len(expected) < 20 or len(actual) < 10:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / len(expected), 1e-4, 1.0)
    act_pct = np.clip(act_counts / len(actual), 1e-4, 1.0)
    return float(max(0.0, np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))))


def analyze_feature_drift(feats_df: pd.DataFrame, recent_window: int = 30) -> Dict[str, Any]:
    """
    Compare recent feature distribution against historical baseline using
    Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov test.
    """
    if len(feats_df) <= recent_window + 60:
        return {
            "overall_status": "HEALTHY",
            "drifted_feature_count": 0,
            "avg_psi": 0.0,
            "data_quality_score": 100.0,
            "features": [],
        }

    baseline = feats_df.iloc[:-recent_window]
    recent = feats_df.iloc[-recent_window:]

    feature_reports: List[Dict[str, Any]] = []
    drifted_count = 0
    psis: List[float] = []

    for col in FEATURE_COLUMNS:
        base_vals = baseline[col].dropna().values
        rec_vals = recent[col].dropna().values
        psi = _feature_psi(base_vals, rec_vals)
        psis.append(psi)

        ks_stat, p_val = ks_2samp(base_vals, rec_vals)
        base_mean = float(np.mean(base_vals))
        base_std = float(np.std(base_vals)) or 1e-6
        rec_mean = float(np.mean(rec_vals))
        z_shift = (rec_mean - base_mean) / base_std

        if psi >= 0.25 or p_val < 0.01:
            status = "DRIFT"
            drifted_count += 1
        elif psi >= 0.10 or p_val < 0.05:
            status = "WARNING"
        else:
            status = "STABLE"

        feature_reports.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(p_val), 4),
                "z_shift": round(float(z_shift), 3),
                "baseline_mean": round(base_mean, 4),
                "recent_mean": round(rec_mean, 4),
                "status": status,
            }
        )

    feature_reports.sort(key=lambda x: x["psi"], reverse=True)
    avg_psi = float(np.mean(psis)) if psis else 0.0
    missing_pct = float(feats_df[FEATURE_COLUMNS].isna().mean().mean() * 100.0)
    quality_score = max(0.0, 100.0 - missing_pct * 10.0 - drifted_count * 2.5)

    overall_status = (
        "DRIFT_DETECTED"
        if drifted_count >= 4 or avg_psi >= 0.25
        else "WARNING"
        if drifted_count >= 2 or avg_psi >= 0.12
        else "HEALTHY"
    )

    return {
        "overall_status": overall_status,
        "drifted_feature_count": drifted_count,
        "avg_psi": round(avg_psi, 4),
        "data_quality_score": round(quality_score, 1),
        "features": feature_reports,
    }
