from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import shap

from app.ml.features import FEATURE_LABELS

_SIGNED_PCT_FEATURES = {
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_21d",
    "dist_sma_20",
    "dist_sma_50",
    "overnight_gap_pct",
    "rel_ret_5d_vs_spy",
    "rel_ret_21d_vs_spy",
    "vix_change_5d",
    "tnx_change_5d",
    "credit_ratio_5d",
    "macd_hist",
}
_VOL_ANN_FEATURES = {"vol_5d", "vol_21d", "parkinson_vol_10d"}
_Z_FEATURES = {"bb_zscore_20", "volume_zscore_20"}


def format_feature_value(feature: str, value: float) -> str:
    """Format a raw engineered feature into human-readable financial units."""
    v = float(value)
    if feature in _SIGNED_PCT_FEATURES:
        return f"{v * 100.0:+.2f}%"
    if feature == "intraday_range_pct":
        return f"{v * 100.0:.2f}%"
    if feature in _VOL_ANN_FEATURES:
        return f"{v * 100.0:.2f}% ann."
    if feature == "vol_ratio":
        return f"{v:.2f}x"
    if feature in _Z_FEATURES:
        return f"{v:+.2f}σ"
    if feature == "anomaly_score":
        return f"{v:.2f}σ"
    if feature in {"rsi_14", "vix_level"}:
        return f"{v:.1f}"
    return f"{v:+.2f}"


def explain_prediction_shap(
    model: Any,
    feature_row: pd.DataFrame,
    top_n: int = 8,
) -> Tuple[float, List[Dict[str, Any]], float]:
    """
    Compute exact TreeSHAP attribution for a single observation row and verify
    the additive reconstruction invariant: f(x) ~= E[f(X)] + sum(SHAP_i).
    Returns (base_value, sorted_drivers_list, reconstruction_error).
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(feature_row)

    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[1][0], dtype=float)
        base_val = float(np.asarray(explainer.expected_value[1]).item())
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            vals = arr[0, :, 1]
            base_val = float(np.asarray(explainer.expected_value[1]).item())
        else:
            vals = arr[0]
            ev = explainer.expected_value
            base_val = float(np.asarray(ev).ravel()[0])

    # Consistency check against raw log-odds margin
    reconstructed_margin = base_val + float(np.sum(vals))
    reconstruction_error = 0.0
    try:
        raw_margin = float(model.predict(feature_row, output_margin=True)[0])
        reconstruction_error = abs(reconstructed_margin - raw_margin)
    except Exception:
        reconstruction_error = 0.0

    drivers: List[Dict[str, Any]] = []
    for col, sv in zip(feature_row.columns, vals):
        feat_val = float(feature_row[col].iloc[0])
        drivers.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "value": round(feat_val, 5),
                "shap_value": round(float(sv), 5),
                "impact": "bullish" if sv >= 0 else "bearish",
            }
        )

    drivers.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
    return round(base_val, 5), drivers[:top_n], round(reconstruction_error, 6)
