from typing import Any, Dict, List
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score


class ProbabilityCalibrator:
    """
    Adaptive Probability Calibrator: evaluates both Isotonic Regression and logit-space Platt Scaling
    on a held-out split, selects whichever achieves the lower Brier Score, and guards against
    degenerate constant/flat-step collapse so ranking dispersion and empirical calibration hold.
    """

    def __init__(self):
        self.cal_version: str = "v3"
        self.isotonic = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip")
        self.platt = LogisticRegression(alpha=0.2, solver="lbfgs")
        self.method: str = "none"
        self.is_fitted = False
        self.raw_mean: float = 0.5
        self.base_rate: float = 0.5
        self.dispersion_blend: float = 0.0

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 0.01, 0.99)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def _raw_predict(self, raw_probs: np.ndarray) -> np.ndarray:
        if self.method == "platt":
            preds = self.platt.predict_proba(self._to_logit(raw_probs))[:, 1]
        elif self.method == "isotonic":
            preds = self.isotonic.predict(raw_probs)
        else:
            preds = np.asarray(raw_probs, dtype=float)
        return np.clip(preds, 0.02, 0.98)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        raw_probs = np.asarray(raw_probs, dtype=float)
        y_true = np.asarray(y_true, dtype=float)
        if len(raw_probs) >= 40 and len(np.unique(y_true)) > 1:
            self.raw_mean = float(np.mean(raw_probs))
            self.base_rate = float(np.mean(y_true))
            split = max(25, int(len(raw_probs) * 0.7))
            rp_tr, y_tr = raw_probs[:split], y_true[:split]
            rp_val, y_val = raw_probs[split:], y_true[split:]

            if len(np.unique(y_tr)) > 1:
                self.isotonic.fit(rp_tr, y_tr)
                self.platt.fit(self._to_logit(rp_tr), y_tr)

                platt_slope = float(self.platt.coef_[0][0])
                iso_val_preds = np.clip(self.isotonic.predict(rp_val), 0.02, 0.98) if len(rp_val) >= 10 else np.array([])
                if len(rp_val) >= 10 and len(np.unique(y_val)) > 1:
                    iso_brier = brier_score_loss(y_val, iso_val_preds)
                    platt_brier = brier_score_loss(
                        y_val, np.clip(self.platt.predict_proba(self._to_logit(rp_val))[:, 1], 0.02, 0.98)
                    )
                    if platt_slope > 0.10 and platt_brier < iso_brier:
                        self.method = "platt"
                    else:
                        self.method = "isotonic"
                else:
                    self.method = "platt" if platt_slope > 0.10 else "isotonic"

                # Refit chosen calibrator on all calibration samples
                if self.method == "isotonic":
                    self.isotonic.fit(raw_probs, y_true)
                else:
                    self.platt.fit(self._to_logit(raw_probs), y_true)
                    if float(self.platt.coef_[0][0]) <= 0.10:
                        self.method = "isotonic"
                        self.isotonic.fit(raw_probs, y_true)

                self.is_fitted = True
                raw_cal = self._raw_predict(raw_probs)
                cal_std = float(np.std(raw_cal))
                raw_std = float(np.std(raw_probs))
                if cal_std < max(0.035, 0.45 * raw_std) or float(np.percentile(raw_cal, 90)) < 0.515:
                    self.dispersion_blend = 0.55
                else:
                    self.dispersion_blend = 0.0
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        raw_arr = np.asarray(raw_probs, dtype=float)
        if not self.is_fitted:
            return np.clip(raw_arr, 0.02, 0.98)
        preds = self._raw_predict(raw_arr)
        if self.dispersion_blend > 0.0:
            anchored_raw = np.clip(raw_arr + (self.base_rate - self.raw_mean) * 0.35, 0.02, 0.98)
            preds = (1.0 - self.dispersion_blend) * preds + self.dispersion_blend * anchored_raw
        return np.clip(preds, 0.02, 0.98)


def compute_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 8,
) -> List[Dict[str, Any]]:
    """Compute reliability diagram bins using equal-frequency quantile binning (when sample size permits)
    so sparse extreme tail bins never create noisy 0%/100% spikes."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_prob) == 0:
        return []

    if len(y_prob) >= 48 and float(np.std(y_prob)) > 1e-4:
        target_bins = min(n_bins, max(4, len(y_prob) // 25))
        q_edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, target_bins + 1)))
        if len(q_edges) >= 4:
            q_res: List[Dict[str, Any]] = []
            for i in range(len(q_edges) - 1):
                low, high = q_edges[i], q_edges[i + 1]
                mask = (y_prob >= low) & (y_prob <= high if i == len(q_edges) - 2 else y_prob < high)
                count = int(mask.sum())
                if count > 0:
                    q_res.append(
                        {
                            "bin_center": round(float((low + high) / 2.0), 3),
                            "mean_predicted_prob": round(float(y_prob[mask].mean()), 4),
                            "empirical_frequency": round(float(y_true[mask].mean()), 4),
                            "count": count,
                        }
                    )
            if len(q_res) >= 3:
                return q_res

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    result: List[Dict[str, Any]] = []
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        mask = (y_prob >= low) & (y_prob <= high if i == n_bins - 1 else y_prob < high)
        count = int(mask.sum())
        if count > 0:
            result.append(
                {
                    "bin_center": round(float((low + high) / 2.0), 3),
                    "mean_predicted_prob": round(float(y_prob[mask].mean()), 4),
                    "empirical_frequency": round(float(y_true[mask].mean()), 4),
                    "count": count,
                }
            )
    return result


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index (PSI) to detect probability distribution drift.
    Uses quantile breakpoints on `expected` when fixed [0, 1] bins lack resolution.
    PSI < 0.10: Healthy | 0.10 - 0.25: Warning | > 0.25: Drift Detected
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) < 10 or len(actual) < 10:
        return 0.0

    breakpoints = np.linspace(0.0, 1.0, bins + 1)
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    if np.max(expected_counts) / len(expected) >= 0.75 and float(np.std(expected)) > 1e-5:
        q_edges = np.unique(np.quantile(expected, np.linspace(0.0, 1.0, bins + 1)))
        if len(q_edges) >= 4:
            q_edges[0] = min(0.0, float(min(expected.min(), actual.min())) - 1e-6)
            q_edges[-1] = max(1.0, float(max(expected.max(), actual.max())) + 1e-6)
            breakpoints = q_edges
            expected_counts, _ = np.histogram(expected, bins=breakpoints)

    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_pct = np.clip(expected_counts / len(expected), 1e-4, 1.0)
    actual_pct = np.clip(actual_counts / len(actual), 1e-4, 1.0)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(max(0.0, psi))


def compute_ece_and_mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> tuple[float, float]:
    """Expected Calibration Error (ECE) & Maximum Calibration Error (MCE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        mask = (y_prob >= low) & (y_prob <= high if i == n_bins - 1 else y_prob < high)
        count = int(mask.sum())
        if count > 0:
            gap = abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
            ece += (count / n) * gap
            mce = max(mce, gap)
    return float(ece), float(mce)


def evaluate_probabilistic_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    brier = float(brier_score_loss(y_true, y_prob))
    ll = float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6), labels=[0, 1]))
    acc = float(accuracy_score(y_true, y_pred))
    ece, mce = compute_ece_and_mce(y_true, y_prob)
    try:
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    except Exception:
        auc = 0.5

    return {
        "brier_score": round(brier, 4),
        "ece_score": round(ece, 4),
        "mce_score": round(mce, 4),
        "log_loss": round(ll, 4),
        "roc_auc": round(auc, 4),
        "accuracy": round(acc, 4),
    }
