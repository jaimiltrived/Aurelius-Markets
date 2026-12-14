import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

REGIME_DESCRIPTIONS: Dict[str, str] = {
    "Low-Vol Bullish": "Steady upward drift with compressed realized volatility; momentum signals are historically reliable.",
    "High-Vol Bearish": "Elevated turbulence and negative drift; tail-risk hedging and tighter confidence thresholds advised.",
    "High-Vol Bullish": "Elevated turbulence with positive training drift; momentum stays active amid wider daily swings.",
    "High-Vol Choppy": "Elevated turbulence with near-zero net drift; expect wide two-way whipsaws.",
    "Sideways / Mean-Reverting": "Range-bound, choppy price action; trend-following signals frequently whipsaw.",
}


class MarketRegimeDetector:
    """
    3-state Gaussian Hidden Markov Model (HMM) for market regime classification.
    Uses rolling return and volatility features to distinguish Bullish, Bearish, and Sideways states.
    """

    def __init__(self, n_states: int = 3, random_state: int = 42):
        self.n_states = n_states
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.hmm = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=200,
            random_state=random_state,
        )
        self.state_label_map: Dict[int, str] = {}
        self.last_train_posterior_: np.ndarray | None = None
        self.last_train_end_date_: pd.Timestamp | None = None
        self.is_fitted = False

    def _extract_regime_matrix(self, features_df: pd.DataFrame) -> np.ndarray:
        cols = ["ret_5d", "vol_21d", "parkinson_vol_10d"]
        mat = features_df[cols].fillna(0.0).values
        return mat

    def fit(self, train_features: pd.DataFrame) -> "MarketRegimeDetector":
        mat = self._extract_regime_matrix(train_features)
        scaled = self.scaler.fit_transform(mat)

        try:
            self.hmm.fit(scaled)
            states = self.hmm.predict(scaled)
        except Exception as exc:
            logger.warning("HMM fit failed, using volatility-quantile fallback: %s", exc)
            self.is_fitted = False
            return self

        # Map each hidden state to an interpretable financial regime
        state_stats: List[Tuple[int, float, float]] = []
        for s in range(self.n_states):
            mask = states == s
            if mask.sum() == 0:
                state_stats.append((s, 0.0, 0.20))
            else:
                mean_ret = float(train_features["ret_5d"].iloc[mask].mean())
                mean_vol = float(train_features["vol_21d"].iloc[mask].mean())
                state_stats.append((s, mean_ret, mean_vol))

        # Highest volatility state -> classify by empirical drift rather than assuming bearish
        sorted_by_vol = sorted(state_stats, key=lambda x: x[2], reverse=True)
        high_vol_state, high_vol_ret, _ = sorted_by_vol[0]
        if high_vol_ret < -0.001:
            high_vol_label = "High-Vol Bearish"
        elif high_vol_ret > 0.001:
            high_vol_label = "High-Vol Bullish"
        else:
            high_vol_label = "High-Vol Choppy"

        remaining = [st for st in state_stats if st[0] != high_vol_state]
        # Highest mean return among remaining -> Low-Vol Bullish
        sorted_by_ret = sorted(remaining, key=lambda x: x[1], reverse=True)
        bull_state = sorted_by_ret[0][0]
        sideways_state = sorted_by_ret[1][0] if len(sorted_by_ret) > 1 else bull_state

        self.state_label_map = {
            bull_state: "Low-Vol Bullish",
            high_vol_state: high_vol_label,
            sideways_state: "Sideways / Mean-Reverting",
        }
        train_filtered = self._forward_filter_probs(scaled)
        self.last_train_posterior_ = train_filtered[-1].copy() if len(train_filtered) > 0 else None
        self.last_train_end_date_ = (
            pd.Timestamp(train_features.index[-1]) if len(train_features.index) > 0 else None
        )
        self.is_fitted = True
        return self

    def _forward_filter_probs(
        self,
        scaled: np.ndarray,
        initial_posterior: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Purely causal HMM forward filter: P(S_t | x_{1:t}).
        Unlike hmm.predict_proba() (Forward-Backward), this never uses future emissions x_{t+1:T}.
        When evaluating a chronological continuation after training, propagates initial_posterior @ transmat
        instead of resetting to hmm.startprob_.
        """
        n_obs = len(scaled)
        k = self.n_states
        if n_obs == 0:
            return np.empty((0, k), dtype=float)

        log_emit = self.hmm._compute_log_likelihood(scaled)
        startprob = np.clip(self.hmm.startprob_, 1e-12, 1.0)
        transmat = np.clip(self.hmm.transmat_, 1e-12, 1.0)

        filtered = np.zeros((n_obs, k), dtype=float)

        # t = 0: carry forward training posterior via transition step if evaluating continuation
        if initial_posterior is not None and len(initial_posterior) == k:
            prior0 = np.clip(np.asarray(initial_posterior, dtype=float) @ transmat, 1e-12, 1.0)
        else:
            prior0 = startprob
        lp0 = np.log(prior0) + log_emit[0]
        lp0 -= np.max(lp0)
        p0 = np.exp(lp0)
        filtered[0] = p0 / np.sum(p0)

        # t = 1..T-1
        for t in range(1, n_obs):
            prior = filtered[t - 1] @ transmat
            prior = np.clip(prior, 1e-12, 1.0)
            lt = np.log(prior) + log_emit[t]
            lt -= np.max(lt)
            pt = np.exp(lt)
            filtered[t] = pt / np.sum(pt)

        return filtered

    def _continuation_posterior(self, features_df: pd.DataFrame) -> np.ndarray | None:
        last_post = getattr(self, "last_train_posterior_", None)
        last_end = getattr(self, "last_train_end_date_", None)
        if (
            last_post is not None
            and last_end is not None
            and len(features_df.index) > 0
            and pd.Timestamp(features_df.index[0]) > last_end
        ):
            return last_post
        return None

    def predict_series(self, features_df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """Return strictly causal filtered (regime_labels, regime_confidences) aligned to features_df.index."""
        if not self.is_fitted:
            vol = features_df["vol_21d"].fillna(0.2)
            ret = features_df["ret_5d"].fillna(0.0)
            labels = []
            for r, v in zip(ret, vol):
                if v > vol.median() * 1.25:
                    labels.append("High-Vol Bearish")
                elif r > 0:
                    labels.append("Low-Vol Bullish")
                else:
                    labels.append("Sideways / Mean-Reverting")
            return (
                pd.Series(labels, index=features_df.index, name="regime"),
                pd.Series(0.65, index=features_df.index, name="regime_confidence"),
            )

        mat = self._extract_regime_matrix(features_df)
        scaled = self.scaler.transform(mat)
        probs = self._forward_filter_probs(scaled, initial_posterior=self._continuation_posterior(features_df))
        raw_states = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        labels = [self.state_label_map.get(int(s), "Sideways / Mean-Reverting") for s in raw_states]

        return (
            pd.Series(labels, index=features_df.index, name="regime"),
            pd.Series(confidences, index=features_df.index, name="regime_confidence"),
        )

    def describe_latest(self, features_df: pd.DataFrame) -> dict:
        if not self.is_fitted:
            labels, confs = self.predict_series(features_df)
            latest_label = str(labels.iloc[-1])
            latest_conf = float(confs.iloc[-1])
            probs_dict = {
                "low_vol_bullish": round(latest_conf if latest_label == "Low-Vol Bullish" else (1 - latest_conf) / 2, 4),
                "high_vol_bearish": round(latest_conf if latest_label == "High-Vol Bearish" else (1 - latest_conf) / 2, 4),
                "sideways": round(latest_conf if latest_label == "Sideways / Mean-Reverting" else (1 - latest_conf) / 2, 4),
            }
            state_id = 0
        else:
            mat = self._extract_regime_matrix(features_df)
            scaled = self.scaler.transform(mat)
            probs = self._forward_filter_probs(scaled, initial_posterior=self._continuation_posterior(features_df))
            last_p = probs[-1]
            state_id = int(np.argmax(last_p))
            latest_label = self.state_label_map.get(state_id, "Sideways / Mean-Reverting")
            latest_conf = float(last_p[state_id])
            label_to_key = {
                "Low-Vol Bullish": "low_vol_bullish",
                "High-Vol Bearish": "high_vol_bearish",
                "High-Vol Bullish": "high_vol_bullish",
                "High-Vol Choppy": "high_vol_choppy",
                "Sideways / Mean-Reverting": "sideways",
            }
            probs_dict = {}
            for s_idx, p_val in enumerate(last_p):
                lbl = self.state_label_map.get(s_idx, "Sideways / Mean-Reverting")
                key = label_to_key.get(lbl, "sideways")
                probs_dict[key] = round(probs_dict.get(key, 0.0) + float(p_val), 4)

        trend_col = "ret_21d" if "ret_21d" in features_df.columns else "ret_5d"
        return {
            "state_id": state_id,
            "label": latest_label,
            "confidence": round(latest_conf, 4),
            "probabilities": probs_dict,
            "transition_warning": latest_conf < 0.65,
            "realized_volatility": round(float(features_df["vol_21d"].iloc[-1]), 4),
            "trend_drift": round(float(features_df[trend_col].iloc[-1]), 4),
            "description": REGIME_DESCRIPTIONS.get(latest_label, ""),
        }
