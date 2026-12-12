# QuantPulse AI v2.0 — Technical Audit & Remediation Report

This report documents the code-level engineering, quantitative ML, and MLOps audit conducted against the 10-domain Technical Audit Plan, including **P0/P1 defects discovered and remediated** in place, automated regression tests verified, and remaining P2/P3 production roadmap items.

---

## 1. Critical Findings Remediated (P0 & P1)

| Severity | Domain | Finding Before Audit | Remediation Implemented | File(s) |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | Cross-Market & Point-in-Time | `features.py` used `.bfill()` on `SPY`, `^VIX`, `^TNX`, `HYG`, `IEF`, and merged US closes onto same-day non-US exchanges (`^NSEI`, `^BSESN`) even though NYSE closes hours after NSE. | Removed all `.bfill()`; implemented `_align_causal_cross_asset` with `.shift(1)` for non-US exchanges (`INDIA`, `ASIA`, `EUROPE`) and causal `.reindex(..., method="ffill", limit=5)`. | [features.py](backend/app/ml/features.py), [data_pipeline.py](backend/app/ml/data_pipeline.py) |
| **P0** | Data Integrity | No explicit structural OHLCV validation or `data_source` freshness contract surfaced to inference/UI. | Added `MarketSnapshot` contract + `validate_ohlcv_integrity()` checking duplicates, monotonic dates, `High >= Low`, `Low <= Close <= High`, and `Volume >= 0`. Exposed `data_source` & `exchange` in API & UI. | [data_pipeline.py](backend/app/ml/data_pipeline.py), [PredictionGauge.tsx](frontend/src/components/PredictionGauge.tsx) |
| **P0** | Inference Parity & Latency | `generate_live_prediction` re-fitted 5 `GradientBoostingRegressor` models on every HTTP request and did not apply training winsorization bounds (`low_q`, `high_q`). | Moved `q_reg_p10/p50/p90`, `high_reg`, `low_reg`, `low_q`, and `high_q` into `TrainedModelBundle` so live inference is pure, deterministic, and applies exact training clip bounds. | [models.py](backend/app/ml/models.py) |
| **P0** | Target Consistency | Separate High/Low/Close predictions could theoretically violate $L_{t+1} \le C_{t+1} \le H_{t+1}$. | Enforced `pred_low_r <= p50_r <= pred_high_r` and `p10_r <= p50_r <= p90_r` and added automated assertions in `pytest`. | [models.py](backend/app/ml/models.py), [test_pipeline.py](backend/tests/test_pipeline.py) |
| **P1** | HMM Regimes | `hmm.predict_proba()` used Forward-Backward smoothing, allowing future emissions $> t$ to influence state probabilities at $t$. | Implemented purely causal forward filter `_forward_filter_probs(scaled)` computing $P(S_t \mid x_{1:t})$, plus `transition_warning` and per-regime probability dictionary. | [regimes.py](backend/app/ml/regimes.py) |
| **P1** | Explainability (TreeSHAP) | No automated additivity check verifying $f(x) \approx E[f(X)] + \sum \text{SHAP}_i$. | Added raw log-odds margin reconstruction verification (`shap_reconstruction_error`) in `explain_prediction_shap` and asserted `< 1e-2` in tests. | [explainers.py](backend/app/ml/explainers.py) |
| **P1** | Model Validation Baselines | Ensemble metrics lacked simple baseline comparisons (`Majority Class`, `1D Momentum`, `Logistic Regression`). | Added OOF walk-forward evaluation of all 3 simple baselines inside `TrainedModelBundle.baseline_benchmarks` and surfaced them in Telemetry API & UI. | [models.py](backend/app/ml/models.py), [CalibrationAndDrift.tsx](frontend/src/components/CalibrationAndDrift.tsx) |
| **P1** | Calibration & Abstention | Calibration lacked Maximum Calibration Error (MCE) and abstention did not check data validity, calibration state, or sub-model disagreement. | Added `compute_ece_and_mce` and `decide_signal(...)` gating on `data_valid`, `calibrated`, `model_disagreement`, and edge threshold. | [calibration.py](backend/app/ml/calibration.py), [models.py](backend/app/ml/models.py) |
| **P2** | MLOps Governance | Missing dedicated Champion rollback endpoint and baseline-beating promotion guard. | Added `POST /api/v1/mlops/rollback/{ticker}`, Rollback UI button, and baseline-beating promotion check in `auto-optimize`. | [mlops.py](backend/app/api/v1/endpoints/mlops.py), [MLOpsStudio.tsx](frontend/src/components/MLOpsStudio.tsx) |

---

## 2. Automated Verification Evidence
- **`pytest -v`** ([test_pipeline.py](backend/tests/test_pipeline.py)): **5/5 passed**
  1. `test_zero_lookahead_and_cross_market_leakage`
  2. `test_ohlcv_data_integrity_and_feature_quality_gate`
  3. `test_causal_hmm_no_future_leakage`
  4. `test_feature_drift_detector`
  5. `test_fastapi_and_mlops_endpoints`
- **Frontend Build** (`tsc && vite build`): **0 errors**.

---

## 3. Remaining Production Hardening Items (Honest Scope)
- **Authentication & Rate Limiting**: API currently runs without JWT/RBAC or per-IP rate limiting (recommended before public internet deployment).
- **Database Migrations**: Uses SQLAlchemy `create_all`; adding Alembic migrations is recommended for production schema evolution.
- **Historical News Archive**: Live news RSS reflects current headlines only; historical backtesting intentionally does **not** inject modern news into past folds.
- **Delisted Equities**: Universe uses currently listed symbols via Yahoo Finance; survivorship-bias-free historical constituent data requires a licensed institutional feed.
