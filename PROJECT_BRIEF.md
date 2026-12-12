# QuantPulse AI v2.0 — Executive Project Brief

**Project Title:** AI-Powered Stock Market Intelligence, Probabilistic Prediction & MLOps Platform  
**Scope:** Research-grade quantitative forecasting system for Stocks, ETFs, and Global Market Indices (`SPY`, `QQQ`, `NVDA`, `AAPL`, `TSLA`, `^GSPC`, `^IXIC`, `^NSEI`, `^BSESN`, and custom tickers).

---

## 1. Core Problem & Solution Philosophy
Most retail stock prediction projects predict raw tomorrow closing prices using MSE regression, which suffers from random-walk noise, non-stationarity, and lookahead data leakage.

**QuantPulse AI** replaces point-guessing with **statistically defensible, explainable, and auditable financial intelligence** focused on **Tomorrow (`T+1`)**:
1. **Calibrated Directional Probability**: Outputs $P(R_{t+1} > \tau)$ calibrated via adaptive **Isotonic Regression / Platt Scaling** so predicted confidence matches empirical hit rates.
2. **Abstention on Coin-Flip Days**: Flags low-edge forecasts (`46.5%–53.5%`) as `ABSTAIN / LOW EDGE — NO TRADE`.
3. **Concrete Tomorrow Targets & Causal Reasons**: Forecasts Tomorrow's **Predicted High**, **Predicted Low**, **Expected Median Close**, **14-Day ATR**, and lists plain-English **Bullish Reasons** vs. **Bearish Risks**.

---

## 2. How Every Component Works Together

```
Market Data (5Y + 50Y + Macro: ^VIX, ^TNX, HYG/IEF, SPY)
   │
   ▼
24 Strictly Causal Features (Zero Lookahead Leakage + Winsorization)
   │
   ├──► 3-State Gaussian HMM ──► Regime State (Bullish / Bearish / Sideways)
   │
   ├──► Walk-Forward Ensemble (XGBoost + HistGB + PyTorch Temporal GRU)
   │        └──► Adaptive Calibrator (Isotonic / Platt) ──► Calibrated Prob + T+1 High/Low
   │        └──► TreeSHAP Explainer ──► Top Feature Drivers & Causal Reasons
   │
   ├──► 50-Year Study + Live News & Current Affairs + Finance Book Logic
   │        └──► Llama Multimodal Graph Analyst (Ollama Vision / Quant Fallback)
   │
   └──► MLOps Governance Layer
            ├──► Model Registry (Champion / Challenger / Archived)
            ├──► Drift Monitor (Feature PSI + KS-Test + Rolling Brier)
            └──► Immutable Prediction Audit Trail (T+1 Outcome Settlement)
```

---

## 3. Feature Modules & File Map

| Layer | Purpose | Key Files |
| :--- | :--- | :--- |
| **Data & 50Y History** | Fetches 5Y OHLCV, cross-asset macro (`^VIX`, `^TNX`, `HYG/IEF`, `SPY`), and up to 50Y history with Parquet caching. | [data_pipeline.py](backend/app/ml/data_pipeline.py), [market_intelligence.py](backend/app/ml/market_intelligence.py) |
| **Feature Engineering** | 24 zero-leakage technical, microstructure (`overnight_gap_pct`, `clv_close_loc`, `obv_slope_10d`), and cross-asset alpha features. | [features.py](backend/app/ml/features.py) |
| **ML Ensemble & Regimes** | Purged walk-forward (`embargo_days=5`) **XGBoost + HistGB + PyTorch GRU**, regime-dynamic blending, quantile T+1 High/Low, and **Gaussian HMM**. | [models.py](backend/app/ml/models.py), [gru_model.py](backend/app/ml/gru_model.py), [regimes.py](backend/app/ml/regimes.py) |
| **Calibration & XAI** | Adaptive **Isotonic / Platt** probability calibration, Brier/ECE/AUC scoring, and **TreeSHAP** attribution. | [calibration.py](backend/app/ml/calibration.py), [explainers.py](backend/app/ml/explainers.py) |
| **News, Book Logic & Llama** | Live news/macro RSS sentiment, earnings event-risk guard, 4 trading book frameworks (Murphy, López de Prado, Graham, Behavioral), and **Ollama Llama Vision** chart analysis. | [market_intelligence.py](backend/app/ml/market_intelligence.py), [llama_analyst.py](backend/app/ml/llama_analyst.py) |
| **MLOps & Audit Trail** | SQLite **Prediction Audit Trail** (T+1 settlement), **Model Registry** (Champion/Challenger promotion), **Auto-Optimize**, and **KS/PSI Feature Drift**. | [db_models.py](backend/app/models/db_models.py), [drift.py](backend/app/ml/drift.py), [mlops.py](backend/app/api/v1/endpoints/mlops.py), [audit.py](backend/app/api/v1/endpoints/audit.py) |
| **React Dashboard (4 Tabs)** | 1) Tomorrow Prediction & Facts, 2) 50Y Graph, News & Book Logic, 3) Llama Graph Analyst, 4) MLOps & Drift Studio. | [App.tsx](frontend/src/App.tsx), [TomorrowFactsCard.tsx](frontend/src/components/TomorrowFactsCard.tsx), [DeepIntelligencePanel.tsx](frontend/src/components/DeepIntelligencePanel.tsx), [MarketGraphAndLlama.tsx](frontend/src/components/MarketGraphAndLlama.tsx), [MLOpsStudio.tsx](frontend/src/components/MLOpsStudio.tsx) |
| **Automation & DevOps** | Batch live training (`train_all.py`), 1-click launcher (`start_app.ps1`), Docker Compose + Ollama, and GitHub Actions CI. | [train_all.py](backend/train_all.py), [start_app.ps1](start_app.ps1), [docker-compose.yml](docker-compose.yml), [mlops-ci.yml](.github/workflows/mlops-ci.yml) |

---

## 4. What Each Dashboard Tab Answers

1. **Tomorrow Prediction & Facts**: *"Will it go higher or lower tomorrow, what are the predicted High/Low/Close figures, why (TreeSHAP), and what does the historical audit trail show?"*
2. **50Y Graph, News & Book Logic**: *"How does today fit into the company's 50-year cycle, what do live news & macro yields say, and what is the consensus of classic finance books?"*
3. **Llama Graph Analyst**: *"What does a multimodal LLM see when studying the live price chart together with quantitative telemetry?"*
4. **MLOps & Drift Studio**: *"Which model is Champion, how do Challengers compare on Brier Score, and has feature distribution drifted (PSI / KS-test)?"*
