<div align="center">

# Aurelius Markets

### Institutional Equity Research, Probabilistic Forecasting & Autonomous MLOps Terminal

[![Aurelius Markets MLOps CI](https://github.com/jaimiltrived/Aurelius-Markets/actions/workflows/mlops-ci.yml/badge.svg)](https://github.com/jaimiltrived/Aurelius-Markets/actions/workflows/mlops-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-d4af37?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.13-c9a24b?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-10b981?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-38bdf8?style=flat-square&logo=react&logoColor=white)
![ML Stack](https://img.shields.io/badge/ML-XGBoost%20%7C%20HistGB%20%7C%20PyTorch%20GRU-d4af37?style=flat-square)
![Markets](https://img.shields.io/badge/Markets-India%20NSE%2FBSE%20(%E2%82%B9)%20%7C%20US%20(%24)-10b981?style=flat-square)

<br />

> *"AI estimates what may move tomorrow. Quantitative calibration verifies whether the probability means something empirically. Conformal risk measures downside exposure. Autonomous MLOps proves whether the model can still be trusted."*

<br />

[Live Previews](#live-terminal-previews) &nbsp;&bull;&nbsp; [Why Aurelius](#what-sets-aurelius-markets-apart) &nbsp;&bull;&nbsp; [Architecture](#system-architecture) &nbsp;&bull;&nbsp; [Capabilities](#core-research-terminal) &nbsp;&bull;&nbsp; [Quick Start](#quick-start) &nbsp;&bull;&nbsp; [API Reference](#api-reference)

</div>

---

## Live Terminal Previews

### 1. Tomorrow Prediction, Quantile Targets & TreeSHAP Diagnostics (`RELIANCE.NS · ₹`)
<img src="docs/images/aurelius-dashboard.png" alt="Aurelius Markets Live Institutional Research Dashboard" width="100%" />

- **Calibrated Signal & Abstention Gate**: Displays calibrated `T+1` probability, raw ensemble output (`XGBoost`, `HistGB`, `PyTorch GRU`), anomaly z-score, and automatic `ABSTAIN / LOW EDGE` gating when conviction or model agreement is weak.
- **Actionable Market Figures**: Quantile `Tomorrow Predicted High / Low / Median` ($L_{t+1} \le C_{t+1} \le H_{t+1}$), `80%` P10–P90 tail close range, **Floor Pivot**, **Tomorrow Risk / Reward Ratio**, **3-State Gaussian HMM Regime**, and human-readable **TreeSHAP log-odds** drivers.

<br />

### 2. Multimodal Graph Analysis & Structural Price Study (`Llama Vision + Quantitative Geometry`)
<img src="docs/images/aurelius-graph-analysis.png" alt="Aurelius Markets Live Graph Analysis & Llama Multimodal Study" width="100%" />

- **180-Session Technical Chart & Geometry**: Tracks `Close`, `SMA-20`, `SMA-50`, 20-day Support & Resistance channels, slope per day, Bollinger bandwidth, and `5d/60d` volume ratios in native `₹` or `$`.
- **Multimodal & Offline Fallback Analyst**: Captures the live chart SVG/PNG for local **Ollama (`llama3.2-vision`)** interpretation or switches automatically to deterministic quantitative synthesis when offline.

---

## What Sets Aurelius Markets Apart

| Engineering Dimension | Typical Retail ML Demo | Aurelius Markets Institutional Terminal |
| :--- | :--- | :--- |
| **Temporal Integrity** | Random row splits with lookahead leakage | **Purged & embargoed walk-forward CV** (`embargo_days=5`) + cross-market US/India session lag alignment |
| **Probability Trust** | Uncalibrated raw softmax scores | **Logit Platt & Isotonic calibration**, equal-frequency quantile reliability curves, ECE/MCE & **Abstention engine** |
| **Price Projections** | Point regression ignoring high/low bounds | **Quantile targets** (`P10`, `P50`, `P90`, `High`, `Low`) enforcing $L_{t+1} \le C_{t+1} \le H_{t+1}$ + Split-Conformal bands |
| **India & Global Support** | Single `$` currency or failed `.NS` searches | **India-first NSE/BSE resolution** (`RELIANCE.NS`, `TCS.NS`, `BEL.NS`, `^NSEI`, `^CNXIT` in `₹`) + global Yahoo search (`$`) |
| **Explainability** | Opaque black-box verdict | **Exact TreeSHAP** (`f(x) ≈ E[f(X)] + Σ SHAP`) + 50Y secular context + News sentiment + Finance book logic |
| **Production MLOps** | Static `.pkl` files with no audit | **Champion / Challenger / Archived registry**, SHA-256 lineage, `PSI` / `KS` drift monitoring & T+1 outcome settlement |

---

## System Architecture

```mermaid
flowchart LR
    A["Point-in-Time Market & Macro Data\n(NSE/BSE ₹ · US $ · SPY · ^VIX · ^TNX · HYG/IEF)"] --> B["24 Causal Features &\nCross-Market Session Alignment"]
    B --> C["Purged Walk-Forward Ensemble\n(XGBoost + HistGB + PyTorch GRU)"]
    B --> D["3-State Causal Gaussian HMM\n(Filtered Regime Posteriors)"]
    C --> E["Variance-Preserving Calibrator\n& Quantile High/Low Targets"]
    D --> E
    E --> F["TreeSHAP Attribution &\nSplit-Conformal Uncertainty"]
    E --> G["v3.0 Quant, Risk & Strategy Lab\n(VaR · ES · Stress Tests · Monte Carlo)"]
    F --> H["Ollama Llama Vision Analyst\n(Chart PNG + Evidence Synthesis)"]
    E --> I["Immutable Audit & MLOps Studio\n(Champion Registry · PSI/KS Drift · Settle)"]
```

---

## Core Research Terminal

| Tab | Capabilities |
| :--- | :--- |
| **Tomorrow Prediction & Facts** | Calibrated directional gauge, component disagreement monitor, quantile `High / Low / Median`, Floor Pivot, Risk/Reward ratio, **interactive Capital & Risk Position Sizer**, live **Market Pulse ticker strip**, one-click **Markdown Research Memo export**, TreeSHAP waterfall, equal-frequency reliability diagram, `PSI` telemetry, smoothed causal `5 bps` walk-forward backtest, and `PredictionAudit` ledger. |
| **v3.0 Quant & Risk Lab** | Chronological Meta-Learner reliability card, `80%` Split-Conformal bands, rolling benchmark correlation, factor exposures, EWMA volatility, Historical VaR & Expected Shortfall (`95%` / `99%`), interactive macro shock simulator, `500`-path Monte Carlo lab, **Head-to-Head Asset & Benchmark Comparator (`Base-100`)**, and Knowledge Graph. |
| **Top Trending & Volume** | Multi-market screener scanning US (`$`) and Indian (`₹`) equities and global indices across momentum score, unusual `20D` volume spike ratios, `RSI-14`, gainers, and losers. |
| **50Y Graph, News & Book Logic** | Multi-decade secular price study (CAGR, ATH drawdown, 200D SMA), live news & macro headline sentiment, and rules-based synthesis inspired by classic technical & risk frameworks. |
| **Llama Graph Analyst** | Live 180-session chart PNG capture + quantitative geometry fed to local Ollama (`llama3.2-vision`), backed by deterministic structured commentary offline. |
| **MLOps & Drift Studio** | **Indian (`₹`) & Global (`$`) Champion Models Hub**, custom Challenger hyperparameter trainer, one-click `Auto-Optimize` Brier search, `PSI` + Kolmogorov-Smirnov (`ks_2samp`) drift matrix, governed promotion/rollback, and global `Settle All Outcomes`. |

---

## India (`₹`) & Global (`$`) Market Coverage

- **Smart Autocomplete & Direct API Resolution**: Type company names, indices, or exchange tickers (`"Reliance"`, `"Nifty IT"`, `"BEL"`, `"HAL"`, `"Dr Reddy"`, `"HDFC Bank"`, `"Zomato"`, `"Nvidia"`, `"PLTR"`) in the header search bar or hit REST endpoints directly (`/api/v1/predictions/reliance`) — `normalize_ticker_input` resolves bare aliases and prioritizes primary `.NS` / `.BO` rupee listings ahead of NYSE ADRs.
- **Short-History Asset Support**: Adaptive walk-forward splits cleanly train and calibrate newer listings down to `60` daily bars without failing out-of-fold validation.
- **Pre-Trained Champion Universe (`train_all.py`)**:
  - **India (`₹`)**: `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`, `SBIN.NS`, `M&M.NS`, `BHARTIARTL.NS`, `ITC.NS`, `LT.NS`, `BEL.NS`, `HAL.NS`, `ETERNAL.NS`, `^NSEI`, `^BSESN`, `^NSEBANK`, `^CNXIT`
  - **US & Global (`$`)**: `SPY`, `QQQ`, `NVDA`, `AAPL`, `TSLA`, `^GSPC`, `^IXIC` *(plus any Yahoo Finance ticker on demand)*

<details>
<summary><strong>Inspect the 24 Strictly Causal Features & Target Invariants</strong></summary>

- **Price Returns & Volatility (`8`)**: `ret_1d`, `ret_5d`, `ret_10d`, `ret_21d`, `vol_5d`, `vol_21d`, `vol_ratio`, `parkinson_vol_10d`
- **Momentum & Mean Reversion (`5`)**: `rsi_14`, `macd_hist`, `bb_zscore_20`, `dist_sma_20`, `dist_sma_50`
- **Volume & Microstructure (`5`)**: `volume_zscore_20`, `intraday_range_pct`, `overnight_gap_pct`, `clv_close_loc`, `obv_slope_10d`
- **Cross-Asset & Macro Alignment (`6`)**: `rel_ret_5d_vs_spy`, `rel_ret_21d_vs_spy`, `vix_level`, `vix_change_5d`, `tnx_change_5d`, `credit_ratio_5d` *(aligned with exchange-aware session lag so US close at `t` never leaks into same-day NSE close)*
- **Structural Target Invariant**: Every live High/Low/Median projection enforces $L_{t+1} \le C_{t+1} \le H_{t+1}$ and volatility-normalized transaction hurdle (`max(5 bps, 0.10 * daily_vol)`).

</details>

---

## Quick Start

### 1. Backend Setup (FastAPI + ML Pipeline)
```bash
cd backend
python -m venv .venv
```

<details open>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_backend.py
```

</details>

<details>
<summary><strong>macOS / Linux</strong></summary>

```bash
source .venv/bin/activate
pip install -r requirements.txt
python run_backend.py
```

</details>

> FastAPI serves at `http://127.0.0.1:8000` (interactive OpenAPI docs at `http://127.0.0.1:8000/docs`).

### 2. Frontend Setup (React + Vite + TypeScript)
```bash
cd frontend
npm install
npm run dev
```
> Terminal opens at `http://localhost:5173`.

### 3. Pre-Train Champions & Optional Local Llama Vision
```bash
# Optional: pre-train all 24 US & Indian Champion models into SQLite registry
cd backend
python train_all.py

# Optional: enable local multimodal chart vision via Ollama
ollama pull llama3.2-vision
ollama serve
```

### 4. One-Command Windows Launch & Docker Compose
```powershell
# Launch backend + Vite dev server on Windows
.\start_app.ps1
```
```bash
# Or start full stack + Ollama container via Docker Compose
docker compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service readiness & configuration probe |
| `GET` | `/api/v1/predictions/{ticker}` | Live `T+1` calibrated forecast, High/Low targets, Pivot, Risk/Reward, HMM regime & TreeSHAP drivers |
| `POST` | `/api/v1/predictions/{ticker}/retrain` | Force fresh walk-forward retrain & persist experiment run |
| `GET` | `/api/v1/analytics/search?q={query}&limit=8` | Global & Indian equity/index autocomplete and ticker resolution |
| `GET` | `/api/v1/analytics/compare?ticker_a=...&ticker_b=...` | Head-to-head 180D Base-100 relative performance, correlation, beta & volatility spread |
| `GET` | `/api/v1/analytics/screener` | Multi-market Top Trending, Unusual Volume, Gainers/Losers & Indices Pulse |
| `GET` | `/api/v1/analytics/telemetry/{ticker}` | OOF Brier, ECE/MCE, ROC-AUC, quantile reliability curve & rolling Brier telemetry |
| `GET` | `/api/v1/analytics/backtest/{ticker}` | Net-of-cost (`5 bps`) causal regime-overlay walk-forward backtest vs. Buy & Hold |
| `GET` | `/api/v1/analytics/deep-intelligence/{ticker}` | 50-year secular study, news sentiment & finance book-logic synthesis |
| `GET` | `/api/v1/v3/terminal/{ticker}` | Conformal intervals, quant correlations, VaR/ES, Monte Carlo lab & Knowledge Graph |
| `POST` | `/api/v1/v3/risk/stress-test` | Custom index, VIX & 10Y Treasury yield shock scenario test |
| `GET` | `/api/v1/mlops/models/overview?exchange=INDIA\|US\|ALL` | Registered Champion models hub with live predictions & `₹`/`$` currency metadata |
| `POST` | `/api/v1/mlops/train-challenger/{ticker}` | Train & benchmark custom Challenger ensemble configuration |
| `POST` | `/api/v1/mlops/auto-optimize/{ticker}` | Multi-candidate walk-forward Brier hyperparameter search |
| `POST` | `/api/v1/mlops/promote/{version_id}` / `rollback/{ticker}` | Governed Champion promotion & rollback preserving audit lineage |
| `GET` | `/api/v1/mlops/drift/{ticker}` | Per-feature `PSI` and Kolmogorov-Smirnov (`ks_2samp`) distribution drift matrix |
| `POST` | `/api/v1/mlops/llama/analyze-graph` | Multimodal Llama Vision or quantitative graph synthesis |
| `GET` / `POST` | `/api/v1/audit` &middot; `/api/v1/audit/settle` | Immutable `PredictionAudit` ledger & single/global `T+1` outcome settlement |

---

## Automated Verification & CI

Every push and pull request runs automated checks via [mlops-ci.yml](.github/workflows/mlops-ci.yml) verifying zero lookahead invariance, OHLCV structural gates, causal HMM filtering, drift detection, India-first search, calibration dispersion, active backtesting, and production frontend compilation:

```bash
# Backend regression suite (pytest)
cd backend
python -m pytest -v

# Frontend TypeScript check & Vite bundle
cd ../frontend
npm run build
```

---

## Repository Structure

```text
├── .github/workflows/mlops-ci.yml   # GitHub Actions CI (pytest + Vite build)
├── docs/images/                     # Real live dashboard & graph analysis screenshots
├── backend/
│   ├── app/
│   │   ├── api/v1/endpoints/        # Predictions, Audit, Analytics/Search, v3 Research, MLOps
│   │   ├── core/                    # Settings & SQLAlchemy setup
│   │   ├── ml/                      # Data pipeline, 24 features, XGB/HGB/GRU, calibration, HMM, SHAP, risk
│   │   └── models/                  # ORM audit/registry models & Pydantic contracts
│   ├── tests/test_pipeline.py       # Leakage, search, calibration, backtest & API tests
│   ├── train_all.py                 # US & Indian Champion batch trainer
│   └── run_backend.py               # FastAPI / Uvicorn launcher
├── frontend/
│   └── src/
│       ├── components/              # Classic institutional panels & Recharts visualizations
│       ├── services/api.ts          # Typed REST API client
│       └── utils/currency.ts        # Native INR (₹) / USD ($) currency & locale formatter
├── docker-compose.yml               # Multi-container stack with Ollama
├── LICENSE                          # MIT License (Copyright © 2026 jaimiltrived)
├── NOTICE                           # Third-party attributions & market data notice
└── start_app.ps1                    # Local Windows dev launcher
```

---

## License & Copyright

Copyright &copy; 2026 **jaimiltrived**.

Released under the **MIT License** — see [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for third-party open-source attributions.

## Research Disclaimer

Aurelius Markets is an educational and quantitative financial research platform. All probability estimates, price intervals, and simulated walk-forward backtests are strictly for quantitative research purposes and do not constitute financial or investment advice.
