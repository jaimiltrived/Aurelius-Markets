<div align="center">

# Aurelius Markets

### Institutional Research, Quantitative Forecasting & MLOps Intelligence Terminal

[![Aurelius Markets MLOps CI](https://github.com/jaimiltrived/Aurelius-Markets/actions/workflows/mlops-ci.yml/badge.svg)](https://github.com/jaimiltrived/Aurelius-Markets/actions/workflows/mlops-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-d4af37?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.13-c9a24b?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-10b981?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-38bdf8?style=flat-square&logo=react&logoColor=white)
![ML Stack](https://img.shields.io/badge/ML-XGBoost%20%7C%20HistGB%20%7C%20PyTorch%20GRU-d4af37?style=flat-square)
![Explainability](https://img.shields.io/badge/XAI-TreeSHAP%20%7C%20Gaussian%20HMM-8b5cf6?style=flat-square)

*Probabilistic Next-Day Equity & Index Forecasting · Conformal Risk · India (`₹`) & Global (`$`) Coverage · Multimodal Llama Vision · Champion/Challenger MLOps*

<br />

<img src="docs/images/aurelius-dashboard.png" alt="Aurelius Markets Live Institutional Research Dashboard" width="100%" />

<sub>*Live screenshot of the Aurelius Markets Institutional v3.0 dashboard analyzing RELIANCE.NS (₹).*</sub>

<br /><br />

<img src="docs/images/aurelius-graph-analysis.png" alt="Aurelius Markets Live Graph Analysis & Llama Multimodal Study" width="100%" />

<sub>*Live screenshot of the Graph Analysis & Llama Multimodal Signal Study (180-session SMA-20/SMA-50 chart + structural geometry).*</sub>

</div>

---

## Overview

**Aurelius Markets** is a full-stack quantitative financial research and MLOps platform built to answer not just *"Will an asset move up or down tomorrow?"*, but **"Why does the model expect this move, how calibrated is the probability, what is the downside risk, and can every prediction be reproduced and audited?"**

It combines a **purged walk-forward hybrid ensemble** (`XGBoost` + `HistGradientBoosting` + `PyTorch Temporal GRU`), **variance-preserving logit Platt / Isotonic calibration**, **3-state causal Gaussian HMM regime detection**, **TreeSHAP feature attributions**, **v3.0 Quantitative & Conformal Risk analytics**, **50-year secular studies**, **Ollama Llama Vision chart reasoning**, and a full **Champion/Challenger model registry**.

---

## System Architecture

```mermaid
flowchart LR
    A["Point-in-Time Market & Macro Data\n(NSE/BSE ₹ · US $ · VIX · 10Y · HYG/IEF)"] --> B["24 Causal Features &\nCross-Market Session Alignment"]
    B --> C["Purged Walk-Forward Ensemble\n(XGBoost + HistGB + PyTorch GRU)"]
    B --> D["3-State Causal Gaussian HMM\n(Regime Probabilities)"]
    C --> E["Variance-Preserving Calibrator\n& Quantile High/Low Targets"]
    D --> E
    E --> F["TreeSHAP Explainability &\nSplit-Conformal Uncertainty"]
    E --> G["v3.0 Quant, Risk & Strategy Lab\n(VaR · ES · Stress Tests · Monte Carlo)"]
    F --> H["Ollama Llama Vision Analyst\n(Chart Geometry + Evidence Synthesis)"]
    E --> I["Immutable Audit & MLOps Studio\n(Champion Registry · PSI/KS Drift · Settle)"]
```

---

## Key Capabilities

| Module | What It Delivers |
| :--- | :--- |
| **Smart Global & India Search** | Live autocomplete & direct API resolution (`normalize_ticker_input`) across Indian NSE/BSE (`₹`) stocks & indices (`RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `BEL.NS`, `HAL.NS`, `^NSEI`, `^BSESN`, `^NSEBANK`, `^CNXIT`) and US/Global (`$`) tickers (`SPY`, `QQQ`, `NVDA`, `AAPL`, `TSLA`, `^GSPC`, `^IXIC`, and arbitrary listings). |
| **Tomorrow Prediction & Facts** | Calibrated `T+1` directional probability with abstention gating, structural quantile High / Low / Median targets ($L_{t+1} \le C_{t+1} \le H_{t+1}$), Floor Pivot, Tomorrow Risk/Reward ratio, causal TreeSHAP log-odds reasons, and smoothed walk-forward backtest net of `5 bps` costs. |
| **v3.0 Quant & Risk Lab** | Chronological Meta-Learner comparison, Split-Conformal prediction intervals, rolling correlations, EWMA volatility, Historical VaR & Expected Shortfall (`95%` / `99%`), interactive macro shock simulator, `500`-path Monte Carlo robustness lab, and dynamic Financial Knowledge Graph. |
| **Top Trending & Volume Pulse** | Multi-market screener ranking US (`$`) and Indian (`₹`) equities and global indices by momentum, unusual `20D` volume spike ratios, RSI-14, gainers, and losers. |
| **50Y Graph, News & Book Logic** | Long-horizon CAGR, ATH drawdown, and 200D SMA secular analysis paired with live news/current affairs sentiment and quantitative checks against classic technical & risk rules. |
| **Llama Graph Analyst** | Extracts price-channel & MA stack geometry and captures chart PNGs for multimodal local Ollama (`llama3.2-vision`) interpretation, with a deterministic quantitative fallback when offline. |
| **MLOps & Drift Studio** | **Indian (`₹`) & Global (`$`) Champion Models Hub**, `Champion / Challenger / Archived` lineage with SHA-256 dataset & config hashes, one-click `Auto-Optimize` Brier search, `PSI` / `KS` drift monitoring, controlled rollback, and batch `Settle All Outcomes`. |

---

## India (`₹`) & Global (`$`) Market Intelligence

- **Native Currency & Locale Formatting**: Automatically detects Indian NSE/BSE equities and indices (`.NS`, `.BO`, `^NSE*`, `^BSE*`, `^CNX*`, `^INDIAVIX`) in `INR (₹)` with `en-IN` grouping and US/global assets in `USD ($)` with `en-US` formatting.
- **India-First Symbol Resolution**: Prioritizes primary NSE/BSE rupee listings over NYSE ADR duplicates (`INFY.NS` over `INFY`, `DRREDDY.NS` over `RDY`, `BEL.NS` over futures) when searching company names.
- **Pre-Trained Champion Universe (`train_all.py`)**: Includes `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`, `SBIN.NS`, `M&M.NS`, `BHARTIARTL.NS`, `ITC.NS`, `LT.NS`, `BEL.NS`, `HAL.NS`, `ETERNAL.NS`, `^NSEI`, `^BSESN`, `^NSEBANK`, `^CNXIT`, plus `SPY`, `QQQ`, `NVDA`, `AAPL`, `TSLA`, `^GSPC`, and `^IXIC`.

---

## Quick Start

### Prerequisites
- **Python 3.13** (with virtual environment recommended)
- **Node.js 20+** and **npm**
- *(Optional)* **Ollama** with `llama3.2-vision` for multimodal chart analysis

### 1. Backend Setup
```bash
cd backend
python -m venv .venv
```
**Activate & install dependencies:**
```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_backend.py
```
```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
python run_backend.py
```
> Backend API serves at `http://127.0.0.1:8000` (Swagger docs at `http://127.0.0.1:8000/docs`).

### 2. *(Optional)* Pre-Train the Indian & US Champion Models
```bash
cd backend
python train_all.py
# Or target specific tickers:
python train_all.py RELIANCE.NS INFY.NS ^NSEI NVDA SPY
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
> Dashboard opens at `http://localhost:5173`.

### 4. *(Optional)* Enable Local Llama Vision
```bash
ollama pull llama3.2-vision
ollama serve
```

### 5. One-Command Windows Launch & Docker Compose
```powershell
# Windows (starts backend + Vite dev server)
.\start_app.ps1
```
```bash
# Full stack via Docker Compose (Backend + Frontend + Ollama)
docker compose up --build
```

---

## Core API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/predictions/{ticker}` | Live `T+1` calibrated prediction, High/Low targets, Pivot, Risk/Reward, HMM regime & TreeSHAP drivers |
| `POST` | `/api/v1/predictions/{ticker}/retrain` | Force fresh walk-forward retrain & record experiment run |
| `GET` | `/api/v1/analytics/search?q={query}` | Global & Indian equity/index autocomplete & ticker resolution |
| `GET` | `/api/v1/analytics/screener` | Multi-market Top Trending, Unusual Volume, Gainers/Losers & Indices Pulse |
| `GET` | `/api/v1/analytics/telemetry/{ticker}` | OOF Brier, ECE/MCE, ROC-AUC, quantile reliability curve & rolling Brier telemetry |
| `GET` | `/api/v1/analytics/backtest/{ticker}` | Cost-aware (`5 bps`) causal walk-forward strategy equity curve vs. Buy & Hold |
| `GET` | `/api/v1/analytics/deep-intelligence/{ticker}` | 50Y secular study, news/current affairs sentiment & book-logic synthesis |
| `GET` | `/api/v1/v3/terminal/{ticker}` | Conformal uncertainty, quant correlations, VaR/ES, Monte Carlo & Knowledge Graph |
| `POST` | `/api/v1/v3/risk/stress-test` | Custom index, VIX & 10Y Treasury rate shock stress simulation |
| `GET` | `/api/v1/mlops/models/overview?exchange=INDIA\|US\|ALL` | Registered Champion models hub with live predictions & `₹`/`$` currency metadata |
| `POST` | `/api/v1/mlops/train-challenger/{ticker}` | Train & evaluate custom Challenger configuration |
| `POST` | `/api/v1/mlops/auto-optimize/{ticker}` | Run multi-candidate walk-forward Brier optimization |
| `POST` | `/api/v1/mlops/promote/{version_id}` / `rollback/{ticker}` | Governed Champion promotion & safe rollback |
| `GET` | `/api/v1/mlops/drift/{ticker}` | Per-feature PSI & KS (`ks_2samp`) distribution drift matrix |
| `POST` | `/api/v1/mlops/llama/analyze-graph` | Multimodal Llama Vision / quantitative graph commentary |
| `GET` / `POST` | `/api/v1/audit` · `/api/v1/audit/settle` | Immutable prediction audit ledger & T+1 outcome settlement |

---

## Verification & Quality Gates

The test suite verifies strict point-in-time future-perturbation invariance, OHLCV structural checks, causal HMM state filtering, feature drift statistics, FastAPI & MLOps contracts, short-history asset training, and calibration dispersion:

```bash
# Backend unit & integration tests (pytest)
cd backend
python -m pytest -v

# Frontend TypeScript & production build
cd ../frontend
npm run build
```

---

## Repository Structure

```text
├── .github/workflows/mlops-ci.yml   # GitHub Actions CI (pytest + Vite build)
├── docs/images/                     # Terminal showcase visual assets
├── backend/
│   ├── app/
│   │   ├── api/v1/endpoints/        # Predictions, Audit, Analytics/Search, v3 Research, MLOps
│   │   ├── core/                    # Config & SQLAlchemy database engine
│   │   ├── ml/                      # Data pipeline, features, XGB/HGB/GRU, calibration, HMM, SHAP, risk
│   │   └── models/                  # ORM audit/registry models & Pydantic contracts
│   ├── tests/test_pipeline.py       # Automated leakage, search, calibration & API test suite
│   ├── train_all.py                 # Champion batch training script
│   └── run_backend.py               # FastAPI / Uvicorn launcher
├── frontend/
│   └── src/
│       ├── components/              # Institutional terminal panels & interactive charts
│       ├── services/api.ts          # Typed REST client
│       └── utils/currency.ts        # Native INR (₹) / USD ($) currency & locale formatter
├── docker-compose.yml               # Multi-container deployment with Ollama
├── LICENSE                          # MIT License (Copyright © 2026 jaimiltrived)
├── NOTICE                           # Third-party attributions & market data notice
└── start_app.ps1                    # Local Windows dev launcher
```

---

## License & Copyright

Copyright &copy; 2026 **jaimiltrived**.

This project is released under the **MIT License** — see the [LICENSE](LICENSE) file for full license terms and [NOTICE](NOTICE) for third-party open-source attributions.

---

## Research Disclaimer

Aurelius Markets is an educational and quantitative financial research platform. All forecasts, probability estimates, conformal ranges, and simulated backtests are for research purposes only and do not constitute investment advice.
