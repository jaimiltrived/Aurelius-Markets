<div align="center">

# Aurelius Markets X

### Institutional Quantitative Research, Multi-Asset Forecasting, Financial Digital Twin & MLOps Platform

[![Aurelius Markets MLOps CI](https://github.com/jaimiltrived/Aurelius-Markets/actions/workflows/mlops-ci.yml/badge.svg)](https://github.com/jaimiltrived/Aurelius-Markets/actions/workflows/mlops-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-d4af37?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.13-c9a24b?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-10b981?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-38bdf8?style=flat-square&logo=react&logoColor=white)
![Verification](https://img.shields.io/badge/Pytest-25%2F25%20Passed-10b981?style=flat-square)
![Migrations](https://img.shields.io/badge/Migrations-0001%E2%80%930008-d4af37?style=flat-square)
![Markets](https://img.shields.io/badge/Markets-India%20NSE%2FBSE%20(%E2%82%B9)%20%7C%20Global%20(%24)-10b981?style=flat-square)

<br />

> *"AI estimates what may happen next. Quantitative calibration proves whether those probabilities hold out-of-sample. FX-aware risk analytics measure downside exposure. Autonomous MLOps & RBAC governance ensure every forecast, backtest, and promotion can be independently audited."*

<br />

[Live Previews](#live-terminal-previews) &nbsp;&bull;&nbsp; [Eight Core Engines](#eight-institutional-engines) &nbsp;&bull;&nbsp; [Empirically Audited Benchmarks](#audited-out-of-sample-benchmarks-milestone-14) &nbsp;&bull;&nbsp; [Architecture](#system-architecture) &nbsp;&bull;&nbsp; [Quick Start](#quick-start) &nbsp;&bull;&nbsp; [API Reference](#api-reference)

</div>

---

## Live Terminal Previews

### 1. Tomorrow Prediction, Quantile Targets & TreeSHAP Diagnostics (`RELIANCE.NS · ₹`)
<img src="docs/images/aurelius-dashboard.png" alt="Aurelius Markets Live Institutional Research Dashboard" width="100%" />

- **Calibrated Signal & Abstention Gate**: Displays calibrated `T+1` probability, ensemble agreement across `XGBoost`, `HistGradientBoosting`, and `PyTorch GRU`, microstructure anomaly z-score, synthetic provenance gating, and automatic `ABSTAIN / LOW EDGE` controls.
- **Actionable Market Geometry**: Quantile `Predicted High / Low / Median` ($L_{t+1} \le C_{t+1} \le H_{t+1}$), `80%` Split-Conformal tail close range, **Floor Pivot**, **Tomorrow Risk/Reward Ratio**, **3-State Causal Gaussian HMM Regime**, and exact **TreeSHAP log-odds** attribution.

<br />

### 2. Multimodal Graph Analysis & Structural Price Study (`Llama Vision + Quantitative Geometry`)
<img src="docs/images/aurelius-graph-analysis.png" alt="Aurelius Markets Live Graph Analysis & Llama Multimodal Study" width="100%" />

- **180-Session Chart & Quantitative Geometry**: Tracks `Close`, `SMA-20`, `SMA-50`, `20D` support/resistance channels, linear price slope, Bollinger bandwidth, and `5d/60d` volume acceleration natively in `₹` or `$`.
- **Multimodal & Offline Fallback Analyst**: Captures the live chart image for local **Ollama (`llama3.2-vision`)** visual reading or transitions seamlessly to deterministic offline quantitative synthesis.

---

## Eight Institutional Engines

| Engine | Backend Module | Capabilities & Quantitative Guarantees |
| :--- | :--- | :--- |
| **01. Equity Ensemble & Regimes** | `models.py`, `calibration.py`, `regimes.py` | Purged walk-forward `XGBoost + HistGB + PyTorch GRU`, expanding causal 3-state Gaussian HMM, nested Platt/Isotonic calibration, quantile `High/Low/Median`, synthetic provenance rejection, and `TreeSHAP`. |
| **02. Universal & Shared Equity** | `asset_adapters.py`, `universal_forecast.py`, `global_equity_engine.py` | **7 asset classes** (Equities, Indices, FX, Commodities, Crypto, Fixed Income, Macro) + **Shared Multi-Stock Pool** (`1D`, `5D`, `1M`, `3M`, `6M`, `1Y`), `GARCH(1,1)` multi-step volatility, conformal intervals, moving-block bootstrap `95%` CIs, two-window replication, causal feature ablation & adaptive regimes. |
| **03. Research Lab** | `research_lab.py` | Reproducible chronological experiments benchmarking candidates against Majority, Previous-Direction, and Logistic baselines with `5 bps` transaction costs and regime splits. |
| **04. FX-Aware Portfolio Risk** | `portfolio_risk.py` | Multi-currency portfolio analytics converting local asset returns into investor base currency (`USD`, `INR`, etc.), auditing Historical & Gaussian `95%`/`99%` tail inequalities ($\text{CVaR} \ge \text{VaR}$) and Euler marginal risk contributions. |
| **05. Financial Digital Twin** | `digital_twin.py` | Correlated `Monte Carlo` path generator (`Student-t` / Normal fat tails) with macro yield/volatility/equity shock injection and historical crisis replays (GFC, COVID-19, tightening cycles). |
| **06. Evidence AI Analyst** | `ai_analyst.py` | Orchestrator that pulls backed forecasts, risk, Digital Twin, and Data Observatory evidence, validates numerical claims against stored source records, separates facts from forecasts/simulations, and persists multi-turn sessions. |
| **07. Data Observatory & PIT** | `data_providers.py`, `data_observatory.py`, `pit_intelligence.py` | Multi-provider ingestion (`Yahoo`, `Stooq CSV`, `Frankfurter ECB FX`, `CoinGecko`, `FRED` with BLS `+13d`/first-Friday lag & `ALFRED` vintage labels), atomic symbol cache locking, plus Point-in-Time Fundamental restatement (`restatement_seq`) & deduplicated News stores. |
| **08. Institutional Backtester & MLOps** | `institutional_backtester.py`, `security.py`, `migrations.py` | Chronological event-driven fill simulator (`decision close → next-session execution`), slippage, bid-ask spread, `ADV` liquidity participation limits, RBAC operator guards (`X-API-Key` + `X-Role`), drift (`PSI`/`KS`), and reversible migrations (`0001–0008`). |

---

## Audited Out-of-Sample Benchmarks (Milestone 14)

Every metric below was measured strictly on untouched chronological holdouts over `23` verified individual equities (`16` NSE India, `1` BSE India, `6` US NASDAQ/NYSE; `19/23` with verified `50y` histories; ETFs, FX pairs, duplicate aliases, and synthetic series excluded).

### Shared Global Equity Engine: Multi-Horizon Holdout Matrix

| Horizon | Untouched Holdout Window | Eff. Indep. Cycles ($N_d / H$) | Ensemble Dir Acc (`95%` MBB CI) | Bal Acc | ROC-AUC | Brier (vs. Prev Baseline) | ECE | Non-Overlapping Eval (`step=H`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1D`** | `2026-08-31` → `2026-12-11` (`n=1,605`) | `75.0` (`blk=5`) | **`55.45%`** `[49.66%, 60.55%]` | `50.68%` | `0.529` | **`0.2462`** (`0.2470`, `BSS +0.0032`) | **`0.0071`** | `75.0` daily cycles |
| **`5D`** | `2026-08-25` → `2026-12-07` (`n=1,605`) | `15.0` (`blk=5`) | `52.90%` `[45.16%, 60.40%]` | `49.59%` | `0.535` | **`0.2464`** (`0.2476`, `BSS +0.0047`) | `0.0296` | `51.36%` (`AUC 0.559`, `15` cycles) |
| **`1M`** | `2026-07-31` → `2026-11-12` (`n=1,628`) | `3.57` (`blk=21`) | `50.98%` `[38.63%, 61.96%]` | `50.40%` | `0.536` | `0.2541` (`0.2499`) | `0.0631` | `42.39%` (`4` cycles) |
| **`3M`** | `2025-09-24` → `2026-09-14` (`n=5,492`) | **`4.00`** (`blk=63`) | **`51.95%`** `[46.08%, 57.61%]` | **`56.56%`** | **`0.577`** | `0.2598` (`0.2432`) | `0.1458` | `43.48%` (`AUC 0.527`, `4` cycles) |

### Key Audited Research Findings & Scientific Honesty
- **Exchange Breakdown (`1D`)**: **NSE India** (`16` stocks): `55.43%` (`AUC 0.555`, `BSS +0.0071`); **US NASDAQ/NYSE** (`6` stocks): `54.40%` (improved from `52.55%`); **BSE India** (`1` stock): `62.32%` (explicitly tagged `LOW_DIVERSITY_SAMPLE` — never extrapolated segment-wide).
- **`3M` Holdout & PyTorch Calibration Fix**: Expanding `3M` holdout from `75` to **`252` dates (`4.0` independent 63-day cycles)** and adding internal chronological Platt calibration inside `_fit_predict_pytorch_nn` eliminated the earlier Window 1 fixed-`0.50` collapse (`26.29% → 49.50%`, `AUC 0.592`), while ensemble `3M` improved from `48.44%` to **`51.95%`** (Bal Acc `56.56%`, `ROC-AUC 0.577`, Brier `-0.0411`).
- **Causal Feature Ablation (`3M`)**: Pure technical OHLCV features scored `43.99%` (`Brier 0.2711`, `AUC 0.473`), whereas adding macro, relative alpha, sector momentum & within-exchange breadth lifted performance to `50.46%` (`+6.47 pp`, `Brier 0.2548`, `-0.0163` reduction, `AUC 0.538`).
- **Selective Edge Calibration**: Validation-selected probability thresholds surface selective high-conviction regimes (`1D ≥ 8%` edge: `63.21%` accuracy at `18.63%` coverage) always alongside full `100%` coverage metrics.
- **Zero Fabrication Guarantee**: Offline historical PIT fundamentals & timestamped news archives show **`0.0%` coverage (`UNAVAILABLE_OFFLINE_NO_FABRICATION`)** until ingested via `/api/v1/universal/data-intelligence/*`, and synthetic fallback prices are permanently barred from training caches and live prediction gates.

---

## What Sets Aurelius Markets X Apart

| Engineering Dimension | Typical ML Prototype | Aurelius Markets X Institutional Platform |
| :--- | :--- | :--- |
| **Temporal Integrity** | Random row splits with look-ahead leaks | **Purged & H-embargoed nested walk-forward CV** + US/India session lag + strictly verified `publication_timestamp_utc <= cutoff` |
| **Statistical CIs** | Naive binomial standard errors | **Calendar-date Moving-Block Bootstrap (`300` replicates)** using shared numerator/denominator block indices + `effective_independent_periods` |
| **Probability & Uncertainty** | Uncalibrated raw softmax logits | **Platt / Isotonic / Prior-Shrinkage selection**, reliability curves, **GARCH(1,1)** vol, `80%` conformal bands, and **Abstention** |
| **Multi-Currency Risk** | Local return aggregation without FX | **Base-currency FX conversion**, audited Historical & Gaussian **VaR/CVaR** ($\text{CVaR} \ge \text{VaR}$), Euler risk & **Crisis Replay** |
| **Backtesting Realism** | Idealistic close-to-close execution | **Decision-then-open execution**, fees, spread, slippage, **ADV market impact**, partial fills & liquidity caps |
| **Governance & Security** | Unprotected scripts & static pickles | **RBAC (`X-API-Key` + `X-Role`)**, reversible DB migrations (`0001–0008`), `GlobalEquityBenchmarkSnapshot` rollback & audit ledger |

---

## System Architecture

```mermaid
flowchart TB
    subgraph DataLayer["1. Data Observatory & Point-in-Time Foundation"]
        P["Yahoo · Stooq · Frankfurter FX · CoinGecko · FRED/BLS Lagged"] --> Q["Raw OHLCV Validator\n& Anti-Synthetic Cache"]
        PIT["PIT Fundamentals (Restatement Seq)\n& SHA-256 News Store"] --> FEAT["Causal Multi-Market, Cross-Sectional,\nBreadth & PIT Feature Factory"]
        Q --> FEAT
    end

    subgraph QuantEngines["2. Forecasting, Risk & Simulation Engines"]
        FEAT --> E1["Single-Asset Ensemble\nXGBoost · HistGB · GRU · HMM · TreeSHAP"]
        FEAT --> E2["Shared Global Pool & 7-Asset Engine\n1D/5D/1M/3M · GARCH(1,1) · Conformal"]
        FEAT --> E3["Portfolio Risk & Digital Twin\nFX VaR/CVaR · Stress · Monte Carlo"]
        FEAT --> E4["Institutional Backtester\nSlippage · ADV Impact · Next-Open Fills"]
    end

    subgraph GovernanceAI["3. Evidence AI Analyst & MLOps Governance"]
        E1 & E2 & E3 & E4 --> AI["Evidence-Grounded AI Analyst\nNumeric Verification + Ollama Vision"]
        E1 & E2 --> GOV["Reversible SQLite Registry (0001–0008)\nPSI/KS Drift · RBAC Gates · Snapshot Rollback"]
    end

    GovernanceAI --> UI["React + TypeScript Institutional Command Center"]
```

---

## Core Research Terminal

| Tab / Terminal | Capabilities |
| :--- | :--- |
| **Tomorrow Prediction & Facts** | Calibrated `T+1` gauge, disagreement monitor, quantile `High / Low / Median`, Floor Pivot, Risk/Reward ratio, Capital & Risk Position Sizer, live Market Pulse strip, Markdown Memo export, TreeSHAP waterfall, reliability diagram, `PSI` telemetry, and `PredictionAudit` ledger. |
| **Universal Multi-Asset & Shared Pool** | Any equity/index/FX/commodity/crypto/bond/macro forecasting with `GARCH(1,1)` & `80%` conformal bands **plus** Shared Global Equity Terminal (`1D–3M`, `95%` MBB CIs, Two-Window Replication, Feature Ablation table, Adaptive 4-State Regimes, Non-Overlapping diagnostics & Per-Symbol PIT Intelligence). |
| **Portfolio Risk & v3 Lab** | Reproducible Research Lab baselines, FX-aware Historical & Parametric `95%`/`99%` VaR/CVaR, Euler marginal risk, rolling benchmark correlation, Knowledge Graph & Head-to-Head Asset Comparator. |
| **Financial Digital Twin** | Multi-path `Monte Carlo` fan charts, macro interest-rate/VIX shocks, and historical crisis replays (GFC 2008, COVID 2020, Inflation Shock). |
| **AI Research Analyst** | Persistent multi-turn research terminal synthesizing stored backend metrics with citation verification and zero ungrounded numbers. |
| **Institutional Backtest Lab** | Event-driven strategy simulator comparing gross vs. net returns after commissions, spread, slippage, `ADV` market impact & rebalancing rules. |
| **Data Observatory & Health** | Multi-provider resilience monitor (`Yahoo`, `Stooq`, `Frankfurter`, `CoinGecko`, `FRED`), macro lag disclosures & atomic cache ingestion. |
| **Top Trending, 50Y & MLOps Studio** | Multi-market momentum/volume screener, `50Y` secular CAGR & book-logic study, Llama Vision graph reader, Champion/Challenger trainer, `PSI`/`KS` drift matrix & RBAC snapshot rollback. |

---

## India (`₹`) & Global (`$`) Market Coverage

- **Smart Autocomplete & India-First Resolution**: Searches company names, sectors, or exchange symbols (`"Reliance"`, `"Nifty IT"`, `"BEL"`, `"HAL"`, `"M&M"`, `"HDFC Bank"`, `"Zomato"`, `"Nvidia"`, `"Bitcoin"`, `"USDINR"`) — prioritizing native `.NS`/`.BO` rupee equities before US ADRs.
- **Verified Equity Universe (`23` pooled equities + live on-demand tickers)**:
  - **NSE India (`16`, `₹`)**: `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`, `SBIN.NS`, `M&M.NS`, `BHARTIARTL.NS`, `ITC.NS`, `LT.NS`, `BEL.NS`, `HAL.NS`, `ETERNAL.NS`, `ADANIENT.NS`, `ADANIPORTS.NS`, `ROSSARI.NS`
  - **BSE India (`1`, `₹`)**: `ROSSARI.BO`
  - **US NASDAQ/NYSE (`6`, `$`)**: `AAPL`, `AMZN`, `META`, `MSFT`, `NVDA`, `TSLA`
  - **Indices, Macro, FX, Commodities & Crypto**: `^NSEI`, `^BSESN`, `^NSEBANK`, `^CNXIT`, `^GSPC`, `^IXIC`, `SPY`, `QQQ`, `USDINR=X`, `EURUSD=X`, `GC=F`, `CL=F`, `BTC-USD`, `ETH-USD`, `^VIX`, `^TNX`, `HYG`, `IEF`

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

> FastAPI runs at `http://127.0.0.1:8000` (OpenAPI docs at `http://127.0.0.1:8000/docs`). Operator mutation routes require `X-API-Key` and `X-Role: admin` (or `operator`).

### 2. Frontend Setup (React + Vite + TypeScript)
```bash
cd frontend
npm install
npm run dev
```
> Terminal opens at `http://localhost:5173`.

### 3. Pre-Train Champions & Optional Local Llama Vision
```bash
# Pre-train US & Indian Champion models into SQLite registry
cd backend
python train_all.py

# Optional local multimodal chart reading via Ollama
ollama pull llama3.2-vision
ollama serve
```

### 4. One-Command Windows Launch & Docker Compose
```powershell
.\start_app.ps1
```
```bash
docker compose up --build
```

---

## API Reference

| Area | Endpoint | Purpose |
| :--- | :--- | :--- |
| **Core** | `GET /health` | Service readiness & status probe |
| **Forecasts** | `GET /api/v1/predictions/{ticker}` &middot; `POST .../retrain` | Calibrated `T+1` forecast, quantile targets, HMM regime, TreeSHAP & cutoff audit |
| **Analytics** | `GET /api/v1/analytics/search`, `compare`, `screener`, `telemetry/{t}`, `backtest/{t}`, `deep-intelligence/{t}` | Search resolution, 180D Base-100 compare, screener, OOF calibration, causal backtest, 50Y + book study |
| **Universal & Global Pool** | `GET /api/v1/universal/adapters`, `forecast/{sym}`, `global-equity/forecast/{sym}`, `global-equity/benchmarks`, `monitoring` | 7-asset multi-horizon forecasts, nested shared pool benchmarks, live vs. holdout drift & RBAC retrain/rollback |
| **PIT Intelligence** | `GET /api/v1/universal/data-intelligence/{sym}` &middot; `POST .../fundamentals`, `news`, `constituents` | Point-in-time quarterly restatement-safe filings, deduplicated news timeline & quality score |
| **v3 Quant, Risk & Twin** | `GET /api/v1/v3/terminal/{t}` &middot; `POST .../risk/portfolio`, `risk/stress-test`, `digital-twin/simulate`, `digital-twin/replay` | FX-aware VaR/CVaR, Euler contributions, custom macro shocks & historical crisis replay |
| **AI Analyst** | `POST /api/v1/analyst/query` &middot; `GET /api/v1/analyst/sessions` | Evidence-grounded multi-turn research terminal sessions with strict numeric verification |
| **Observatory** | `GET /api/v1/observatory/status` &middot; `POST .../ingest/{sym}` | Provider health, Stooq/Frankfurter/CoinGecko/FRED lag & atomic provenance logging |
| **Backtesting** | `POST /api/v1/backtesting/run`, `compare` &middot; `GET .../runs` | Event-driven next-open fill simulator, slippage/ADV costs & run diff comparison |
| **MLOps & Audit** | `GET/POST /api/v1/mlops/*` &middot; `GET/POST /api/v1/audit`, `audit/settle` | Champion/Challenger registry, `PSI`/`KS` drift, RBAC promotion/rollback & outcome settlement |

---

## Automated Verification & CI

Every commit passes automated backend regression tests and frontend type/bundle compilation ([mlops-ci.yml](.github/workflows/mlops-ci.yml)):

```powershell
# Backend full regression suite (25/25 passing)
cd backend
.\.venv\Scripts\python.exe -m pytest -v

# Frontend TypeScript check & production Vite bundle
cd ..\frontend
npm run build
```

Verified coverage in [test_pipeline.py](backend/tests/test_pipeline.py):
- Zero look-ahead invariance & cross-market session alignment
- Pre-repair OHLCV validation & synthetic provenance exclusion
- Chronological calibration evaluation, `CVaR >= VaR` & FX portfolio risk audits
- Resilient provider HTTP retries, macro release lags, reversible migrations (`0001–0008`), concurrent Parquet lock safety & RBAC guards
- Institutional backtest next-open fill causality, Digital Twin crisis replay & evidence-grounded AI Analyst numeric verification
- Moving-block bootstrap shared-index invariance, `3M` expanded holdouts & non-overlapping cycles, PyTorch NN calibration fix, PIT restatement/news causal leakage prevention & causal feature ablation

---

## Repository Structure

```text
├── .github/workflows/mlops-ci.yml   # GitHub Actions CI (pytest + Vite build)
├── docs/images/                     # Live dashboard & graph analysis screenshots
├── backend/
│   ├── app/
│   │   ├── api/v1/endpoints/        # predictions, audit, analytics, mlops, v3, universal, analyst, observatory, backtesting
│   │   ├── core/                    # config, database, migrations (0001-0008), RBAC security
│   │   ├── ml/                      # single/global equity engines, adapters, risk, twin, backtester, observatory, PIT intel
│   │   └── models/                  # SQLAlchemy ORM ledger/registry/PIT models & Pydantic schemas
│   ├── tests/test_pipeline.py       # 25 end-to-end leakage, statistical, MLOps & API tests
│   ├── train_all.py                 # US & Indian Champion batch trainer
│   └── run_backend.py               # FastAPI / Uvicorn launcher
├── frontend/
│   └── src/
│       ├── components/              # Command Center, Universal Predictor, Risk Lab, Digital Twin, Analyst, Observatory, Backtest Lab
│       ├── services/api.ts          # Typed REST API client with RBAC mutation headers
│       ├── types/index.ts           # Strict TypeScript API contracts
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

Aurelius Markets X is an open quantitative financial research and engineering platform. All probability forecasts, conformal price intervals, backtest fills, and Monte Carlo scenario paths are strictly for empirical research and education and do not constitute financial or investment advice.
