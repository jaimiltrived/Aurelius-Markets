import logging
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pandas as pd

from app.core.config import settings
from app.ml.data_pipeline import infer_currency
from app.ml.explainers import format_feature_value

logger = logging.getLogger(__name__)


def extract_chart_geometry(
    df: pd.DataFrame,
    feats_df: pd.DataFrame,
    regimes: pd.Series,
) -> Dict[str, Any]:
    """
    Extract quantitative chart geometry, structural support/resistance,
    MA alignment, candlestick pressure, and regime transitions from OHLCV + features.
    """
    recent_60 = df.tail(60)
    recent_20 = df.tail(20)
    recent_5 = df.tail(5)

    last_close = float(df["Close"].iloc[-1])
    sma_20 = float(df["Close"].rolling(20).mean().iloc[-1])
    sma_50 = float(df["Close"].rolling(50).mean().iloc[-1])
    sma_200 = float(df["Close"].rolling(min(200, len(df))).mean().iloc[-1])

    support_20d = float(recent_20["Low"].min())
    resistance_20d = float(recent_20["High"].max())
    support_60d = float(recent_60["Low"].min())
    resistance_60d = float(recent_60["High"].max())

    # Linear trend slope over last 20 sessions (% per day)
    y = recent_20["Close"].values
    x = np.arange(len(y))
    slope_20d_pct = float(np.polyfit(x, y, 1)[0] / max(1e-6, last_close) * 100.0) if len(y) >= 5 else 0.0

    # Bollinger Squeeze / Expansion
    bb_std = float(df["Close"].rolling(20).std().iloc[-1])
    bb_width_pct = (4.0 * bb_std / max(1e-6, sma_20)) * 100.0

    # Candlestick momentum in last 5 sessions
    bull_bars = int((recent_5["Close"] > recent_5["Open"]).sum())
    vol_ratio_5d = float(recent_5["Volume"].mean() / max(1.0, recent_60["Volume"].mean()))

    # Regime transitions in last 15 bars
    last_15_regimes = regimes.tail(15).tolist()
    regime_changes = sum(1 for i in range(1, len(last_15_regimes)) if last_15_regimes[i] != last_15_regimes[i - 1])

    if last_close > sma_20 > sma_50:
        ma_structure = "Bullish Stack (Price > SMA20 > SMA50)"
    elif last_close < sma_20 < sma_50:
        ma_structure = "Bearish Stack (Price < SMA20 < SMA50)"
    elif sma_20 > sma_50 and last_close < sma_20:
        ma_structure = "Pullback inside Uptrend (SMA20 > SMA50, Price < SMA20)"
    else:
        ma_structure = "Mixed / Mean-Reverting Crossovers"

    return {
        "last_close": round(last_close, 2),
        "sma_20": round(sma_20, 2),
        "sma_50": round(sma_50, 2),
        "sma_200": round(sma_200, 2),
        "ma_structure": ma_structure,
        "support_20d": round(support_20d, 2),
        "resistance_20d": round(resistance_20d, 2),
        "support_60d": round(support_60d, 2),
        "resistance_60d": round(resistance_60d, 2),
        "slope_20d_pct_per_day": round(slope_20d_pct, 3),
        "bollinger_bandwidth_pct": round(bb_width_pct, 2),
        "bullish_bars_last_5": bull_bars,
        "volume_ratio_5d_vs_60d": round(vol_ratio_5d, 2),
        "regime_transitions_15d": regime_changes,
        "rsi_14": round(float(feats_df["rsi_14"].iloc[-1]), 2),
        "bb_zscore_20": round(float(feats_df["bb_zscore_20"].iloc[-1]), 2),
    }


def check_llama_status(ollama_url: Optional[str] = None) -> Dict[str, Any]:
    """Check whether local Ollama daemon is running and list available Llama models."""
    base_url = (ollama_url or settings.OLLAMA_BASE_URL).rstrip("/")
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.get(f"{base_url}/api/tags")
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                return {
                    "connected": True,
                    "provider": "ollama",
                    "base_url": base_url,
                    "available_models": models,
                    "recommended_model": next(
                        (m for m in models if "llama" in m.lower()),
                        models[0] if models else settings.LLAMA_DEFAULT_MODEL,
                    ),
                }
    except Exception:
        pass

    return {
        "connected": False,
        "provider": "offline",
        "base_url": base_url,
        "available_models": [],
        "recommended_model": settings.LLAMA_DEFAULT_MODEL,
    }


def _build_fallback_memo(
    ticker: str,
    geometry: Dict[str, Any],
    prediction: Dict[str, Any],
    telemetry: Dict[str, Any],
    user_question: Optional[str] = None,
    deep_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cal_prob = prediction["calibrated_probability"] * 100.0
    comps = prediction.get("model_components", {})
    regime = prediction["regime"]["label"]
    drivers = prediction.get("top_drivers", [])[:4]
    _, ccy = infer_currency(ticker)

    driver_lines = [
        f"- **{d['label']}** (`{format_feature_value(d['feature'], d['value'])}`): {d['shap_value']:+.3f} log-odds impact ({d['impact'].upper()})"
        for d in drivers
    ]

    pos_in_range = (
        (geometry["last_close"] - geometry["support_20d"])
        / max(1e-6, geometry["resistance_20d"] - geometry["support_20d"])
        * 100.0
    )

    sections = [
        f"### 1. Visual Chart & Structural Price Study ({ticker})",
        f"- **Trend & MA Alignment**: {geometry['ma_structure']}. Close `{ccy}{geometry['last_close']}` vs SMA20 `{ccy}{geometry['sma_20']}` / SMA50 `{ccy}{geometry['sma_50']}` / SMA200 `{ccy}{geometry['sma_200']}`.",
        f"- **20-Day Channel Position**: Price is at **{pos_in_range:.0f}%** of its 20d range (Support `{ccy}{geometry['support_20d']}` — Resistance `{ccy}{geometry['resistance_20d']}`), with 20d slope `{geometry['slope_20d_pct_per_day']:+.3f}%/day`.",
        f"- **Volatility & Volume Structure**: Bollinger Bandwidth is `{geometry['bollinger_bandwidth_pct']:.2f}%` (BB Z-Score `{geometry['bb_zscore_20']:+.2f}`), RSI-14 at `{geometry['rsi_14']:.1f}`, and 5d/60d volume ratio at `{geometry['volume_ratio_5d_vs_60d']:.2f}x`.",
        "",
        "### 2. Ensemble & Regime Consensus",
        f"- **Calibrated Forecast**: `{cal_prob:.1f}%` ({prediction['signal_label']}, Confidence: `{prediction['confidence_tier']}`) under HMM regime **{regime}** (`{prediction['regime']['confidence']*100:.1f}%` posterior).",
        f"- **Model Agreement**: XGBoost `{comps.get('xgboost_prob', 0.5)*100:.1f}%` | HistGB `{comps.get('hist_gb_prob', 0.5)*100:.1f}%` | Temporal GRU `{comps.get('temporal_gru_prob', 0.5)*100:.1f}%`.",
        "",
        "### 3. Top TreeSHAP Signal Drivers",
        *(driver_lines or ["- No SHAP drivers available."]),
        "",
        "### 4. Risk, Drift & MLOps Gate",
        f"- **Out-of-Sample Calibration**: Brier Score `{telemetry.get('brier_score', 0.25):.4f}`, ROC-AUC `{telemetry.get('roc_auc', 0.5):.3f}`, PSI Drift `{telemetry.get('psi_score', 0.0):.3f}` ({telemetry.get('drift_status', 'HEALTHY')}).",
        f"- **Anomaly Check**: {prediction['anomaly']['reason']} (`{prediction['anomaly']['score']:.2f}σ`).",
    ]
    if deep_context:
        s50 = deep_context.get("study_50y", {})
        news = deep_context.get("news_current_affairs", {})
        book = deep_context.get("book_logic", {})
        sections.extend(
            [
                "",
                "### 5. 50-Year Secular Graph, News & Book Logic Synthesis",
                f"- **50-Year History ({s50.get('start_date')} to {s50.get('end_date')})**: CAGR `{s50.get('secular_cagr_pct')}%`, ATH `{ccy}{s50.get('all_time_high')}` (Drawdown `{s50.get('drawdown_from_ath_pct')}%`), `{s50.get('secular_verdict')}`.",
                f"- **News & Current Affairs**: Sentiment `{news.get('overall_sentiment_label')}` (`{news.get('overall_sentiment_score')}`) across `{news.get('headline_count')}` headlines.",
                f"- **Trading Book Consensus**: `{book.get('consensus')}` ({book.get('bullish_rules')} bullish / {book.get('bearish_rules')} bearish rules).",
            ]
        )

    if user_question:
        sections.extend(
            [
                "",
                f"### 6. Response to Query: *\"{user_question}\"*",
                f"Based on the current `{regime}` regime and `{cal_prob:.1f}%` calibrated signal, watch `{ccy}{geometry['support_20d']}` support and `{ccy}{geometry['resistance_20d']}` resistance. Enable local Ollama (`ollama run llama3.2-vision`) for generative multimodal Llama chart reasoning.",
            ]
        )

    return {
        "mode": "QUANT_SYNTHESIS_FALLBACK",
        "model_used": "deterministic-quant-analyst",
        "ollama_connected": False,
        "analysis_markdown": "\n".join(sections),
        "chart_geometry": geometry,
    }


def analyze_graph_with_llama(
    ticker: str,
    geometry: Dict[str, Any],
    prediction: Dict[str, Any],
    telemetry: Dict[str, Any],
    chart_image_base64: Optional[str] = None,
    user_question: Optional[str] = None,
    model_name: Optional[str] = None,
    ollama_url: Optional[str] = None,
    deep_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Send market graph geometry, optional base64 chart screenshot, ensemble probabilities,
    HMM regime, TreeSHAP attributions, 50Y history, news, and book logic to Llama.
    """
    base_url = (ollama_url or settings.OLLAMA_BASE_URL).rstrip("/")
    chosen_model = model_name or settings.LLAMA_DEFAULT_MODEL
    status = check_llama_status(base_url)

    if not status["connected"]:
        return _build_fallback_memo(ticker, geometry, prediction, telemetry, user_question, deep_context=deep_context)

    if model_name is None and status["available_models"]:
        chosen_model = status["recommended_model"]

    comps = prediction.get("model_components", {})
    drivers_summary = ", ".join(
        f"{d['label']}={d['value']} (SHAP {d['shap_value']:+.4f})"
        for d in prediction.get("top_drivers", [])[:6]
    )

    system_prompt = (
        "You are an institutional quantitative strategist and technical chart analyst. "
        "Analyze the market graph geometry, visual chart (if attached), HMM regime, multi-model ensemble "
        "(XGBoost + HistGradientBoosting + PyTorch GRU), TreeSHAP drivers, and MLOps calibration/drift metrics. "
        "Provide a concise, rigorous 4-part research note: "
        "(1) Chart Structure & Support/Resistance, (2) Ensemble & Regime Alignment, "
        "(3) Key SHAP Signal Drivers & Contradictions, (4) Actionable Risk & Invalidation Levels. "
        "Never fabricate numbers; cite only the provided metrics."
    )

    user_prompt = (
        f"Ticker: {ticker}\n"
        f"Chart Geometry: {geometry}\n"
        f"Ensemble Forecast: Calibrated={prediction['calibrated_probability']:.3f} ({prediction['signal_label']}), "
        f"XGB={comps.get('xgboost_prob')}, HGB={comps.get('hist_gb_prob')}, GRU={comps.get('temporal_gru_prob')}\n"
        f"Regime: {prediction['regime']}\n"
        f"Anomaly: {prediction['anomaly']}\n"
        f"Top SHAP Drivers: {drivers_summary}\n"
        f"MLOps Telemetry: Brier={telemetry.get('brier_score')}, AUC={telemetry.get('roc_auc')}, "
        f"PSI={telemetry.get('psi_score')}, Status={telemetry.get('drift_status')}\n"
        f"50Y History, News & Book Logic Context: {deep_context or {}}\n"
    )
    if user_question:
        user_prompt += f"\nAnalyst Question: {user_question}\n"

    msg: Dict[str, Any] = {"role": "user", "content": user_prompt}
    if chart_image_base64 and ("vision" in chosen_model.lower() or "llava" in chosen_model.lower()):
        clean_b64 = chart_image_base64.split(",")[-1]
        msg["images"] = [clean_b64]

    payload = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            msg,
        ],
        "stream": False,
        "options": {"temperature": 0.2},
    }

    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(f"{base_url}/api/chat", json=payload)
            if resp.status_code == 200:
                content = resp.json().get("message", {}).get("content", "").strip()
                if content:
                    return {
                        "mode": "LLAMA_VISION_GRAPH_STUDY" if "images" in msg else "LLAMA_QUANT_STUDY",
                        "model_used": chosen_model,
                        "ollama_connected": True,
                        "analysis_markdown": content,
                        "chart_geometry": geometry,
                    }
    except Exception as exc:
        logger.warning("Ollama inference failed, using quantitative fallback: %s", exc)

    return _build_fallback_memo(ticker, geometry, prediction, telemetry, user_question, deep_context=deep_context)


def _build_global_equity_fallback_memo(
    symbol: str,
    forecast_payload: Dict[str, Any],
    data_intel: Optional[Dict[str, Any]] = None,
    user_question: Optional[str] = None,
) -> Dict[str, Any]:
    inst = forecast_payload.get("instrument", {})
    prov = forecast_payload.get("provenance", {})
    ccy = inst.get("currency_symbol", "$")
    ex_b = inst.get("exchange_bucket", "GLOBAL")
    regime = forecast_payload.get("regime", {})
    risk = forecast_payload.get("risk_analysis") or {}
    snap = forecast_payload.get("active_production_snapshot") or {}

    h_lines: List[str] = []
    for hz in forecast_payload.get("horizons", []):
        if not hz.get("supported"):
            continue
        h_lines.append(
            f"- **{hz['horizon_code']} ({hz['horizon_sessions']}s → {str(hz['target_date_utc'])[:10]})**: "
            f"`{hz['direction_signal']}` | P(Up Hurdle) `{float(hz['calibrated_exceed_hurdle_prob'])*100:.1f}%` "
            f"| Median `{ccy}{hz['median_forecast_price']:.2f}` ({hz['expected_return_pct']:+.2f}%) "
            f"| 80% Band `{ccy}{hz['lower_interval_price']:.2f}–{ccy}{hz['upper_interval_price']:.2f}` "
            f"| GARCH Vol `{hz['expected_vol_pct']:.2f}%` | Cal: `{hz.get('calibration_scope')}` | Gate: `{hz['abstention_status']}`"
        )

    pit_lines: List[str] = []
    if data_intel:
        fund = data_intel.get("fundamentals", {})
        news = data_intel.get("news_events", {})
        pit_lines.append(
            f"- **Data Quality Score**: `{data_intel.get('data_quality_score')}/100` | "
            f"PIT Fundamentals (`{fund.get('provenance_status')}`): `{fund.get('records_visible', 0)}` visible | "
            f"PIT News (`{news.get('provenance_status')}`): `{news.get('events_count', 0)}` events"
        )
        if fund.get("latest_record"):
            lr = fund["latest_record"]
            pit_lines.append(
                f"- **Latest PIT Filing ({lr.get('fiscal_period_end')}, seq #{lr.get('restatement_seq')})**: "
                f"EPS `{lr.get('eps')}`, Surprise `{lr.get('earnings_surprise_pct')}%`, Published `{lr.get('publication_timestamp_utc')}`."
            )

    sections = [
        f"### 1. Shared Global Equity Production Context ({symbol} · {ex_b})",
        f"- **Active Snapshot**: `{snap.get('model_version', 'in-memory-bundle')}` (Universe `{str(snap.get('universe_hash', 'live'))[:8]}`), Data Source `{prov.get('data_source')}`, History `{prov.get('history_bars')}` bars, Cutoff `{str(prov.get('data_cutoff_utc', ''))[:16]} UTC`.",
        f"- **Regime & Tail Risk**: HMM `{regime.get('label', 'N/A')}` (`{float(regime.get('confidence', 0.5))*100:.0f}%` confidence) | Daily 95% VaR `-{risk.get('daily_var_95_pct', 'N/A')}%` | CVaR `-{risk.get('daily_cvar_95_pct', 'N/A')}%` | Max DD `{risk.get('historical_max_drawdown_pct', 'N/A')}%`.",
        "",
        "### 2. Multi-Horizon Forecasts & Conformal Uncertainty",
        *(h_lines or ["- No forecastable horizons available under current data quality gates."]),
        "",
        "### 3. Point-in-Time Fundamentals, News & Limitations",
        *(pit_lines or ["- Point-in-time ledger status not attached."]),
    ]
    if user_question:
        sections.extend(
            [
                "",
                f"### 4. Local LLM Query Notes (*\"{user_question}\"*)",
                "- Offline deterministic synthesis used (connect local Ollama daemon with `ollama serve` & `ollama pull llama3.2` for live generative reasoning over these evidence numbers).",
            ]
        )

    return {
        "symbol": symbol,
        "mode": "GLOBAL_EQUITY_FALLBACK_MEMO",
        "model_used": "deterministic-global-quant-analyst",
        "ollama_connected": False,
        "all_numeric_claims_grounded": True,
        "unverified_claims_blocked": [],
        "analysis_markdown": "\n".join(sections),
        "active_production_snapshot": snap or None,
    }


def analyze_global_equity_with_local_llm(
    symbol: str,
    forecast_payload: Dict[str, Any],
    data_intel: Optional[Dict[str, Any]] = None,
    benchmarks: Optional[Dict[str, Any]] = None,
    user_question: Optional[str] = None,
    model_name: Optional[str] = None,
    ollama_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Link the Shared Global Multi-Stock Equity Engine + PIT Data Intelligence directly with local Ollama LLM,
    gating any generated commentary through numeric claim verification so zero numbers can be fabricated.
    """
    from app.ml.ai_analyst import collect_grounded_numbers, verify_numeric_claims

    base_url = (ollama_url or settings.OLLAMA_BASE_URL).rstrip("/")
    status = check_llama_status(base_url)
    if not status["connected"]:
        return _build_global_equity_fallback_memo(symbol, forecast_payload, data_intel=data_intel, user_question=user_question)

    chosen_model = model_name or status.get("recommended_model") or settings.LLAMA_DEFAULT_MODEL
    compact_evidence = {
        "symbol": symbol,
        "instrument": forecast_payload.get("instrument"),
        "provenance": forecast_payload.get("provenance"),
        "regime": forecast_payload.get("regime"),
        "risk_analysis": forecast_payload.get("risk_analysis"),
        "horizons": forecast_payload.get("horizons"),
        "active_production_snapshot": forecast_payload.get("active_production_snapshot"),
        "pit_intelligence": {
            "data_quality_score": data_intel.get("data_quality_score"),
            "fundamentals_status": data_intel.get("fundamentals", {}).get("provenance_status"),
            "fundamentals_latest": data_intel.get("fundamentals", {}).get("latest_record"),
            "news_status": data_intel.get("news_events", {}).get("provenance_status"),
            "news_features": data_intel.get("news_events", {}).get("features"),
        } if data_intel else None,
        "overall_holdout_oos": benchmarks.get("overall_oos") if benchmarks else None,
    }
    grounded_nums = collect_grounded_numbers(compact_evidence)

    sys_prompt = (
        "You are Aurelius Global Equity Local AI Strategist. Explain the multi-horizon shared equity "
        "predictions, exchange holdout benchmarks, calibration scope, conformal price intervals, GARCH volatility, "
        "and point-in-time fundamentals/news strictly using ONLY the supplied verified JSON numbers. "
        "Never extrapolate 80% accuracy claims where holdout accuracy is lower, and clearly mark unavailable offline PIT data."
    )
    user_prompt = (
        f"Equity: {symbol}\n"
        f"Question: {user_question or 'Provide a complete multi-horizon forecast, calibration, risk, and PIT evidence briefing.'}\n\n"
        f"Verified Backend Evidence JSON:\n{compact_evidence}"
    )

    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                f"{base_url}/api/chat",
                json={
                    "model": chosen_model,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.15},
                },
            )
            if resp.status_code == 200:
                content = (resp.json().get("message", {}).get("content", "") or "").strip()
                if content:
                    ok_nums, bad_tokens = verify_numeric_claims(content, grounded_nums)
                    if ok_nums:
                        return {
                            "symbol": symbol,
                            "mode": "LOCAL_LLAMA_GLOBAL_EQUITY_STUDY",
                            "model_used": chosen_model,
                            "ollama_connected": True,
                            "all_numeric_claims_grounded": True,
                            "unverified_claims_blocked": [],
                            "analysis_markdown": content,
                            "active_production_snapshot": forecast_payload.get("active_production_snapshot"),
                        }
                    fb = _build_global_equity_fallback_memo(symbol, forecast_payload, data_intel=data_intel, user_question=user_question)
                    fb["ollama_connected"] = True
                    fb["model_used"] = chosen_model
                    fb["mode"] = "LOCAL_LLAMA_BLOCKED_UNVERIFIED_NUMBERS"
                    fb["all_numeric_claims_grounded"] = False
                    fb["unverified_claims_blocked"] = bad_tokens
                    fb["analysis_markdown"] = (
                        f"> ⚠️ Local LLM response from `{chosen_model}` was blocked by the strict numeric verifier "
                        f"(ungrounded numbers: `{', '.join(bad_tokens[:6])}`). Verified deterministic quantitative briefing shown below.\n\n"
                        + fb["analysis_markdown"]
                    )
                    return fb
    except Exception as exc:
        logger.warning("Local Ollama Global Equity request failed, falling back cleanly: %s", exc)

    return _build_global_equity_fallback_memo(symbol, forecast_payload, data_intel=data_intel, user_question=user_question)
