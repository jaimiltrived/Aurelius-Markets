import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx
from sqlalchemy.orm import Session

from app.core.config import settings
from app.ml.asset_adapters import resolve_universal_adapter
from app.ml.backtest import run_walk_forward_backtest
from app.ml.data_pipeline import infer_currency
from app.ml.digital_twin import compare_digital_twin_scenarios, run_historical_crisis_replays, run_portfolio_monte_carlo
from app.ml.drift import analyze_feature_drift
from app.ml.features import build_features
from app.ml.global_equity_engine import get_cached_or_disk_global_equity_signal
from app.ml.llama_analyst import check_llama_status
from app.ml.market_intelligence import fetch_50y_history, fetch_news_and_current_affairs
from app.ml.models import generate_live_prediction
from app.ml.pit_intelligence import get_symbol_data_intelligence_report
from app.ml.portfolio_risk import compute_portfolio_risk
from app.ml.research_lab import build_model_comparison_table, compute_regime_performance_breakdown
from app.models.db_models import UniversalForecastRecord

logger = logging.getLogger(__name__)


_STRUCTURAL_SAFE_NUMBERS: Set[float] = {
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0, 14.0, 15.0, 20.0, 21.0, 25.0,
    30.0, 42.0, 50.0, 60.0, 63.0, 75.0, 80.0, 90.0, 95.0, 99.0, 100.0, 126.0,
    200.0, 252.0, 500.0, 1000.0, 2008.0, 2020.0, 2022.0, 100000.0,
}


def classify_research_intent(question: str) -> str:
    q = (question or "").lower()
    if any(k in q for k in ("what if", "simulate", "shock", "crash", "2008", "2020", "2022", "crisis", "monte carlo", "rebalance", "depreciat")):
        return "SCENARIO_SIMULATION"
    if any(k in q for k in ("portfolio", "var", "cvar", "euler", "allocation", "weight", "holding", "fx ", "currency")):
        return "PORTFOLIO_RISK"
    if any(k in q for k in ("model", "brier", "auc", "xgb", "gru", "hgb", "logistic", "baseline", "calibrat", "horizon")):
        return "MODEL_COMPARISON"
    if any(k in q for k in ("anomal", "unusual", "spike", "drift", "psi", "stale", "invalid", "regime")):
        return "ANOMALY_DRIFT"
    return "FULL_BRIEFING"


def _extract_shocks_from_question(question: str) -> Dict[str, float]:
    q = (question or "").lower()
    shocks: Dict[str, float] = {
        "equity_shock_pct": 0.0,
        "fx_depreciation_pct": 0.0,
        "rate_shock_pp": 0.0,
        "volatility_multiplier": 1.0,
    }
    m_eq = re.search(r"(?:falls?|drops?|crash(?:es)?|shock|selloff)[^\d+-]{0,20}([+-]?\d+(?:\.\d+)?)\s*%", q)
    if m_eq:
        val = float(m_eq.group(1))
        shocks["equity_shock_pct"] = -abs(val) if "fall" in q or "drop" in q or "crash" in q or "selloff" in q else val

    m_fx = re.search(r"(?:fx|usd/inr|usdinr|rupee|currency)[^\d+-]{0,25}([+-]?\d+(?:\.\d+)?)\s*%", q)
    if m_fx:
        shocks["fx_depreciation_pct"] = abs(float(m_fx.group(1)))

    m_rate = re.search(r"(?:rate|rbi|fed|yield)[^\d+-]{0,25}([+-]?\d+(?:\.\d+)?)\s*(?:pp|%|bps)", q)
    if m_rate:
        raw_r = float(m_rate.group(1))
        shocks["rate_shock_pp"] = raw_r / 100.0 if "bps" in m_rate.group(0) else raw_r

    if "volatility double" in q or "vol double" in q or "2x vol" in q:
        shocks["volatility_multiplier"] = 2.0
    return shocks


def collect_grounded_numbers(obj: Any, bag: Optional[Set[float]] = None) -> Set[float]:
    if bag is None:
        bag = set()
    if isinstance(obj, bool):
        return bag
    if isinstance(obj, (int, float)):
        val = float(obj)
        if not (val != val):  # not NaN
            bag.add(val)
            bag.add(abs(val))
            bag.add(val * 100.0)
            bag.add(abs(val * 100.0))
        return bag
    if isinstance(obj, dict):
        for v in obj.values():
            collect_grounded_numbers(v, bag)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect_grounded_numbers(v, bag)
    return bag


def verify_numeric_claims(text: str, grounded_nums: Set[float]) -> Tuple[bool, List[str]]:
    """
    Scan freeform LLM commentary and block any numeric claims that cannot be traced
    within rounding tolerance to the retrieved backend evidence bundle.
    Structural tokens require exact equality; evidence numbers allow rounding tolerance.
    """
    if not text:
        return True, []

    # Strip citation tags ([E1]), ISO dates (2026-12-11), standard technical window names (SMA20, RSI-14, 1D..1Y)
    cleaned = re.sub(r"\[E\d+\]", " ", text)
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:SMA|EMA|RSI|ATR|BB|VaR|CVaR)[-_ ]?\d+\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d+[DMYdmy]\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:llama[\d.]*|v\d+(?:\.\d+)?)\b", " ", cleaned, flags=re.IGNORECASE)

    tokens = re.findall(r"(?<![A-Za-z_])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z_])", cleaned)
    unverified: List[str] = []
    for tok in tokens:
        num_str = tok.rstrip("%").replace(",", "")
        try:
            val = float(num_str)
        except ValueError:
            continue
        if any(abs(val - s) <= 1e-6 or abs(abs(val) - s) <= 1e-6 for s in _STRUCTURAL_SAFE_NUMBERS):
            continue
        matched = False
        for g in grounded_nums:
            tol = max(0.06, 0.005 * abs(g))
            if abs(val - g) <= tol or abs(abs(val) - abs(g)) <= tol:
                matched = True
                break
        if not matched:
            unverified.append(tok)

    return len(unverified) == 0, unverified


def _call_optional_ollama_synthesis(
    question: str,
    ticker: str,
    facts_summary: str,
    ollama_url: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Tuple[Optional[str], str, bool]:
    status = check_llama_status(ollama_url)
    if not status["connected"]:
        return None, "deterministic-evidence-synthesizer", False

    base_url = (ollama_url or settings.OLLAMA_BASE_URL).rstrip("/")
    chosen = model_name or status.get("recommended_model") or settings.LLAMA_DEFAULT_MODEL
    sys_msg = (
        "You are Aurelius AI Financial Research Analyst. Summarize ONLY the supplied verified backend numbers. "
        "Cite evidence tags like [E1], [E2], [E3], [E4], [E5], [E6]. Never invent any price, return, or score."
    )
    payload = {
        "model": chosen,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Asset: {ticker}\nQuestion: {question}\n\nVerified Evidence:\n{facts_summary}"},
        ],
        "stream": False,
        "options": {"temperature": 0.1},
    }
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(f"{base_url}/api/chat", json=payload)
            if resp.status_code == 200:
                txt = (resp.json().get("message", {}).get("content", "") or "").strip()
                if txt:
                    return txt, chosen, True
    except Exception as exc:
        logger.debug("Optional Ollama synthesis skipped: %s", exc)
    return None, "deterministic-evidence-synthesizer", False


def run_evidence_grounded_research(
    ticker: str,
    question: str,
    db: Optional[Session] = None,
    holdings: Optional[List[Dict[str, Any]]] = None,
    base_currency: str = "USD",
    prior_turns: Optional[List[Dict[str, Any]]] = None,
    ollama_url: Optional[str] = None,
    model_name: Optional[str] = None,
    custom_shocks: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Milestone 6: Evidence-Grounded AI Financial Research Orchestrator.
    Retrieves verified data across Prediction, Research Lab, Portfolio Risk, Digital Twin,
    News/50Y History, and Evaluation Store; separates facts, forecasts, and simulations;
    blocks synthetic-data forecasts; and enforces numeric claim verification.
    """
    spec = resolve_universal_adapter(ticker)
    clean_ticker = spec.canonical_symbol
    intent = classify_research_intent(question)
    _, ccy_sym = infer_currency(clean_ticker)
    effective_base = (base_currency or "USD").upper().strip()

    pred = generate_live_prediction(clean_ticker)
    bundle = pred["bundle"]
    bt = run_walk_forward_backtest(bundle)
    model_comp = build_model_comparison_table(bundle)
    regime_bd = compute_regime_performance_breakdown(bundle)

    data_source = str(pred.get("data_source", "parquet_cache"))
    integrity_passed = bool(pred.get("integrity_passed", True))
    cutoff_iso = pred["data_cutoff_timestamp"].isoformat() if hasattr(pred["data_cutoff_timestamp"], "isoformat") else str(pred["data_cutoff_timestamp"])

    evidence_citations: List[Dict[str, Any]] = [
        {
            "citation_id": "E1",
            "category": "MODEL_FORECAST",
            "title": f"Calibrated Ensemble Prediction & TreeSHAP ({clean_ticker})",
            "source_module": "app.ml.models.generate_live_prediction",
            "data_source": data_source,
            "data_cutoff_utc": cutoff_iso,
            "model_version": pred["model_version"],
            "dataset_hash": pred["dataset_hash"],
            "is_synthetic": data_source == "synthetic_fallback",
            "is_stale": data_source == "stale_parquet_cache",
        }
    ]

    # Gate immediately on synthetic or invalid underlying market data
    if data_source == "synthetic_fallback" or not integrity_passed:
        msg = (
            f"Data quality gate blocked directional analysis for {clean_ticker}: source is `{data_source}` "
            f"(integrity_passed={integrity_passed}). Live market or verified Parquet cache is required before issuing grounded financial analysis [E1]."
        )
        return {
            "ticker": clean_ticker,
            "asset_class": spec.asset_class,
            "question": question,
            "intent": intent,
            "evidence_status": "BLOCKED_SYNTHETIC_OR_MISSING_DATA",
            "model_used": "evidence-gate-guard",
            "ollama_connected": False,
            "all_numeric_claims_grounded": True,
            "unverified_claims_blocked": [],
            "data_cutoff_utc": cutoff_iso,
            "model_version": pred["model_version"],
            "dataset_hash": pred["dataset_hash"],
            "executive_answer": msg,
            "historical_facts": [msg],
            "model_forecasts": ["ABSTAIN / SYNTHETIC OR INVALID DATA — forecast numbers withheld [E1]."],
            "simulations": ["Simulations skipped: verified real historical market series required."],
            "ai_interpretations": ["No verified interpretation can be produced until real market OHLCV data is ingested."],
            "invalidation_triggers": ["Ingest verified OHLCV data passing structural integrity checks."],
            "evidence_gaps": [f"Missing real non-synthetic historical dataset for {clean_ticker}."],
            "evidence_citations": evidence_citations,
            "grounded_evidence_payload": {"prediction_status": pred["signal_label"], "data_source": data_source},
        }

    # Retrieve supporting verified engines cleanly
    _, study_50y = fetch_50y_history(clean_ticker)
    news_data = fetch_news_and_current_affairs(clean_ticker)
    evidence_citations.append(
        {
            "citation_id": "E2",
            "category": "HISTORICAL_FACT",
            "title": f"Historical Trajectory ({study_50y['start_date']} -> {study_50y['end_date']})",
            "source_module": "app.ml.market_intelligence.fetch_50y_history",
            "data_source": study_50y.get("history_source", "5y_fallback_window"),
            "data_cutoff_utc": cutoff_iso,
            "model_version": "secular-history-v1",
            "dataset_hash": pred["dataset_hash"],
            "is_synthetic": False,
            "is_stale": bool(study_50y.get("is_5y_fallback", False)),
        }
    )

    from app.ml.data_pipeline import fetch_cross_asset_context, fetch_market_data
    df_5y, _ = fetch_market_data(clean_ticker, period="5y")
    feats_df, _, _ = build_features(df_5y, cross_asset=fetch_cross_asset_context(period="5y"), target_exchange=spec.exchange_or_source)
    drift_report = analyze_feature_drift(feats_df)
    evidence_citations.append(
        {
            "citation_id": "E3",
            "category": "GOVERNANCE_DRIFT",
            "title": "OOF Calibration, Baseline Comparison & Feature Drift",
            "source_module": "app.ml.research_lab + app.ml.drift",
            "data_source": data_source,
            "data_cutoff_utc": cutoff_iso,
            "model_version": bundle.model_version,
            "dataset_hash": bundle.dataset_hash,
            "is_synthetic": False,
            "is_stale": data_source == "stale_parquet_cache",
        }
    )

    # Portfolio Risk (E4)
    port_holdings = holdings if (holdings and len(holdings) > 0) else [
        {"ticker": clean_ticker, "weight": 50},
        {"ticker": "SPY" if spec.quote_currency == "USD" else "^NSEI", "weight": 50},
    ]
    try:
        port_risk = compute_portfolio_risk(port_holdings, lookback_days=252, base_currency=effective_base)
    except Exception:
        port_risk = compute_portfolio_risk([{"ticker": clean_ticker, "weight": 100}], lookback_days=252, base_currency="LOCAL")

    evidence_citations.append(
        {
            "citation_id": "E4",
            "category": "PORTFOLIO_RISK",
            "title": f"Multi-Asset Portfolio Risk ({port_risk['base_currency']} Base, Euler & CVaR)",
            "source_module": "app.ml.portfolio_risk.compute_portfolio_risk",
            "data_source": data_source,
            "data_cutoff_utc": cutoff_iso,
            "model_version": "portfolio-risk-v3",
            "dataset_hash": pred["dataset_hash"],
            "is_synthetic": port_risk.get("has_synthetic_component", False),
            "is_stale": False,
        }
    )

    # Digital Twin Simulation (E5)
    parsed_shocks = custom_shocks or _extract_shocks_from_question(question)
    mc_sim = run_portfolio_monte_carlo(
        holdings=port_holdings,
        horizon_days=63,
        n_paths=500,
        base_currency=effective_base,
        seed=42,
        **parsed_shocks,
    )
    crises = run_historical_crisis_replays(holdings=port_holdings, initial_capital=100_000.0)
    covid_replay = next((c for c in crises if c["crisis_id"] == "2020_COVID" and c.get("covered")), None)
    evidence_citations.append(
        {
            "citation_id": "E5",
            "category": "SIMULATION_ONLY",
            "title": "Financial Digital Twin Monte Carlo & Crisis Replay (NOT A FORECAST)",
            "source_module": "app.ml.digital_twin.run_portfolio_monte_carlo",
            "data_source": data_source,
            "data_cutoff_utc": cutoff_iso,
            "model_version": "digital-twin-seed-42",
            "dataset_hash": pred["dataset_hash"],
            "is_synthetic": mc_sim.get("has_synthetic_component", False),
            "is_stale": False,
        }
    )

    # News & Stored Forecast Evaluations (E6)
    eval_stats: Dict[str, Any] = {"stored_records": 0, "settled_records": 0}
    if db is not None:
        stored_rows = (
            db.query(UniversalForecastRecord)
            .filter(UniversalForecastRecord.symbol == clean_ticker)
            .all()
        )
        settled_rows = [r for r in stored_rows if r.settled_at is not None]
        eval_stats = {
            "stored_records": len(stored_rows),
            "settled_records": len(settled_rows),
            "mean_brier": round(float(sum(r.brier_contribution or 0.25 for r in settled_rows) / len(settled_rows)), 4) if settled_rows else None,
        }
    evidence_citations.append(
        {
            "citation_id": "E6",
            "category": "MARKET_NEWS",
            "title": "Current News Snapshot & Forecast Evaluation Store",
            "source_module": "app.ml.market_intelligence + UniversalForecastRecord",
            "data_source": "live_rss_or_offline_fallback" if news_data.get("live_feed_connected") else "offline_local_news_fallback",
            "data_cutoff_utc": cutoff_iso,
            "model_version": "eval-store-v1",
            "dataset_hash": pred["dataset_hash"],
            "is_synthetic": False,
            "is_stale": not bool(news_data.get("live_feed_connected", False)),
        }
    )

    global_signal = get_cached_or_disk_global_equity_signal(clean_ticker, horizons=["1D", "5D", "1M", "3M"], db=db)
    pit_report = None
    if db is not None:
        try:
            pit_report = get_symbol_data_intelligence_report(db, symbol=clean_ticker, as_of_utc=cutoff_iso)
        except Exception:
            pit_report = None
    if global_signal is not None or pit_report is not None:
        evidence_citations.append(
            {
                "citation_id": "E7",
                "category": "SHARED_GLOBAL_EQUITY_AND_PIT",
                "title": f"Production Shared Global Equity & PIT Intelligence ({clean_ticker})",
                "source_module": "app.ml.global_equity_engine + app.ml.pit_intelligence",
                "data_source": data_source,
                "data_cutoff_utc": cutoff_iso,
                "model_version": (
                    (global_signal.get("active_production_snapshot") or {}).get("model_version")
                    if global_signal
                    else "pit-intel-v1"
                ),
                "dataset_hash": pred["dataset_hash"],
                "is_synthetic": False,
                "is_stale": False,
            }
        )

    # Assemble strictly separated grounded statements
    tf = pred["tomorrow_facts"]
    cal_pct = round(pred["calibrated_probability"] * 100.0, 1)
    top_drv = pred.get("top_drivers", [])[:3]
    drv_str = "; ".join(f"{d['label']} ({d['shap_value']:+.3f} log-odds, {d['impact']})" for d in top_drv)
    lr_row = next((m for m in model_comp if m["model"] == "Logistic Regression"), None)
    top_risk_holding = max(port_risk["holdings"], key=lambda h: h["risk_contribution_pct"])

    historical_facts = [
        f"Latest close for {clean_ticker} is {ccy_sym}{pred['last_close']:.2f} as of cutoff {cutoff_iso[:10]} ({data_source}) [E1].",
        f"Trailing returns: 1D {tf['ret_1d_pct']:+.2f}%, 5D {tf['ret_5d_pct']:+.2f}%, 21D {tf['ret_21d_pct']:+.2f}% with 21D realized volatility {tf['realized_vol_21d_pct']:.2f}% and RSI-14 at {tf['rsi_14']:.1f} [E1].",
        f"Historical coverage ({study_50y['start_date']} to {study_50y['end_date']}, {study_50y['years_covered']}Y): secular CAGR {study_50y['secular_cagr_pct']:+.2f}%, drawdown from ATH {study_50y['drawdown_from_ath_pct']:.2f}% [E2].",
        f"News snapshot ({news_data['headline_count']} items): {news_data['overall_sentiment_label']} score {news_data['overall_sentiment_score']:+.3f}; note: snapshot is retrieval-time only, not a historical PIT archive [E6].",
    ]
    if covid_replay:
        historical_facts.append(
            f"Observed 2020 COVID replay ({covid_replay['window']['start_date']} to {covid_replay['window']['end_date']}): portfolio cumulative return {covid_replay['cumulative_return_pct']:+.2f}%, max drawdown {covid_replay['max_drawdown_pct']:.2f}% [E5]."
        )
    if pit_report is not None:
        historical_facts.append(
            f"Point-in-Time Data Intelligence ({clean_ticker}): Quality Score {pit_report['data_quality_score']:.1f}/100, PIT Fundamentals visible={pit_report['fundamentals']['records_visible']} ({pit_report['fundamentals']['provenance_status']}), PIT News visible={pit_report['news_events']['events_count']} ({pit_report['news_events']['provenance_status']}) [E7]."
        )

    model_forecasts = [
        f"Signal `{pred['signal_label']}` ({pred['confidence_tier']} confidence): calibrated probability {cal_pct:.1f}% of exceeding the +{pred.get('target_hurdle_pct', 0.05):.2f}% volatility hurdle (sub-hurdle/flat probability {pred.get('prob_below_or_flat', 1 - pred['calibrated_probability'])*100:.1f}%) [E1].",
        f"Projected T+1 bounds ({ccy_sym}): Low {ccy_sym}{tf['predicted_low_price']:.2f} <= P10 {ccy_sym}{tf['bear_p10_price']:.2f} <= Median {ccy_sym}{tf['expected_median_price']:.2f} <= P90 {ccy_sym}{tf['bull_p90_price']:.2f} <= High {ccy_sym}{tf['predicted_high_price']:.2f} [E1].",
        f"OOF model comparison (untouched holdout): Calibrated Ensemble Brier {bundle.metrics['brier_score']:.4f} (AUC {bundle.metrics['roc_auc']:.3f}, Acc {bundle.metrics['accuracy']*100:.1f}%) vs. Logistic Baseline Brier {lr_row['brier_score']:.4f} [E3]."
        if lr_row
        else f"OOF validation: Brier {bundle.metrics['brier_score']:.4f}, AUC {bundle.metrics['roc_auc']:.3f}, Accuracy {bundle.metrics['accuracy']*100:.1f}% [E3].",
        f"HMM Regime: `{pred['regime']['label']}` ({pred['regime']['confidence']*100:.1f}% posterior); Anomaly score `{pred['anomaly']['score']:.2f}σ`; Feature Drift PSI `{drift_report['avg_psi']:.3f}` (`{drift_report['overall_status']}`) [E1][E3].",
    ]
    if global_signal is not None:
        ge_parts = [
            f"{hz['horizon_code']}: {hz['direction_signal']} ({hz['calibrated_exceed_hurdle_prob']*100:.1f}%, {hz['expected_return_pct']:+.2f}%)"
            for hz in global_signal.get("horizons", [])
            if hz.get("supported")
        ]
        if ge_parts:
            model_forecasts.append(
                f"Production Shared Global Equity Pool consensus for `{clean_ticker}` ({global_signal.get('instrument', {}).get('exchange_bucket', 'GLOBAL')}): "
                + "; ".join(ge_parts)
                + " [E7]."
            )

    simulations = [
        f"Portfolio Risk ({port_risk['base_currency']} base, {port_risk['aligned_sessions']} sessions): 1D Historical VaR(95%) loss {port_risk['summary']['historical_var_95_loss_pct']:.2f}%, CVaR(95%) loss {port_risk['summary']['historical_cvar_95_loss_pct']:.2f}% (Parametric CVaR {port_risk['summary']['parametric_cvar_95_loss_pct']:.2f}%), Annualized Vol {port_risk['summary']['annualized_volatility_pct']:.2f}%, Max DD {port_risk['summary']['max_drawdown_pct']:.2f}% [E4].",
        f"Largest Euler Risk Contributor: `{top_risk_holding['ticker']}` contributes {top_risk_holding['risk_contribution_pct']:.1f}% of portfolio risk on {top_risk_holding['weight_pct']:.1f}% capital weight [E4].",
        f"Digital Twin Monte Carlo (SIMULATION_ONLY, seed={mc_sim['assumptions']['seed']}, {mc_sim['assumptions']['n_paths']} Student-t paths over {mc_sim['assumptions']['horizon_days']}D with shocks {parsed_shocks}): Median terminal return {mc_sim['summary']['median_return_pct']:+.2f}%, Horizon CVaR(95%) loss {mc_sim['summary']['mc_cvar_95_loss_pct']:.2f}%, P95 worst drawdown {mc_sim['summary']['p95_worst_max_drawdown_pct']:.2f}% [E5].",
    ]

    ai_interpretations = [
        f"Primary TreeSHAP attributions driving the {cal_pct:.1f}% ensemble reading: {drv_str or 'balanced neutral contributions'} [E1].",
        f"Backtest reality check (Open->Close execution net of {settings.TRANSACTION_COST_BPS + 2.0:.1f} bps): Strategy return {bt['total_return_pct']:+.2f}% (Sharpe {bt['sharpe_ratio']:.2f}, Max DD {bt['max_drawdown_pct']:.2f}%) vs. Buy & Hold {bt['benchmark_return_pct']:+.2f}% [E3].",
    ]
    if prior_turns:
        ai_interpretations.append(f"Session context includes {len(prior_turns)} prior research turn(s) on `{clean_ticker}` for continuity.")

    invalidation_triggers = [
        f"Technical invalidation: break below 20D support {ccy_sym}{tf['support_20d']:.2f} or reversal above 20D resistance {ccy_sym}{tf['resistance_20d']:.2f} shifts momentum regime [E1].",
        f"Statistical invalidation: PSI exceeding 0.25 (currently {drift_report['avg_psi']:.3f}) or HMM regime transition confidence falling below 65% warrants conservative sizing or abstention [E3].",
    ]

    evidence_gaps: List[str] = []
    if data_source == "stale_parquet_cache":
        evidence_gaps.append(f"Market feed served from stale local Parquet cache (cutoff {cutoff_iso[:10]}) while live Yahoo DNS is offline [E1].")
    if port_risk.get("fx_missing_fallback_used"):
        evidence_gaps.append("One or more cross-currency FX conversion pairs were unavailable offline; local-currency return fallback applied for those holdings [E4].")
    if eval_stats["settled_records"] == 0:
        evidence_gaps.append(f"Universal Forecast Evaluation Store holds {eval_stats['stored_records']} record(s) for {clean_ticker}, with 0 matured/settled horizons yet [E6].")

    # Select concise executive answer tailored to detected intent
    if intent == "PORTFOLIO_RISK":
        exec_ans = f"{simulations[0]} {simulations[1]}"
    elif intent == "SCENARIO_SIMULATION":
        exec_ans = f"{simulations[2]} {(historical_facts[-1] if covid_replay else '')}".strip()
    elif intent == "MODEL_COMPARISON":
        exec_ans = f"{model_forecasts[2]} {ai_interpretations[1]}"
    elif intent == "ANOMALY_DRIFT":
        exec_ans = f"{model_forecasts[3]} Anomaly reason: {pred['anomaly']['reason']} [E1]."
    else:
        exec_ans = f"{model_forecasts[0]} {ai_interpretations[0]} {simulations[0]}"

    evidence_payload = {
        "prediction": {k: v for k, v in pred.items() if k != "bundle"},
        "study_50y": {k: v for k, v in study_50y.items() if k != "chart_points"},
        "drift_psi": drift_report["avg_psi"],
        "model_comparison": model_comp,
        "regime_breakdown": regime_bd,
        "backtest": {k: v for k, v in bt.items() if k != "equity_curve"},
        "portfolio_risk": port_risk["summary"],
        "portfolio_holdings": port_risk["holdings"],
        "digital_twin_summary": mc_sim["summary"],
        "digital_twin_shocks": parsed_shocks,
        "crisis_replays": [{k: v for k, v in c.items() if k != "equity_curve"} for c in crises],
        "news_score": news_data["overall_sentiment_score"],
        "news_count": news_data["headline_count"],
        "eval_stats": eval_stats,
        "global_equity_production": global_signal,
        "pit_intelligence": pit_report,
    }
    grounded_nums = collect_grounded_numbers(evidence_payload)

    # Optional Ollama synthesis strictly filtered through verify_numeric_claims
    all_grounded = True
    unverified_blocked: List[str] = []
    model_used = "deterministic-evidence-synthesizer"
    ollama_connected = False

    facts_text = "\n".join(historical_facts + model_forecasts + simulations + ai_interpretations)
    llm_prose, llm_model, llm_ok = _call_optional_ollama_synthesis(
        question=question,
        ticker=clean_ticker,
        facts_summary=facts_text,
        ollama_url=ollama_url,
        model_name=model_name,
    )
    if llm_ok and llm_prose:
        ok_nums, bad_tokens = verify_numeric_claims(llm_prose, grounded_nums)
        if ok_nums:
            ai_interpretations.insert(0, f"Verified LLM Commentary ({llm_model}): {llm_prose}")
            model_used = llm_model
            ollama_connected = True
        else:
            all_grounded = False
            unverified_blocked = bad_tokens
            ai_interpretations.insert(
                0,
                f"LLM commentary ({llm_model}) blocked by numeric verifier (ungrounded tokens: {', '.join(bad_tokens[:5])}); using deterministic evidence synthesis.",
            )

    evidence_status = "STALE_CACHE_WARNING" if data_source == "stale_parquet_cache" else "VERIFIED_REAL_DATA"

    return {
        "ticker": clean_ticker,
        "asset_class": spec.asset_class,
        "question": question,
        "intent": intent,
        "evidence_status": evidence_status,
        "model_used": model_used,
        "ollama_connected": ollama_connected,
        "all_numeric_claims_grounded": all_grounded,
        "unverified_claims_blocked": unverified_blocked,
        "data_cutoff_utc": cutoff_iso,
        "model_version": pred["model_version"],
        "dataset_hash": pred["dataset_hash"],
        "executive_answer": exec_ans,
        "historical_facts": historical_facts,
        "model_forecasts": model_forecasts,
        "simulations": simulations,
        "ai_interpretations": ai_interpretations,
        "invalidation_triggers": invalidation_triggers,
        "evidence_gaps": evidence_gaps,
        "evidence_citations": evidence_citations,
        "grounded_evidence_payload": evidence_payload,
    }
