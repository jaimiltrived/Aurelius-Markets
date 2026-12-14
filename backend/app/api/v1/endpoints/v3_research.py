import json
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.api.v1.endpoints.mlops import _ensure_champion_registered
from app.ml.backtest import run_walk_forward_backtest
from app.ml.digital_twin import (
    compare_digital_twin_scenarios,
    run_historical_crisis_replays,
    run_portfolio_monte_carlo,
)
from app.ml.market_intelligence import fetch_news_and_current_affairs
from app.ml.models import generate_live_prediction
from app.ml.portfolio_risk import compute_portfolio_risk
from app.ml.research_lab import (
    build_model_comparison_table,
    build_multi_asset_leaderboard,
    compute_regime_performance_breakdown,
    generate_reproducible_research_report,
    render_research_report_markdown,
)
from app.ml.symbol_search import normalize_ticker_input
from app.ml.v3_knowledge_graph import build_knowledge_graph
from app.ml.v3_quant_research import compute_quant_research
from app.ml.v3_risk_engine import compute_risk_profile, run_custom_stress_test
from app.ml.v3_strategy_lab import run_strategy_robustness_lab
from app.ml.v3_uncertainty import compute_uncertainty_and_meta
from app.models.db_models import GovernanceEvent

router = APIRouter()


class StressRequest(BaseModel):
    ticker: str
    index_shock_pct: float = -2.0
    vix_change_pct: float = 20.0
    rate_shock_pp: float = 0.25


@router.get("/terminal/{ticker}")
def get_v3_research_terminal(ticker: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Unified Aurelius Markets v3.0 Institutional Research Terminal payload:
    - Engine 2 & 5: Conformal Uncertainty + Chronological Meta-Learner Reliability Card
    - Engine 3: Dynamic Correlations, EWMA Volatility, Factor Exposures & Market Breadth
    - Engine 4: Institutional Risk (VaR 95/99, Expected Shortfall, Stress Tests)
    - Engine 6: Strategy Robustness (Parameter Sensitivity, Deflated Sharpe, 500-path Monte Carlo)
    - Engine 7: Dynamic Financial Knowledge Graph
    - Engine 8: Governance Audit Events
    """
    clean_ticker = normalize_ticker_input(ticker)
    _ensure_champion_registered(clean_ticker, db)
    pred = generate_live_prediction(clean_ticker)
    bundle = pred["bundle"]

    uncertainty = compute_uncertainty_and_meta(bundle, pred)
    quant_research = compute_quant_research(clean_ticker)
    risk_profile = compute_risk_profile(clean_ticker)
    strategy_lab = run_strategy_robustness_lab(bundle)
    news_data = fetch_news_and_current_affairs(clean_ticker)
    knowledge_graph = build_knowledge_graph(
        clean_ticker, risk_profile["sensitivities"], news_data
    )

    gov_rows = (
        db.query(GovernanceEvent)
        .filter(GovernanceEvent.ticker == clean_ticker)
        .order_by(GovernanceEvent.created_at.desc())
        .limit(15)
        .all()
    )
    governance_log: List[Dict[str, Any]] = [
        {
            "event_id": g.event_id,
            "action": g.action,
            "model_version": g.model_version,
            "previous_stage": g.previous_stage,
            "new_stage": g.new_stage,
            "rationale": g.rationale,
            "actor": g.actor,
            "created_at": g.created_at.isoformat(),
        }
        for g in gov_rows
    ]

    regime_breakdown = compute_regime_performance_breakdown(bundle)
    model_comparison = build_model_comparison_table(bundle)

    return {
        "ticker": clean_ticker,
        "currency_symbol": pred["currency_symbol"],
        "uncertainty": uncertainty,
        "quant_research": quant_research,
        "risk_profile": risk_profile,
        "strategy_lab": strategy_lab,
        "knowledge_graph": knowledge_graph,
        "governance_log": governance_log,
        "regime_breakdown": regime_breakdown,
        "model_comparison": model_comparison,
    }


def _build_research_dossier(ticker: str, db: Session) -> Dict[str, Any]:
    clean_ticker = normalize_ticker_input(ticker)
    _ensure_champion_registered(clean_ticker, db)
    pred = generate_live_prediction(clean_ticker)
    bundle = pred["bundle"]
    bt = run_walk_forward_backtest(bundle)
    quant = compute_quant_research(clean_ticker)
    risk = compute_risk_profile(clean_ticker)
    strat = run_strategy_robustness_lab(bundle)
    return generate_reproducible_research_report(
        ticker=clean_ticker,
        bundle=bundle,
        backtest=bt,
        quant_research=quant,
        risk_profile=risk,
        strategy_lab=strat,
        data_source=pred.get("data_source", "parquet_cache"),
        data_cutoff_utc=pred["data_cutoff_timestamp"],
    )


@router.get("/research/lab/{ticker}")
def get_research_lab_dossier(ticker: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return full reproducible Research Lab report including model vs baseline & regime breakdown."""
    return _build_research_dossier(ticker, db)


@router.get("/research/report/{ticker}")
def export_research_report(
    ticker: str,
    format: str = Query("json", pattern="^(json|markdown)$"),
    download: bool = Query(False),
    db: Session = Depends(get_db),
):
    """Export reproducible quantitative research report in JSON or Markdown format."""
    report = _build_research_dossier(ticker, db)
    safe_sym = report["ticker"].replace("^", "IDX_")
    if format == "markdown":
        md = render_research_report_markdown(report)
        headers = {"Content-Disposition": f'attachment; filename="{safe_sym}_research_report.md"'} if download else {}
        return Response(content=md, media_type="text/markdown; charset=utf-8", headers=headers)

    payload = json.dumps(report, indent=2)
    headers = {"Content-Disposition": f'attachment; filename="{safe_sym}_research_report.json"'} if download else {}
    return Response(content=payload, media_type="application/json; charset=utf-8", headers=headers)


class PortfolioHoldingIn(BaseModel):
    ticker: str
    weight: float = Field(..., gt=0.0)


class PortfolioRiskRequest(BaseModel):
    holdings: List[PortfolioHoldingIn] = Field(..., min_length=1, max_length=25)
    lookback_days: int = Field(252, ge=60, le=756)
    base_currency: str = Field("USD", pattern="^(USD|INR|GBP|EUR|JPY|LOCAL)$")
    index_shock_pct: Optional[float] = None
    vix_change_pct: Optional[float] = None
    rate_shock_pp: Optional[float] = None


@router.post("/portfolio/risk")
def evaluate_portfolio_risk(req: PortfolioRiskRequest) -> Dict[str, Any]:
    """
    Milestone 3: Multi-asset Portfolio Risk Intelligence endpoint.
    Computes Historical & Parametric positive-loss VaR/CVaR, FX-converted risk,
    correlation/covariance matrices, Euler risk contributions, sector/FX exposure, and stress scenarios.
    """
    custom_shock = None
    if (
        req.index_shock_pct is not None
        or req.vix_change_pct is not None
        or req.rate_shock_pp is not None
    ):
        custom_shock = {
            "index_shock_pct": req.index_shock_pct if req.index_shock_pct is not None else -2.0,
            "vix_change_pct": req.vix_change_pct if req.vix_change_pct is not None else 20.0,
            "rate_shock_pp": req.rate_shock_pp if req.rate_shock_pp is not None else 0.25,
        }
    try:
        return compute_portfolio_risk(
            holdings=[{"ticker": h.ticker, "weight": h.weight} for h in req.holdings],
            lookback_days=req.lookback_days,
            base_currency=req.base_currency,
            custom_shock=custom_shock,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/research/leaderboard")
def get_research_leaderboard(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return multi-asset Champion validation leaderboard ranked by out-of-sample Brier Score."""
    board = build_multi_asset_leaderboard(db)
    return {"total_models": len(board), "leaderboard": board}


class DigitalTwinSimulateRequest(BaseModel):
    holdings: List[PortfolioHoldingIn] = Field(..., min_length=1, max_length=25)
    horizon_days: int = Field(63, ge=5, le=252)
    n_paths: int = Field(1000, ge=100, le=5000)
    initial_capital: float = Field(100_000.0, ge=100.0)
    lookback_days: int = Field(252, ge=60, le=756)
    base_currency: str = Field("USD", pattern="^(USD|INR|GBP|EUR|JPY|LOCAL)$")
    distribution: str = Field("student_t", pattern="^(student_t|gaussian)$")
    seed: int = Field(42, ge=0, le=1_000_000)
    equity_shock_pct: float = Field(0.0, ge=-60.0, le=60.0)
    fx_depreciation_pct: float = Field(0.0, ge=-50.0, le=50.0)
    rate_shock_pp: float = Field(0.0, ge=-5.0, le=5.0)
    commodity_shock_pct: float = Field(0.0, ge=-60.0, le=60.0)
    volatility_multiplier: float = Field(1.0, ge=0.25, le=4.0)
    correlation_shift: float = Field(0.0, ge=0.0, le=0.85)
    include_crisis_replays: bool = True


class DigitalTwinCompareRequest(BaseModel):
    current_holdings: List[PortfolioHoldingIn] = Field(..., min_length=1, max_length=25)
    candidate_holdings: List[PortfolioHoldingIn] = Field(..., min_length=1, max_length=25)
    horizon_days: int = Field(63, ge=5, le=252)
    n_paths: int = Field(1000, ge=100, le=5000)
    initial_capital: float = Field(100_000.0, ge=100.0)
    lookback_days: int = Field(252, ge=60, le=756)
    base_currency: str = Field("USD", pattern="^(USD|INR|GBP|EUR|JPY|LOCAL)$")
    distribution: str = Field("student_t", pattern="^(student_t|gaussian)$")
    seed: int = Field(42, ge=0, le=1_000_000)
    equity_shock_pct: float = Field(0.0, ge=-60.0, le=60.0)
    fx_depreciation_pct: float = Field(0.0, ge=-50.0, le=50.0)
    rate_shock_pp: float = Field(0.0, ge=-5.0, le=5.0)
    commodity_shock_pct: float = Field(0.0, ge=-60.0, le=60.0)
    volatility_multiplier: float = Field(1.0, ge=0.25, le=4.0)
    correlation_shift: float = Field(0.0, ge=0.0, le=0.85)


@router.post("/digital-twin/simulate")
def simulate_digital_twin(req: DigitalTwinSimulateRequest) -> Dict[str, Any]:
    """
    Milestone 5: Run reproducible Financial Digital Twin Monte Carlo path simulation
    plus simultaneous macro/volatility/correlation shocks and historical crisis replays.
    """
    holdings = [{"ticker": h.ticker, "weight": h.weight} for h in req.holdings]
    try:
        mc = run_portfolio_monte_carlo(
            holdings=holdings,
            horizon_days=req.horizon_days,
            n_paths=req.n_paths,
            initial_capital=req.initial_capital,
            lookback_days=req.lookback_days,
            base_currency=req.base_currency,
            distribution=req.distribution,
            seed=req.seed,
            equity_shock_pct=req.equity_shock_pct,
            fx_depreciation_pct=req.fx_depreciation_pct,
            rate_shock_pp=req.rate_shock_pp,
            commodity_shock_pct=req.commodity_shock_pct,
            volatility_multiplier=req.volatility_multiplier,
            correlation_shift=req.correlation_shift,
        )
        replays = (
            run_historical_crisis_replays(holdings=holdings, initial_capital=req.initial_capital)
            if req.include_crisis_replays
            else []
        )
        return {"simulation": mc, "crisis_replays": replays}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/digital-twin/compare")
def compare_digital_twin(req: DigitalTwinCompareRequest) -> Dict[str, Any]:
    """
    Milestone 5: Compare Current Allocation vs Candidate Rebalanced Portfolio
    side-by-side under identical RNG seed, horizon, base currency, and simultaneous shocks.
    """
    try:
        return compare_digital_twin_scenarios(
            current_holdings=[{"ticker": h.ticker, "weight": h.weight} for h in req.current_holdings],
            candidate_holdings=[{"ticker": h.ticker, "weight": h.weight} for h in req.candidate_holdings],
            sim_kwargs={
                "horizon_days": req.horizon_days,
                "n_paths": req.n_paths,
                "initial_capital": req.initial_capital,
                "lookback_days": req.lookback_days,
                "base_currency": req.base_currency,
                "distribution": req.distribution,
                "seed": req.seed,
                "equity_shock_pct": req.equity_shock_pct,
                "fx_depreciation_pct": req.fx_depreciation_pct,
                "rate_shock_pp": req.rate_shock_pp,
                "commodity_shock_pct": req.commodity_shock_pct,
                "volatility_multiplier": req.volatility_multiplier,
                "correlation_shift": req.correlation_shift,
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/risk/stress-test")
def custom_stress_test(req: StressRequest) -> Dict[str, Any]:
    return run_custom_stress_test(
        ticker=normalize_ticker_input(req.ticker),
        index_shock_pct=req.index_shock_pct,
        vix_change_pct=req.vix_change_pct,
        rate_shock_pp=req.rate_shock_pp,
    )
