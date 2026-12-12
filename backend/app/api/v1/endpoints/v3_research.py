from typing import Any, Dict, List
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.api.v1.endpoints.mlops import _ensure_champion_registered
from app.ml.market_intelligence import fetch_news_and_current_affairs
from app.ml.models import generate_live_prediction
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

    return {
        "ticker": clean_ticker,
        "currency_symbol": pred["currency_symbol"],
        "uncertainty": uncertainty,
        "quant_research": quant_research,
        "risk_profile": risk_profile,
        "strategy_lab": strategy_lab,
        "knowledge_graph": knowledge_graph,
        "governance_log": governance_log,
    }


@router.post("/risk/stress-test")
def custom_stress_test(req: StressRequest) -> Dict[str, Any]:
    return run_custom_stress_test(
        ticker=normalize_ticker_input(req.ticker),
        index_shock_pct=req.index_shock_pct,
        vix_change_pct=req.vix_change_pct,
        rate_shock_pp=req.rate_shock_pp,
    )
