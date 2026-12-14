import json
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import OperatorContext, require_mlops_operator
from app.ml.institutional_backtester import (
    BacktestConfig,
    ExecutionAssumptions,
    WalkForwardSettings,
    run_institutional_backtest,
)
from app.models.db_models import InstitutionalBacktestRun, InstitutionalBacktestTrade

router = APIRouter()


class ExecutionAssumptionsPayload(BaseModel):
    brokerage_bps: float = Field(default=2.0, ge=0.0, le=500.0)
    regulatory_bps: float = Field(default=1.0, ge=0.0, le=500.0)
    spread_bps: float = Field(default=3.0, ge=0.0, le=500.0)
    slippage_bps: float = Field(default=2.0, ge=0.0, le=500.0)
    market_impact_coeff_bps: float = Field(default=10.0, ge=0.0, le=500.0)
    max_adv_participation_pct: float = Field(default=0.05, gt=0.0, le=1.0)
    max_position_weight: float = Field(default=0.45, gt=0.0, le=1.0)
    allow_partial_fills: bool = True
    reject_on_illiquid: bool = False
    short_borrow_bps_annual: float = Field(default=150.0, ge=0.0, le=2000.0)
    adv_lookback_bars: int = Field(default=20, ge=5, le=120)


class WalkForwardPayload(BaseModel):
    enabled: bool = True
    mode: Literal["rolling", "expanding"] = "rolling"
    train_window_bars: int = Field(default=252, ge=40, le=1500)
    test_window_bars: int = Field(default=63, ge=15, le=500)
    purge_bars: int = Field(default=5, ge=0, le=60)
    embargo_bars: int = Field(default=5, ge=0, le=60)
    optimize_on_train: bool = True


class InstitutionalBacktestRequest(BaseModel):
    symbols: List[str] = Field(min_length=1, max_length=25)
    benchmark_symbol: str = "SPY"
    strategy_name: Literal[
        "probability_threshold",
        "universal_forecast",
        "momentum",
        "mean_reversion",
        "buy_and_hold",
        "equal_weight",
        "custom_allocation",
    ] = "momentum"
    strategy_version: str = "m8-v1.0"
    model_version: str = "causal-logistic-v1"
    direction_mode: Literal["long_only", "long_short"] = "long_only"
    rebalance_frequency: Literal["daily", "weekly", "monthly"] = "weekly"
    horizon: Literal["1D", "5D", "21D"] = "1D"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    initial_capital: float = Field(default=100000.0, ge=1000.0, le=1000000000.0)
    base_currency: str = Field(default="USD", min_length=3, max_length=8)
    custom_weights: Optional[Dict[str, float]] = None
    strategy_params: Dict[str, Any] = Field(default_factory=dict)
    execution: ExecutionAssumptionsPayload = Field(default_factory=ExecutionAssumptionsPayload)
    walk_forward: WalkForwardPayload = Field(default_factory=WalkForwardPayload)
    random_seed: int = Field(default=42, ge=0, le=999999)


class CompareBacktestsRequest(BaseModel):
    run_ids: List[str] = Field(min_length=2, max_length=6)


def _serialize_run_summary(row: InstitutionalBacktestRun) -> Dict[str, Any]:
    return {
        "run_id": row.run_id,
        "strategy_name": row.strategy_name,
        "strategy_version": row.strategy_version,
        "model_version": row.model_version,
        "symbols": json.loads(row.symbols_json),
        "benchmark_symbol": row.benchmark_symbol,
        "base_currency": row.base_currency,
        "rebalance_frequency": row.rebalance_frequency,
        "direction_mode": row.direction_mode,
        "horizon": row.horizon,
        "start_date": row.start_date,
        "end_date": row.end_date,
        "historical_cutoff": row.historical_cutoff,
        "initial_capital": row.initial_capital,
        "random_seed": row.random_seed,
        "status": row.status,
        "summary_metrics": json.loads(row.summary_metrics_json),
        "risk_metrics": json.loads(row.risk_metrics_json),
        "created_by": row.created_by,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def _serialize_trade(t: InstitutionalBacktestTrade) -> Dict[str, Any]:
    return {
        "trade_id": t.trade_id,
        "run_id": t.run_id,
        "signal_date": t.signal_date,
        "execution_date": t.execution_date,
        "symbol": t.symbol,
        "side": t.side,
        "requested_qty": t.requested_qty,
        "filled_qty": t.filled_qty,
        "status": t.status,
        "rejection_reason": t.rejection_reason,
        "decision_price_local": t.decision_price_local,
        "execution_price_local": t.execution_price_local,
        "fx_rate_to_base": t.fx_rate_to_base,
        "gross_notional_base": t.gross_notional_base,
        "brokerage_cost_base": t.brokerage_cost_base,
        "regulatory_cost_base": t.regulatory_cost_base,
        "spread_cost_base": t.spread_cost_base,
        "slippage_cost_base": t.slippage_cost_base,
        "market_impact_cost_base": t.market_impact_cost_base,
        "total_cost_base": t.total_cost_base,
        "adv_participation_pct": t.adv_participation_pct,
        "target_weight": t.target_weight,
        "realized_pnl_base": t.realized_pnl_base,
    }


@router.post("/run")
def execute_institutional_backtest(
    payload: InstitutionalBacktestRequest,
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Execute an institutional, point-in-time verified chronological backtest with realistic execution costs,
    liquidity caps, and walk-forward IS/OOS separation. Persists full run and trade fills to SQLite.
    """
    cfg = BacktestConfig(
        symbols=payload.symbols,
        benchmark_symbol=payload.benchmark_symbol,
        strategy_name=payload.strategy_name,
        strategy_version=payload.strategy_version,
        model_version=payload.model_version,
        direction_mode=payload.direction_mode,
        rebalance_frequency=payload.rebalance_frequency,
        horizon=payload.horizon,
        start_date=payload.start_date,
        end_date=payload.end_date,
        initial_capital=payload.initial_capital,
        base_currency=payload.base_currency.upper(),
        custom_weights=payload.custom_weights,
        strategy_params=payload.strategy_params,
        execution=ExecutionAssumptions(**payload.execution.model_dump()),
        walk_forward=WalkForwardSettings(**payload.walk_forward.model_dump()),
        random_seed=payload.random_seed,
        allow_synthetic_fixture=False,
    )

    try:
        result = run_institutional_backtest(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    run_row = InstitutionalBacktestRun(
        run_id=result["run_id"],
        strategy_name=result["strategy_name"],
        strategy_version=result["strategy_version"],
        model_version=result["model_version"],
        symbols_json=json.dumps(result["symbols"]),
        benchmark_symbol=result["benchmark_symbol"],
        base_currency=result["base_currency"],
        rebalance_frequency=result["rebalance_frequency"],
        direction_mode=result["direction_mode"],
        horizon=result["horizon"],
        start_date=result["start_date"],
        end_date=result["end_date"],
        historical_cutoff=result["historical_cutoff"],
        initial_capital=result["initial_capital"],
        random_seed=result["random_seed"],
        dataset_hashes_json=json.dumps(result["dataset_hashes"]),
        data_provenance_json=json.dumps(result["data_provenance"]),
        execution_assumptions_json=json.dumps(result["execution_assumptions"]),
        config_json=json.dumps(result["config_snapshot"]),
        status=result["status"],
        summary_metrics_json=json.dumps(result["summary_metrics"]),
        risk_metrics_json=json.dumps(result["risk_metrics"]),
        walk_forward_json=json.dumps(result["walk_forward"]),
        equity_curve_json=json.dumps(result["equity_curve"]),
        created_by=operator.actor,
    )
    db.add(run_row)

    for tr in result["trades"]:
        db.add(
            InstitutionalBacktestTrade(
                run_id=result["run_id"],
                signal_date=tr["signal_date"],
                execution_date=tr["execution_date"],
                symbol=tr["symbol"],
                side=tr["side"],
                requested_qty=tr["requested_qty"],
                filled_qty=tr["filled_qty"],
                status=tr["status"],
                rejection_reason=tr.get("rejection_reason"),
                decision_price_local=tr["decision_price_local"],
                execution_price_local=tr["execution_price_local"],
                fx_rate_to_base=tr["fx_rate_to_base"],
                gross_notional_base=tr["gross_notional_base"],
                brokerage_cost_base=tr["brokerage_cost_base"],
                regulatory_cost_base=tr["regulatory_cost_base"],
                spread_cost_base=tr["spread_cost_base"],
                slippage_cost_base=tr["slippage_cost_base"],
                market_impact_cost_base=tr["market_impact_cost_base"],
                total_cost_base=tr["total_cost_base"],
                adv_participation_pct=tr["adv_participation_pct"],
                target_weight=tr["target_weight"],
                realized_pnl_base=tr["realized_pnl_base"],
            )
        )

    db.commit()
    return result


@router.get("/runs")
def list_backtest_runs(
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    rows = (
        db.query(InstitutionalBacktestRun)
        .order_by(InstitutionalBacktestRun.created_at.desc())
        .limit(limit)
        .all()
    )
    return {"runs": [_serialize_run_summary(r) for r in rows], "count": len(rows)}


@router.get("/runs/{run_id}")
def get_backtest_run_detail(run_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    row = (
        db.query(InstitutionalBacktestRun)
        .filter(InstitutionalBacktestRun.run_id == run_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail=f"Backtest run '{run_id}' not found.")

    trades = (
        db.query(InstitutionalBacktestTrade)
        .filter(InstitutionalBacktestTrade.run_id == run_id)
        .order_by(InstitutionalBacktestTrade.execution_date.asc(), InstitutionalBacktestTrade.symbol.asc())
        .all()
    )
    base = _serialize_run_summary(row)
    base.update(
        {
            "dataset_hashes": json.loads(row.dataset_hashes_json),
            "data_provenance": json.loads(row.data_provenance_json),
            "execution_assumptions": json.loads(row.execution_assumptions_json),
            "config_snapshot": json.loads(row.config_json),
            "walk_forward": json.loads(row.walk_forward_json),
            "equity_curve": json.loads(row.equity_curve_json),
            "trades": [_serialize_trade(t) for t in trades],
            "simulation_disclaimer": (
                "Simulated historical performance under configured transaction-cost, slippage, and liquidity assumptions. "
                "Not actual live investment returns and not a guarantee of future performance."
            ),
        }
    )
    return base


@router.get("/runs/{run_id}/trades")
def get_backtest_run_trades(
    run_id: str,
    symbol: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(default=200, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    exists = (
        db.query(InstitutionalBacktestRun.run_id)
        .filter(InstitutionalBacktestRun.run_id == run_id)
        .first()
    )
    if exists is None:
        raise HTTPException(status_code=404, detail=f"Backtest run '{run_id}' not found.")

    q = db.query(InstitutionalBacktestTrade).filter(InstitutionalBacktestTrade.run_id == run_id)
    if symbol:
        q = q.filter(InstitutionalBacktestTrade.symbol == symbol.strip().upper())
    if status:
        q = q.filter(InstitutionalBacktestTrade.status == status.strip().upper())

    rows = q.order_by(InstitutionalBacktestTrade.execution_date.asc()).limit(limit).all()
    return {"run_id": run_id, "count": len(rows), "trades": [_serialize_trade(t) for t in rows]}


@router.get("/runs/{run_id}/performance")
def get_backtest_run_performance(run_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    row = (
        db.query(InstitutionalBacktestRun)
        .filter(InstitutionalBacktestRun.run_id == run_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail=f"Backtest run '{run_id}' not found.")

    return {
        "run_id": row.run_id,
        "strategy_name": row.strategy_name,
        "symbols": json.loads(row.symbols_json),
        "benchmark_symbol": row.benchmark_symbol,
        "base_currency": row.base_currency,
        "summary_metrics": json.loads(row.summary_metrics_json),
        "risk_metrics": json.loads(row.risk_metrics_json),
        "walk_forward": json.loads(row.walk_forward_json),
        "simulation_disclaimer": (
            "Simulated historical performance under configured transaction-cost, slippage, and liquidity assumptions. "
            "Not actual live investment returns and not a guarantee of future performance."
        ),
    }


@router.post("/compare")
def compare_backtest_runs(
    payload: CompareBacktestsRequest,
    _operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    rows = (
        db.query(InstitutionalBacktestRun)
        .filter(InstitutionalBacktestRun.run_id.in_(payload.run_ids))
        .all()
    )
    by_id = {r.run_id: r for r in rows}
    missing = [rid for rid in payload.run_ids if rid not in by_id]
    if missing:
        raise HTTPException(status_code=404, detail=f"Backtest run(s) not found: {missing}")

    comparisons: List[Dict[str, Any]] = []
    for rid in payload.run_ids:
        r = by_id[rid]
        perf = json.loads(r.summary_metrics_json)
        risk = json.loads(r.risk_metrics_json)
        wf = json.loads(r.walk_forward_json)
        comparisons.append(
            {
                "run_id": r.run_id,
                "strategy_name": r.strategy_name,
                "symbols": json.loads(r.symbols_json),
                "rebalance_frequency": r.rebalance_frequency,
                "direction_mode": r.direction_mode,
                "base_currency": r.base_currency,
                "total_return_pct": perf.get("total_return_pct", 0.0),
                "cagr_pct": perf.get("cagr_pct", 0.0),
                "sharpe_ratio": perf.get("sharpe_ratio", 0.0),
                "sortino_ratio": perf.get("sortino_ratio", 0.0),
                "max_drawdown_pct": perf.get("max_drawdown_pct", 0.0),
                "excess_return_pct": perf.get("excess_return_pct", 0.0),
                "information_ratio": perf.get("information_ratio", 0.0),
                "total_transaction_costs_base": perf.get("total_transaction_costs_base", 0.0),
                "historical_var_95_pct": risk.get("historical_var_95_pct", 0.0),
                "historical_cvar_95_pct": risk.get("historical_cvar_95_pct", 0.0),
                "oos_avg_sharpe": wf.get("out_of_sample_avg_sharpe", 0.0),
            }
        )

    best_sharpe = max(comparisons, key=lambda x: float(x["sharpe_ratio"]))
    return {
        "compared_count": len(comparisons),
        "leader_by_sharpe": best_sharpe["run_id"],
        "comparisons": comparisons,
        "simulation_disclaimer": (
            "Side-by-side comparison reflects historical simulation metrics only and does not represent guaranteed future alpha."
        ),
    }
