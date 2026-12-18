import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import OperatorContext, require_mlops_operator
from app.ml.asset_adapters import list_universal_adapters, load_adapted_asset_history, resolve_universal_adapter
from app.ml.global_equity_engine import (
    activate_global_equity_production_snapshot,
    get_active_production_pointer,
    get_cached_or_disk_global_equity_signal,
    get_global_equity_benchmarks,
    predict_global_equity,
)
from app.ml.llama_analyst import analyze_global_equity_with_local_llm, check_llama_status
from app.ml.pit_intelligence import (
    get_symbol_data_intelligence_report,
    ingest_pit_fundamental_records,
    ingest_pit_news_events,
    register_constituent_entries,
)
from app.ml.universal_forecast import generate_universal_multi_horizon_forecast
from app.models.db_models import (
    GlobalEquityBenchmarkSnapshot,
    GovernanceEvent,
    ModelRegistryEntry,
    UniversalForecastRecord,
)

router = APIRouter()


@router.get("/adapters")
def get_universal_adapters() -> Dict[str, Any]:
    """List supported multi-asset adapters with verified local coverage & forecast_ready audit flags."""
    items = list_universal_adapters()
    classes = sorted({item["asset_class"] for item in items})
    summary_by_class: Dict[str, Dict[str, int]] = {}
    for item in items:
        cls = item["asset_class"]
        if cls not in summary_by_class:
            summary_by_class[cls] = {"total": 0, "forecast_ready": 0}
        summary_by_class[cls]["total"] += 1
        if item.get("forecast_ready"):
            summary_by_class[cls]["forecast_ready"] += 1
    ready_cnt = sum(1 for i in items if i.get("forecast_ready"))
    return {
        "total_adapters": len(items),
        "forecast_ready_count": ready_cnt,
        "unavailable_count": len(items) - ready_cnt,
        "asset_classes": classes,
        "coverage_summary_by_class": summary_by_class,
        "adapters": items,
    }


@router.get("/forecast/{symbol}")
def get_universal_forecast(
    symbol: str,
    horizons: str = Query("1D,5D,1M,3M,6M,1Y", description="Comma-separated horizons (1D,5D,1M,3M,6M,1Y)"),
    log_store: bool = Query(True, description="Persist supported forecasts into the Universal Forecast Evaluation Store"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    h_list = [h.strip().upper() for h in horizons.split(",") if h.strip()]
    res = generate_universal_multi_horizon_forecast(symbol, horizons=h_list)

    if log_store:
        inst = res["instrument"]
        prov = res["provenance"]
        cutoff_dt = datetime.fromisoformat(prov["data_cutoff_utc"])
        stored_ids: Dict[str, str] = {}
        for hz in res["horizons"]:
            # Never store synthetic fallback or unsupported horizons in the production Evaluation Store
            if (
                not hz.get("supported")
                or prov.get("data_source") == "synthetic_fallback"
                or not hz.get("forecast_ready", True)
            ):
                continue
            existing = (
                db.query(UniversalForecastRecord)
                .filter(
                    UniversalForecastRecord.symbol == inst["symbol"],
                    UniversalForecastRecord.horizon_code == hz["horizon_code"],
                    UniversalForecastRecord.data_cutoff_timestamp == cutoff_dt,
                    UniversalForecastRecord.model_version == hz["model_version"],
                )
                .first()
            )
            if existing is not None:
                stored_ids[hz["horizon_code"]] = existing.forecast_id
                continue

            target_dt = datetime.fromisoformat(hz["target_date_utc"])
            ev = hz["evaluation"]
            rec = UniversalForecastRecord(
                symbol=inst["symbol"],
                asset_class=inst["asset_class"],
                horizon_code=hz["horizon_code"],
                horizon_sessions=int(hz["horizon_sessions"]),
                data_cutoff_timestamp=cutoff_dt,
                target_date=target_dt,
                model_version=hz["model_version"],
                dataset_hash=hz["training_data_hash"],
                regime_label=str(res["regime"].get("label", "Unknown")),
                last_close=float(hz["last_close"]),
                median_forecast_price=float(hz["median_forecast_price"]),
                interval_lower_price=float(hz["lower_interval_price"]),
                interval_upper_price=float(hz["upper_interval_price"]),
                prob_up=float(hz["prob_up"]),
                prob_down=float(hz["prob_down"]),
                prob_flat=float(hz["prob_flat"]),
                calibrated_exceed_hurdle_prob=float(hz["calibrated_exceed_hurdle_prob"]),
                expected_vol_pct=float(hz["expected_vol_pct"]),
                calibrator_brier=float(hz.get("stock_specific_eval", {}).get("brier_score") or hz.get("exchange_benchmark_eval", {}).get("brier_score") or ev["brier_score"]),
                calibrator_ece=float(hz.get("stock_specific_eval", {}).get("ece_score") or hz.get("exchange_benchmark_eval", {}).get("ece_score") or ev["ece_score"]),
                empirical_interval_coverage_pct=float(ev["empirical_interval_coverage_pct"]),
                abstention_status=str(hz["abstention_status"]),
            )
            db.add(rec)
            db.commit()
            db.refresh(rec)
            stored_ids[hz["horizon_code"]] = rec.forecast_id
        res["stored_forecast_ids"] = stored_ids

    return res


@router.get("/evaluations")
def list_universal_evaluations(
    symbol: Optional[str] = Query(None),
    asset_class: Optional[str] = Query(None),
    horizon_code: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Query the Forecast Evaluation Store and summarize realized accuracy, error, and interval coverage."""
    query = db.query(UniversalForecastRecord)
    if symbol:
        spec = resolve_universal_adapter(symbol)
        query = query.filter(UniversalForecastRecord.symbol == spec.canonical_symbol)
    if asset_class:
        query = query.filter(UniversalForecastRecord.asset_class == asset_class.lower().strip())
    if horizon_code:
        query = query.filter(UniversalForecastRecord.horizon_code == horizon_code.upper().strip())

    rows = query.order_by(UniversalForecastRecord.created_at.desc()).limit(limit).all()
    settled = [r for r in rows if r.settled_at is not None and r.actual_return is not None]

    summary: Dict[str, Any] = {
        "total_records": len(rows),
        "settled_records": len(settled),
        "mean_abs_error_pct": None,
        "rmse_pct": None,
        "directional_accuracy_pct": None,
        "interval_coverage_pct": None,
        "mean_brier_score": None,
    }
    if settled:
        errs = np.array([float(r.abs_error_pct or 0.0) for r in settled])
        covs = np.array([1.0 if r.within_interval else 0.0 for r in settled])
        briers = np.array([float(r.brier_contribution or 0.25) for r in settled])
        dirs = np.array([
            1.0 if ((r.calibrated_exceed_hurdle_prob >= 0.5 and (r.actual_direction or 0) == 1) or (r.calibrated_exceed_hurdle_prob < 0.5 and (r.actual_direction or 0) == 0)) else 0.0
            for r in settled
        ])
        summary["mean_abs_error_pct"] = round(float(np.mean(errs)), 3)
        summary["rmse_pct"] = round(float(np.sqrt(np.mean(errs ** 2))), 3)
        summary["directional_accuracy_pct"] = round(float(np.mean(dirs) * 100.0), 1)
        summary["interval_coverage_pct"] = round(float(np.mean(covs) * 100.0), 1)
        summary["mean_brier_score"] = round(float(np.mean(briers)), 4)

    records_out: List[Dict[str, Any]] = [
        {
            "forecast_id": r.forecast_id,
            "symbol": r.symbol,
            "asset_class": r.asset_class,
            "horizon_code": r.horizon_code,
            "horizon_sessions": r.horizon_sessions,
            "data_cutoff_timestamp": r.data_cutoff_timestamp.isoformat(),
            "target_date": r.target_date.isoformat(),
            "model_version": r.model_version,
            "regime_label": r.regime_label,
            "last_close": r.last_close,
            "median_forecast_price": r.median_forecast_price,
            "interval_lower_price": r.interval_lower_price,
            "interval_upper_price": r.interval_upper_price,
            "prob_up": r.prob_up,
            "prob_down": r.prob_down,
            "prob_flat": r.prob_flat,
            "expected_vol_pct": r.expected_vol_pct,
            "calibrator_brier": r.calibrator_brier,
            "calibrator_ece": r.calibrator_ece,
            "abstention_status": r.abstention_status,
            "actual_close": r.actual_close,
            "actual_return_pct": round(r.actual_return * 100.0, 2) if r.actual_return is not None else None,
            "abs_error_pct": r.abs_error_pct,
            "within_interval": r.within_interval,
            "brier_contribution": r.brier_contribution,
            "settled_at": r.settled_at.isoformat() if r.settled_at else None,
        }
        for r in rows
    ]

    return {"summary": summary, "records": records_out}


@router.post("/settle")
def settle_universal_forecasts(
    symbol: Optional[str] = Query(None),
    _operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Settle matured multi-horizon forecasts against realized market prices."""
    query = db.query(UniversalForecastRecord).filter(UniversalForecastRecord.settled_at.is_(None))
    if symbol:
        spec = resolve_universal_adapter(symbol)
        query = query.filter(UniversalForecastRecord.symbol == spec.canonical_symbol)

    pending = query.all()
    if not pending:
        return {"settled_count": 0, "message": "No unsettled universal forecasts pending."}

    cache: Dict[str, Any] = {}
    settled_count = 0
    for rec in pending:
        if rec.symbol not in cache:
            spec, df, _, snap = load_adapted_asset_history(rec.symbol, period="5y")
            cache[rec.symbol] = (spec, df, snap)
        spec, df, snap = cache[rec.symbol]
        if not snap.integrity_passed or snap.data_source == "synthetic_fallback" or df.empty:
            continue

        cutoff_dt = pd.Timestamp(rec.data_cutoff_timestamp).tz_localize(None).normalize()
        future_rows = df.loc[df.index > cutoff_dt]
        if len(future_rows) >= rec.horizon_sessions:
            actual_close = float(future_rows["Close"].iloc[rec.horizon_sessions - 1])
            actual_ret = (actual_close / max(1e-8, rec.last_close)) - 1.0
            pred_ret = (rec.median_forecast_price / max(1e-8, rec.last_close)) - 1.0
            abs_err_pct = abs(actual_ret - pred_ret) * 100.0
            actual_dir = 1 if actual_ret > 0.0 else 0
            within = rec.interval_lower_price <= actual_close <= rec.interval_upper_price

            rec.actual_close = round(actual_close, 4)
            rec.actual_return = round(actual_ret, 6)
            rec.actual_direction = actual_dir
            rec.abs_error_pct = round(abs_err_pct, 3)
            rec.within_interval = bool(within)
            rec.brier_contribution = round((rec.calibrated_exceed_hurdle_prob - actual_dir) ** 2, 5)
            rec.settled_at = datetime.now(timezone.utc)
            settled_count += 1

    db.commit()
    return {
        "settled_count": settled_count,
        "message": f"Settled {settled_count} universal forecast record(s).",
    }


@router.get("/global-equity/forecast/{symbol}")
def get_global_equity_forecast(
    symbol: str,
    horizons: str = Query("1D,5D,1M,3M,6M,1Y", description="Comma-separated horizons (1D,5D,1M,3M,6M,1Y)"),
    log_store: bool = Query(True, description="Persist supported forecasts into the Forecast Evaluation Store"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Universal Global Equity Intelligence Engine forecast using a single shared multi-stock ensemble per horizon,
    paired with stock-specific probability calibration, exchange identification, regime detection, and tail risk analytics.
    """
    h_list = [h.strip().upper() for h in horizons.split(",") if h.strip()]
    res = predict_global_equity(symbol, horizons=h_list, db=db)

    if log_store:
        inst = res["instrument"]
        prov = res["provenance"]
        cutoff_dt = datetime.fromisoformat(prov["data_cutoff_utc"])
        stored_ids: Dict[str, str] = {}
        for hz in res["horizons"]:
            if (
                not hz.get("supported")
                or prov.get("data_source") == "synthetic_fallback"
                or not hz.get("forecast_ready", True)
            ):
                continue
            existing = (
                db.query(UniversalForecastRecord)
                .filter(
                    UniversalForecastRecord.symbol == inst["symbol"],
                    UniversalForecastRecord.horizon_code == hz["horizon_code"],
                    UniversalForecastRecord.data_cutoff_timestamp == cutoff_dt,
                    UniversalForecastRecord.model_version == hz["model_version"],
                )
                .first()
            )
            if existing is not None:
                stored_ids[hz["horizon_code"]] = existing.forecast_id
                continue

            target_dt = datetime.fromisoformat(hz["target_date_utc"])
            ev = hz["evaluation"]
            rec = UniversalForecastRecord(
                symbol=inst["symbol"],
                asset_class=inst["asset_class"],
                horizon_code=hz["horizon_code"],
                horizon_sessions=int(hz["horizon_sessions"]),
                data_cutoff_timestamp=cutoff_dt,
                target_date=target_dt,
                model_version=hz["model_version"],
                dataset_hash=hz["training_data_hash"],
                regime_label=str(res["regime"].get("label", "Unknown")),
                last_close=float(hz["last_close"]),
                median_forecast_price=float(hz["median_forecast_price"]),
                interval_lower_price=float(hz["lower_interval_price"]),
                interval_upper_price=float(hz["upper_interval_price"]),
                prob_up=float(hz["prob_up"]),
                prob_down=float(hz["prob_down"]),
                prob_flat=float(hz["prob_flat"]),
                calibrated_exceed_hurdle_prob=float(hz["calibrated_exceed_hurdle_prob"]),
                expected_vol_pct=float(hz["expected_vol_pct"]),
                calibrator_brier=float(hz.get("stock_specific_eval", {}).get("brier_score") or hz.get("exchange_benchmark_eval", {}).get("brier_score") or ev["brier_score"]),
                calibrator_ece=float(hz.get("stock_specific_eval", {}).get("ece_score") or hz.get("exchange_benchmark_eval", {}).get("ece_score") or ev["ece_score"]),
                empirical_interval_coverage_pct=float(ev["empirical_interval_coverage_pct"]),
                abstention_status=str(hz["abstention_status"]),
            )
            db.add(rec)
            db.commit()
            db.refresh(rec)
            stored_ids[hz["horizon_code"]] = rec.forecast_id
        res["stored_forecast_ids"] = stored_ids

    return res


@router.get("/global-equity/benchmarks")
def get_global_equity_segmented_benchmarks(
    horizons: str = Query("1D,5D,1M,3M", description="Comma-separated horizons to benchmark"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Return honest, purged walk-forward OOS directional accuracy and Brier benchmarks
    segmented separately by Exchange (NSE, BSE, US), Stock, and Horizon vs the 80% target.
    """
    h_list = [h.strip().upper() for h in horizons.split(",") if h.strip()]
    return get_global_equity_benchmarks(horizons=h_list, force_retrain=False, db=db)


def _sync_global_equity_registry_champions(
    db: Session,
    bm: Dict[str, Any],
    snapshot_id: str,
    actor: str,
    action: str = "PROMOTE",
) -> None:
    u_hash = str(bm.get("universe_hash", "unknown"))
    now_utc = datetime.now(timezone.utc)
    for hc, hv in (bm.get("by_horizon") or {}).items():
        if not hv.get("supported"):
            continue
        reg_ticker = f"GLOBAL_EQUITY_{hc}"
        db.query(ModelRegistryEntry).filter(
            ModelRegistryEntry.ticker == reg_ticker,
            ModelRegistryEntry.stage == "CHAMPION",
        ).update({"stage": "ARCHIVED"})
        ov = hv.get("overall") or {}
        entry = ModelRegistryEntry(
            ticker=reg_ticker,
            model_version=f"{hv.get('model_version', f'global-shared-v2-{hc}')}-{u_hash[:6]}",
            model_family="SharedMultiStockEnsemble (XGB+HGB+RF+LR+PyTorchNN)",
            stage="CHAMPION",
            dataset_hash=u_hash,
            config_hash=snapshot_id[:16],
            config_json=json.dumps({"horizon": hc, "calibration": hv.get("calibration_method"), "snapshot_id": snapshot_id}),
            artifact_path=str(bm.get("by_horizon", {}).get(hc, {}).get("artifact_path") or f"global_{u_hash}_{hc}.pkl"),
            brier_score=float(ov.get("brier_score") or 0.25),
            ece_score=float(ov.get("ece_score") or 0.05),
            log_loss=float(ov.get("log_loss") or 0.69),
            roc_auc=float(ov.get("roc_auc") or 0.5),
            accuracy=float((ov.get("directional_accuracy_pct") or 50.0) / 100.0),
            sharpe_ratio=0.0,
            psi_score=0.0,
            training_duration_sec=0.0,
            component_metrics_json=json.dumps(hv.get("model_comparison", {})),
            promoted_at=now_utc,
        )
        db.add(entry)
    db.add(
        GovernanceEvent(
            ticker="GLOBAL_EQUITY",
            action=action,
            model_version=str((bm.get("by_horizon", {}).get(bm.get("primary_horizon") or "1D", {}) or {}).get("model_version", "global-shared-v2")),
            previous_stage="ACTIVE",
            new_stage="CHAMPION",
            rationale=f"Promoted Global Shared Equity production snapshot {snapshot_id} (universe {u_hash}).",
            actor=actor,
        )
    )


@router.post("/global-equity/retrain")
def retrain_global_equity_engine(
    horizons: str = Query("1D,5D,1M,3M", description="Comma-separated horizons to retrain"),
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Operator-protected endpoint to rebuild the shared equity pool, persist disk artifacts, and promote an immutable governance snapshot."""
    h_list = [h.strip().upper() for h in horizons.split(",") if h.strip()]
    bm = get_global_equity_benchmarks(horizons=h_list, force_retrain=True, db=db)
    prim_h = bm.get("primary_horizon") or "1D"
    m_ver = (bm.get("by_horizon", {}).get(prim_h, {}) or {}).get("model_version", "global-shared-v2")
    model_comp = {hc: hv.get("model_comparison", {}) for hc, hv in bm.get("by_horizon", {}).items() if hv.get("supported")}
    snap = GlobalEquityBenchmarkSnapshot(
        model_version=str(m_ver),
        universe_hash=str(bm["universe_hash"]),
        stock_count=int(len(bm["universe_stocks"])),
        horizons_json=json.dumps(h_list),
        universe_manifest_json=json.dumps(bm.get("universe_manifest", {})),
        holdout_metrics_json=json.dumps({"overall_oos": bm["overall_oos"], "by_exchange_oos": bm["by_exchange_oos"], "aligned": bm.get("aligned_window_comparison", {})}),
        model_comparison_json=json.dumps(model_comp),
        created_by=operator.actor,
    )
    db.add(snap)
    db.commit()
    db.refresh(snap)

    _sync_global_equity_registry_champions(db, bm, snapshot_id=snap.snapshot_id, actor=operator.actor, action="PROMOTE")
    db.commit()

    ptr = activate_global_equity_production_snapshot(
        snapshot_id=snap.snapshot_id,
        universe_hash=str(bm["universe_hash"]),
        model_version=str(m_ver),
        horizons=[hc for hc, hv in bm.get("by_horizon", {}).items() if hv.get("supported")],
        actor=operator.actor,
        action="PROMOTE",
    )
    bm["snapshot_id"] = snap.snapshot_id
    bm["active_production"] = ptr
    return bm


@router.get("/global-equity/monitoring")
def get_global_equity_live_monitoring(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Compare live settled predictions against untouched holdout benchmarks and surface active production artifacts & snapshots."""
    bm = get_global_equity_benchmarks(horizons=["1D", "5D", "1M"], force_retrain=False, db=db)
    live_rows = (
        db.query(UniversalForecastRecord)
        .filter(UniversalForecastRecord.model_version.like("global-shared-%"))
        .order_by(UniversalForecastRecord.created_at.desc())
        .limit(200)
        .all()
    )
    settled = [r for r in live_rows if r.settled_at is not None and r.actual_direction is not None]
    live_acc = None
    live_brier = None
    if settled:
        dirs = [
            1.0 if ((r.calibrated_exceed_hurdle_prob >= 0.5 and r.actual_direction == 1) or (r.calibrated_exceed_hurdle_prob < 0.5 and r.actual_direction == 0)) else 0.0
            for r in settled
        ]
        live_acc = round(float(np.mean(dirs) * 100.0), 2)
        live_brier = round(float(np.mean([float(r.brier_contribution or 0.25) for r in settled])), 4)

    holdout_acc = bm.get("overall_oos", {}).get("directional_accuracy_pct")
    degradation_alert = bool(live_acc is not None and holdout_acc is not None and (holdout_acc - live_acc) >= 8.0 and len(settled) >= 15)

    snapshots = (
        db.query(GlobalEquityBenchmarkSnapshot)
        .order_by(GlobalEquityBenchmarkSnapshot.created_at.desc())
        .limit(10)
        .all()
    )
    return {
        "live_predictions_count": len(live_rows),
        "live_settled_count": len(settled),
        "live_directional_accuracy_pct": live_acc,
        "live_brier_score": live_brier,
        "holdout_primary_accuracy_pct": holdout_acc,
        "degradation_alert": degradation_alert,
        "active_production": get_active_production_pointer(),
        "snapshots": [
            {
                "snapshot_id": s.snapshot_id,
                "model_version": s.model_version,
                "universe_hash": s.universe_hash,
                "stock_count": s.stock_count,
                "created_by": s.created_by,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
            for s in snapshots
        ],
    }


@router.post("/global-equity/rollback/{snapshot_id}")
def rollback_global_equity_snapshot(
    snapshot_id: str,
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Operator-protected governance rollback to a prior immutable GlobalEquityBenchmarkSnapshot."""
    snap = (
        db.query(GlobalEquityBenchmarkSnapshot)
        .filter(GlobalEquityBenchmarkSnapshot.snapshot_id == snapshot_id)
        .first()
    )
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Benchmark snapshot '{snapshot_id}' not found.")

    snap_horizons = json.loads(snap.horizons_json) if snap.horizons_json else ["1D", "5D", "1M", "3M"]
    ptr = activate_global_equity_production_snapshot(
        snapshot_id=snap.snapshot_id,
        universe_hash=snap.universe_hash,
        model_version=snap.model_version,
        horizons=snap_horizons,
        actor=operator.actor,
        action="ROLLBACK",
    )

    ev = GovernanceEvent(
        ticker="GLOBAL_EQUITY",
        action="ROLLBACK",
        model_version=snap.model_version,
        previous_stage="ACTIVE",
        new_stage="ROLLED_BACK",
        rationale=f"Rolled back global equity production pointer to snapshot {snap.snapshot_id} (universe {snap.universe_hash}).",
        actor=operator.actor,
    )
    db.add(ev)
    db.commit()
    return {
        "rolled_back": True,
        "snapshot_id": snap.snapshot_id,
        "model_version": snap.model_version,
        "universe_hash": snap.universe_hash,
        "active_production": ptr,
        "event_id": ev.event_id,
        "actor": operator.actor,
    }


class PITFundamentalBatchRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(default_factory=list)
    dataset_version: str = Field(default="pit_v1")


class PITNewsBatchRequest(BaseModel):
    events: List[Dict[str, Any]] = Field(default_factory=list)
    dataset_version: str = Field(default="pit_v1")


class ConstituentBatchRequest(BaseModel):
    entries: List[Dict[str, Any]] = Field(default_factory=list)


class AutonomousConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    interval_minutes: Optional[int] = Field(default=None, ge=5, le=1440)
    max_model_age_hours: Optional[float] = Field(default=None, ge=1.0, le=168.0)


@router.get("/global-equity/autonomous/status")
def get_autonomous_training_status() -> Dict[str, Any]:
    """Inspect the autonomous self-training, audit-settlement, and gated-promotion daemon status."""
    from app.ml.autonomous_trainer import autonomous_coordinator

    return autonomous_coordinator.get_status()


@router.post("/global-equity/autonomous/trigger")
def trigger_autonomous_training_cycle(
    force_retrain: bool = Query(False, description="Force full Global Equity + watchlist retrain cycle"),
    horizons: str = Query("1D,5D,1M,3M", description="Comma-separated horizons for autonomous cycle"),
    operator: OperatorContext = Depends(require_mlops_operator),
) -> Dict[str, Any]:
    """Operator-protected immediate trigger for an autonomous settlement + training + gated-promotion cycle."""
    from app.ml.autonomous_trainer import autonomous_coordinator

    h_list = [h.strip().upper() for h in horizons.split(",") if h.strip()]
    res = autonomous_coordinator.run_cycle_once(force_retrain=force_retrain, horizons=h_list)
    res["triggered_by"] = operator.actor
    return res


@router.post("/global-equity/autonomous/config")
def configure_autonomous_training(
    payload: AutonomousConfigRequest,
    operator: OperatorContext = Depends(require_mlops_operator),
) -> Dict[str, Any]:
    """Toggle autonomous background auto-training or adjust refresh intervals."""
    from app.ml.autonomous_trainer import autonomous_coordinator

    st = autonomous_coordinator.set_config(
        enabled=payload.enabled,
        interval_minutes=payload.interval_minutes,
        max_model_age_hours=payload.max_model_age_hours,
    )
    st["updated_by"] = operator.actor
    return st


class GlobalEquityLLMExplainRequest(BaseModel):
    question: Optional[str] = None
    horizons: str = Field(default="1D,5D,1M,3M")
    model_name: Optional[str] = None
    ollama_url: Optional[str] = None


@router.post("/global-equity/explain/{symbol}")
def explain_global_equity_with_local_llm(
    symbol: str,
    payload: GlobalEquityLLMExplainRequest | None = None,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Link the Shared Global Multi-Stock Equity Engine + PIT Data Intelligence directly with local Ollama LLM,
    returning grounded multi-horizon reasoning with strict numeric hallucination verification.
    """
    req = payload or GlobalEquityLLMExplainRequest()
    h_list = [h.strip().upper() for h in req.horizons.split(",") if h.strip()]
    forecast_res = get_cached_or_disk_global_equity_signal(symbol, horizons=h_list, db=db)
    if forecast_res is None:
        forecast_res = predict_global_equity(symbol, horizons=h_list, db=db)

    canon_sym = forecast_res.get("instrument", {}).get("symbol", symbol.upper().strip())
    try:
        data_intel = get_symbol_data_intelligence_report(db, symbol=canon_sym)
    except Exception:
        data_intel = None

    bm = None
    try:
        bm = get_global_equity_benchmarks(horizons=h_list, force_retrain=False, db=db)
    except Exception:
        bm = None

    out = analyze_global_equity_with_local_llm(
        symbol=canon_sym,
        forecast_payload=forecast_res,
        data_intel=data_intel,
        benchmarks=bm,
        user_question=req.question,
        model_name=req.model_name,
        ollama_url=req.ollama_url,
    )
    out["llama_status"] = check_llama_status(req.ollama_url)
    return out


@router.get("/data-intelligence/{symbol}")
def get_symbol_data_intelligence(
    symbol: str,
    as_of_utc: Optional[str] = Query(None, description="ISO-8601 UTC cutoff to audit historical point-in-time state"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Return Point-in-Time Fundamental filings (restatement-safe), timestamped News sentiment timeline,
    historical constituent status, and overall Data Quality Score strictly at or before `as_of_utc`.
    """
    try:
        return get_symbol_data_intelligence_report(db, symbol=symbol, as_of_utc=as_of_utc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/data-intelligence/fundamentals")
def ingest_pit_fundamentals(
    payload: PITFundamentalBatchRequest,
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Operator-protected ingestion of verified Point-in-Time quarterly fundamentals and restatements."""
    res = ingest_pit_fundamental_records(db, payload.records, dataset_version=payload.dataset_version)
    res["ingested_by"] = operator.actor
    return res


@router.post("/data-intelligence/news")
def ingest_pit_news(
    payload: PITNewsBatchRequest,
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Operator-protected ingestion of timestamped corporate/regulatory/macro news events."""
    res = ingest_pit_news_events(db, payload.events, dataset_version=payload.dataset_version)
    res["ingested_by"] = operator.actor
    return res


@router.post("/data-intelligence/constituents")
def ingest_constituent_history(
    payload: ConstituentBatchRequest,
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Operator-protected registration of historical index constituent intervals and delisted flags."""
    count = register_constituent_entries(db, payload.entries)
    return {"inserted_entries": count, "ingested_by": operator.actor}
