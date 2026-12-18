import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.config import ARTIFACTS_DIR
from app.core.database import get_db
from app.core.security import OperatorContext, require_mlops_operator
from app.ml.backtest import run_walk_forward_backtest
from app.ml.data_pipeline import (
    fetch_cross_asset_context,
    fetch_market_data,
    infer_currency,
    infer_exchange,
    sanitize_ticker_for_filename,
)
from app.ml.drift import analyze_feature_drift
from app.ml.features import build_features
from app.ml.global_equity_engine import get_cached_or_disk_global_equity_signal
from app.ml.llama_analyst import (
    analyze_graph_with_llama,
    check_llama_status,
    extract_chart_geometry,
)
from app.ml.market_intelligence import (
    evaluate_book_logic,
    fetch_50y_history,
    fetch_news_and_current_affairs,
)
from app.ml.models import generate_live_prediction, train_walk_forward_bundle
from app.ml.pit_intelligence import get_symbol_data_intelligence_report
from app.ml.symbol_search import normalize_ticker_input
from app.models.db_models import GovernanceEvent, ModelRegistryEntry
from app.models.schemas import (
    ChallengerTrainRequest,
    FeatureDriftResponse,
    LlamaAnalysisRequest,
    LlamaAnalysisResponse,
    LlamaStatusResponse,
    ModelOverviewItem,
    RegistryEntryOut,
)

router = APIRouter()


def _to_registry_out(r: ModelRegistryEntry) -> RegistryEntryOut:
    return RegistryEntryOut(
        version_id=r.version_id,
        ticker=r.ticker,
        model_version=r.model_version,
        model_family=r.model_family,
        stage=r.stage,
        dataset_hash=r.dataset_hash,
        config_hash=r.config_hash,
        config=json.loads(r.config_json) if r.config_json else {},
        brier_score=r.brier_score,
        ece_score=r.ece_score,
        log_loss=r.log_loss,
        roc_auc=r.roc_auc,
        accuracy=r.accuracy,
        sharpe_ratio=r.sharpe_ratio,
        psi_score=r.psi_score,
        training_duration_sec=r.training_duration_sec,
        component_metrics=json.loads(r.component_metrics_json) if r.component_metrics_json else {},
        created_at=r.created_at,
        promoted_at=r.promoted_at,
    )


def _ensure_champion_registered(ticker: str, db: Session) -> None:
    existing_champ = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.ticker == ticker, ModelRegistryEntry.stage == "CHAMPION")
        .first()
    )
    if existing_champ is not None:
        gov_count = db.query(GovernanceEvent).filter(GovernanceEvent.ticker == ticker).count()
        if gov_count == 0:
            db.add(
                GovernanceEvent(
                    ticker=ticker,
                    action="REGISTER",
                    model_version=existing_champ.model_version,
                    previous_stage=None,
                    new_stage="CHAMPION",
                    rationale="Baseline Champion synced to Governance Ledger.",
                    actor="mlops-bootstrap",
                )
            )
            db.commit()
        return

    count = db.query(ModelRegistryEntry).filter(ModelRegistryEntry.ticker == ticker).count()
    if count > 0:
        return

    bundle = train_walk_forward_bundle(ticker)
    bt = run_walk_forward_backtest(bundle)
    safe_name = sanitize_ticker_for_filename(ticker)
    artifact_file = ARTIFACTS_DIR / f"{safe_name}_{bundle.dataset_hash}_{bundle.config_hash}.pkl"

    entry = ModelRegistryEntry(
        ticker=ticker,
        model_version=bundle.model_version,
        model_family=bundle.model_family,
        stage="CHAMPION",
        dataset_hash=bundle.dataset_hash,
        config_hash=bundle.config_hash,
        config_json=json.dumps(bundle.config),
        artifact_path=str(artifact_file),
        brier_score=bundle.metrics["brier_score"],
        ece_score=bundle.metrics.get("ece_score", 0.0),
        log_loss=bundle.metrics["log_loss"],
        roc_auc=bundle.metrics["roc_auc"],
        accuracy=bundle.metrics["accuracy"],
        sharpe_ratio=bt["sharpe_ratio"],
        psi_score=bundle.psi_score,
        training_duration_sec=bundle.training_duration_sec,
        component_metrics_json=json.dumps(bundle.component_metrics),
        promoted_at=datetime.now(timezone.utc),
    )
    db.add(entry)
    db.add(
        GovernanceEvent(
            ticker=ticker,
            action="REGISTER",
            model_version=bundle.model_version,
            previous_stage=None,
            new_stage="CHAMPION",
            rationale="Initial baseline Champion registered.",
            actor="mlops-bootstrap",
        )
    )
    db.commit()


_OVERVIEW_LOCK = threading.Lock()
_OVERVIEW_CACHE: Dict[Tuple[str, str], Tuple[float, List[ModelOverviewItem]]] = {}
_CHAMPION_PKL_CACHE: Dict[Tuple[str, int], Any] = {}
_OVERVIEW_TTL_SECONDS = 60.0


def _build_single_overview_item(c_meta: Dict[str, Any]) -> ModelOverviewItem | None:
    import pickle
    from pathlib import Path
    from app.ml.features import FEATURE_COLUMNS

    ticker = c_meta["ticker"]
    ex = c_meta["exchange"]
    ccy_code, ccy_sym = infer_currency(ticker)
    bundle_override = None
    art_path = Path(str(c_meta["artifact_path"] or ""))
    if art_path.exists():
        try:
            mtime_ns = art_path.stat().st_mtime_ns
            pkl_key = (str(art_path), mtime_ns)
            loaded = _CHAMPION_PKL_CACHE.get(pkl_key)
            if loaded is None:
                with open(art_path, "rb") as f:
                    loaded = pickle.load(f)
                _CHAMPION_PKL_CACHE[pkl_key] = loaded
            trained_cols = list(getattr(loaded.xgb_model, "feature_names_in_", []))
            if (
                hasattr(loaded, "gru_model")
                and hasattr(loaded, "q_reg_p50")
                and loaded.q_reg_p50 is not None
                and getattr(getattr(loaded, "calibrator", None), "cal_version", None) in ("v2", "v3")
                and trained_cols == FEATURE_COLUMNS
            ):
                bundle_override = loaded
        except Exception:
            bundle_override = None

    if bundle_override is None:
        # Avoid blocking GET /models/overview by retraining dozens of stale champions sequentially.
        return None

    try:
        pred = generate_live_prediction(ticker, bundle_override=bundle_override)
        tf = pred["tomorrow_facts"]
        return ModelOverviewItem(
            ticker=ticker,
            exchange=ex,
            currency_code=ccy_code,
            currency_symbol=ccy_sym,
            model_version=c_meta["model_version"],
            model_family=c_meta["model_family"],
            stage=c_meta["stage"],
            brier_score=c_meta["brier_score"],
            ece_score=c_meta["ece_score"],
            roc_auc=c_meta["roc_auc"],
            accuracy=c_meta["accuracy"],
            sharpe_ratio=c_meta["sharpe_ratio"],
            psi_score=c_meta["psi_score"],
            last_close=pred["last_close"],
            calibrated_probability=pred["calibrated_probability"],
            signal_label=pred["signal_label"],
            predicted_high_price=tf["predicted_high_price"],
            predicted_low_price=tf["predicted_low_price"],
            expected_median_price=tf["expected_median_price"],
            promoted_at=c_meta["promoted_at"],
        )
    except Exception:
        return None


@router.get("/models/overview", response_model=List[ModelOverviewItem])
def get_all_models_overview(
    exchange: str | None = None,
    db: Session = Depends(get_db),
):
    """
    Return all registered Champion models (including all Indian NSE/BSE & US models)
    with live Tomorrow predictions, currency symbols, and validation metrics.
    """
    champs = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.stage == "CHAMPION")
        .order_by(ModelRegistryEntry.promoted_at.desc(), ModelRegistryEntry.ticker.asc())
        .all()
    )

    ex_filter = (exchange or "ALL").upper().strip()
    seen_tickers = set()
    targets: List[Dict[str, Any]] = []
    for c in champs:
        tkr = str(c.ticker or "").strip()
        if not tkr or tkr.startswith("GLOBAL_EQUITY_") or "SharedMultiStock" in str(c.model_family or ""):
            continue
        if tkr in seen_tickers:
            continue
        seen_tickers.add(tkr)
        ex = infer_exchange(tkr)
        if ex_filter != "ALL" and ex != ex_filter:
            continue
        targets.append(
            {
                "ticker": tkr,
                "exchange": ex,
                "artifact_path": c.artifact_path,
                "model_version": c.model_version,
                "model_family": c.model_family,
                "stage": c.stage,
                "brier_score": c.brier_score,
                "ece_score": c.ece_score,
                "roc_auc": c.roc_auc,
                "accuracy": c.accuracy,
                "sharpe_ratio": c.sharpe_ratio,
                "psi_score": c.psi_score,
                "promoted_at": c.promoted_at,
            }
        )

    targets.sort(key=lambda r: r["ticker"])
    sig = "|".join(f"{r['ticker']}:{r['model_version']}" for r in targets)
    cache_key = (ex_filter, sig)
    now = time.monotonic()
    with _OVERVIEW_LOCK:
        cached = _OVERVIEW_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _OVERVIEW_TTL_SECONDS:
            return cached[1]

    if not targets:
        return []

    max_workers = min(4, len(targets))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_build_single_overview_item, targets))

    items = [item for item in results if item is not None]
    with _OVERVIEW_LOCK:
        _OVERVIEW_CACHE[cache_key] = (time.monotonic(), items)
    return items


@router.get("/registry/{ticker}", response_model=List[RegistryEntryOut])
def get_model_registry(ticker: str, db: Session = Depends(get_db)):
    clean_ticker = normalize_ticker_input(ticker)
    _ensure_champion_registered(clean_ticker, db)
    rows = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.ticker == clean_ticker)
        .order_by(ModelRegistryEntry.created_at.desc())
        .all()
    )
    return [_to_registry_out(r) for r in rows]


def _evaluate_promotion_gate(
    candidate_brier: float,
    candidate_ece: float,
    candidate_auc: float,
    candidate_psi: float,
    current_champ: ModelRegistryEntry | None,
    candidate_version_id: str | None = None,
    lr_brier: float | None = None,
) -> tuple[bool, List[str]]:
    """Enforce statistical quality, drift, and baseline/champion improvement gates before promotion."""
    reasons: List[str] = []
    if candidate_auc < 0.48:
        reasons.append(f"ROC-AUC {candidate_auc:.3f} below 0.480 minimum gate")
    if candidate_psi >= 0.25:
        reasons.append(f"PSI {candidate_psi:.3f} >= 0.250 severe drift ceiling")
    if candidate_ece > 0.12:
        reasons.append(f"ECE {candidate_ece:.4f} > 0.1200 calibration error ceiling")
    if lr_brier is not None and candidate_brier > lr_brier + 0.005:
        reasons.append(f"Brier {candidate_brier:.4f} fails logistic baseline ({lr_brier:.4f})")
    if current_champ is not None and current_champ.version_id != candidate_version_id:
        if candidate_brier > current_champ.brier_score:
            reasons.append(
                f"Brier {candidate_brier:.4f} does not beat active Champion ({current_champ.brier_score:.4f})"
            )
        if candidate_ece > (current_champ.ece_score or 0.0) + 0.015:
            reasons.append(
                f"ECE {candidate_ece:.4f} degrades Champion ECE ({(current_champ.ece_score or 0.0):.4f}) by >0.015"
            )
    return len(reasons) == 0, reasons


@router.post("/train-challenger/{ticker}", response_model=RegistryEntryOut)
def train_challenger(
    ticker: str,
    req: ChallengerTrainRequest,
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
):
    clean_ticker = normalize_ticker_input(ticker)
    _ensure_champion_registered(clean_ticker, db)

    custom_cfg = {
        "xgb_max_depth": req.xgb_max_depth,
        "gru_epochs": req.gru_epochs,
        "embargo_days": req.embargo_days,
        "weights": {
            "xgb": req.xgb_weight,
            "hgb": req.hgb_weight,
            "gru": req.gru_weight,
        },
    }
    bundle = train_walk_forward_bundle(clean_ticker, force_retrain=True, custom_config=custom_cfg)
    bt = run_walk_forward_backtest(bundle)
    safe_name = sanitize_ticker_for_filename(clean_ticker)
    artifact_file = ARTIFACTS_DIR / f"{safe_name}_{bundle.dataset_hash}_{bundle.config_hash}.pkl"

    current_champ = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.ticker == clean_ticker, ModelRegistryEntry.stage == "CHAMPION")
        .first()
    )

    lr_brier = bundle.baseline_benchmarks.get("logistic_regression", {}).get("brier_score")
    gate_ok, gate_reasons = _evaluate_promotion_gate(
        candidate_brier=float(bundle.metrics["brier_score"]),
        candidate_ece=float(bundle.metrics.get("ece_score", 0.0)),
        candidate_auc=float(bundle.metrics["roc_auc"]),
        candidate_psi=float(bundle.psi_score),
        current_champ=current_champ,
        lr_brier=lr_brier,
    )
    promote = bool(req.auto_promote_if_better and gate_ok)
    if promote and current_champ is not None:
        current_champ.stage = "ARCHIVED"

    now = datetime.now(timezone.utc)
    entry = ModelRegistryEntry(
        ticker=clean_ticker,
        model_version=bundle.model_version,
        model_family=bundle.model_family,
        stage="CHAMPION" if promote else "CHALLENGER",
        dataset_hash=bundle.dataset_hash,
        config_hash=bundle.config_hash,
        config_json=json.dumps(bundle.config),
        artifact_path=str(artifact_file),
        brier_score=bundle.metrics["brier_score"],
        ece_score=bundle.metrics.get("ece_score", 0.0),
        log_loss=bundle.metrics["log_loss"],
        roc_auc=bundle.metrics["roc_auc"],
        accuracy=bundle.metrics["accuracy"],
        sharpe_ratio=bt["sharpe_ratio"],
        psi_score=bundle.psi_score,
        training_duration_sec=bundle.training_duration_sec,
        component_metrics_json=json.dumps(bundle.component_metrics),
        promoted_at=now if promote else None,
    )
    db.add(entry)
    gate_note = "Gate passed" if gate_ok else f"Retained as CHALLENGER ({'; '.join(gate_reasons)})"
    db.add(
        GovernanceEvent(
            ticker=clean_ticker,
            action="TRAIN_CHALLENGER",
            model_version=bundle.model_version,
            previous_stage="NONE",
            new_stage=entry.stage,
            rationale=f"Challenger trained (Brier={bundle.metrics['brier_score']:.4f}, AUC={bundle.metrics['roc_auc']:.3f}). {gate_note}.",
            actor=f"{operator.actor} ({operator.role})",
        )
    )
    db.commit()
    db.refresh(entry)
    return _to_registry_out(entry)


@router.post("/promote/{version_id}", response_model=RegistryEntryOut)
def promote_model_version(
    version_id: str,
    override_gate: bool = Query(False, description="Admin-only emergency promotion override"),
    override_reason: str = Query("", description="Required audit justification when overriding gate"),
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
):
    target = db.query(ModelRegistryEntry).filter(ModelRegistryEntry.version_id == version_id).first()
    if target is None:
        raise HTTPException(status_code=404, detail="Model registry version not found.")

    current_champ = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.ticker == target.ticker, ModelRegistryEntry.stage == "CHAMPION")
        .first()
    )
    gate_ok, gate_reasons = _evaluate_promotion_gate(
        candidate_brier=float(target.brier_score),
        candidate_ece=float(target.ece_score or 0.0),
        candidate_auc=float(target.roc_auc),
        candidate_psi=float(target.psi_score),
        current_champ=current_champ,
        candidate_version_id=target.version_id,
    )
    if not gate_ok:
        if override_gate:
            if not operator.is_admin:
                raise HTTPException(
                    status_code=403,
                    detail="Only 'admin' role may override the quantitative promotion gate.",
                )
            if len(override_reason.strip()) < 8:
                raise HTTPException(
                    status_code=422,
                    detail="Gate override requires an explicit audit rationale (min 8 characters).",
                )
        else:
            raise HTTPException(
                status_code=422,
                detail=f"Promotion gate rejected candidate {target.model_version}: {'; '.join(gate_reasons)}",
            )

    db.query(ModelRegistryEntry).filter(
        ModelRegistryEntry.ticker == target.ticker,
        ModelRegistryEntry.stage == "CHAMPION",
    ).update({"stage": "ARCHIVED"})

    prev_stage = target.stage
    target.stage = "CHAMPION"
    target.promoted_at = datetime.now(timezone.utc)
    rationale = (
        f"Admin gate override promotion from {prev_stage} to CHAMPION: {override_reason.strip()} (Failed: {'; '.join(gate_reasons)})"
        if not gate_ok
        else f"Gated promotion from {prev_stage} to CHAMPION (Brier={target.brier_score:.4f}, AUC={target.roc_auc:.3f}, PSI={target.psi_score:.3f})."
    )
    db.add(
        GovernanceEvent(
            ticker=target.ticker,
            action="PROMOTE_OVERRIDE" if not gate_ok else "PROMOTE",
            model_version=target.model_version,
            previous_stage=prev_stage,
            new_stage="CHAMPION",
            rationale=rationale,
            actor=f"{operator.actor} ({operator.role})",
        )
    )
    db.commit()
    db.refresh(target)
    return _to_registry_out(target)


@router.post("/rollback/{ticker}", response_model=RegistryEntryOut)
def rollback_champion(
    ticker: str,
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
):
    """Safely roll back the active Champion to the most recent Archived version without losing audit history."""
    clean_ticker = normalize_ticker_input(ticker)
    prev_archived = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.ticker == clean_ticker, ModelRegistryEntry.stage == "ARCHIVED")
        .order_by(ModelRegistryEntry.created_at.desc())
        .first()
    )
    if prev_archived is None:
        raise HTTPException(status_code=404, detail=f"No archived version available to rollback for {clean_ticker}.")

    db.query(ModelRegistryEntry).filter(
        ModelRegistryEntry.ticker == clean_ticker,
        ModelRegistryEntry.stage == "CHAMPION",
    ).update({"stage": "ARCHIVED"})

    prev_archived.stage = "CHAMPION"
    prev_archived.promoted_at = datetime.now(timezone.utc)
    db.add(
        GovernanceEvent(
            ticker=clean_ticker,
            action="ROLLBACK",
            model_version=prev_archived.model_version,
            previous_stage="ARCHIVED",
            new_stage="CHAMPION",
            rationale="Controlled Champion rollback to previous archived release.",
            actor=f"{operator.actor} ({operator.role})",
        )
    )
    db.commit()
    db.refresh(prev_archived)
    return _to_registry_out(prev_archived)


@router.post("/auto-optimize/{ticker}", response_model=RegistryEntryOut)
def auto_optimize_challenger(
    ticker: str,
    operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
):
    """
    Run an automated walk-forward hyperparameter & ensemble-weight search
    across 4 candidate configurations minimizing Out-of-Fold Brier Score.
    """
    clean_ticker = normalize_ticker_input(ticker)
    _ensure_champion_registered(clean_ticker, db)

    candidates = [
        {"xgb_max_depth": 2, "xgb_learning_rate": 0.03, "gru_epochs": 8, "dynamic_regime_weights": True, "weights": {"xgb": 0.45, "hgb": 0.30, "gru": 0.25}},
        {"xgb_max_depth": 3, "xgb_learning_rate": 0.035, "gru_epochs": 10, "dynamic_regime_weights": True, "weights": {"xgb": 0.50, "hgb": 0.20, "gru": 0.30}},
        {"xgb_max_depth": 4, "xgb_learning_rate": 0.025, "gru_epochs": 8, "dynamic_regime_weights": True, "weights": {"xgb": 0.40, "hgb": 0.35, "gru": 0.25}},
        {"xgb_max_depth": 3, "xgb_learning_rate": 0.04, "gru_epochs": 10, "dynamic_regime_weights": False, "weights": {"xgb": 0.35, "hgb": 0.25, "gru": 0.40}},
    ]

    best_bundle = None
    for cfg in candidates:
        b = train_walk_forward_bundle(clean_ticker, force_retrain=True, custom_config=cfg)
        if best_bundle is None or b.metrics["brier_score"] < best_bundle.metrics["brier_score"]:
            best_bundle = b

    assert best_bundle is not None
    bt = run_walk_forward_backtest(best_bundle)
    safe_name = sanitize_ticker_for_filename(clean_ticker)
    artifact_file = ARTIFACTS_DIR / f"{safe_name}_{best_bundle.dataset_hash}_{best_bundle.config_hash}.pkl"

    current_champ = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.ticker == clean_ticker, ModelRegistryEntry.stage == "CHAMPION")
        .first()
    )
    lr_brier = best_bundle.baseline_benchmarks.get("logistic_regression", {}).get("brier_score")
    promote, gate_reasons = _evaluate_promotion_gate(
        candidate_brier=float(best_bundle.metrics["brier_score"]),
        candidate_ece=float(best_bundle.metrics.get("ece_score", 0.0)),
        candidate_auc=float(best_bundle.metrics["roc_auc"]),
        candidate_psi=float(best_bundle.psi_score),
        current_champ=current_champ,
        lr_brier=lr_brier,
    )
    if promote and current_champ is not None:
        current_champ.stage = "ARCHIVED"

    now = datetime.now(timezone.utc)
    entry = ModelRegistryEntry(
        ticker=clean_ticker,
        model_version=f"{best_bundle.model_version}-opt",
        model_family=best_bundle.model_family,
        stage="CHAMPION" if promote else "CHALLENGER",
        dataset_hash=best_bundle.dataset_hash,
        config_hash=best_bundle.config_hash,
        config_json=json.dumps(best_bundle.config),
        artifact_path=str(artifact_file),
        brier_score=best_bundle.metrics["brier_score"],
        ece_score=best_bundle.metrics.get("ece_score", 0.0),
        log_loss=best_bundle.metrics["log_loss"],
        roc_auc=best_bundle.metrics["roc_auc"],
        accuracy=best_bundle.metrics["accuracy"],
        sharpe_ratio=bt["sharpe_ratio"],
        psi_score=best_bundle.psi_score,
        training_duration_sec=best_bundle.training_duration_sec,
        component_metrics_json=json.dumps(best_bundle.component_metrics),
        promoted_at=now if promote else None,
    )
    db.add(entry)
    db.add(
        GovernanceEvent(
            ticker=clean_ticker,
            action="AUTO_OPTIMIZE",
            model_version=entry.model_version,
            previous_stage="NONE",
            new_stage=entry.stage,
            rationale=f"Auto-optimize candidate (Brier={best_bundle.metrics['brier_score']:.4f}, AUC={best_bundle.metrics['roc_auc']:.3f}). {'Gate passed' if promote else 'Held: ' + '; '.join(gate_reasons)}.",
            actor=f"{operator.actor} ({operator.role})",
        )
    )
    db.commit()
    db.refresh(entry)
    return _to_registry_out(entry)


@router.get("/drift/{ticker}", response_model=FeatureDriftResponse)
def get_feature_drift(ticker: str):
    clean_ticker = normalize_ticker_input(ticker)
    df, _ = fetch_market_data(clean_ticker, period="5y")
    cross_asset = fetch_cross_asset_context(period="5y")
    feats_df, _, _ = build_features(df, cross_asset=cross_asset)
    report = analyze_feature_drift(feats_df)
    return FeatureDriftResponse(ticker=clean_ticker, **report)


@router.get("/llama/status", response_model=LlamaStatusResponse)
def llama_status(ollama_url: str | None = None):
    return LlamaStatusResponse(**check_llama_status(ollama_url))


@router.post("/llama/analyze-graph", response_model=LlamaAnalysisResponse)
def llama_analyze_graph(req: LlamaAnalysisRequest, db: Session = Depends(get_db)):
    clean_ticker = normalize_ticker_input(req.ticker)
    pred = generate_live_prediction(clean_ticker)
    bundle = pred["bundle"]

    df, _ = fetch_market_data(clean_ticker, period="5y")
    cross_asset = fetch_cross_asset_context(period="5y")
    feats_df, _, _ = build_features(df, cross_asset=cross_asset)
    regimes, _ = bundle.regime_detector.predict_series(feats_df)

    geometry = extract_chart_geometry(df.loc[feats_df.index], feats_df, regimes)
    _, study_50y = fetch_50y_history(clean_ticker)
    news_data = fetch_news_and_current_affairs(clean_ticker)
    book_logic = evaluate_book_logic(
        last_close=pred["last_close"],
        tomorrow_facts=pred["tomorrow_facts"],
        study_50y=study_50y,
        regime=pred["regime"],
        news_data=news_data,
        calibrated_prob=pred["calibrated_probability"],
    )
    global_prod = get_cached_or_disk_global_equity_signal(clean_ticker, horizons=["1D", "5D", "1M", "3M"], db=db)
    pit_intel = get_symbol_data_intelligence_report(db, symbol=clean_ticker)
    deep_context = {
        "study_50y": {k: v for k, v in study_50y.items() if k != "chart_points"},
        "news_current_affairs": news_data,
        "book_logic": book_logic,
        "global_equity_production": (
            {
                "active_production_snapshot": global_prod.get("active_production_snapshot"),
                "horizons": global_prod.get("horizons"),
            }
            if global_prod
            else None
        ),
        "pit_intelligence": {
            "data_quality_score": pit_intel.get("data_quality_score"),
            "fundamentals_status": pit_intel.get("fundamentals", {}).get("provenance_status"),
            "news_status": pit_intel.get("news_events", {}).get("provenance_status"),
        },
    }
    telemetry = {
        "brier_score": bundle.metrics["brier_score"],
        "roc_auc": bundle.metrics["roc_auc"],
        "psi_score": bundle.psi_score,
        "drift_status": "DRIFT_DETECTED" if bundle.psi_score >= 0.25 else "HEALTHY",
    }

    result = analyze_graph_with_llama(
        ticker=clean_ticker,
        geometry=geometry,
        prediction=pred,
        telemetry=telemetry,
        chart_image_base64=req.chart_image_base64,
        user_question=req.question,
        model_name=req.model_name,
        ollama_url=req.ollama_url,
        deep_context=deep_context,
    )
    return LlamaAnalysisResponse(**result)
