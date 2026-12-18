import json
import pickle
from datetime import timezone
from pathlib import Path
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import OperatorContext, require_mlops_operator
from app.ml.global_equity_engine import get_cached_or_disk_global_equity_signal
from app.ml.models import generate_live_prediction
from app.ml.symbol_search import normalize_ticker_input
from app.models.db_models import ModelExperimentRun, ModelRegistryEntry, PredictionAudit
from app.models.schemas import PredictionResponse

router = APIRouter()


@router.get("/{ticker}", response_model=PredictionResponse)
def get_live_prediction(
    ticker: str,
    log_audit: bool = Query(True, description="Persist prediction to immutable audit trail"),
    db: Session = Depends(get_db),
):
    clean_ticker = normalize_ticker_input(ticker)
    champ = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.ticker == clean_ticker, ModelRegistryEntry.stage == "CHAMPION")
        .first()
    )
    bundle_override = None
    if champ and Path(champ.artifact_path).exists():
        try:
            with open(champ.artifact_path, "rb") as f:
                loaded = pickle.load(f)
                from app.ml.features import FEATURE_COLUMNS
                trained_cols = list(getattr(loaded.xgb_model, "feature_names_in_", []))
                if (
                    hasattr(loaded, "gru_model")
                    and hasattr(loaded, "q_reg_p50")
                    and loaded.q_reg_p50 is not None
                    and getattr(getattr(loaded, "calibrator", None), "cal_version", None) == "v3"
                    and trained_cols == FEATURE_COLUMNS
                ):
                    bundle_override = loaded
        except Exception:
            bundle_override = None

    result = generate_live_prediction(clean_ticker, force_retrain=False, bundle_override=bundle_override)

    # Check if an audit record already exists for this ticker + data_cutoff_timestamp + model_version
    cutoff = result["data_cutoff_timestamp"]
    existing = (
        db.query(PredictionAudit)
        .filter(
            PredictionAudit.ticker == clean_ticker,
            PredictionAudit.data_cutoff_timestamp == cutoff,
            PredictionAudit.model_version == result["model_version"],
        )
        .first()
    )

    if existing is None and log_audit:
        record = PredictionAudit(
            ticker=clean_ticker,
            data_cutoff_timestamp=cutoff,
            target_date=result["target_date"],
            model_version=result["model_version"],
            dataset_hash=result["dataset_hash"],
            raw_probability=result["raw_probability"],
            calibrated_probability=result["calibrated_probability"],
            predicted_direction=result["predicted_direction"],
            regime_state=result["regime"]["label"],
            regime_confidence=result["regime"]["confidence"],
            anomaly_score=result["anomaly"]["score"],
            is_anomaly=result["anomaly"]["is_anomaly"],
            top_drivers_json=json.dumps(result["top_drivers"]),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        pred_id = record.prediction_id
        pred_ts = record.prediction_timestamp
    elif existing is not None:
        pred_id = existing.prediction_id
        pred_ts = existing.prediction_timestamp
    else:
        import uuid
        from datetime import datetime
        pred_id = str(uuid.uuid4())
        pred_ts = datetime.now(timezone.utc)

    global_ctx = None
    if result.get("integrity_passed", True) and result.get("data_source") != "synthetic_fallback":
        ge_res = get_cached_or_disk_global_equity_signal(clean_ticker, horizons=["1D", "5D", "1M"], db=db)
        if ge_res is not None:
            global_ctx = {
                "architecture": ge_res.get("architecture"),
                "exchange_bucket": ge_res.get("instrument", {}).get("exchange_bucket"),
                "active_production_snapshot": ge_res.get("active_production_snapshot"),
                "horizons": [
                    {
                        "horizon_code": hz.get("horizon_code"),
                        "direction_signal": hz.get("direction_signal"),
                        "calibrated_exceed_hurdle_prob": hz.get("calibrated_exceed_hurdle_prob"),
                        "expected_return_pct": hz.get("expected_return_pct"),
                        "calibration_scope": hz.get("calibration_scope"),
                        "abstention_status": hz.get("abstention_status"),
                    }
                    for hz in ge_res.get("horizons", [])
                    if hz.get("supported")
                ],
            }

    return PredictionResponse(
        prediction_id=pred_id,
        ticker=clean_ticker,
        exchange=result.get("exchange", "US"),
        currency_code=result.get("currency_code", "USD"),
        currency_symbol=result.get("currency_symbol", "$"),
        data_source=result.get("data_source", "parquet_cache"),
        integrity_passed=result.get("integrity_passed", True),
        prediction_timestamp=pred_ts,
        data_cutoff_timestamp=cutoff,
        target_date=result["target_date"],
        model_version=result["model_version"],
        dataset_hash=result["dataset_hash"],
        raw_probability=result["raw_probability"],
        calibrated_probability=result["calibrated_probability"],
        prob_exceed_hurdle=result.get("prob_exceed_hurdle"),
        prob_below_or_flat=result.get("prob_below_or_flat"),
        target_hurdle_pct=result.get("target_hurdle_pct"),
        hurdle_definition=result.get("hurdle_definition"),
        predicted_direction=result["predicted_direction"],
        signal_label=result["signal_label"],
        confidence_tier=result["confidence_tier"],
        model_disagreement=result.get("model_disagreement", False),
        shap_reconstruction_error=result.get("shap_reconstruction_error", 0.0),
        model_components=result.get("model_components"),
        tomorrow_facts=result.get("tomorrow_facts"),
        regime=result["regime"],
        anomaly=result["anomaly"],
        top_drivers=result["top_drivers"],
        base_value=result["base_value"],
        last_close=result["last_close"],
        global_equity_context=global_ctx,
    )


@router.post("/{ticker}/retrain", response_model=PredictionResponse)
def retrain_and_predict(
    ticker: str,
    _operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
):
    clean_ticker = normalize_ticker_input(ticker)
    result = generate_live_prediction(clean_ticker, force_retrain=True)
    bundle = result["bundle"]

    exp_run = ModelExperimentRun(
        ticker=clean_ticker,
        model_version=bundle.model_version,
        dataset_hash=bundle.dataset_hash,
        config_json=json.dumps({"model": "XGBClassifier+HMM+Isotonic", "embargo_days": 5}),
        brier_score=bundle.metrics["brier_score"],
        log_loss=bundle.metrics["log_loss"],
        roc_auc=bundle.metrics["roc_auc"],
        accuracy=bundle.metrics["accuracy"],
        sharpe_ratio=0.0,
        max_drawdown=0.0,
    )
    db.add(exp_run)
    db.commit()

    return get_live_prediction(clean_ticker, log_audit=True, db=db)
