from datetime import datetime, timezone
import uuid
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text

from app.core.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PredictionAudit(Base):
    __tablename__ = "prediction_audit_trail"

    prediction_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    ticker = Column(String(16), index=True, nullable=False)
    prediction_timestamp = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    data_cutoff_timestamp = Column(DateTime(timezone=True), nullable=False)
    target_date = Column(DateTime(timezone=True), nullable=False)

    model_version = Column(String(64), nullable=False)
    dataset_hash = Column(String(64), nullable=False)

    raw_probability = Column(Float, nullable=False)
    calibrated_probability = Column(Float, nullable=False)
    predicted_direction = Column(Integer, nullable=False)  # 1 = UP, 0 = DOWN/FLAT

    regime_state = Column(String(64), nullable=False)
    regime_confidence = Column(Float, nullable=False, default=0.0)
    anomaly_score = Column(Float, nullable=False, default=0.0)
    is_anomaly = Column(Boolean, nullable=False, default=False)

    top_drivers_json = Column(Text, nullable=False)

    # Deferred T+1 Settlement Fields
    actual_return = Column(Float, nullable=True)
    actual_direction = Column(Integer, nullable=True)
    outcome_hit = Column(Boolean, nullable=True)
    brier_contribution = Column(Float, nullable=True)
    settled_at = Column(DateTime(timezone=True), nullable=True)


class ModelExperimentRun(Base):
    __tablename__ = "model_experiment_runs"

    run_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    ticker = Column(String(16), index=True, nullable=False)
    model_version = Column(String(64), nullable=False)
    dataset_hash = Column(String(64), nullable=False)
    config_json = Column(Text, nullable=False)

    brier_score = Column(Float, nullable=False)
    log_loss = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=False)
    accuracy = Column(Float, nullable=False)
    sharpe_ratio = Column(Float, nullable=False)
    max_drawdown = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class ModelRegistryEntry(Base):
    __tablename__ = "model_registry"

    version_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    ticker = Column(String(16), index=True, nullable=False)
    model_version = Column(String(64), nullable=False)
    model_family = Column(String(64), nullable=False, default="XGBoost + HistGB + TemporalGRU")
    stage = Column(String(16), nullable=False, default="CHALLENGER")  # CHAMPION | CHALLENGER | ARCHIVED
    dataset_hash = Column(String(64), nullable=False)
    config_hash = Column(String(32), nullable=False)
    config_json = Column(Text, nullable=False)
    artifact_path = Column(String(256), nullable=False)

    brier_score = Column(Float, nullable=False)
    ece_score = Column(Float, nullable=False, default=0.0)
    log_loss = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=False)
    accuracy = Column(Float, nullable=False)
    sharpe_ratio = Column(Float, nullable=False, default=0.0)
    psi_score = Column(Float, nullable=False, default=0.0)
    training_duration_sec = Column(Float, nullable=False, default=0.0)
    component_metrics_json = Column(Text, nullable=False, default="{}")

    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    promoted_at = Column(DateTime(timezone=True), nullable=True)


class GovernanceEvent(Base):
    __tablename__ = "governance_events"

    event_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    ticker = Column(String(16), index=True, nullable=False)
    action = Column(String(32), nullable=False)  # REGISTER | TRAIN_CHALLENGER | AUTO_OPTIMIZE | PROMOTE | ROLLBACK
    model_version = Column(String(64), nullable=False)
    previous_stage = Column(String(16), nullable=True)
    new_stage = Column(String(16), nullable=False)
    rationale = Column(Text, nullable=False)
    actor = Column(String(64), nullable=False, default="mlops-controller")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
