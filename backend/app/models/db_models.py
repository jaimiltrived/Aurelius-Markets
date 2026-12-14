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


class UniversalForecastRecord(Base):
    __tablename__ = "universal_forecast_records"

    forecast_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    symbol = Column(String(24), index=True, nullable=False)
    asset_class = Column(String(24), index=True, nullable=False)
    horizon_code = Column(String(8), index=True, nullable=False)
    horizon_sessions = Column(Integer, nullable=False)

    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    data_cutoff_timestamp = Column(DateTime(timezone=True), nullable=False)
    target_date = Column(DateTime(timezone=True), nullable=False)

    model_version = Column(String(64), nullable=False)
    dataset_hash = Column(String(64), nullable=False)
    regime_label = Column(String(64), nullable=False, default="Unknown")

    last_close = Column(Float, nullable=False)
    median_forecast_price = Column(Float, nullable=False)
    interval_lower_price = Column(Float, nullable=False)
    interval_upper_price = Column(Float, nullable=False)
    prob_up = Column(Float, nullable=False)
    prob_down = Column(Float, nullable=False)
    prob_flat = Column(Float, nullable=False)
    calibrated_exceed_hurdle_prob = Column(Float, nullable=False)
    expected_vol_pct = Column(Float, nullable=False)

    calibrator_brier = Column(Float, nullable=False)
    calibrator_ece = Column(Float, nullable=False, default=0.0)
    empirical_interval_coverage_pct = Column(Float, nullable=False, default=80.0)
    abstention_status = Column(String(64), nullable=False)

    # Deferred Outcome Settlement
    actual_close = Column(Float, nullable=True)
    actual_return = Column(Float, nullable=True)
    actual_direction = Column(Integer, nullable=True)
    abs_error_pct = Column(Float, nullable=True)
    within_interval = Column(Boolean, nullable=True)
    brier_contribution = Column(Float, nullable=True)
    settled_at = Column(DateTime(timezone=True), nullable=True)


class ResearchSession(Base):
    __tablename__ = "ai_research_sessions"

    session_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    ticker = Column(String(24), index=True, nullable=False)
    title = Column(String(200), nullable=False)
    base_currency = Column(String(8), nullable=False, default="USD")
    last_data_cutoff_timestamp = Column(DateTime(timezone=True), nullable=True)
    last_model_version = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class ResearchTurn(Base):
    __tablename__ = "ai_research_turns"

    turn_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String(36), index=True, nullable=False)
    ticker = Column(String(24), nullable=False)
    question = Column(Text, nullable=False)
    intent = Column(String(48), nullable=False)
    model_used = Column(String(64), nullable=False)
    evidence_status = Column(String(48), nullable=False)
    all_numeric_claims_grounded = Column(Boolean, nullable=False, default=True)
    response_json = Column(Text, nullable=False)
    evidence_bundle_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class DataProvenanceLog(Base):
    __tablename__ = "data_provenance_logs"

    log_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    symbol = Column(String(24), index=True, nullable=False)
    asset_class = Column(String(24), nullable=False)
    provider = Column(String(48), nullable=False)
    data_source = Column(String(48), nullable=False)
    freshness_age_hours = Column(Float, nullable=False, default=0.0)
    missing_bars_count = Column(Integer, nullable=False, default=0)
    duplicate_bars_count = Column(Integer, nullable=False, default=0)
    integrity_passed = Column(Boolean, nullable=False, default=False)
    raw_warnings_json = Column(Text, nullable=False, default="[]")
    dataset_hash = Column(String(64), nullable=False)
    coverage_start = Column(String(16), nullable=True)
    coverage_end = Column(String(16), nullable=True)
    ingested_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class InstitutionalBacktestRun(Base):
    __tablename__ = "institutional_backtest_runs"

    run_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    strategy_name = Column(String(48), index=True, nullable=False)
    strategy_version = Column(String(32), nullable=False, default="m8-v1.0")
    model_version = Column(String(64), nullable=False, default="universal-v1")
    symbols_json = Column(Text, nullable=False)
    benchmark_symbol = Column(String(24), nullable=False, default="SPY")
    base_currency = Column(String(8), nullable=False, default="USD")
    rebalance_frequency = Column(String(16), nullable=False, default="daily")
    direction_mode = Column(String(16), nullable=False, default="long_only")
    horizon = Column(String(8), nullable=False, default="1D")
    start_date = Column(String(16), nullable=False)
    end_date = Column(String(16), nullable=False)
    historical_cutoff = Column(String(32), nullable=False)
    initial_capital = Column(Float, nullable=False, default=100000.0)
    random_seed = Column(Integer, nullable=False, default=42)
    dataset_hashes_json = Column(Text, nullable=False, default="{}")
    data_provenance_json = Column(Text, nullable=False, default="{}")
    execution_assumptions_json = Column(Text, nullable=False, default="{}")
    config_json = Column(Text, nullable=False, default="{}")
    status = Column(String(24), nullable=False, default="completed")
    summary_metrics_json = Column(Text, nullable=False, default="{}")
    risk_metrics_json = Column(Text, nullable=False, default="{}")
    walk_forward_json = Column(Text, nullable=False, default="{}")
    equity_curve_json = Column(Text, nullable=False, default="[]")
    created_by = Column(String(64), nullable=False, default="system")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class InstitutionalBacktestTrade(Base):
    __tablename__ = "institutional_backtest_trades"

    trade_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    run_id = Column(String(36), index=True, nullable=False)
    signal_date = Column(String(16), nullable=False)
    execution_date = Column(String(16), nullable=False)
    symbol = Column(String(24), index=True, nullable=False)
    side = Column(String(8), nullable=False)
    requested_qty = Column(Float, nullable=False)
    filled_qty = Column(Float, nullable=False)
    status = Column(String(24), nullable=False)
    rejection_reason = Column(String(128), nullable=True)
    decision_price_local = Column(Float, nullable=False)
    execution_price_local = Column(Float, nullable=False)
    fx_rate_to_base = Column(Float, nullable=False, default=1.0)
    gross_notional_base = Column(Float, nullable=False)
    brokerage_cost_base = Column(Float, nullable=False, default=0.0)
    regulatory_cost_base = Column(Float, nullable=False, default=0.0)
    spread_cost_base = Column(Float, nullable=False, default=0.0)
    slippage_cost_base = Column(Float, nullable=False, default=0.0)
    market_impact_cost_base = Column(Float, nullable=False, default=0.0)
    total_cost_base = Column(Float, nullable=False, default=0.0)
    adv_participation_pct = Column(Float, nullable=False, default=0.0)
    target_weight = Column(Float, nullable=False, default=0.0)
    realized_pnl_base = Column(Float, nullable=False, default=0.0)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class GlobalEquityBenchmarkSnapshot(Base):
    __tablename__ = "global_equity_benchmark_snapshots"

    snapshot_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    model_version = Column(String(64), index=True, nullable=False)
    universe_hash = Column(String(64), index=True, nullable=False)
    stock_count = Column(Integer, nullable=False)
    horizons_json = Column(Text, nullable=False)
    universe_manifest_json = Column(Text, nullable=False)
    holdout_metrics_json = Column(Text, nullable=False)
    model_comparison_json = Column(Text, nullable=False)
    created_by = Column(String(64), nullable=False, default="system")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class PITFundamentalRecord(Base):
    __tablename__ = "pit_fundamental_records"

    record_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    symbol = Column(String(24), index=True, nullable=False)
    exchange = Column(String(16), nullable=False, default="UNKNOWN")
    fiscal_period_end = Column(String(16), nullable=False)
    publication_timestamp_utc = Column(String(40), index=True, nullable=False)
    restatement_seq = Column(Integer, nullable=False, default=1)
    accounting_standard = Column(String(24), nullable=False, default="US_GAAP")
    currency = Column(String(8), nullable=False, default="USD")
    revenue = Column(Float, nullable=True)
    revenue_yoy_pct = Column(Float, nullable=True)
    net_profit = Column(Float, nullable=True)
    eps = Column(Float, nullable=True)
    ebitda_margin_pct = Column(Float, nullable=True)
    operating_margin_pct = Column(Float, nullable=True)
    debt_to_equity = Column(Float, nullable=True)
    free_cash_flow = Column(Float, nullable=True)
    roe_pct = Column(Float, nullable=True)
    roce_pct = Column(Float, nullable=True)
    pe_ratio = Column(Float, nullable=True)
    pb_ratio = Column(Float, nullable=True)
    earnings_surprise_pct = Column(Float, nullable=True)
    guidance_revision_pct = Column(Float, nullable=True)
    source = Column(String(64), nullable=False, default="MANUAL_FILING")
    is_verified = Column(Boolean, nullable=False, default=True)
    dataset_version = Column(String(64), nullable=False, default="pit_v1")
    ingested_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class PITNewsEvent(Base):
    __tablename__ = "pit_news_events"

    event_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    symbol = Column(String(24), index=True, nullable=False)
    exchange = Column(String(16), nullable=False, default="UNKNOWN")
    headline = Column(Text, nullable=False)
    event_type = Column(String(32), nullable=False, default="GENERAL")
    publication_timestamp_utc = Column(String(40), index=True, nullable=False)
    sentiment_score = Column(Float, nullable=False, default=0.0)
    confidence = Column(Float, nullable=False, default=0.7)
    source = Column(String(64), nullable=False, default="EXCHANGE_FILING")
    dedup_hash = Column(String(64), unique=True, index=True, nullable=False)
    is_verified = Column(Boolean, nullable=False, default=True)
    dataset_version = Column(String(64), nullable=False, default="pit_v1")
    ingested_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class EquityConstituentHistory(Base):
    __tablename__ = "equity_constituent_history"

    entry_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    symbol = Column(String(24), index=True, nullable=False)
    canonical_symbol = Column(String(24), index=True, nullable=False)
    exchange = Column(String(16), nullable=False)
    index_name = Column(String(32), nullable=False, default="GLOBAL_EQUITY_POOL")
    effective_from = Column(String(16), nullable=False)
    effective_to = Column(String(16), nullable=True)
    is_delisted = Column(Boolean, nullable=False, default=False)
    corporate_action_notes = Column(Text, nullable=False, default="Adjusted close verified")
    source = Column(String(64), nullable=False, default="UNIVERSE_MANIFEST")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
