from datetime import datetime
from typing import Any, List, Optional
from pydantic import BaseModel, Field


class ShapDriver(BaseModel):
    feature: str
    label: str
    value: float
    shap_value: float
    impact: str  # "bullish" | "bearish"


class RegimeInfo(BaseModel):
    state_id: int
    label: str
    confidence: float
    probabilities: Optional[dict[str, float]] = None
    transition_warning: bool = False
    realized_volatility: float
    trend_drift: float
    description: str


class AnomalyInfo(BaseModel):
    score: float
    is_anomaly: bool
    reason: str


class ModelComponents(BaseModel):
    xgboost_prob: float
    hist_gb_prob: float
    temporal_gru_prob: float
    weights: dict[str, float]


class TomorrowFacts(BaseModel):
    direction_verdict: str
    target_hurdle_pct: float = 0.05
    prob_exceed_hurdle: float = 0.5
    prob_below_or_flat: float = 0.5
    hurdle_definition: str = "Binary hurdle target vs. sub-hurdle / flat outcome"
    predicted_high_price: float
    predicted_high_pct: float
    predicted_low_price: float
    predicted_low_pct: float
    expected_median_price: float
    expected_return_pct: float
    bear_p10_price: float
    bear_p10_return_pct: float
    bull_p90_price: float
    bull_p90_return_pct: float
    atr_14_dollar: float
    atr_14_pct: float
    ret_1d_pct: float
    ret_5d_pct: float
    ret_21d_pct: float
    rsi_14: float
    sma_20: float
    sma_50: float
    dist_sma_20_pct: float
    dist_sma_50_pct: float
    support_20d: float
    resistance_20d: float
    pivot_point: float = 0.0
    risk_reward_ratio: float = 1.0
    realized_vol_21d_pct: float
    vix_level: float
    volume_vs_20d_avg: float
    last_volume: float
    oof_brier_score: float
    oof_roc_auc: float
    oof_accuracy_pct: float
    historical_up_rate_pct: float
    similar_signal_hit_rate_pct: float
    similar_signal_count: int
    event_risk_active: bool = False
    event_label: str = "No imminent binary earnings event detected"
    bullish_reasons: List[str]
    bearish_reasons: List[str]


class PredictionResponse(BaseModel):
    prediction_id: str
    ticker: str
    exchange: str = "US"
    currency_code: str = "USD"
    currency_symbol: str = "$"
    data_source: str = "parquet_cache"
    integrity_passed: bool = True
    prediction_timestamp: datetime
    data_cutoff_timestamp: datetime
    target_date: datetime
    model_version: str
    dataset_hash: str
    raw_probability: float = Field(..., ge=0.0, le=1.0)
    calibrated_probability: float = Field(..., ge=0.0, le=1.0)
    prob_exceed_hurdle: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    prob_below_or_flat: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    target_hurdle_pct: Optional[float] = None
    hurdle_definition: Optional[str] = None
    predicted_direction: int
    signal_label: str
    confidence_tier: str
    model_disagreement: bool = False
    shap_reconstruction_error: float = 0.0
    model_components: Optional[ModelComponents] = None
    tomorrow_facts: Optional[TomorrowFacts] = None
    regime: RegimeInfo
    anomaly: AnomalyInfo
    top_drivers: List[ShapDriver]
    base_value: float
    last_close: float
    global_equity_context: Optional[dict[str, Any]] = None


class AuditTrailItem(BaseModel):
    prediction_id: str
    ticker: str
    prediction_timestamp: datetime
    data_cutoff_timestamp: datetime
    target_date: datetime
    model_version: str
    dataset_hash: str
    raw_probability: float
    calibrated_probability: float
    predicted_direction: int
    regime_state: str
    regime_confidence: float
    anomaly_score: float
    is_anomaly: bool
    top_drivers: List[ShapDriver]
    actual_return: Optional[float] = None
    actual_direction: Optional[int] = None
    outcome_hit: Optional[bool] = None
    brier_contribution: Optional[float] = None
    settled_at: Optional[datetime] = None


class CalibrationBin(BaseModel):
    bin_center: float
    mean_predicted_prob: float
    empirical_frequency: float
    count: int


class TelemetryResponse(BaseModel):
    ticker: str
    model_version: str
    total_predictions: int
    settled_predictions: int
    brier_score: float
    ece_score: float = 0.0
    mce_score: float = 0.0
    log_loss: float
    roc_auc: float
    accuracy: float
    drift_status: str  # "HEALTHY" | "WARNING" | "DRIFT_DETECTED"
    psi_score: float
    rolling_brier: List[dict[str, Any]]
    calibration_curve: List[CalibrationBin]
    baseline_benchmarks: dict[str, dict[str, float]] = {}


class BacktestPoint(BaseModel):
    date: str
    strategy_equity: float
    benchmark_equity: float
    regime: str
    calibrated_prob: float


class BacktestResponse(BaseModel):
    ticker: str
    total_return_pct: float
    benchmark_return_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    total_trades: int
    brier_score: float
    roc_auc: float
    equity_curve: List[BacktestPoint]


class PricePoint(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    regime: str


class MarketOverviewResponse(BaseModel):
    ticker: str
    prices: List[PricePoint]
    current_regime: RegimeInfo


class ChallengerTrainRequest(BaseModel):
    xgb_weight: float = Field(0.50, ge=0.0, le=1.0)
    hgb_weight: float = Field(0.25, ge=0.0, le=1.0)
    gru_weight: float = Field(0.25, ge=0.0, le=1.0)
    xgb_max_depth: int = Field(3, ge=2, le=6)
    gru_epochs: int = Field(14, ge=5, le=40)
    embargo_days: int = Field(5, ge=1, le=20)
    auto_promote_if_better: bool = True


class RegistryEntryOut(BaseModel):
    version_id: str
    ticker: str
    model_version: str
    model_family: str
    stage: str
    dataset_hash: str
    config_hash: str
    config: dict[str, Any]
    brier_score: float
    ece_score: float
    log_loss: float
    roc_auc: float
    accuracy: float
    sharpe_ratio: float
    psi_score: float
    training_duration_sec: float
    component_metrics: dict[str, Any]
    created_at: datetime
    promoted_at: Optional[datetime] = None


class FeatureDriftItem(BaseModel):
    feature: str
    label: str
    psi: float
    ks_stat: float
    ks_pvalue: float
    z_shift: float
    baseline_mean: float
    recent_mean: float
    status: str


class FeatureDriftResponse(BaseModel):
    ticker: str
    overall_status: str
    drifted_feature_count: int
    avg_psi: float
    data_quality_score: float
    features: List[FeatureDriftItem]


class LlamaAnalysisRequest(BaseModel):
    ticker: str
    question: Optional[str] = None
    chart_image_base64: Optional[str] = None
    model_name: Optional[str] = None
    ollama_url: Optional[str] = None


class LlamaAnalysisResponse(BaseModel):
    mode: str
    model_used: str
    ollama_connected: bool
    analysis_markdown: str
    chart_geometry: dict[str, Any]


class LlamaStatusResponse(BaseModel):
    connected: bool
    provider: str
    base_url: str
    available_models: List[str]
    recommended_model: str


class SecularPoint(BaseModel):
    date: str
    close: float


class Study50YOut(BaseModel):
    ticker: str
    currency_symbol: str = "$"
    start_date: str
    end_date: str
    years_covered: float
    history_source: str = "yahoo_max_history"
    is_5y_fallback: bool = False
    coverage_disclosure: str = ""
    total_trading_days: int
    all_time_high: float
    all_time_low: float
    drawdown_from_ath_pct: float
    max_historical_drawdown_pct: float
    secular_cagr_pct: float
    sma_200: float
    dist_sma_200_pct: float
    price_percentile_50y: float
    positive_years_pct: float
    best_year_pct: float
    worst_year_pct: float
    secular_verdict: str
    chart_points: List[SecularPoint]


class NewsHeadlineOut(BaseModel):
    title: str
    source: str
    category: str
    published_at: str
    sentiment_score: float
    sentiment_label: str
    url: str


class NewsCurrentAffairsOut(BaseModel):
    ticker: str
    live_feed_connected: bool
    point_in_time_warning: str = "Retrieval-time headline snapshot only; not a historical point-in-time archive."
    overall_sentiment_score: float
    overall_sentiment_label: str
    headline_count: int
    headlines: List[NewsHeadlineOut]
    macro_current_affairs: dict[str, Any]


class BookRuleOut(BaseModel):
    book: str
    principle: str
    signal: str
    reasoning: str


class BookLogicOut(BaseModel):
    consensus: str
    bullish_rules: int
    bearish_rules: int
    total_rules: int
    rules: List[BookRuleOut]


class BestTomorrowSynthesis(BaseModel):
    final_verdict: str
    currency_code: str = "USD"
    currency_symbol: str = "$"
    ml_probability_pct: float
    news_sentiment_score: float
    book_consensus: str
    secular_50y_verdict: str
    predicted_high_price: float
    predicted_low_price: float
    expected_median_price: float
    executive_summary: str


class DeepIntelligenceResponse(BaseModel):
    ticker: str
    study_50y: Study50YOut
    news_current_affairs: NewsCurrentAffairsOut
    book_logic: BookLogicOut
    best_tomorrow_synthesis: BestTomorrowSynthesis


class ScreenerSymbolOut(BaseModel):
    ticker: str
    name: str
    category: str
    sector: str = "Equities"
    exchange: str
    currency_code: str
    currency_symbol: str
    last_close: float
    change_1d_pct: float
    change_5d_pct: float
    volume: float
    avg_volume_20d: float
    volume_spike_ratio: float
    rsi_14: float
    above_sma20: bool
    trend_score: float
    trend_tag: str
    as_of_date: str


class MarketScreenerResponse(BaseModel):
    generated_at: datetime
    total_scanned: int
    indices_pulse: List[ScreenerSymbolOut]
    top_trending: List[ScreenerSymbolOut]
    top_gainers: List[ScreenerSymbolOut]
    top_losers: List[ScreenerSymbolOut]
    volume_leaders: List[ScreenerSymbolOut]
    all_symbols: List[ScreenerSymbolOut]


class ModelOverviewItem(BaseModel):
    ticker: str
    exchange: str
    currency_code: str
    currency_symbol: str
    model_version: str
    model_family: str
    stage: str
    brier_score: float
    ece_score: float
    roc_auc: float
    accuracy: float
    sharpe_ratio: float
    psi_score: float
    last_close: float
    calibrated_probability: float
    signal_label: str
    predicted_high_price: float
    predicted_low_price: float
    expected_median_price: float
    promoted_at: Optional[datetime] = None
