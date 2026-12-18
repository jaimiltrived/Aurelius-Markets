export interface ShapDriver {
  feature: string;
  label: string;
  value: number;
  shap_value: number;
  impact: 'bullish' | 'bearish';
}

export interface RegimeInfo {
  state_id: number;
  label: string;
  confidence: number;
  realized_volatility: number;
  trend_drift: number;
  description: string;
}

export interface AnomalyInfo {
  score: number;
  is_anomaly: boolean;
  reason: string;
}

export interface ModelComponents {
  xgboost_prob: number;
  hist_gb_prob: number;
  temporal_gru_prob: number;
  weights: Record<string, number>;
}

export interface TomorrowFacts {
  direction_verdict: string;
  target_hurdle_pct?: number;
  prob_exceed_hurdle?: number;
  prob_below_or_flat?: number;
  hurdle_definition?: string;
  predicted_high_price: number;
  predicted_high_pct: number;
  predicted_low_price: number;
  predicted_low_pct: number;
  expected_median_price: number;
  expected_return_pct: number;
  bear_p10_price: number;
  bear_p10_return_pct: number;
  bull_p90_price: number;
  bull_p90_return_pct: number;
  atr_14_dollar: number;
  atr_14_pct: number;
  ret_1d_pct: number;
  ret_5d_pct: number;
  ret_21d_pct: number;
  rsi_14: number;
  sma_20: number;
  sma_50: number;
  dist_sma_20_pct: number;
  dist_sma_50_pct: number;
  support_20d: number;
  resistance_20d: number;
  pivot_point?: number;
  risk_reward_ratio?: number;
  realized_vol_21d_pct: number;
  vix_level: number;
  volume_vs_20d_avg: number;
  last_volume: number;
  oof_brier_score: number;
  oof_roc_auc: number;
  oof_accuracy_pct: number;
  historical_up_rate_pct: number;
  similar_signal_hit_rate_pct: number;
  similar_signal_count: number;
  event_risk_active?: boolean;
  event_label?: string;
  bullish_reasons: string[];
  bearish_reasons: string[];
}

export interface PredictionResponse {
  prediction_id: string;
  ticker: string;
  exchange?: string;
  currency_code?: string;
  currency_symbol?: string;
  data_source?: string;
  integrity_passed?: boolean;
  prediction_timestamp: string;
  data_cutoff_timestamp: string;
  target_date: string;
  model_version: string;
  dataset_hash: string;
  raw_probability: number;
  calibrated_probability: number;
  prob_exceed_hurdle?: number;
  prob_below_or_flat?: number;
  target_hurdle_pct?: number;
  hurdle_definition?: string;
  predicted_direction: number;
  signal_label: string;
  confidence_tier: string;
  model_disagreement?: boolean;
  shap_reconstruction_error?: number;
  model_components?: ModelComponents | null;
  tomorrow_facts?: TomorrowFacts | null;
  regime: RegimeInfo;
  anomaly: AnomalyInfo;
  top_drivers: ShapDriver[];
  base_value: number;
  last_close: number;
}

export interface AuditTrailItem {
  prediction_id: string;
  ticker: string;
  prediction_timestamp: string;
  data_cutoff_timestamp: string;
  target_date: string;
  model_version: string;
  dataset_hash: string;
  raw_probability: number;
  calibrated_probability: number;
  prob_exceed_hurdle?: number;
  prob_below_or_flat?: number;
  target_hurdle_pct?: number;
  hurdle_definition?: string;
  predicted_direction: number;
  regime_state: string;
  regime_confidence: number;
  anomaly_score: number;
  is_anomaly: boolean;
  top_drivers: ShapDriver[];
  actual_return: number | null;
  actual_direction: number | null;
  outcome_hit: boolean | null;
  brier_contribution: number | null;
  settled_at: string | null;
}

export interface CalibrationBin {
  bin_center: number;
  mean_predicted_prob: number;
  empirical_frequency: number;
  count: number;
}

export interface TelemetryResponse {
  ticker: string;
  model_version: string;
  total_predictions: number;
  settled_predictions: number;
  brier_score: number;
  ece_score?: number;
  mce_score?: number;
  log_loss: number;
  roc_auc: number;
  accuracy: number;
  drift_status: 'HEALTHY' | 'WARNING' | 'DRIFT_DETECTED';
  psi_score: number;
  rolling_brier: Array<{ date: string; brier: number }>;
  calibration_curve: CalibrationBin[];
  baseline_benchmarks?: Record<string, Record<string, number>>;
}

export interface BacktestPoint {
  date: string;
  strategy_equity: number;
  benchmark_equity: number;
  regime: string;
  calibrated_prob: number;
}

export interface BacktestResponse {
  ticker: string;
  total_return_pct: number;
  benchmark_return_pct: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  max_drawdown_pct: number;
  win_rate_pct: number;
  total_trades: number;
  brier_score: number;
  roc_auc: number;
  equity_curve: BacktestPoint[];
}

export interface PricePoint {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  regime: string;
}

export interface MarketOverviewResponse {
  ticker: string;
  prices: PricePoint[];
  current_regime: RegimeInfo;
}

export interface RegistryEntry {
  version_id: string;
  ticker: string;
  model_version: string;
  model_family: string;
  stage: 'CHAMPION' | 'CHALLENGER' | 'ARCHIVED';
  dataset_hash: string;
  config_hash: string;
  config: Record<string, unknown>;
  brier_score: number;
  ece_score: number;
  log_loss: number;
  roc_auc: number;
  accuracy: number;
  sharpe_ratio: number;
  psi_score: number;
  training_duration_sec: number;
  component_metrics: Record<string, Record<string, number>>;
  created_at: string;
  promoted_at: string | null;
}

export interface ChallengerTrainPayload {
  xgb_weight: number;
  hgb_weight: number;
  gru_weight: number;
  xgb_max_depth: number;
  gru_epochs: number;
  embargo_days: number;
  auto_promote_if_better: boolean;
}

export interface FeatureDriftItem {
  feature: string;
  label: string;
  psi: number;
  ks_stat: number;
  ks_pvalue: number;
  z_shift: number;
  baseline_mean: number;
  recent_mean: number;
  status: 'STABLE' | 'WARNING' | 'DRIFT';
}

export interface FeatureDriftResponse {
  ticker: string;
  overall_status: string;
  drifted_feature_count: number;
  avg_psi: number;
  data_quality_score: number;
  features: FeatureDriftItem[];
}

export interface LlamaStatusResponse {
  connected: boolean;
  provider: string;
  base_url: string;
  available_models: string[];
  recommended_model: string;
}

export interface LlamaAnalysisResponse {
  mode: string;
  model_used: string;
  ollama_connected: boolean;
  analysis_markdown: string;
  chart_geometry: Record<string, number | string>;
}

export interface Study50Y {
  ticker: string;
  currency_symbol?: string;
  start_date: string;
  end_date: string;
  years_covered: number;
  history_source?: string;
  is_5y_fallback?: boolean;
  coverage_disclosure?: string;
  total_trading_days: number;
  all_time_high: number;
  all_time_low: number;
  drawdown_from_ath_pct: number;
  max_historical_drawdown_pct: number;
  secular_cagr_pct: number;
  sma_200: number;
  dist_sma_200_pct: number;
  price_percentile_50y: number;
  positive_years_pct: number;
  best_year_pct: number;
  worst_year_pct: number;
  secular_verdict: string;
  chart_points: Array<{ date: string; close: number }>;
}

export interface NewsHeadline {
  title: string;
  source: string;
  category: string;
  published_at: string;
  sentiment_score: number;
  sentiment_label: string;
  url: string;
}

export interface NewsCurrentAffairs {
  ticker: string;
  live_feed_connected: boolean;
  point_in_time_warning?: string;
  overall_sentiment_score: number;
  overall_sentiment_label: string;
  headline_count: number;
  headlines: NewsHeadline[];
  macro_current_affairs: Record<string, { value: number; change_pct: number }>;
}

export interface BookRule {
  book: string;
  principle: string;
  signal: string;
  reasoning: string;
}

export interface BookLogic {
  consensus: string;
  bullish_rules: number;
  bearish_rules: number;
  total_rules: number;
  rules: BookRule[];
}

export interface BestTomorrowSynthesis {
  final_verdict: string;
  currency_code?: string;
  currency_symbol?: string;
  ml_probability_pct: number;
  news_sentiment_score: number;
  book_consensus: string;
  secular_50y_verdict: string;
  predicted_high_price: number;
  predicted_low_price: number;
  expected_median_price: number;
  executive_summary: string;
}

export interface DeepIntelligenceResponse {
  ticker: string;
  study_50y: Study50Y;
  news_current_affairs: NewsCurrentAffairs;
  book_logic: BookLogic;
  best_tomorrow_synthesis: BestTomorrowSynthesis;
}

export interface ScreenerSymbol {
  ticker: string;
  name: string;
  category: string;
  sector?: string;
  exchange: string;
  currency_code: string;
  currency_symbol: string;
  last_close: number;
  change_1d_pct: number;
  change_5d_pct: number;
  volume: number;
  avg_volume_20d: number;
  volume_spike_ratio: number;
  rsi_14: number;
  above_sma20: boolean;
  trend_score: number;
  trend_tag: string;
  as_of_date: string;
}

export interface MarketScreenerResponse {
  generated_at: string;
  total_scanned: number;
  indices_pulse: ScreenerSymbol[];
  top_trending: ScreenerSymbol[];
  top_gainers: ScreenerSymbol[];
  top_losers: ScreenerSymbol[];
  volume_leaders: ScreenerSymbol[];
  all_symbols: ScreenerSymbol[];
}

export interface V3TerminalResponse {
  ticker: string;
  currency_symbol: string;
  uncertainty: {
    calibrated_probability_pct: number;
    meta_learner_probability_pct: number;
    meta_oof_brier: number;
    meta_oof_roc_auc: number;
    target_coverage_pct: number;
    empirical_coverage_pct: number;
    conformal_low_price: number;
    conformal_high_price: number;
    interval_width_pct: number;
    model_agreement: string;
    disagreement_std: number;
    calibration_status: string;
    data_freshness: string;
    decision_state: string;
  };
  quant_research: {
    ticker: string;
    ewma_volatility_pct: number;
    realized_60d_vol_pct: number;
    vol_clustering_ratio: number;
    market_beta: number;
    idiosyncratic_alpha_pct: number;
    momentum_21d_pct: number;
    momentum_63d_pct: number;
    dist_sma200_pct: number;
    correlations: Array<{
      benchmark: string;
      label: string;
      corr_20d: number;
      corr_120d: number;
      regime_shift: number;
    }>;
    market_breadth: {
      universe_size: number;
      pct_above_sma20: number;
      advancers: number;
      decliners: number;
      advance_decline_ratio: number;
      avg_universe_rsi: number;
    };
  };
  risk_profile: {
    ticker: string;
    var_95_daily_pct: number;
    var_99_daily_pct: number;
    expected_shortfall_95_pct: number;
    expected_shortfall_99_pct: number;
    downside_deviation_ann_pct: number;
    max_drawdown_1y_pct: number;
    sharpe_1y: number;
    sortino_1y: number;
    sensitivities: {
      market_beta: number;
      vix_sensitivity: number;
      rate_10y_sensitivity: number;
    };
    stress_scenarios: Array<{
      scenario: string;
      estimated_return_pct: number;
      index_shock_pct: number;
      vix_change_pct: number;
      rate_shock_pp: number;
    }>;
  };
  strategy_lab: {
    ticker: string;
    simulation_type: string;
    deflated_sharpe_prob_pct: number;
    parameter_sensitivity: Array<{
      threshold: number;
      total_return_pct: number;
      sharpe_ratio: number;
      max_drawdown_pct: number;
      win_rate_pct: number;
      total_trades: number;
    }>;
    monte_carlo: {
      n_simulations: number;
      horizon_days: number;
      median_return_pct: number;
      p05_worst_case_pct: number;
      p95_best_case_pct: number;
      prob_profit_pct: number;
      prob_drawdown_gt_10pct: number;
    };
  };
  knowledge_graph: {
    root_entity: string;
    sector: string;
    benchmark: string;
    edge_count: number;
    edges: Array<{
      source: string;
      relation: string;
      target: string;
      confidence: number;
      evidence: string;
      effective_date: string;
    }>;
  };
  governance_log: Array<{
    event_id: string;
    action: string;
    model_version: string;
    previous_stage: string | null;
    new_stage: string;
    rationale: string;
    actor: string;
    created_at: string;
  }>;
  model_comparison?: Array<{
    model: string;
    role: string;
    brier_score: number;
    roc_auc: number;
    log_loss: number;
    accuracy_pct: number;
    beats_logistic_brier: boolean;
    beats_majority_brier: boolean;
  }>;
  regime_breakdown?: Array<{
    regime: string;
    samples: number;
    base_up_rate_pct: number;
    mean_calibrated_prob_pct: number;
    accuracy_pct: number;
    brier_score: number;
    log_loss: number;
    roc_auc: number | null;
    avg_next_return_pct: number;
  }>;
}

export interface ModelOverviewItem {
  ticker: string;
  exchange: string;
  currency_code: string;
  currency_symbol: string;
  model_version: string;
  model_family: string;
  stage: string;
  brier_score: number;
  ece_score: number;
  roc_auc: number;
  accuracy: number;
  sharpe_ratio: number;
  psi_score: number;
  last_close: number;
  calibrated_probability: number;
  signal_label: string;
  predicted_high_price: number;
  predicted_low_price: number;
  expected_median_price: number;
  promoted_at: string;
}

export interface SymbolSearchResult {
  symbol: string;
  name: string;
  exchange: string;
  type: string;
  currency_code?: string;
  currency_symbol: string;
}

export interface SymbolSearchResponse {
  query: string;
  resolved_ticker: string;
  results: SymbolSearchResult[];
}

export interface AssetCompareResponse {
  ticker_a: string;
  ticker_b: string;
  currency_a: string;
  currency_b: string;
  bars: number;
  correlation_60d: number;
  correlation_full: number;
  beta_a_vs_b: number;
  return_a_pct: number;
  return_b_pct: number;
  alpha_spread_pct: number;
  vol_a_pct: number;
  vol_b_pct: number;
  series: Array<{
    date: string;
    index_a: number;
    index_b: number;
    spread: number;
  }>;
}

export interface PortfolioHoldingRisk {
  ticker: string;
  exchange: string;
  currency_code: string;
  currency_symbol: string;
  sector: string;
  data_source: string;
  weight_pct: number;
  risk_parity_weight_pct: number;
  standalone_vol_ann_pct: number;
  marginal_risk_ann_pct: number;
  euler_risk_contribution_ann_pct: number;
  risk_contribution_pct: number;
  market_beta: number;
}

export interface PortfolioExposureItem {
  name: string;
  weight_pct: number;
  risk_share_pct: number;
}

export interface PortfolioRiskResponse {
  tickers: string[];
  base_currency?: string;
  fx_conversion_applied?: boolean;
  fx_missing_fallback_used?: boolean;
  covariance_psd_valid?: boolean;
  loss_convention?: string;
  aligned_sessions: number;
  window: { start_date: string; end_date: string };
  has_synthetic_component: boolean;
  summary: {
    annualized_return_pct: number;
    annualized_volatility_pct: number;
    local_annualized_volatility_pct?: number;
    sharpe_ratio: number;
    sortino_ratio: number;
    max_drawdown_pct: number;
    diversification_ratio: number;
    historical_var_95_loss_pct?: number;
    historical_cvar_95_loss_pct?: number;
    historical_var_99_loss_pct?: number;
    historical_cvar_99_loss_pct?: number;
    parametric_var_95_loss_pct?: number;
    parametric_cvar_95_loss_pct?: number;
    parametric_var_99_loss_pct?: number;
    parametric_cvar_99_loss_pct?: number;
    historical_var_95_pct: number;
    historical_cvar_95_pct: number;
    historical_var_99_pct: number;
    historical_cvar_99_pct: number;
    parametric_var_95_pct: number;
    parametric_cvar_95_pct: number;
    parametric_var_99_pct: number;
    parametric_cvar_99_pct: number;
    portfolio_beta: number;
    portfolio_vix_sensitivity: number;
    portfolio_rate_sensitivity: number;
  };
  holdings: PortfolioHoldingRisk[];
  correlation_matrix: number[][];
  covariance_ann_matrix: number[][];
  exposures: {
    by_sector: PortfolioExposureItem[];
    by_currency: PortfolioExposureItem[];
    by_exchange: PortfolioExposureItem[];
  };
  stress_tests: Array<{
    scenario: string;
    estimated_portfolio_return_pct: number;
    index_shock_pct: number;
    vix_change_pct: number;
    rate_shock_pp: number;
  }>;
}

export interface UniversalAdapterItem {
  instrument_id: string;
  canonical_symbol: string;
  symbol?: string;
  display_name: string;
  asset_class: string;
  quote_currency: string;
  currency_symbol: string;
  exchange_or_source: string;
  trading_calendar: string;
  timezone: string;
  data_frequency: string;
  corporate_action_or_roll_treatment: string;
  data_available?: boolean;
  data_source?: string;
  history_bars?: number;
  available_start?: string | null;
  available_end?: string | null;
  forecast_ready?: boolean;
}

export interface UniversalHorizonForecast {
  horizon_code: string;
  horizon_sessions: number;
  target_date_utc: string;
  supported: boolean;
  abstention_status: string;
  reason?: string;
  model_version?: string;
  last_close?: number;
  median_forecast_price?: number;
  lower_interval_price?: number;
  upper_interval_price?: number;
  expected_return_pct?: number;
  downside_p10_return_pct?: number;
  upside_p90_return_pct?: number;
  interval_width_pct?: number;
  prob_up?: number;
  prob_down?: number;
  prob_flat?: number;
  calibrated_exceed_hurdle_prob?: number;
  expected_vol_pct: number;
  garch_1d_ann_vol_pct?: number;
  garch_method?: string;
  evaluation?: {
    untouched_oof_samples: number;
    embargo_sessions: number;
    brier_score: number;
    ece_score: number;
    roc_auc: number;
    directional_accuracy_pct: number;
    baseline_lr_brier: number;
    beats_logistic_baseline: boolean;
    mae_pct: number;
    rmse_pct: number;
    empirical_interval_coverage_pct: number;
    calibrator_method: string;
  };
}

export interface UniversalForecastResponse {
  instrument: UniversalAdapterItem;
  provenance: {
    data_source: string;
    integrity_passed: boolean;
    data_cutoff_utc: string;
    dataset_hash: string;
    available_history_start: string;
    available_history_end: string;
    history_bars: number;
  };
  regime: {
    label: string;
    confidence: number;
    transition_warning?: boolean;
  };
  horizons: UniversalHorizonForecast[];
  stored_forecast_ids?: Record<string, string>;
  disclosure: string;
}

export interface UniversalEvaluationResponse {
  summary: {
    total_records: number;
    settled_records: number;
    mean_abs_error_pct: number | null;
    rmse_pct: number | null;
    directional_accuracy_pct: number | null;
    interval_coverage_pct: number | null;
    mean_brier_score: number | null;
  };
  records: Array<{
    forecast_id: string;
    symbol: string;
    asset_class: string;
    horizon_code: string;
    target_date: string;
    model_version?: string;
    last_close: number;
    median_forecast_price: number;
    interval_lower_price: number;
    interval_upper_price: number;
    prob_up: number;
    prob_down: number;
    prob_flat: number;
    expected_vol_pct: number;
    calibrator_brier: number;
    abstention_status: string;
    actual_close: number | null;
    actual_return_pct: number | null;
    abs_error_pct: number | null;
    within_interval: boolean | null;
    settled_at: string | null;
  }>;
}

export interface DigitalTwinMonteCarlo {
  output_type: string;
  base_currency: string;
  tickers: string[];
  weights_pct: Record<string, number>;
  has_synthetic_component: boolean;
  assumptions: {
    seed: number;
    n_paths: number;
    horizon_days: number;
    initial_capital: number;
    distribution: string;
    calibration_window_start: string;
    calibration_window_end: string;
    aligned_sessions: number;
    shocks: Record<string, number>;
  };
  summary: {
    initial_capital: number;
    terminal_p05: number;
    terminal_median: number;
    terminal_mean: number;
    terminal_p95: number;
    median_return_pct: number;
    mc_var_95_loss_pct: number;
    mc_cvar_95_loss_pct: number;
    median_max_drawdown_pct: number;
    p95_worst_max_drawdown_pct: number;
    prob_loss_pct: number;
    prob_gain_gt_10pct: number;
  };
  fan_chart: Array<{
    day: number;
    p05: number;
    p25: number;
    p50: number;
    p75: number;
    p95: number;
  }>;
}

export interface DigitalTwinCrisisReplay {
  crisis_id: string;
  name: string;
  description: string;
  window: { start_date: string; end_date: string; trading_days?: number };
  covered: boolean;
  assets_covered: string[];
  assets_excluded_unlisted: string[];
  reason?: string;
  cumulative_return_pct?: number;
  max_drawdown_pct?: number;
  annualized_volatility_pct?: number;
  ending_value?: number;
}

export interface DigitalTwinSimulateResponse {
  simulation: DigitalTwinMonteCarlo;
  crisis_replays: DigitalTwinCrisisReplay[];
}

export interface DigitalTwinCompareResponse {
  output_type: string;
  seed: number;
  base_currency: string;
  current_portfolio: DigitalTwinMonteCarlo;
  candidate_portfolio: DigitalTwinMonteCarlo;
  deltas: {
    terminal_median_delta: number;
    median_return_delta_pct: number;
    mc_cvar_95_loss_delta_pct: number;
    mc_var_95_loss_delta_pct: number;
    p95_max_drawdown_delta_pct: number;
    prob_loss_delta_pct: number;
  };
}

export interface AnalystCitation {
  citation_id: string;
  category: string;
  title: string;
  source_module: string;
  data_source: string;
  data_cutoff_utc: string;
  model_version: string;
  dataset_hash: string;
  is_synthetic: boolean;
  is_stale: boolean;
}

export interface AnalystQueryResponse {
  session_id: string;
  turn_id: string;
  ticker: string;
  asset_class: string;
  question: string;
  intent: string;
  evidence_status: string;
  model_used: string;
  ollama_connected: boolean;
  all_numeric_claims_grounded: boolean;
  unverified_claims_blocked: string[];
  data_cutoff_utc: string;
  model_version: string;
  dataset_hash: string;
  executive_answer: string;
  historical_facts: string[];
  model_forecasts: string[];
  simulations: string[];
  ai_interpretations: string[];
  invalidation_triggers: string[];
  evidence_gaps: string[];
  evidence_citations: AnalystCitation[];
}

export interface AnalystSessionSummary {
  session_id: string;
  ticker: string;
  title: string;
  base_currency: string;
  last_model_version: string | null;
  last_data_cutoff_utc: string | null;
  turn_count: number;
  created_at: string;
  updated_at: string;
}

export interface AnalystSessionDetail {
  session_id: string;
  ticker: string;
  title: string;
  base_currency: string;
  last_model_version: string | null;
  last_data_cutoff_utc: string | null;
  turns: Array<{
    turn_id: string;
    question: string;
    intent: string;
    model_used: string;
    evidence_status: string;
    all_numeric_claims_grounded: boolean;
    created_at: string;
    response: {
      executive_answer: string;
      historical_facts: string[];
      model_forecasts: string[];
      simulations: string[];
      ai_interpretations: string[];
      invalidation_triggers: string[];
      evidence_gaps: string[];
      unverified_claims_blocked: string[];
    };
    evidence_bundle: {
      citations: AnalystCitation[];
      data_cutoff_utc: string;
      model_version: string;
      dataset_hash: string;
    };
  }>;
}

export interface ObservatoryProviderHealth {
  provider_id: string;
  name: string;
  status: string;
  reachable: boolean;
  probe_latency_ms: number;
  asset_classes: string[];
  auth_required: boolean;
}

export interface ObservatoryAssetRow {
  instrument_id: string;
  symbol: string;
  display_name: string;
  asset_class: string;
  quote_currency: string;
  exchange_or_source: string;
  trading_calendar: string;
  timezone: string;
  publication_lag_days: number;
  provider: string;
  data_source: string;
  data_available: boolean;
  forecast_ready: boolean;
  freshness_status: string;
  freshness_age_hours: number | null;
  available_start: string | null;
  available_end: string | null;
  history_bars: number;
  missing_sessions_count: number;
  missing_ratio_pct: number;
  duplicate_dates_count: number;
  integrity_passed: boolean;
  raw_integrity_warnings: string[];
}

export interface DataObservatoryResponse {
  generated_at_utc: string;
  providers: ObservatoryProviderHealth[];
  total_catalog_assets: number;
  available_assets: number;
  forecast_ready_assets: number;
  coverage_by_class: Record<
    string,
    { total: number; available: number; forecast_ready: number; stale: number; missing: number }
  >;
  fx_conversion_readiness: Array<{
    symbol: string;
    display_name: string;
    freshness_status: string;
    available: boolean;
  }>;
  assets: ObservatoryAssetRow[];
  recent_ingestion_logs: Array<{
    log_id: string;
    symbol: string;
    asset_class: string;
    provider: string;
    data_source: string;
    freshness_age_hours: number;
    missing_bars_count: number;
    integrity_passed: boolean;
    dataset_hash: string;
    ingested_at: string;
  }>;
}

export interface InstitutionalBacktestTrade {
  trade_id?: string;
  signal_date: string;
  execution_date: string;
  symbol: string;
  side: string;
  requested_qty: number;
  filled_qty: number;
  status: 'FILLED' | 'PARTIAL_FILL' | 'DELAYED' | 'REJECTED' | string;
  rejection_reason?: string | null;
  decision_price_local: number;
  execution_price_local: number;
  fx_rate_to_base: number;
  gross_notional_base: number;
  brokerage_cost_base: number;
  regulatory_cost_base: number;
  spread_cost_base: number;
  slippage_cost_base: number;
  market_impact_cost_base: number;
  total_cost_base: number;
  adv_participation_pct: number;
  target_weight: number;
  realized_pnl_base: number;
}

export interface InstitutionalBacktestSummaryMetrics {
  total_return_pct: number;
  annualized_return_pct: number;
  cagr_pct: number;
  annualized_volatility_pct: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  max_drawdown_pct: number;
  calmar_ratio: number;
  recovery_period_bars: number;
  win_rate_pct: number;
  profit_factor: number;
  avg_win_pct: number;
  avg_loss_pct: number;
  turnover_pct: number;
  avg_gross_exposure_pct: number;
  avg_net_exposure_pct: number;
  total_transaction_costs_base: number;
  benchmark_total_return_pct: number;
  benchmark_cagr_pct: number;
  excess_return_pct: number;
  tracking_error_pct: number;
  information_ratio: number;
  total_orders: number;
  filled_orders: number;
  partial_fills: number;
  delayed_orders: number;
  rejected_orders: number;
}

export interface InstitutionalBacktestResponse {
  run_id: string;
  status: string;
  strategy_name: string;
  strategy_version: string;
  model_version: string;
  symbols: string[];
  benchmark_symbol: string;
  base_currency: string;
  rebalance_frequency: string;
  direction_mode: string;
  horizon: string;
  start_date: string;
  end_date: string;
  historical_cutoff: string;
  initial_capital: number;
  random_seed: number;
  aligned_bars_count?: number;
  dataset_hashes: Record<string, string>;
  data_provenance: {
    assets: Record<string, { data_source: string; integrity_passed: boolean; quote_currency: string; asset_class: string }>;
    fx_conversions: Record<string, string>;
    missing_bars_by_symbol: Record<string, number>;
    warnings: string[];
  };
  execution_assumptions: Record<string, any>;
  summary_metrics: InstitutionalBacktestSummaryMetrics;
  risk_metrics: {
    historical_var_95_pct: number;
    historical_cvar_95_pct: number;
    historical_var_99_pct: number;
    historical_cvar_99_pct: number;
    conventions: string;
  };
  walk_forward: {
    enabled: boolean;
    mode: string;
    purge_bars: number;
    embargo_bars: number;
    folds_count: number;
    in_sample_avg_return_pct: number;
    in_sample_avg_sharpe: number;
    out_of_sample_avg_return_pct: number;
    out_of_sample_avg_sharpe: number;
    folds: Array<{
      fold: number;
      mode: string;
      train_start: string;
      train_end: string;
      purge_embargo_bars: number;
      test_start: string;
      test_end: string;
      selected_train_params: Record<string, any>;
      in_sample_return_pct: number;
      in_sample_sharpe: number;
      out_of_sample_return_pct: number;
      out_of_sample_sharpe: number;
      out_of_sample_max_dd_pct: number;
    }>;
  };
  equity_curve: Array<{
    date: string;
    equity: number;
    benchmark_equity: number;
    drawdown_pct: number;
    cash: number;
    gross_exposure_pct: number;
    net_exposure_pct: number;
  }>;
  trades: InstitutionalBacktestTrade[];
  simulation_disclaimer: string;
  created_by?: string;
  created_at?: string;
}

export interface BacktestCompareResponse {
  compared_count: number;
  leader_by_sharpe: string;
  comparisons: Array<{
    run_id: string;
    strategy_name: string;
    symbols: string[];
    rebalance_frequency: string;
    direction_mode: string;
    base_currency: string;
    total_return_pct: number;
    cagr_pct: number;
    sharpe_ratio: number;
    sortino_ratio: number;
    max_drawdown_pct: number;
    excess_return_pct: number;
    information_ratio: number;
    total_transaction_costs_base: number;
    historical_var_95_pct: number;
    historical_cvar_95_pct: number;
    oos_avg_sharpe: number;
  }>;
  simulation_disclaimer: string;
}

export interface GlobalSegmentMetrics {
  count: number;
  unique_dates?: number;
  unique_stocks?: number;
  effective_independent_periods?: number;
  bootstrap_block_length?: number;
  directional_accuracy_pct: number | null;
  ci_95_lower_pct?: number | null;
  ci_95_upper_pct?: number | null;
  balanced_accuracy_pct?: number | null;
  up_precision_pct?: number | null;
  up_recall_pct?: number | null;
  down_precision_pct?: number | null;
  down_recall_pct?: number | null;
  confusion_matrix?: { tp: number; fp: number; tn: number; fn: number };
  brier_score?: number | null;
  prevalence_brier_baseline?: number | null;
  brier_skill_score?: number | null;
  beats_prevalence_baseline?: boolean;
  log_loss?: number | null;
  ece_score?: number | null;
  roc_auc?: number | null;
  gap_to_80_target_pct?: number | null;
  meets_80_target?: boolean;
  diversity_warning?: string | null;
  exchange?: string;
  calibration_scope?: string;
}

export interface GlobalEquityForecastResponse {
  architecture: string;
  instrument: {
    symbol: string;
    display_name: string;
    asset_class: string;
    exchange_or_source: string;
    exchange_bucket: string;
    quote_currency: string;
    currency_symbol: string;
    trading_calendar?: string;
    timezone: string;
  };
  provenance: {
    data_source: string;
    integrity_passed: boolean;
    forecast_ready: boolean;
    history_bars: number;
    available_history_start?: string;
    available_history_end?: string;
    data_cutoff_utc: string;
    dataset_hash: string;
    warnings: string[];
  };
  regime: {
    label: string;
    confidence: number;
  };
  risk_analysis: {
    daily_var_95_pct: number;
    daily_cvar_95_pct: number;
    historical_max_drawdown_pct: number;
    conventions: string;
  } | null;
  horizons: Array<{
    horizon_code: string;
    horizon_sessions: number;
    target_date_utc: string;
    supported: boolean;
    forecast_ready?: boolean;
    model_version?: string;
    shared_pool_stocks_count?: number;
    direction_signal?: 'UP' | 'DOWN' | 'NEUTRAL';
    last_close?: number;
    expected_return_pct?: number;
    median_forecast_price?: number;
    lower_interval_price?: number;
    upper_interval_price?: number;
    prob_up?: number;
    prob_down?: number;
    prob_flat?: number;
    calibrated_exceed_hurdle_prob?: number;
    raw_ensemble_prob?: number;
    component_probs?: { xgb: number; hgb: number; random_forest?: number; logistic_baseline: number; pytorch_nn?: number };
    calibration_scope?: string;
    calibration_method?: string;
    expected_vol_pct?: number;
    garch_model?: string;
    abstention_status: string;
    reason?: string;
    exchange_benchmark_eval?: GlobalSegmentMetrics;
    stock_specific_eval?: GlobalSegmentMetrics;
    evaluation?: {
      brier_score: number;
      prevalence_brier_baseline?: number;
      ece_score: number;
      holdout_directional_acc_pct?: number | null;
      exchange_oos_directional_acc_pct: number | null;
      empirical_interval_coverage_pct: number;
    };
  }>;
  disclosures: string[];
}

export interface GlobalEquityBenchmarksResponse {
  architecture: string;
  target_directional_accuracy_pct: number;
  universe_hash: string;
  universe_stocks: string[];
  universe_manifest?: {
    included_count: number;
    excluded_count: number;
    by_exchange_counts: Record<string, number>;
    excluded_entries: Array<{ raw: string; canonical: string; reason: string }>;
    survivorship_disclosure: string;
  };
  primary_horizon?: string | null;
  unique_stock_dates_evaluated?: number;
  repeated_horizon_observations?: number;
  overall_oos: GlobalSegmentMetrics;
  by_exchange_oos: Record<string, GlobalSegmentMetrics>;
  aligned_window_comparison?: {
    available: boolean;
    window_start?: string;
    window_end?: string;
    by_horizon?: Record<string, GlobalSegmentMetrics>;
  };
  by_horizon: Record<
    string,
    {
      supported: boolean;
      model_version?: string;
      trained_stock_count?: number;
      pooled_training_rows?: number;
      holdout_evaluated_rows?: number;
      embargo_sessions?: number;
      holdout_period?: { start: string; end: string; pre_holdout_cutoff: string };
      calibration_method?: string;
      calibration_validation_brier?: Record<string, number>;
      use_validation_stacker?: boolean;
      overall?: GlobalSegmentMetrics;
      by_exchange?: Record<string, GlobalSegmentMetrics>;
      by_stock?: Record<string, GlobalSegmentMetrics>;
      per_regime?: Record<string, GlobalSegmentMetrics>;
      per_regime_4state?: Record<string, GlobalSegmentMetrics>;
      adaptive_regime_eval?: {
        validation_brier_by_mode: Record<string, number>;
        validation_selected_mode: string;
        yearly_regime_stability: Array<{
          split: string;
          year: number;
          total_rows: number;
          low_vol_acc_pct: number | null;
          high_vol_acc_pct: number | null;
        }>;
      };
      non_overlapping_eval?: {
        applicable: boolean;
        step_sessions?: number;
        sampled_dates?: string[];
        independent_cycles_count?: number;
        count?: number;
        directional_accuracy_pct?: number | null;
        balanced_accuracy_pct?: number | null;
        roc_auc?: number | null;
        brier_score?: number | null;
        brier_skill_score?: number | null;
      };
      feature_ablation?: {
        pit_fund_holdout_coverage_pct: number;
        pit_news_holdout_coverage_pct: number;
        stages: Record<
          string,
          {
            supported: boolean;
            coverage_pct: number;
            feature_count: number;
            directional_accuracy_pct: number | null;
            roc_auc: number | null;
            brier_score: number | null;
            brier_delta_vs_tech: number | null;
            acc_delta_vs_tech_pp: number | null;
            status: string;
          }
        >;
      };
      validation_recommended_edge_threshold?: number;
      selective_coverage_curve?: Array<{
        min_edge_threshold: number;
        validation_selected?: boolean;
        coverage_pct: number;
        count: number;
        directional_accuracy_pct: number | null;
        balanced_accuracy_pct: number | null;
        roc_auc: number | null;
      }>;
      reliability_bins?: Array<{
        bin_center?: number;
        bin_label?: string;
        mean_predicted_prob?: number;
        empirical_frequency?: number;
        observed_frequency?: number;
        count: number;
      }>;
      independent_replication?: {
        available: boolean;
        reason?: string;
        window_1_period?: { start: string; end: string; pre_cutoff: string; count: number };
        window_2_period?: { start: string; end: string; pre_cutoff: string; count: number };
        pytorch_nn_window_1_acc_pct?: number | null;
        pytorch_nn_window_1_auc?: number | null;
        pytorch_nn_window_1_brier?: number | null;
        pytorch_nn_window_2_acc_pct?: number | null;
        pytorch_nn_window_2_auc?: number | null;
        pytorch_nn_beats_w1_majority?: boolean;
        ensemble_window_1_acc_pct?: number | null;
        ensemble_window_1_ci_95?: [number | null, number | null];
        ensemble_window_2_acc_pct?: number | null;
        window_1_majority_baseline_pct?: number;
      };
      model_comparison?: Record<
        string,
        {
          directional_accuracy_pct: number | null;
          balanced_accuracy_pct: number | null;
          roc_auc: number | null;
          brier_score: number | null;
          brier_skill_score: number | null;
          ece_score: number | null;
        }
      >;
      feature_stability?: {
        top_features: Array<{ feature: string; mean_importance: number }>;
        mean_fold_spearman: number | null;
      };
      reason?: string;
    }
  >;
  ci_method?: string;
  pit_alt_data_status?: string;
  methodology_notes: string[];
}

export interface GlobalEquityMonitoringResponse {
  live_predictions_count: number;
  live_settled_count: number;
  live_directional_accuracy_pct: number | null;
  live_brier_score: number | null;
  holdout_primary_accuracy_pct: number | null;
  degradation_alert: boolean;
  active_production?: {
    snapshot_id: string;
    universe_hash: string;
    model_version: string;
    horizons: string[];
    persisted_artifacts_ready: boolean;
    action: string;
    promoted_by: string;
    promoted_at_utc: string;
  } | null;
  snapshots: Array<{
    snapshot_id: string;
    model_version: string;
    universe_hash: string;
    stock_count: number;
    created_by: string;
    created_at: string;
  }>;
}

export interface SymbolDataIntelligenceResponse {
  symbol: string;
  exchange: string;
  currency: string;
  timezone: string;
  as_of_utc: string;
  data_quality_score: number;
  fundamentals: {
    pit_fund_available: boolean;
    provenance_status: string;
    accounting_standard?: string;
    records_visible: number;
    restatements_visible: number;
    latest_record: {
      fiscal_period_end: string;
      publication_timestamp_utc: string;
      restatement_seq: number;
      accounting_standard: string;
      revenue_yoy_pct: number | null;
      eps: number | null;
      ebitda_margin_pct: number | null;
      roe_pct: number | null;
      earnings_surprise_pct: number | null;
      guidance_revision_pct: number | null;
      source: string;
    } | null;
    history: Array<{
      fiscal_period_end: string;
      publication_timestamp_utc: string;
      restatement_seq: number;
      eps: number | null;
      earnings_surprise_pct: number | null;
      source: string;
    }>;
  };
  news_events: {
    pit_news_available: boolean;
    provenance_status: string;
    events_count: number;
    features: {
      news_sentiment_7d: number;
      news_sentiment_30d: number;
      news_sentiment_momentum: number;
      news_event_intensity: number;
    };
    events: Array<{
      event_id: string;
      headline: string;
      event_type: string;
      publication_timestamp_utc: string;
      sentiment_score: number;
      confidence: number;
      source: string;
    }>;
  };
  constituent_history: Array<{
    index_name: string;
    effective_from: string;
    effective_to: string | null;
    is_delisted: boolean;
    corporate_action_notes: string;
    source: string;
  }>;
  limitations: string[];
}

export interface GlobalEquityLLMExplainResponse {
  symbol: string;
  mode: string;
  model_used: string;
  ollama_connected: boolean;
  all_numeric_claims_grounded: boolean;
  unverified_claims_blocked: string[];
  analysis_markdown: string;
  llama_status?: {
    connected: boolean;
    provider: string;
    base_url: string;
    available_models: string[];
    recommended_model: string;
  };
}

export interface AutonomousStatusResponse {
  enabled: boolean;
  running: boolean;
  thread_alive: boolean;
  interval_minutes: number;
  max_model_age_hours: number;
  cycles_completed: number;
  promoted_count: number;
  auto_settled_count: number;
  last_cycle_started_at: string | null;
  last_cycle_finished_at: string | null;
  next_scheduled_run_at: string | null;
  last_status: string;
  last_actions: string[];
  last_error: string | null;
  active_production_snapshot: {
    snapshot_id?: string;
    model_version?: string;
    universe_hash?: string;
    promoted_at_utc?: string;
  } | null;
}

export interface OrderBlockZone {
  id: string;
  type: 'BULLISH_OB' | 'BEARISH_OB';
  start_date: string;
  end_date: string;
  zone_low: number;
  zone_high: number;
  invalidation_price: number;
  target_price: number;
  risk_reward: number;
  displacement_atr: number;
  mitigated: boolean;
  inside_zone: boolean;
  distance_pct: number;
}

export interface OrderBlockBoardRow {
  rank: number;
  rank_delta: number;
  ticker: string;
  name: string;
  sector: string;
  category: string;
  exchange: string;
  currency_code: string;
  currency_symbol: string;
  last_close: number;
  change_1d_pct: number;
  volume_spike_ratio: number;
  strength_score: number;
  ob_bias: string;
  active_ob_type: string;
  active_ob_low: number | null;
  active_ob_high: number | null;
  invalidation_price: number | null;
  risk_reward: number | null;
  displacement_atr: number | null;
  inside_ob: boolean;
  bsl_level: number | null;
  ssl_level: number | null;
  buildup_tag?: string;
  rule_label?: string;
  conviction_pct?: number;
  s1?: number;
  s2?: number;
  s3?: number;
  r1?: number;
  r2?: number;
  r3?: number;
  ema20?: number;
  vwap_20?: number;
  risk_pct?: number;
  sparkline?: number[];
  vol_bars?: number[];
  as_of_date: string;
  ml_up_prob_pct?: number;
  ml_signal?: string;
}

export interface OrderBlockSectorFlowItem {
  sector: string;
  stock_count: number;
  avg_change_pct: number;
  bullish_pct: number;
  net_strength: number;
  top_ticker: string;
  top_change_pct: number;
}

export interface OrderBlockTerminalResponse {
  generated_at_utc: string;
  exchange_filter: string;
  sector_filter: string | null;
  total_scanned: number;
  market_picture: {
    bullish_count: number;
    bearish_count: number;
    bullish_breadth_pct: number;
    bearish_breadth_pct: number;
    points: Array<Omit<OrderBlockBoardRow, 'rank' | 'rank_delta'>>;
  };
  sector_flow: OrderBlockSectorFlowItem[];
  bullish_board: OrderBlockBoardRow[];
  bearish_board: OrderBlockBoardRow[];
}

export interface OrderBlockChartCandle {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  ema20: number;
}

export interface OrderBlockChartResponse {
  ticker: string;
  exchange: string;
  currency_code: string;
  currency_symbol: string;
  data_source: string;
  last_close: number;
  change_1d_pct: number;
  candles: OrderBlockChartCandle[];
  order_blocks: OrderBlockZone[];
  active_bullish_ob: OrderBlockZone | null;
  active_bearish_ob: OrderBlockZone | null;
  bsl_level: number | null;
  ssl_level: number | null;
  ob_bias: string;
}
