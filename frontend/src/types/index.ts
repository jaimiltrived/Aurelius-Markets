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
