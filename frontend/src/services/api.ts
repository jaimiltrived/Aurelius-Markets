import type {
  AnalystQueryResponse,
  AnalystSessionDetail,
  AnalystSessionSummary,
  AssetCompareResponse,
  AuditTrailItem,
  AutonomousStatusResponse,
  BacktestCompareResponse,
  BacktestResponse,
  ChallengerTrainPayload,
  DataObservatoryResponse,
  DeepIntelligenceResponse,
  DigitalTwinCompareResponse,
  DigitalTwinSimulateResponse,
  FeatureDriftResponse,
  GlobalEquityBenchmarksResponse,
  GlobalEquityForecastResponse,
  GlobalEquityLLMExplainResponse,
  GlobalEquityMonitoringResponse,
  InstitutionalBacktestResponse,
  SymbolDataIntelligenceResponse,
  LlamaAnalysisResponse,
  LlamaStatusResponse,
  MarketOverviewResponse,
  MarketScreenerResponse,
  ModelOverviewItem,
  OrderBlockChartResponse,
  OrderBlockTerminalResponse,
  PortfolioRiskResponse,
  PredictionResponse,
  RegistryEntry,
  SymbolSearchResponse,
  TelemetryResponse,
  UniversalAdapterItem,
  UniversalEvaluationResponse,
  UniversalForecastResponse,
  V3TerminalResponse,
} from '../types';

const API_BASE = '/api/v1';
const OPERATOR_KEY =
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_KEY ||
  'aurelius-local-admin';

function mutationHeaders(extra?: HeadersInit): HeadersInit {
  return {
    'X-API-Key': OPERATOR_KEY,
    'X-Role': 'mlops_operator',
    ...(extra || {}),
  };
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return res.json();
}

export const api = {
  getPrediction: (ticker: string) =>
    fetchJson<PredictionResponse>(`${API_BASE}/predictions/${encodeURIComponent(ticker)}`),

  retrainModel: (ticker: string) =>
    fetchJson<PredictionResponse>(`${API_BASE}/predictions/${encodeURIComponent(ticker)}/retrain`, {
      method: 'POST',
      headers: mutationHeaders(),
    }),

  getAuditTrail: (ticker: string, limit = 25) =>
    fetchJson<AuditTrailItem[]>(
      `${API_BASE}/audit?ticker=${encodeURIComponent(ticker)}&limit=${limit}`
    ),

  settlePending: (ticker?: string) =>
    fetchJson<{ settled_count: number; message: string }>(
      `${API_BASE}/audit/settle${ticker ? `?ticker=${encodeURIComponent(ticker)}` : ''}`,
      { method: 'POST', headers: mutationHeaders() }
    ),

  getTelemetry: (ticker: string) =>
    fetchJson<TelemetryResponse>(`${API_BASE}/analytics/telemetry/${encodeURIComponent(ticker)}`),

  getBacktest: (ticker: string, longThreshold = 0.53) =>
    fetchJson<BacktestResponse>(
      `${API_BASE}/analytics/backtest/${encodeURIComponent(ticker)}?long_threshold=${longThreshold}`
    ),

  getMarketOverview: (ticker: string, days = 180) =>
    fetchJson<MarketOverviewResponse>(
      `${API_BASE}/analytics/market/${encodeURIComponent(ticker)}?days=${days}`
    ),

  getDeepIntelligence: (ticker: string) =>
    fetchJson<DeepIntelligenceResponse>(
      `${API_BASE}/analytics/deep-intelligence/${encodeURIComponent(ticker)}`
    ),

  getScreener: (refresh = false) =>
    fetchJson<MarketScreenerResponse>(
      `${API_BASE}/analytics/screener${refresh ? '?refresh=true' : ''}`
    ),

  searchSymbols: (q: string, limit = 8) =>
    fetchJson<SymbolSearchResponse>(
      `${API_BASE}/analytics/search?q=${encodeURIComponent(q)}&limit=${limit}`
    ),

  compareAssets: (tickerA: string, tickerB: string, days = 180) =>
    fetchJson<AssetCompareResponse>(
      `${API_BASE}/analytics/compare?ticker_a=${encodeURIComponent(tickerA)}&ticker_b=${encodeURIComponent(tickerB)}&days=${days}`
    ),

  getV3Terminal: (ticker: string) =>
    fetchJson<V3TerminalResponse>(`${API_BASE}/v3/terminal/${encodeURIComponent(ticker)}`),

  getResearchReportUrl: (ticker: string, format: 'json' | 'markdown', download = true) =>
    `${API_BASE}/v3/research/report/${encodeURIComponent(ticker)}?format=${format}&download=${download}`,

  runCustomStressTest: (payload: {
    ticker: string;
    index_shock_pct: number;
    vix_change_pct: number;
    rate_shock_pp: number;
  }) =>
    fetchJson<{ ticker: string; estimated_return_pct: number }>(`${API_BASE}/v3/risk/stress-test`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  evaluatePortfolioRisk: (payload: {
    holdings: Array<{ ticker: string; weight: number }>;
    lookback_days?: number;
    base_currency?: string;
    index_shock_pct?: number;
    vix_change_pct?: number;
    rate_shock_pp?: number;
  }) =>
    fetchJson<PortfolioRiskResponse>(`${API_BASE}/v3/portfolio/risk`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getUniversalAdapters: () =>
    fetchJson<{
      total_adapters: number;
      forecast_ready_count: number;
      unavailable_count: number;
      asset_classes: string[];
      coverage_summary_by_class: Record<string, { total: number; forecast_ready: number }>;
      adapters: UniversalAdapterItem[];
    }>(`${API_BASE}/universal/adapters`),

  simulateDigitalTwin: (payload: Record<string, unknown>) =>
    fetchJson<DigitalTwinSimulateResponse>(`${API_BASE}/v3/digital-twin/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  compareDigitalTwin: (payload: Record<string, unknown>) =>
    fetchJson<DigitalTwinCompareResponse>(`${API_BASE}/v3/digital-twin/compare`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  queryAnalyst: (payload: {
    ticker: string;
    question: string;
    session_id?: string | null;
    holdings?: Array<{ ticker: string; weight: number }>;
    base_currency?: string;
    ollama_url?: string;
    model_name?: string;
  }) =>
    fetchJson<AnalystQueryResponse>(`${API_BASE}/analyst/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  listAnalystSessions: (ticker?: string) =>
    fetchJson<{ total_sessions: number; sessions: AnalystSessionSummary[] }>(
      `${API_BASE}/analyst/sessions${ticker ? `?ticker=${encodeURIComponent(ticker)}` : ''}`
    ),

  getAnalystSession: (sessionId: string) =>
    fetchJson<AnalystSessionDetail>(`${API_BASE}/analyst/sessions/${encodeURIComponent(sessionId)}`),

  exportAnalystSessionUrl: (sessionId: string) =>
    `${API_BASE}/analyst/sessions/${encodeURIComponent(sessionId)}/export?download=true`,

  deleteAnalystSession: (sessionId: string) =>
    fetchJson<{ deleted: boolean; session_id: string }>(
      `${API_BASE}/analyst/sessions/${encodeURIComponent(sessionId)}`,
      { method: 'DELETE', headers: mutationHeaders() }
    ),

  getUniversalForecast: (symbol: string, horizons = '1D,5D,1M,3M,6M,1Y') =>
    fetchJson<UniversalForecastResponse>(
      `${API_BASE}/universal/forecast/${encodeURIComponent(symbol)}?horizons=${encodeURIComponent(horizons)}`
    ),

  getUniversalEvaluations: (symbol?: string) =>
    fetchJson<UniversalEvaluationResponse>(
      `${API_BASE}/universal/evaluations${symbol ? `?symbol=${encodeURIComponent(symbol)}` : ''}`
    ),

  settleUniversalForecasts: (symbol?: string) =>
    fetchJson<{ settled_count: number; message: string }>(
      `${API_BASE}/universal/settle${symbol ? `?symbol=${encodeURIComponent(symbol)}` : ''}`,
      { method: 'POST', headers: mutationHeaders() }
    ),

  getRegistry: (ticker: string) =>
    fetchJson<RegistryEntry[]>(`${API_BASE}/mlops/registry/${encodeURIComponent(ticker)}`),

  getAllModelsOverview: (exchange: 'ALL' | 'INDIA' | 'US' = 'ALL') =>
    fetchJson<ModelOverviewItem[]>(
      `${API_BASE}/mlops/models/overview?exchange=${encodeURIComponent(exchange)}`
    ),

  trainChallenger: (ticker: string, payload: ChallengerTrainPayload) =>
    fetchJson<RegistryEntry>(`${API_BASE}/mlops/train-challenger/${encodeURIComponent(ticker)}`, {
      method: 'POST',
      headers: mutationHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload),
    }),

  autoOptimize: (ticker: string) =>
    fetchJson<RegistryEntry>(`${API_BASE}/mlops/auto-optimize/${encodeURIComponent(ticker)}`, {
      method: 'POST',
      headers: mutationHeaders(),
    }),

  promoteVersion: (versionId: string) =>
    fetchJson<RegistryEntry>(`${API_BASE}/mlops/promote/${encodeURIComponent(versionId)}`, {
      method: 'POST',
      headers: mutationHeaders(),
    }),

  rollbackChampion: (ticker: string) =>
    fetchJson<RegistryEntry>(`${API_BASE}/mlops/rollback/${encodeURIComponent(ticker)}`, {
      method: 'POST',
      headers: mutationHeaders(),
    }),

  getFeatureDrift: (ticker: string) =>
    fetchJson<FeatureDriftResponse>(`${API_BASE}/mlops/drift/${encodeURIComponent(ticker)}`),

  getLlamaStatus: (ollamaUrl?: string) =>
    fetchJson<LlamaStatusResponse>(
      `${API_BASE}/mlops/llama/status${ollamaUrl ? `?ollama_url=${encodeURIComponent(ollamaUrl)}` : ''}`
    ),

  analyzeGraphWithLlama: (payload: {
    ticker: string;
    question?: string;
    chart_image_base64?: string;
    model_name?: string;
    ollama_url?: string;
  }) =>
    fetchJson<LlamaAnalysisResponse>(`${API_BASE}/mlops/llama/analyze-graph`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getObservatoryStatus: () =>
    fetchJson<DataObservatoryResponse>(`${API_BASE}/observatory/status`),

  ingestObservatoryAsset: (symbol: string) =>
    fetchJson<{ log_id: string; snapshot_source: string; snapshot_integrity_passed: boolean }>(
      `${API_BASE}/observatory/ingest/${encodeURIComponent(symbol)}`,
      { method: 'POST', headers: mutationHeaders() }
    ),

  runInstitutionalBacktest: (payload: Record<string, unknown>) =>
    fetchJson<InstitutionalBacktestResponse>(`${API_BASE}/backtesting/run`, {
      method: 'POST',
      headers: mutationHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload),
    }),

  listBacktestRuns: (limit = 25) =>
    fetchJson<{ runs: InstitutionalBacktestResponse[]; count: number }>(
      `${API_BASE}/backtesting/runs?limit=${limit}`
    ),

  getBacktestRunDetail: (runId: string) =>
    fetchJson<InstitutionalBacktestResponse>(`${API_BASE}/backtesting/runs/${encodeURIComponent(runId)}`),

  compareBacktestRuns: (runIds: string[]) =>
    fetchJson<BacktestCompareResponse>(`${API_BASE}/backtesting/compare`, {
      method: 'POST',
      headers: mutationHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ run_ids: runIds }),
    }),

  getGlobalEquityForecast: (symbol: string, horizons = '1D,5D,1M,3M,6M,1Y') =>
    fetchJson<GlobalEquityForecastResponse>(
      `${API_BASE}/universal/global-equity/forecast/${encodeURIComponent(symbol)}?horizons=${encodeURIComponent(horizons)}`
    ),

  getGlobalEquityBenchmarks: (horizons = '1D,5D,1M,3M') =>
    fetchJson<GlobalEquityBenchmarksResponse>(
      `${API_BASE}/universal/global-equity/benchmarks?horizons=${encodeURIComponent(horizons)}`
    ),

  retrainGlobalEquityEngine: (horizons = '1D,5D,1M,3M') =>
    fetchJson<GlobalEquityBenchmarksResponse>(
      `${API_BASE}/universal/global-equity/retrain?horizons=${encodeURIComponent(horizons)}`,
      { method: 'POST', headers: mutationHeaders() }
    ),

  getGlobalEquityMonitoring: () =>
    fetchJson<GlobalEquityMonitoringResponse>(`${API_BASE}/universal/global-equity/monitoring`),

  rollbackGlobalEquitySnapshot: (snapshotId: string) =>
    fetchJson<{ rolled_back: boolean; snapshot_id: string; model_version: string }>(
      `${API_BASE}/universal/global-equity/rollback/${encodeURIComponent(snapshotId)}`,
      { method: 'POST', headers: mutationHeaders() }
    ),

  getSymbolDataIntelligence: (symbol: string, asOfUtc?: string) =>
    fetchJson<SymbolDataIntelligenceResponse>(
      `${API_BASE}/universal/data-intelligence/${encodeURIComponent(symbol)}${asOfUtc ? `?as_of_utc=${encodeURIComponent(asOfUtc)}` : ''}`
    ),

  explainGlobalEquityLocalLLM: (symbol: string, question?: string, horizons = '1D,5D,1M,3M') =>
    fetchJson<GlobalEquityLLMExplainResponse>(
      `${API_BASE}/universal/global-equity/explain/${encodeURIComponent(symbol)}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: question || null, horizons }),
      }
    ),

  getAutonomousStatus: () =>
    fetchJson<AutonomousStatusResponse>(`${API_BASE}/universal/global-equity/autonomous/status`),

  triggerAutonomousCycle: (forceRetrain = false, horizons = '1D,5D,1M,3M') =>
    fetchJson<{ status: string; actions?: string[]; state: AutonomousStatusResponse }>(
      `${API_BASE}/universal/global-equity/autonomous/trigger?force_retrain=${forceRetrain ? 'true' : 'false'}&horizons=${encodeURIComponent(horizons)}`,
      { method: 'POST', headers: mutationHeaders() }
    ),

  configureAutonomous: (payload: { enabled?: boolean; interval_minutes?: number; max_model_age_hours?: number }) =>
    fetchJson<AutonomousStatusResponse>(
      `${API_BASE}/universal/global-equity/autonomous/config`,
      {
        method: 'POST',
        headers: mutationHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      }
    ),

  getOrderBlockTerminal: (exchange: 'ALL' | 'INDIA' | 'US' = 'ALL', sector?: string | null, refresh = false) =>
    fetchJson<OrderBlockTerminalResponse>(
      `${API_BASE}/analytics/orderblock/terminal?exchange=${encodeURIComponent(exchange)}${sector ? `&sector=${encodeURIComponent(sector)}` : ''}&refresh=${refresh ? 'true' : 'false'}`
    ),

  getOrderBlockChart: (ticker: string, days = 90) =>
    fetchJson<OrderBlockChartResponse>(
      `${API_BASE}/analytics/orderblock/chart/${encodeURIComponent(ticker)}?days=${days}`
    ),
};
