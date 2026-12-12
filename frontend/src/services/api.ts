import type {
  AssetCompareResponse,
  AuditTrailItem,
  BacktestResponse,
  ChallengerTrainPayload,
  DeepIntelligenceResponse,
  FeatureDriftResponse,
  LlamaAnalysisResponse,
  LlamaStatusResponse,
  MarketOverviewResponse,
  MarketScreenerResponse,
  ModelOverviewItem,
  PredictionResponse,
  RegistryEntry,
  SymbolSearchResponse,
  TelemetryResponse,
  V3TerminalResponse,
} from '../types';

const API_BASE = '/api/v1';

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
    }),

  getAuditTrail: (ticker: string, limit = 25) =>
    fetchJson<AuditTrailItem[]>(
      `${API_BASE}/audit?ticker=${encodeURIComponent(ticker)}&limit=${limit}`
    ),

  settlePending: (ticker?: string) =>
    fetchJson<{ settled_count: number; message: string }>(
      `${API_BASE}/audit/settle${ticker ? `?ticker=${encodeURIComponent(ticker)}` : ''}`,
      { method: 'POST' }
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

  getRegistry: (ticker: string) =>
    fetchJson<RegistryEntry[]>(`${API_BASE}/mlops/registry/${encodeURIComponent(ticker)}`),

  getAllModelsOverview: (exchange: 'ALL' | 'INDIA' | 'US' = 'ALL') =>
    fetchJson<ModelOverviewItem[]>(
      `${API_BASE}/mlops/models/overview?exchange=${encodeURIComponent(exchange)}`
    ),

  trainChallenger: (ticker: string, payload: ChallengerTrainPayload) =>
    fetchJson<RegistryEntry>(`${API_BASE}/mlops/train-challenger/${encodeURIComponent(ticker)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  autoOptimize: (ticker: string) =>
    fetchJson<RegistryEntry>(`${API_BASE}/mlops/auto-optimize/${encodeURIComponent(ticker)}`, {
      method: 'POST',
    }),

  promoteVersion: (versionId: string) =>
    fetchJson<RegistryEntry>(`${API_BASE}/mlops/promote/${encodeURIComponent(versionId)}`, {
      method: 'POST',
    }),

  rollbackChampion: (ticker: string) =>
    fetchJson<RegistryEntry>(`${API_BASE}/mlops/rollback/${encodeURIComponent(ticker)}`, {
      method: 'POST',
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
};
