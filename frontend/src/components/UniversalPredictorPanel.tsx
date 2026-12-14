import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Cpu,
  Globe2,
  Layers,
  RefreshCw,
  ShieldAlert,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type {
  GlobalEquityBenchmarksResponse,
  GlobalEquityForecastResponse,
  GlobalEquityMonitoringResponse,
  SymbolDataIntelligenceResponse,
  UniversalAdapterItem,
  UniversalEvaluationResponse,
  UniversalForecastResponse,
} from '../types';

interface Props {
  defaultTicker?: string;
}

const EQUITY_PRESETS: Array<{ label: string; symbol: string; ex: string }> = [
  { label: 'RELIANCE (NSE)', symbol: 'RELIANCE.NS', ex: 'NSE' },
  { label: 'TCS (NSE)', symbol: 'TCS.NS', ex: 'NSE' },
  { label: 'HDFCBANK (NSE)', symbol: 'HDFCBANK.NS', ex: 'NSE' },
  { label: 'INFY (NSE)', symbol: 'INFY.NS', ex: 'NSE' },
  { label: 'M&M (NSE)', symbol: 'M&M.NS', ex: 'NSE' },
  { label: 'ROSSARI (BSE)', symbol: 'ROSSARI.BO', ex: 'BSE' },
  { label: 'NVDA (NASDAQ)', symbol: 'NVDA', ex: 'US' },
  { label: 'AAPL (NASDAQ)', symbol: 'AAPL', ex: 'US' },
  { label: 'MSFT (NASDAQ)', symbol: 'MSFT', ex: 'US' },
];

const ASSET_QUICK_PRESETS: Array<{ label: string; symbol: string; cls: string }> = [
  { label: 'SPY (ETF)', symbol: 'SPY', cls: 'equity' },
  { label: 'NIFTY 50 (Index)', symbol: '^NSEI', cls: 'index' },
  { label: 'RELIANCE (India Eq)', symbol: 'RELIANCE.NS', cls: 'equity' },
  { label: 'USD/INR (FX)', symbol: 'USDINR=X', cls: 'forex' },
  { label: 'Gold (Commodity)', symbol: 'GC=F', cls: 'commodity' },
  { label: 'Bitcoin (Crypto)', symbol: 'BTC-USD', cls: 'crypto' },
  { label: 'US 10Y Yield (FI)', symbol: '^TNX', cls: 'fixed_income' },
  { label: 'VIX / Macro', symbol: '^VIX', cls: 'macro' },
];

export const UniversalPredictorPanel: React.FC<Props> = ({ defaultTicker = 'RELIANCE.NS' }) => {
  const [engineMode, setEngineMode] = useState<'global_equity' | 'multi_asset'>('global_equity');
  const [symbol, setSymbol] = useState(defaultTicker);
  const [queryInput, setQueryInput] = useState(defaultTicker);
  const [selectedAuditHorizon, setSelectedAuditHorizon] = useState<'1D' | '5D' | '1M' | '3M'>('1D');
  const [adapters, setAdapters] = useState<UniversalAdapterItem[]>([]);
  const [globalForecast, setGlobalForecast] = useState<GlobalEquityForecastResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<GlobalEquityBenchmarksResponse | null>(null);
  const [monitoring, setMonitoring] = useState<GlobalEquityMonitoringResponse | null>(null);
  const [dataIntel, setDataIntel] = useState<SymbolDataIntelligenceResponse | null>(null);
  const [forecast, setForecast] = useState<UniversalForecastResponse | null>(null);
  const [evalStore, setEvalStore] = useState<UniversalEvaluationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [retrainingGlobal, setRetrainingGlobal] = useState(false);
  const [settling, setSettling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async (sym: string, mode: 'global_equity' | 'multi_asset') => {
    setLoading(true);
    setError(null);
    try {
      if (mode === 'global_equity') {
        const [gf, ev, di] = await Promise.all([
          api.getGlobalEquityForecast(sym, '1D,5D,1M,3M,6M,1Y'),
          api.getUniversalEvaluations(sym),
          api.getSymbolDataIntelligence(sym).catch(() => null),
        ]);
        setGlobalForecast(gf);
        setEvalStore(ev);
        setDataIntel(di);
      } else {
        const [fc, ev] = await Promise.all([
          api.getUniversalForecast(sym, '1D,5D,1M,3M,6M,1Y'),
          api.getUniversalEvaluations(sym),
        ]);
        setForecast(fc);
        setEvalStore(ev);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Forecast request failed');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    api.getUniversalAdapters().then((res) => setAdapters(res.adapters)).catch(() => {});
    api.getGlobalEquityBenchmarks('1D,5D,1M,3M').then(setBenchmarks).catch(() => {});
    api.getGlobalEquityMonitoring().then(setMonitoring).catch(() => {});
  }, []);

  useEffect(() => {
    loadData(symbol, engineMode);
  }, [symbol, engineMode, loadData]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = queryInput.trim().toUpperCase();
    if (cleaned) setSymbol(cleaned);
  };

  const handleRetrainGlobal = async () => {
    setRetrainingGlobal(true);
    setError(null);
    try {
      const bm = await api.retrainGlobalEquityEngine('1D,5D,1M,3M');
      setBenchmarks(bm);
      const mon = await api.getGlobalEquityMonitoring();
      setMonitoring(mon);
      await loadData(symbol, 'global_equity');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Shared pool retrain failed');
    } finally {
      setRetrainingGlobal(false);
    }
  };

  const handleSettle = async () => {
    setSettling(true);
    try {
      const targetSym =
        engineMode === 'global_equity'
          ? globalForecast?.instrument.symbol
          : forecast?.instrument.canonical_symbol || forecast?.instrument.symbol;
      await api.settleUniversalForecasts(targetSym);
      const [ev, mon] = await Promise.all([
        api.getUniversalEvaluations(targetSym),
        api.getGlobalEquityMonitoring().catch(() => null),
      ]);
      setEvalStore(ev);
      if (mon) setMonitoring(mon);
    } finally {
      setSettling(false);
    }
  };

  const handleRollbackSnapshot = async (snapshotId: string) => {
    setError(null);
    try {
      await api.rollbackGlobalEquitySnapshot(snapshotId);
      const mon = await api.getGlobalEquityMonitoring();
      setMonitoring(mon);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rollback failed');
    }
  };

  const activeAuditHorizonData = benchmarks?.by_horizon?.[selectedAuditHorizon];

  return (
    <div className="space-y-6">
      {/* Header, Engine Mode Switch & Ticker Search */}
      <div className="rounded-xl border border-amber-500/30 bg-[#13151c] p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Globe2 className="h-5 w-5 text-amber-400" />
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-bold text-white">
                  {engineMode === 'global_equity'
                    ? 'Universal Stock Intelligence Engine v2 (Audited Shared Multi-Stock Pool)'
                    : 'Universal 7-Asset-Class Multi-Horizon Forecasting Engine'}
                </h2>
                <span className="rounded bg-amber-500/15 px-2 py-0.5 text-[10px] font-mono uppercase tracking-wider text-amber-300">
                  {engineMode === 'global_equity' ? 'NSE · BSE · NYSE · NASDAQ' : '1D → 1Y'}
                </span>
              </div>
              <p className="text-xs text-stone-400">
                {engineMode === 'global_equity'
                  ? 'Exchange-balanced shared ensemble + embargoed calibration + untouched chronological holdout verification'
                  : 'Asset-adapted calendars, GARCH(1,1) conditional volatility, independent horizon ensembles & conformal bounds'}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-[#2a2e3b] bg-[#0e1015] p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setEngineMode('global_equity')}
                className={`rounded-md px-3 py-1 font-medium transition ${
                  engineMode === 'global_equity' ? 'bg-amber-500 text-stone-950 font-semibold' : 'text-stone-400 hover:text-stone-200'
                }`}
              >
                Shared Equity Engine
              </button>
              <button
                type="button"
                onClick={() => setEngineMode('multi_asset')}
                className={`rounded-md px-3 py-1 font-medium transition ${
                  engineMode === 'multi_asset' ? 'bg-amber-500 text-stone-950 font-semibold' : 'text-stone-400 hover:text-stone-200'
                }`}
              >
                7-Class Multi-Asset
              </button>
            </div>

            <form onSubmit={handleSubmit} className="flex items-center gap-2">
              <input
                type="text"
                value={queryInput}
                onChange={(e) => setQueryInput(e.target.value)}
                placeholder={engineMode === 'global_equity' ? 'RELIANCE.NS, NVDA, ROSSARI.BO...' : 'SPY, USDINR=X, GC=F, BTC-USD...'}
                className="w-56 rounded border border-[#2a2e3b] bg-[#0e1015] px-3 py-1.5 text-xs font-mono text-white focus:border-amber-400 focus:outline-none"
              />
              <button
                type="submit"
                disabled={loading}
                className="rounded bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-stone-950 hover:bg-amber-400 disabled:opacity-50"
              >
                {loading ? 'Analyzing…' : 'Forecast Stock'}
              </button>
            </form>
          </div>
        </div>

        {/* Presets */}
        <div className="flex flex-wrap gap-1.5">
          {(engineMode === 'global_equity' ? EQUITY_PRESETS : ASSET_QUICK_PRESETS).map((p) => {
            const activeSym =
              engineMode === 'global_equity'
                ? globalForecast?.instrument.symbol
                : forecast?.instrument.canonical_symbol || forecast?.instrument.symbol;
            return (
              <button
                key={p.symbol}
                type="button"
                onClick={() => {
                  setQueryInput(p.symbol);
                  setSymbol(p.symbol);
                }}
                className={`rounded border px-2.5 py-1 text-[11px] font-medium transition ${
                  activeSym === p.symbol || symbol === p.symbol
                    ? 'border-amber-400 bg-amber-500/15 text-amber-200'
                    : 'border-[#252936] bg-[#0e1015] text-stone-400 hover:border-stone-600 hover:text-stone-200'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>

        {/* Instrument & Risk Ribbon for Global Equity Mode */}
        {engineMode === 'global_equity' && globalForecast && (
          <div className="grid grid-cols-2 gap-3 rounded-lg border border-[#242834] bg-[#0e1015] p-3 text-xs sm:grid-cols-6">
            <div>
              <span className="text-stone-500">Exchange &amp; CCY</span>
              <p className="font-mono font-semibold text-amber-300">
                {globalForecast.instrument.exchange_bucket} ({globalForecast.instrument.quote_currency})
              </p>
            </div>
            <div>
              <span className="text-stone-500">Architecture</span>
              <p className="font-mono text-stone-200">Shared Pool v2</p>
            </div>
            <div>
              <span className="text-stone-500">Coverage</span>
              <p className="font-mono text-stone-200">
                {globalForecast.provenance.history_bars} bars ({globalForecast.provenance.data_source})
              </p>
            </div>
            <div>
              <span className="text-stone-500">HMM Regime</span>
              <p className="font-mono text-amber-300">
                {globalForecast.regime.label} ({(globalForecast.regime.confidence * 100).toFixed(0)}%)
              </p>
            </div>
            <div>
              <span className="text-stone-500">Daily VaR 95%</span>
              <p className="font-mono text-rose-300">
                {globalForecast.risk_analysis ? `-${globalForecast.risk_analysis.daily_var_95_pct.toFixed(2)}%` : 'N/A'}
              </p>
            </div>
            <div>
              <span className="text-stone-500">Hist Max Drawdown</span>
              <p className="font-mono text-rose-400">
                {globalForecast.risk_analysis ? `${globalForecast.risk_analysis.historical_max_drawdown_pct.toFixed(2)}%` : 'N/A'}
              </p>
            </div>
          </div>
        )}

        {/* Provenance Bar for 7-Asset Mode */}
        {engineMode === 'multi_asset' && forecast && (
          <div className="grid grid-cols-2 gap-3 rounded-lg border border-[#242834] bg-[#0e1015] p-3 text-xs sm:grid-cols-5">
            <div>
              <span className="text-stone-500">Asset Class</span>
              <p className="font-mono font-semibold uppercase text-amber-300">
                {forecast.instrument.asset_class} ({forecast.instrument.quote_currency})
              </p>
            </div>
            <div>
              <span className="text-stone-500">Calendar &amp; TZ</span>
              <p className="font-mono text-stone-200">
                {forecast.instrument.trading_calendar} &bull; {forecast.instrument.timezone}
              </p>
            </div>
            <div>
              <span className="text-stone-500">Coverage Window</span>
              <p className="font-mono text-stone-200">
                {forecast.provenance.available_history_start} &rarr; {forecast.provenance.available_history_end} ({forecast.provenance.history_bars} bars)
              </p>
            </div>
            <div>
              <span className="text-stone-500">Data Source</span>
              <p className={`font-mono font-semibold ${forecast.provenance.data_source === 'synthetic_fallback' ? 'text-rose-400' : 'text-emerald-400'}`}>
                {forecast.provenance.data_source}
              </p>
            </div>
            <div>
              <span className="text-stone-500">HMM Regime</span>
              <p className="font-mono text-amber-300">
                {forecast.regime.label} ({(forecast.regime.confidence * 100).toFixed(0)}%)
              </p>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{error}</span>
          {/* Milestone 14: Feature Ablation, Adaptive Regime Intelligence, Non-Overlapping Horizon & PIT Data Intelligence */}
          {activeAuditHorizonData?.supported && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 border-t border-[#22252f] pt-4">
              {activeAuditHorizonData.feature_ablation && (
                <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-stone-200">
                    <span>Causal Feature Ablation ({selectedAuditHorizon})</span>
                    <span className="font-mono text-[10px] text-stone-400">
                      PIT Fund Cov: {activeAuditHorizonData.feature_ablation.pit_fund_holdout_coverage_pct}% &bull; News:{' '}
                      {activeAuditHorizonData.feature_ablation.pit_news_holdout_coverage_pct}%
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-[10px] font-mono text-stone-300">
                      <thead className="border-b border-[#242834] text-stone-500">
                        <tr>
                          <th className="py-1 pr-2">Stage</th>
                          <th className="py-1 pr-2">Feats</th>
                          <th className="py-1 pr-2">Cov %</th>
                          <th className="py-1 pr-2">Acc %</th>
                          <th className="py-1 pr-2">AUC</th>
                          <th className="py-1">Brier (&Delta;)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a1d26]">
                        {Object.entries(activeAuditHorizonData.feature_ablation.stages).map(([stName, st]) => (
                          <tr key={stName}>
                            <td className="py-1 pr-2 text-stone-200">{stName}</td>
                            <td className="py-1 pr-2">{st.feature_count}</td>
                            <td className="py-1 pr-2">{st.coverage_pct}%</td>
                            <td className="py-1 pr-2">{st.supported ? `${st.directional_accuracy_pct}%` : 'Offline Gap'}</td>
                            <td className="py-1 pr-2">{st.supported ? st.roc_auc ?? 'N/A' : 'N/A'}</td>
                            <td className="py-1">
                              {st.supported ? `${st.brier_score} (${st.brier_delta_vs_tech})` : 'No Fake Fill'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between text-xs font-semibold text-stone-200">
                  <span>Adaptive Regime &amp; Non-Overlapping Diagnostics ({selectedAuditHorizon})</span>
                  {activeAuditHorizonData.adaptive_regime_eval && (
                    <span className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                      Val Winner: {activeAuditHorizonData.adaptive_regime_eval.validation_selected_mode}
                    </span>
                  )}
                </div>
                {activeAuditHorizonData.non_overlapping_eval?.applicable && (
                  <div className="rounded border border-[#242834] bg-[#13151c] p-2 text-[11px] font-mono text-stone-300">
                    <span className="text-amber-300 font-semibold">Non-Overlapping Eval (step={activeAuditHorizonData.non_overlapping_eval.step_sessions}s):</span>{' '}
                    Acc {activeAuditHorizonData.non_overlapping_eval.directional_accuracy_pct ?? 'N/A'}% &bull; Bal{' '}
                    {activeAuditHorizonData.non_overlapping_eval.balanced_accuracy_pct ?? 'N/A'}% &bull; Cycles{' '}
                    {activeAuditHorizonData.non_overlapping_eval.independent_cycles_count} (n={activeAuditHorizonData.non_overlapping_eval.count})
                  </div>
                )}
                {activeAuditHorizonData.per_regime_4state && (
                  <div className="flex flex-wrap gap-1.5 text-[10px] font-mono">
                    {Object.entries(activeAuditHorizonData.per_regime_4state).map(([r4, m4]) => (
                      <div key={r4} className="rounded border border-[#242834] bg-[#13151c] px-2 py-1">
                        <span className="text-stone-400">{r4}:</span>{' '}
                        <strong className="text-stone-100">{m4.directional_accuracy_pct ?? 'N/A'}%</strong> (n={m4.count})
                      </div>
                    ))}
                  </div>
                )}
                {activeAuditHorizonData.adaptive_regime_eval?.yearly_regime_stability && (
                  <div className="max-h-24 overflow-auto text-[10px] font-mono text-stone-400">
                    {activeAuditHorizonData.adaptive_regime_eval.yearly_regime_stability.slice(-6).map((yr) => (
                      <div key={`${yr.split}-${yr.year}`} className="flex justify-between border-b border-[#1a1d26] py-0.5">
                        <span>{yr.split} ({yr.year})</span>
                        <span>LowVol: {yr.low_vol_acc_pct ?? 'N/A'}% | HighVol: {yr.high_vol_acc_pct ?? 'N/A'}%</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {dataIntel && (
            <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2 border-t">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-semibold text-stone-200">
                <span>
                  Point-in-Time Data Intelligence ({dataIntel.symbol} &bull; {dataIntel.exchange})
                </span>
                <span className="font-mono text-[11px] text-amber-300">
                  Quality Score: {dataIntel.data_quality_score}/100 &bull; PIT Fund: {dataIntel.fundamentals.records_visible} &bull; News:{' '}
                  {dataIntel.news_events.events_count}
                </span>
              </div>
              {dataIntel.fundamentals.latest_record && (
                <div className="text-[11px] font-mono text-emerald-300">
                  Latest Filing ({dataIntel.fundamentals.latest_record.fiscal_period_end}, seq #{dataIntel.fundamentals.latest_record.restatement_seq},{' '}
                  {dataIntel.fundamentals.latest_record.accounting_standard}): EPS {dataIntel.fundamentals.latest_record.eps ?? 'N/A'} &bull; Surprise{' '}
                  {dataIntel.fundamentals.latest_record.earnings_surprise_pct ?? 'N/A'}% &bull; Published{' '}
                  {dataIntel.fundamentals.latest_record.publication_timestamp_utc}
                </div>
              )}
              {dataIntel.news_events.events.length > 0 && (
                <div className="space-y-1 text-[10px] font-mono text-stone-300">
                  {dataIntel.news_events.events.slice(0, 3).map((ev) => (
                    <div key={ev.event_id} className="flex justify-between gap-2 border-b border-[#1a1d26] pb-0.5">
                      <span>[{ev.event_type}] {ev.headline}</span>
                      <span className={ev.sentiment_score >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                        {ev.sentiment_score >= 0 ? '+' : ''}{ev.sentiment_score} ({ev.publication_timestamp_utc.slice(0, 10)})
                      </span>
                    </div>
                  ))}
                </div>
              )}
              {dataIntel.limitations.length > 0 && (
                <div className="space-y-0.5 text-[10px] text-stone-500">
                  {dataIntel.limitations.map((lim, i) => (
                    <div key={i}>&bull; {lim}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Global Shared Equity Multi-Horizon Forecasts */}
      {engineMode === 'global_equity' && globalForecast && (
        <div className="rounded-xl border border-[#262933] bg-[#13151c] p-5 shadow-lg space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Global Shared Ensemble Forecasts &mdash; {globalForecast.instrument.display_name} ({globalForecast.instrument.symbol})
              </h3>
              <p className="text-[11px] text-stone-400">
                Exchange-balanced XGBoost + HistGB + RandomForest + Logistic + PyTorch NN with embargoed calibration
              </p>
            </div>
            <span className="font-mono text-[11px] text-stone-400">
              Cutoff: {globalForecast.provenance.data_cutoff_utc.slice(0, 16).replace('T', ' ')} UTC
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-[#262933] font-sans text-[11px] text-stone-400">
                <tr>
                  <th className="py-2 pr-2">Horizon</th>
                  <th className="py-2 px-2">Direction</th>
                  <th className="py-2 px-2">Expected Return &amp; Median</th>
                  <th className="py-2 px-2">80% Conformal Range</th>
                  <th className="py-2 px-2">UP / DOWN / FLAT</th>
                  <th className="py-2 px-2">GARCH Vol</th>
                  <th className="py-2 px-2">Holdout &amp; Calibration</th>
                  <th className="py-2 pl-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1f222c]">
                {globalForecast.horizons.map((h) => {
                  const ccy = globalForecast.instrument.currency_symbol;
                  const abstained = !h.supported || h.abstention_status.includes('ABSTAIN');
                  return (
                    <tr key={h.horizon_code}>
                      <td className="py-2.5 pr-2 font-bold text-white">
                        {h.horizon_code} <span className="text-[10px] font-normal text-stone-500">({h.horizon_sessions}s)</span>
                      </td>
                      {h.supported && h.median_forecast_price !== undefined ? (
                        <>
                          <td className="py-2.5 px-2">
                            <span
                              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-bold ${
                                h.direction_signal === 'UP'
                                  ? 'bg-emerald-500/15 text-emerald-300'
                                  : h.direction_signal === 'DOWN'
                                    ? 'bg-rose-500/15 text-rose-300'
                                    : 'bg-stone-700/40 text-stone-300'
                              }`}
                            >
                              {h.direction_signal === 'UP' ? <TrendingUp className="h-3 w-3" /> : <TrendingDown className="h-3 w-3" />}
                              {h.direction_signal}
                            </span>
                          </td>
                          <td className="py-2.5 px-2">
                            <span className="text-stone-100">{ccy}{h.median_forecast_price.toFixed(2)}</span>{' '}
                            <span className={(h.expected_return_pct ?? 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                              ({(h.expected_return_pct ?? 0) >= 0 ? '+' : ''}{h.expected_return_pct?.toFixed(2)}%)
                            </span>
                          </td>
                          <td className="py-2.5 px-2 text-stone-300">
                            {ccy}{h.lower_interval_price?.toFixed(2)} &ndash; {ccy}{h.upper_interval_price?.toFixed(2)}
                          </td>
                          <td className="py-2.5 px-2">
                            <span className="text-emerald-400">{((h.prob_up ?? 0) * 100).toFixed(0)}%</span> /{' '}
                            <span className="text-rose-400">{((h.prob_down ?? 0) * 100).toFixed(0)}%</span> /{' '}
                            <span className="text-stone-400">{((h.prob_flat ?? 0) * 100).toFixed(0)}%</span>
                          </td>
                          <td className="py-2.5 px-2 text-amber-300">{h.expected_vol_pct?.toFixed(2)}%</td>
                          <td className="py-2.5 px-2 text-stone-300">
                            <div className="text-[11px]">
                              Exch HO: <strong className="text-stone-100">{h.evaluation?.exchange_oos_directional_acc_pct ?? 'N/A'}%</strong>
                            </div>
                            <div className="text-[10px] text-stone-500">
                              {h.calibration_scope} ({h.calibration_method}, Brier {h.evaluation?.brier_score.toFixed(3)})
                            </div>
                          </td>
                        </>
                      ) : (
                        <td colSpan={6} className="py-2.5 px-2 font-sans text-amber-300">
                          {h.reason || 'Insufficient verified history for horizon'}
                        </td>
                      )}
                      <td className="py-2.5 pl-2">
                        <span
                          className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-semibold ${
                            abstained
                              ? 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                              : h.abstention_status === 'CONFIDENT_SIGNAL'
                                ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                                : 'bg-stone-700/40 text-stone-300 border border-stone-600'
                          }`}
                        >
                          {abstained ? <ShieldAlert className="h-3 w-3" /> : <CheckCircle2 className="h-3 w-3" />}
                          {h.abstention_status}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <ul className="space-y-1 border-t border-[#22252f] pt-3 text-[11px] text-stone-500">
            {globalForecast.disclosures.map((d, i) => (
              <li key={i}>&bull; {d}</li>
            ))}
          </ul>
          {/* Milestone 14: Feature Ablation, Adaptive Regime Intelligence, Non-Overlapping Horizon & PIT Data Intelligence */}
          {activeAuditHorizonData?.supported && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 border-t border-[#22252f] pt-4">
              {activeAuditHorizonData.feature_ablation && (
                <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-stone-200">
                    <span>Causal Feature Ablation ({selectedAuditHorizon})</span>
                    <span className="font-mono text-[10px] text-stone-400">
                      PIT Fund Cov: {activeAuditHorizonData.feature_ablation.pit_fund_holdout_coverage_pct}% &bull; News:{' '}
                      {activeAuditHorizonData.feature_ablation.pit_news_holdout_coverage_pct}%
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-[10px] font-mono text-stone-300">
                      <thead className="border-b border-[#242834] text-stone-500">
                        <tr>
                          <th className="py-1 pr-2">Stage</th>
                          <th className="py-1 pr-2">Feats</th>
                          <th className="py-1 pr-2">Cov %</th>
                          <th className="py-1 pr-2">Acc %</th>
                          <th className="py-1 pr-2">AUC</th>
                          <th className="py-1">Brier (&Delta;)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a1d26]">
                        {Object.entries(activeAuditHorizonData.feature_ablation.stages).map(([stName, st]) => (
                          <tr key={stName}>
                            <td className="py-1 pr-2 text-stone-200">{stName}</td>
                            <td className="py-1 pr-2">{st.feature_count}</td>
                            <td className="py-1 pr-2">{st.coverage_pct}%</td>
                            <td className="py-1 pr-2">{st.supported ? `${st.directional_accuracy_pct}%` : 'Offline Gap'}</td>
                            <td className="py-1 pr-2">{st.supported ? st.roc_auc ?? 'N/A' : 'N/A'}</td>
                            <td className="py-1">
                              {st.supported ? `${st.brier_score} (${st.brier_delta_vs_tech})` : 'No Fake Fill'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between text-xs font-semibold text-stone-200">
                  <span>Adaptive Regime &amp; Non-Overlapping Diagnostics ({selectedAuditHorizon})</span>
                  {activeAuditHorizonData.adaptive_regime_eval && (
                    <span className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                      Val Winner: {activeAuditHorizonData.adaptive_regime_eval.validation_selected_mode}
                    </span>
                  )}
                </div>
                {activeAuditHorizonData.non_overlapping_eval?.applicable && (
                  <div className="rounded border border-[#242834] bg-[#13151c] p-2 text-[11px] font-mono text-stone-300">
                    <span className="text-amber-300 font-semibold">Non-Overlapping Eval (step={activeAuditHorizonData.non_overlapping_eval.step_sessions}s):</span>{' '}
                    Acc {activeAuditHorizonData.non_overlapping_eval.directional_accuracy_pct ?? 'N/A'}% &bull; Bal{' '}
                    {activeAuditHorizonData.non_overlapping_eval.balanced_accuracy_pct ?? 'N/A'}% &bull; Cycles{' '}
                    {activeAuditHorizonData.non_overlapping_eval.independent_cycles_count} (n={activeAuditHorizonData.non_overlapping_eval.count})
                  </div>
                )}
                {activeAuditHorizonData.per_regime_4state && (
                  <div className="flex flex-wrap gap-1.5 text-[10px] font-mono">
                    {Object.entries(activeAuditHorizonData.per_regime_4state).map(([r4, m4]) => (
                      <div key={r4} className="rounded border border-[#242834] bg-[#13151c] px-2 py-1">
                        <span className="text-stone-400">{r4}:</span>{' '}
                        <strong className="text-stone-100">{m4.directional_accuracy_pct ?? 'N/A'}%</strong> (n={m4.count})
                      </div>
                    ))}
                  </div>
                )}
                {activeAuditHorizonData.adaptive_regime_eval?.yearly_regime_stability && (
                  <div className="max-h-24 overflow-auto text-[10px] font-mono text-stone-400">
                    {activeAuditHorizonData.adaptive_regime_eval.yearly_regime_stability.slice(-6).map((yr) => (
                      <div key={`${yr.split}-${yr.year}`} className="flex justify-between border-b border-[#1a1d26] py-0.5">
                        <span>{yr.split} ({yr.year})</span>
                        <span>LowVol: {yr.low_vol_acc_pct ?? 'N/A'}% | HighVol: {yr.high_vol_acc_pct ?? 'N/A'}%</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {dataIntel && (
            <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2 border-t">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-semibold text-stone-200">
                <span>
                  Point-in-Time Data Intelligence ({dataIntel.symbol} &bull; {dataIntel.exchange})
                </span>
                <span className="font-mono text-[11px] text-amber-300">
                  Quality Score: {dataIntel.data_quality_score}/100 &bull; PIT Fund: {dataIntel.fundamentals.records_visible} &bull; News:{' '}
                  {dataIntel.news_events.events_count}
                </span>
              </div>
              {dataIntel.fundamentals.latest_record && (
                <div className="text-[11px] font-mono text-emerald-300">
                  Latest Filing ({dataIntel.fundamentals.latest_record.fiscal_period_end}, seq #{dataIntel.fundamentals.latest_record.restatement_seq},{' '}
                  {dataIntel.fundamentals.latest_record.accounting_standard}): EPS {dataIntel.fundamentals.latest_record.eps ?? 'N/A'} &bull; Surprise{' '}
                  {dataIntel.fundamentals.latest_record.earnings_surprise_pct ?? 'N/A'}% &bull; Published{' '}
                  {dataIntel.fundamentals.latest_record.publication_timestamp_utc}
                </div>
              )}
              {dataIntel.news_events.events.length > 0 && (
                <div className="space-y-1 text-[10px] font-mono text-stone-300">
                  {dataIntel.news_events.events.slice(0, 3).map((ev) => (
                    <div key={ev.event_id} className="flex justify-between gap-2 border-b border-[#1a1d26] pb-0.5">
                      <span>[{ev.event_type}] {ev.headline}</span>
                      <span className={ev.sentiment_score >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                        {ev.sentiment_score >= 0 ? '+' : ''}{ev.sentiment_score} ({ev.publication_timestamp_utc.slice(0, 10)})
                      </span>
                    </div>
                  ))}
                </div>
              )}
              {dataIntel.limitations.length > 0 && (
                <div className="space-y-0.5 text-[10px] text-stone-500">
                  {dataIntel.limitations.map((lim, i) => (
                    <div key={i}>&bull; {lim}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Milestone 12: Untouched Holdout Matrix, Universe Integrity & Multi-Model Audit */}
      {engineMode === 'global_equity' && benchmarks && (
        <div className="rounded-xl border border-[#262933] bg-[#13151c] p-5 shadow-lg space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <BarChart3 className="h-4 w-4 text-amber-400" />
                <h3 className="text-sm font-semibold text-white">
                  Untouched Chronological Holdout Audit (Primary {benchmarks.primary_horizon || '1D'} vs {benchmarks.target_directional_accuracy_pct}% Research Target)
                </h3>
              </div>
              <p className="text-[11px] text-stone-400">
                Admitted {benchmarks.universe_manifest?.included_count ?? benchmarks.universe_stocks.length} clean individual equities &bull; Excluded{' '}
                {benchmarks.universe_manifest?.excluded_count ?? 0} FX/ETF/duplicate caches &bull; Unique stock-dates:{' '}
                {benchmarks.unique_stock_dates_evaluated ?? benchmarks.overall_oos.count}
              </p>
            </div>
            <button
              type="button"
              onClick={handleRetrainGlobal}
              disabled={retrainingGlobal}
              className="inline-flex items-center gap-1.5 rounded border border-[#2c303d] bg-[#181b24] px-3 py-1.5 text-xs text-stone-200 hover:border-amber-400 disabled:opacity-50"
            >
              <Layers className={`h-3.5 w-3.5 text-amber-400 ${retrainingGlobal ? 'animate-spin' : ''}`} />
              {retrainingGlobal ? 'Rebuilding & Persisting Snapshot…' : 'Retrain & Log Snapshot'}
            </button>
          </div>

          {/* Primary Horizon (1D) Exchange Cards — NEVER cross-horizon inflated */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-amber-500/30 bg-[#0e1015] p-3">
              <div className="text-[10px] font-mono uppercase text-amber-300">
                Primary {benchmarks.primary_horizon} Holdout ({benchmarks.overall_oos.unique_stocks} stocks)
              </div>
              <div className="mt-1 text-lg font-bold font-mono text-stone-100">
                {benchmarks.overall_oos.directional_accuracy_pct ?? 'N/A'}%{' '}
                <span className="text-[11px] font-normal text-stone-400">
                  (Bal {benchmarks.overall_oos.balanced_accuracy_pct ?? 'N/A'}%)
                </span>
              </div>
              <div className="text-[10px] font-mono text-stone-500">
                95% CI [{benchmarks.overall_oos.ci_95_lower_pct}%, {benchmarks.overall_oos.ci_95_upper_pct}%] &bull; Brier{' '}
                {benchmarks.overall_oos.brier_score} (Prev {benchmarks.overall_oos.prevalence_brier_baseline})
              </div>
            </div>
            {Object.entries(benchmarks.by_exchange_oos).map(([ex, m]) => (
              <div key={ex} className="rounded-lg border border-[#242834] bg-[#0e1015] p-3">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[10px] font-mono uppercase text-stone-400">
                    {ex} ({m.unique_stocks ?? 0} stocks)
                  </span>
                  {m.diversity_warning && (
                    <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[9px] font-mono text-amber-300">
                      LOW DIV
                    </span>
                  )}
                </div>
                <div className="mt-1 text-lg font-bold font-mono text-stone-100">
                  {m.directional_accuracy_pct ?? 'N/A'}%{' '}
                  <span className="text-[11px] font-normal text-stone-400">
                    (Bal {m.balanced_accuracy_pct ?? 'N/A'}%)
                  </span>
                </div>
                <div className="text-[10px] font-mono text-stone-500">
                  n={m.count} &bull; AUC {m.roc_auc ?? 'N/A'} &bull; Brier {m.brier_score ?? 'N/A'} (Prev {m.prevalence_brier_baseline ?? 'N/A'})
                </div>
              </div>
            ))}
          </div>

          {/* Per-Horizon Untouched Holdout Matrix + Aligned Window Summary */}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-[#262933] text-[10px] uppercase text-stone-500">
                <tr>
                  <th className="py-2 pr-3">Horizon</th>
                  <th className="py-2 pr-3">Holdout Window</th>
                  <th className="py-2 pr-3">Acc / Bal Acc</th>
                  <th className="py-2 pr-3">95% CI</th>
                  <th className="py-2 pr-3">NSE India</th>
                  <th className="py-2 pr-3">US Stocks</th>
                  <th className="py-2 pr-3">Brier vs Prev (BSS)</th>
                  <th className="py-2">ECE / Calibrator</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1f222c] text-stone-300">
                {Object.entries(benchmarks.by_horizon).map(([hc, hb]) => (
                  <tr
                    key={hc}
                    onClick={() => (['1D', '5D', '1M', '3M'].includes(hc) ? setSelectedAuditHorizon(hc as '1D' | '5D' | '1M' | '3M') : undefined)}
                    className={`cursor-pointer transition hover:bg-[#181b24] ${selectedAuditHorizon === hc ? 'bg-[#1a1d28]' : ''}`}
                  >
                    <td className="py-2 pr-3 font-bold text-amber-300">{hc}</td>
                    {hb.supported && hb.overall ? (
                      <>
                        <td className="py-2 pr-3 text-stone-400">
                          {hb.holdout_period?.start} → {hb.holdout_period?.end} (n={hb.holdout_evaluated_rows} &bull;{' '}
                          {hb.overall.effective_independent_periods ?? '?'} eff. cycles)
                        </td>
                        <td className="py-2 pr-3 font-semibold text-stone-100">
                          {hb.overall.directional_accuracy_pct}% / {hb.overall.balanced_accuracy_pct}%
                        </td>
                        <td className="py-2 pr-3 text-stone-400">
                          [{hb.overall.ci_95_lower_pct}%, {hb.overall.ci_95_upper_pct}%]
                        </td>
                        <td className="py-2 pr-3">{hb.by_exchange?.NSE_INDIA?.directional_accuracy_pct ?? 'N/A'}%</td>
                        <td className="py-2 pr-3">{hb.by_exchange?.US_NASDAQ_NYSE?.directional_accuracy_pct ?? 'N/A'}%</td>
                        <td className="py-2 pr-3">
                          {hb.overall.brier_score} vs {hb.overall.prevalence_brier_baseline}{' '}
                          <span className={(hb.overall.brier_skill_score ?? 0) > 0 ? 'text-emerald-400' : 'text-rose-400'}>
                            ({hb.overall.brier_skill_score})
                          </span>
                        </td>
                        <td className="py-2">
                          {hb.overall.ece_score} / <span className="text-amber-200">{hb.calibration_method}</span>
                        </td>
                      </>
                    ) : (
                      <td colSpan={7} className="py-2 text-stone-500">{hb.reason || 'Unsupported'}</td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Model Family & Baseline Comparison + Feature Importance Stability */}
          {activeAuditHorizonData?.supported && activeAuditHorizonData.model_comparison && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-3 border-t border-[#22252f] pt-4">
              <div className="lg:col-span-2">
                <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-stone-200">
                  <Cpu className="h-3.5 w-3.5 text-amber-400" />
                  Untouched Holdout Model Family Benchmark ({selectedAuditHorizon} &bull; click row above to switch horizon)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-[11px] font-mono">
                    <thead className="border-b border-[#262933] text-stone-500">
                      <tr>
                        <th className="py-1.5 pr-2">Model / Baseline</th>
                        <th className="py-1.5 pr-2">Dir Acc %</th>
                        <th className="py-1.5 pr-2">Bal Acc %</th>
                        <th className="py-1.5 pr-2">ROC-AUC</th>
                        <th className="py-1.5 pr-2">Brier / BSS</th>
                        <th className="py-1.5">ECE</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1f222c] text-stone-300">
                      {Object.entries(activeAuditHorizonData.model_comparison).map(([mName, mc]) => (
                        <tr key={mName} className={mName === 'shared_calibrated_ensemble' ? 'bg-amber-500/5 font-semibold text-amber-200' : ''}>
                          <td className="py-1.5 pr-2">{mName}</td>
                          <td className="py-1.5 pr-2">{mc.directional_accuracy_pct ?? 'N/A'}%</td>
                          <td className="py-1.5 pr-2">{mc.balanced_accuracy_pct ?? 'N/A'}%</td>
                          <td className="py-1.5 pr-2">{mc.roc_auc ?? 'N/A'}</td>
                          <td className="py-1.5 pr-2">{mc.brier_score ?? 'N/A'} ({mc.brier_skill_score ?? 'N/A'})</td>
                          <td className="py-1.5">{mc.ece_score ?? 'N/A'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3 space-y-2">
                <div className="text-[11px] font-semibold text-stone-200">
                  Top Features &amp; Fold Stability ({selectedAuditHorizon})
                </div>
                <div className="text-[10px] font-mono text-stone-400">
                  Cross-fold Spearman rank stability:{' '}
                  <strong className="text-amber-300">{activeAuditHorizonData.feature_stability?.mean_fold_spearman ?? 'N/A'}</strong>
                </div>
                <div className="space-y-1 text-[11px] font-mono">
                  {(activeAuditHorizonData.feature_stability?.top_features || []).slice(0, 6).map((tf) => (
                    <div key={tf.feature} className="flex justify-between text-stone-300">
                      <span>{tf.feature}</span>
                      <span className="text-amber-300">{(tf.mean_importance * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
                {benchmarks.aligned_window_comparison?.available && (
                  <div className="border-t border-[#22252f] pt-2 text-[10px] text-stone-500">
                    Aligned common holdout window: {benchmarks.aligned_window_comparison.window_start} →{' '}
                    {benchmarks.aligned_window_comparison.window_end}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Milestone 13: Dual-Window Replication, Reliability Chart, Selective Coverage & Per-Stock Breakdown */}
          {activeAuditHorizonData?.supported && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 border-t border-[#22252f] pt-4">
              {/* Independent Replication & Regime Split & Confusion Matrix */}
              <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-3">
                <div className="text-xs font-semibold text-stone-200">
                  Independent Two-Window Replication &amp; Regime Breakdown ({selectedAuditHorizon})
                </div>
                {activeAuditHorizonData.independent_replication?.available ? (
                  <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                    <div className="rounded border border-[#242834] bg-[#13151c] p-2">
                      <div className="text-[10px] text-stone-500">Window 1 (Prior Untouched)</div>
                      <div className="text-stone-200">
                        {activeAuditHorizonData.independent_replication.window_1_period?.start} →{' '}
                        {activeAuditHorizonData.independent_replication.window_1_period?.end}
                      </div>
                      <div className="mt-1 text-amber-300">
                        PyTorch NN: {activeAuditHorizonData.independent_replication.pytorch_nn_window_1_acc_pct}% (AUC{' '}
                        {activeAuditHorizonData.independent_replication.pytorch_nn_window_1_auc ?? 'N/A'})
                      </div>
                      <div className="text-stone-400">
                        Ensemble: {activeAuditHorizonData.independent_replication.ensemble_window_1_acc_pct}% (Maj{' '}
                        {activeAuditHorizonData.independent_replication.window_1_majority_baseline_pct}%)
                      </div>
                    </div>
                    <div className="rounded border border-[#242834] bg-[#13151c] p-2">
                      <div className="text-[10px] text-stone-500">Window 2 (Preserved M12)</div>
                      <div className="text-stone-200">
                        {activeAuditHorizonData.independent_replication.window_2_period?.start} →{' '}
                        {activeAuditHorizonData.independent_replication.window_2_period?.end}
                      </div>
                      <div className="mt-1 text-amber-300">
                        PyTorch NN: {activeAuditHorizonData.independent_replication.pytorch_nn_window_2_acc_pct}% (AUC{' '}
                        {activeAuditHorizonData.independent_replication.pytorch_nn_window_2_auc ?? 'N/A'})
                      </div>
                      <div className="text-stone-400">
                        Ensemble: {activeAuditHorizonData.independent_replication.ensemble_window_2_acc_pct}% (W1 Beats Maj:{' '}
                        {activeAuditHorizonData.independent_replication.pytorch_nn_beats_w1_majority ? 'YES' : 'NO'})
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="text-[11px] text-stone-500">
                    {activeAuditHorizonData.independent_replication?.reason || 'Replication unavailable.'}
                  </p>
                )}

                {activeAuditHorizonData.per_regime && (
                  <div className="flex flex-wrap gap-2 text-[11px] font-mono">
                    {Object.entries(activeAuditHorizonData.per_regime).map(([rg, rm]) => (
                      <div key={rg} className="rounded border border-[#242834] bg-[#13151c] px-2.5 py-1.5">
                        <span className="text-stone-400">{rg}:</span>{' '}
                        <strong className="text-stone-100">{rm.directional_accuracy_pct}%</strong> (n={rm.count}, AUC {rm.roc_auc ?? 'N/A'})
                      </div>
                    ))}
                  </div>
                )}

                {activeAuditHorizonData.overall?.confusion_matrix && (
                  <div className="text-[11px] font-mono text-stone-400">
                    Confusion Matrix (W2):{' '}
                    <span className="text-emerald-300">TP {activeAuditHorizonData.overall.confusion_matrix.tp}</span> /{' '}
                    <span className="text-rose-300">FP {activeAuditHorizonData.overall.confusion_matrix.fp}</span> /{' '}
                    <span className="text-emerald-300">TN {activeAuditHorizonData.overall.confusion_matrix.tn}</span> /{' '}
                    <span className="text-rose-300">FN {activeAuditHorizonData.overall.confusion_matrix.fn}</span>
                  </div>
                )}

                {activeAuditHorizonData.selective_coverage_curve && (
                  <div className="overflow-x-auto">
                    <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-stone-400">
                      Selective Confidence Coverage Curve (Threshold vs Full 100% Coverage)
                    </div>
                    <table className="w-full text-left text-[10px] font-mono text-stone-300">
                      <thead className="border-b border-[#242834] text-stone-500">
                        <tr>
                          <th className="py-1 pr-2">Min Edge</th>
                          <th className="py-1 pr-2">Coverage %</th>
                          <th className="py-1 pr-2">Count</th>
                          <th className="py-1 pr-2">Dir Acc %</th>
                          <th className="py-1">Bal Acc %</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeAuditHorizonData.selective_coverage_curve.map((sc) => (
                          <tr key={sc.min_edge_threshold} className={sc.validation_selected ? 'bg-amber-500/10' : ''}>
                            <td className="py-1 pr-2">
                              &ge; {(sc.min_edge_threshold * 100).toFixed(0)}%{' '}
                              {sc.validation_selected && <span className="text-[9px] text-amber-300">[VAL]</span>}
                            </td>
                            <td className="py-1 pr-2 text-amber-300">{sc.coverage_pct}%</td>
                            <td className="py-1 pr-2">{sc.count}</td>
                            <td className="py-1 pr-2">{sc.directional_accuracy_pct ?? 'N/A'}%</td>
                            <td className="py-1">{sc.balanced_accuracy_pct ?? 'N/A'}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* Calibration Reliability Diagram & Per-Stock Holdout Accuracy */}
              <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-3">
                <div className="text-xs font-semibold text-stone-200">
                  Calibration Reliability Curve ({selectedAuditHorizon}) &amp; Per-Stock Holdout Matrix
                </div>
                {activeAuditHorizonData.reliability_bins && activeAuditHorizonData.reliability_bins.length > 0 && (
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={activeAuditHorizonData.reliability_bins.map((b) => ({
                          pred: Number(((b.mean_predicted_prob ?? 0.5) * 100).toFixed(1)),
                          obs: Number(((b.empirical_frequency ?? 0.5) * 100).toFixed(1)),
                          perfect: Number(((b.mean_predicted_prob ?? 0.5) * 100).toFixed(1)),
                        }))}
                      >
                        <CartesianGrid stroke="#22252f" strokeDasharray="3 3" />
                        <XAxis dataKey="pred" tick={{ fill: '#78716c', fontSize: 10 }} unit="%" />
                        <YAxis domain={[0, 100]} tick={{ fill: '#78716c', fontSize: 10 }} unit="%" />
                        <Tooltip contentStyle={{ backgroundColor: '#13151c', borderColor: '#262933', fontSize: 11 }} />
                        <Line type="monotone" dataKey="obs" name="Observed Hit Rate %" stroke="#f59e0b" strokeWidth={2} />
                        <Line type="monotone" dataKey="perfect" name="Perfect Calibration" stroke="#64748b" dot={false} strokeDasharray="4 4" />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}

                {activeAuditHorizonData.by_stock && (
                  <div className="max-h-44 overflow-auto">
                    <table className="w-full text-left text-[10px] font-mono text-stone-300">
                      <thead className="sticky top-0 bg-[#0e1015] border-b border-[#242834] text-stone-500">
                        <tr>
                          <th className="py-1 pr-2">Ticker</th>
                          <th className="py-1 pr-2">Exch</th>
                          <th className="py-1 pr-2">n</th>
                          <th className="py-1 pr-2">Acc %</th>
                          <th className="py-1 pr-2">Bal %</th>
                          <th className="py-1 pr-2">AUC</th>
                          <th className="py-1">Brier</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a1d26]">
                        {Object.entries(activeAuditHorizonData.by_stock)
                          .sort((a, b) => (b[1].directional_accuracy_pct ?? 0) - (a[1].directional_accuracy_pct ?? 0))
                          .map(([symKey, sm]) => (
                            <tr key={symKey}>
                              <td className="py-1 pr-2 font-semibold text-stone-100">{symKey}</td>
                              <td className="py-1 pr-2 text-stone-400">{sm.exchange?.replace('_INDIA', '').replace('_NASDAQ_NYSE', '')}</td>
                              <td className="py-1 pr-2">{sm.count}</td>
                              <td className="py-1 pr-2 text-amber-300">{sm.directional_accuracy_pct}%</td>
                              <td className="py-1 pr-2">{sm.balanced_accuracy_pct}%</td>
                              <td className="py-1 pr-2">{sm.roc_auc ?? 'N/A'}</td>
                              <td className="py-1">{sm.brier_score}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}
          {/* Milestone 14: Feature Ablation, Adaptive Regime Intelligence, Non-Overlapping Horizon & PIT Data Intelligence */}
          {activeAuditHorizonData?.supported && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 border-t border-[#22252f] pt-4">
              {activeAuditHorizonData.feature_ablation && (
                <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-stone-200">
                    <span>Causal Feature Ablation ({selectedAuditHorizon})</span>
                    <span className="font-mono text-[10px] text-stone-400">
                      PIT Fund Cov: {activeAuditHorizonData.feature_ablation.pit_fund_holdout_coverage_pct}% &bull; News:{' '}
                      {activeAuditHorizonData.feature_ablation.pit_news_holdout_coverage_pct}%
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-[10px] font-mono text-stone-300">
                      <thead className="border-b border-[#242834] text-stone-500">
                        <tr>
                          <th className="py-1 pr-2">Stage</th>
                          <th className="py-1 pr-2">Feats</th>
                          <th className="py-1 pr-2">Cov %</th>
                          <th className="py-1 pr-2">Acc %</th>
                          <th className="py-1 pr-2">AUC</th>
                          <th className="py-1">Brier (&Delta;)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a1d26]">
                        {Object.entries(activeAuditHorizonData.feature_ablation.stages).map(([stName, st]) => (
                          <tr key={stName}>
                            <td className="py-1 pr-2 text-stone-200">{stName}</td>
                            <td className="py-1 pr-2">{st.feature_count}</td>
                            <td className="py-1 pr-2">{st.coverage_pct}%</td>
                            <td className="py-1 pr-2">{st.supported ? `${st.directional_accuracy_pct}%` : 'Offline Gap'}</td>
                            <td className="py-1 pr-2">{st.supported ? st.roc_auc ?? 'N/A' : 'N/A'}</td>
                            <td className="py-1">
                              {st.supported ? `${st.brier_score} (${st.brier_delta_vs_tech})` : 'No Fake Fill'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between text-xs font-semibold text-stone-200">
                  <span>Adaptive Regime &amp; Non-Overlapping Diagnostics ({selectedAuditHorizon})</span>
                  {activeAuditHorizonData.adaptive_regime_eval && (
                    <span className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                      Val Winner: {activeAuditHorizonData.adaptive_regime_eval.validation_selected_mode}
                    </span>
                  )}
                </div>
                {activeAuditHorizonData.non_overlapping_eval?.applicable && (
                  <div className="rounded border border-[#242834] bg-[#13151c] p-2 text-[11px] font-mono text-stone-300">
                    <span className="text-amber-300 font-semibold">Non-Overlapping Eval (step={activeAuditHorizonData.non_overlapping_eval.step_sessions}s):</span>{' '}
                    Acc {activeAuditHorizonData.non_overlapping_eval.directional_accuracy_pct ?? 'N/A'}% &bull; Bal{' '}
                    {activeAuditHorizonData.non_overlapping_eval.balanced_accuracy_pct ?? 'N/A'}% &bull; Cycles{' '}
                    {activeAuditHorizonData.non_overlapping_eval.independent_cycles_count} (n={activeAuditHorizonData.non_overlapping_eval.count})
                  </div>
                )}
                {activeAuditHorizonData.per_regime_4state && (
                  <div className="flex flex-wrap gap-1.5 text-[10px] font-mono">
                    {Object.entries(activeAuditHorizonData.per_regime_4state).map(([r4, m4]) => (
                      <div key={r4} className="rounded border border-[#242834] bg-[#13151c] px-2 py-1">
                        <span className="text-stone-400">{r4}:</span>{' '}
                        <strong className="text-stone-100">{m4.directional_accuracy_pct ?? 'N/A'}%</strong> (n={m4.count})
                      </div>
                    ))}
                  </div>
                )}
                {activeAuditHorizonData.adaptive_regime_eval?.yearly_regime_stability && (
                  <div className="max-h-24 overflow-auto text-[10px] font-mono text-stone-400">
                    {activeAuditHorizonData.adaptive_regime_eval.yearly_regime_stability.slice(-6).map((yr) => (
                      <div key={`${yr.split}-${yr.year}`} className="flex justify-between border-b border-[#1a1d26] py-0.5">
                        <span>{yr.split} ({yr.year})</span>
                        <span>LowVol: {yr.low_vol_acc_pct ?? 'N/A'}% | HighVol: {yr.high_vol_acc_pct ?? 'N/A'}%</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {dataIntel && (
            <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2 border-t">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-semibold text-stone-200">
                <span>
                  Point-in-Time Data Intelligence ({dataIntel.symbol} &bull; {dataIntel.exchange})
                </span>
                <span className="font-mono text-[11px] text-amber-300">
                  Quality Score: {dataIntel.data_quality_score}/100 &bull; PIT Fund: {dataIntel.fundamentals.records_visible} &bull; News:{' '}
                  {dataIntel.news_events.events_count}
                </span>
              </div>
              {dataIntel.fundamentals.latest_record && (
                <div className="text-[11px] font-mono text-emerald-300">
                  Latest Filing ({dataIntel.fundamentals.latest_record.fiscal_period_end}, seq #{dataIntel.fundamentals.latest_record.restatement_seq},{' '}
                  {dataIntel.fundamentals.latest_record.accounting_standard}): EPS {dataIntel.fundamentals.latest_record.eps ?? 'N/A'} &bull; Surprise{' '}
                  {dataIntel.fundamentals.latest_record.earnings_surprise_pct ?? 'N/A'}% &bull; Published{' '}
                  {dataIntel.fundamentals.latest_record.publication_timestamp_utc}
                </div>
              )}
              {dataIntel.news_events.events.length > 0 && (
                <div className="space-y-1 text-[10px] font-mono text-stone-300">
                  {dataIntel.news_events.events.slice(0, 3).map((ev) => (
                    <div key={ev.event_id} className="flex justify-between gap-2 border-b border-[#1a1d26] pb-0.5">
                      <span>[{ev.event_type}] {ev.headline}</span>
                      <span className={ev.sentiment_score >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                        {ev.sentiment_score >= 0 ? '+' : ''}{ev.sentiment_score} ({ev.publication_timestamp_utc.slice(0, 10)})
                      </span>
                    </div>
                  ))}
                </div>
              )}
              {dataIntel.limitations.length > 0 && (
                <div className="space-y-0.5 text-[10px] text-stone-500">
                  {dataIntel.limitations.map((lim, i) => (
                    <div key={i}>&bull; {lim}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Existing 7-Class Multi-Asset Horizon Table (when multi_asset selected) */}
      {engineMode === 'multi_asset' && forecast && (
        <div className="rounded-xl border border-[#262933] bg-[#13151c] p-5 shadow-lg space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white">
              Independent Horizon Forecasts ({forecast.instrument.display_name})
            </h3>
            <span className="font-mono text-[11px] text-stone-400">
              Cutoff: {forecast.provenance.data_cutoff_utc.slice(0, 16).replace('T', ' ')} UTC
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-[#262933] font-sans text-[11px] text-stone-400">
                <tr>
                  <th className="py-2 pr-2">Horizon</th>
                  <th className="py-2 px-2">Target Date</th>
                  <th className="py-2 px-2">Median Forecast</th>
                  <th className="py-2 px-2">80% Conformal Band</th>
                  <th className="py-2 px-2">Up / Down / Flat</th>
                  <th className="py-2 px-2">GARCH Vol</th>
                  <th className="py-2 px-2">OOF MAE / Brier</th>
                  <th className="py-2 pl-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1f222c]">
                {forecast.horizons.map((h) => {
                  const ccy = forecast.instrument.currency_symbol;
                  const abstained = !h.supported || h.abstention_status.includes('ABSTAIN');
                  return (
                    <tr key={h.horizon_code}>
                      <td className="py-2 pr-2 font-bold text-white">
                        {h.horizon_code} <span className="text-[10px] font-normal text-stone-500">({h.horizon_sessions}s)</span>
                      </td>
                      <td className="py-2 px-2 text-stone-400">{h.target_date_utc.slice(0, 10)}</td>
                      {h.supported && h.median_forecast_price !== undefined ? (
                        <>
                          <td className="py-2 px-2">
                            <span className="text-stone-100">{ccy}{h.median_forecast_price.toFixed(2)}</span>{' '}
                            <span className={(h.expected_return_pct ?? 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                              ({(h.expected_return_pct ?? 0) >= 0 ? '+' : ''}{h.expected_return_pct?.toFixed(2)}%)
                            </span>
                          </td>
                          <td className="py-2 px-2 text-stone-300">
                            {ccy}{h.lower_interval_price?.toFixed(2)} &ndash; {ccy}{h.upper_interval_price?.toFixed(2)}
                          </td>
                          <td className="py-2 px-2">
                            <span className="text-emerald-400">{((h.prob_up ?? 0) * 100).toFixed(0)}%</span> /{' '}
                            <span className="text-rose-400">{((h.prob_down ?? 0) * 100).toFixed(0)}%</span> /{' '}
                            <span className="text-stone-400">{((h.prob_flat ?? 0) * 100).toFixed(0)}%</span>
                          </td>
                          <td className="py-2 px-2 text-amber-300">{h.expected_vol_pct.toFixed(2)}%</td>
                          <td className="py-2 px-2 text-stone-300">
                            {h.evaluation?.mae_pct.toFixed(2)}% / {h.evaluation?.brier_score.toFixed(3)}
                          </td>
                        </>
                      ) : (
                        <td colSpan={5} className="py-2 px-2 font-sans text-amber-300/90">
                          {h.reason || 'Insufficient historical depth for purged horizon validation'}
                        </td>
                      )}
                      <td className="py-2 pl-2">
                        <span
                          className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-semibold ${
                            abstained
                              ? 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                              : 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30'
                          }`}
                        >
                          {abstained ? <ShieldAlert className="h-3 w-3" /> : <CheckCircle2 className="h-3 w-3" />}
                          {h.abstention_status}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="text-[11px] text-stone-500">{forecast.disclosure}</p>
          {/* Milestone 14: Feature Ablation, Adaptive Regime Intelligence, Non-Overlapping Horizon & PIT Data Intelligence */}
          {activeAuditHorizonData?.supported && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 border-t border-[#22252f] pt-4">
              {activeAuditHorizonData.feature_ablation && (
                <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-stone-200">
                    <span>Causal Feature Ablation ({selectedAuditHorizon})</span>
                    <span className="font-mono text-[10px] text-stone-400">
                      PIT Fund Cov: {activeAuditHorizonData.feature_ablation.pit_fund_holdout_coverage_pct}% &bull; News:{' '}
                      {activeAuditHorizonData.feature_ablation.pit_news_holdout_coverage_pct}%
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-[10px] font-mono text-stone-300">
                      <thead className="border-b border-[#242834] text-stone-500">
                        <tr>
                          <th className="py-1 pr-2">Stage</th>
                          <th className="py-1 pr-2">Feats</th>
                          <th className="py-1 pr-2">Cov %</th>
                          <th className="py-1 pr-2">Acc %</th>
                          <th className="py-1 pr-2">AUC</th>
                          <th className="py-1">Brier (&Delta;)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a1d26]">
                        {Object.entries(activeAuditHorizonData.feature_ablation.stages).map(([stName, st]) => (
                          <tr key={stName}>
                            <td className="py-1 pr-2 text-stone-200">{stName}</td>
                            <td className="py-1 pr-2">{st.feature_count}</td>
                            <td className="py-1 pr-2">{st.coverage_pct}%</td>
                            <td className="py-1 pr-2">{st.supported ? `${st.directional_accuracy_pct}%` : 'Offline Gap'}</td>
                            <td className="py-1 pr-2">{st.supported ? st.roc_auc ?? 'N/A' : 'N/A'}</td>
                            <td className="py-1">
                              {st.supported ? `${st.brier_score} (${st.brier_delta_vs_tech})` : 'No Fake Fill'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between text-xs font-semibold text-stone-200">
                  <span>Adaptive Regime &amp; Non-Overlapping Diagnostics ({selectedAuditHorizon})</span>
                  {activeAuditHorizonData.adaptive_regime_eval && (
                    <span className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                      Val Winner: {activeAuditHorizonData.adaptive_regime_eval.validation_selected_mode}
                    </span>
                  )}
                </div>
                {activeAuditHorizonData.non_overlapping_eval?.applicable && (
                  <div className="rounded border border-[#242834] bg-[#13151c] p-2 text-[11px] font-mono text-stone-300">
                    <span className="text-amber-300 font-semibold">Non-Overlapping Eval (step={activeAuditHorizonData.non_overlapping_eval.step_sessions}s):</span>{' '}
                    Acc {activeAuditHorizonData.non_overlapping_eval.directional_accuracy_pct ?? 'N/A'}% &bull; Bal{' '}
                    {activeAuditHorizonData.non_overlapping_eval.balanced_accuracy_pct ?? 'N/A'}% &bull; Cycles{' '}
                    {activeAuditHorizonData.non_overlapping_eval.independent_cycles_count} (n={activeAuditHorizonData.non_overlapping_eval.count})
                  </div>
                )}
                {activeAuditHorizonData.per_regime_4state && (
                  <div className="flex flex-wrap gap-1.5 text-[10px] font-mono">
                    {Object.entries(activeAuditHorizonData.per_regime_4state).map(([r4, m4]) => (
                      <div key={r4} className="rounded border border-[#242834] bg-[#13151c] px-2 py-1">
                        <span className="text-stone-400">{r4}:</span>{' '}
                        <strong className="text-stone-100">{m4.directional_accuracy_pct ?? 'N/A'}%</strong> (n={m4.count})
                      </div>
                    ))}
                  </div>
                )}
                {activeAuditHorizonData.adaptive_regime_eval?.yearly_regime_stability && (
                  <div className="max-h-24 overflow-auto text-[10px] font-mono text-stone-400">
                    {activeAuditHorizonData.adaptive_regime_eval.yearly_regime_stability.slice(-6).map((yr) => (
                      <div key={`${yr.split}-${yr.year}`} className="flex justify-between border-b border-[#1a1d26] py-0.5">
                        <span>{yr.split} ({yr.year})</span>
                        <span>LowVol: {yr.low_vol_acc_pct ?? 'N/A'}% | HighVol: {yr.high_vol_acc_pct ?? 'N/A'}%</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {dataIntel && (
            <div className="rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5 space-y-2 border-t">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-semibold text-stone-200">
                <span>
                  Point-in-Time Data Intelligence ({dataIntel.symbol} &bull; {dataIntel.exchange})
                </span>
                <span className="font-mono text-[11px] text-amber-300">
                  Quality Score: {dataIntel.data_quality_score}/100 &bull; PIT Fund: {dataIntel.fundamentals.records_visible} &bull; News:{' '}
                  {dataIntel.news_events.events_count}
                </span>
              </div>
              {dataIntel.fundamentals.latest_record && (
                <div className="text-[11px] font-mono text-emerald-300">
                  Latest Filing ({dataIntel.fundamentals.latest_record.fiscal_period_end}, seq #{dataIntel.fundamentals.latest_record.restatement_seq},{' '}
                  {dataIntel.fundamentals.latest_record.accounting_standard}): EPS {dataIntel.fundamentals.latest_record.eps ?? 'N/A'} &bull; Surprise{' '}
                  {dataIntel.fundamentals.latest_record.earnings_surprise_pct ?? 'N/A'}% &bull; Published{' '}
                  {dataIntel.fundamentals.latest_record.publication_timestamp_utc}
                </div>
              )}
              {dataIntel.news_events.events.length > 0 && (
                <div className="space-y-1 text-[10px] font-mono text-stone-300">
                  {dataIntel.news_events.events.slice(0, 3).map((ev) => (
                    <div key={ev.event_id} className="flex justify-between gap-2 border-b border-[#1a1d26] pb-0.5">
                      <span>[{ev.event_type}] {ev.headline}</span>
                      <span className={ev.sentiment_score >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                        {ev.sentiment_score >= 0 ? '+' : ''}{ev.sentiment_score} ({ev.publication_timestamp_utc.slice(0, 10)})
                      </span>
                    </div>
                  ))}
                </div>
              )}
              {dataIntel.limitations.length > 0 && (
                <div className="space-y-0.5 text-[10px] text-stone-500">
                  {dataIntel.limitations.map((lim, i) => (
                    <div key={i}>&bull; {lim}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Live Prediction Monitoring (Live vs Holdout Drift & Governance Snapshots) & Adapter Registry */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-[#262933] bg-[#13151c] p-5 shadow-lg space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-1.5">
                <Activity className="h-4 w-4 text-amber-400" />
                <h3 className="text-sm font-semibold text-white">Live vs. Holdout Monitoring &amp; Governance</h3>
              </div>
              <p className="text-xs text-stone-400">Separate live settled outcome accuracy vs. historical holdout</p>
            </div>
            <button
              type="button"
              onClick={handleSettle}
              disabled={settling}
              className="inline-flex items-center gap-1.5 rounded border border-[#2c303d] bg-[#0e1015] px-3 py-1.5 text-xs font-medium text-stone-200 hover:border-amber-400"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${settling ? 'animate-spin' : ''}`} />
              {settling ? 'Settling...' : 'Settle Matured'}
            </button>
          </div>

          {monitoring && (
            <div className="grid grid-cols-3 gap-2 text-xs font-mono">
              <div className="rounded border border-[#242834] bg-[#0e1015] p-2">
                <span className="font-sans text-[10px] text-stone-500">Live Settled / Stored</span>
                <p className="font-semibold text-stone-200">
                  {monitoring.live_settled_count} / {monitoring.live_predictions_count}
                </p>
              </div>
              <div className="rounded border border-[#242834] bg-[#0e1015] p-2">
                <span className="font-sans text-[10px] text-stone-500">Live vs Holdout Acc</span>
                <p className="font-semibold text-amber-300">
                  {monitoring.live_directional_accuracy_pct !== null ? `${monitoring.live_directional_accuracy_pct}%` : 'Pending'} vs{' '}
                  {monitoring.holdout_primary_accuracy_pct ?? 'N/A'}%
                </p>
              </div>
              <div className="rounded border border-[#242834] bg-[#0e1015] p-2">
                <span className="font-sans text-[10px] text-stone-500">Drift Status</span>
                <p className={`font-semibold ${monitoring.degradation_alert ? 'text-rose-400' : 'text-emerald-400'}`}>
                  {monitoring.degradation_alert ? 'DEGRADATION_ALERT' : 'NOMINAL'}
                </p>
              </div>
            </div>
          )}

          {monitoring && monitoring.snapshots && monitoring.snapshots.length > 0 && (
            <div className="space-y-1 text-[10px] font-mono">
              <div className="text-stone-500 uppercase">Immutable Governance Snapshots</div>
              {monitoring.snapshots.slice(0, 3).map((sn) => (
                <div key={sn.snapshot_id} className="flex items-center justify-between rounded border border-[#22252f] bg-[#0e1015] px-2.5 py-1">
                  <span className="text-stone-300">
                    {sn.model_version} &bull; {sn.universe_hash.slice(0, 8)} ({sn.stock_count} eq)
                  </span>
                  <button
                    type="button"
                    onClick={() => handleRollbackSnapshot(sn.snapshot_id)}
                    className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[10px] text-amber-300 hover:bg-amber-500/20"
                  >
                    Rollback Target
                  </button>
                </div>
              ))}
            </div>
          )}

          {evalStore && (
            <div className="max-h-48 overflow-y-auto space-y-1.5 text-xs font-mono">
              {evalStore.records.slice(0, 6).map((rec) => (
                <div key={rec.forecast_id} className="flex items-center justify-between rounded border border-[#22252f] bg-[#0e1015] px-3 py-1.5">
                  <span className="text-stone-200">
                    {rec.symbol} &bull; {rec.horizon_code} ({rec.model_version})
                  </span>
                  <span className="text-stone-400">
                    Med {rec.median_forecast_price.toFixed(2)} | Brier {rec.calibrator_brier.toFixed(3)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-[#262933] bg-[#13151c] p-5 shadow-lg space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white">
              Registered Asset Adapters ({adapters.filter((a) => a.forecast_ready).length}/{adapters.length} Forecast Ready)
            </h3>
            <span className="text-[11px] font-mono text-stone-400">Verified local/live gate</span>
          </div>
          <div className="max-h-64 overflow-y-auto space-y-1.5 text-xs">
            {adapters.map((a) => (
              <button
                key={a.instrument_id}
                type="button"
                onClick={() => {
                  setQueryInput(a.canonical_symbol);
                  setSymbol(a.canonical_symbol);
                  if (a.asset_class !== 'equity') setEngineMode('multi_asset');
                }}
                className="flex w-full items-center justify-between gap-2 rounded border border-[#22252f] bg-[#0e1015] px-3 py-1.5 text-left hover:border-amber-500/50"
              >
                <div className="min-w-0">
                  <span className="font-mono font-semibold text-white">{a.canonical_symbol}</span>{' '}
                  <span className="text-stone-400">&mdash; {a.display_name}</span>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                      a.forecast_ready
                        ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30'
                        : 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                    }`}
                  >
                    {a.forecast_ready ? 'READY' : 'NO FEED'}
                  </span>
                  <span className="rounded bg-[#1a1d26] px-2 py-0.5 font-mono text-[10px] uppercase text-amber-300">
                    {a.asset_class}
                  </span>
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
