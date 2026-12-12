import React, { useCallback, useEffect, useState } from 'react';
import { Award, Cpu, FlaskConical, GitCommit, Globe, ArrowUpRight, ShieldCheck, Sparkles } from 'lucide-react';
import { api } from '../services/api';
import { formatPrice } from '../utils/currency';
import type { ChallengerTrainPayload, FeatureDriftResponse, ModelOverviewItem, RegistryEntry } from '../types';

interface Props {
  ticker: string;
  registry: RegistryEntry[];
  drift: FeatureDriftResponse | null;
  onRefresh: () => Promise<void>;
  onSelectTicker?: (symbol: string) => void;
}

export const MLOpsStudio: React.FC<Props> = ({ ticker, registry, drift, onRefresh, onSelectTicker }) => {
  const [form, setForm] = useState<ChallengerTrainPayload>({
    xgb_weight: 0.5,
    hgb_weight: 0.25,
    gru_weight: 0.25,
    xgb_max_depth: 3,
    gru_epochs: 8,
    embargo_days: 5,
    auto_promote_if_better: true,
  });
  const [training, setTraining] = useState(false);
  const [optimizing, setOptimizing] = useState(false);
  const [settlingAll, setSettlingAll] = useState(false);
  const [promotingId, setPromotingId] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [exchangeFilter, setExchangeFilter] = useState<'INDIA' | 'US' | 'ALL'>('INDIA');
  const [modelFilterText, setModelFilterText] = useState('');
  const [overviewModels, setOverviewModels] = useState<ModelOverviewItem[]>([]);
  const [overviewLoading, setOverviewLoading] = useState(false);

  const handleSettleAll = async () => {
    setSettlingAll(true);
    setBanner(null);
    try {
      const res = await api.settlePending();
      setBanner(res.message);
      if (res.settled_count > 0) {
        await onRefresh();
      }
    } catch (err) {
      setBanner(err instanceof Error ? err.message : 'Settlement failed');
    } finally {
      setSettlingAll(false);
    }
  };

  const loadOverview = useCallback(async (ex: 'INDIA' | 'US' | 'ALL') => {
    setOverviewLoading(true);
    try {
      const items = await api.getAllModelsOverview(ex);
      setOverviewModels(items);
    } catch {
      setOverviewModels([]);
    } finally {
      setOverviewLoading(false);
    }
  }, []);

  useEffect(() => {
    loadOverview(exchangeFilter);
  }, [exchangeFilter, ticker, registry.length, loadOverview]);

  const handleAutoOptimize = async () => {
    setOptimizing(true);
    setBanner(null);
    try {
      const entry = await api.autoOptimize(ticker);
      setBanner(
        `Auto-Optimized ${entry.model_version} (${entry.stage}) — Brier ${entry.brier_score.toFixed(4)}, ROC-AUC ${entry.roc_auc.toFixed(3)}.`
      );
      await onRefresh();
    } catch (err) {
      setBanner(err instanceof Error ? err.message : 'Auto-optimization failed');
    } finally {
      setOptimizing(false);
    }
  };

  const handleTrainChallenger = async (e: React.FormEvent) => {
    e.preventDefault();
    setTraining(true);
    setBanner(null);
    try {
      const entry = await api.trainChallenger(ticker, form);
      setBanner(
        `Trained ${entry.model_version} (${entry.stage}) — Brier ${entry.brier_score.toFixed(4)}, ROC-AUC ${entry.roc_auc.toFixed(3)} in ${entry.training_duration_sec}s.`
      );
      await onRefresh();
    } catch (err) {
      setBanner(err instanceof Error ? err.message : 'Challenger training failed');
    } finally {
      setTraining(false);
    }
  };

  const handlePromote = async (versionId: string) => {
    setPromotingId(versionId);
    try {
      const res = await api.promoteVersion(versionId);
      setBanner(`Promoted ${res.model_version} to active CHAMPION for ${ticker}.`);
      await onRefresh();
    } finally {
      setPromotingId(null);
    }
  };

  const handleRollback = async () => {
    setPromotingId('rollback');
    try {
      const res = await api.rollbackChampion(ticker);
      setBanner(`Rolled back active CHAMPION to ${res.model_version} for ${ticker}.`);
      await onRefresh();
    } catch (err) {
      setBanner(err instanceof Error ? err.message : 'No archived version to rollback');
    } finally {
      setPromotingId(null);
    }
  };

  const activeChampion = registry.find((r) => r.stage === 'CHAMPION');

  return (
    <div className="space-y-6">
      {banner && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-300">
          {banner}
        </div>
      )}

      {/* Indian & Global Champion Models Hub */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-2">
            <Globe className="h-4 w-4 text-amber-400" />
            <div>
              <h3 className="text-sm font-semibold text-white">
                Indian &amp; Global Champion Models Hub
              </h3>
              <p className="text-xs text-slate-400">
                Pre-trained NSE/BSE (₹) &amp; US ($) Champion ensembles with live Tomorrow target projections
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleSettleAll}
              disabled={settlingAll}
              className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20 disabled:opacity-50 transition"
            >
              {settlingAll ? 'Settling...' : 'Settle All Outcomes'}
            </button>
            <input
              type="text"
              value={modelFilterText}
              onChange={(e) => setModelFilterText(e.target.value)}
              placeholder="Filter ticker or signal..."
              className="w-40 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:border-amber-400 focus:outline-none"
            />
            <div className="flex items-center rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
              {(['INDIA', 'US', 'ALL'] as const).map((ex) => (
                <button
                  key={ex}
                  type="button"
                  onClick={() => setExchangeFilter(ex)}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    exchangeFilter === ex
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {ex === 'INDIA' ? 'Indian (₹)' : ex === 'US' ? 'US & Global ($)' : 'All Champions'}
                </button>
              ))}
            </div>
          </div>
        </div>

        {overviewLoading ? (
          <div className="py-6 text-center text-xs text-slate-400">
            Loading registered {exchangeFilter === 'INDIA' ? 'Indian (NSE/BSE)' : exchangeFilter} Champion models...
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3 font-medium">Asset</th>
                  <th className="py-2 pr-3 font-medium">Version</th>
                  <th className="py-2 pr-3 font-medium text-right">Last Close</th>
                  <th className="py-2 pr-3 font-medium text-center">Tomorrow Signal</th>
                  <th className="py-2 pr-3 font-medium text-right">Projected Range (Low–High)</th>
                  <th className="py-2 pr-3 font-medium text-right">Accuracy</th>
                  <th className="py-2 pr-3 font-medium text-right">ROC-AUC</th>
                  <th className="py-2 pr-3 font-medium text-right">Brier</th>
                  <th className="py-2 pr-3 font-medium text-right">Sharpe</th>
                  <th className="py-2 font-medium text-right">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {overviewModels
                  .filter((m) => {
                    const q = modelFilterText.trim().toLowerCase();
                    if (!q) return true;
                    return (
                      m.ticker.toLowerCase().includes(q) ||
                      m.signal_label.toLowerCase().includes(q) ||
                      m.model_version.toLowerCase().includes(q)
                    );
                  })
                  .map((m) => (
                    <tr
                      key={m.ticker}
                      className={`hover:bg-slate-800/40 ${m.ticker === ticker ? 'bg-emerald-500/5' : ''}`}
                    >
                      <td className="py-2.5 pr-3 font-sans">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold text-white">{m.ticker}</span>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                              m.exchange === 'INDIA'
                                ? 'bg-amber-500/15 text-amber-300'
                                : 'bg-sky-500/15 text-sky-300'
                            }`}
                          >
                            {m.exchange} ({m.currency_symbol})
                          </span>
                        </div>
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">{m.model_version}</td>
                      <td className="py-2.5 pr-3 text-right text-white">
                        {formatPrice(m.last_close, m.ticker, m.currency_symbol)}
                      </td>
                      <td className="py-2.5 pr-3 text-center font-sans">
                        <span
                          className={`inline-block rounded px-2 py-0.5 text-[11px] font-semibold ${
                            m.signal_label.includes('BULLISH')
                              ? 'bg-emerald-500/15 text-emerald-400'
                              : m.signal_label.includes('BEARISH')
                                ? 'bg-rose-500/15 text-rose-400'
                                : 'bg-slate-700/60 text-slate-300'
                          }`}
                        >
                          {m.signal_label} ({(m.calibrated_probability * 100).toFixed(1)}%)
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 text-right text-slate-300">
                        {formatPrice(m.predicted_low_price, m.ticker, m.currency_symbol)} –{' '}
                        {formatPrice(m.predicted_high_price, m.ticker, m.currency_symbol)}
                      </td>
                      <td className="py-2.5 pr-3 text-right text-slate-200">
                        {(m.accuracy * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-3 text-right text-sky-400">{m.roc_auc.toFixed(3)}</td>
                      <td className="py-2.5 pr-3 text-right text-emerald-400">{m.brier_score.toFixed(4)}</td>
                      <td className="py-2.5 pr-3 text-right text-slate-200">{m.sharpe_ratio.toFixed(2)}</td>
                      <td className="py-2.5 text-right font-sans">
                        <button
                          type="button"
                          onClick={() => onSelectTicker?.(m.ticker)}
                          className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-emerald-500/40 hover:text-emerald-300"
                        >
                          Open <ArrowUpRight className="h-3 w-3" />
                        </button>
                      </td>
                    </tr>
                  ))}
                {overviewModels.length === 0 && (
                  <tr>
                    <td colSpan={10} className="py-6 text-center font-sans text-slate-500">
                      No registered Champion models found for filter {exchangeFilter}.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Top Row: Active Champion Component Comparison + Challenger Lab */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Component Benchmarks */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-white">
                Champion Ensemble Benchmark ({activeChampion?.model_version || ticker})
              </h3>
            </div>
            <span className="rounded-full bg-emerald-500/15 border border-emerald-500/30 px-2.5 py-0.5 text-[11px] font-mono text-emerald-400">
              CHAMPION
            </span>
          </div>

          {activeChampion ? (
            <>
              <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4 mb-4">
                <div className="rounded-lg bg-slate-950/60 p-2.5 border border-slate-800">
                  <span className="text-slate-500">Brier Score</span>
                  <p className="font-mono font-semibold text-emerald-400">
                    {activeChampion.brier_score.toFixed(4)}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-950/60 p-2.5 border border-slate-800">
                  <span className="text-slate-500">ECE Error</span>
                  <p className="font-mono font-semibold text-slate-200">
                    {activeChampion.ece_score.toFixed(4)}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-950/60 p-2.5 border border-slate-800">
                  <span className="text-slate-500">ROC AUC</span>
                  <p className="font-mono font-semibold text-sky-400">
                    {activeChampion.roc_auc.toFixed(3)}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-950/60 p-2.5 border border-slate-800">
                  <span className="text-slate-500">OOF Sharpe</span>
                  <p className="font-mono font-semibold text-violet-400">
                    {activeChampion.sharpe_ratio.toFixed(2)}
                  </p>
                </div>
              </div>

              <div className="space-y-2 text-xs">
                <p className="text-slate-400 font-medium">Sub-Model Out-of-Fold Metrics</p>
                {Object.entries(activeChampion.component_metrics || {}).map(([name, m]) => (
                  <div
                    key={name}
                    className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-2 font-mono"
                  >
                    <span className="uppercase text-slate-300">{name}</span>
                    <div className="flex gap-4 text-slate-400">
                      <span>Brier: <strong className="text-slate-200">{m.brier_score?.toFixed(4)}</strong></span>
                      <span>AUC: <strong className="text-slate-200">{m.roc_auc?.toFixed(3)}</strong></span>
                      <span>Acc: <strong className="text-slate-200">{((m.accuracy || 0) * 100).toFixed(1)}%</strong></span>
                    </div>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <p className="text-xs text-slate-400">Loading champion metrics...</p>
          )}
        </div>

        {/* Challenger Experiment Lab */}
        <form
          onSubmit={handleTrainChallenger}
          className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4"
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-sky-400" />
              <h3 className="text-sm font-semibold text-white">
                Challenger Experiment Lab (Walk-Forward)
              </h3>
            </div>
            <span className="text-[11px] font-mono text-slate-400">Auto-Gate on Brier Score</span>
          </div>

          <div className="grid grid-cols-3 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400">XGBoost Weight</span>
              <input
                type="number"
                step="0.05"
                min="0"
                max="1"
                value={form.xgb_weight}
                onChange={(e) => setForm({ ...form, xgb_weight: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-slate-200"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">HistGB Weight</span>
              <input
                type="number"
                step="0.05"
                min="0"
                max="1"
                value={form.hgb_weight}
                onChange={(e) => setForm({ ...form, hgb_weight: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-slate-200"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">PyTorch GRU Weight</span>
              <input
                type="number"
                step="0.05"
                min="0"
                max="1"
                value={form.gru_weight}
                onChange={(e) => setForm({ ...form, gru_weight: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-slate-200"
              />
            </label>
          </div>

          <div className="grid grid-cols-3 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400">XGB Max Depth</span>
              <input
                type="number"
                min="2"
                max="6"
                value={form.xgb_max_depth}
                onChange={(e) => setForm({ ...form, xgb_max_depth: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-slate-200"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">GRU Epochs</span>
              <input
                type="number"
                min="5"
                max="40"
                value={form.gru_epochs}
                onChange={(e) => setForm({ ...form, gru_epochs: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-slate-200"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Embargo Days</span>
              <input
                type="number"
                min="1"
                max="20"
                value={form.embargo_days}
                onChange={(e) => setForm({ ...form, embargo_days: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-slate-200"
              />
            </label>
          </div>

          <div className="flex items-center justify-between pt-2">
            <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={form.auto_promote_if_better}
                onChange={(e) => setForm({ ...form, auto_promote_if_better: e.target.checked })}
                className="rounded border-slate-700 bg-slate-950 text-emerald-500"
              />
              Auto-promote if Brier &le; Champion
            </label>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleAutoOptimize}
                disabled={optimizing || training}
                className="inline-flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3 py-2 text-xs font-semibold text-violet-300 hover:bg-violet-500/25 disabled:opacity-50 transition"
              >
                <Sparkles className={`h-3.5 w-3.5 ${optimizing ? 'animate-spin' : ''}`} />
                {optimizing ? 'Searching...' : 'Auto-Optimize Brier'}
              </button>
              <button
                type="submit"
                disabled={training || optimizing}
                className="rounded-lg bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50 transition"
              >
                {training ? 'Training Ensemble...' : 'Run Challenger'}
              </button>
            </div>
          </div>
        </form>
      </div>

      {/* Model Registry Lineage Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
        <div className="flex items-center justify-between gap-2 mb-4">
          <div className="flex items-center gap-2">
            <GitCommit className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-white">
              Model Registry &amp; Version Lineage ({ticker})
            </h3>
          </div>
          {registry.some((r) => r.stage === 'ARCHIVED') && (
            <button
              onClick={handleRollback}
              disabled={promotingId === 'rollback'}
              className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300 hover:bg-amber-500/20 disabled:opacity-50"
            >
              {promotingId === 'rollback' ? 'Rolling back...' : 'Rollback Previous Champion'}
            </button>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4 font-medium">Version</th>
                <th className="py-2 pr-4 font-medium">Stage</th>
                <th className="py-2 pr-4 font-medium">Dataset SHA</th>
                <th className="py-2 pr-4 font-medium text-right">Brier</th>
                <th className="py-2 pr-4 font-medium text-right">ECE</th>
                <th className="py-2 pr-4 font-medium text-right">ROC-AUC</th>
                <th className="py-2 pr-4 font-medium text-right">Sharpe</th>
                <th className="py-2 pr-4 font-medium text-right">Duration</th>
                <th className="py-2 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {registry.map((item) => (
                <tr key={item.version_id} className="hover:bg-slate-800/30">
                  <td className="py-2.5 pr-4 text-slate-200">{item.model_version}</td>
                  <td className="py-2.5 pr-4 font-sans">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                        item.stage === 'CHAMPION'
                          ? 'bg-emerald-500/15 text-emerald-400'
                          : item.stage === 'CHALLENGER'
                            ? 'bg-sky-500/15 text-sky-400'
                            : 'bg-slate-800 text-slate-400'
                      }`}
                    >
                      {item.stage === 'CHAMPION' && <Award className="h-3 w-3" />}
                      {item.stage}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 text-slate-400">{item.dataset_hash.slice(0, 10)}</td>
                  <td className="py-2.5 pr-4 text-right text-slate-200">{item.brier_score.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right text-slate-300">{item.ece_score.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right text-sky-400">{item.roc_auc.toFixed(3)}</td>
                  <td className="py-2.5 pr-4 text-right text-slate-200">{item.sharpe_ratio.toFixed(2)}</td>
                  <td className="py-2.5 pr-4 text-right text-slate-400">{item.training_duration_sec.toFixed(1)}s</td>
                  <td className="py-2.5 text-right font-sans">
                    {item.stage !== 'CHAMPION' && (
                      <button
                        onClick={() => handlePromote(item.version_id)}
                        disabled={promotingId === item.version_id}
                        className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                      >
                        {promotingId === item.version_id ? 'Promoting...' : 'Promote'}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Feature Drift & Data Quality Matrix */}
      {drift && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Feature Drift &amp; Data Quality Telemetry (KS-Test + PSI)
                </h3>
                <p className="text-xs text-slate-400">
                  Recent 30 trading days vs. historical training distribution
                </p>
              </div>
            </div>

            <div className="flex gap-3 text-xs font-mono">
              <span className="rounded-lg border border-slate-800 bg-slate-950 px-3 py-1">
                Quality: <strong className="text-emerald-400">{drift.data_quality_score}%</strong>
              </span>
              <span className="rounded-lg border border-slate-800 bg-slate-950 px-3 py-1">
                Avg PSI: <strong className="text-sky-400">{drift.avg_psi.toFixed(3)}</strong>
              </span>
              <span className="rounded-lg border border-slate-800 bg-slate-950 px-3 py-1">
                Drifted: <strong className="text-amber-400">{drift.drifted_feature_count}</strong>
              </span>
            </div>
          </div>

          <div className="overflow-x-auto max-h-80">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4 font-medium">Feature</th>
                  <th className="py-2 pr-4 font-medium text-right">PSI</th>
                  <th className="py-2 pr-4 font-medium text-right">KS p-value</th>
                  <th className="py-2 pr-4 font-medium text-right">Z-Shift</th>
                  <th className="py-2 pr-4 font-medium text-right">Baseline Mean</th>
                  <th className="py-2 pr-4 font-medium text-right">Recent Mean</th>
                  <th className="py-2 font-medium text-center">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {drift.features.map((f) => (
                  <tr key={f.feature} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-4 font-sans text-slate-200">{f.label}</td>
                    <td className="py-2 pr-4 text-right text-slate-300">{f.psi.toFixed(4)}</td>
                    <td className="py-2 pr-4 text-right text-slate-400">{f.ks_pvalue.toFixed(4)}</td>
                    <td className="py-2 pr-4 text-right text-slate-300">
                      {f.z_shift >= 0 ? '+' : ''}
                      {f.z_shift.toFixed(2)}σ
                    </td>
                    <td className="py-2 pr-4 text-right text-slate-400">{f.baseline_mean.toFixed(4)}</td>
                    <td className="py-2 pr-4 text-right text-slate-200">{f.recent_mean.toFixed(4)}</td>
                    <td className="py-2 text-center font-sans">
                      <span
                        className={`inline-block rounded px-2 py-0.5 text-[11px] font-semibold ${
                          f.status === 'STABLE'
                            ? 'bg-emerald-500/15 text-emerald-400'
                            : f.status === 'WARNING'
                              ? 'bg-amber-500/15 text-amber-400'
                              : 'bg-rose-500/15 text-rose-400'
                        }`}
                      >
                        {f.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
