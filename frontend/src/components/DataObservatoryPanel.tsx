import React, { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Database, RefreshCw, ShieldAlert, Wifi, WifiOff } from 'lucide-react';
import { api } from '../services/api';
import type { DataObservatoryResponse } from '../types';

export const DataObservatoryPanel: React.FC = () => {
  const [data, setData] = useState<DataObservatoryResponse | null>(null);
  const [classFilter, setClassFilter] = useState<string>('ALL');
  const [loading, setLoading] = useState(false);
  const [ingestingSym, setIngestingSym] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);

  const loadStatus = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getObservatoryStatus();
      setData(res);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadStatus();
  }, [loadStatus]);

  const handleIngest = async (sym: string) => {
    setIngestingSym(sym);
    setBanner(null);
    try {
      const res = await api.ingestObservatoryAsset(sym);
      setBanner(
        `Ingested ${sym} via source=${res.snapshot_source} (integrity=${res.snapshot_integrity_passed}, log=${res.log_id.slice(0, 8)})`
      );
      await loadStatus();
    } catch (err) {
      setBanner(err instanceof Error ? err.message : `Ingestion failed for ${sym}`);
    } finally {
      setIngestingSym(null);
    }
  };

  if (!data) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-10 text-center text-xs text-slate-400">
        Inspecting Global Market Data Infrastructure &amp; Provider Health...
      </div>
    );
  }

  const classes = ['ALL', ...Object.keys(data.coverage_by_class)];
  const filteredAssets =
    classFilter === 'ALL'
      ? data.assets
      : data.assets.filter((a) => a.asset_class === classFilter);

  return (
    <div className="space-y-6">
      {/* Header & Provider Health */}
      <div className="rounded-xl border border-cyan-500/30 bg-slate-900/75 p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2.5">
            <Database className="h-5 w-5 text-cyan-400" />
            <div>
              <h2 className="text-sm font-bold text-white">
                Global Market Data Observatory &amp; Provenance Ledger
              </h2>
              <p className="text-xs text-slate-400">
                Multi-provider connectivity (Yahoo, Stooq, ECB Frankfurter FX, CoinGecko, FRED Macro), freshness &amp; missing-bar monitoring
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs font-mono">
            <span className="text-emerald-400 font-semibold">
              {data.forecast_ready_assets}/{data.total_catalog_assets} Forecast Ready
            </span>
            <button
              type="button"
              onClick={loadStatus}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-200 hover:border-cyan-500/60"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              Refresh Audit
            </button>
          </div>
        </div>

        {banner && (
          <div className="rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-2 text-xs font-mono text-cyan-200">
            {banner}
          </div>
        )}

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-5">
          {data.providers.map((p) => (
            <div
              key={p.provider_id}
              className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs space-y-1.5"
            >
              <div className="flex items-center justify-between gap-1">
                <span className="font-semibold text-white truncate">{p.name}</span>
                {p.reachable ? (
                  <Wifi className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                ) : (
                  <WifiOff className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                )}
              </div>
              <div className="flex items-center justify-between font-mono text-[10px]">
                <span className={p.reachable ? 'text-emerald-400' : 'text-amber-300'}>
                  {p.status}
                </span>
                <span className="text-slate-500">{p.probe_latency_ms}ms</span>
              </div>
              <div className="text-[10px] text-slate-400 truncate">
                {p.asset_classes.join(', ')}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Coverage by Asset Class */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7 text-xs font-mono">
        {Object.entries(data.coverage_by_class).map(([cls, stats]) => (
          <div
            key={cls}
            className="rounded-lg border border-slate-800 bg-slate-900/70 p-3 space-y-1"
          >
            <span className="font-sans text-[11px] font-semibold uppercase text-cyan-300">
              {cls}
            </span>
            <p className="text-sm font-bold text-white">
              {stats.forecast_ready}/{stats.total} Ready
            </p>
            <div className="text-[10px] text-slate-400">
              Stale: {stats.stale} &bull; Missing: {stats.missing}
            </div>
          </div>
        ))}
      </div>

      {/* Per-Asset Freshness, Gaps & Provenance Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-white">
            Catalog Asset Coverage, Freshness &amp; Integrity Audit
          </h3>
          <div className="flex flex-wrap gap-1.5">
            {classes.map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => setClassFilter(c)}
                className={`rounded border px-2.5 py-1 text-[10px] font-mono uppercase ${
                  classFilter === c
                    ? 'border-cyan-400 bg-cyan-500/15 text-cyan-200'
                    : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-white'
                }`}
              >
                {c}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 font-sans text-[11px] text-slate-400">
              <tr>
                <th className="py-2 pr-2">Symbol</th>
                <th className="py-2 px-2">Class</th>
                <th className="py-2 px-2">Provider / Source</th>
                <th className="py-2 px-2">Coverage Window</th>
                <th className="py-2 px-2">Missing Bars</th>
                <th className="py-2 px-2">Freshness</th>
                <th className="py-2 px-2">Gate</th>
                <th className="py-2 pl-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filteredAssets.map((a) => (
                <tr key={a.instrument_id}>
                  <td className="py-1.5 pr-2 font-semibold text-white">
                    {a.symbol}{' '}
                    <span className="text-[10px] font-normal text-slate-500">
                      ({a.quote_currency})
                    </span>
                  </td>
                  <td className="py-1.5 px-2 uppercase text-cyan-300 text-[10px]">
                    {a.asset_class}
                  </td>
                  <td className="py-1.5 px-2 text-slate-300 text-[11px]">
                    {a.provider} / {a.data_source}
                  </td>
                  <td className="py-1.5 px-2 text-slate-400 text-[11px]">
                    {a.available_start && a.available_end
                      ? `${a.available_start} → ${a.available_end} (${a.history_bars})`
                      : 'Unavailable offline'}
                  </td>
                  <td className="py-1.5 px-2 text-slate-300">
                    {a.missing_sessions_count} ({a.missing_ratio_pct.toFixed(1)}%)
                  </td>
                  <td className="py-1.5 px-2">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        a.freshness_status === 'FRESH'
                          ? 'bg-emerald-500/15 text-emerald-400'
                          : a.freshness_status === 'AGING'
                            ? 'bg-sky-500/15 text-sky-300'
                            : 'bg-amber-500/15 text-amber-300'
                      }`}
                    >
                      {a.freshness_status}
                      {a.freshness_age_hours !== null ? ` (${a.freshness_age_hours.toFixed(0)}h)` : ''}
                    </span>
                  </td>
                  <td className="py-1.5 px-2">
                    {a.forecast_ready ? (
                      <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    ) : (
                      <ShieldAlert className="h-4 w-4 text-amber-400" />
                    )}
                  </td>
                  <td className="py-1.5 pl-2">
                    <button
                      type="button"
                      onClick={() => handleIngest(a.symbol)}
                      disabled={ingestingSym === a.symbol}
                      className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px] text-slate-200 hover:border-cyan-400 disabled:opacity-50"
                    >
                      {ingestingSym === a.symbol ? '...' : 'Sync'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
