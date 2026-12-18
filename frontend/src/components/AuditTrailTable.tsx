import React from 'react';
import { Check, Clock, X } from 'lucide-react';
import type { AuditTrailItem } from '../types';

interface Props {
  items: AuditTrailItem[];
  onSettle: () => void;
  settling: boolean;
}

function formatCutoffDate(ts: string): string {
  const raw = String(ts || '').trim();
  if (/^\d{4}-\d{2}-\d{2}/.test(raw)) {
    return raw.slice(0, 10);
  }
  const normalized = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(raw) ? raw : `${raw}Z`;
  const parsed = new Date(normalized);
  return Number.isNaN(parsed.getTime()) ? raw : parsed.toISOString().slice(0, 10);
}

export const AuditTrailTable: React.FC<Props> = ({ items, onSettle, settling }) => {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-white">
            Immutable Prediction Audit Trail & T+1 Settlement
          </h3>
          <p className="text-xs text-slate-400">
            Every signal preserves its data cutoff, model version, calibrated probability, and realized outcome.
          </p>
        </div>

        <button
          onClick={onSettle}
          disabled={settling}
          className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50 transition"
        >
          {settling ? 'Settling...' : 'Settle Pending Outcomes'}
        </button>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              <th className="py-2.5 pr-4 font-medium">Data Cutoff</th>
              <th className="py-2.5 pr-4 font-medium">Model Version</th>
              <th className="py-2.5 pr-4 font-medium">Regime</th>
              <th className="py-2.5 pr-4 font-medium text-right">Calibrated Prob</th>
              <th className="py-2.5 pr-4 font-medium text-center">Signal</th>
              <th className="py-2.5 pr-4 font-medium text-right">Actual Return</th>
              <th className="py-2.5 pr-4 font-medium text-center">Outcome</th>
              <th className="py-2.5 font-medium text-right">Brier Loss</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70 font-mono">
            {items.map((row) => {
              const isUp = row.predicted_direction === 1;
              return (
                <tr key={row.prediction_id} className="hover:bg-slate-800/30">
                  <td className="py-2.5 pr-4 text-slate-300">
                    {formatCutoffDate(row.data_cutoff_timestamp)}
                  </td>
                  <td className="py-2.5 pr-4 text-slate-400">{row.model_version}</td>
                  <td className="py-2.5 pr-4 font-sans text-slate-300">{row.regime_state}</td>
                  <td className="py-2.5 pr-4 text-right font-semibold text-slate-200">
                    {(row.calibrated_probability * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 pr-4 text-center">
                    <span
                      className={`inline-block rounded px-2 py-0.5 text-[11px] font-semibold ${
                        isUp
                          ? 'bg-emerald-500/15 text-emerald-400'
                          : 'bg-rose-500/15 text-rose-400'
                      }`}
                    >
                      {isUp ? 'UP' : 'DOWN'}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 text-right">
                    {row.actual_return !== null ? (
                      <span
                        className={
                          row.actual_return >= 0 ? 'text-emerald-400' : 'text-rose-400'
                        }
                      >
                        {row.actual_return >= 0 ? '+' : ''}
                        {(row.actual_return * 100).toFixed(2)}%
                      </span>
                    ) : (
                      <span className="text-slate-500">—</span>
                    )}
                  </td>
                  <td className="py-2.5 pr-4 text-center">
                    {row.outcome_hit === null ? (
                      <span className="inline-flex items-center gap-1 text-amber-400 font-sans">
                        <Clock className="h-3.5 w-3.5" /> Pending
                      </span>
                    ) : row.outcome_hit ? (
                      <span className="inline-flex items-center gap-1 text-emerald-400 font-sans">
                        <Check className="h-3.5 w-3.5" /> Hit
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-rose-400 font-sans">
                        <X className="h-3.5 w-3.5" /> Miss
                      </span>
                    )}
                  </td>
                  <td className="py-2.5 text-right text-slate-300">
                    {row.brier_contribution !== null ? row.brier_contribution.toFixed(4) : '—'}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
