import React from 'react';
import { Activity } from 'lucide-react';
import type { RegimeInfo } from '../types';

interface Props {
  regime: RegimeInfo;
}

export const RegimeBanner: React.FC<Props> = ({ regime }) => {
  const isBull = regime.label.includes('Bullish');
  const isBear = regime.label.includes('Bearish');

  const style = isBull
    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
    : isBear
      ? 'border-rose-500/30 bg-rose-500/10 text-rose-300'
      : 'border-sky-500/30 bg-sky-500/10 text-sky-300';

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Gaussian HMM Market Regime
          </p>
          <Activity className="h-4 w-4 text-slate-400" />
        </div>

        <div className="mt-2 flex items-center gap-2.5">
          <span className={`inline-flex rounded-lg border px-3 py-1 text-sm font-semibold ${style}`}>
            {regime.label}
          </span>
          <span className="text-xs font-mono text-slate-400">
            {(regime.confidence * 100).toFixed(1)}% posterior
          </span>
        </div>

        <p className="mt-3 text-xs leading-relaxed text-slate-400">{regime.description}</p>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-800 pt-3 text-xs">
        <div>
          <span className="text-slate-500">21d Realized Vol (Ann.)</span>
          <p className="font-mono font-semibold text-slate-200">
            {(regime.realized_volatility * 100).toFixed(1)}%
          </p>
        </div>
        <div>
          <span className="text-slate-500">21d Log Trend Drift</span>
          <p
            className={`font-mono font-semibold ${
              regime.trend_drift >= 0 ? 'text-emerald-400' : 'text-rose-400'
            }`}
          >
            {regime.trend_drift >= 0 ? '+' : ''}
            {(regime.trend_drift * 100).toFixed(2)}%
          </p>
        </div>
      </div>
    </div>
  );
};
