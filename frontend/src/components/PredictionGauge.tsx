import React from 'react';
import { AlertTriangle, CheckCircle2, ShieldAlert, TrendingDown, TrendingUp } from 'lucide-react';
import type { PredictionResponse } from '../types';
import { formatPrice } from '../utils/currency';

interface Props {
  prediction: PredictionResponse;
}

export const PredictionGauge: React.FC<Props> = ({ prediction }) => {
  const pct = Math.round(prediction.calibrated_probability * 1000) / 10;
  const rawPct = Math.round(prediction.raw_probability * 1000) / 10;
  const isBull = prediction.calibrated_probability >= 0.54;
  const isBear = prediction.calibrated_probability <= 0.46;

  const badgeColor = isBull
    ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
    : isBear
      ? 'bg-rose-500/15 text-rose-400 border-rose-500/30'
      : 'bg-amber-500/15 text-amber-400 border-amber-500/30';

  const barColor = isBull ? 'bg-emerald-500' : isBear ? 'bg-rose-500' : 'bg-amber-500';

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
              Next-Day Directional Signal ({prediction.ticker} &bull; {prediction.exchange || 'US'})
            </p>
            {prediction.data_source && (
              <span
                className={`rounded px-2 py-0.5 text-[10px] font-mono font-semibold ${
                  prediction.data_source === 'synthetic_fallback'
                    ? 'bg-rose-500/15 text-rose-400 border border-rose-500/30'
                    : prediction.data_source === 'stale_parquet_cache'
                      ? 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                      : 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                }`}
              >
                {prediction.data_source === 'yahoo_finance_live'
                  ? 'LIVE DATA'
                  : prediction.data_source === 'parquet_cache'
                    ? 'VERIFIED CACHE'
                    : prediction.data_source === 'stale_parquet_cache'
                      ? 'STALE CACHE'
                      : 'SYNTHETIC FALLBACK'}
              </span>
            )}
            {prediction.model_disagreement && (
              <span className="rounded bg-amber-500/15 border border-amber-500/30 px-2 py-0.5 text-[10px] font-semibold text-amber-300">
                HIGH MODEL DISAGREEMENT
              </span>
            )}
          </div>
          <div className="mt-1 flex items-baseline gap-3">
            <span className="text-4xl font-bold tracking-tight text-white font-mono">
              {pct.toFixed(1)}%
            </span>
            <span className="text-xs text-slate-400">
              P(R<sub>t+1</sub> &gt; +{(prediction.target_hurdle_pct ?? 0.05).toFixed(2)}% hurdle)
              &bull; Sub-hurdle/Flat: {((prediction.prob_below_or_flat ?? (1 - prediction.calibrated_probability)) * 100).toFixed(1)}%
            </span>
          </div>
        </div>

        <span
          className={`inline-flex items-center gap-1.5 rounded border px-3 py-1 text-xs font-semibold tracking-wide ${badgeColor}`}
        >
          {isBull ? (
            <TrendingUp className="h-3.5 w-3.5" />
          ) : isBear ? (
            <TrendingDown className="h-3.5 w-3.5" />
          ) : (
            <AlertTriangle className="h-3.5 w-3.5" />
          )}
          {prediction.signal_label}
        </span>
      </div>

      {/* Probability Bar */}
      <div className="mt-4">
        <div className="relative h-3 w-full overflow-hidden rounded-full bg-slate-800">
          <div
            className={`h-full transition-all duration-500 ${barColor}`}
            style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
          />
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-slate-300/70"
            style={{ left: '50%' }}
            title="50% Neutral Threshold"
          />
        </div>
        <div className="mt-1.5 flex justify-between text-[11px] text-slate-500 font-mono">
          <span>0% Sub-Hurdle</span>
          <span>50% Neutral</span>
          <span>100% Above Hurdle</span>
        </div>
      </div>

      {/* Metadata & Anomaly Box */}
      <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-800 pt-4 text-xs sm:grid-cols-4">
        <div>
          <span className="text-slate-500">Raw Model Prob</span>
          <p className="font-mono font-semibold text-slate-200">{rawPct.toFixed(1)}%</p>
        </div>
        <div>
          <span className="text-slate-500">Confidence Tier</span>
          <p className="font-mono font-semibold text-slate-200">{prediction.confidence_tier}</p>
        </div>
        <div>
          <span className="text-slate-500">Last Close ({prediction.currency_code || 'USD'})</span>
          <p className="font-mono font-semibold text-slate-200">
            {formatPrice(prediction.last_close, prediction.ticker, prediction.currency_symbol)}
          </p>
        </div>
        <div>
          <span className="text-slate-500">Data Cutoff</span>
          <p className="font-mono font-semibold text-slate-200">
            {new Date(prediction.data_cutoff_timestamp).toISOString().slice(0, 10)}
          </p>
        </div>
      </div>

      {/* Multi-Model Ensemble Breakdown */}
      {prediction.model_components && (
        <div className="mt-3 grid grid-cols-3 gap-2 rounded-lg border border-slate-800/80 bg-slate-950/60 p-3 text-xs">
          <div>
            <span className="text-slate-500">XGBoost</span>
            <p className="font-mono font-semibold text-emerald-400">
              {(prediction.model_components.xgboost_prob * 100).toFixed(1)}%
            </p>
          </div>
          <div>
            <span className="text-slate-500">HistGB</span>
            <p className="font-mono font-semibold text-sky-400">
              {(prediction.model_components.hist_gb_prob * 100).toFixed(1)}%
            </p>
          </div>
          <div>
            <span className="text-slate-500">PyTorch GRU</span>
            <p className="font-mono font-semibold text-violet-400">
              {(prediction.model_components.temporal_gru_prob * 100).toFixed(1)}%
            </p>
          </div>
        </div>
      )}

      {/* Anomaly Alert */}
      <div
        className={`mt-4 flex items-center gap-2.5 rounded-lg border px-3 py-2 text-xs ${
          prediction.anomaly.is_anomaly
            ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
            : 'border-slate-800 bg-slate-950/60 text-slate-400'
        }`}
      >
        {prediction.anomaly.is_anomaly ? (
          <ShieldAlert className="h-4 w-4 shrink-0 text-amber-400" />
        ) : (
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
        )}
        <div className="flex-1">
          <span className="font-semibold">
            Anomaly Score: {prediction.anomaly.score.toFixed(2)}σ
          </span>{' '}
          — {prediction.anomaly.reason}
        </div>
      </div>
    </div>
  );
};
