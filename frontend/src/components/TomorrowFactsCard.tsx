import React from 'react';
import { ArrowDownRight, ArrowUpRight, BarChart2, Crosshair, History, Shield } from 'lucide-react';
import type { PredictionResponse } from '../types';
import { formatPrice } from '../utils/currency';

interface Props {
  prediction: PredictionResponse;
}

export const TomorrowFactsCard: React.FC<Props> = ({ prediction }) => {
  const f = prediction.tomorrow_facts;
  if (!f) return null;

  const targetDateStr = new Date(prediction.target_date).toISOString().slice(0, 10);
  const rsiLabel = f.rsi_14 >= 70 ? 'Overbought' : f.rsi_14 <= 30 ? 'Oversold' : 'Neutral';
  const isHigher = prediction.calibrated_probability >= 0.535;
  const isLower = prediction.calibrated_probability <= 0.465;

  const formatVol = (v: number) =>
    v >= 1_000_000
      ? `${(v / 1_000_000).toFixed(1)}M`
      : v >= 1_000
        ? `${(v / 1_000).toFixed(0)}K`
        : `${v}`;

  const fp = (v: number) => formatPrice(v, prediction.ticker, prediction.currency_symbol);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <h3 className="text-sm font-semibold text-white">
            Tomorrow&apos;s High / Low Forecast, Facts &amp; Reasons ({prediction.ticker} &rarr; {targetDateStr})
          </h3>
          <p className="text-xs text-slate-400">
            Projected intraday High &amp; Low, directional verdict, TreeSHAP causal reasons, and market figures
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {f.event_label && (
            <span
              className={`rounded-full border px-3 py-1 text-[11px] font-medium ${
                f.event_risk_active
                  ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                  : 'border-slate-700 bg-slate-800/80 text-slate-300'
              }`}
            >
              {f.event_label}
            </span>
          )}
          <span
            className={`rounded border px-3 py-1 text-xs font-semibold tracking-wide ${
              isHigher
                ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                : isLower
                  ? 'border-rose-500/35 bg-rose-500/10 text-rose-300'
                  : 'border-amber-500/35 bg-amber-500/10 text-amber-200'
            }`}
          >
            {f.direction_verdict}
          </span>
        </div>
      </div>

      {/* Tomorrow High / Expected Close / Low Hero Figures */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
          <span className="text-[11px] uppercase tracking-wider text-slate-500">Today&apos;s Close</span>
          <p className="mt-1 text-2xl font-bold font-mono text-slate-100">
            {fp(prediction.last_close)}
          </p>
          <span className="text-[11px] text-slate-400">Reference cutoff price</span>
        </div>

        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-3.5">
          <span className="text-[11px] uppercase tracking-wider text-emerald-400">
            Tomorrow Predicted High
          </span>
          <p className="mt-1 text-2xl font-bold font-mono text-emerald-400">
            {fp(f.predicted_high_price)}
          </p>
          <span className="text-[11px] font-mono text-emerald-300/80">
            +{f.predicted_high_pct.toFixed(2)}% upside reach
          </span>
        </div>

        <div className="rounded-xl border border-rose-500/30 bg-rose-500/5 p-3.5">
          <span className="text-[11px] uppercase tracking-wider text-rose-400">
            Tomorrow Predicted Low
          </span>
          <p className="mt-1 text-2xl font-bold font-mono text-rose-400">
            {fp(f.predicted_low_price)}
          </p>
          <span className="text-[11px] font-mono text-rose-300/80">
            {f.predicted_low_pct.toFixed(2)}% downside floor
          </span>
        </div>

        <div className="rounded-xl border border-sky-500/30 bg-sky-500/5 p-3.5">
          <span className="text-[11px] uppercase tracking-wider text-sky-400">
            Expected Close (Median)
          </span>
          <p className="mt-1 text-2xl font-bold font-mono text-sky-300">
            {fp(f.expected_median_price)}
          </p>
          <span className="text-[11px] font-mono text-sky-300/80">
            {f.expected_return_pct >= 0 ? '+' : ''}
            {f.expected_return_pct.toFixed(2)}% expected move
          </span>
        </div>
      </div>

      {/* Causal Facts & Reasons to Go Higher vs Lower */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/5 p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-emerald-400 mb-2.5">
            <ArrowUpRight className="h-4 w-4" /> Facts &amp; Reasons to Go Higher (Bullish Drivers)
          </div>
          <ul className="space-y-2 text-xs text-slate-200">
            {f.bullish_reasons.map((reason, idx) => (
              <li key={idx} className="flex items-start gap-2 leading-relaxed">
                <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                <span>{reason}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="rounded-xl border border-rose-500/25 bg-rose-500/5 p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-rose-400 mb-2.5">
            <ArrowDownRight className="h-4 w-4" /> Facts &amp; Risks to Go Lower (Bearish Pressures)
          </div>
          <ul className="space-y-2 text-xs text-slate-200">
            {f.bearish_reasons.map((reason, idx) => (
              <li key={idx} className="flex items-start gap-2 leading-relaxed">
                <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-rose-400" />
                <span>{reason}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* 4 Structured Market Figures */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-sky-400">
            <Crosshair className="h-4 w-4" /> 80% Tail Close Range
          </div>
          <div className="space-y-1.5 text-xs font-mono">
            <div className="flex justify-between">
              <span className="text-slate-400 font-sans">Bullish Tail (P90)</span>
              <span className="text-emerald-400">
                {fp(f.bull_p90_price)} ({f.bull_p90_return_pct >= 0 ? '+' : ''}
                {f.bull_p90_return_pct.toFixed(2)}%)
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400 font-sans">Bearish Tail (P10)</span>
              <span className="text-rose-400">
                {fp(f.bear_p10_price)} ({f.bear_p10_return_pct >= 0 ? '+' : ''}
                {f.bear_p10_return_pct.toFixed(2)}%)
              </span>
            </div>
            <div className="flex justify-between pt-1 border-t border-slate-800/80">
              <span className="text-slate-400 font-sans">14D Avg Swing (ATR)</span>
              <span className="text-slate-200">
                &plusmn;{fp(f.atr_14_dollar)} ({f.atr_14_pct.toFixed(2)}%)
              </span>
            </div>
            {f.risk_reward_ratio !== undefined && (
              <div className="flex justify-between">
                <span className="text-slate-400 font-sans">Tomorrow Risk / Reward</span>
                <span className={f.risk_reward_ratio >= 1.2 ? 'text-emerald-400' : 'text-amber-300'}>
                  {f.risk_reward_ratio.toFixed(2)}x
                </span>
              </div>
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-emerald-400">
            <BarChart2 className="h-4 w-4" /> Momentum &amp; Key Levels
          </div>
          <div className="space-y-1.5 text-xs font-mono">
            <div className="flex justify-between">
              <span className="text-slate-400 font-sans">1D / 5D / 21D Return</span>
              <span className="text-slate-200">
                {f.ret_1d_pct >= 0 ? '+' : ''}{f.ret_1d_pct.toFixed(1)}% /{' '}
                {f.ret_5d_pct >= 0 ? '+' : ''}{f.ret_5d_pct.toFixed(1)}% /{' '}
                {f.ret_21d_pct >= 0 ? '+' : ''}{f.ret_21d_pct.toFixed(1)}%
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400 font-sans">14-Day RSI</span>
              <span className="text-slate-200">
                {f.rsi_14.toFixed(1)} <span className="text-slate-400 font-sans">({rsiLabel})</span>
              </span>
            </div>
            <div className="flex justify-between pt-1 border-t border-slate-800/80">
              <span className="text-slate-400 font-sans">20D Support / Resist.</span>
              <span className="text-slate-200">
                {fp(f.support_20d)} / {fp(f.resistance_20d)}
              </span>
            </div>
            {f.pivot_point !== undefined && f.pivot_point > 0 && (
              <div className="flex justify-between">
                <span className="text-slate-400 font-sans">Tomorrow Floor Pivot</span>
                <span className="text-sky-300">{fp(f.pivot_point)}</span>
              </div>
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-amber-400">
            <Shield className="h-4 w-4" /> Volatility &amp; Volume Figures
          </div>
          <div className="space-y-1.5 text-xs font-mono">
            <div className="flex justify-between">
              <span className="text-slate-400 font-sans">21D Realized Vol</span>
              <span className="text-slate-200">{f.realized_vol_21d_pct.toFixed(1)}% ann.</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400 font-sans">VIX / Dist. SMA-20</span>
              <span className="text-slate-200">
                {f.vix_level.toFixed(1)} / {f.dist_sma_20_pct >= 0 ? '+' : ''}
                {f.dist_sma_20_pct.toFixed(2)}%
              </span>
            </div>
            <div className="flex justify-between pt-1 border-t border-slate-800/80">
              <span className="text-slate-400 font-sans">Last Volume (vs 20D)</span>
              <span className="text-slate-200">
                {formatVol(f.last_volume)} ({f.volume_vs_20d_avg.toFixed(2)}x)
              </span>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-violet-400">
            <History className="h-4 w-4" /> Historical Evidence (OOF)
          </div>
          <div className="space-y-1.5 text-xs font-mono">
            <div className="flex justify-between">
              <span className="text-slate-400 font-sans">Similar Signal Hit Rate</span>
              <span className="text-emerald-400 font-semibold">
                {f.similar_signal_hit_rate_pct.toFixed(1)}% (n={f.similar_signal_count})
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400 font-sans">OOF Acc / Base Up Rate</span>
              <span className="text-slate-200">
                {f.oof_accuracy_pct.toFixed(1)}% / {f.historical_up_rate_pct.toFixed(1)}%
              </span>
            </div>
            <div className="flex justify-between pt-1 border-t border-slate-800/80">
              <span className="text-slate-400 font-sans">Brier / ROC-AUC</span>
              <span className="text-sky-400">
                {f.oof_brier_score.toFixed(4)} / {f.oof_roc_auc.toFixed(3)}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
