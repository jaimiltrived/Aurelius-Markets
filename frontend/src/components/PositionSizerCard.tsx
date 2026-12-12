import React, { useEffect, useState } from 'react';
import { Calculator, ShieldCheck } from 'lucide-react';
import type { PredictionResponse } from '../types';
import { formatPrice, isIndianTicker } from '../utils/currency';

interface Props {
  prediction: PredictionResponse;
}

export const PositionSizerCard: React.FC<Props> = ({ prediction }) => {
  const isIndia = isIndianTicker(prediction.ticker) || prediction.exchange === 'INDIA';
  const [capital, setCapital] = useState<number>(isIndia ? 100000 : 10000);
  const [riskPct, setRiskPct] = useState<number>(1.0);
  const [respectAbstention, setRespectAbstention] = useState<boolean>(true);

  useEffect(() => {
    setCapital(isIndia ? 100000 : 10000);
  }, [isIndia]);

  const f = prediction.tomorrow_facts;
  if (!f) return null;

  const fp = (v: number) => formatPrice(v, prediction.ticker, prediction.currency_symbol);
  const entryPrice = prediction.last_close;
  const stopPrice = Math.min(f.predicted_low_price, entryPrice * 0.992);
  const targetPrice = Math.max(f.predicted_high_price, entryPrice * 1.005);
  const stopDist = Math.max(0.01, entryPrice - stopPrice);
  const rewardDist = Math.max(0.01, targetPrice - entryPrice);

  const isAbstain = prediction.confidence_tier === 'ABSTAIN' || prediction.confidence_tier === 'LOW';
  const regimeFactor =
    prediction.regime.label === 'High-Vol Bearish'
      ? 0.5
      : prediction.regime.label === 'Sideways / Mean-Reverting'
        ? 0.75
        : 1.0;
  const convictionScale = respectAbstention
    ? (isAbstain ? 0.25 : 1.0) * regimeFactor
    : 1.0;

  const maxRiskAmount = Math.max(0, capital * (riskPct / 100.0)) * convictionScale;
  const rawShares = Math.floor(maxRiskAmount / stopDist);
  const maxAffordableShares = Math.floor(capital / Math.max(0.01, entryPrice));
  const shares = Math.min(rawShares, maxAffordableShares);
  const positionValue = shares * entryPrice;
  const allocationPct = capital > 0 ? (positionValue / capital) * 100.0 : 0.0;
  const estMaxLoss = shares * stopDist;
  const estTargetGain = shares * rewardDist;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3 mb-4">
        <div className="flex items-center gap-2">
          <Calculator className="h-4 w-4 text-amber-300" />
          <div>
            <h3 className="text-sm font-semibold text-white">
              Tomorrow Position Sizing &amp; Risk Desk ({prediction.ticker})
            </h3>
            <p className="text-xs text-slate-400">
              Volatility- &amp; regime-scaled capital allocation anchored to Predicted Low stop &amp; Predicted High target
            </p>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={respectAbstention}
            onChange={(e) => setRespectAbstention(e.target.checked)}
            className="rounded border-slate-700 bg-slate-950 text-amber-400 focus:ring-0"
          />
          <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
          Regime &amp; Abstention Scaling ({convictionScale.toFixed(2)}x)
        </label>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 items-center">
        {/* Controls */}
        <div className="lg:col-span-4 grid grid-cols-2 gap-3">
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">
              Desk Capital ({prediction.currency_symbol || (isIndia ? '₹' : '$')})
            </label>
            <input
              type="number"
              min={1000}
              step={isIndia ? 10000 : 1000}
              value={capital}
              onChange={(e) => setCapital(Math.max(0, Number(e.target.value)))}
              className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white focus:border-amber-400 focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">
              Max Risk / Trade ({riskPct.toFixed(1)}%)
            </label>
            <input
              type="range"
              min={0.25}
              max={3.0}
              step={0.25}
              value={riskPct}
              onChange={(e) => setRiskPct(Number(e.target.value))}
              className="w-full accent-amber-400 mt-2"
            />
          </div>
        </div>

        {/* Metrics */}
        <div className="lg:col-span-8 grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono text-xs">
          <div className="rounded border border-slate-800 bg-slate-950/60 p-3">
            <span className="font-sans text-[11px] text-slate-400">Recommended Qty</span>
            <p className="mt-1 text-lg font-bold text-amber-200">{shares.toLocaleString()} sh</p>
            <span className="text-[11px] text-slate-500">
              {fp(positionValue)} ({allocationPct.toFixed(1)}%)
            </span>
          </div>

          <div className="rounded border border-slate-800 bg-slate-950/60 p-3">
            <span className="font-sans text-[11px] text-slate-400">Stop-Loss Anchor</span>
            <p className="mt-1 text-lg font-bold text-rose-400">{fp(stopPrice)}</p>
            <span className="text-[11px] text-rose-300/80">Max Loss: -{fp(estMaxLoss)}</span>
          </div>

          <div className="rounded border border-slate-800 bg-slate-950/60 p-3">
            <span className="font-sans text-[11px] text-slate-400">Target Take-Profit</span>
            <p className="mt-1 text-lg font-bold text-emerald-400">{fp(targetPrice)}</p>
            <span className="text-[11px] text-emerald-300/80">Upside: +{fp(estTargetGain)}</span>
          </div>

          <div className="rounded border border-slate-800 bg-slate-950/60 p-3">
            <span className="font-sans text-[11px] text-slate-400">Desk Gate Status</span>
            <p
              className={`mt-1 text-sm font-bold font-sans ${
                isAbstain ? 'text-amber-300' : 'text-emerald-400'
              }`}
            >
              {isAbstain ? 'REDUCED (LOW EDGE)' : 'FULL CONVICTION'}
            </p>
            <span className="text-[11px] text-slate-500">{prediction.regime.label}</span>
          </div>
        </div>
      </div>
    </div>
  );
};
