import React, { useCallback, useEffect, useState } from 'react';
import { Cpu, History, Scale, ShieldAlert } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type { DigitalTwinCompareResponse, DigitalTwinSimulateResponse } from '../types';

interface HoldingDraft {
  ticker: string;
  weight: number;
}

const DEFAULT_CURRENT: HoldingDraft[] = [
  { ticker: 'SPY', weight: 40 },
  { ticker: 'NVDA', weight: 30 },
  { ticker: 'RELIANCE.NS', weight: 30 },
];

const DEFAULT_CANDIDATE: HoldingDraft[] = [
  { ticker: 'SPY', weight: 45 },
  { ticker: 'IEF', weight: 30 },
  { ticker: 'RELIANCE.NS', weight: 25 },
];

export const DigitalTwinPanel: React.FC = () => {
  const [horizonDays, setHorizonDays] = useState(63);
  const [nPaths, setNPaths] = useState(1000);
  const [baseCurrency, setBaseCurrency] = useState('USD');
  const [distribution, setDistribution] = useState<'student_t' | 'gaussian'>('student_t');
  const [seed, setSeed] = useState(42);
  const [eqShock, setEqShock] = useState(0);
  const [fxShock, setFxShock] = useState(0);
  const [rateShock, setRateShock] = useState(0);
  const [volMult, setVolMult] = useState(1.0);
  const [corrShift, setCorrShift] = useState(0.0);

  const [candidateWeights, setCandidateWeights] = useState<HoldingDraft[]>(DEFAULT_CANDIDATE);
  const [simResult, setSimResult] = useState<DigitalTwinSimulateResponse | null>(null);
  const [compareResult, setCompareResult] = useState<DigitalTwinCompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runSimulation = useCallback(async () => {
    setLoading(true);
    setError(null);
    const sharedParams = {
      horizon_days: horizonDays,
      n_paths: nPaths,
      initial_capital: 100000,
      lookback_days: 252,
      base_currency: baseCurrency,
      distribution,
      seed,
      equity_shock_pct: eqShock,
      fx_depreciation_pct: fxShock,
      rate_shock_pp: rateShock,
      commodity_shock_pct: 0,
      volatility_multiplier: volMult,
      correlation_shift: corrShift,
    };
    try {
      const [sim, cmp] = await Promise.all([
        api.simulateDigitalTwin({ holdings: DEFAULT_CURRENT, ...sharedParams, include_crisis_replays: true }),
        api.compareDigitalTwin({
          current_holdings: DEFAULT_CURRENT,
          candidate_holdings: candidateWeights.filter((h) => h.ticker.trim() && h.weight > 0),
          ...sharedParams,
        }),
      ]);
      setSimResult(sim);
      setCompareResult(cmp);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Digital Twin simulation failed');
    } finally {
      setLoading(false);
    }
  }, [horizonDays, nPaths, baseCurrency, distribution, seed, eqShock, fxShock, rateShock, volMult, corrShift, candidateWeights]);

  useEffect(() => {
    runSimulation();
    // Initial run on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const mc = simResult?.simulation;

  return (
    <div className="space-y-6">
      {/* Banner & Scenario Controls */}
      <div className="rounded-xl border border-amber-500/30 bg-slate-900/70 p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2.5">
            <Cpu className="h-5 w-5 text-amber-300" />
            <div>
              <h2 className="text-sm font-bold text-white">
                Financial Digital Twin &mdash; Monte Carlo Scenarios, Stress Shocks &amp; Crisis Replays
              </h2>
              <p className="text-xs text-slate-400">
                Reproducible stochastic simulations &amp; historical crisis replays (explicitly separated from ML predictions)
              </p>
            </div>
          </div>

          <span className="rounded-full border border-amber-500/40 bg-amber-500/15 px-3 py-1 text-[10px] font-mono font-semibold text-amber-200">
            SIMULATION_ONLY &bull; SEED={seed}
          </span>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            runSimulation();
          }}
          className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-5"
        >
          <label className="space-y-1 text-slate-400">
            Horizon
            <select
              value={horizonDays}
              onChange={(e) => setHorizonDays(Number(e.target.value))}
              className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-white"
            >
              <option value={21}>21D (1M)</option>
              <option value={63}>63D (3M)</option>
              <option value={126}>126D (6M)</option>
              <option value={252}>252D (1Y)</option>
            </select>
          </label>

          <label className="space-y-1 text-slate-400">
            Paths / Distribution
            <div className="flex gap-1.5">
              <select
                value={nPaths}
                onChange={(e) => setNPaths(Number(e.target.value))}
                className="w-1/2 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-white"
              >
                <option value={500}>500</option>
                <option value={1000}>1000</option>
                <option value={2000}>2000</option>
              </select>
              <select
                value={distribution}
                onChange={(e) => setDistribution(e.target.value as 'student_t' | 'gaussian')}
                className="w-1/2 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-white"
              >
                <option value="student_t">Student-t</option>
                <option value="gaussian">Gaussian</option>
              </select>
            </div>
          </label>

          <label className="space-y-1 text-slate-400">
            Base CCY / Seed
            <div className="flex gap-1.5">
              <select
                value={baseCurrency}
                onChange={(e) => setBaseCurrency(e.target.value)}
                className="w-1/2 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-teal-300"
              >
                <option value="USD">USD</option>
                <option value="INR">INR</option>
                <option value="LOCAL">LOCAL</option>
              </select>
              <input
                type="number"
                value={seed}
                min={0}
                onChange={(e) => setSeed(Number(e.target.value) || 0)}
                className="w-1/2 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-white"
              />
            </div>
          </label>

          <label className="space-y-1 text-slate-400">
            Equity Shock % / FX Deprec %
            <div className="flex gap-1.5">
              <input
                type="number"
                step={1}
                value={eqShock}
                onChange={(e) => setEqShock(Number(e.target.value))}
                className="w-1/2 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-white"
                title="Equity shock %"
              />
              <input
                type="number"
                step={1}
                value={fxShock}
                onChange={(e) => setFxShock(Number(e.target.value))}
                className="w-1/2 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-white"
                title="FX depreciation %"
              />
            </div>
          </label>

          <label className="space-y-1 text-slate-400">
            Vol Mult / Corr Shift / Rate pp
            <div className="flex gap-1">
              <input
                type="number"
                step={0.25}
                min={0.5}
                max={3.0}
                value={volMult}
                onChange={(e) => setVolMult(Number(e.target.value))}
                className="w-1/3 rounded border border-slate-700 bg-slate-950 px-1.5 py-1.5 font-mono text-white"
                title="Volatility multiplier"
              />
              <input
                type="number"
                step={0.1}
                min={0}
                max={0.8}
                value={corrShift}
                onChange={(e) => setCorrShift(Number(e.target.value))}
                className="w-1/3 rounded border border-slate-700 bg-slate-950 px-1.5 py-1.5 font-mono text-white"
                title="Correlation shift toward +1"
              />
              <input
                type="number"
                step={0.25}
                value={rateShock}
                onChange={(e) => setRateShock(Number(e.target.value))}
                className="w-1/3 rounded border border-slate-700 bg-slate-950 px-1.5 py-1.5 font-mono text-white"
                title="10Y yield shock pp"
              />
            </div>
          </label>

          <div className="col-span-2 sm:col-span-5 flex flex-wrap items-center gap-2 pt-1">
            <button
              type="button"
              onClick={() => {
                setEqShock(-10);
                setVolMult(2.0);
                setCorrShift(0.5);
                setRateShock(0.5);
                setFxShock(5);
              }}
              className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-rose-300 hover:bg-rose-500/20"
            >
              Preset: Severe Multi-Shock (-10% Eq, 2x Vol, +50bps Rate, +5% FX)
            </button>
            <button
              type="button"
              onClick={() => {
                setEqShock(0);
                setVolMult(1.0);
                setCorrShift(0.0);
                setRateShock(0);
                setFxShock(0);
              }}
              className="rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-300 hover:border-slate-500"
            >
              Reset Baseline
            </button>
            <button
              type="submit"
              disabled={loading}
              className="ml-auto rounded bg-amber-600 px-4 py-1.5 font-semibold text-white hover:bg-amber-500 disabled:opacity-50"
            >
              {loading ? 'Simulating...' : 'Run Digital Twin Simulation'}
            </button>
          </div>
        </form>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Monte Carlo Fan Chart & Tail Risk KPIs */}
      {mc && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
          <div className="grid grid-cols-2 gap-3 text-xs font-mono sm:grid-cols-6">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Median Terminal</span>
              <p className="mt-1 text-base font-bold text-emerald-400">
                ${mc.summary.terminal_median.toLocaleString()}
              </p>
              <span className="text-[10px] text-slate-500">
                ({mc.summary.median_return_pct >= 0 ? '+' : ''}
                {mc.summary.median_return_pct}%)
              </span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">P05 / P95 Range</span>
              <p className="mt-1 text-xs font-bold text-slate-200">
                ${Math.round(mc.summary.terminal_p05).toLocaleString()} &ndash; $
                {Math.round(mc.summary.terminal_p95).toLocaleString()}
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Horizon VaR / CVaR (95%)</span>
              <p className="mt-1 text-sm font-bold text-rose-400">
                {mc.summary.mc_var_95_loss_pct.toFixed(1)}% / {mc.summary.mc_cvar_95_loss_pct.toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">P95 Worst Drawdown</span>
              <p className="mt-1 text-base font-bold text-rose-400">
                {mc.summary.p95_worst_max_drawdown_pct.toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Prob. of Loss</span>
              <p className="mt-1 text-base font-bold text-amber-300">
                {mc.summary.prob_loss_pct.toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Prob. Gain &gt; 10%</span>
              <p className="mt-1 text-base font-bold text-emerald-400">
                {mc.summary.prob_gain_gt_10pct.toFixed(1)}%
              </p>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={mc.fan_chart} margin={{ top: 10, right: 20, left: 10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="day" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line type="monotone" dataKey="p95" stroke="#10b981" strokeDasharray="4 4" dot={false} name="95th Percentile ($)" />
                <Line type="monotone" dataKey="p50" stroke="#38bdf8" strokeWidth={2.5} dot={false} name="Median Path ($)" />
                <Line type="monotone" dataKey="p05" stroke="#f43f5e" strokeDasharray="4 4" dot={false} name="5th Percentile Tail ($)" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Side-by-Side Rebalancing & Historical Crisis Replays */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {compareResult && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-3">
            <div className="flex items-center gap-2">
              <Scale className="h-4 w-4 text-teal-400" />
              <h3 className="text-sm font-semibold text-white">
                Side-by-Side Rebalancing Experiment (Current vs. Defensive Blend)
              </h3>
            </div>
            <div className="flex flex-wrap gap-2 text-xs font-mono">
              {candidateWeights.map((h, i) => (
                <div key={h.ticker} className="flex items-center gap-1 rounded border border-slate-800 bg-slate-950 px-2 py-1">
                  <span className="text-slate-300">{h.ticker}</span>
                  <input
                    type="number"
                    min={0}
                    max={100}
                    value={h.weight}
                    onChange={(e) => {
                      const val = Number(e.target.value) || 0;
                      setCandidateWeights((prev) =>
                        prev.map((row, idx) => (idx === i ? { ...row, weight: val } : row))
                      );
                    }}
                    className="w-12 rounded bg-slate-900 px-1 text-teal-300"
                  />
                </div>
              ))}
            </div>
            <div className="grid grid-cols-2 gap-2.5 text-xs font-mono">
              <div className="rounded border border-slate-800 bg-slate-950/60 p-2.5">
                <span className="font-sans text-slate-500">Median Wealth Delta</span>
                <p className={compareResult.deltas.terminal_median_delta >= 0 ? 'font-bold text-emerald-400' : 'font-bold text-amber-300'}>
                  {compareResult.deltas.terminal_median_delta >= 0 ? '+' : ''}
                  ${compareResult.deltas.terminal_median_delta.toLocaleString()}
                </p>
              </div>
              <div className="rounded border border-slate-800 bg-slate-950/60 p-2.5">
                <span className="font-sans text-slate-500">95% CVaR Loss Delta</span>
                <p className={compareResult.deltas.mc_cvar_95_loss_delta_pct <= 0 ? 'font-bold text-emerald-400' : 'font-bold text-rose-400'}>
                  {compareResult.deltas.mc_cvar_95_loss_delta_pct >= 0 ? '+' : ''}
                  {compareResult.deltas.mc_cvar_95_loss_delta_pct.toFixed(2)}%
                </p>
              </div>
            </div>
          </div>
        )}

        {simResult && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-3">
            <div className="flex items-center gap-2">
              <History className="h-4 w-4 text-rose-400" />
              <h3 className="text-sm font-semibold text-white">
                Historical Crisis Replay (2008 GFC &bull; 2020 COVID &bull; 2022 Tightening)
              </h3>
            </div>
            <div className="space-y-2 text-xs">
              {simResult.crisis_replays.map((cr) => (
                <div
                  key={cr.crisis_id}
                  className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-1"
                >
                  <div className="flex items-center justify-between font-mono">
                    <span className="font-sans font-semibold text-white">{cr.name}</span>
                    {cr.covered && cr.cumulative_return_pct !== undefined ? (
                      <span className="text-rose-400 font-bold">
                        {cr.cumulative_return_pct >= 0 ? '+' : ''}
                        {cr.cumulative_return_pct.toFixed(1)}% (Max DD {cr.max_drawdown_pct?.toFixed(1)}%)
                      </span>
                    ) : (
                      <span className="text-amber-300">Not Covered</span>
                    )}
                  </div>
                  <p className="text-[11px] text-slate-400">
                    Window: {cr.window.start_date} &rarr; {cr.window.end_date} &bull; Covered:{' '}
                    {cr.assets_covered.join(', ') || 'None'}
                    {cr.assets_excluded_unlisted.length > 0 && (
                      <span className="text-amber-300">
                        {' '}
                        &bull; Excluded (Unlisted): {cr.assets_excluded_unlisted.join(', ')}
                      </span>
                    )}
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
