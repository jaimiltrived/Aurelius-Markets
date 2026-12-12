import React, { useState } from 'react';
import {
  Activity,
  AlertOctagon,
  GitBranch,
  Network,
  Scale,
  ShieldAlert,
  Shuffle,
  Sliders,
} from 'lucide-react';
import { api } from '../services/api';
import type { V3TerminalResponse } from '../types';
import { formatPrice } from '../utils/currency';

interface Props {
  data: V3TerminalResponse | null;
}

export const V3ResearchTerminal: React.FC<Props> = ({ data }) => {
  const [indexShock, setIndexShock] = useState(-2.0);
  const [vixShock, setVixShock] = useState(20.0);
  const [rateShock, setRateShock] = useState(0.25);
  const [customImpact, setCustomImpact] = useState<number | null>(null);
  const [runningStress, setRunningStress] = useState(false);

  if (!data) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-10 text-center text-xs text-slate-400">
        Loading Aurelius Markets v3.0 Uncertainty, Risk, Quant Research &amp; Strategy Lab...
      </div>
    );
  }

  const { uncertainty, quant_research, risk_profile, strategy_lab, knowledge_graph, governance_log } = data;
  const fp = (v: number) => formatPrice(v, data.ticker, data.currency_symbol);

  const handleStressSim = async (e: React.FormEvent) => {
    e.preventDefault();
    setRunningStress(true);
    try {
      const res = await api.runCustomStressTest({
        ticker: data.ticker,
        index_shock_pct: indexShock,
        vix_change_pct: vixShock,
        rate_shock_pp: rateShock,
      });
      setCustomImpact(res.estimated_return_pct);
    } finally {
      setRunningStress(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Row 1: Engine 2 & 5 — Conformal Uncertainty & Meta-Learner Reliability Card */}
      <div className="rounded-xl border border-violet-500/30 bg-slate-900/70 p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2.5">
            <Scale className="h-4 w-4 text-violet-400" />
            <div>
              <h3 className="text-sm font-semibold text-white">
                Prediction Reliability &amp; Conformal Uncertainty Card ({data.ticker} &bull; T+1)
              </h3>
              <p className="text-xs text-slate-400">
                Chronological Meta-Learner vs. Base Ensemble + Split-Conformal Prediction Interval
              </p>
            </div>
          </div>

          <span
            className={`rounded-full border px-3 py-1 text-xs font-semibold ${
              uncertainty.decision_state.includes('ABSTAIN')
                ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                : 'border-emerald-500/40 bg-emerald-500/15 text-emerald-400'
            }`}
          >
            {uncertainty.decision_state}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-6 font-mono">
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <span className="font-sans text-slate-500">Base Calibrated Prob</span>
            <p className="mt-1 text-lg font-bold text-emerald-400">
              {uncertainty.calibrated_probability_pct}%
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <span className="font-sans text-slate-500">Meta-Learner Prob</span>
            <p className="mt-1 text-lg font-bold text-violet-300">
              {uncertainty.meta_learner_probability_pct}%
            </p>
            <span className="text-[10px] text-slate-500">
              OOF Brier {uncertainty.meta_oof_brier.toFixed(4)}
            </span>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 col-span-2">
            <span className="font-sans text-slate-500">
              {uncertainty.target_coverage_pct}% Conformal Interval (Emp: {uncertainty.empirical_coverage_pct}%)
            </span>
            <p className="mt-1 text-base font-bold text-sky-300">
              {fp(uncertainty.conformal_low_price)} &mdash; {fp(uncertainty.conformal_high_price)}
            </p>
            <span className="text-[10px] text-slate-500">
              Width: {uncertainty.interval_width_pct.toFixed(2)}%
            </span>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <span className="font-sans text-slate-500">Model Agreement</span>
            <p className="mt-1 font-sans text-xs font-semibold text-slate-200">
              {uncertainty.model_agreement}
            </p>
            <span className="text-[10px] text-slate-500">σ={uncertainty.disagreement_std.toFixed(3)}</span>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <span className="font-sans text-slate-500">Calibration &amp; Feed</span>
            <p className="mt-1 font-sans text-xs font-semibold text-emerald-400">
              {uncertainty.calibration_status}
            </p>
            <span className="text-[10px] text-slate-500">{uncertainty.data_freshness}</span>
          </div>
        </div>
      </div>

      {/* Row 2: Engine 4 — Institutional Risk Intelligence & Stress Testing Lab */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-rose-400" />
              <h3 className="text-sm font-semibold text-white">
                Risk Intelligence (1Y Tail Risk &amp; Factor Exposures)
              </h3>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              Beta: {risk_profile.sensitivities.market_beta}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs font-mono sm:grid-cols-4">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">Daily VaR (95%)</span>
              <p className="font-semibold text-rose-400">{risk_profile.var_95_daily_pct.toFixed(2)}%</p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">Expected Shortfall (95%)</span>
              <p className="font-semibold text-rose-400">
                {risk_profile.expected_shortfall_95_pct.toFixed(2)}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">1Y Max Drawdown</span>
              <p className="font-semibold text-rose-400">{risk_profile.max_drawdown_1y_pct.toFixed(1)}%</p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">Sharpe / Sortino</span>
              <p className="font-semibold text-sky-400">
                {risk_profile.sharpe_1y.toFixed(2)} / {risk_profile.sortino_1y.toFixed(2)}
              </p>
            </div>
          </div>

          <div className="space-y-2 text-xs">
            <p className="font-medium text-slate-400">Preset Stress Scenarios (OLS Factor Sensitivities)</p>
            {risk_profile.stress_scenarios.map((sc, i) => (
              <div
                key={i}
                className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-2"
              >
                <span className="text-slate-300">{sc.scenario}</span>
                <span
                  className={`font-mono font-bold ${
                    sc.estimated_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  {sc.estimated_return_pct >= 0 ? '+' : ''}
                  {sc.estimated_return_pct.toFixed(2)}%
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Custom Scenario Laboratory */}
        <form
          onSubmit={handleStressSim}
          className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4"
        >
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-amber-400" />
            <div>
              <h3 className="text-sm font-semibold text-white">Interactive Stress-Test Scenario Lab</h3>
              <p className="text-xs text-slate-400">
                Estimates asset-specific impact from OLS market, VIX, and 10Y yield sensitivities
              </p>
            </div>
          </div>

          <div className="space-y-3 text-xs">
            <label className="block space-y-1">
              <div className="flex justify-between">
                <span className="text-slate-400">Benchmark Index Shock (%)</span>
                <span className="font-mono text-slate-200">{indexShock.toFixed(1)}%</span>
              </div>
              <input
                type="range"
                min="-8"
                max="5"
                step="0.5"
                value={indexShock}
                onChange={(e) => setIndexShock(Number(e.target.value))}
                className="w-full accent-rose-500"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between">
                <span className="text-slate-400">VIX Volatility Shock (%)</span>
                <span className="font-mono text-slate-200">{vixShock >= 0 ? '+' : ''}{vixShock.toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min="-30"
                max="60"
                step="5"
                value={vixShock}
                onChange={(e) => setVixShock(Number(e.target.value))}
                className="w-full accent-amber-500"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between">
                <span className="text-slate-400">10Y Treasury Yield Shock (pp)</span>
                <span className="font-mono text-slate-200">{rateShock >= 0 ? '+' : ''}{rateShock.toFixed(2)} pp</span>
              </div>
              <input
                type="range"
                min="-0.5"
                max="0.75"
                step="0.05"
                value={rateShock}
                onChange={(e) => setRateShock(Number(e.target.value))}
                className="w-full accent-sky-500"
              />
            </label>
          </div>

          <div className="flex items-center justify-between pt-2">
            <button
              type="submit"
              disabled={runningStress}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
            >
              <AlertOctagon className="h-3.5 w-3.5" />
              {runningStress ? 'Simulating...' : 'Run Stress Scenario'}
            </button>

            {customImpact !== null && (
              <div className="text-right font-mono">
                <span className="text-[11px] font-sans text-slate-400">Estimated {data.ticker} Shock:</span>
                <p className={`text-lg font-bold ${customImpact >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                  {customImpact >= 0 ? '+' : ''}
                  {customImpact.toFixed(2)}%
                </p>
              </div>
            )}
          </div>
        </form>
      </div>

      {/* Row 3: Engine 3 (Quant Research) & Engine 6 (Monte Carlo + Parameter Sensitivity) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-sky-400" />
              <h3 className="text-sm font-semibold text-white">
                Quant Research — Dynamic Correlations &amp; EWMA Vol
              </h3>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              Breadth: {quant_research.market_breadth.pct_above_sma20}% &gt; SMA20
            </span>
          </div>

          <div className="grid grid-cols-3 gap-2 text-xs font-mono">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">EWMA Vol (λ=0.94)</span>
              <p className="font-semibold text-amber-300">{quant_research.ewma_volatility_pct}%</p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">Vol Clustering</span>
              <p className="font-semibold text-slate-200">{quant_research.vol_clustering_ratio}x</p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">Idiosyncratic Alpha</span>
              <p
                className={`font-semibold ${
                  quant_research.idiosyncratic_alpha_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {quant_research.idiosyncratic_alpha_pct >= 0 ? '+' : ''}
                {quant_research.idiosyncratic_alpha_pct}%/yr
              </p>
            </div>
          </div>

          <table className="w-full text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 font-sans">
                <th className="py-1.5 pr-3 font-medium">Benchmark</th>
                <th className="py-1.5 pr-3 text-right font-medium">20D Corr</th>
                <th className="py-1.5 pr-3 text-right font-medium">120D Corr</th>
                <th className="py-1.5 text-right font-medium">Regime Shift</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {quant_research.correlations.map((c) => (
                <tr key={c.benchmark}>
                  <td className="py-2 pr-3 font-sans text-slate-200">
                    {c.label} <span className="text-slate-500">({c.benchmark})</span>
                  </td>
                  <td className="py-2 pr-3 text-right text-slate-200">{c.corr_20d.toFixed(2)}</td>
                  <td className="py-2 pr-3 text-right text-slate-400">{c.corr_120d.toFixed(2)}</td>
                  <td
                    className={`py-2 text-right font-semibold ${
                      Math.abs(c.regime_shift) >= 0.2 ? 'text-amber-300' : 'text-slate-400'
                    }`}
                  >
                    {c.regime_shift >= 0 ? '+' : ''}
                    {c.regime_shift.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Strategy Lab: Monte Carlo & Parameter Sensitivity */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Shuffle className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-white">
                Strategy Lab — 500-Path Monte Carlo &amp; Sensitivity
              </h3>
            </div>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-sky-300">
              Deflated Sharpe Prob: {strategy_lab.deflated_sharpe_prob_pct}%
            </span>
          </div>

          <div className="grid grid-cols-4 gap-2 text-xs font-mono">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">MC Median (126d)</span>
              <p className="font-semibold text-emerald-400">
                {strategy_lab.monte_carlo.median_return_pct >= 0 ? '+' : ''}
                {strategy_lab.monte_carlo.median_return_pct}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">MC P5 Worst</span>
              <p className="font-semibold text-rose-400">
                {strategy_lab.monte_carlo.p05_worst_case_pct}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">MC P95 Best</span>
              <p className="font-semibold text-emerald-400">
                +{strategy_lab.monte_carlo.p95_best_case_pct}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <span className="font-sans text-slate-500">Prob. Profit</span>
              <p className="font-semibold text-sky-400">{strategy_lab.monte_carlo.prob_profit_pct}%</p>
            </div>
          </div>

          <table className="w-full text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 font-sans">
                <th className="py-1.5 pr-3 font-medium">Threshold</th>
                <th className="py-1.5 pr-3 text-right font-medium">Return %</th>
                <th className="py-1.5 pr-3 text-right font-medium">Sharpe</th>
                <th className="py-1.5 pr-3 text-right font-medium">Max DD</th>
                <th className="py-1.5 text-right font-medium">Win Rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {strategy_lab.parameter_sensitivity.map((row) => (
                <tr key={row.threshold}>
                  <td className="py-1.5 pr-3 text-slate-200">{(row.threshold * 100).toFixed(0)}%</td>
                  <td className={`py-1.5 pr-3 text-right ${row.total_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {row.total_return_pct >= 0 ? '+' : ''}{row.total_return_pct.toFixed(1)}%
                  </td>
                  <td className="py-1.5 pr-3 text-right text-sky-400">{row.sharpe_ratio.toFixed(2)}</td>
                  <td className="py-1.5 pr-3 text-right text-rose-400">{row.max_drawdown_pct.toFixed(1)}%</td>
                  <td className="py-1.5 text-right text-slate-300">{row.win_rate_pct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Row 4: Engine 7 (Knowledge Graph) & Engine 8 (Governance Ledger) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Network className="h-4 w-4 text-violet-400" />
              <h3 className="text-sm font-semibold text-white">
                Financial Knowledge Graph ({knowledge_graph.sector})
              </h3>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              {knowledge_graph.edge_count} verified links
            </span>
          </div>

          <div className="space-y-2 max-h-64 overflow-y-auto pr-1 text-xs">
            {knowledge_graph.edges.map((e, i) => (
              <div key={i} className="rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 space-y-0.5">
                <div className="flex items-center justify-between gap-2 font-mono">
                  <span>
                    <strong className="text-white">{e.source}</strong>{' '}
                    <span className="text-violet-400">&mdash;[{e.relation}]&rarr;</span>{' '}
                    <span className="text-sky-300">{e.target}</span>
                  </span>
                  <span className="text-[10px] text-slate-500">{(e.confidence * 100).toFixed(0)}%</span>
                </div>
                <p className="text-[11px] text-slate-400">
                  {e.evidence} &bull; {e.effective_date}
                </p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-3">
          <div className="flex items-center gap-2">
            <GitBranch className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-white">
              Autonomous MLOps Governance Ledger ({data.ticker})
            </h3>
          </div>

          <div className="space-y-2 max-h-64 overflow-y-auto pr-1 text-xs">
            {governance_log.length === 0 ? (
              <p className="text-slate-400">No governance events logged yet for {data.ticker}.</p>
            ) : (
              governance_log.map((g) => (
                <div key={g.event_id} className="rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 space-y-0.5">
                  <div className="flex items-center justify-between font-mono">
                    <span className="font-semibold text-emerald-400">
                      {g.action} &rarr; {g.new_stage}
                    </span>
                    <span className="text-[10px] text-slate-500">{g.created_at.slice(0, 19)}</span>
                  </div>
                  <p className="text-slate-300">{g.rationale}</p>
                  <p className="text-[10px] font-mono text-slate-500">
                    Model: {g.model_version} &bull; Actor: {g.actor}
                  </p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
