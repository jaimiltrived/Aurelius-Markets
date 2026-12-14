import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart2,
  CheckCircle2,
  GitCompare,
  Play,
  ShieldAlert,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type { BacktestCompareResponse, InstitutionalBacktestResponse } from '../types';

export function BacktestingLabPanel({ defaultTicker }: { defaultTicker: string }) {
  const [symbolsText, setSymbolsText] = useState(`${defaultTicker},NVDA,QQQ`);
  const [benchmark, setBenchmark] = useState('SPY');
  const [strategyName, setStrategyName] = useState('momentum');
  const [directionMode, setDirectionMode] = useState<'long_only' | 'long_short'>('long_only');
  const [rebalanceFreq, setRebalanceFreq] = useState<'daily' | 'weekly' | 'monthly'>('weekly');
  const [horizon, setHorizon] = useState<'1D' | '5D' | '21D'>('1D');
  const [baseCurrency, setBaseCurrency] = useState('USD');
  const [initialCapital, setInitialCapital] = useState(100000);
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');

  // Execution assumptions
  const [brokerageBps, setBrokerageBps] = useState(2.0);
  const [regulatoryBps, setRegulatoryBps] = useState(1.0);
  const [spreadBps, setSpreadBps] = useState(3.0);
  const [slippageBps, setSlippageBps] = useState(2.0);
  const [impactCoeffBps, setImpactCoeffBps] = useState(10.0);
  const [maxAdvPct, setMaxAdvPct] = useState(5.0);
  const [maxWeightPct, setMaxWeightPct] = useState(45.0);
  const [allowPartialFills, setAllowPartialFills] = useState(true);

  // Walk-forward settings
  const [wfEnabled, setWfEnabled] = useState(true);
  const [wfMode, setWfMode] = useState<'rolling' | 'expanding'>('rolling');
  const [trainBars, setTrainBars] = useState(252);
  const [testBars, setTestBars] = useState(63);
  const [purgeBars, setPurgeBars] = useState(5);
  const [embargoBars, setEmbargoBars] = useState(5);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeRun, setActiveRun] = useState<InstitutionalBacktestResponse | null>(null);
  const [savedRuns, setSavedRuns] = useState<InstitutionalBacktestResponse[]>([]);
  const [selectedCompareIds, setSelectedCompareIds] = useState<string[]>([]);
  const [compareResult, setCompareResult] = useState<BacktestCompareResponse | null>(null);

  const loadRuns = async () => {
    try {
      const res = await api.listBacktestRuns(20);
      setSavedRuns(res.runs || []);
    } catch {
      // keep silent on initial offline mount
    }
  };

  useEffect(() => {
    loadRuns();
  }, []);

  const handleRunBacktest = async () => {
    setRunning(true);
    setError(null);
    setCompareResult(null);
    try {
      const symbols = symbolsText
        .split(',')
        .map((s) => s.trim().toUpperCase())
        .filter(Boolean);
      const res = await api.runInstitutionalBacktest({
        symbols,
        benchmark_symbol: benchmark.trim().toUpperCase() || 'SPY',
        strategy_name: strategyName,
        direction_mode: directionMode,
        rebalance_frequency: rebalanceFreq,
        horizon,
        start_date: startDate || null,
        end_date: endDate || null,
        initial_capital: initialCapital,
        base_currency: baseCurrency,
        execution: {
          brokerage_bps: brokerageBps,
          regulatory_bps: regulatoryBps,
          spread_bps: spreadBps,
          slippage_bps: slippageBps,
          market_impact_coeff_bps: impactCoeffBps,
          max_adv_participation_pct: maxAdvPct / 100,
          max_position_weight: maxWeightPct / 100,
          allow_partial_fills: allowPartialFills,
        },
        walk_forward: {
          enabled: wfEnabled,
          mode: wfMode,
          train_window_bars: trainBars,
          test_window_bars: testBars,
          purge_bars: purgeBars,
          embargo_bars: embargoBars,
          optimize_on_train: true,
        },
      });
      setActiveRun(res);
      await loadRuns();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Backtest execution failed');
    } finally {
      setRunning(false);
    }
  };

  const handleSelectSavedRun = async (runId: string) => {
    setError(null);
    try {
      const detail = await api.getBacktestRunDetail(runId);
      setActiveRun(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load persisted run');
    }
  };

  const toggleCompareId = (runId: string) => {
    setSelectedCompareIds((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : prev.length < 6 ? [...prev, runId] : prev
    );
  };

  const handleCompare = async () => {
    if (selectedCompareIds.length < 2) return;
    setError(null);
    try {
      const res = await api.compareBacktestRuns(selectedCompareIds);
      setCompareResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison failed');
    }
  };

  const m = activeRun?.summary_metrics;
  const r = activeRun?.risk_metrics;
  const ccySymbol = baseCurrency === 'INR' ? '₹' : '$';

  return (
    <div className="space-y-6">
      {/* Header & Simulation Separation Banner */}
      <div className="rounded-xl border border-[#262933] bg-[#13151c] p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <BarChart2 className="h-5 w-5 text-amber-400" />
              <h2 className="text-lg font-semibold tracking-tight text-stone-100">
                Institutional Backtesting &amp; Execution Simulator
              </h2>
              <span className="rounded bg-amber-500/15 px-2 py-0.5 text-[10px] font-mono uppercase tracking-wider text-amber-300">
                Point-in-Time · Open(t+1) Fill
              </span>
            </div>
            <p className="mt-1 text-xs text-stone-400">
              Event-driven historical simulation with ADV participation caps, partial/delayed fills, square-root market impact,
              FX conversion, and walk-forward IS/OOS separation.
            </p>
          </div>
          <button
            onClick={handleRunBacktest}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-stone-950 transition hover:bg-amber-400 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {running ? 'Simulating Chronologically…' : 'Run Institutional Backtest'}
          </button>
        </div>

        <div className="mt-4 flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            <strong>Simulated Historical Performance Notice:</strong> Results below reflect simulated execution under assumed costs and liquidity caps. They are not actual investment returns and do not guarantee future performance.
          </span>
        </div>

        {/* Strategy & Execution Config Grid */}
        <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-3">
          {/* Column 1: Universe & Strategy */}
          <div className="space-y-3 rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5">
            <div className="text-[11px] font-mono uppercase tracking-wider text-stone-400">1. Strategy &amp; Universe</div>
            <div>
              <label className="block text-[11px] text-stone-400">Asset Symbols (comma-separated)</label>
              <input
                value={symbolsText}
                onChange={(e) => setSymbolsText(e.target.value)}
                className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2.5 py-1.5 text-xs font-mono text-stone-100"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] text-stone-400">Strategy Rule</label>
                <select
                  value={strategyName}
                  onChange={(e) => setStrategyName(e.target.value)}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1.5 text-xs text-stone-100"
                >
                  <option value="momentum">Momentum</option>
                  <option value="mean_reversion">Mean Reversion</option>
                  <option value="probability_threshold">Causal Probability Threshold</option>
                  <option value="universal_forecast">Universal Forecast Signal</option>
                  <option value="equal_weight">Equal Weight Portfolio</option>
                  <option value="buy_and_hold">Buy &amp; Hold Benchmark</option>
                  <option value="custom_allocation">Custom Allocation</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Direction Mode</label>
                <select
                  value={directionMode}
                  onChange={(e) => setDirectionMode(e.target.value as 'long_only' | 'long_short')}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1.5 text-xs text-stone-100"
                >
                  <option value="long_only">Long-Only</option>
                  <option value="long_short">Long / Short</option>
                </select>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="block text-[11px] text-stone-400">Rebalance</label>
                <select
                  value={rebalanceFreq}
                  onChange={(e) => setRebalanceFreq(e.target.value as 'daily' | 'weekly' | 'monthly')}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1.5 text-xs text-stone-100"
                >
                  <option value="daily">Daily</option>
                  <option value="weekly">Weekly</option>
                  <option value="monthly">Monthly</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Horizon</label>
                <select
                  value={horizon}
                  onChange={(e) => setHorizon(e.target.value as '1D' | '5D' | '21D')}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1.5 text-xs text-stone-100"
                >
                  <option value="1D">1D</option>
                  <option value="5D">5D</option>
                  <option value="21D">21D</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Base CCY</label>
                <select
                  value={baseCurrency}
                  onChange={(e) => setBaseCurrency(e.target.value)}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1.5 text-xs text-stone-100"
                >
                  <option value="USD">USD ($)</option>
                  <option value="INR">INR (₹)</option>
                </select>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="block text-[11px] text-stone-400">Benchmark</label>
                <input
                  value={benchmark}
                  onChange={(e) => setBenchmark(e.target.value)}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Start Date</label>
                <input
                  type="date"
                  value={startDate}
                  onChange={(e) => setStartDate(e.target.value)}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-1.5 py-1 text-[11px] text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">End Date</label>
                <input
                  type="date"
                  value={endDate}
                  onChange={(e) => setEndDate(e.target.value)}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-1.5 py-1 text-[11px] text-stone-100"
                />
              </div>
            </div>
          </div>

          {/* Column 2: Execution & Liquidity */}
          <div className="space-y-3 rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5">
            <div className="text-[11px] font-mono uppercase tracking-wider text-stone-400">2. Execution &amp; Liquidity Model</div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] text-stone-400">Initial Capital</label>
                <input
                  type="number"
                  value={initialCapital}
                  onChange={(e) => setInitialCapital(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Max Position (%)</label>
                <input
                  type="number"
                  value={maxWeightPct}
                  onChange={(e) => setMaxWeightPct(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="block text-[11px] text-stone-400">Brokerage (bps)</label>
                <input
                  type="number"
                  step="0.5"
                  value={brokerageBps}
                  onChange={(e) => setBrokerageBps(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Reg/Exch (bps)</label>
                <input
                  type="number"
                  step="0.5"
                  value={regulatoryBps}
                  onChange={(e) => setRegulatoryBps(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Spread (bps)</label>
                <input
                  type="number"
                  step="0.5"
                  value={spreadBps}
                  onChange={(e) => setSpreadBps(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="block text-[11px] text-stone-400">Slippage (bps)</label>
                <input
                  type="number"
                  step="0.5"
                  value={slippageBps}
                  onChange={(e) => setSlippageBps(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Sqrt Impact (bps)</label>
                <input
                  type="number"
                  step="1"
                  value={impactCoeffBps}
                  onChange={(e) => setImpactCoeffBps(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">ADV Cap (%)</label>
                <input
                  type="number"
                  step="0.5"
                  value={maxAdvPct}
                  onChange={(e) => setMaxAdvPct(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
            </div>
            <label className="flex items-center gap-2 text-xs text-stone-300">
              <input
                type="checkbox"
                checked={allowPartialFills}
                onChange={(e) => setAllowPartialFills(e.target.checked)}
                className="rounded border-stone-600"
              />
              Queue overflow slices as partial/delayed fills at Open(t+1)
            </label>
          </div>

          {/* Column 3: Walk-Forward Validation */}
          <div className="space-y-3 rounded-lg border border-[#22252f] bg-[#0e1015] p-3.5">
            <div className="text-[11px] font-mono uppercase tracking-wider text-stone-400">3. Walk-Forward Validation</div>
            <div className="flex items-center justify-between">
              <label className="flex items-center gap-2 text-xs text-stone-300">
                <input
                  type="checkbox"
                  checked={wfEnabled}
                  onChange={(e) => setWfEnabled(e.target.checked)}
                />
                Enable IS/OOS Walk-Forward Splits
              </label>
              <select
                value={wfMode}
                onChange={(e) => setWfMode(e.target.value as 'rolling' | 'expanding')}
                className="rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs text-stone-100"
              >
                <option value="rolling">Rolling</option>
                <option value="expanding">Expanding</option>
              </select>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] text-stone-400">Train Window (bars)</label>
                <input
                  type="number"
                  value={trainBars}
                  onChange={(e) => setTrainBars(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Test Window (bars)</label>
                <input
                  type="number"
                  value={testBars}
                  onChange={(e) => setTestBars(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] text-stone-400">Purge Overlap (bars)</label>
                <input
                  type="number"
                  value={purgeBars}
                  onChange={(e) => setPurgeBars(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-stone-400">Embargo Gap (bars)</label>
                <input
                  type="number"
                  value={embargoBars}
                  onChange={(e) => setEmbargoBars(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-[#2a2e3b] bg-[#161922] px-2 py-1 text-xs font-mono text-stone-100"
                />
              </div>
            </div>
            <p className="text-[11px] text-stone-500">
              Hyperparameters are fit exclusively on each training window and locked before scoring untouched test folds.
            </p>
          </div>
        </div>

        {error && (
          <div className="mt-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            <ShieldAlert className="mr-1.5 inline h-4 w-4" />
            {error}
          </div>
        )}
      </div>

      {/* Results View */}
      {activeRun && m && r && (
        <>
          {/* KPI Grid */}
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4 lg:grid-cols-6">
            {[
              { label: 'Total Return', val: `${m.total_return_pct >= 0 ? '+' : ''}${m.total_return_pct.toFixed(2)}%`, tone: m.total_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400' },
              { label: 'CAGR / Bench', val: `${m.cagr_pct.toFixed(2)}% / ${m.benchmark_cagr_pct.toFixed(2)}%`, tone: 'text-stone-100' },
              { label: 'Sharpe / Sortino', val: `${m.sharpe_ratio.toFixed(2)} / ${m.sortino_ratio.toFixed(2)}`, tone: 'text-amber-300' },
              { label: 'Max DD / Recovery', val: `${m.max_drawdown_pct.toFixed(2)}% (${m.recovery_period_bars}d)`, tone: 'text-rose-300' },
              { label: 'Info Ratio / TE', val: `${m.information_ratio.toFixed(2)} / ${m.tracking_error_pct.toFixed(1)}%`, tone: 'text-stone-200' },
              { label: 'Tx Costs / Turnover', val: `${ccySymbol}${m.total_transaction_costs_base.toLocaleString()} (${m.turnover_pct.toFixed(0)}%)`, tone: 'text-stone-200' },
              { label: 'Calmar / Win Rate', val: `${m.calmar_ratio.toFixed(2)} / ${m.win_rate_pct.toFixed(1)}%`, tone: 'text-stone-200' },
              { label: 'Profit Factor', val: `${m.profit_factor.toFixed(2)}x`, tone: 'text-stone-200' },
              { label: 'Hist VaR / CVaR 95%', val: `-${r.historical_var_95_pct.toFixed(2)}% / -${r.historical_cvar_95_pct.toFixed(2)}%`, tone: 'text-rose-300' },
              { label: 'Hist VaR / CVaR 99%', val: `-${r.historical_var_99_pct.toFixed(2)}% / -${r.historical_cvar_99_pct.toFixed(2)}%`, tone: 'text-rose-400' },
              { label: 'Avg Gross / Net Exp', val: `${m.avg_gross_exposure_pct.toFixed(0)}% / ${m.avg_net_exposure_pct.toFixed(0)}%`, tone: 'text-stone-200' },
              { label: 'Orders (Fill/Part/Rej)', val: `${m.filled_orders} / ${m.partial_fills} / ${m.rejected_orders}`, tone: 'text-stone-300' },
            ].map((card) => (
              <div key={card.label} className="rounded-lg border border-[#262933] bg-[#13151c] p-3">
                <div className="text-[10px] font-mono uppercase tracking-wider text-stone-500">{card.label}</div>
                <div className={`mt-1 text-sm font-semibold font-mono ${card.tone}`}>{card.val}</div>
              </div>
            ))}
          </div>

          {/* Equity Curve & Drawdown Charts */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-[#262933] bg-[#13151c] p-4">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-300">
                  Simulated Portfolio Equity vs Benchmark ({activeRun.benchmark_symbol})
                </h3>
                <span className="text-[11px] font-mono text-stone-500">
                  {activeRun.start_date} → {activeRun.end_date} ({activeRun.base_currency})
                </span>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeRun.equity_curve}>
                    <CartesianGrid stroke="#22252f" strokeDasharray="3 3" />
                    <XAxis dataKey="date" tick={{ fill: '#78716c', fontSize: 10 }} minTickGap={30} />
                    <YAxis tick={{ fill: '#78716c', fontSize: 10 }} domain={['auto', 'auto']} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#13151c', borderColor: '#262933', fontSize: 11 }}
                    />
                    <Line type="monotone" dataKey="equity" name="Strategy Equity" stroke="#f59e0b" dot={false} strokeWidth={2} />
                    <Line type="monotone" dataKey="benchmark_equity" name="Benchmark Equity" stroke="#64748b" dot={false} strokeWidth={1.5} strokeDasharray="4 4" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-[#262933] bg-[#13151c] p-4">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-300">
                  Underwater Drawdown Profile (%)
                </h3>
                <span className="text-[11px] font-mono text-rose-400">
                  Max DD: {m.max_drawdown_pct.toFixed(2)}%
                </span>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={activeRun.equity_curve}>
                    <CartesianGrid stroke="#22252f" strokeDasharray="3 3" />
                    <XAxis dataKey="date" tick={{ fill: '#78716c', fontSize: 10 }} minTickGap={30} />
                    <YAxis tick={{ fill: '#78716c', fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#13151c', borderColor: '#262933', fontSize: 11 }}
                    />
                    <Area type="monotone" dataKey="drawdown_pct" name="Drawdown %" stroke="#f43f5e" fill="#f43f5e" fillOpacity={0.2} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Walk-Forward IS vs OOS Comparison */}
          {activeRun.walk_forward?.enabled && (
            <div className="rounded-xl border border-[#262933] bg-[#13151c] p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Activity className="h-4 w-4 text-amber-400" />
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-200">
                    Walk-Forward Validation ({activeRun.walk_forward.mode}, purge {activeRun.walk_forward.purge_bars} + embargo {activeRun.walk_forward.embargo_bars} bars)
                  </h3>
                </div>
                <div className="flex gap-4 text-xs font-mono">
                  <span className="text-stone-400">
                    Avg In-Sample Sharpe: <strong className="text-stone-100">{activeRun.walk_forward.in_sample_avg_sharpe.toFixed(3)}</strong>
                  </span>
                  <span className="text-amber-300">
                    Avg OOS Sharpe: <strong>{activeRun.walk_forward.out_of_sample_avg_sharpe.toFixed(3)}</strong>
                  </span>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="border-b border-[#262933] text-[10px] uppercase text-stone-500">
                    <tr>
                      <th className="py-2 pr-3">Fold</th>
                      <th className="py-2 pr-3">Train Window</th>
                      <th className="py-2 pr-3">Untouched Test Window</th>
                      <th className="py-2 pr-3">Train-Locked Params</th>
                      <th className="py-2 pr-3">IS Return / Sharpe</th>
                      <th className="py-2 pr-3">OOS Return / Sharpe</th>
                      <th className="py-2">OOS Max DD</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1f222c] text-stone-300">
                    {activeRun.walk_forward.folds.map((f) => (
                      <tr key={f.fold}>
                        <td className="py-2 pr-3">#{f.fold}</td>
                        <td className="py-2 pr-3">{f.train_start} → {f.train_end}</td>
                        <td className="py-2 pr-3 text-amber-200">{f.test_start} → {f.test_end}</td>
                        <td className="py-2 pr-3 text-stone-400">{JSON.stringify(f.selected_train_params)}</td>
                        <td className="py-2 pr-3">{f.in_sample_return_pct.toFixed(2)}% / {f.in_sample_sharpe.toFixed(2)}</td>
                        <td className="py-2 pr-3 font-semibold">{f.out_of_sample_return_pct.toFixed(2)}% / {f.out_of_sample_sharpe.toFixed(2)}</td>
                        <td className="py-2 text-rose-400">{f.out_of_sample_max_dd_pct.toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Data Provenance & Trade Fills */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="rounded-xl border border-[#262933] bg-[#13151c] p-4">
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-stone-300">
                Point-in-Time Provenance &amp; Warnings
              </h3>
              <ul className="space-y-1.5 text-[11px] text-stone-400">
                {activeRun.data_provenance.warnings.map((w, i) => (
                  <li key={i} className="rounded border border-[#242834] bg-[#0e1015] p-2">
                    {w}
                  </li>
                ))}
              </ul>
              <div className="mt-3 space-y-1 text-[11px] font-mono text-stone-400">
                {Object.entries(activeRun.data_provenance.fx_conversions || {}).map(([sym, desc]) => (
                  <div key={sym} className="flex justify-between">
                    <span>{sym} FX:</span>
                    <span className="text-stone-200">{desc}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-[#262933] bg-[#13151c] p-4 lg:col-span-2">
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-300">
                  Execution Ledger ({activeRun.trades.length} orders)
                </h3>
                <span className="text-[10px] font-mono text-stone-500">Showing up to 40 fills</span>
              </div>
              <div className="max-h-72 overflow-auto">
                <table className="w-full text-left text-[11px] font-mono">
                  <thead className="sticky top-0 bg-[#13151c] text-[10px] uppercase text-stone-500">
                    <tr>
                      <th className="py-1.5 pr-2">Sig → Exec</th>
                      <th className="py-1.5 pr-2">Asset</th>
                      <th className="py-1.5 pr-2">Side</th>
                      <th className="py-1.5 pr-2">Filled / Req</th>
                      <th className="py-1.5 pr-2">Status</th>
                      <th className="py-1.5 pr-2">Open Fill</th>
                      <th className="py-1.5 pr-2">Total Cost</th>
                      <th className="py-1.5">ADV %</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1f222c] text-stone-300">
                    {activeRun.trades.slice(0, 40).map((t, i) => (
                      <tr key={t.trade_id || i}>
                        <td className="py-1.5 pr-2">{t.signal_date} → {t.execution_date}</td>
                        <td className="py-1.5 pr-2 font-semibold text-stone-100">{t.symbol}</td>
                        <td className="py-1.5 pr-2">{t.side}</td>
                        <td className="py-1.5 pr-2">{t.filled_qty.toFixed(1)} / {t.requested_qty.toFixed(1)}</td>
                        <td className="py-1.5 pr-2">
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] ${
                              t.status === 'FILLED'
                                ? 'bg-emerald-500/15 text-emerald-300'
                                : t.status === 'PARTIAL_FILL'
                                  ? 'bg-amber-500/15 text-amber-300'
                                  : 'bg-rose-500/15 text-rose-300'
                            }`}
                          >
                            {t.status}
                          </span>
                        </td>
                        <td className="py-1.5 pr-2">{t.execution_price_local.toFixed(2)}</td>
                        <td className="py-1.5 pr-2">{ccySymbol}{t.total_cost_base.toFixed(2)}</td>
                        <td className="py-1.5">{t.adv_participation_pct.toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}

      {/* Persisted Runs History & Side-by-Side Comparison */}
      <div className="rounded-xl border border-[#262933] bg-[#13151c] p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-300">
            Persisted Backtest Runs ({savedRuns.length})
          </h3>
          <button
            onClick={handleCompare}
            disabled={selectedCompareIds.length < 2}
            className="inline-flex items-center gap-1.5 rounded border border-[#2c303d] bg-[#181b24] px-3 py-1.5 text-xs text-stone-200 hover:border-amber-400 disabled:opacity-40"
          >
            <GitCompare className="h-3.5 w-3.5 text-amber-400" />
            Compare Selected ({selectedCompareIds.length})
          </button>
        </div>
        {savedRuns.length === 0 ? (
          <p className="text-xs text-stone-500">No persisted backtest runs yet. Run a backtest above to record results.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-[#262933] text-[10px] uppercase text-stone-500">
                <tr>
                  <th className="py-2 pr-2">Cmp</th>
                  <th className="py-2 pr-3">Strategy</th>
                  <th className="py-2 pr-3">Universe</th>
                  <th className="py-2 pr-3">Window</th>
                  <th className="py-2 pr-3">Return %</th>
                  <th className="py-2 pr-3">Sharpe</th>
                  <th className="py-2 pr-3">Max DD</th>
                  <th className="py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1f222c] text-stone-300">
                {savedRuns.map((sr) => (
                  <tr key={sr.run_id}>
                    <td className="py-2 pr-2">
                      <input
                        type="checkbox"
                        checked={selectedCompareIds.includes(sr.run_id)}
                        onChange={() => toggleCompareId(sr.run_id)}
                      />
                    </td>
                    <td className="py-2 pr-3 font-semibold text-stone-100">{sr.strategy_name}</td>
                    <td className="py-2 pr-3">{sr.symbols.join(', ')} ({sr.base_currency})</td>
                    <td className="py-2 pr-3">{sr.start_date} → {sr.end_date}</td>
                    <td className="py-2 pr-3">{sr.summary_metrics.total_return_pct.toFixed(2)}%</td>
                    <td className="py-2 pr-3 text-amber-300">{sr.summary_metrics.sharpe_ratio.toFixed(2)}</td>
                    <td className="py-2 pr-3 text-rose-400">{sr.summary_metrics.max_drawdown_pct.toFixed(2)}%</td>
                    <td className="py-2">
                      <button
                        onClick={() => handleSelectSavedRun(sr.run_id)}
                        className="text-amber-400 underline hover:text-amber-300"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {compareResult && (
          <div className="mt-4 rounded-lg border border-amber-500/30 bg-[#0e1015] p-3">
            <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-amber-300">
              <CheckCircle2 className="h-4 w-4" />
              Side-by-Side Backtest Comparison (Leader by Sharpe: {compareResult.leader_by_sharpe.slice(0, 8)}…)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[11px] font-mono text-stone-300">
                <thead className="border-b border-[#262933] text-stone-500">
                  <tr>
                    <th className="py-1.5 pr-2">Strategy</th>
                    <th className="py-1.5 pr-2">Return %</th>
                    <th className="py-1.5 pr-2">CAGR %</th>
                    <th className="py-1.5 pr-2">Sharpe</th>
                    <th className="py-1.5 pr-2">Max DD</th>
                    <th className="py-1.5 pr-2">Info Ratio</th>
                    <th className="py-1.5 pr-2">OOS Sharpe</th>
                    <th className="py-1.5">Tx Costs</th>
                  </tr>
                </thead>
                <tbody>
                  {compareResult.comparisons.map((c) => (
                    <tr key={c.run_id}>
                      <td className="py-1.5 pr-2 font-semibold">{c.strategy_name}</td>
                      <td className="py-1.5 pr-2">{c.total_return_pct.toFixed(2)}%</td>
                      <td className="py-1.5 pr-2">{c.cagr_pct.toFixed(2)}%</td>
                      <td className="py-1.5 pr-2 text-amber-300">{c.sharpe_ratio.toFixed(3)}</td>
                      <td className="py-1.5 pr-2 text-rose-400">{c.max_drawdown_pct.toFixed(2)}%</td>
                      <td className="py-1.5 pr-2">{c.information_ratio.toFixed(3)}</td>
                      <td className="py-1.5 pr-2">{c.oos_avg_sharpe.toFixed(3)}</td>
                      <td className="py-1.5">{c.total_transaction_costs_base.toFixed(2)} {c.base_currency}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
