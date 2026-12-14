import React, { useCallback, useEffect, useState } from 'react';
import { Briefcase, Plus, ShieldAlert, Trash2 } from 'lucide-react';
import { api } from '../services/api';
import type { PortfolioRiskResponse } from '../types';

interface HoldingDraft {
  ticker: string;
  weight: number;
}

interface Props {
  activeTicker?: string;
}

const PRESETS: Record<string, HoldingDraft[]> = {
  'Global Multi-Market': [
    { ticker: 'SPY', weight: 35 },
    { ticker: 'NVDA', weight: 25 },
    { ticker: 'RELIANCE.NS', weight: 20 },
    { ticker: '^NSEI', weight: 20 },
  ],
  'US Tech & Index': [
    { ticker: 'SPY', weight: 40 },
    { ticker: 'QQQ', weight: 35 },
    { ticker: 'NVDA', weight: 25 },
  ],
  'India Core Basket': [
    { ticker: '^NSEI', weight: 40 },
    { ticker: 'RELIANCE.NS', weight: 30 },
    { ticker: 'TCS.NS', weight: 30 },
  ],
};

export const PortfolioRiskLab: React.FC<Props> = ({ activeTicker }) => {
  const [holdings, setHoldings] = useState<HoldingDraft[]>(PRESETS['Global Multi-Market']);
  const [lookback, setLookback] = useState(252);
  const [baseCurrency, setBaseCurrency] = useState('USD');
  const [result, setResult] = useState<PortfolioRiskResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runRisk = useCallback(async (draft: HoldingDraft[], days: number, baseCcy: string) => {
    const clean = draft.filter((h) => h.ticker.trim() && h.weight > 0);
    if (clean.length === 0) {
      setError('Add at least one valid holding with positive weight.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.evaluatePortfolioRisk({
        holdings: clean,
        lookback_days: days,
        base_currency: baseCcy,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Portfolio risk analysis failed');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    runRisk(holdings, lookback, baseCurrency);
    // Initial evaluation on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const addHolding = () => {
    const candidate = activeTicker && !holdings.some((h) => h.ticker === activeTicker)
      ? activeTicker
      : 'AAPL';
    setHoldings([...holdings, { ticker: candidate, weight: 15 }]);
  };

  const updateRow = (idx: number, field: keyof HoldingDraft, val: string) => {
    setHoldings((prev) =>
      prev.map((row, i) =>
        i === idx
          ? {
              ...row,
              [field]: field === 'weight' ? Math.max(0, Number(val) || 0) : val.toUpperCase(),
            }
          : row
      )
    );
  };

  const removeRow = (idx: number) => {
    if (holdings.length <= 1) return;
    setHoldings((prev) => prev.filter((_, i) => i !== idx));
  };

  return (
    <div className="rounded-xl border border-teal-500/30 bg-slate-900/70 p-5 shadow-lg space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2.5">
          <Briefcase className="h-4 w-4 text-teal-400" />
          <div>
            <h3 className="text-sm font-semibold text-white">
              Multi-Asset Portfolio Risk Engine (VaR &bull; CVaR &bull; Euler Risk &bull; Correlation Matrix)
            </h3>
            <p className="text-xs text-slate-400">
              Aligned cross-market portfolio risk decomposition across US ($), Indian (₹), and Index holdings
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {Object.keys(PRESETS).map((name) => (
            <button
              key={name}
              type="button"
              onClick={() => {
                setHoldings(PRESETS[name]);
                runRisk(PRESETS[name], lookback, baseCurrency);
              }}
              className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:border-teal-500/60 hover:text-teal-300"
            >
              {name}
            </button>
          ))}
        </div>
      </div>

      {/* Interactive Portfolio Builder */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          runRisk(holdings, lookback, baseCurrency);
        }}
        className="space-y-3"
      >
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
          {holdings.map((row, idx) => (
            <div
              key={`${idx}-${row.ticker}`}
              className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 p-2"
            >
              <input
                type="text"
                value={row.ticker}
                onChange={(e) => updateRow(idx, 'ticker', e.target.value)}
                placeholder="Ticker"
                className="w-28 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs font-mono text-white focus:border-teal-500 focus:outline-none"
              />
              <input
                type="number"
                min={1}
                step={1}
                value={row.weight}
                onChange={(e) => updateRow(idx, 'weight', e.target.value)}
                className="w-16 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs font-mono text-teal-300 focus:border-teal-500 focus:outline-none"
              />
              <span className="text-[11px] text-slate-500">w</span>
              <button
                type="button"
                onClick={() => removeRow(idx)}
                disabled={holdings.length <= 1}
                className="ml-auto rounded p-1 text-slate-500 hover:text-rose-400 disabled:opacity-30"
                title="Remove holding"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          <button
            type="button"
            onClick={addHolding}
            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-200 hover:border-teal-500/60"
          >
            <Plus className="h-3.5 w-3.5 text-teal-400" /> Add Asset
          </button>

          <label className="flex items-center gap-1.5 text-slate-400">
            Lookback:
            <select
              value={lookback}
              onChange={(e) => setLookback(Number(e.target.value))}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-200"
            >
              <option value={126}>126D (6M)</option>
              <option value={252}>252D (1Y)</option>
              <option value={504}>504D (2Y)</option>
            </select>
          </label>

          <label className="flex items-center gap-1.5 text-slate-400">
            Base CCY:
            <select
              value={baseCurrency}
              onChange={(e) => {
                const next = e.target.value;
                setBaseCurrency(next);
                runRisk(holdings, lookback, next);
              }}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-teal-300"
            >
              <option value="USD">USD ($)</option>
              <option value="INR">INR (₹)</option>
              <option value="GBP">GBP (£)</option>
              <option value="EUR">EUR (€)</option>
              <option value="LOCAL">LOCAL (Unconverted)</option>
            </select>
          </label>

          <button
            type="submit"
            disabled={loading}
            className="rounded bg-teal-600 px-4 py-1.5 font-semibold text-white hover:bg-teal-500 disabled:opacity-50"
          >
            {loading ? 'Calculating Risk...' : 'Compute Portfolio Risk'}
          </button>

          {result && (
            <span className="ml-auto font-mono text-[11px] text-slate-400">
              Aligned: {result.aligned_sessions} sessions ({result.window.start_date} &rarr;{' '}
              {result.window.end_date})
            </span>
          )}
        </div>
      </form>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="space-y-5">
          {/* Summary Risk KPIs */}
          <div className="grid grid-cols-2 gap-3 text-xs font-mono sm:grid-cols-6">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Hist. VaR Loss (95%)</span>
              <p className="mt-1 text-base font-bold text-amber-400">
                {(result.summary.historical_var_95_loss_pct ?? -result.summary.historical_var_95_pct).toFixed(2)}%
              </p>
              <span className="text-[10px] text-slate-500">
                Param: {(result.summary.parametric_var_95_loss_pct ?? -result.summary.parametric_var_95_pct).toFixed(2)}%
              </span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Hist. CVaR Loss (95%)</span>
              <p className="mt-1 text-base font-bold text-rose-400">
                {(result.summary.historical_cvar_95_loss_pct ?? -result.summary.historical_cvar_95_pct).toFixed(2)}%
              </p>
              <span className="text-[10px] text-slate-500">
                Param: {(result.summary.parametric_cvar_95_loss_pct ?? -result.summary.parametric_cvar_95_pct).toFixed(2)}%
              </span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">99% VaR / CVaR Loss</span>
              <p className="mt-1 text-sm font-bold text-rose-300">
                {(result.summary.historical_var_99_loss_pct ?? -result.summary.historical_var_99_pct).toFixed(2)}% /{' '}
                {(result.summary.historical_cvar_99_loss_pct ?? -result.summary.historical_cvar_99_pct).toFixed(2)}%
              </p>
              <span className="text-[10px] text-slate-500">CVaR &ge; VaR tail loss ({result.base_currency || 'USD'})</span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Ann. Vol ({result.base_currency || 'USD'})</span>
              <p className="mt-1 text-base font-bold text-sky-400">
                {result.summary.annualized_volatility_pct.toFixed(2)}%
              </p>
              <span className="text-[10px] text-slate-500">
                Div: {result.summary.diversification_ratio.toFixed(2)}x
                {result.fx_missing_fallback_used ? ' • FX offline' : result.fx_conversion_applied ? ' • FX adj.' : ''}
              </span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Max Drawdown</span>
              <p className="mt-1 text-base font-bold text-rose-400">
                {result.summary.max_drawdown_pct.toFixed(2)}%
              </p>
              <span className="text-[10px] text-slate-500">
                Beta: {result.summary.portfolio_beta.toFixed(2)}x
              </span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="font-sans text-slate-500">Sharpe / Sortino</span>
              <p className="mt-1 text-base font-bold text-emerald-400">
                {result.summary.sharpe_ratio.toFixed(2)} / {result.summary.sortino_ratio.toFixed(2)}
              </p>
              <span className="text-[10px] text-slate-500">
                Ann Ret: {result.summary.annualized_return_pct >= 0 ? '+' : ''}
                {result.summary.annualized_return_pct.toFixed(1)}%
              </span>
            </div>
          </div>

          {/* Euler Risk Contribution & Correlation Matrix */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Euler Analytical Risk Contribution vs. Capital Weight
              </h4>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="border-b border-slate-800 font-sans text-[11px] text-slate-400">
                    <tr>
                      <th className="py-1.5 pr-2">Asset</th>
                      <th className="py-1.5 px-2">Sector</th>
                      <th className="py-1.5 px-2">Wt %</th>
                      <th className="py-1.5 px-2">Risk %</th>
                      <th className="py-1.5 pl-2">RP Wt %</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {result.holdings.map((h) => (
                      <tr key={h.ticker}>
                        <td className="py-1.5 pr-2 font-semibold text-white">
                          {h.ticker}{' '}
                          <span className="text-[10px] text-slate-500">{h.currency_code}</span>
                        </td>
                        <td className="py-1.5 px-2 font-sans text-slate-400">{h.sector}</td>
                        <td className="py-1.5 px-2 text-slate-200">{h.weight_pct.toFixed(1)}%</td>
                        <td className="py-1.5 px-2 font-semibold text-teal-400">
                          {h.risk_contribution_pct.toFixed(1)}%
                        </td>
                        <td className="py-1.5 pl-2 text-sky-300">
                          {h.risk_parity_weight_pct.toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Aligned Daily Return Correlation Matrix
              </h4>
              <div className="overflow-x-auto">
                <table className="w-full text-center text-[11px] font-mono">
                  <thead>
                    <tr>
                      <th className="py-1 text-left text-slate-500">Asset</th>
                      {result.tickers.map((t) => (
                        <th key={t} className="py-1 px-1.5 text-slate-300">
                          {t}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {result.tickers.map((rowSym, rIdx) => (
                      <tr key={rowSym}>
                        <td className="py-1 pr-2 text-left font-semibold text-slate-200">
                          {rowSym}
                        </td>
                        {result.correlation_matrix[rIdx].map((val, cIdx) => {
                          const bg =
                            rIdx === cIdx
                              ? 'bg-slate-800 text-slate-300'
                              : val >= 0.65
                                ? 'bg-rose-500/20 text-rose-300'
                                : val <= 0.25
                                  ? 'bg-emerald-500/20 text-emerald-300'
                                  : 'bg-sky-500/10 text-sky-200';
                          return (
                            <td key={cIdx} className={`rounded px-1.5 py-1 ${bg}`}>
                              {val.toFixed(2)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Exposure Breakdown & Stress Tests */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Currency, Exchange &amp; Sector Risk Exposure
              </h4>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="space-y-1.5">
                  <span className="text-[11px] font-semibold text-slate-400">By Currency</span>
                  {result.exposures.by_currency.map((ex) => (
                    <div key={ex.name} className="flex justify-between font-mono text-slate-300">
                      <span>{ex.name}</span>
                      <span>
                        {ex.weight_pct.toFixed(1)}% wt /{' '}
                        <span className="text-teal-400">{ex.risk_share_pct.toFixed(1)}% risk</span>
                      </span>
                    </div>
                  ))}
                </div>
                <div className="space-y-1.5">
                  <span className="text-[11px] font-semibold text-slate-400">By Sector</span>
                  {result.exposures.by_sector.map((sec) => (
                    <div key={sec.name} className="flex justify-between font-mono text-slate-300">
                      <span className="truncate pr-2 font-sans">{sec.name}</span>
                      <span className="shrink-0 text-teal-400">{sec.risk_share_pct.toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Sensitivity-Weighted Portfolio Stress Tests
              </h4>
              <div className="space-y-1.5 text-xs">
                {result.stress_tests.map((st) => (
                  <div
                    key={st.scenario}
                    className="flex items-center justify-between rounded border border-slate-800/70 bg-slate-900/60 px-2.5 py-1.5"
                  >
                    <span className="text-slate-300">{st.scenario}</span>
                    <span
                      className={`font-mono font-bold ${
                        st.estimated_portfolio_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {st.estimated_portfolio_return_pct >= 0 ? '+' : ''}
                      {st.estimated_portfolio_return_pct.toFixed(2)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
