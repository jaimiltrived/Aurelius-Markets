import React from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { BacktestResponse } from '../types';

interface Props {
  backtest: BacktestResponse;
}

export const BacktestChart: React.FC<Props> = ({ backtest }) => {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-white">
            Walk-Forward Out-of-Sample Strategy Backtest (Net of 5 bps Costs)
          </h3>
          <p className="text-xs text-slate-400">
            Regime-aware position sizing vs. Buy &amp; Hold benchmark (Base = 100)
          </p>
        </div>

        <div className="flex flex-wrap gap-4 text-xs font-mono">
          <div>
            <span className="text-slate-500">Strategy: </span>
            <span className={backtest.total_return_pct >= 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
              {backtest.total_return_pct >= 0 ? '+' : ''}
              {backtest.total_return_pct.toFixed(1)}%
            </span>
          </div>
          <div>
            <span className="text-slate-500">Buy &amp; Hold: </span>
            <span className="text-slate-300 font-semibold">
              {backtest.benchmark_return_pct >= 0 ? '+' : ''}
              {backtest.benchmark_return_pct.toFixed(1)}%
            </span>
          </div>
          <div>
            <span className="text-slate-500">Sharpe: </span>
            <span className="text-sky-400 font-semibold">{backtest.sharpe_ratio.toFixed(2)}</span>
          </div>
          <div>
            <span className="text-slate-500">Max DD: </span>
            <span className="text-rose-400 font-semibold">{backtest.max_drawdown_pct.toFixed(1)}%</span>
          </div>
          <div>
            <span className="text-slate-500">Win Rate: </span>
            <span className="text-slate-200 font-semibold">{backtest.win_rate_pct.toFixed(1)}%</span>
          </div>
        </div>
      </div>

      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={backtest.equity_curve} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
            <defs>
              <linearGradient id="stratGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#10b981" stopOpacity={0.3} />
                <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis
              dataKey="date"
              tick={{ fill: '#94a3b8', fontSize: 11 }}
              minTickGap={40}
            />
            <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={['auto', 'auto']} />
            <Tooltip
              contentStyle={{
                backgroundColor: '#0f172a',
                borderColor: '#334155',
                borderRadius: '8px',
                fontSize: '12px',
              }}
            />
            <Area
              type="monotone"
              dataKey="strategy_equity"
              stroke="#10b981"
              strokeWidth={2}
              fill="url(#stratGrad)"
              name="Aurelius Strategy"
            />
            <Area
              type="monotone"
              dataKey="benchmark_equity"
              stroke="#64748b"
              strokeWidth={1.5}
              fill="none"
              strokeDasharray="4 4"
              name="Buy & Hold Benchmark"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
