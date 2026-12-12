import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ShapDriver } from '../types';

interface Props {
  drivers: ShapDriver[];
  baseValue: number;
}

export const ShapWaterfall: React.FC<Props> = ({ drivers, baseValue }) => {
  const chartData = [...drivers].reverse().map((d) => ({
    ...d,
    shapLogOdds: Number(d.shap_value.toFixed(3)),
  }));

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-white">
            Explainable AI — Local TreeSHAP Attribution
          </h3>
          <p className="text-xs text-slate-400">
            Marginal log-odds contribution of each indicator to today&apos;s forecast (Base:{' '}
            <span className="font-mono text-slate-300">{baseValue.toFixed(3)}</span>)
          </p>
        </div>
        <div className="flex items-center gap-3 text-[11px]">
          <span className="flex items-center gap-1 text-emerald-400">
            <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500" /> Bullish Driver
          </span>
          <span className="flex items-center gap-1 text-rose-400">
            <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" /> Bearish Driver
          </span>
        </div>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} layout="vertical" margin={{ top: 5, right: 24, left: 10, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
            <XAxis
              type="number"
              tick={{ fill: '#94a3b8', fontSize: 11 }}
              axisLine={{ stroke: '#334155' }}
              tickFormatter={(v) => `${v > 0 ? '+' : ''}${v}`}
            />
            <YAxis
              type="category"
              dataKey="label"
              width={175}
              tick={{ fill: '#cbd5e1', fontSize: 11 }}
              axisLine={{ stroke: '#334155' }}
            />
            <Tooltip
              cursor={{ fill: 'rgba(148, 163, 184, 0.08)' }}
              contentStyle={{
                backgroundColor: '#0f172a',
                borderColor: '#334155',
                borderRadius: '8px',
                fontSize: '12px',
              }}
              formatter={(value: number, _name: string, props: { payload?: ShapDriver }) => {
                const val = props.payload?.value ?? 0;
                return [`${value > 0 ? '+' : ''}${value.toFixed(3)} log-odds (raw=${val})`, 'SHAP Impact'];
              }}
            />
            <ReferenceLine x={0} stroke="#64748b" />
            <Bar dataKey="shapLogOdds" radius={[3, 3, 3, 3]}>
              {chartData.map((entry, idx) => (
                <Cell
                  key={`cell-${idx}`}
                  fill={entry.shap_value >= 0 ? '#10b981' : '#f43f5e'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
