import React from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { TelemetryResponse } from '../types';

interface Props {
  telemetry: TelemetryResponse;
}

export const CalibrationAndDrift: React.FC<Props> = ({ telemetry }) => {
  const driftBadge =
    telemetry.drift_status === 'HEALTHY'
      ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-400'
      : telemetry.drift_status === 'WARNING'
        ? 'border-amber-500/30 bg-amber-500/15 text-amber-400'
        : 'border-rose-500/30 bg-rose-500/15 text-rose-400';

  const calData = telemetry.calibration_curve
    .map((b) => ({
      predicted: Number((b.mean_predicted_prob * 100).toFixed(1)),
      empirical: Number((b.empirical_frequency * 100).toFixed(1)),
      ideal: Number((b.mean_predicted_prob * 100).toFixed(1)),
      count: b.count,
    }))
    .sort((a, b) => a.predicted - b.predicted);

  const allVals = calData.flatMap((d) => [d.predicted, d.empirical]);
  const axisMin = allVals.length
    ? Math.max(0, Math.floor((Math.min(...allVals) - 6) / 5) * 5)
    : 0;
  const axisMax = allVals.length
    ? Math.min(100, Math.ceil((Math.max(...allVals) + 6) / 5) * 5)
    : 100;

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {/* Calibration Reliability Curve */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="text-sm font-semibold text-white">
              Probability Calibration (Reliability Curve)
            </h3>
            <p className="text-xs text-slate-400">
              Equal-frequency quantile predicted probability vs. empirical hit rate
            </p>
          </div>
          <span className="font-mono text-xs text-slate-300">
            Brier: <strong className="text-emerald-400">{telemetry.brier_score.toFixed(4)}</strong>
          </span>
        </div>

        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={calData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis
                dataKey="predicted"
                type="number"
                domain={[axisMin, axisMax]}
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                tickFormatter={(v) => `${Number(v).toFixed(0)}%`}
              />
              <YAxis
                domain={[axisMin, axisMax]}
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                tickFormatter={(v) => `${Number(v).toFixed(0)}%`}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
                formatter={(val, name) => [`${val}%`, name]}
                labelFormatter={(label) => `Predicted Bin Mean: ${label}%`}
              />
              <Line
                type="linear"
                dataKey="ideal"
                stroke="#64748b"
                strokeDasharray="4 4"
                dot={false}
                name="Perfect Calibration"
              />
              <Line
                type="linear"
                dataKey="empirical"
                stroke="#10b981"
                strokeWidth={2.5}
                dot={{ r: 4, fill: '#10b981', strokeWidth: 1, stroke: '#022c22' }}
                activeDot={{ r: 6 }}
                name="Empirical Hit Rate"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Model Drift & Rolling Brier Telemetry */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="text-sm font-semibold text-white">
              Model Monitoring & Drift Telemetry
            </h3>
            <p className="text-xs text-slate-400">
              Rolling 30-day Brier Score &amp; Population Stability Index (PSI)
            </p>
          </div>
          <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${driftBadge}`}>
            {telemetry.drift_status} (PSI {telemetry.psi_score.toFixed(3)})
          </span>
        </div>

        <div className="mb-3 grid grid-cols-4 gap-2 text-xs">
          <div className="rounded-lg bg-slate-950/60 p-2.5 border border-slate-800">
            <span className="text-slate-500">ROC AUC</span>
            <p className="font-mono font-semibold text-slate-200">{telemetry.roc_auc.toFixed(3)}</p>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2.5 border border-slate-800">
            <span className="text-slate-500">ECE / MCE</span>
            <p className="font-mono font-semibold text-slate-200">
              {(telemetry.ece_score ?? 0).toFixed(3)} / {(telemetry.mce_score ?? 0).toFixed(3)}
            </p>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2.5 border border-slate-800">
            <span className="text-slate-500">Log Loss</span>
            <p className="font-mono font-semibold text-slate-200">{telemetry.log_loss.toFixed(4)}</p>
          </div>
          <div className="rounded-lg bg-slate-950/60 p-2.5 border border-slate-800">
            <span className="text-slate-500">OOF Accuracy</span>
            <p className="font-mono font-semibold text-slate-200">
              {(telemetry.accuracy * 100).toFixed(1)}%
            </p>
          </div>
        </div>

        {telemetry.baseline_benchmarks && Object.keys(telemetry.baseline_benchmarks).length > 0 && (
          <div className="mb-3 flex flex-wrap gap-2 text-[11px] font-mono">
            {Object.entries(telemetry.baseline_benchmarks).map(([name, m]) => (
              <span key={name} className="rounded border border-slate-800 bg-slate-950/50 px-2 py-1 text-slate-400">
                {name.replace('_', ' ')}: Brier <strong className="text-slate-200">{m.brier_score?.toFixed(4)}</strong> (AUC {m.roc_auc?.toFixed(2)})
              </span>
            ))}
          </div>
        )}

        <div className="h-40 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={telemetry.rolling_brier} margin={{ top: 5, right: 15, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="date" hide />
              <YAxis domain={[0.15, 0.35]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <ReferenceLine y={0.25} stroke="#f59e0b" strokeDasharray="3 3" />
              <Line
                type="monotone"
                dataKey="brier"
                stroke="#38bdf8"
                strokeWidth={2}
                dot={false}
                name="30d Brier Score"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
