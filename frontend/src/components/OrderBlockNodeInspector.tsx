import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  ArrowDown,
  ArrowUp,
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  Maximize2,
  ShieldCheck,
  Unlock,
  X,
} from 'lucide-react';
import type { OrderBlockBoardRow, OrderBlockChartResponse } from '../types';
import { formatPrice } from '../utils/currency';

interface Props {
  node: OrderBlockBoardRow;
  chart: OrderBlockChartResponse | null;
  chartLoading: boolean;
  onClose: () => void;
  onStepNode: (direction: -1 | 1) => void;
  onOpenFullModal: () => void;
  onOpenDeepAnalysis?: (ticker: string) => void;
}

export const OrderBlockNodeInspector: React.FC<Props> = ({
  node,
  chart,
  chartLoading,
  onClose,
  onStepNode,
  onOpenFullModal,
  onOpenDeepAnalysis,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const isBull = node.strength_score >= 0;
  const ccy = node.currency_symbol;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        onStepNode(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        onStepNode(1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onStepNode]);

  const candles = useMemo(() => {
    if (chart && chart.ticker === node.ticker && chart.candles.length > 0) {
      return chart.candles.slice(-48);
    }
    return null;
  }, [chart, node.ticker]);

  const levelLines = useMemo(() => {
    const items: Array<{ label: string; value: number; color: string; dashed?: boolean }> = [];
    if (node.r2) items.push({ label: 'R2', value: node.r2, color: '#34d399', dashed: true });
    if (node.r1) items.push({ label: 'R1', value: node.r1, color: '#10b981', dashed: true });
    items.push({ label: 'Z', value: node.last_close, color: '#e2e8f0', dashed: false });
    if (node.s1) items.push({ label: 'S1', value: node.s1, color: '#fbbf24', dashed: true });
    if (node.s2) items.push({ label: 'S2', value: node.s2, color: '#f59e0b', dashed: true });
    if (node.s3) items.push({ label: 'S3', value: node.s3, color: '#fb7185', dashed: true });
    return items;
  }, [node]);

  const chartBounds = useMemo(() => {
    const prices: number[] = [];
    if (candles) {
      candles.forEach((c) => {
        prices.push(c.high, c.low, c.ema20);
      });
    } else if (node.sparkline && node.sparkline.length > 0) {
      prices.push(...node.sparkline);
    } else {
      prices.push(node.last_close * 0.96, node.last_close * 1.04);
    }
    levelLines.forEach((lv) => prices.push(lv.value));
    if (node.active_ob_low) prices.push(node.active_ob_low);
    if (node.active_ob_high) prices.push(node.active_ob_high);

    const maxP = Math.max(...prices);
    const minP = Math.min(...prices);
    const pad = Math.max((maxP - minP) * 0.08, node.last_close * 0.005);
    return {
      topP: maxP + pad,
      botP: Math.max(0, minP - pad),
    };
  }, [candles, node, levelLines]);

  const W = 472;
  const H = 212;
  const PAD_L = 10;
  const PAD_R = 56;
  const PAD_T = 14;
  const PAD_B = 22;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;
  const spanP = Math.max(1e-6, chartBounds.topP - chartBounds.botP);
  const priceToY = (p: number) => PAD_T + ((chartBounds.topP - p) / spanP) * plotH;

  const activeCandle =
    candles && hoverIdx !== null && candles[hoverIdx]
      ? candles[hoverIdx]
      : candles
      ? candles[candles.length - 1]
      : null;

  const convPct =
    node.conviction_pct ??
    Math.min(99, Math.max(18, Math.round(32 + Math.abs(node.strength_score) * 7.5)));

  const sparkPts =
    node.sparkline && node.sparkline.length >= 2
      ? node.sparkline
      : [node.last_close * 0.99, node.last_close];
  const spMin = Math.min(...sparkPts);
  const spMax = Math.max(...sparkPts);
  const spSpan = Math.max(1e-6, spMax - spMin);
  const headerSpark = sparkPts
    .map((v, i) => {
      const x = (i / Math.max(1, sparkPts.length - 1)) * 78;
      const y = 20 - ((v - spMin) / spSpan) * 16;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  // Range gauge calculation across S2 -> R2
  const rangeLow = node.s2 ?? node.s1 ?? node.last_close * 0.95;
  const rangeHigh = node.r2 ?? node.r1 ?? node.last_close * 1.05;
  const rangeSpan = Math.max(1e-6, rangeHigh - rangeLow);
  const pricePctInRange = Math.max(4, Math.min(96, ((node.last_close - rangeLow) / rangeSpan) * 100));

  return (
    <div
      className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 backdrop-blur-[3px] p-3"
      onClick={onClose}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className={`w-full max-w-[510px] rounded-2xl border shadow-[0_0_65px_rgba(0,0,0,0.9)] overflow-hidden relative transition ${
          isBull
            ? 'border-emerald-400/60 bg-[#05100d]/95 shadow-emerald-950/70'
            : 'border-rose-400/60 bg-[#12060a]/95 shadow-rose-950/70'
        }`}
      >
        {/* Top Neon Light Streak */}
        <div
          className="h-[2px] w-full"
          style={{
            background: isBull
              ? 'linear-gradient(90deg, transparent, #34d399, #6ee7b7, #34d399, transparent)'
              : 'linear-gradient(90deg, transparent, #f43f5e, #fda4af, #f43f5e, transparent)',
          }}
        />

        {/* Top Header */}
        <div className="flex items-start justify-between gap-2 border-b border-white/10 px-4 py-3 bg-black/35">
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <span
                className={`inline-flex h-5 px-1.5 items-center justify-center rounded text-[10px] font-black tracking-wider ${
                  isBull ? 'bg-emerald-500 text-[#03140c]' : 'bg-rose-500 text-white'
                }`}
              >
                {isBull ? 'BULL' : 'BEAR'}
              </span>
              <span className="font-mono text-sm font-bold text-white truncate">
                {node.ticker.replace('.NS', '').replace('.BO', '')}
              </span>
              <span className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[9px] font-mono text-stone-300">
                {node.exchange}
              </span>
              <span className="truncate text-[10px] text-stone-400">{node.sector}</span>
              {node.inside_ob && (
                <span className="rounded border border-amber-400/50 bg-amber-500/15 px-1.5 py-0.5 text-[8.5px] font-mono font-bold text-amber-200">
                  INSIDE OB
                </span>
              )}
            </div>

            <div className="mt-1 flex items-baseline gap-2.5 font-mono">
              <span className="text-base font-bold text-white">
                {formatPrice(node.last_close, node.ticker, ccy)}
              </span>
              <span
                className={`text-xs font-semibold ${
                  node.change_1d_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {node.change_1d_pct >= 0 ? '+' : ''}
                {node.change_1d_pct.toFixed(2)}%
              </span>
              <span className="truncate text-[10px] font-sans text-stone-400">{node.name}</span>
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <svg viewBox="0 0 78 22" className="w-[74px] h-[22px] hidden sm:block">
              <polyline
                fill="none"
                stroke={isBull ? '#34d399' : '#fb7185'}
                strokeWidth="1.6"
                points={headerSpark}
              />
            </svg>
            <button
              type="button"
              onClick={() => onStepNode(-1)}
              title="Previous node (Left Arrow)"
              className="rounded border border-white/10 bg-white/5 p-1 text-stone-300 hover:bg-white/15 hover:text-white"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onStepNode(1)}
              title="Next node (Right Arrow)"
              className="rounded border border-white/10 bg-white/5 p-1 text-stone-300 hover:bg-white/15 hover:text-white"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onClose}
              title="Close inspector (Esc)"
              className="rounded border border-white/10 bg-white/5 p-1 text-stone-300 hover:bg-rose-500/20 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Dense 2-Column Telemetry Matrix */}
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 px-4 py-2.5 text-[10px] font-mono border-b border-white/10 bg-black/20">
          <div className="flex items-center justify-between">
            <span className="text-stone-400">RANK</span>
            <span className="text-white font-semibold inline-flex items-center gap-1">
              #{node.rank}
              {node.rank_delta > 0 ? (
                <span className="text-emerald-400 inline-flex items-center text-[9px]">
                  <ArrowUp className="h-2.5 w-2.5" />
                  {node.rank_delta}
                </span>
              ) : node.rank_delta < 0 ? (
                <span className="text-rose-400 inline-flex items-center text-[9px]">
                  <ArrowDown className="h-2.5 w-2.5" />
                  {Math.abs(node.rank_delta)}
                </span>
              ) : null}
            </span>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-stone-400">CONV</span>
            <span className={isBull ? 'text-emerald-300 font-bold' : 'text-rose-300 font-bold'}>
              {convPct}%
            </span>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-stone-400">VOL SPIKE</span>
            <span className="text-stone-200">{node.volume_spike_ratio.toFixed(2)}x</span>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-stone-400">&Delta; 1D</span>
            <span className={node.change_1d_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
              {node.change_1d_pct >= 0 ? '+' : ''}
              {node.change_1d_pct.toFixed(2)}%
            </span>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-stone-400">VWAP / EMA20</span>
            <span className="text-sky-300">
              {node.vwap_20 ? `${ccy}${node.vwap_20.toFixed(0)}` : '—'} /{' '}
              {node.ema20 ? `${ccy}${node.ema20.toFixed(0)}` : '—'}
            </span>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-stone-400">OB ZONE</span>
            <span className={isBull ? 'text-emerald-300' : 'text-rose-300'}>
              {node.active_ob_low && node.active_ob_high
                ? `${ccy}${node.active_ob_low.toFixed(0)}–${node.active_ob_high.toFixed(0)}`
                : 'None Active'}
            </span>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-stone-400">Z / S1</span>
            <span className="text-amber-300">
              {node.s1 ? formatPrice(node.s1, node.ticker, ccy) : '—'}
            </span>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-stone-400">R1 / R2</span>
            <span className="text-emerald-300">
              {node.r1 ? `${ccy}${node.r1.toFixed(0)}` : '—'} /{' '}
              {node.r2 ? `${ccy}${node.r2.toFixed(0)}` : '—'}
            </span>
          </div>

          <div className="flex items-center justify-between">
            <span className="text-stone-400">R:R · DISP</span>
            <span className="text-white font-semibold">
              {node.risk_reward ? `${node.risk_reward}R` : '—'}
              {node.displacement_atr ? ` · ${node.displacement_atr}x ATR` : ''}
            </span>
          </div>

          <div className="flex items-center justify-between gap-2">
            <span className="text-stone-400 shrink-0">RULE</span>
            <span
              className={`truncate font-bold ${
                isBull ? 'text-emerald-400' : 'text-rose-400'
              }`}
              title={node.rule_label || node.buildup_tag}
            >
              {node.buildup_tag || (isBull ? 'LONG BUILD-UP' : 'SHORT BUILD-UP')}
            </span>
          </div>
        </div>

        {/* Interactive Candlestick + EMA20 + S3/S2/S1/Z/R1/R2 Chart */}
        <div className="px-3 pt-2.5 pb-2 relative">
          <div className="flex items-center justify-between text-[9px] font-mono text-stone-400 mb-1 px-1">
            <span>
              {activeCandle
                ? `${activeCandle.date} · O ${activeCandle.open} H ${activeCandle.high} L ${activeCandle.low} C ${activeCandle.close}`
                : `28-Session Price & Pivot Map (${node.as_of_date})`}
            </span>
            {chartLoading ? (
              <span className="inline-flex items-center gap-1 text-emerald-400">
                <Activity className="h-2.5 w-2.5 animate-pulse" /> Syncing candles...
              </span>
            ) : (
              <span className="text-amber-300/90">EMA-20 overlay</span>
            )}
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto rounded-lg border border-white/10 bg-[#03060a] select-none"
            onMouseLeave={() => setHoverIdx(null)}
          >
            {/* Active Order Block Zone Shaded Box */}
            {node.active_ob_low !== null && node.active_ob_high !== null && (
              <rect
                x={PAD_L}
                y={Math.min(priceToY(node.active_ob_high), priceToY(node.active_ob_low))}
                width={plotW}
                height={Math.max(
                  4,
                  Math.abs(priceToY(node.active_ob_low) - priceToY(node.active_ob_high))
                )}
                fill={isBull ? '#10b981' : '#f43f5e'}
                fillOpacity="0.18"
                stroke={isBull ? '#10b981' : '#f43f5e'}
                strokeOpacity="0.5"
                strokeWidth="0.8"
              />
            )}

            {/* Pivot & Resistance/Support Lines */}
            {levelLines.map((lv) => {
              const y = priceToY(lv.value);
              if (y < PAD_T - 4 || y > H - PAD_B + 4) return null;
              return (
                <g key={lv.label}>
                  <line
                    x1={PAD_L}
                    x2={W - PAD_R}
                    y1={y}
                    y2={y}
                    stroke={lv.color}
                    strokeOpacity={lv.label === 'Z' ? 0.55 : 0.38}
                    strokeWidth={lv.label === 'Z' ? 1 : 0.8}
                    strokeDasharray={lv.dashed ? '3 3' : undefined}
                  />
                  <text
                    x={W - PAD_R + 4}
                    y={y + 3}
                    fill={lv.color}
                    fontSize="8.5"
                    fontFamily="monospace"
                    fontWeight="bold"
                  >
                    {lv.label} {lv.value.toFixed(0)}
                  </text>
                </g>
              );
            })}

            {/* EMA20 Curve when candles loaded */}
            {candles && (
              <polyline
                fill="none"
                stroke="#f59e0b"
                strokeWidth="1.2"
                strokeOpacity="0.8"
                points={candles
                  .map((c, idx) => {
                    const step = plotW / Math.max(1, candles.length);
                    const cx = PAD_L + idx * step + step * 0.5;
                    const cy = priceToY(c.ema20);
                    return `${cx.toFixed(1)},${cy.toFixed(1)}`;
                  })
                  .join(' ')}
              />
            )}

            {/* Candlesticks when loaded, else instant Sparkline */}
            {candles ? (
              candles.map((c, idx) => {
                const step = plotW / Math.max(1, candles.length);
                const cx = PAD_L + idx * step + step * 0.5;
                const bodyW = Math.max(2.5, Math.min(7, step * 0.62));
                const yH = priceToY(c.high);
                const yL = priceToY(c.low);
                const yO = priceToY(c.open);
                const yC = priceToY(c.close);
                const up = c.close >= c.open;
                const col = up ? '#10b981' : '#f43f5e';
                return (
                  <g
                    key={c.date}
                    className="cursor-crosshair"
                    onMouseEnter={() => setHoverIdx(idx)}
                  >
                    <line x1={cx} x2={cx} y1={yH} y2={yL} stroke={col} strokeWidth="1" />
                    <rect
                      x={cx - bodyW / 2}
                      y={Math.min(yO, yC)}
                      width={bodyW}
                      height={Math.max(1.5, Math.abs(yC - yO))}
                      fill={col}
                      rx="0.5"
                    />
                    {hoverIdx === idx && (
                      <line
                        x1={cx}
                        x2={cx}
                        y1={PAD_T}
                        y2={H - PAD_B}
                        stroke="#94a3b8"
                        strokeDasharray="2 2"
                        strokeOpacity="0.45"
                      />
                    )}
                  </g>
                );
              })
            ) : (
              <polyline
                fill="none"
                stroke={isBull ? '#34d399' : '#fb7185'}
                strokeWidth="1.8"
                points={sparkPts
                  .map((v, i) => {
                    const x = PAD_L + (i / Math.max(1, sparkPts.length - 1)) * plotW;
                    const y = priceToY(v);
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(' ')}
              />
            )}
          </svg>

          {/* Price-in-Zone Range Track (S2 -> S1 -> Spot -> R1 -> R2) */}
          <div className="mt-2 px-1">
            <div className="flex items-center justify-between text-[8.5px] font-mono text-stone-400 mb-1">
              <span>S2 {ccy}{rangeLow.toFixed(0)}</span>
              <span className="text-stone-300">
                SPOT {formatPrice(node.last_close, node.ticker, ccy)}
                {node.invalidation_price ? ` · INV ${ccy}${node.invalidation_price.toFixed(0)}` : ''}
              </span>
              <span>R2 {ccy}{rangeHigh.toFixed(0)}</span>
            </div>
            <div className="relative h-1.5 w-full rounded-full bg-white/10 overflow-visible">
              <div
                className="h-full rounded-full"
                style={{
                  width: `${pricePctInRange}%`,
                  background: isBull
                    ? 'linear-gradient(90deg, #f59e0b, #10b981, #34d399)'
                    : 'linear-gradient(90deg, #fb7185, #f43f5e, #f59e0b)',
                }}
              />
              <span
                style={{ left: `${pricePctInRange}%` }}
                className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 h-2.5 w-2.5 rounded-full border border-white ${
                  isBull
                    ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                    : 'bg-rose-400 shadow-[0_0_8px_#fb7185]'
                }`}
              />
            </div>
          </div>
        </div>

        {/* Footer Actions: Explicitly Unlocked & Full Access */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 bg-black/40 px-4 py-2.5 text-[11px]">
          <span className="inline-flex items-center gap-1.5 font-mono text-[10px] text-emerald-300">
            <Unlock className="h-3 w-3" /> Node Unlocked · Use &larr;/&rarr; to step nodes
            {node.ml_up_prob_pct !== undefined && (
              <span className="ml-1 inline-flex items-center gap-0.5 rounded bg-sky-500/15 border border-sky-400/30 px-1.5 py-0.5 text-[9px] text-sky-300">
                <ShieldCheck className="h-2.5 w-2.5" /> ML {node.ml_up_prob_pct}%
              </span>
            )}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onOpenFullModal}
              className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/5 px-2.5 py-1 text-[10px] font-semibold text-stone-200 hover:bg-white/15 transition"
            >
              <Maximize2 className="h-3 w-3" /> Full SMC Chart
            </button>
            {onOpenDeepAnalysis && (
              <button
                type="button"
                onClick={() => onOpenDeepAnalysis(node.ticker)}
                className="inline-flex items-center gap-1 rounded-md border border-amber-400/40 bg-amber-500/15 px-2.5 py-1 text-[10px] font-semibold text-amber-200 hover:bg-amber-500/25 transition"
              >
                Deep AI Forecast <ArrowUpRight className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
