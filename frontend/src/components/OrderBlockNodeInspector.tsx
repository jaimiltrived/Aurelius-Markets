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
