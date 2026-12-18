import React, { useMemo, useState } from 'react';
import { Activity, ArrowUpRight, ShieldAlert, TrendingDown, TrendingUp, X } from 'lucide-react';
import type { OrderBlockChartResponse, PredictionResponse } from '../types';
import { formatPrice } from '../utils/currency';

interface Props {
  chart: OrderBlockChartResponse | null;
  loading: boolean;
  prediction?: PredictionResponse | null;
  onClose: () => void;
  onOpenDeepAnalysis: (ticker: string) => void;
}

export const OrderBlockChartModal: React.FC<Props> = ({
  chart,
  loading,
  prediction,
  onClose,
  onOpenDeepAnalysis,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [showMitigated, setShowMitigated] = useState(false);

  const visibleData = useMemo(() => {
    if (!chart || !chart.candles.length) return null;
    const candles = chart.candles.slice(-65);
    const dateSet = new Map<string, number>();
    candles.forEach((c, idx) => dateSet.set(c.date, idx));

    const maxHi = Math.max(
      ...candles.map((c) => c.high),
      chart.bsl_level ?? -Infinity
    );
    const minLo = Math.min(
      ...candles.map((c) => c.low),
      chart.ssl_level ?? Infinity
    );
    const pad = Math.max((maxHi - minLo) * 0.08, 1e-4);
    const topP = maxHi + pad;
    const botP = Math.max(0, minLo - pad);
    const maxVol = Math.max(...candles.map((c) => c.volume), 1);

    const zones = chart.order_blocks.filter((z) => showMitigated || !z.mitigated);
    return { candles, dateSet, topP, botP, maxVol, zones };
  }, [chart, showMitigated]);

  const W = 880;
  const H = 340;
  const PAD_L = 16;
  const PAD_R = 72;
  const PAD_T = 18;
  const PAD_B = 56;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const activeCandle =
    visibleData && hoverIdx !== null && visibleData.candles[hoverIdx]
      ? visibleData.candles[hoverIdx]
      : visibleData?.candles[visibleData.candles.length - 1] ?? null;

  const predMatch =
    prediction && chart && prediction.ticker === chart.ticker ? prediction : null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-3 sm:p-6"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl rounded-2xl border border-[#252a36] bg-[#0b0d13] shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Popup Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1d222e] bg-[#0e1118] px-5 py-3.5">
          <div className="flex items-center gap-3">
            <div>
              <div className="flex items-center gap-2">
                <span className="font-mono text-base font-bold text-white">
                  {chart?.ticker || 'Loading...'}
                </span>
                {chart && (
                  <span className="rounded bg-[#1a202c] px-2 py-0.5 text-[10px] font-mono text-stone-300">
                    {chart.exchange} &middot; {chart.currency_symbol}
                  </span>
                )}
                {chart && (
                  <span
                    className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                      chart.ob_bias.includes('BULLISH')
                        ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                        : chart.ob_bias.includes('BEARISH')
                        ? 'bg-rose-500/15 text-rose-300 border border-rose-500/30'
                        : 'bg-stone-700/40 text-stone-300'
                    }`}
                  >
                    {chart.ob_bias.replace(/_/g, ' ')}
                  </span>
                )}
              </div>
              {activeCandle && chart && (
                <div className="mt-1 flex flex-wrap items-center gap-3 text-[11px] font-mono text-stone-400">
                  <span>{activeCandle.date}</span>
                  <span>
                    O <strong className="text-stone-200">{formatPrice(activeCandle.open, chart.ticker, chart.currency_symbol)}</strong>
                  </span>
                  <span>
                    H <strong className="text-emerald-300">{formatPrice(activeCandle.high, chart.ticker, chart.currency_symbol)}</strong>
                  </span>
                  <span>
                    L <strong className="text-rose-300">{formatPrice(activeCandle.low, chart.ticker, chart.currency_symbol)}</strong>
                  </span>
                  <span>
                    C <strong className="text-white">{formatPrice(activeCandle.close, chart.ticker, chart.currency_symbol)}</strong>
                  </span>
                  <span className="text-amber-300">
                    EMA20 {formatPrice(activeCandle.ema20, chart.ticker, chart.currency_symbol)}
                  </span>
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <label className="inline-flex items-center gap-1.5 rounded border border-[#252a36] bg-[#131722] px-2.5 py-1 text-[11px] text-stone-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showMitigated}
                onChange={(e) => setShowMitigated(e.target.checked)}
                className="accent-amber-400"
              />
              Past Mitigated Zones
            </label>
            {chart && (
              <button
                type="button"
                onClick={() => onOpenDeepAnalysis(chart.ticker)}
                className="inline-flex items-center gap-1 rounded bg-amber-500/15 border border-amber-500/40 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-500/25 transition"
              >
                Full ML Breakdown <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-[#252a36] p-1.5 text-stone-400 hover:bg-stone-800 hover:text-white transition"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Chart Area + Metrics Split */}
        <div className="grid grid-cols-1 lg:grid-cols-4">
          <div className="lg:col-span-3 p-4 border-b lg:border-b-0 lg:border-r border-[#1d222e]">
            {loading || !visibleData || !chart ? (
              <div className="flex h-[340px] items-center justify-center text-xs text-stone-400">
                <Activity className="h-5 w-5 animate-pulse text-emerald-400 mr-2" />
                Loading Order Block chart &amp; institutional zones...
              </div>
            ) : (
              <svg
                viewBox={`0 0 ${W} ${H}`}
                className="w-full h-auto select-none"
                onMouseLeave={() => setHoverIdx(null)}
              >
                {/* Horizontal Price Grid */}
                {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                  const y = PAD_T + frac * plotH;
                  const price = visibleData.topP - frac * (visibleData.topP - visibleData.botP);
                  return (
                    <g key={frac}>
                      <line
                        x1={PAD_L}
                        x2={W - PAD_R}
                        y1={y}
                        y2={y}
                        stroke="#1a1f2b"
                        strokeDasharray="3 3"
                      />
                      <text
                        x={W - PAD_R + 6}
                        y={y + 4}
                        fill="#788296"
                        fontSize="10"
                        fontFamily="monospace"
                      >
                        {chart.currency_symbol}
                        {price.toFixed(2)}
                      </text>
                    </g>
                  );
                })}

                {/* Liquidity BSL / SSL Lines */}
                {chart.bsl_level !== null && (
                  <g>
                    {(() => {
                      const y =
                        PAD_T +
                        ((visibleData.topP - chart.bsl_level) /
                          Math.max(1e-6, visibleData.topP - visibleData.botP)) *
                          plotH;
                      return (
                        <>
                          <line
                            x1={PAD_L}
                            x2={W - PAD_R}
                            y1={y}
                            y2={y}
                            stroke="#10b981"
                            strokeOpacity="0.45"
                            strokeDasharray="5 4"
                          />
                          <text x={PAD_L + 4} y={Math.max(PAD_T + 10, y - 4)} fill="#34d399" fontSize="9" fontFamily="monospace">
                            BSL Liquidity {formatPrice(chart.bsl_level, chart.ticker, chart.currency_symbol)}
                          </text>
                        </>
                      );
                    })()}
                  </g>
                )}

                {chart.ssl_level !== null && (
                  <g>
                    {(() => {
                      const y =
                        PAD_T +
                        ((visibleData.topP - chart.ssl_level) /
                          Math.max(1e-6, visibleData.topP - visibleData.botP)) *
                          plotH;
                      return (
                        <>
                          <line
                            x1={PAD_L}
                            x2={W - PAD_R}
                            y1={y}
                            y2={y}
                            stroke="#f43f5e"
                            strokeOpacity="0.45"
                            strokeDasharray="5 4"
                          />
                          <text x={PAD_L + 4} y={Math.min(H - PAD_B - 4, y + 11)} fill="#fb7185" fontSize="9" fontFamily="monospace">
                            SSL Liquidity {formatPrice(chart.ssl_level, chart.ticker, chart.currency_symbol)}
                          </text>
                        </>
                      );
                    })()}
                  </g>
                )}

                {/* Order Block Zone Rectangles */}
                {visibleData.zones.map((z) => {
                  const startIdx = visibleData.dateSet.get(z.start_date) ?? 0;
                  const step = plotW / Math.max(1, visibleData.candles.length);
                  const x1 = PAD_L + startIdx * step;
                  const x2 = W - PAD_R;
                  const span = Math.max(1e-6, visibleData.topP - visibleData.botP);
                  const yTop = PAD_T + ((visibleData.topP - z.zone_high) / span) * plotH;
                  const yBot = PAD_T + ((visibleData.topP - z.zone_low) / span) * plotH;
                  const boxH = Math.max(6, yBot - yTop);
                  const isBull = z.type === 'BULLISH_OB';
                  return (
                    <g key={z.id}>
                      <rect
                        x={x1}
                        y={yTop}
                        width={Math.max(12, x2 - x1)}
                        height={boxH}
                        fill={isBull ? '#10b981' : '#f43f5e'}
                        fillOpacity={z.mitigated ? 0.08 : 0.19}
                        stroke={isBull ? '#10b981' : '#f43f5e'}
                        strokeOpacity={z.mitigated ? 0.3 : 0.7}
                        strokeWidth={1}
                        strokeDasharray={z.mitigated ? '3 3' : undefined}
                      />
                      <text
                        x={x1 + 5}
                        y={yTop + 10}
                        fill={isBull ? '#6ee7b7' : '#fda4af'}
                        fontSize="9"
                        fontFamily="monospace"
                      >
                        {isBull ? 'DEMAND OB' : 'SUPPLY OB'} ({z.displacement_atr}x ATR){z.mitigated ? ' [MIT]' : ''}
                      </text>
                    </g>
                  );
                })}

                {/* EMA-20 Curve */}
                <polyline
                  fill="none"
                  stroke="#f59e0b"
                  strokeWidth="1.4"
                  strokeOpacity="0.85"
                  points={visibleData.candles
                    .map((c, idx) => {
                      const step = plotW / Math.max(1, visibleData.candles.length);
                      const cx = PAD_L + idx * step + step * 0.5;
                      const cy =
                        PAD_T +
                        ((visibleData.topP - c.ema20) /
                          Math.max(1e-6, visibleData.topP - visibleData.botP)) *
                          plotH;
                      return `${cx},${cy}`;
                    })
                    .join(' ')}
                />

                {/* Candlesticks & Volume Bars */}
                {visibleData.candles.map((c, idx) => {
                  const step = plotW / Math.max(1, visibleData.candles.length);
                  const cx = PAD_L + idx * step + step * 0.5;
                  const bodyW = Math.max(3, Math.min(9, step * 0.65));
                  const span = Math.max(1e-6, visibleData.topP - visibleData.botP);
                  const yH = PAD_T + ((visibleData.topP - c.high) / span) * plotH;
                  const yL = PAD_T + ((visibleData.topP - c.low) / span) * plotH;
                  const yO = PAD_T + ((visibleData.topP - c.open) / span) * plotH;
                  const yC = PAD_T + ((visibleData.topP - c.close) / span) * plotH;
                  const isUp = c.close >= c.open;
                  const col = isUp ? '#10b981' : '#f43f5e';
                  const volH = (c.volume / visibleData.maxVol) * 34;

                  return (
                    <g
                      key={c.date}
                      onMouseEnter={() => setHoverIdx(idx)}
                      className="cursor-crosshair"
                    >
                      <line x1={cx} x2={cx} y1={yH} y2={yL} stroke={col} strokeWidth="1.2" />
                      <rect
                        x={cx - bodyW / 2}
                        y={Math.min(yO, yC)}
                        width={bodyW}
                        height={Math.max(1.5, Math.abs(yC - yO))}
                        fill={col}
                        rx="0.5"
                      />
                      <rect
                        x={cx - bodyW / 2}
                        y={H - 18 - volH}
                        width={bodyW}
                        height={volH}
                        fill={col}
                        fillOpacity="0.32"
                      />
                      {hoverIdx === idx && (
                        <line
                          x1={cx}
                          x2={cx}
                          y1={PAD_T}
                          y2={H - 18}
                          stroke="#94a3b8"
                          strokeDasharray="2 2"
                          strokeOpacity="0.5"
                        />
                      )}
                    </g>
                  );
                })}
              </svg>
            )}
          </div>

          {/* Right Setup & ML Telemetry Sidebar */}
          <div className="p-4 bg-[#0d1017] space-y-3 text-xs">
            <h4 className="font-semibold uppercase tracking-wider text-[10px] text-stone-400">
              Setup Geometry &amp; Risk Desk
            </h4>

            {chart?.active_bullish_ob && (
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 space-y-1.5">
                <div className="flex items-center justify-between text-emerald-300 font-semibold">
                  <span className="inline-flex items-center gap-1">
                    <TrendingUp className="h-3.5 w-3.5" /> Bullish Demand OB
                  </span>
                  <span className="font-mono">{chart.active_bullish_ob.risk_reward}R</span>
                </div>
                <div className="font-mono text-[11px] text-stone-200">
                  Zone: {formatPrice(chart.active_bullish_ob.zone_low, chart.ticker, chart.currency_symbol)} –{' '}
                  {formatPrice(chart.active_bullish_ob.zone_high, chart.ticker, chart.currency_symbol)}
                </div>
                <div className="flex justify-between text-[10px] font-mono text-stone-400">
                  <span>Invalidation: {formatPrice(chart.active_bullish_ob.invalidation_price, chart.ticker, chart.currency_symbol)}</span>
                  <span>{chart.active_bullish_ob.displacement_atr}x ATR</span>
                </div>
              </div>
            )}

            {chart?.active_bearish_ob && (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 space-y-1.5">
                <div className="flex items-center justify-between text-rose-300 font-semibold">
                  <span className="inline-flex items-center gap-1">
                    <TrendingDown className="h-3.5 w-3.5" /> Bearish Supply OB
                  </span>
                  <span className="font-mono">{chart.active_bearish_ob.risk_reward}R</span>
                </div>
                <div className="font-mono text-[11px] text-stone-200">
                  Zone: {formatPrice(chart.active_bearish_ob.zone_low, chart.ticker, chart.currency_symbol)} –{' '}
                  {formatPrice(chart.active_bearish_ob.zone_high, chart.ticker, chart.currency_symbol)}
                </div>
                <div className="flex justify-between text-[10px] font-mono text-stone-400">
                  <span>Invalidation: {formatPrice(chart.active_bearish_ob.invalidation_price, chart.ticker, chart.currency_symbol)}</span>
                  <span>{chart.active_bearish_ob.displacement_atr}x ATR</span>
                </div>
              </div>
            )}

            {predMatch && (
              <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-3 space-y-1.5">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                  Aurelius AI Ensemble Overlay
                </span>
                <div className="flex items-center justify-between">
                  <span className="text-stone-300">Calibrated Up Prob</span>
                  <span className="font-mono font-bold text-white">
                    {(predMatch.calibrated_probability * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-stone-400">Signal</span>
                  <span className="font-mono text-amber-200">{predMatch.signal_label}</span>
                </div>
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-stone-400">HMM Regime</span>
                  <span className="text-stone-200">{predMatch.regime.label}</span>
                </div>
              </div>
            )}

            {!chart?.active_bullish_ob && !chart?.active_bearish_ob && !loading && (
              <div className="rounded-lg border border-[#232834] bg-[#131722] p-3 text-[11px] text-stone-400 flex items-start gap-2">
                <ShieldAlert className="h-4 w-4 text-stone-500 shrink-0 mt-0.5" />
                No high-displacement unmitigated Order Block detected inside the recent window.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
