import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Activity, ArrowDown, ArrowUp, Eye, RefreshCw, Search, X } from 'lucide-react';
import { api } from '../services/api';
import type {
  OrderBlockBoardRow,
  OrderBlockChartResponse,
  OrderBlockTerminalResponse,
  PredictionResponse,
} from '../types';
import { formatPrice } from '../utils/currency';
import { OrderBlockChartModal } from './OrderBlockChartModal';
import { OrderBlockNodeInspector } from './OrderBlockNodeInspector';

interface Props {
  activeTicker: string;
  prediction?: PredictionResponse | null;
  onSelectTicker: (ticker: string) => void;
  onOpenDeepAnalysis?: (ticker: string) => void;
}

type SignalFilterMode = 'ALL' | 'INSIDE_OB' | 'HIGH_RR';

interface FlowPathSegment {
  id: string;
  d: string;
  ticker: string;
  sector: string;
  isBull: boolean;
  stage: 'sector-to-gate' | 'gate-bridge' | 'gate-to-tile' | 'tile-to-featured';
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface AmbientStrand {
  id: string;
  d: string;
  color: string;
  opacity: number;
  width: number;
  dotX?: number;
  dotY?: number;
}

interface RasterLine {
  id: string;
  x1: number;
  x2: number;
  y: number;
  color: string;
  opacity: number;
  width?: number;
  dash?: string;
  squareNode?: boolean;
  glowBlue?: boolean;
}

interface GateGeometry {
  originX: number;
  originY: number;
  spineX: number;
  bullGateLeft: number;
  bullGateRight: number;
  bullGateTop: number;
  bullGateBot: number;
  bearGateLeft: number;
  bearGateRight: number;
  bearGateTop: number;
  bearGateBot: number;
  midY: number;
  matrixLeft: number;
  matrixSplitY: number;
  sparkles: Array<{ x: number; y: number; color: string; r: number }>;
}

const MiniSparklineCardChart: React.FC<{
  row: OrderBlockBoardRow;
  isBull: boolean;
}> = ({ row, isBull }) => {
  const pts =
    row.sparkline && row.sparkline.length >= 2
      ? row.sparkline
      : [row.last_close * 0.98, row.last_close];
  const minP = Math.min(...pts, row.active_ob_low ?? Infinity, row.s1 ?? Infinity);
  const maxP = Math.max(...pts, row.active_ob_high ?? -Infinity, row.r1 ?? -Infinity);
  const span = Math.max(1e-6, maxP - minP);
  const w = 160;
  const h = 52;
  const stroke = isBull ? '#34d399' : '#fb7185';
  const fill = isBull ? 'rgba(16,185,129,0.22)' : 'rgba(244,63,94,0.22)';

  const polyPts = pts
    .map((v, i) => {
      const x = (i / Math.max(1, pts.length - 1)) * (w - 18);
      const y = h - 5 - ((v - minP) / span) * (h - 10);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const areaPts = `0,${h} ${polyPts} ${w - 18},${h}`;

  const yObTop =
    row.active_ob_high !== null
      ? h - 5 - ((row.active_ob_high - minP) / span) * (h - 10)
      : null;
  const yObBot =
    row.active_ob_low !== null
      ? h - 5 - ((row.active_ob_low - minP) / span) * (h - 10)
      : null;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-[52px] overflow-visible">
      <line
        x1="0"
        x2={w - 16}
        y1={h * 0.18}
        y2={h * 0.18}
        stroke="#34d399"
        strokeOpacity="0.32"
        strokeDasharray="2 2"
      />
      <text x={w - 13} y={h * 0.18 + 3} fill="#6ee7b7" fontSize="7" fontFamily="monospace">
        R2
      </text>
      <line
        x1="0"
        x2={w - 16}
        y1={h * 0.4}
        y2={h * 0.4}
        stroke="#10b981"
        strokeOpacity="0.28"
        strokeDasharray="2 2"
      />
      <text x={w - 13} y={h * 0.4 + 3} fill="#a7f3d0" fontSize="7" fontFamily="monospace">
        R1
      </text>
      <line
        x1="0"
        x2={w - 16}
        y1={h * 0.8}
        y2={h * 0.8}
        stroke="#f59e0b"
        strokeOpacity="0.35"
        strokeDasharray="2 2"
      />
      <text x={w - 13} y={h * 0.8 + 3} fill="#fbbf24" fontSize="7" fontFamily="monospace">
        S1
      </text>

      {yObTop !== null && yObBot !== null && (
        <rect
          x="0"
          y={Math.min(yObTop, yObBot)}
          width={w - 18}
          height={Math.max(4, Math.abs(yObBot - yObTop))}
          fill={fill}
          stroke={stroke}
          strokeOpacity="0.5"
          strokeWidth="0.6"
        />
      )}
      <polygon points={areaPts} fill={fill} />
      <polyline fill="none" stroke={stroke} strokeWidth="1.5" points={polyPts} />
    </svg>
  );
};

const NeuralRadialGauge: React.FC<{ pct: number; isBull: boolean }> = ({ pct, isBull }) => {
  const r = 9.5;
  const c = 2 * Math.PI * r;
  const dash = (pct / 100) * c;
  return (
    <div className="relative inline-flex h-6 w-6 items-center justify-center">
      <svg viewBox="0 0 24 24" className="h-6 w-6 -rotate-90">
        <circle
          cx="12"
          cy="12"
          r={r}
          fill="none"
          stroke={isBull ? 'rgba(16,185,129,0.22)' : 'rgba(244,63,94,0.22)'}
          strokeWidth="2.4"
        />
        <circle
          cx="12"
          cy="12"
          r={r}
          fill="none"
          stroke={isBull ? '#34d399' : '#fb7185'}
          strokeWidth="2.4"
          strokeDasharray={`${dash.toFixed(1)} ${c.toFixed(1)}`}
          strokeLinecap="round"
        />
      </svg>
      <span
        className={`absolute text-[8px] font-mono font-bold ${
          isBull ? 'text-emerald-200' : 'text-rose-200'
        }`}
      >
        {pct}
      </span>
    </div>
  );
};

export const OrderBlockTerminal: React.FC<Props> = ({
  activeTicker,
  prediction,
  onSelectTicker,
  onOpenDeepAnalysis,
}) => {
  const [exchangeFilter, setExchangeFilter] = useState<'ALL' | 'INDIA' | 'US'>('ALL');
  const [sectorFilter, setSectorFilter] = useState<string | null>(null);
  const [signalMode, setSignalMode] = useState<SignalFilterMode>('ALL');
  const [nodeQuery, setNodeQuery] = useState('');
  const [board, setBoard] = useState<OrderBlockTerminalResponse | null>(null);
  const [loadingBoard, setLoadingBoard] = useState(true);
  const [countdown, setCountdown] = useState(60);

  const [hoveredTicker, setHoveredTicker] = useState<string | null>(null);
  const [hoveredSector, setHoveredSector] = useState<string | null>(null);
  const [inspectedTicker, setInspectedTicker] = useState<string | null>(null);
  const [showFullModal, setShowFullModal] = useState(false);

  const [popupChart, setPopupChart] = useState<OrderBlockChartResponse | null>(null);
  const [popupLoading, setPopupLoading] = useState(false);

  const canvasRef = useRef<HTMLDivElement | null>(null);
  const originRef = useRef<HTMLDivElement | null>(null);
  const bullGateRef = useRef<HTMLDivElement | null>(null);
  const bearGateRef = useRef<HTMLDivElement | null>(null);
  const matrixDividerRef = useRef<HTMLDivElement | null>(null);
  const sectorRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const tileRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const featuredRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const [canvasSize, setCanvasSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [flowPaths, setFlowPaths] = useState<FlowPathSegment[]>([]);
  const [ambientStrands, setAmbientStrands] = useState<AmbientStrand[]>([]);
  const [rasterLines, setRasterLines] = useState<RasterLine[]>([]);
  const [gateGeo, setGateGeo] = useState<GateGeometry | null>(null);

  const fetchBoard = useCallback(
    async (refresh = false) => {
      setLoadingBoard(true);
      try {
        const res = await api.getOrderBlockTerminal(exchangeFilter, sectorFilter, refresh);
        setBoard(res);
        setCountdown(60);
      } catch {
        // keep current board state
      } finally {
        setLoadingBoard(false);
      }
    },
    [exchangeFilter, sectorFilter]
  );

  useEffect(() => {
    fetchBoard(false);
    const scanId = window.setInterval(() => fetchBoard(false), 60000);
    const tickId = window.setInterval(() => {
      setCountdown((c) => (c <= 1 ? 60 : c - 1));
    }, 1000);
    return () => {
      window.clearInterval(scanId);
      window.clearInterval(tickId);
    };
  }, [fetchBoard]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (showFullModal) {
          setShowFullModal(false);
        } else if (inspectedTicker) {
          setInspectedTicker(null);
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showFullModal, inspectedTicker]);

  const inspectNode = useCallback(
    async (sym: string, openModalDirectly = false) => {
      setInspectedTicker(sym);
      setShowFullModal(openModalDirectly);
      setPopupLoading(true);
      onSelectTicker(sym);
      try {
        const c = await api.getOrderBlockChart(sym, 90);
        setPopupChart(c);
      } catch {
        setPopupChart(null);
      } finally {
        setPopupLoading(false);
      }
    },
    [onSelectTicker]
  );

  const mp = board?.market_picture;
  const sectors = board?.sector_flow || [];

  const bullSectors = useMemo(() => sectors.filter((s) => s.avg_change_pct >= 0), [sectors]);
  const bearSectors = useMemo(() => sectors.filter((s) => s.avg_change_pct < 0), [sectors]);

  const sortedImpulsePoints = useMemo(() => {
    const pts = [...(mp?.points || [])];
    return pts.sort((a, b) => a.change_1d_pct - b.change_1d_pct);
  }, [mp?.points]);

  const qNorm = nodeQuery.trim().toUpperCase();
  const matchesFilter = useCallback(
    (r: OrderBlockBoardRow) => {
      if (qNorm) {
        const textMatch =
          r.ticker.toUpperCase().includes(qNorm) ||
          r.name.toUpperCase().includes(qNorm) ||
          r.sector.toUpperCase().includes(qNorm);
        if (!textMatch) return false;
      }
      if (signalMode === 'INSIDE_OB') return Boolean(r.inside_ob);
      if (signalMode === 'HIGH_RR') return (r.risk_reward ?? 0) >= 1.5;
      return true;
    },
    [qNorm, signalMode]
  );

  const bullRows = useMemo(
    () => (board?.bullish_board || []).filter(matchesFilter),
    [board?.bullish_board, matchesFilter]
  );

  const bearRows = useMemo(
    () => (board?.bearish_board || []).filter(matchesFilter),
    [board?.bearish_board, matchesFilter]
  );

  const allVisibleNodes = useMemo(() => [...bullRows, ...bearRows], [bullRows, bearRows]);

  const nodeByTicker = useMemo(() => {
    const map = new Map<string, OrderBlockBoardRow>();
    allVisibleNodes.forEach((r) => map.set(r.ticker, r));
    return map;
  }, [allVisibleNodes]);

  const featuredBull = useMemo(() => bullRows.slice(0, 3), [bullRows]);
  const featuredBear = useMemo(() => bearRows.slice(0, 3), [bearRows]);
  const matrixBullSecondary = useMemo(() => bullRows.slice(3), [bullRows]);
  const matrixBearSecondary = useMemo(() => bearRows.slice(3), [bearRows]);

  const tracedTicker = hoveredTicker || inspectedTicker;
  const tracedNode = tracedTicker ? nodeByTicker.get(tracedTicker) ?? null : null;
  const tracedSector = hoveredSector || tracedNode?.sector || null;
  const hasActiveTrace = Boolean(tracedTicker || hoveredSector);

  const inspectedNode = inspectedTicker ? nodeByTicker.get(inspectedTicker) ?? null : null;

  const handleStepNode = useCallback(
    (direction: -1 | 1) => {
      if (!allVisibleNodes.length) return;
      const curIdx = inspectedTicker
        ? allVisibleNodes.findIndex((r) => r.ticker === inspectedTicker)
        : 0;
      const safeIdx = curIdx < 0 ? 0 : curIdx;
      const nextIdx = (safeIdx + direction + allVisibleNodes.length) % allVisibleNodes.length;
      inspectNode(allVisibleNodes[nextIdx].ticker, false);
    },
    [allVisibleNodes, inspectedTicker, inspectNode]
  );

  const recomputeFlowGeometry = useCallback(() => {
    const root = canvasRef.current;
    if (!root) return;
    const rootRect = root.getBoundingClientRect();
    if (rootRect.width < 10 || rootRect.height < 10) return;

    const rel = (el: HTMLElement | null) => {
      if (!el) return null;
      const r = el.getBoundingClientRect();
      return {
        left: r.left - rootRect.left,
        right: r.right - rootRect.left,
        top: r.top - rootRect.top,
        bottom: r.bottom - rootRect.top,
        cx: r.left - rootRect.left + r.width / 2,
        cy: r.top - rootRect.top + r.height / 2,
        w: r.width,
        h: r.height,
      };
    };

    const bullGate = rel(bullGateRef.current);
    const bearGate = rel(bearGateRef.current);
    const origin = rel(originRef.current);
    const matDiv = rel(matrixDividerRef.current);

    if (!bullGate || !bearGate) {
      setCanvasSize({ w: rootRect.width, h: rootRect.height });
      setFlowPaths([]);
      setAmbientStrands([]);
      setRasterLines([]);
      setGateGeo(null);
      return;
    }

    const originX = origin ? origin.cx : Math.max(24, bullGate.left - 240);
    const midY = (bullGate.bottom + bearGate.top) / 2;
    const originY = origin ? origin.cy : midY;
    const spineX = bullGate.left;
    const spanX = Math.max(90, spineX - originX);

    // Sparkle star particles inside the top & bottom Collector Boxes
    const sparkles: Array<{ x: number; y: number; color: string; r: number }> = [];
    for (let i = 0; i < 12; i++) {
      sparkles.push({
        x: bullGate.left + 5 + ((i * 17) % Math.max(8, bullGate.w - 10)),
        y: bullGate.top + 6 + ((i * 23) % Math.max(10, bullGate.h - 12)),
        color: i % 3 === 0 ? '#ffffff' : '#6ee7b7',
        r: i % 3 === 0 ? 1.3 : 0.9,
      });
      sparkles.push({
        x: bearGate.left + 5 + ((i * 19) % Math.max(8, bearGate.w - 10)),
        y: bearGate.top + 6 + ((i * 29) % Math.max(10, bearGate.h - 12)),
        color: i % 3 === 0 ? '#ffffff' : '#fda4af',
        r: i % 3 === 0 ? 1.3 : 0.9,
      });
    }

    setGateGeo({
      originX,
      originY,
      spineX,
      bullGateLeft: bullGate.left,
      bullGateRight: bullGate.right,
      bullGateTop: bullGate.top,
      bullGateBot: bullGate.bottom,
      bearGateLeft: bearGate.left,
      bearGateRight: bearGate.right,
      bearGateTop: bearGate.top,
      bearGateBot: bearGate.bottom,
      midY,
      matrixLeft: matDiv ? matDiv.left : bullGate.right + 44,
      matrixSplitY: matDiv ? matDiv.cy : midY,
      sparkles,
    });

    // 1. Dense Stippled Scanline Matrix + Glowing Electric Blue Bands + Concave Crescent Lens (like media_1797587532790_e4d4789a.jpg)
    const rasters: RasterLine[] = [];

    // Upper Bullish stippled scanline dome (~56 fine rows)
    const bullRowsCnt = 56;
    for (let i = 0; i < bullRowsCnt; i++) {
      const frac = i / (bullRowsCnt - 1);
      const y = bullGate.top + 3 + frac * Math.max(24, originY - bullGate.top - 6);
      // Bell-dome taper: short near top, longest near originY
      const widthFrac = Math.sin(Math.pow(frac, 0.78) * (Math.PI * 0.5)) * 0.96;
      const xStart = Math.max(originX + 4, spineX - widthFrac * spanX);
      const isBlue1 = i === 24;
      const isBlue2 = i === 38;
      if (isBlue1 || isBlue2) {
        rasters.push({
          id: `rb-blue-${i}`,
          x1: Math.max(originX, spineX - spanX * (isBlue1 ? 0.88 : 0.94)),
          x2: spineX,
          y,
          color: '#38bdf8',
          opacity: 0.72,
          width: 1.8,
          glowBlue: true,
        });
      } else {
        // Multi-segment stipple intensity: brighter near spine, fainter stipple left
        const midSplit = xStart + (spineX - xStart) * 0.45;
        rasters.push({
          id: `rb-a-${i}`,
          x1: xStart,
          x2: midSplit,
          y,
          color: '#10b981',
          opacity: 0.14 + frac * 0.16,
          width: 0.9,
          dash: i % 2 === 0 ? '1.5 2.5' : '2 3',
          squareNode: i % 5 === 2 && frac > 0.25,
        });
        rasters.push({
          id: `rb-b-${i}`,
          x1: midSplit,
          x2: spineX,
          y,
          color: '#34d399',
          opacity: 0.2 + frac * 0.22,
          width: 1.0,
          dash: '2 1.8',
        });
      }
    }

    // Lower Bearish stippled scanline bowl (~56 fine rows)
    const bearRowsCnt = 56;
    for (let i = 0; i < bearRowsCnt; i++) {
      const frac = i / (bearRowsCnt - 1);
      const y = originY + 3 + frac * Math.max(24, bearGate.bottom - originY - 6);
      const widthFrac = Math.cos(Math.pow(frac, 1.15) * (Math.PI * 0.48)) * 0.96;
      const xStart = Math.max(originX + 4, spineX - widthFrac * spanX);
      const isBlue = i === 18 || i === 34;
      if (isBlue) {
        rasters.push({
          id: `rr-blue-${i}`,
          x1: Math.max(originX, spineX - spanX * 0.85),
          x2: spineX,
          y,
          color: '#38bdf8',
          opacity: 0.48,
          width: 1.4,
          glowBlue: true,
        });
      } else {
        const midSplit = xStart + (spineX - xStart) * 0.45;
        rasters.push({
          id: `rr-a-${i}`,
          x1: xStart,
          x2: midSplit,
          y,
          color: '#f43f5e',
          opacity: 0.14 + (1 - frac) * 0.16,
          width: 0.9,
          dash: i % 2 === 0 ? '1.5 2.5' : '2 3',
          squareNode: i % 5 === 1 && frac < 0.78,
        });
        rasters.push({
          id: `rr-b-${i}`,
          x1: midSplit,
          x2: spineX,
          y,
          color: '#fb7185',
          opacity: 0.2 + (1 - frac) * 0.22,
          width: 1.0,
          dash: '2 1.8',
        });
      }
    }

    // Central Concave Crescent Ladder (Right of the vertical white spine, matching media_1797587532790_e4d4789a.jpg!)
    // Widest right below top Collector Box & right above bottom Collector Box, narrowest at midY!
    const ladderTop = bullGate.bottom + 2;
    const ladderBot = bearGate.top - 2;
    const ladderSteps = 44;
    for (let i = 0; i < ladderSteps; i++) {
      const frac = i / (ladderSteps - 1);
      const y = ladderTop + frac * (ladderBot - ladderTop);
      const distFromCenter = Math.abs(frac - 0.5) * 2; // 1 at top/bot, 0 at midY
      const rungLen = 10 + Math.pow(distFromCenter, 1.55) * (bullGate.w - 10);
      rasters.push({
        id: `cres-${i}`,
        x1: spineX,
        x2: spineX + rungLen,
        y,
        color: frac < 0.47 ? '#34d399' : frac > 0.53 ? '#fb7185' : '#e2e8f0',
        opacity: 0.22 + distFromCenter * 0.22,
        width: 0.85,
      });
    }

    // 2. Organic Jagged Ridge Curves Driven by Real Stock Sparklines (from originX,originY -> spineX,yTarget)
    const mesh: AmbientStrand[] = [];
    const buildJaggedWavePath = (
      xStart: number,
      yStart: number,
      xEnd: number,
      yEnd: number,
      spark: number[] | undefined,
      seed: number,
      isBull: boolean
    ) => {
      const steps = 16;
      const pts: Array<{ x: number; y: number }> = [];
      const minS = spark && spark.length ? Math.min(...spark) : 0;
      const maxS = spark && spark.length ? Math.max(...spark) : 1;
      const sSpan = Math.max(1e-6, maxS - minS);

      for (let k = 0; k <= steps; k++) {
        const t = k / steps;
        const x = xStart + t * (xEnd - xStart);
        // Base smooth curve from (xStart, yStart) -> (xEnd, yEnd)
        const ease = 1 - Math.pow(1 - t, 1.85);
        let y = yStart + ease * (yEnd - yStart);

        // Add subtle organic stock-ridge jitter in the middle (0 at endpoints)
        const envelope = Math.sin(t * Math.PI);
        let wave = Math.sin(t * Math.PI * (3 + (seed % 3)) + seed) * 7.5;
        if (spark && spark.length >= 4) {
          const sIdx = Math.min(spark.length - 1, Math.floor(t * (spark.length - 1)));
          const normS = (spark[sIdx] - minS) / sSpan - 0.5;
          wave += normS * 16;
        }
        y += wave * envelope * (isBull ? -0.75 : 0.75);

        // Clamp strictly within bull/bear half so waves never cross the horizon or shoot off screen
        if (isBull) {
          y = Math.max(bullGate.top + 1, Math.min(yStart - 1, y));
        } else {
          y = Math.min(bearGate.bottom - 1, Math.max(yStart + 1, y));
        }
        if (k === 0) y = yStart;
        if (k === steps) y = yEnd;
        pts.push({ x, y });
      }

      const d = pts
        .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)},${p.y.toFixed(1)}`)
        .join(' ');
      const dotIdx = 6 + (seed % 7);
      return { d, dotX: pts[dotIdx].x, dotY: pts[dotIdx].y };
    };

    const bullCurveCount = Math.max(14, bullRows.length);
    for (let i = 0; i < bullCurveCount; i++) {
      const frac = i / Math.max(1, bullCurveCount - 1);
      const yTarget = bullGate.top + 4 + frac * Math.max(12, bullGate.h - 8);
      const row = bullRows[i % Math.max(1, bullRows.length)];
      const wave = buildJaggedWavePath(originX, originY, spineX, yTarget, row?.sparkline, i + 1, true);
      mesh.push({
        id: `ridge-bu-${i}`,
        d: wave.d,
        color: i % 6 === 3 ? '#38bdf8' : '#34d399',
        opacity: i % 3 === 0 ? 0.42 : 0.2,
        width: i % 4 === 0 ? 1.1 : 0.7,
        dotX: i % 2 === 0 ? wave.dotX : undefined,
        dotY: i % 2 === 0 ? wave.dotY : undefined,
      });
    }

    const bearCurveCount = Math.max(14, bearRows.length);
    for (let i = 0; i < bearCurveCount; i++) {
      const frac = i / Math.max(1, bearCurveCount - 1);
      const yTarget = bearGate.top + 4 + frac * Math.max(12, bearGate.h - 8);
      const row = bearRows[i % Math.max(1, bearRows.length)];
      const wave = buildJaggedWavePath(originX, originY, spineX, yTarget, row?.sparkline, i + 11, false);
      mesh.push({
        id: `ridge-be-${i}`,
        d: wave.d,
        color: i % 7 === 4 ? '#38bdf8' : '#fb7185',
        opacity: i % 3 === 0 ? 0.42 : 0.2,
        width: i % 4 === 0 ? 1.1 : 0.7,
        dotX: i % 2 === 1 ? wave.dotX : undefined,
        dotY: i % 2 === 1 ? wave.dotY : undefined,
      });
    }

    // 3. Real DOM-Anchored Cross-Stage Pathways (with graceful curves around the crescent void!)
    const nextPaths: FlowPathSegment[] = [];
    const buildFlowForList = (rows: OrderBlockBoardRow[], isBull: boolean) => {
      const gate = isBull ? bullGate : bearGate;
      const n = Math.max(1, rows.length);

      rows.forEach((row, idx) => {
        const frac = n === 1 ? 0.5 : idx / (n - 1);
        const gateY = gate.top + 6 + frac * Math.max(10, gate.h - 12);

        const secEl = sectorRefs.current[row.sector];
        const secRect = rel(secEl);
        if (secRect) {
          const x1 = secRect.right;
          const y1 = secRect.cy;
          const x2 = gate.left;
          const y2 = gateY;
          const dx = Math.max(24, (x2 - x1) * 0.54);
          nextPaths.push({
            id: `s2g-${isBull ? 'bu' : 'be'}-${row.ticker}`,
            d: `M ${x1.toFixed(1)},${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)},${y1.toFixed(1)} ${(x2 - dx).toFixed(1)},${y2.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`,
            ticker: row.ticker,
            sector: row.sector,
            isBull,
            stage: 'sector-to-gate',
            x1,
            y1,
            x2,
            y2,
          });
        }

        nextPaths.push({
          id: `gb-${isBull ? 'bu' : 'be'}-${row.ticker}`,
          d: `M ${gate.left.toFixed(1)},${gateY.toFixed(1)} L ${gate.right.toFixed(1)},${gateY.toFixed(1)}`,
          ticker: row.ticker,
          sector: row.sector,
          isBull,
          stage: 'gate-bridge',
          x1: gate.left,
          y1: gateY,
          x2: gate.right,
          y2: gateY,
        });

        const tileEl = tileRefs.current[row.ticker];
        const tileRect = rel(tileEl);
        if (tileRect) {
          const x1 = gate.right;
          const y1 = gateY;
          const x2 = tileRect.left;
          const y2 = tileRect.cy;
          const dx = Math.max(22, (x2 - x1) * 0.52);
          nextPaths.push({
            id: `g2t-${isBull ? 'bu' : 'be'}-${row.ticker}`,
            d: `M ${x1.toFixed(1)},${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)},${y1.toFixed(1)} ${(x2 - dx).toFixed(1)},${y2.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`,
            ticker: row.ticker,
            sector: row.sector,
            isBull,
            stage: 'gate-to-tile',
            x1,
            y1,
            x2,
            y2,
          });
        }

        const featEl = featuredRefs.current[row.ticker];
        const featRect = rel(featEl);
        if (tileRect && featRect) {
          const x1 = tileRect.right;
          const y1 = tileRect.cy;
          const x2 = featRect.left;
          const y2 = featRect.cy;
          const dx = Math.max(18, (x2 - x1) * 0.5);
          nextPaths.push({
            id: `t2f-${isBull ? 'bu' : 'be'}-${row.ticker}`,
            d: `M ${x1.toFixed(1)},${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)},${y1.toFixed(1)} ${(x2 - dx).toFixed(1)},${y2.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`,
            ticker: row.ticker,
            sector: row.sector,
            isBull,
            stage: 'tile-to-featured',
            x1,
            y1,
            x2,
            y2,
          });
        }
      });
    };

    buildFlowForList(bullRows, true);
    buildFlowForList(bearRows, false);

    setCanvasSize({ w: rootRect.width, h: rootRect.height });
    setRasterLines(rasters);
    setAmbientStrands(mesh);
    setFlowPaths(nextPaths);
  }, [bullRows, bearRows]);

  useLayoutEffect(() => {
    recomputeFlowGeometry();
    const raf = window.requestAnimationFrame(recomputeFlowGeometry);
    const ro = new ResizeObserver(() => recomputeFlowGeometry());
    if (canvasRef.current) ro.observe(canvasRef.current);
    window.addEventListener('resize', recomputeFlowGeometry);
    return () => {
      window.cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener('resize', recomputeFlowGeometry);
    };
  }, [recomputeFlowGeometry, sectors.length, loadingBoard]);

  const isRowHighlighted = (row: OrderBlockBoardRow) => {
    if (!hasActiveTrace) return true;
    if (hoveredSector) return row.sector === hoveredSector;
    if (tracedTicker) return row.ticker === tracedTicker;
    return false;
  };

  const isPathHighlighted = (p: FlowPathSegment) => {
    if (!hasActiveTrace) return false;
    if (hoveredSector) return p.sector === hoveredSector;
    if (tracedTicker) return p.ticker === tracedTicker;
    return false;
  };

  const renderSectorButton = (sec: OrderBlockTerminalResponse['sector_flow'][number]) => {
    const isUp = sec.avg_change_pct >= 0;
    const active = sectorFilter === sec.sector;
    const isTracedSec = tracedSector === sec.sector;
    return (
      <button
        key={sec.sector}
        ref={(el) => {
          sectorRefs.current[sec.sector] = el;
        }}
        type="button"
        onMouseEnter={() => setHoveredSector(sec.sector)}
        onMouseLeave={() => setHoveredSector(null)}
        onClick={() => setSectorFilter(active ? null : sec.sector)}
        className={`w-full flex items-center justify-between gap-1 rounded-[2px] px-1.5 py-0.5 text-left text-[9px] font-mono transition-all relative ${
          active
            ? 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/60 z-30'
            : isTracedSec
            ? isUp
              ? 'bg-emerald-500/25 text-white ring-1 ring-emerald-300 shadow-[0_0_12px_rgba(52,211,153,0.45)] z-30'
              : 'bg-rose-500/25 text-white ring-1 ring-rose-300 shadow-[0_0_12px_rgba(251,113,133,0.45)] z-30'
            : 'bg-black/55 hover:bg-white/[0.08] text-stone-300 border border-white/[0.06]'
        } ${hasActiveTrace && !isTracedSec ? 'opacity-25' : 'opacity-100'}`}
      >
        <span className="truncate font-sans font-medium text-[9.5px]">{sec.sector}</span>
        <span
          className={`rounded-[2px] px-1 py-[1px] text-[8px] font-bold shrink-0 ${
            isUp ? 'bg-emerald-500/25 text-emerald-300' : 'bg-rose-500/25 text-rose-300'
          }`}
        >
          {isUp ? '+' : ''}
          {sec.avg_change_pct.toFixed(1)}%
        </span>
      </button>
    );
  };

  const renderCompactTile = (row: OrderBlockBoardRow, isBull: boolean) => {
    const bars =
      row.vol_bars && row.vol_bars.length > 0 ? row.vol_bars : [0.4, 0.7, 0.9, 0.55, 0.85, 0.6];
    const highlighted = isRowHighlighted(row);
    const isDirectMatch =
      tracedTicker === row.ticker || (hoveredSector && row.sector === hoveredSector);
    const convPct =
      row.conviction_pct ??
      Math.min(99, Math.max(18, Math.round(32 + Math.abs(row.strength_score) * 7.5)));

    return (
      <button
        key={`cmp-${isBull ? 'bu' : 'be'}-${row.ticker}`}
        ref={(el) => {
          tileRefs.current[row.ticker] = el;
        }}
        type="button"
        onMouseEnter={() => setHoveredTicker(row.ticker)}
        onMouseLeave={() => setHoveredTicker(null)}
        onClick={() => inspectNode(row.ticker, false)}
        className={`group text-left rounded-[3px] border p-1.5 transition-all duration-150 relative ${
          isDirectMatch
            ? isBull
              ? 'border-emerald-300 bg-[#082c1f] shadow-[0_0_20px_rgba(52,211,153,0.55)] ring-1 ring-emerald-300/90 z-30 scale-[1.03]'
              : 'border-rose-300 bg-[#2f0915] shadow-[0_0_20px_rgba(251,113,133,0.55)] ring-1 ring-rose-300/90 z-30 scale-[1.03]'
            : isBull
            ? 'border-emerald-500/30 bg-[#04120d]/90 hover:border-emerald-400/80 hover:bg-[#071f16]'
            : 'border-rose-500/30 bg-[#14050a]/90 hover:border-rose-400/80 hover:bg-[#210810]'
        } ${hasActiveTrace && !highlighted ? 'opacity-20' : 'opacity-100'}`}
      >
        <span className="pointer-events-none absolute top-0 left-0 h-1.5 w-1.5 border-t border-l border-white/30" />
        <span className="pointer-events-none absolute bottom-0 right-0 h-1.5 w-1.5 border-b border-r border-white/30" />

        <div className="flex items-center justify-between gap-1 text-[9.5px] font-mono leading-none">
          <span className="font-bold text-white truncate">
            {row.ticker.replace('.NS', '').replace('.BO', '')}
          </span>
          <span className={`font-semibold ${isBull ? 'text-emerald-400' : 'text-rose-400'}`}>
            {row.change_1d_pct >= 0 ? '+' : ''}
            {row.change_1d_pct.toFixed(1)}%
          </span>
        </div>

        <div className="mt-1 flex items-center justify-between text-[8px] text-stone-300 font-mono leading-none">
          <span>
            {row.currency_symbol}
            {row.last_close.toFixed(0)}
          </span>
          <span className="inline-flex items-center gap-0.5 text-stone-400">
            <span>#{row.rank}</span>
            {row.rank_delta > 0 ? (
              <span className="text-emerald-400 inline-flex items-center">
                <ArrowUp className="h-2 w-2" />
                {row.rank_delta}
              </span>
            ) : row.rank_delta < 0 ? (
              <span className="text-rose-400 inline-flex items-center">
                <ArrowDown className="h-2 w-2" />
                {Math.abs(row.rank_delta)}
              </span>
            ) : null}
            <span className={isBull ? 'text-emerald-300 ml-0.5' : 'text-rose-300 ml-0.5'}>
              {convPct}%
            </span>
          </span>
        </div>

        <div className="mt-1 flex items-center justify-between gap-1">
          <span
            className={`inline-block truncate rounded-[2px] border px-1 py-[1px] text-[6.5px] font-mono font-bold uppercase ${
              isBull
                ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-200'
                : 'border-rose-500/30 bg-rose-500/15 text-rose-200'
            }`}
          >
            {row.buildup_tag || (isBull ? 'LONG BUILD-UP' : 'SHORT BUILD-UP')}
          </span>
          <span className="text-[7px] font-mono text-stone-400 shrink-0">
            {row.volume_spike_ratio.toFixed(1)}x
          </span>
        </div>

        <div className="mt-1 space-y-[2px]">
          {bars.slice(-5).map((b, i) => (
            <div key={i} className="h-[2.5px] w-full bg-white/5 overflow-hidden">
              <div
                style={{ width: `${Math.round(b * 100)}%` }}
                className={`h-full ${isBull ? 'bg-emerald-400/80' : 'bg-rose-400/80'}`}
              />
            </div>
          ))}
        </div>

        <div className="mt-1 flex items-center justify-between gap-1 border-t border-white/10 pt-1 text-[7.5px] font-mono leading-none">
          <span className={`truncate ${isBull ? 'text-emerald-300' : 'text-rose-300'}`}>
            {row.active_ob_low && row.active_ob_high
              ? `OB ${row.currency_symbol}${row.active_ob_low.toFixed(0)}–${row.active_ob_high.toFixed(0)}`
              : `S1 ${row.currency_symbol}${row.s1?.toFixed(0) ?? '—'}`}
          </span>
          <span className="text-amber-300 shrink-0">
            {row.risk_reward ? `${row.risk_reward}R` : '—'}
          </span>
        </div>
      </button>
    );
  };

  const renderLeaderTile = (row: OrderBlockBoardRow, isBull: boolean) => {
    const bars =
      row.vol_bars && row.vol_bars.length > 0 ? row.vol_bars : [0.45, 0.7, 0.9, 0.6, 0.95, 0.8];
    const highlighted = isRowHighlighted(row);
    const isDirectMatch =
      tracedTicker === row.ticker || (hoveredSector && row.sector === hoveredSector);
    const convPct =
      row.conviction_pct ??
      Math.min(99, Math.max(18, Math.round(32 + Math.abs(row.strength_score) * 7.5)));

    return (
      <button
        key={`ldr-${isBull ? 'bu' : 'be'}-${row.ticker}`}
        ref={(el) => {
          tileRefs.current[row.ticker] = el;
        }}
        type="button"
        onMouseEnter={() => setHoveredTicker(row.ticker)}
        onMouseLeave={() => setHoveredTicker(null)}
        onClick={() => inspectNode(row.ticker, false)}
        className={`group w-full text-left rounded-[3px] border p-2 transition-all duration-150 relative flex flex-col justify-between ${
          isDirectMatch
            ? isBull
              ? 'border-emerald-300 bg-[#082d20] shadow-[0_0_24px_rgba(52,211,153,0.6)] ring-1 ring-emerald-300 z-30 scale-[1.02]'
              : 'border-rose-300 bg-[#300916] shadow-[0_0_24px_rgba(251,113,133,0.6)] ring-1 ring-rose-300 z-30 scale-[1.02]'
            : isBull
            ? 'border-emerald-400/45 bg-[#051811]/95 hover:border-emerald-300'
            : 'border-rose-400/45 bg-[#19060c]/95 hover:border-rose-300'
        } ${hasActiveTrace && !highlighted ? 'opacity-20' : 'opacity-100'}`}
      >
        <span className="pointer-events-none absolute top-0 left-0 h-2 w-2 border-t border-l border-white/65" />
        <span className="pointer-events-none absolute top-0 right-0 h-2 w-2 border-t border-r border-white/65" />
        <span className="pointer-events-none absolute bottom-0 left-0 h-2 w-2 border-b border-l border-white/65" />
        <span className="pointer-events-none absolute bottom-0 right-0 h-2 w-2 border-b border-r border-white/65" />

        <div>
          <div className="flex items-center justify-between gap-1 text-[10px] font-mono">
            <span className="font-bold text-white truncate">
              {row.ticker.replace('.NS', '').replace('.BO', '')}
            </span>
            <span className={`font-bold ${isBull ? 'text-emerald-400' : 'text-rose-400'}`}>
              {row.change_1d_pct >= 0 ? '+' : ''}
              {row.change_1d_pct.toFixed(1)}%
            </span>
          </div>

          <div className="mt-1 flex items-center justify-between gap-1">
            <span className="inline-block truncate rounded-[2px] border border-white/15 bg-black/50 px-1.5 py-0.5 text-[7px] font-mono font-bold tracking-wider uppercase text-white">
              {row.buildup_tag || (isBull ? 'LONG BUILD-UP' : 'SHORT BUILD-UP')}
            </span>
            <span className={`text-[8px] font-mono font-bold ${isBull ? 'text-emerald-300' : 'text-rose-300'}`}>
              {convPct}%
            </span>
          </div>
        </div>

        <div className="my-1.5 space-y-[2.5px]">
          {bars.slice(-8).map((b, i) => (
            <div key={i} className="h-[3px] w-full bg-white/5">
              <div
                style={{ width: `${Math.round(b * 100)}%` }}
                className={`h-full ${isBull ? 'bg-emerald-400/90' : 'bg-rose-400/90'}`}
              />
            </div>
          ))}
        </div>

        <div className="space-y-0.5 border-t border-white/10 pt-1 text-[8px] font-mono">
          <div className="flex items-center justify-between text-stone-300">
            <span>
              {row.currency_symbol}
              {row.last_close.toFixed(1)}
            </span>
            <span className="text-amber-300">
              #{row.rank} · {row.risk_reward ?? '—'}R
            </span>
          </div>
          <div className="flex items-center justify-between text-[7.5px]">
            <span className={`truncate ${isBull ? 'text-emerald-300' : 'text-rose-300'}`}>
              {row.active_ob_low && row.active_ob_high
                ? `OB ${row.currency_symbol}${row.active_ob_low.toFixed(0)}–${row.active_ob_high.toFixed(0)}`
                : `S1 ${row.currency_symbol}${row.s1?.toFixed(0) ?? '—'}`}
            </span>
            <span className="text-stone-400 shrink-0">{row.volume_spike_ratio.toFixed(1)}x</span>
          </div>
        </div>
      </button>
    );
  };

  const renderFeaturedSetupCard = (row: OrderBlockBoardRow, isBull: boolean) => {
    const pctClamped =
      row.conviction_pct ??
      Math.min(99, Math.max(12, Math.round(Math.abs(row.strength_score) * 14)));
    const highlighted = isRowHighlighted(row);
    const isDirectMatch =
      tracedTicker === row.ticker || (hoveredSector && row.sector === hoveredSector);

    const lowRange = row.s1 ?? row.last_close * 0.97;
    const highRange = row.r2 ?? row.r1 ?? row.last_close * 1.03;
    const spotPct = Math.max(
      6,
      Math.min(94, ((row.last_close - lowRange) / Math.max(1e-6, highRange - lowRange)) * 100)
    );

    return (
      <div
        key={`feat-${isBull ? 'bull' : 'bear'}-${row.ticker}`}
        ref={(el) => {
          featuredRefs.current[row.ticker] = el;
        }}
        onMouseEnter={() => setHoveredTicker(row.ticker)}
        onMouseLeave={() => setHoveredTicker(null)}
        onClick={() => inspectNode(row.ticker, false)}
        className={`cursor-pointer rounded-lg border p-2.5 transition-all duration-150 shadow-lg relative ${
          isDirectMatch
            ? isBull
              ? 'border-emerald-300 ring-1 ring-emerald-300/90 shadow-[0_0_28px_rgba(52,211,153,0.45)] z-30'
              : 'border-rose-300 ring-1 ring-rose-300/90 shadow-[0_0_28px_rgba(251,113,133,0.45)] z-30'
            : activeTicker === row.ticker
            ? 'ring-1 ring-amber-400/70'
            : ''
        } ${
          isBull
            ? 'border-emerald-500/40 bg-gradient-to-br from-[#062118] via-[#061114] to-[#04070b] hover:border-emerald-400/85'
            : 'border-rose-500/40 bg-gradient-to-br from-[#26070f] via-[#14070d] to-[#04070b] hover:border-rose-400/85'
        } ${hasActiveTrace && !highlighted ? 'opacity-20' : 'opacity-100'}`}
      >
        <span
          className={`hidden xl:block absolute -left-[4px] top-1/2 -translate-y-1/2 h-2 w-2 rounded-full border ${
            isDirectMatch
              ? isBull
                ? 'bg-emerald-300 border-white shadow-[0_0_8px_#4ade80]'
                : 'bg-rose-300 border-white shadow-[0_0_8px_#fb7185]'
              : isBull
              ? 'bg-emerald-400 border-[#04140d]'
              : 'bg-rose-400 border-[#1b050b]'
          }`}
        />

        <div className="grid grid-cols-12 gap-2 items-center">
          <div className="col-span-5 space-y-1">
            <div className="flex items-center gap-1.5">
              <span
                className={`rounded-[3px] px-2 py-0.5 text-[9.5px] font-extrabold tracking-wider ${
                  isBull ? 'bg-emerald-400 text-[#03140c]' : 'bg-rose-500 text-white'
                }`}
              >
                {isBull ? 'BULL' : 'BEAR'}
              </span>
              <NeuralRadialGauge pct={pctClamped} isBull={isBull} />
            </div>

            <div>
              <div className="flex items-baseline gap-1.5">
                <span className="font-mono text-xs font-bold text-white">
                  {row.ticker.replace('.NS', '').replace('.BO', '')}
                </span>
                <span
                  className={`font-mono text-[10px] font-semibold ${
                    isBull ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  {row.change_1d_pct >= 0 ? '+' : ''}
                  {row.change_1d_pct.toFixed(2)}%
                </span>
              </div>
              <p className="truncate text-[9.5px] text-stone-300 font-mono">
                {formatPrice(row.last_close, row.ticker, row.currency_symbol)} &middot; {row.sector}
              </p>
            </div>
          </div>

          <div className="col-span-7 relative rounded border border-white/10 bg-[#020508]/95 px-2 py-1">
            <div className="flex items-center justify-between text-[7.5px] font-mono mb-0.5">
              <span
                className={`rounded px-1 py-0.5 font-bold uppercase ${
                  isBull
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'bg-rose-500/20 text-rose-300'
                }`}
              >
                {row.buildup_tag || (isBull ? 'LONG BUILD-UP' : 'SHORT BUILD-UP')}
              </span>
              <span className="text-stone-400">
                &Delta; {row.change_1d_pct >= 0 ? '+' : ''}
                {row.change_1d_pct.toFixed(1)}%
              </span>
            </div>
            <MiniSparklineCardChart row={row} isBull={isBull} />
          </div>
        </div>

        <div className="mt-2 grid grid-cols-5 gap-1 border-t border-white/10 pt-1.5 font-mono text-[8.5px]">
          <div>
            <span className="block text-[7.5px] text-stone-500">S1</span>
            <span className="text-amber-300">
              {row.s1 ? `${row.currency_symbol}${row.s1.toFixed(0)}` : '—'}
            </span>
          </div>
          <div className="col-span-2">
            <span className="block text-[7.5px] text-stone-500">ZONE</span>
            <span className={isBull ? 'text-emerald-300' : 'text-rose-300'}>
              {row.active_ob_low && row.active_ob_high
                ? `${row.currency_symbol}${row.active_ob_low.toFixed(0)}–${row.active_ob_high.toFixed(0)}`
                : 'No Unmit OB'}
            </span>
          </div>
          <div>
            <span className="block text-[7.5px] text-stone-500">R1 / R2</span>
            <span className="text-emerald-300">
              {row.r1 ? `${row.currency_symbol}${row.r1.toFixed(0)}` : '—'}
            </span>
          </div>
          <div className="text-right">
            <span className="block text-[7.5px] text-stone-500">RISK / R:R</span>
            <span className="text-stone-200">
              {row.risk_pct !== undefined ? `${row.risk_pct.toFixed(1)}%` : '—'} /{' '}
              {row.risk_reward ?? '—'}R
            </span>
          </div>
        </div>

        <div className="mt-1.5 relative h-1 w-full rounded-full bg-white/10">
          <div
            className="h-full rounded-full"
            style={{
              width: `${spotPct}%`,
              background: isBull
                ? 'linear-gradient(90deg, #f59e0b, #10b981, #4ade80)'
                : 'linear-gradient(90deg, #fb7185, #f43f5e, #f59e0b)',
            }}
          />
          <span
            style={{ left: `${spotPct}%` }}
            className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 h-2 w-0.5 bg-white shadow-[0_0_6px_#fff]"
          />
        </div>
      </div>
    );
  };

  return (
    <div className="space-y-3 relative pb-4">
      <div
        ref={canvasRef}
        className="isolate classic-radar-bg rounded-xl border border-[#141820] p-3 sm:p-4 shadow-[0_0_80px_rgba(0,0,0,0.95)] relative overflow-hidden"
      >
        {/* Top Seismograph Strip with Horizontal Staff Lines & Zero-Cross Starburst */}
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3 pb-2 border-b border-white/[0.06] relative z-20">
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-3">
              <div className="relative flex h-9 items-center gap-[2px] px-2">
                {/* Faint horizontal staff lines behind impulse bars */}
                <div className="pointer-events-none absolute inset-x-0 top-1.5 h-[1px] bg-white/[0.07]" />
                <div className="pointer-events-none absolute inset-x-0 top-3 h-[1px] bg-white/[0.05]" />
                <div className="pointer-events-none absolute inset-x-0 bottom-3 h-[1px] bg-white/[0.05]" />
                <div className="pointer-events-none absolute inset-x-0 bottom-1.5 h-[1px] bg-white/[0.07]" />

                {sortedImpulsePoints.map((pt, idx) => {
                  const isUp = pt.change_1d_pct >= 0;
                  const prevIsUp = idx > 0 ? sortedImpulsePoints[idx - 1].change_1d_pct >= 0 : isUp;
                  const isZeroCross = idx > 0 && isUp && !prevIsUp;
                  const barH = Math.min(15, Math.max(3, Math.round(Math.abs(pt.change_1d_pct) * 3.5)));
                  const activePt = tracedTicker === pt.ticker;
                  return (
                    <React.Fragment key={`top-${pt.ticker}`}>
                      {isZeroCross && (
                        <span className="mx-0.5 h-2.5 w-2.5 rounded-full bg-white shadow-[0_0_10px_#fff] shrink-0" />
                      )}
                      <button
                        type="button"
                        title={`${pt.ticker}: ${pt.change_1d_pct >= 0 ? '+' : ''}${pt.change_1d_pct}%`}
                        onMouseEnter={() => setHoveredTicker(pt.ticker)}
                        onMouseLeave={() => setHoveredTicker(null)}
                        onClick={() => inspectNode(pt.ticker, false)}
                        className={`flex h-9 w-1.5 flex-col items-center justify-center transition ${
                          activePt ? 'scale-150 brightness-150' : 'hover:scale-125'
                        }`}
                      >
                        <div className="h-4.5 flex items-end">
                          {isUp && (
                            <div
                              style={{ height: `${barH}px` }}
                              className="w-1 bg-emerald-400 rounded-t-[1px]"
                            />
                          )}
                        </div>
                        <div className="w-full h-[1px] bg-white/30" />
                        <div className="h-4.5 flex items-start">
                          {!isUp && (
                            <div
                              style={{ height: `${barH}px` }}
                              className="w-1 bg-rose-400 rounded-b-[1px]"
                            />
                          )}
                        </div>
                      </button>
                    </React.Fragment>
                  );
                })}
              </div>

              {mp && (
                <div className="font-mono text-[9.5px] leading-snug">
                  <div className="text-emerald-400 font-bold">
                    &#9650; BULLISH {mp.bullish_count} ({mp.bullish_breadth_pct}%)
                  </div>
                  <div className="text-rose-400 font-bold">
                    &#9660; BEARISH {mp.bearish_count} ({mp.bearish_breadth_pct}%)
                  </div>
                </div>
              )}
            </div>

            <span className="inline-flex items-center gap-1 rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[9.5px] font-mono text-emerald-300">
              <Eye className="h-3 w-3" />
              All {allVisibleNodes.length} Nodes Visible
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <div className="hidden sm:flex items-center gap-1 rounded border border-white/10 bg-black/50 p-0.5 text-[10px] font-mono">
              {(
                [
                  ['ALL', 'All'],
                  ['INSIDE_OB', 'In OB'],
                  ['HIGH_RR', 'R:R ≥1.5'],
                ] as const
              ).map(([m, label]) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setSignalMode(m)}
                  className={`rounded px-2 py-0.5 transition ${
                    signalMode === m
                      ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40'
                      : 'text-stone-400 hover:text-stone-200 border border-transparent'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="relative">
              <Search className="h-3 w-3 text-stone-500 absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={nodeQuery}
                onChange={(e) => setNodeQuery(e.target.value)}
                placeholder="Filter node..."
                className="w-28 sm:w-32 rounded border border-white/10 bg-black/60 pl-6 pr-5 py-1 text-[10.5px] font-mono text-stone-200 placeholder:text-stone-500 focus:border-emerald-400/60 focus:outline-none"
              />
              {nodeQuery && (
                <button
                  type="button"
                  onClick={() => setNodeQuery('')}
                  className="absolute right-1.5 top-1/2 -translate-y-1/2 text-stone-500 hover:text-white"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>

            {sectorFilter && (
              <button
                type="button"
                onClick={() => setSectorFilter(null)}
                className="rounded border border-amber-400/50 bg-amber-500/15 px-2 py-1 text-[10px] font-mono text-amber-200"
              >
                {sectorFilter} &times;
              </button>
            )}
            {(['ALL', 'INDIA', 'US'] as const).map((ex) => (
              <button
                key={ex}
                type="button"
                onClick={() => setExchangeFilter(ex)}
                className={`rounded border px-2 py-1 text-[10.5px] font-mono transition ${
                  exchangeFilter === ex
                    ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-200'
                    : 'border-white/10 bg-black/50 text-stone-400 hover:text-stone-200'
                }`}
              >
                {ex === 'ALL' ? 'All' : ex === 'INDIA' ? 'India (₹)' : 'US ($)'}
              </button>
            ))}
            <button
              type="button"
              onClick={() => fetchBoard(true)}
              disabled={loadingBoard}
              className="inline-flex items-center gap-1 rounded border border-white/10 bg-black/50 px-2 py-1 text-[10.5px] font-mono text-stone-300 hover:border-emerald-500/40 hover:text-emerald-200 disabled:opacity-50"
            >
              <RefreshCw className={`h-3 w-3 ${loadingBoard ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>

        {/* Background Stippled Dome, Blue Spectral Lines, Jagged Stock Ridges & Crescent Lens (z-10) */}
        {!loadingBoard && board && canvasSize.w > 0 && (
          <svg
            width={canvasSize.w}
            height={canvasSize.h}
            viewBox={`0 0 ${canvasSize.w} ${canvasSize.h}`}
            className="pointer-events-none absolute inset-0 z-10 hidden xl:block"
          >
            <defs>
              <filter id="blueGlow" x="-10%" y="-80%" width="120%" height="260%">
                <feGaussianBlur stdDeviation="2.4" result="b" />
                <feMerge>
                  <feMergeNode in="b" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {/* Stippled Horizontal Scanline Dome + Blue Glow Spectral Lines + Hollow Square Fringe Nodes */}
            <g opacity={hasActiveTrace ? 0.16 : 0.92}>
              {rasterLines.map((rl) => (
                <g key={rl.id} filter={rl.glowBlue ? 'url(#blueGlow)' : undefined}>
                  <line
                    x1={rl.x1}
                    x2={rl.x2}
                    y1={rl.y}
                    y2={rl.y}
                    stroke={rl.color}
                    strokeOpacity={rl.opacity}
                    strokeWidth={rl.width ?? 0.9}
                    strokeDasharray={rl.dash}
                  />
                  {rl.squareNode && (
                    <rect
                      x={rl.x1 - 3}
                      y={rl.y - 2}
                      width="4"
                      height="4"
                      fill="none"
                      stroke={rl.color}
                      strokeOpacity="0.65"
                      strokeWidth="0.7"
                    />
                  )}
                </g>
              ))}
            </g>

            {/* Organic Jagged Stock-Wave Ridge Contours + Exact On-Curve Particles */}
            <g opacity={hasActiveTrace ? 0.2 : 0.95}>
              {ambientStrands.map((s) => (
                <g key={s.id}>
                  <path
                    d={s.d}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={s.width}
                    strokeOpacity={s.opacity}
                  />
                  {s.dotX !== undefined && s.dotY !== undefined && (
                    <circle
                      cx={s.dotX}
                      cy={s.dotY}
                      r="1.3"
                      fill={s.color}
                      fillOpacity={Math.min(0.95, s.opacity * 2.3)}
                    />
                  )}
                </g>
              ))}
            </g>

            {/* Full-Height Glowing Silver Spine, Sparkles, Horizon Axis & Split S-Curve */}
            {gateGeo && (
              <g opacity={hasActiveTrace ? 0.45 : 0.98}>
                {/* Full-height crisp silver-white vertical spine */}
                <line
                  x1={gateGeo.spineX}
                  y1={gateGeo.bullGateTop}
                  x2={gateGeo.spineX}
                  y2={gateGeo.bearGateBot}
                  stroke="#ffffff"
                  strokeOpacity="0.78"
                  strokeWidth="1.35"
                />
                {/* Collector Box Sparkle Stars */}
                {gateGeo.sparkles.map((sp, i) => (
                  <circle
                    key={`sp-${i}`}
                    cx={sp.x}
                    cy={sp.y}
                    r={sp.r}
                    fill={sp.color}
                    fillOpacity="0.9"
                  />
                ))}
                {/* Bright Glowing Horizon Axis from Left Origin to Spine + Crescent Midpoint */}
                <line
                  x1={gateGeo.originX}
                  y1={gateGeo.midY}
                  x2={gateGeo.bullGateRight + 10}
                  y2={gateGeo.midY}
                  stroke="#ffffff"
                  strokeOpacity="0.82"
                  strokeWidth="1.35"
                />
                {/* S-Curve Splitting cleanly into Stage 2 Bull/Bear Horizon */}
                <path
                  d={`M ${(gateGeo.bullGateRight + 10).toFixed(1)},${gateGeo.midY.toFixed(1)} C ${(gateGeo.bullGateRight + 32).toFixed(1)},${gateGeo.midY.toFixed(1)} ${(gateGeo.matrixLeft - 18).toFixed(1)},${gateGeo.matrixSplitY.toFixed(1)} ${gateGeo.matrixLeft.toFixed(1)},${gateGeo.matrixSplitY.toFixed(1)}`}
                  fill="none"
                  stroke="#e2e8f0"
                  strokeOpacity="0.65"
                  strokeWidth="1.2"
                />
                <circle cx={gateGeo.spineX} cy={gateGeo.midY} r="2.8" fill="#ffffff" />
                <circle cx={gateGeo.bullGateRight + 10} cy={gateGeo.midY} r="2.4" fill="#ffffff" />
                {/* Glowing Left Origin Starburst */}
                <circle cx={gateGeo.originX} cy={gateGeo.originY} r="3.8" fill="#ffffff" />
                <circle cx={gateGeo.originX} cy={gateGeo.originY} r="8" fill="#34d399" fillOpacity="0.35" />
                <circle cx={gateGeo.originX} cy={gateGeo.originY} r="14" fill="#34d399" fillOpacity="0.12" />
              </g>
            )}

            {/* Ambient Unhighlighted Cross-Stage Axons */}
            {flowPaths.map((p) => {
              if (p.stage === 'gate-bridge' || isPathHighlighted(p)) return null;
              return (
                <path
                  key={p.id}
                  d={p.d}
                  fill="none"
                  stroke={p.isBull ? '#10b981' : '#f43f5e'}
                  strokeWidth={p.stage === 'tile-to-featured' ? '1.15' : '0.8'}
                  strokeOpacity={hasActiveTrace ? 0.05 : p.stage === 'sector-to-gate' ? 0.14 : 0.34}
                />
              );
            })}
          </svg>
        )}

        {/* Foreground Active Traced Pathway SVG (z-[25], unbroken above dimmed tiles) */}
        {!loadingBoard && board && canvasSize.w > 0 && hasActiveTrace && (
          <svg
            width={canvasSize.w}
            height={canvasSize.h}
            viewBox={`0 0 ${canvasSize.w} ${canvasSize.h}`}
            className="pointer-events-none absolute inset-0 z-[25] hidden xl:block"
          >
            <defs>
              <filter id="obNeonGlow" x="-30%" y="-30%" width="160%" height="160%">
                <feGaussianBlur stdDeviation="3.5" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>
            {flowPaths.map((p) => {
              if (!isPathHighlighted(p)) return null;
              const strokeCol = p.isBull ? '#4ade80' : '#fb7185';
              return (
                <g key={`hi-${p.id}`} filter="url(#obNeonGlow)">
                  <path
                    d={p.d}
                    fill="none"
                    stroke={strokeCol}
                    strokeWidth="3.2"
                    strokeOpacity="0.98"
                  />
                  <path
                    d={p.d}
                    fill="none"
                    stroke="#ffffff"
                    strokeWidth="1.5"
                    strokeOpacity="0.92"
                    className="neural-flow-active"
                  />
                  {p.stage !== 'gate-bridge' && (
                    <>
                      <circle cx={p.x1} cy={p.y1} r="3.4" fill="#ffffff" />
                      <circle cx={p.x2} cy={p.y2} r="3.4" fill={strokeCol} />
                      <circle r="3.4" fill="#ffffff">
                        <animateMotion dur="1.05s" repeatCount="indefinite" path={p.d} />
                      </circle>
                    </>
                  )}
                </g>
              );
            })}
          </svg>
        )}

        {loadingBoard && !board ? (
          <div className="flex h-[560px] items-center justify-center text-xs text-stone-400">
            <Activity className="h-5 w-5 animate-pulse text-emerald-400 mr-2" />
            Synthesizing stippled neural dome, crescent spine &amp; all equity nodes...
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-3 xl:grid-cols-[1.08fr_1.46fr_1.04fr] items-stretch relative z-20">
            {/* STAGE 1: Far-Left Vertical Rail + Origin + Corner-Floating Sectors + Full-Width Neural Dome & Spine */}
            <div className="relative flex items-stretch min-h-[560px] py-1">
              {/* Far-left Continuous Green/Red Vertical Axis Line */}
              <div className="hidden sm:flex flex-col items-center py-2 w-2.5 shrink-0 z-20">
                <div className="w-[2px] flex-1 bg-gradient-to-b from-emerald-400 via-emerald-500/85 to-emerald-400/35 rounded-full shadow-[0_0_8px_rgba(16,185,129,0.5)]" />
                <div className="h-2 w-2 rounded-full bg-white my-1 shadow-[0_0_8px_#fff]" />
                <div className="w-[2px] flex-1 bg-gradient-to-b from-rose-400/35 via-rose-500/85 to-rose-400 rounded-full shadow-[0_0_8px_rgba(244,63,94,0.5)]" />
              </div>

              {/* Left Origin + Top/Bottom Corner Sector Clusters (Positioned like media_1797587532790_e4d4789a.jpg!) */}
              <div className="relative flex-1 flex items-stretch justify-between pl-1.5 pr-2">
                {/* Left Corner Column: Top Bullish Sectors, Center Origin Anchor, Bottom Bearish Sectors */}
                <div className="w-[44%] flex flex-col justify-between py-1 z-20 pointer-events-auto">
                  {/* Top-Left Bullish Sector Pills */}
                  <div className="space-y-1 pr-2">
                    {bullSectors.map((sec) => renderSectorButton(sec))}
                  </div>

                  {/* Origin Starburst Anchor right next to left axis! */}
                  <div ref={originRef} className="w-3 h-3 self-start -ml-1 my-2 rounded-full" />

                  {/* Bottom-Left Bearish Sector Pills */}
                  <div className="space-y-1 pr-2">
                    {bearSectors.map((sec) => renderSectorButton(sec))}
                  </div>
                </div>

                {/* Right Edge of Stage 1: Tall Collector Boxes & Full-Height Spine */}
                <div className="flex flex-col items-end justify-between py-1 pr-2 z-20">
                  <div
                    ref={bullGateRef}
                    className={`w-11 h-24 rounded-[2px] border relative flex flex-col justify-between p-1 transition ${
                      tracedNode && tracedNode.strength_score >= 0
                        ? 'border-emerald-300 bg-[#072b1d]/85 shadow-[0_0_20px_rgba(52,211,153,0.55)]'
                        : 'border-emerald-400/60 bg-[#041811]/70'
                    }`}
                  >
                    <span className="pointer-events-none absolute -top-1 -left-1 h-2.5 w-2.5 border-t-2 border-l-2 border-emerald-200" />
                    <span className="pointer-events-none absolute -top-1 -right-1 h-2.5 w-2.5 border-t-2 border-r-2 border-emerald-200" />
                    <span className="pointer-events-none absolute -bottom-1 -left-1 h-2.5 w-2.5 border-b-2 border-l-2 border-emerald-200" />
                    <span className="pointer-events-none absolute -bottom-1 -right-1 h-2.5 w-2.5 border-b-2 border-r-2 border-emerald-200" />
                    {Array.from({ length: 12 }).map((_, i) => (
                      <div
                        key={i}
                        style={{ width: `${55 + ((i * 21) % 45)}%` }}
                        className="h-[1.5px] bg-emerald-400/80"
                      />
                    ))}
                  </div>

                  <div
                    ref={bearGateRef}
                    className={`w-11 h-24 rounded-[2px] border relative flex flex-col justify-between p-1 transition ${
                      tracedNode && tracedNode.strength_score < 0
                        ? 'border-rose-300 bg-[#2d0813]/85 shadow-[0_0_20px_rgba(251,113,133,0.55)]'
                        : 'border-rose-400/60 bg-[#1b060c]/70'
                    }`}
                  >
                    <span className="pointer-events-none absolute -top-1 -left-1 h-2.5 w-2.5 border-t-2 border-l-2 border-rose-200" />
                    <span className="pointer-events-none absolute -top-1 -right-1 h-2.5 w-2.5 border-t-2 border-r-2 border-rose-200" />
                    <span className="pointer-events-none absolute -bottom-1 -left-1 h-2.5 w-2.5 border-b-2 border-l-2 border-rose-200" />
                    <span className="pointer-events-none absolute -bottom-1 -right-1 h-2.5 w-2.5 border-b-2 border-r-2 border-rose-200" />
                    {Array.from({ length: 12 }).map((_, i) => (
                      <div
                        key={i}
                        style={{ width: `${55 + ((i * 23) % 45)}%` }}
                        className="h-[1.5px] bg-rose-400/80"
                      />
                    ))}
                  </div>
                </div>
              </div>
            </div>

            {/* STAGE 2: Borderless Classic Stepped 4-Column Matrix */}
            <div className="flex flex-col justify-between gap-2.5">
              <div className="flex-1 grid grid-cols-1 sm:grid-cols-4 gap-1.5 items-stretch">
                <div className="sm:col-span-3 grid grid-cols-2 sm:grid-cols-3 gap-1.5 content-start">
                  {matrixBullSecondary.length > 0 ? (
                    matrixBullSecondary.map((row) => renderCompactTile(row, true))
                  ) : bullRows.length === 0 ? (
                    <div className="col-span-3 flex items-center justify-center py-10 text-xs text-stone-500">
                      No bullish nodes match filter.
                    </div>
                  ) : null}
                </div>
                <div className="sm:col-span-1 flex flex-col justify-between gap-1.5">
                  {featuredBull.map((row) => renderLeaderTile(row, true))}
                </div>
              </div>

              <div
                ref={matrixDividerRef}
                className="h-[1px] w-full bg-gradient-to-r from-white/60 via-white/25 to-white/10"
              />

              <div className="flex-1 grid grid-cols-1 sm:grid-cols-4 gap-1.5 items-stretch">
                <div className="sm:col-span-3 grid grid-cols-2 sm:grid-cols-3 gap-1.5 content-start">
                  {matrixBearSecondary.length > 0 ? (
                    matrixBearSecondary.map((row) => renderCompactTile(row, false))
                  ) : bearRows.length === 0 ? (
                    <div className="col-span-3 flex items-center justify-center py-10 text-xs text-stone-500">
                      No bearish nodes match filter.
                    </div>
                  ) : null}
                </div>
                <div className="sm:col-span-1 flex flex-col justify-between gap-1.5">
                  {featuredBear.map((row) => renderLeaderTile(row, false))}
                </div>
              </div>
            </div>

            {/* STAGE 3: Featured BULL (Top 3) & BEAR (Bottom 3) Output Cards */}
            <div className="flex flex-col justify-between gap-2">
              <div className="space-y-2">
                {featuredBull.map((row) => renderFeaturedSetupCard(row, true))}
              </div>
              <div className="space-y-2">
                {featuredBear.map((row) => renderFeaturedSetupCard(row, false))}
              </div>
            </div>
          </div>
        )}

        {/* Bottom Status Bar */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2 text-[10px] font-mono text-stone-400 relative z-20">
          {tracedNode ? (
            <div className="flex flex-wrap items-center gap-1.5 text-stone-200">
              <span
                className={`h-2 w-2 rounded-full ${
                  tracedNode.strength_score >= 0
                    ? 'bg-emerald-400 shadow-[0_0_8px_#4ade80]'
                    : 'bg-rose-400 shadow-[0_0_8px_#fb7185]'
                }`}
              />
              <span className="text-stone-400">TRACING FLOW:</span>
              <span className="text-amber-300">{tracedNode.sector}</span>
              <span className="text-stone-500">&rarr;</span>
              <span className="font-bold text-white">
                {tracedNode.ticker.replace('.NS', '').replace('.BO', '')}
              </span>
              <span className="text-stone-400">
                ({formatPrice(tracedNode.last_close, tracedNode.ticker, tracedNode.currency_symbol)},{' '}
                {tracedNode.change_1d_pct >= 0 ? '+' : ''}
                {tracedNode.change_1d_pct.toFixed(2)}%, CONV {tracedNode.conviction_pct ?? 75}%)
              </span>
            </div>
          ) : hoveredSector ? (
            <div className="flex items-center gap-2 text-stone-200">
              <span className="h-2 w-2 rounded-full bg-amber-400" />
              <span>
                SECTOR CLUSTER: <strong className="text-amber-300">{hoveredSector}</strong>
              </span>
            </div>
          ) : (
            <span>
              Hover any sector, node tile, or BULL/BEAR card to trace its flow path. Click any node
              for unlocked levels &amp; chart.
            </span>
          )}
          <span className="text-stone-500">
            {allVisibleNodes.length} / {board?.total_scanned ?? allVisibleNodes.length} nodes visible
          </span>
        </div>
      </div>

      {/* Bottom-Right Live Update Countdown Badge */}
      <div className="flex justify-end">
        <button
          type="button"
          onClick={() => fetchBoard(true)}
          className="inline-flex items-center gap-2 rounded-full border border-[#222836] bg-[#0b0e14] px-3.5 py-1.5 text-[11px] font-mono text-stone-300 shadow-lg hover:border-amber-400/50 transition"
        >
          <span
            className={`h-2 w-2 rounded-full ${
              loadingBoard ? 'animate-ping bg-emerald-400' : 'bg-amber-400'
            }`}
          />
          {loadingBoard ? 'Scanning live nodes...' : `Waiting for the next update... (${countdown}s)`}
        </button>
      </div>

      {/* Unlocked Floating Node Inspector Card */}
      {inspectedNode && !showFullModal && (
        <OrderBlockNodeInspector
          node={inspectedNode}
          chart={popupChart}
          chartLoading={popupLoading}
          onClose={() => setInspectedTicker(null)}
          onStepNode={handleStepNode}
          onOpenFullModal={() => setShowFullModal(true)}
          onOpenDeepAnalysis={(sym) => {
            setInspectedTicker(null);
            onOpenDeepAnalysis?.(sym);
          }}
        />
      )}

      {/* Full-Screen SMC Order Block Candlestick Chart Modal */}
      {inspectedTicker && showFullModal && (
        <OrderBlockChartModal
          chart={popupChart}
          loading={popupLoading}
          prediction={prediction}
          onClose={() => setShowFullModal(false)}
          onOpenDeepAnalysis={(sym) => {
            setShowFullModal(false);
            setInspectedTicker(null);
            onOpenDeepAnalysis?.(sym);
          }}
        />
      )}
    </div>
  );
};
