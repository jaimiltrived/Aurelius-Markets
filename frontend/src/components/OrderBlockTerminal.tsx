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
