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
