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
