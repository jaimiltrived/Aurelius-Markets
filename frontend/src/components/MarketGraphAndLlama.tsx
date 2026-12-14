import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Bot, Camera, CheckCircle2, Layers, Send, Sparkles, Terminal, WifiOff } from 'lucide-react';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type {
  LlamaAnalysisResponse,
  LlamaStatusResponse,
  MarketOverviewResponse,
} from '../types';
import { formatPrice, getCurrencySymbol } from '../utils/currency';
import { ResearchAnalystTerminal } from './ResearchAnalystTerminal';

interface Props {
  ticker: string;
  market: MarketOverviewResponse | null;
}

const QUICK_QUESTIONS = [
  'Evaluate breakout vs. breakdown probability tomorrow',
  'Explain any conflict between TreeSHAP drivers and HMM regime',
  'Is current drift affecting signal reliability?',
];

function renderFormattedInline(text: string): React.ReactNode[] {
  // Split on **bold**, `code`, and *italic*
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*|\bBULLISH\b|\bBEARISH\b|\bDRIFT_DETECTED\b|\bHEALTHY\b)/g);
  return parts.map((part, i) => {
    if (!part) return null;
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={i} className="font-semibold text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={i}
          className="mx-0.5 rounded bg-slate-800/90 border border-slate-700/70 px-1.5 py-0.5 font-mono text-[11px] text-sky-300"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith('*') && part.endsWith('*')) {
      return (
        <em key={i} className="italic text-slate-300">
          {part.slice(1, -1)}
        </em>
      );
    }
    if (part === 'BULLISH' || part === 'HEALTHY') {
      return (
        <span
          key={i}
          className="inline-block rounded bg-emerald-500/15 border border-emerald-500/30 px-1.5 py-0.5 font-mono text-[10px] font-bold text-emerald-400"
        >
          {part}
        </span>
      );
    }
    if (part === 'BEARISH' || part === 'DRIFT_DETECTED') {
      return (
        <span
          key={i}
          className="inline-block rounded bg-rose-500/15 border border-rose-500/30 px-1.5 py-0.5 font-mono text-[10px] font-bold text-rose-400"
        >
          {part}
        </span>
      );
    }
    return <React.Fragment key={i}>{part}</React.Fragment>;
  });
}

interface ParsedSection {
  title: string;
  lines: string[];
}

function parseMemoSections(markdown: string): ParsedSection[] {
  const rawLines = markdown.split(/\r?\n/);
  const sections: ParsedSection[] = [];
  let current: ParsedSection = { title: 'Executive Graph & Signal Synthesis', lines: [] };

  for (const raw of rawLines) {
    const line = raw.trim();
    if (!line) continue;
    const headingMatch = line.match(/^#{1,4}\s+(.*)$/);
    if (headingMatch) {
      if (current.lines.length > 0) sections.push(current);
      current = { title: headingMatch[1].trim(), lines: [] };
    } else {
      current.lines.push(line);
    }
  }
  if (current.lines.length > 0) sections.push(current);
  return sections;
}

export const MarketGraphAndLlama: React.FC<Props> = ({ ticker, market }) => {
  const chartWrapRef = useRef<HTMLDivElement>(null);
  const [llamaStatus, setLlamaStatus] = useState<LlamaStatusResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState('llama3.2-vision');
  const [ollamaUrl, setOllamaUrl] = useState('http://127.0.0.1:11434');
  const [question, setQuestion] = useState('');
  const [analyzing, setAnalyzing] = useState(false);
  const [analysis, setAnalysis] = useState<LlamaAnalysisResponse | null>(null);
  const ccy = getCurrencySymbol(ticker);

  const chartSeries = useMemo(() => {
    if (!market) return [];
    const prices = market.prices;
    return prices.map((p, idx) => {
      const slice20 = prices.slice(Math.max(0, idx - 19), idx + 1);
      const slice50 = prices.slice(Math.max(0, idx - 49), idx + 1);
      const sma20 = slice20.reduce((acc, x) => acc + x.close, 0) / slice20.length;
      const sma50 = slice50.reduce((acc, x) => acc + x.close, 0) / slice50.length;
      return {
        ...p,
        sma20: Number(sma20.toFixed(2)),
        sma50: Number(sma50.toFixed(2)),
      };
    });
  }, [market]);

  const parsedSections = useMemo(
    () => (analysis ? parseMemoSections(analysis.analysis_markdown) : []),
    [analysis]
  );

  const captureChartAsPngBase64 = useCallback(async (): Promise<string | undefined> => {
    const svg = chartWrapRef.current?.querySelector('svg');
    if (!svg) return undefined;
    try {
      const serializer = new XMLSerializer();
      const svgStr = serializer.serializeToString(svg);
      const blob = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const img = new Image();
      const pngBase64 = await new Promise<string>((resolve, reject) => {
        img.onload = () => {
          const canvas = document.createElement('canvas');
          canvas.width = svg.clientWidth || 800;
          canvas.height = svg.clientHeight || 320;
          const ctx = canvas.getContext('2d');
          if (!ctx) {
            reject(new Error('No 2d context'));
            return;
          }
          ctx.fillStyle = '#0f172a';
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(img, 0, 0);
          resolve(canvas.toDataURL('image/png'));
          URL.revokeObjectURL(url);
        };
        img.onerror = (e) => reject(e);
        img.src = url;
      });
      return pngBase64;
    } catch {
      return undefined;
    }
  }, []);

  const runAnalysis = useCallback(
    async (customQuestion?: string) => {
      setAnalyzing(true);
      try {
        const [status, b64] = await Promise.all([
          api.getLlamaStatus(ollamaUrl).catch(() => null),
          captureChartAsPngBase64(),
        ]);
        if (status) setLlamaStatus(status);
        const res = await api.analyzeGraphWithLlama({
          ticker,
          question: customQuestion || undefined,
          chart_image_base64: b64,
          model_name: selectedModel,
          ollama_url: ollamaUrl,
        });
        setAnalysis(res);
      } finally {
        setAnalyzing(false);
      }
    },
    [ticker, ollamaUrl, selectedModel, captureChartAsPngBase64]
  );

  useEffect(() => {
    api
      .getLlamaStatus(ollamaUrl)
      .then((st) => {
        setLlamaStatus(st);
        if (st.connected && st.recommended_model) {
          setSelectedModel(st.recommended_model);
        }
      })
      .catch(() => {});
    runAnalysis();
  }, [ticker]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleAsk = (e: React.FormEvent) => {
    e.preventDefault();
    runAnalysis(question);
  };

  return (
    <div className="space-y-6">
      {/* Milestone 6: Evidence-Grounded AI Financial Research Terminal */}
      <ResearchAnalystTerminal ticker={ticker} />

      {/* Market Price + SMA20 + SMA50 Graph */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-sm font-semibold text-white">
              {ticker} Technical Price Chart — SMA-20 / SMA-50 &amp; Channel Levels (180 Sessions)
            </h3>
            <p className="text-xs text-slate-400">
              Captured directly as visual PNG + quantitative geometry for Llama Multimodal Graph Study
            </p>
          </div>
          {market && (
            <span className="rounded-full border border-slate-700 bg-slate-800 px-3 py-1 text-xs font-mono text-slate-300">
              Regime: {market.current_regime.label}
            </span>
          )}
        </div>

        <div ref={chartWrapRef} className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartSeries} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
              <defs>
                <linearGradient id="priceArea" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.28} />
                  <stop offset="95%" stopColor="#38bdf8" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="date" tick={{ fill: '#94a3b8', fontSize: 11 }} minTickGap={35} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={['auto', 'auto']} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }} />
              {analysis?.chart_geometry?.resistance_20d && (
                <ReferenceLine
                  y={Number(analysis.chart_geometry.resistance_20d)}
                  stroke="#f43f5e"
                  strokeDasharray="4 4"
                  strokeOpacity={0.7}
                />
              )}
              {analysis?.chart_geometry?.support_20d && (
                <ReferenceLine
                  y={Number(analysis.chart_geometry.support_20d)}
                  stroke="#10b981"
                  strokeDasharray="4 4"
                  strokeOpacity={0.7}
                />
              )}
              <Area
                type="monotone"
                dataKey="close"
                stroke="#38bdf8"
                strokeWidth={2}
                fill="url(#priceArea)"
                name={`Close (${ccy})`}
              />
              <Line
                type="monotone"
                dataKey="sma20"
                stroke="#f59e0b"
                strokeWidth={1.6}
                dot={false}
                name={`SMA-20 (${ccy})`}
              />
              <Line
                type="monotone"
                dataKey="sma50"
                stroke="#a78bfa"
                strokeWidth={1.5}
                dot={false}
                name={`SMA-50 (${ccy})`}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Llama Graph Analyst Card */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-violet-500/15 border border-violet-500/30">
              <Bot className="h-5 w-5 text-violet-400" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white">
                Llama Multimodal Graph &amp; Signal Analyst
              </h3>
              <p className="text-xs text-slate-400">
                Synthesizes visual chart + 50Y trend + News + Book Logic + TreeSHAP + MLOps telemetry
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-medium ${
                llamaStatus?.connected
                  ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-400'
                  : 'border-amber-500/30 bg-amber-500/15 text-amber-300'
              }`}
            >
              {llamaStatus?.connected ? (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5" /> Ollama Connected ({selectedModel})
                </>
              ) : (
                <>
                  <WifiOff className="h-3.5 w-3.5" /> Quant Synthesis Mode (Ollama Offline)
                </>
              )}
            </span>

            <input
              type="text"
              value={ollamaUrl}
              onChange={(e) => setOllamaUrl(e.target.value)}
              className="w-40 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-300"
              title="Ollama Base URL"
            />
            <input
              type="text"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="w-32 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-300"
              title="Llama Model Name (e.g. llama3.2-vision, llama3.2)"
            />
          </div>
        </div>

        {/* Geometry Quick Chips */}
        {analysis?.chart_geometry && (
          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-5">
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
              <span className="text-slate-500">20d Support</span>
              <p className="mt-0.5 text-base font-mono font-semibold text-emerald-400">
                {formatPrice(Number(analysis.chart_geometry.support_20d), ticker)}
              </p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
              <span className="text-slate-500">20d Resistance</span>
              <p className="mt-0.5 text-base font-mono font-semibold text-rose-400">
                {formatPrice(Number(analysis.chart_geometry.resistance_20d), ticker)}
              </p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
              <span className="text-slate-500">20d Slope / Day</span>
              <p className="mt-0.5 text-base font-mono font-semibold text-slate-100">
                {Number(analysis.chart_geometry.slope_20d_pct_per_day) >= 0 ? '+' : ''}
                {analysis.chart_geometry.slope_20d_pct_per_day}%
              </p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
              <span className="text-slate-500">BB Bandwidth</span>
              <p className="mt-0.5 text-base font-mono font-semibold text-sky-400">
                {analysis.chart_geometry.bollinger_bandwidth_pct}%
              </p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
              <span className="text-slate-500">Vol Ratio (5d/60d)</span>
              <p className="mt-0.5 text-base font-mono font-semibold text-slate-100">
                {analysis.chart_geometry.volume_ratio_5d_vs_60d}x
              </p>
            </div>
          </div>
        )}

        {/* Ask Llama Form + Quick Prompts */}
        <div className="space-y-2.5">
          <form onSubmit={handleAsk} className="flex flex-wrap gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={`Ask Llama about ${ticker}'s chart pattern, regime risk, or SHAP drivers...`}
              className="flex-1 min-w-[240px] rounded-lg border border-slate-800 bg-slate-950 px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-violet-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={analyzing}
              className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-4 py-2 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-50 transition"
            >
              {analyzing ? (
                <>
                  <Sparkles className="h-3.5 w-3.5 animate-spin" /> Studying Graph...
                </>
              ) : (
                <>
                  <Camera className="h-3.5 w-3.5" />
                  <Send className="h-3.5 w-3.5" /> Study Graph with Llama
                </>
              )}
            </button>
          </form>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-slate-500 mr-1">Quick prompts:</span>
            {QUICK_QUESTIONS.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => {
                  setQuestion(q);
                  runAnalysis(q);
                }}
                className="rounded-full border border-slate-800 bg-slate-950/70 px-2.5 py-1 text-[11px] text-slate-400 hover:border-violet-500/40 hover:text-violet-300 transition"
              >
                {q}
              </button>
            ))}
          </div>
        </div>

        {/* Clean Formatted Research Memo Cards */}
        {analysis && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/80 px-3.5 py-2 text-[11px] font-mono text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-violet-400" />
                Engine: <strong className="text-slate-200">{analysis.mode}</strong>
              </span>
              <span>
                Model: <strong className="text-violet-300">{analysis.model_used}</strong>
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {parsedSections.map((sec, idx) => (
                <div
                  key={idx}
                  className={`rounded-xl border border-slate-800/90 bg-slate-950/60 p-4 space-y-2.5 ${
                    parsedSections.length % 2 === 1 && idx === parsedSections.length - 1
                      ? 'lg:col-span-2'
                      : ''
                  }`}
                >
                  <div className="flex items-center gap-2 border-b border-slate-800/80 pb-2">
                    <span className="flex h-5 w-5 items-center justify-center rounded-md bg-violet-500/15 border border-violet-500/30 font-mono text-[10px] font-bold text-violet-300">
                      {idx + 1}
                    </span>
                    <h4 className="text-xs font-semibold tracking-wide text-white">
                      {sec.title.replace(/^\d+\.\s*/, '')}
                    </h4>
                  </div>

                  <ul className="space-y-2 text-xs leading-relaxed text-slate-300">
                    {sec.lines.map((line, lIdx) => {
                      const isBullet = line.startsWith('- ') || line.startsWith('* ');
                      const clean = isBullet ? line.slice(2) : line;
                      const isBullLine = clean.includes('BULLISH');
                      const isBearLine = clean.includes('BEARISH') || clean.includes('DRIFT_DETECTED');
                      return (
                        <li key={lIdx} className="flex items-start gap-2">
                          {isBullet && (
                            <span
                              className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${
                                isBullLine
                                  ? 'bg-emerald-400'
                                  : isBearLine
                                    ? 'bg-rose-400'
                                    : 'bg-sky-400'
                              }`}
                            />
                          )}
                          <span>{renderFormattedInline(clean)}</span>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </div>
          </div>
        )}

        {!llamaStatus?.connected && (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/50 px-3.5 py-2.5 text-[11px] text-slate-400">
            <Terminal className="h-3.5 w-3.5 text-violet-400 shrink-0" />
            <span>To enable live local multimodal Llama Vision chart reading, install Ollama and run:</span>
            <code className="rounded bg-slate-800 px-2 py-0.5 font-mono text-violet-300">
              ollama pull llama3.2-vision
            </code>
          </div>
        )}
      </div>
    </div>
  );
};
