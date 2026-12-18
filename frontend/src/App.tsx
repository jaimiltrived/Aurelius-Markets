import React, { useCallback, useEffect, useRef, useState } from 'react';
import { BarChart3, BookOpen, Bot, CandlestickChart, Compass, Cpu, Database, Download, Flame, Globe2, Landmark, Layers, Lock, RefreshCw, Search, Activity } from 'lucide-react';
import { api } from './services/api';
import type {
  AuditTrailItem,
  BacktestResponse,
  DeepIntelligenceResponse,
  FeatureDriftResponse,
  MarketOverviewResponse,
  MarketScreenerResponse,
  PredictionResponse,
  RegistryEntry,
  SymbolSearchResult,
  TelemetryResponse,
  V3TerminalResponse,
} from './types';
import { formatPrice } from './utils/currency';
import { PredictionGauge } from './components/PredictionGauge';
import { RegimeBanner } from './components/RegimeBanner';
import { TomorrowFactsCard } from './components/TomorrowFactsCard';
import { PositionSizerCard } from './components/PositionSizerCard';
import { DeepIntelligencePanel } from './components/DeepIntelligencePanel';
import { MarketScreenerPanel } from './components/MarketScreenerPanel';
import { V3ResearchTerminal } from './components/V3ResearchTerminal';
import { ShapWaterfall } from './components/ShapWaterfall';
import { CalibrationAndDrift } from './components/CalibrationAndDrift';
import { BacktestChart } from './components/BacktestChart';
import { AuditTrailTable } from './components/AuditTrailTable';
import { MarketGraphAndLlama } from './components/MarketGraphAndLlama';
import { MLOpsStudio } from './components/MLOpsStudio';
import { UniversalPredictorPanel } from './components/UniversalPredictorPanel';
import { DigitalTwinPanel } from './components/DigitalTwinPanel';
import { DataObservatoryPanel } from './components/DataObservatoryPanel';
import { BacktestingLabPanel } from './components/BacktestingLabPanel';
import { OrderBlockTerminal } from './components/OrderBlockTerminal';
import { OrderBlockJournal } from './components/OrderBlockJournal';

const PRESET_TICKERS = [
  { symbol: 'SPY', label: 'SPY ($)' },
  { symbol: 'QQQ', label: 'QQQ ($)' },
  { symbol: 'NVDA', label: 'NVDA ($)' },
  { symbol: 'TSLA', label: 'TSLA ($)' },
  { symbol: '^GSPC', label: 'S&P 500 ($)' },
  { symbol: 'RELIANCE.NS', label: 'RELIANCE (₹)' },
  { symbol: 'TCS.NS', label: 'TCS (₹)' },
  { symbol: '^NSEI', label: 'NIFTY 50 (₹)' },
  { symbol: '^BSESN', label: 'SENSEX (₹)' },
];
type TabId = 'overview' | 'universal' | 'twin' | 'backtesting' | 'v3' | 'screener' | 'deep' | 'llama' | 'mlops' | 'observatory';

export function App() {
  const [ticker, setTicker] = useState('SPY');
  const [inputTicker, setInputTicker] = useState('SPY');
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [loading, setLoading] = useState(true);
  const [retraining, setRetraining] = useState(false);
  const [settling, setSettling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [backtest, setBacktest] = useState<BacktestResponse | null>(null);
  const [auditItems, setAuditItems] = useState<AuditTrailItem[]>([]);
  const [market, setMarket] = useState<MarketOverviewResponse | null>(null);
  const [registry, setRegistry] = useState<RegistryEntry[]>([]);
  const [drift, setDrift] = useState<FeatureDriftResponse | null>(null);
  const [deepIntel, setDeepIntel] = useState<DeepIntelligenceResponse | null>(null);
  const [v3Terminal, setV3Terminal] = useState<V3TerminalResponse | null>(null);
  const [screener, setScreener] = useState<MarketScreenerResponse | null>(null);
  const [screenerLoading, setScreenerLoading] = useState(false);
  const [searchResults, setSearchResults] = useState<SymbolSearchResult[]>([]);
  const [searchOpen, setSearchOpen] = useState(false);
  const [resolvingSearch, setResolvingSearch] = useState(false);
  const [overviewSection, setOverviewSection] = useState<'all' | 'boards_journal' | 'ml_quant'>('all');
  const searchContainerRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (searchContainerRef.current && !searchContainerRef.current.contains(e.target as Node)) {
        setSearchOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        searchInputRef.current?.focus();
        setSearchOpen(true);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  useEffect(() => {
    const q = inputTicker.trim();
    if (!searchOpen || q.length < 1) {
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const res = await api.searchSymbols(q, 8);
        if (!cancelled) {
          setSearchResults(res.results);
        }
      } catch {
        if (!cancelled) {
          setSearchResults([]);
        }
      }
    }, 200);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [inputTicker, searchOpen]);

  const loadScreener = useCallback(async (refresh = false) => {
    setScreenerLoading(true);
    try {
      const sc = await api.getScreener(refresh);
      setScreener(sc);
    } catch {
      // keep existing screener if refresh fails
    } finally {
      setScreenerLoading(false);
    }
  }, []);

  useEffect(() => {
    loadScreener(false);
  }, [loadScreener]);

  const loadAll = useCallback(async (sym: string) => {
    setLoading(true);
    setError(null);
    try {
      const [pred, tel, bt, audit, mkt, reg, drf] = await Promise.all([
        api.getPrediction(sym),
        api.getTelemetry(sym),
        api.getBacktest(sym),
        api.getAuditTrail(sym),
        api.getMarketOverview(sym),
        api.getRegistry(sym),
        api.getFeatureDrift(sym),
      ]);
      setPrediction(pred);
      setTelemetry(tel);
      setBacktest(bt);
      setAuditItems(audit);
      setMarket(mkt);
      setRegistry(reg);
      setDrift(drf);
      setLoading(false);

      // Defer heavy secondary tabs so overview paints immediately without spiking CPU
      Promise.all([
        api.getDeepIntelligence(sym).catch(() => null),
        api.getV3Terminal(sym).catch(() => null),
      ]).then(([deep, v3]) => {
        if (deep) setDeepIntel(deep);
        if (v3) setV3Terminal(v3);
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load market intelligence.');
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll(ticker);
  }, [ticker, loadAll]);

  const selectTicker = useCallback((sym: string) => {
    const normalized = sym.trim().toUpperCase();
    if (!normalized) return;
    setInputTicker(normalized);
    setTicker(normalized);
    setSearchOpen(false);
    setActiveTab((prev) => (prev === 'screener' ? 'overview' : prev));
  }, []);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    const raw = inputTicker.trim();
    if (!raw) return;
    setResolvingSearch(true);
    try {
      const res = await api.searchSymbols(raw, 5);
      const target = res.resolved_ticker || res.results[0]?.symbol || raw.toUpperCase();
      selectTicker(target);
    } catch {
      selectTicker(raw);
    } finally {
      setResolvingSearch(false);
    }
  };

  const handleRetrain = async () => {
    setRetraining(true);
    try {
      await api.retrainModel(ticker);
      await loadAll(ticker);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Retrain failed');
    } finally {
      setRetraining(false);
    }
  };

  const handleSettle = async () => {
    setSettling(true);
    setError(null);
    try {
      await api.settlePending(ticker);
      const audit = await api.getAuditTrail(ticker);
      setAuditItems(audit);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to settle pending predictions');
    } finally {
      setSettling(false);
    }
  };

  const handleExportMemo = () => {
    if (!prediction) return;
    const f = prediction.tomorrow_facts;
    const ccy = prediction.currency_symbol || '$';
    const cutoff = prediction.data_cutoff_timestamp.slice(0, 10);
    const lines = [
      `# Aurelius Markets — Quantitative Research Memo (${prediction.ticker})`,
      ``,
      `- **Generated:** ${new Date().toISOString()}`,
      `- **Data Cutoff:** ${cutoff} | **Target Session:** ${prediction.target_date.slice(0, 10)}`,
      `- **Model Version:** ${prediction.model_version} | **Dataset SHA:** ${prediction.dataset_hash}`,
      `- **Exchange / Currency:** ${prediction.exchange || 'US'} (${ccy})`,
      ``,
      `## 1. Next-Day Forecast & Regime`,
      `- **Signal:** ${prediction.signal_label} (**${(prediction.calibrated_probability * 100).toFixed(1)}%** calibrated, raw ${(prediction.raw_probability * 100).toFixed(1)}%)`,
      `- **HMM Regime:** ${prediction.regime.label} (${(prediction.regime.confidence * 100).toFixed(1)}% posterior)`,
      `- **Last Close:** ${formatPrice(prediction.last_close, prediction.ticker, ccy)}`,
      f ? `- **Tomorrow High / Median / Low:** ${formatPrice(f.predicted_high_price, prediction.ticker, ccy)} / ${formatPrice(f.expected_median_price, prediction.ticker, ccy)} / ${formatPrice(f.predicted_low_price, prediction.ticker, ccy)}` : '',
      f && f.pivot_point ? `- **Floor Pivot:** ${formatPrice(f.pivot_point, prediction.ticker, ccy)} | **Risk/Reward:** ${f.risk_reward_ratio?.toFixed(2) ?? '1.00'}x` : '',
      ``,
      `## 2. Top TreeSHAP Causal Drivers`,
      ...prediction.top_drivers.slice(0, 6).map((d) => `- **${d.label}**: ${d.shap_value >= 0 ? '+' : ''}${d.shap_value.toFixed(3)} log-odds (${d.impact.toUpperCase()})`),
      ``,
      v3Terminal ? `## 3. Conformal & Institutional Risk` : '',
      v3Terminal ? `- **80% Conformal Range:** ${formatPrice(v3Terminal.uncertainty.conformal_low_price, prediction.ticker, ccy)} – ${formatPrice(v3Terminal.uncertainty.conformal_high_price, prediction.ticker, ccy)}` : '',
      v3Terminal ? `- **Daily VaR (95%) / ES (95%):** ${v3Terminal.risk_profile.var_95_daily_pct.toFixed(2)}% / ${v3Terminal.risk_profile.expected_shortfall_95_pct.toFixed(2)}%` : '',
      ``,
      `*Audit ID: ${prediction.prediction_id} — Aurelius Markets Research Terminal*`,
    ].filter(Boolean);

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Aurelius_${prediction.ticker.replace(/[^A-Za-z0-9._-]/g, '_')}_${cutoff}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const railItems: Array<{ id: TabId; label: string; icon: React.ReactNode }> = [
    { id: 'overview', label: 'OrderBlock Terminal', icon: <CandlestickChart className="h-4 w-4" /> },
    { id: 'universal', label: 'Universal Multi-Horizon', icon: <Globe2 className="h-4 w-4" /> },
    { id: 'twin', label: 'Future Simulation', icon: <Cpu className="h-4 w-4" /> },
    { id: 'backtesting', label: 'Backtesting Lab', icon: <Activity className="h-4 w-4" /> },
    { id: 'v3', label: 'v3.0 Quant & Risk Lab', icon: <Compass className="h-4 w-4" /> },
    { id: 'screener', label: 'Top Trending & Volume', icon: <Flame className="h-4 w-4" /> },
    { id: 'deep', label: '50Y Graph & Book Logic', icon: <BookOpen className="h-4 w-4" /> },
    { id: 'llama', label: 'Llama Graph Analyst', icon: <Bot className="h-4 w-4" /> },
    { id: 'mlops', label: 'MLOps & Drift Studio', icon: <Layers className="h-4 w-4" /> },
    { id: 'observatory', label: 'Data Observatory', icon: <Database className="h-4 w-4" /> },
  ];

  return (
    <div className="min-h-screen bg-[#06080d] text-[#eae6dc] flex">
      {/* Slim Left OrderBlock Icon Sidebar */}
      <aside className="hidden md:flex w-14 shrink-0 flex-col items-center justify-between border-r border-[#161a24] bg-[#07090e] py-4 sticky top-0 h-screen z-30">
        <div className="flex flex-col items-center gap-3 w-full">
          {/* Top Brand Glyph (stacked crimson/emerald/gold bars) */}
          <button
            type="button"
            onClick={() => setActiveTab('overview')}
            title="Aurelius x OrderBlock"
            className="flex h-9 w-9 flex-col items-center justify-center gap-1 rounded-lg hover:bg-[#131823] transition"
          >
            <span className="h-1 w-4 rounded-full bg-rose-500" />
            <span className="h-1 w-5 rounded-full bg-emerald-400" />
            <span className="h-1 w-3.5 rounded-full bg-amber-400" />
          </button>

          <div className="h-px w-7 bg-[#171c28] my-1" />

          <nav className="flex flex-col items-center gap-1.5 w-full px-2">
            {railItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={`rail-${item.id}`}
                  type="button"
                  title={item.label}
                  onClick={() => setActiveTab(item.id)}
                  className={`flex h-9 w-9 items-center justify-center rounded-lg border transition ${
                    active
                      ? 'border-emerald-500/40 bg-[#111926] text-emerald-300 shadow-inner'
                      : 'border-transparent text-stone-500 hover:bg-[#11151f] hover:text-stone-200'
                  }`}
                >
                  {item.icon}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex flex-col items-center gap-3">
          <button
            type="button"
            onClick={() => setActiveTab('mlops')}
            title="MLOps RBAC Guard & Registry Active"
            className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-600/90 text-white shadow-lg shadow-violet-600/20 hover:bg-violet-500 transition"
          >
            <Lock className="h-4 w-4" />
          </button>
          <span
            title="Autonomous Daemon & Live Engine Ready"
            className="flex h-6 w-6 items-center justify-center rounded-full border border-emerald-500/30 bg-emerald-500/10"
          >
            <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
          </span>
          <div className="flex h-7 w-7 items-center justify-center rounded-full bg-emerald-500/20 border border-emerald-500/40 text-[10px] font-bold text-emerald-300">
            A
          </div>
        </div>
      </aside>

      <div className="flex-1 min-w-0 flex flex-col">
      {/* Classic Top Emerald-Gold Rule */}
      <div className="h-[2px] w-full bg-gradient-to-r from-emerald-500/80 via-amber-400/90 to-rose-500/80" />

      {/* Top Navigation Masthead */}
      <header className="sticky top-0 z-20 border-b border-[#181d28] bg-[#07090e]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
          <div className="flex items-center gap-4 flex-1 min-w-[260px]">
            <div className="hidden sm:flex items-center gap-2.5 shrink-0">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald-500/35 bg-emerald-500/10">
                <Landmark className="h-4 w-4 text-emerald-400" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="font-serif text-base font-bold tracking-tight text-[#f5f2eb]">
                    Aurelius &times; OrderBlock
                  </h1>
                  <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 text-[9px] font-mono uppercase tracking-widest text-emerald-300">
                    v3.3
                  </span>
                </div>
              </div>
            </div>

            {/* Clean Command Search Box with Ctrl K shortcut */}
            <div ref={searchContainerRef} className="relative flex-1 max-w-md">
              <form onSubmit={handleSearch} className="flex items-center">
                <div className="relative flex-1">
                  <Search className="absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-stone-500" />
                  <input
                    ref={searchInputRef}
                    type="text"
                    value={inputTicker}
                    onFocus={() => setSearchOpen(true)}
                    onChange={(e) => {
                      setInputTicker(e.target.value);
                      setSearchOpen(true);
                    }}
                    placeholder="Search stocks (Reliance, Nifty, NVDA)..."
                    className="w-full rounded-l-lg border border-[#222836] bg-[#0d1118] py-1.5 pl-9 pr-14 text-xs text-[#f5f2eb] placeholder-stone-500 focus:border-emerald-400/60 focus:outline-none"
                  />
                  <kbd className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 rounded border border-[#2b3244] bg-[#141923] px-1.5 py-0.5 text-[9px] font-mono text-stone-400">
                    Ctrl K
                  </kbd>
                </div>
                <button
                  type="submit"
                  disabled={resolvingSearch}
                  className="rounded-r-lg border border-l-0 border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50 transition"
                >
                  {resolvingSearch ? '...' : 'Go'}
                </button>
              </form>

              {searchOpen && searchResults.length > 0 && (
                <div className="absolute left-0 mt-1.5 w-80 sm:w-96 rounded-xl border border-slate-700/90 bg-slate-900/95 p-1.5 shadow-2xl backdrop-blur z-50">
                  <div className="px-2.5 py-1 text-[10px] font-medium uppercase tracking-wider text-slate-500">
                    Global &amp; Indian Market Search — Predict Anything
                  </div>
                  <div className="max-h-72 overflow-y-auto divide-y divide-slate-800/70">
                    {searchResults.map((item) => (
                      <button
                        key={item.symbol}
                        type="button"
                        onClick={() => selectTicker(item.symbol)}
                        className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-xs hover:bg-slate-800/80 transition"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="font-mono font-semibold text-white">{item.symbol}</span>
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                item.exchange === 'INDIA'
                                  ? 'bg-amber-500/15 text-amber-300'
                                  : 'bg-sky-500/15 text-sky-300'
                              }`}
                            >
                              {item.exchange} &middot; {item.currency_symbol}
                            </span>
                          </div>
                          <p className="truncate text-[11px] text-slate-400">{item.name}</p>
                        </div>
                        <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-mono text-slate-300">
                          {item.type}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="hidden 2xl:flex items-center gap-0.5 rounded border border-[#1e2432] bg-[#0d1118] p-0.5">
              {PRESET_TICKERS.map((t) => (
                <button
                  key={t.symbol}
                  onClick={() => {
                    setInputTicker(t.symbol);
                    setTicker(t.symbol);
                  }}
                  title={t.symbol}
                  className={`rounded-sm px-2 py-1 text-[10px] font-mono font-medium transition ${
                    ticker === t.symbol
                      ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40'
                      : 'text-stone-400 hover:text-stone-200 border border-transparent'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            <button
              onClick={handleRetrain}
              disabled={retraining || loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#252c3b] bg-[#0d1118] px-2.5 py-1.5 text-xs font-medium text-stone-200 hover:border-emerald-500/50 hover:text-emerald-200 disabled:opacity-50 transition"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${retraining ? 'animate-spin' : ''}`} />
              {retraining ? 'Training...' : 'Retrain'}
            </button>

            <button
              type="button"
              onClick={handleExportMemo}
              disabled={!prediction}
              title="Download quantitative Markdown research report"
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-40 transition"
            >
              <Download className="h-3.5 w-3.5" />
              Memo
            </button>
          </div>
        </div>

        {/* Classic Editorial Sub-Navigation Tabs */}
        <div className="mx-auto flex max-w-7xl overflow-x-auto gap-1 px-4 sm:px-6 border-t border-[#1e2028]">
          <button
            onClick={() => setActiveTab('overview')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'overview'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Activity className="h-3.5 w-3.5" /> OrderBlock &amp; AI Terminal
          </button>
          <button
            onClick={() => setActiveTab('universal')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'universal'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Globe2 className="h-3.5 w-3.5" /> Universal Multi-Horizon
          </button>
          <button
            onClick={() => setActiveTab('twin')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'twin'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Cpu className="h-3.5 w-3.5" /> Future Simulation
          </button>
          <button
            onClick={() => setActiveTab('backtesting')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'backtesting'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Activity className="h-3.5 w-3.5" /> Backtesting Lab
          </button>
          <button
            onClick={() => setActiveTab('v3')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'v3'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Compass className="h-3.5 w-3.5" /> v3.0 Quant &amp; Risk Lab
          </button>
          <button
            onClick={() => setActiveTab('screener')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'screener'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Flame className="h-3.5 w-3.5" /> Top Trending &amp; Volume
          </button>
          <button
            onClick={() => setActiveTab('deep')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'deep'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <BookOpen className="h-3.5 w-3.5" /> 50Y Graph, News &amp; Book Logic
          </button>
          <button
            onClick={() => setActiveTab('llama')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'llama'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Bot className="h-3.5 w-3.5" /> Llama Graph Analyst
          </button>
          <button
            onClick={() => setActiveTab('mlops')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'mlops'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Layers className="h-3.5 w-3.5" /> MLOps &amp; Drift Studio
          </button>
          <button
            onClick={() => setActiveTab('observatory')}
            className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs tracking-wide transition ${
              activeTab === 'observatory'
                ? 'border-amber-400 font-semibold text-amber-200'
                : 'border-transparent font-medium text-stone-400 hover:text-stone-200'
            }`}
          >
            <Database className="h-3.5 w-3.5" /> Data Observatory
          </button>
        </div>

        {/* Live Global & Indian Indices Ticker Tape */}
        {screener && screener.indices_pulse.length > 0 && (
          <div className="border-t border-[#1c1e26] bg-[#0e1015]/95">
            <div className="mx-auto flex max-w-7xl items-center gap-4 overflow-x-auto px-4 py-1.5 sm:px-6 text-[11px] font-mono">
              <span className="shrink-0 uppercase tracking-widest text-[10px] text-amber-400/90 font-semibold">
                Market Pulse
              </span>
              {screener.indices_pulse.map((idx) => (
                <button
                  key={idx.ticker}
                  type="button"
                  onClick={() => selectTicker(idx.ticker)}
                  className={`inline-flex shrink-0 items-center gap-2 rounded px-2 py-0.5 transition hover:bg-stone-800/70 ${
                    ticker === idx.ticker ? 'bg-amber-500/15 text-amber-200' : 'text-stone-300'
                  }`}
                >
                  <span className="font-sans font-medium text-stone-400">{idx.name}</span>
                  <span>{formatPrice(idx.last_close, idx.ticker, idx.currency_symbol)}</span>
                  <span className={idx.change_1d_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                    {idx.change_1d_pct >= 0 ? '+' : ''}
                    {idx.change_1d_pct.toFixed(2)}%
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 space-y-6">
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-300">
            <strong>Error:</strong> {error}
          </div>
        )}

        {loading && (!prediction || prediction.ticker !== ticker) ? (
          <div className="flex flex-col items-center justify-center py-24 text-slate-400">
            <BarChart3 className="h-10 w-10 animate-pulse text-emerald-500 mb-3" />
            <p className="text-sm font-medium">
              Running Purged Walk-Forward Ensemble (XGBoost + HistGB + GRU) &amp; TreeSHAP for {ticker}...
            </p>
          </div>
        ) : (
          prediction && (
            <>
              {activeTab === 'overview' && (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#1d222e] bg-[#0b0e14] px-4 py-2 text-xs">
                    <span className="text-stone-400">
                      Terminal Layout: <strong className="text-stone-200">{ticker}</strong>
                    </span>
                    <div className="flex items-center gap-1.5">
                      {(
                        [
                          ['all', 'Full Terminal (OrderBlock + Journal + AI ML)'],
                          ['boards_journal', 'OrderBlock + Journal Focus'],
                          ['ml_quant', 'AI Forecast & Audit Focus'],
                        ] as const
                      ).map(([mode, lbl]) => (
                        <button
                          key={mode}
                          type="button"
                          onClick={() => setOverviewSection(mode)}
                          className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition ${
                            overviewSection === mode
                              ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-200'
                              : 'border-[#222632] bg-[#11141c] text-stone-400 hover:text-stone-200'
                          }`}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                  </div>

                  {overviewSection !== 'ml_quant' && (
                    <OrderBlockTerminal
                      activeTicker={ticker}
                      prediction={prediction}
                      onSelectTicker={(sym) => {
                        setInputTicker(sym);
                        setTicker(sym);
                      }}
                      onOpenDeepAnalysis={(sym) => {
                        setInputTicker(sym);
                        setTicker(sym);
                        setOverviewSection('ml_quant');
                      }}
                    />
                  )}

                  {overviewSection !== 'ml_quant' && (
                    <OrderBlockJournal activeTicker={ticker} auditItems={auditItems} />
                  )}

                  {overviewSection !== 'boards_journal' && (
                    <>
                      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
                        <div className="lg:col-span-2">
                          <PredictionGauge prediction={prediction} />
                        </div>
                        <div>
                          <RegimeBanner regime={prediction.regime} />
                        </div>
                      </div>

                      <TomorrowFactsCard prediction={prediction} />

                      <PositionSizerCard prediction={prediction} />

                      <ShapWaterfall drivers={prediction.top_drivers} baseValue={prediction.base_value} />

                      {telemetry && <CalibrationAndDrift telemetry={telemetry} />}

                      {backtest && <BacktestChart backtest={backtest} />}

                      <AuditTrailTable
                        items={auditItems}
                        onSettle={handleSettle}
                        settling={settling}
                      />
                    </>
                  )}
                </>
              )}

              {activeTab === 'universal' && <UniversalPredictorPanel defaultTicker={ticker} />}

              {activeTab === 'twin' && <DigitalTwinPanel />}

              {activeTab === 'backtesting' && <BacktestingLabPanel defaultTicker={ticker} />}

              {activeTab === 'v3' && <V3ResearchTerminal data={v3Terminal} />}

              {activeTab === 'screener' && (
                <MarketScreenerPanel
                  screener={screener}
                  loading={screenerLoading}
                  onRefresh={() => loadScreener(true)}
                  onSelectTicker={(sym) => {
                    setInputTicker(sym);
                    setTicker(sym);
                    setActiveTab('overview');
                  }}
                />
              )}

              {activeTab === 'deep' && deepIntel && <DeepIntelligencePanel data={deepIntel} />}

              {activeTab === 'llama' && <MarketGraphAndLlama ticker={ticker} market={market} />}

              {activeTab === 'mlops' && (
                <MLOpsStudio
                  ticker={ticker}
                  registry={registry}
                  drift={drift}
                  onRefresh={() => loadAll(ticker)}
                  onSelectTicker={(sym) => {
                    setInputTicker(sym);
                    setTicker(sym);
                    setActiveTab('overview');
                  }}
                />
              )}

              {activeTab === 'observatory' && <DataObservatoryPanel />}

              <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-[#262933] pt-4 pb-6 text-[11px] font-mono text-stone-500">
                <span>CHAMPION: <strong className="text-stone-300">{prediction.model_version}</strong></span>
                <span>DATASET SHA: <strong className="text-stone-300">{prediction.dataset_hash}</strong></span>
                <span>AUDIT REF: <strong className="text-stone-300">{prediction.prediction_id}</strong></span>
              </footer>
            </>
          )
        )}
      </main>
      </div>
    </div>
  );
}

export default App;
