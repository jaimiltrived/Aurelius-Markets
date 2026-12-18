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
