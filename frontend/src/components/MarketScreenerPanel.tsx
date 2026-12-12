import React, { useMemo, useState } from 'react';
import {
  ArrowUpRight,
  Filter,
  Flame,
  RefreshCw,
  RotateCcw,
  Search,
  TrendingDown,
  TrendingUp,
  Volume2,
} from 'lucide-react';
import type { MarketScreenerResponse, ScreenerSymbol } from '../types';
import { formatPrice } from '../utils/currency';

interface Props {
  screener: MarketScreenerResponse | null;
  loading: boolean;
  onRefresh: () => void;
  onSelectTicker: (ticker: string) => void;
}

type MarketFilter = 'ALL' | 'INDIA' | 'US' | 'INDEX';
type DirectionFilter = 'ALL' | 'GAINERS' | 'LOSERS' | 'ABOVE_SMA20' | 'BELOW_SMA20';
type RsiFilter = 'ALL' | 'OVERSOLD' | 'NEUTRAL' | 'OVERBOUGHT';
type VolumeFilter = 'ALL' | 'SURGE_120' | 'HEAVY_150';
type SortKey = 'trend_score' | 'volume_spike_ratio' | 'change_1d_pct' | 'change_5d_pct' | 'rsi_14' | 'last_close';

export const MarketScreenerPanel: React.FC<Props> = ({
  screener,
  loading,
  onRefresh,
  onSelectTicker,
}) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [marketFilter, setMarketFilter] = useState<MarketFilter>('ALL');
  const [sectorFilter, setSectorFilter] = useState<string>('ALL');
  const [directionFilter, setDirectionFilter] = useState<DirectionFilter>('ALL');
  const [rsiFilter, setRsiFilter] = useState<RsiFilter>('ALL');
  const [volumeFilter, setVolumeFilter] = useState<VolumeFilter>('ALL');
  const [tagFilter, setTagFilter] = useState<string>('ALL');
  const [sortBy, setSortBy] = useState<SortKey>('trend_score');
  const [sortAsc, setSortAsc] = useState(false);

  const formatVol = (v: number) =>
    v >= 1_000_000_000
      ? `${(v / 1_000_000_000).toFixed(2)}B`
      : v >= 1_000_000
        ? `${(v / 1_000_000).toFixed(1)}M`
        : v >= 1_000
          ? `${(v / 1_000).toFixed(0)}K`
          : `${v}`;

  const sectors = useMemo(() => {
    if (!screener) return [];
    return Array.from(new Set(screener.all_symbols.map((s) => s.sector || 'Equities')));
  }, [screener]);

  const tags = useMemo(() => {
    if (!screener) return [];
    return Array.from(new Set(screener.all_symbols.map((s) => s.trend_tag)));
  }, [screener]);

  const resetFilters = () => {
    setSearchTerm('');
    setMarketFilter('ALL');
    setSectorFilter('ALL');
    setDirectionFilter('ALL');
    setRsiFilter('ALL');
    setVolumeFilter('ALL');
    setTagFilter('ALL');
    setSortBy('trend_score');
    setSortAsc(false);
  };

  const filteredRows = useMemo(() => {
    if (!screener) return [];
    const q = searchTerm.trim().toLowerCase();

    const base = screener.all_symbols.filter((s) => {
      if (q && !s.ticker.toLowerCase().includes(q) && !s.name.toLowerCase().includes(q)) {
        return false;
      }
      if (marketFilter === 'INDIA' && s.exchange !== 'INDIA') return false;
      if (marketFilter === 'US' && !(s.exchange === 'US' && s.category !== 'Index')) return false;
      if (marketFilter === 'INDEX' && s.category !== 'Index') return false;

      if (sectorFilter !== 'ALL' && (s.sector || 'Equities') !== sectorFilter) return false;

      if (directionFilter === 'GAINERS' && s.change_1d_pct <= 0) return false;
      if (directionFilter === 'LOSERS' && s.change_1d_pct >= 0) return false;
      if (directionFilter === 'ABOVE_SMA20' && !s.above_sma20) return false;
      if (directionFilter === 'BELOW_SMA20' && s.above_sma20) return false;

      if (rsiFilter === 'OVERSOLD' && s.rsi_14 > 35) return false;
      if (rsiFilter === 'NEUTRAL' && (s.rsi_14 <= 35 || s.rsi_14 >= 70)) return false;
      if (rsiFilter === 'OVERBOUGHT' && s.rsi_14 < 70) return false;

      if (volumeFilter === 'SURGE_120' && s.volume_spike_ratio < 1.2) return false;
      if (volumeFilter === 'HEAVY_150' && s.volume_spike_ratio < 1.5) return false;

      if (tagFilter !== 'ALL' && s.trend_tag !== tagFilter) return false;

      return true;
    });

    return [...base].sort((a, b) => {
      const diff = Number(b[sortBy]) - Number(a[sortBy]);
      return sortAsc ? -diff : diff;
    });
  }, [
    screener,
    searchTerm,
    marketFilter,
    sectorFilter,
    directionFilter,
    rsiFilter,
    volumeFilter,
    tagFilter,
    sortBy,
    sortAsc,
  ]);

  if (!screener) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-10 text-center text-xs text-slate-400">
        Loading Top Trending Stocks, Indices &amp; Volume Leaders...
      </div>
    );
  }

  const renderCompactRow = (s: ScreenerSymbol, metricText: string, metricClass: string) => (
    <button
      key={s.ticker}
      onClick={() => onSelectTicker(s.ticker)}
      className="w-full flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-left hover:border-emerald-500/40 hover:bg-slate-800/40 transition"
    >
      <div>
        <div className="flex items-center gap-1.5">
          <span className="font-mono text-xs font-bold text-white">{s.ticker}</span>
          <span className="text-[10px] text-slate-500">{s.exchange}</span>
        </div>
        <p className="text-[11px] text-slate-400 truncate max-w-[140px]">{s.name}</p>
      </div>
      <div className="text-right font-mono">
        <p className="text-xs text-slate-200">
          {formatPrice(s.last_close, s.ticker, s.currency_symbol)}
        </p>
        <p className={`text-[11px] font-semibold ${metricClass}`}>{metricText}</p>
      </div>
    </button>
  );

  return (
    <div className="space-y-6">
      {/* Global & Indian Indices Pulse */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-white">
              Global &amp; Indian Market Indices Pulse
            </h3>
            <p className="text-xs text-slate-400">
              Click any index or stock to run its full Tomorrow ML Prediction &amp; Facts analysis
            </p>
          </div>
          <button
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh Scan ({screener.total_scanned})
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {screener.indices_pulse.map((idx) => (
            <button
              key={idx.ticker}
              onClick={() => onSelectTicker(idx.ticker)}
              className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-left hover:border-sky-500/40 hover:bg-slate-800/40 transition"
            >
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-semibold text-slate-300 truncate">{idx.name}</span>
                <ArrowUpRight className="h-3 w-3 text-slate-500" />
              </div>
              <p className="mt-1 font-mono text-sm font-bold text-white">
                {formatPrice(idx.last_close, idx.ticker, idx.currency_symbol)}
              </p>
              <p
                className={`mt-0.5 font-mono text-xs font-semibold ${
                  idx.change_1d_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {idx.change_1d_pct >= 0 ? '+' : ''}
                {idx.change_1d_pct.toFixed(2)}% (1D)
              </p>
            </button>
          ))}
        </div>
      </div>

      {/* Top Trending, Volume Leaders, Top Gainers & Losers */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-amber-400">
            <Flame className="h-4 w-4" /> Top Trending (Momentum + Volume)
          </div>
          <div className="space-y-2">
            {screener.top_trending.slice(0, 5).map((s) =>
              renderCompactRow(
                s,
                `${s.change_1d_pct >= 0 ? '+' : ''}${s.change_1d_pct.toFixed(2)}% • ${s.volume_spike_ratio.toFixed(2)}x vol`,
                s.change_1d_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
              )
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-sky-400">
            <Volume2 className="h-4 w-4" /> Unusual Volume Leaders (vs 20D Avg)
          </div>
          <div className="space-y-2">
            {screener.volume_leaders.slice(0, 5).map((s) =>
              renderCompactRow(
                s,
                `${s.volume_spike_ratio.toFixed(2)}x (${formatVol(s.volume)})`,
                s.volume_spike_ratio >= 1.3 ? 'text-sky-400' : 'text-slate-300'
              )
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg space-y-3">
          <div className="flex items-center justify-between text-xs font-semibold">
            <span className="flex items-center gap-1.5 text-emerald-400">
              <TrendingUp className="h-4 w-4" /> Top Gainers
            </span>
            <span className="flex items-center gap-1 text-rose-400">
              <TrendingDown className="h-4 w-4" /> Top Losers
            </span>
          </div>
          <div className="space-y-2">
            {screener.top_gainers.slice(0, 3).map((s) =>
              renderCompactRow(
                s,
                `+${s.change_1d_pct.toFixed(2)}% (RSI ${s.rsi_14})`,
                'text-emerald-400'
              )
            )}
            {screener.top_losers.slice(0, 2).map((s) =>
              renderCompactRow(
                s,
                `${s.change_1d_pct.toFixed(2)}% (RSI ${s.rsi_14})`,
                'text-rose-400'
              )
            )}
          </div>
        </div>
      </div>

      {/* Full Multi-Criteria Screener & Filter Bar */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-white">
            <Filter className="h-4 w-4 text-emerald-400" />
            Multi-Market Screener Filters
            <span className="rounded-full bg-slate-800 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
              Showing {filteredRows.length} of {screener.all_symbols.length}
            </span>
          </div>

          <button
            onClick={resetFilters}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:bg-slate-700"
          >
            <RotateCcw className="h-3 w-3" /> Reset Filters
          </button>
        </div>

        {/* Region + Search + Dropdown Filters */}
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-6 text-xs">
          {/* Search Box */}
          <div className="relative lg:col-span-2">
            <Search className="absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Search ticker or company (e.g. BANK, NVDA, TCS)..."
              className="w-full rounded-lg border border-slate-800 bg-slate-950 py-2 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          {/* Sector Filter */}
          <select
            value={sectorFilter}
            onChange={(e) => setSectorFilter(e.target.value)}
            className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-2 text-xs text-slate-200"
          >
            <option value="ALL">All Sectors</option>
            {sectors.map((sec) => (
              <option key={sec} value={sec}>
                {sec}
              </option>
            ))}
          </select>

          {/* Direction / Trend Filter */}
          <select
            value={directionFilter}
            onChange={(e) => setDirectionFilter(e.target.value as DirectionFilter)}
            className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-2 text-xs text-slate-200"
          >
            <option value="ALL">All Directions</option>
            <option value="GAINERS">Gainers Only (&gt;0% 1D)</option>
            <option value="LOSERS">Losers Only (&lt;0% 1D)</option>
            <option value="ABOVE_SMA20">Uptrend (Above SMA-20)</option>
            <option value="BELOW_SMA20">Pullback (Below SMA-20)</option>
          </select>

          {/* RSI Zone Filter */}
          <select
            value={rsiFilter}
            onChange={(e) => setRsiFilter(e.target.value as RsiFilter)}
            className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-2 text-xs text-slate-200"
          >
            <option value="ALL">All RSI Zones</option>
            <option value="OVERSOLD">Oversold (RSI &le; 35)</option>
            <option value="NEUTRAL">Neutral (35 &ndash; 70)</option>
            <option value="OVERBOUGHT">Overbought (RSI &ge; 70)</option>
          </select>

          {/* Volume Spike Filter */}
          <select
            value={volumeFilter}
            onChange={(e) => setVolumeFilter(e.target.value as VolumeFilter)}
            className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-2 text-xs text-slate-200"
          >
            <option value="ALL">All Volume Levels</option>
            <option value="SURGE_120">Volume Surge (&ge; 1.20x)</option>
            <option value="HEAVY_150">Heavy Volume (&ge; 1.50x)</option>
          </select>
        </div>

        {/* Market Region Pills + Tag Filter + Sort Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {(['ALL', 'INDIA', 'US', 'INDEX'] as MarketFilter[]).map((f) => (
              <button
                key={f}
                onClick={() => setMarketFilter(f)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  marketFilter === f
                    ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30'
                    : 'bg-slate-950/60 text-slate-400 border border-slate-800 hover:text-slate-200'
                }`}
              >
                {f === 'ALL'
                  ? 'All Markets'
                  : f === 'INDIA'
                    ? 'India (₹)'
                    : f === 'US'
                      ? 'US Equities ($)'
                      : 'Indices'}
              </button>
            ))}

            <select
              value={tagFilter}
              onChange={(e) => setTagFilter(e.target.value)}
              className="ml-1 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-300"
            >
              <option value="ALL">All Signal Tags</option>
              {tags.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span className="text-slate-500">Sort by:</span>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortKey)}
              className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="trend_score">Trend Score</option>
              <option value="volume_spike_ratio">Volume Spike (x)</option>
              <option value="change_1d_pct">1D Change %</option>
              <option value="change_5d_pct">5D Change %</option>
              <option value="rsi_14">RSI-14</option>
              <option value="last_close">Price</option>
            </select>
            <button
              onClick={() => setSortAsc((v) => !v)}
              className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-300 hover:bg-slate-800"
              title="Toggle Sort Order"
            >
              {sortAsc ? 'ASC ↑' : 'DESC ↓'}
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-4 font-medium">Symbol</th>
                <th className="py-2.5 pr-4 font-medium">Sector / Market</th>
                <th className="py-2.5 pr-4 font-medium text-right">Last Close</th>
                <th className="py-2.5 pr-4 font-medium text-right">1D Move</th>
                <th className="py-2.5 pr-4 font-medium text-right">5D Move</th>
                <th className="py-2.5 pr-4 font-medium text-right">Volume</th>
                <th className="py-2.5 pr-4 font-medium text-right">Vol Spike</th>
                <th className="py-2.5 pr-4 font-medium text-right">RSI-14</th>
                <th className="py-2.5 pr-4 font-medium">Signal Tag</th>
                <th className="py-2.5 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {filteredRows.length === 0 ? (
                <tr>
                  <td colSpan={10} className="py-8 text-center font-sans text-slate-400">
                    No symbols match the selected filters. Click &ldquo;Reset Filters&rdquo; to view all symbols.
                  </td>
                </tr>
              ) : (
                filteredRows.map((s) => (
                  <tr key={s.ticker} className="hover:bg-slate-800/30">
                    <td className="py-2.5 pr-4">
                      <span className="font-bold text-white">{s.ticker}</span>
                      <p className="font-sans text-[11px] text-slate-400">{s.name}</p>
                    </td>
                    <td className="py-2.5 pr-4 font-sans text-slate-400">
                      <span className="text-slate-300">{s.sector || s.category}</span>
                      <p className="text-[10px] text-slate-500">
                        {s.exchange} ({s.currency_symbol})
                      </p>
                    </td>
                    <td className="py-2.5 pr-4 text-right font-semibold text-slate-200">
                      {formatPrice(s.last_close, s.ticker, s.currency_symbol)}
                    </td>
                    <td
                      className={`py-2.5 pr-4 text-right font-semibold ${
                        s.change_1d_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {s.change_1d_pct >= 0 ? '+' : ''}
                      {s.change_1d_pct.toFixed(2)}%
                    </td>
                    <td
                      className={`py-2.5 pr-4 text-right ${
                        s.change_5d_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {s.change_5d_pct >= 0 ? '+' : ''}
                      {s.change_5d_pct.toFixed(2)}%
                    </td>
                    <td className="py-2.5 pr-4 text-right text-slate-300">{formatVol(s.volume)}</td>
                    <td
                      className={`py-2.5 pr-4 text-right font-semibold ${
                        s.volume_spike_ratio >= 1.35 ? 'text-sky-400' : 'text-slate-400'
                      }`}
                    >
                      {s.volume_spike_ratio.toFixed(2)}x
                    </td>
                    <td className="py-2.5 pr-4 text-right text-slate-300">{s.rsi_14.toFixed(1)}</td>
                    <td className="py-2.5 pr-4 font-sans">
                      <span
                        className={`inline-block rounded px-2 py-0.5 text-[10px] font-bold ${
                          s.trend_tag.includes('GAIN') || s.trend_tag.includes('BREAKOUT') || s.trend_tag === 'UPTREND'
                            ? 'bg-emerald-500/15 text-emerald-400'
                            : s.trend_tag.includes('PULLBACK') || s.trend_tag.includes('DISTRIBUTION')
                              ? 'bg-rose-500/15 text-rose-400'
                              : 'bg-slate-800 text-slate-300'
                        }`}
                      >
                        {s.trend_tag}
                      </span>
                    </td>
                    <td className="py-2.5 text-right font-sans">
                      <button
                        onClick={() => onSelectTicker(s.ticker)}
                        className="rounded-lg bg-emerald-600/20 border border-emerald-500/30 px-2.5 py-1 text-[11px] font-semibold text-emerald-300 hover:bg-emerald-600/30 transition"
                      >
                        Predict Tomorrow
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
