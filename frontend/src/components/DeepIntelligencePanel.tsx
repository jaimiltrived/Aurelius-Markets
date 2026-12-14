import React from 'react';
import { BookOpen, Globe, History, Newspaper, Sparkles } from 'lucide-react';
import type { DeepIntelligenceResponse } from '../types';
import { formatPrice, getCurrencySymbol } from '../utils/currency';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

interface Props {
  data: DeepIntelligenceResponse;
}

export const DeepIntelligencePanel: React.FC<Props> = ({ data }) => {
  const { study_50y, news_current_affairs, book_logic, best_tomorrow_synthesis } = data;
  const ccy = getCurrencySymbol(data.ticker, best_tomorrow_synthesis.currency_symbol);
  const fp = (v: number) => formatPrice(v, data.ticker, ccy);

  return (
    <div className="space-y-6">
      {/* Best Tomorrow Integrated Synthesis */}
      <div className="rounded-xl border border-emerald-500/30 bg-gradient-to-br from-emerald-500/10 via-slate-900/90 to-slate-950 p-5 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/20 border border-emerald-500/40">
              <Sparkles className="h-5 w-5 text-emerald-400" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">
                Integrated Tomorrow Prediction — 50Y Graph + News + Book Logic + ML Ensemble
              </h3>
              <p className="text-xs text-slate-400">
                Synthesizing {study_50y.years_covered}Y secular history, {news_current_affairs.headline_count} news/current affairs, and {book_logic.total_rules} trading book frameworks
              </p>
            </div>
          </div>

          <span className="rounded-full border border-emerald-500/40 bg-emerald-500/20 px-3.5 py-1 text-xs font-bold text-emerald-300">
            {best_tomorrow_synthesis.final_verdict}
          </span>
        </div>

        <p className="mt-3 text-xs leading-relaxed text-slate-200">
          {best_tomorrow_synthesis.executive_summary}
        </p>

        <div className="mt-4 grid grid-cols-2 gap-3 text-xs font-mono sm:grid-cols-5">
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <span className="text-slate-500 font-sans">ML Ensemble Prob</span>
            <p className="font-semibold text-emerald-400">{best_tomorrow_synthesis.ml_probability_pct}%</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <span className="text-slate-500 font-sans">Tomorrow High</span>
            <p className="font-semibold text-emerald-400">{fp(best_tomorrow_synthesis.predicted_high_price)}</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <span className="text-slate-500 font-sans">Tomorrow Expected</span>
            <p className="font-semibold text-sky-400">{fp(best_tomorrow_synthesis.expected_median_price)}</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <span className="text-slate-500 font-sans">Tomorrow Low</span>
            <p className="font-semibold text-rose-400">{fp(best_tomorrow_synthesis.predicted_low_price)}</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <span className="text-slate-500 font-sans">Book Consensus</span>
            <p className="font-semibold text-amber-300 text-[11px]">{best_tomorrow_synthesis.book_consensus}</p>
          </div>
        </div>
      </div>

      {/* 50-Year Secular Graph Study */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <History className="h-4 w-4 text-sky-400" />
            <div>
              <h3 className="text-sm font-semibold text-white">
                50-Year Secular Chart Study ({study_50y.start_date} &rarr; {study_50y.end_date}, {study_50y.years_covered} Years)
              </h3>
              <p className="text-xs text-slate-400">
                {study_50y.coverage_disclosure ||
                  'Full available historical price trajectory, secular CAGR, ATH drawdown, and 200-day SMA regime'}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {study_50y.is_5y_fallback && (
              <span className="rounded-full border border-amber-500/40 bg-amber-500/15 px-3 py-1 text-[11px] font-semibold text-amber-300">
                5Y FALLBACK WINDOW
              </span>
            )}
            <span className="rounded-full border border-sky-500/30 bg-sky-500/15 px-3 py-1 text-xs font-semibold text-sky-300">
              {study_50y.secular_verdict}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 text-xs font-mono sm:grid-cols-6">
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
            <span className="text-slate-500 font-sans">Secular CAGR</span>
            <p className="font-semibold text-emerald-400">{study_50y.secular_cagr_pct.toFixed(1)}%/yr</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
            <span className="text-slate-500 font-sans">All-Time High</span>
            <p className="font-semibold text-slate-200">{fp(study_50y.all_time_high)}</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
            <span className="text-slate-500 font-sans">ATH Drawdown</span>
            <p className="font-semibold text-rose-400">{study_50y.drawdown_from_ath_pct.toFixed(1)}%</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
            <span className="text-slate-500 font-sans">200D SMA</span>
            <p className="font-semibold text-amber-300">{fp(study_50y.sma_200)}</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
            <span className="text-slate-500 font-sans">Positive Years</span>
            <p className="font-semibold text-slate-200">{study_50y.positive_years_pct.toFixed(0)}%</p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
            <span className="text-slate-500 font-sans">Worst Crash DD</span>
            <p className="font-semibold text-rose-400">{study_50y.max_historical_drawdown_pct.toFixed(1)}%</p>
          </div>
        </div>

        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={study_50y.chart_points} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
              <defs>
                <linearGradient id="secularGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#38bdf8" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="date" tick={{ fill: '#94a3b8', fontSize: 11 }} minTickGap={45} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={['auto', 'auto']} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <ReferenceLine y={study_50y.sma_200} stroke="#f59e0b" strokeDasharray="4 4" />
              <Area
                type="monotone"
                dataKey="close"
                stroke="#38bdf8"
                strokeWidth={2}
                fill="url(#secularGrad)"
                name={`Historical Close (${ccy})`}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Book Logic + News & Current Affairs Grid */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Canonical Finance Book Logic */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-amber-400" />
              <h3 className="text-sm font-semibold text-white">
                Canonical Finance &amp; Trading Book Logic
              </h3>
            </div>
            <span className="rounded-full border border-amber-500/30 bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-amber-300">
              {book_logic.consensus}
            </span>
          </div>

          <div className="space-y-3">
            {book_logic.rules.map((r, i) => (
              <div key={i} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-200">{r.principle}</span>
                  <span
                    className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                      r.signal === 'BULLISH'
                        ? 'bg-emerald-500/15 text-emerald-400'
                        : r.signal === 'BEARISH'
                          ? 'bg-rose-500/15 text-rose-400'
                          : 'bg-slate-800 text-slate-300'
                    }`}
                  >
                    {r.signal}
                  </span>
                </div>
                <p className="text-[11px] text-amber-300/80">{r.book}</p>
                <p className="text-xs text-slate-400 leading-relaxed">{r.reasoning}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Live News & Current Affairs */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Newspaper className="h-4 w-4 text-violet-400" />
              <h3 className="text-sm font-semibold text-white">
                Stock News &amp; Macro Current Affairs
              </h3>
            </div>
            <span
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                news_current_affairs.overall_sentiment_label === 'BULLISH'
                  ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-400'
                  : news_current_affairs.overall_sentiment_label === 'BEARISH'
                    ? 'border-rose-500/30 bg-rose-500/15 text-rose-400'
                    : 'border-slate-700 bg-slate-800 text-slate-300'
              }`}
            >
              {news_current_affairs.overall_sentiment_label} ({news_current_affairs.overall_sentiment_score >= 0 ? '+' : ''}
              {news_current_affairs.overall_sentiment_score.toFixed(2)})
            </span>
          </div>

          {news_current_affairs.point_in_time_warning && (
            <p className="rounded-lg border border-slate-800 bg-slate-950/80 px-3 py-1.5 text-[11px] text-slate-400">
              {news_current_affairs.point_in_time_warning}
            </p>
          )}

          {Object.keys(news_current_affairs.macro_current_affairs || {}).length > 0 && (
            <div className="grid grid-cols-3 gap-2 text-xs font-mono">
              {Object.entries(news_current_affairs.macro_current_affairs).map(([k, v]) => (
                <div key={k} className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
                  <div className="flex items-center gap-1 text-[10px] font-sans text-slate-400">
                    <Globe className="h-3 w-3" /> {k}
                  </div>
                  <p className="mt-0.5 font-semibold text-slate-200">
                    {v.value}{' '}
                    <span className={v.change_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                      ({v.change_pct >= 0 ? '+' : ''}
                      {v.change_pct}%)
                    </span>
                  </p>
                </div>
              ))}
            </div>
          )}

          <div className="space-y-2.5 max-h-80 overflow-y-auto pr-1">
            {news_current_affairs.headlines.map((h, i) => (
              <div key={i} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-1">
                <div className="flex items-start justify-between gap-2">
                  {h.url ? (
                    <a
                      href={h.url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-xs font-medium text-slate-200 hover:text-sky-400 transition"
                    >
                      {h.title}
                    </a>
                  ) : (
                    <span className="text-xs font-medium text-slate-200">{h.title}</span>
                  )}
                  <span
                    className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                      h.sentiment_label === 'BULLISH'
                        ? 'bg-emerald-500/15 text-emerald-400'
                        : h.sentiment_label === 'BEARISH'
                          ? 'bg-rose-500/15 text-rose-400'
                          : 'bg-slate-800 text-slate-400'
                    }`}
                  >
                    {h.sentiment_label}
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px] text-slate-500">
                  <span>
                    {h.source} &bull; {h.category}
                  </span>
                  <span>{h.published_at}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
