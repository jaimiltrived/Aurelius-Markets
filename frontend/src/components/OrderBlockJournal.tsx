import React, { useEffect, useMemo, useState } from 'react';
import { CalendarDays, Plus, Trash2 } from 'lucide-react';
import type { AuditTrailItem } from '../types';
import { formatPrice } from '../utils/currency';

export interface JournalTradeEntry {
  id: string;
  date: string;
  symbol: string;
  side: 'LONG' | 'SHORT';
  setup: 'BULLISH_OB' | 'BEARISH_OB' | 'AI_SIGNAL' | 'BREAKOUT';
  entry: number;
  exit: number;
  qty: number;
  pnl: number;
  notes: string;
}

interface Props {
  activeTicker: string;
  auditItems: AuditTrailItem[];
}

const STORAGE_KEY = 'aurelius_orderblock_journal_v1';

export const OrderBlockJournal: React.FC<Props> = ({ activeTicker, auditItems }) => {
  const [entries, setEntries] = useState<JournalTradeEntry[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? (JSON.parse(raw) as JournalTradeEntry[]) : [];
    } catch {
      return [];
    }
  });

  const [symbol, setSymbol] = useState(activeTicker);
  const [date, setDate] = useState(() => new Date().toISOString().slice(0, 10));
  const [side, setSide] = useState<'LONG' | 'SHORT'>('LONG');
  const [setup, setSetup] = useState<JournalTradeEntry['setup']>('BULLISH_OB');
  const [entryPrice, setEntryPrice] = useState('');
  const [exitPrice, setExitPrice] = useState('');
  const [qty, setQty] = useState('10');
  const [notes, setNotes] = useState('');

  useEffect(() => {
    setSymbol(activeTicker);
  }, [activeTicker]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
    } catch {
      // storage quota ignored
    }
  }, [entries]);

  const handleAdd = (e: React.FormEvent) => {
    e.preventDefault();
    const en = parseFloat(entryPrice);
    const ex = parseFloat(exitPrice);
    const q = Math.max(1, parseFloat(qty) || 1);
    if (!Number.isFinite(en) || !Number.isFinite(ex) || !symbol.trim()) return;
    const pnl = side === 'LONG' ? (ex - en) * q : (en - ex) * q;
    const next: JournalTradeEntry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      date,
      symbol: symbol.toUpperCase().trim(),
      side,
      setup,
      entry: en,
      exit: ex,
      qty: q,
      pnl: Number(pnl.toFixed(2)),
      notes: notes.trim(),
    };
    setEntries((prev) => [next, ...prev]);
    setEntryPrice('');
    setExitPrice('');
    setNotes('');
  };

  const handleDelete = (id: string) => {
    setEntries((prev) => prev.filter((item) => item.id !== id));
  };

  const calendarCells = useMemo(() => {
    const byDate = new Map<
      string,
      { pnl: number; trades: number; auditHits: number; auditMisses: number }
    >();
    entries.forEach((tr) => {
      const cur = byDate.get(tr.date) || { pnl: 0, trades: 0, auditHits: 0, auditMisses: 0 };
      cur.pnl += tr.pnl;
      cur.trades += 1;
      byDate.set(tr.date, cur);
    });
    auditItems.forEach((au) => {
      if (au.outcome_hit === null) return;
      const d = String(au.data_cutoff_timestamp).slice(0, 10);
      const cur = byDate.get(d) || { pnl: 0, trades: 0, auditHits: 0, auditMisses: 0 };
      if (au.outcome_hit) cur.auditHits += 1;
      else cur.auditMisses += 1;
      byDate.set(d, cur);
    });
    return Array.from(byDate.entries())
      .sort(([a], [b]) => a.localeCompare(b))
      .slice(-24);
  }, [entries, auditItems]);

  const netPnl = entries.reduce((acc, e) => acc + e.pnl, 0);
  const wins = entries.filter((e) => e.pnl > 0).length;
  const winRate = entries.length > 0 ? ((wins / entries.length) * 100).toFixed(1) : '—';

  return (
    <div className="rounded-xl border border-[#222632] bg-[#0d1017] p-5 shadow-lg space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <CalendarDays className="h-4 w-4 text-amber-400" />
            OrderBlock Trading Journal &amp; Outcome Calendar
          </h3>
          <p className="text-[11px] text-stone-400">
            Log discretionary OB setups alongside live Aurelius prediction hit/miss calendar outcomes.
          </p>
        </div>
        <div className="flex items-center gap-3 font-mono text-xs">
          <span className="rounded border border-[#252a36] bg-[#131722] px-2.5 py-1 text-stone-300">
            Logged Trades: <strong className="text-white">{entries.length}</strong> &middot; Win Rate:{' '}
            <strong className="text-amber-300">{winRate}%</strong>
          </span>
          <span
            className={`rounded border px-2.5 py-1 font-semibold ${
              netPnl >= 0
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : 'border-rose-500/30 bg-rose-500/10 text-rose-300'
            }`}
          >
            Net P&amp;L: {netPnl >= 0 ? '+' : ''}
            {netPnl.toFixed(2)}
          </span>
        </div>
      </div>

      {/* Trade Setup Quick Logger */}
      <form
        onSubmit={handleAdd}
        className="grid grid-cols-2 gap-2 rounded-lg border border-[#1f2430] bg-[#090b10] p-3 text-xs sm:grid-cols-8"
      >
        <input
          type="date"
