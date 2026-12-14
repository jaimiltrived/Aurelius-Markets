import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  BookOpenCheck,
  CheckCircle2,
  Download,
  FileSearch,
  History,
  MessageSquarePlus,
  Send,
  ShieldCheck,
  Trash2,
} from 'lucide-react';
import { api } from '../services/api';
import type {
  AnalystCitation,
  AnalystQueryResponse,
  AnalystSessionSummary,
} from '../types';

interface Props {
  ticker: string;
}

const SAMPLE_QUESTIONS = [
  'Why is this asset showing upward or downside risk right now?',
  'Compare XGBoost, GRU, and Logistic Regression OOF Brier scores',
  'Which portfolio holdings drive VaR/CVaR risk and what if equity falls 10%?',
  'Investigate anomalies, PSI drift, and what could invalidate the signal',
];

export const ResearchAnalystTerminal: React.FC<Props> = ({ ticker }) => {
  const [question, setQuestion] = useState(SAMPLE_QUESTIONS[0]);
  const [sessions, setSessions] = useState<AnalystSessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [activeResult, setActiveResult] = useState<AnalystQueryResponse | null>(null);
  const [selectedCitation, setSelectedCitation] = useState<AnalystCitation | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshSessions = useCallback(async () => {
    try {
      const res = await api.listAnalystSessions(ticker);
      setSessions(res.sessions);
    } catch {
      // ignore initial list failure
    }
  }, [ticker]);

  const submitQuery = useCallback(
    async (qText: string, sessId: string | null) => {
      if (!qText.trim()) return;
      setLoading(true);
      setError(null);
      try {
        const res = await api.queryAnalyst({
          ticker,
          question: qText.trim(),
          session_id: sessId,
          base_currency: 'USD',
        });
        setActiveResult(res);
        setActiveSessionId(res.session_id || null);
        setSelectedCitation(res.evidence_citations[0] ?? null);
        refreshSessions();
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Research query failed');
      } finally {
        setLoading(false);
      }
    },
    [ticker, refreshSessions]
  );

  useEffect(() => {
    setActiveSessionId(null);
    setSelectedCitation(null);
    submitQuery(SAMPLE_QUESTIONS[0], null);
  }, [ticker]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleLoadSession = async (sessionId: string) => {
    setLoading(true);
    setError(null);
    try {
      const detail = await api.getAnalystSession(sessionId);
      setActiveSessionId(detail.session_id);
      const last = detail.turns[detail.turns.length - 1];
      if (last) {
        setActiveResult({
          session_id: detail.session_id,
          turn_id: last.turn_id,
          ticker: detail.ticker,
          asset_class: 'equity',
          question: last.question,
          intent: last.intent,
          evidence_status: last.evidence_status,
          model_used: last.model_used,
          ollama_connected: last.model_used !== 'deterministic-evidence-synthesizer',
          all_numeric_claims_grounded: last.all_numeric_claims_grounded,
          unverified_claims_blocked: last.response.unverified_claims_blocked || [],
          data_cutoff_utc: last.evidence_bundle.data_cutoff_utc,
          model_version: last.evidence_bundle.model_version,
          dataset_hash: last.evidence_bundle.dataset_hash,
          executive_answer: last.response.executive_answer,
          historical_facts: last.response.historical_facts,
          model_forecasts: last.response.model_forecasts,
          simulations: last.response.simulations,
          ai_interpretations: last.response.ai_interpretations,
          invalidation_triggers: last.response.invalidation_triggers,
          evidence_gaps: last.response.evidence_gaps,
          evidence_citations: last.evidence_bundle.citations,
        });
        setSelectedCitation(last.evidence_bundle.citations[0] ?? null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load session');
    } finally {
      setLoading(false);
    }
  };

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await api.deleteAnalystSession(sessionId);
      if (activeSessionId === sessionId) {
        setActiveSessionId(null);
      }
      refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed');
    }
  };

  return (
    <div className="rounded-xl border border-indigo-500/35 bg-slate-900/75 p-5 shadow-lg space-y-5">
      {/* Header & Session Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-2.5">
          <BookOpenCheck className="h-5 w-5 text-indigo-400" />
          <div>
            <h2 className="text-sm font-bold text-white">
              Evidence-Grounded AI Financial Research Analyst ({ticker})
            </h2>
            <p className="text-xs text-slate-400">
              Retrieves Prediction, Research Lab, Portfolio CVaR, Digital Twin &amp; Drift evidence with numeric claim verification
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {activeResult && (
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold ${
                activeResult.evidence_status === 'VERIFIED_REAL_DATA'
                  ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                  : activeResult.evidence_status === 'STALE_CACHE_WARNING'
                    ? 'border-amber-500/35 bg-amber-500/15 text-amber-300'
                    : 'border-rose-500/35 bg-rose-500/15 text-rose-300'
              }`}
            >
              <ShieldCheck className="h-3 w-3" /> {activeResult.evidence_status}
            </span>
          )}
          <button
            type="button"
            onClick={() => setActiveSessionId(null)}
            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-indigo-400"
          >
            <MessageSquarePlus className="h-3.5 w-3.5 text-indigo-400" /> New Session
          </button>
          {activeSessionId && (
            <a
              href={api.exportAnalystSessionUrl(activeSessionId)}
              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-teal-400"
            >
              <Download className="h-3.5 w-3.5 text-teal-400" /> Export Cited Report
            </a>
          )}
        </div>
      </div>

      {/* Prompt Bar + Quick Research Questions */}
      <div className="space-y-2.5">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submitQuery(question, activeSessionId);
          }}
          className="flex flex-wrap gap-2"
        >
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a follow-up financial question (risk, models, drift, shock simulation)..."
            className="flex-1 min-w-[260px] rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Send className="h-3.5 w-3.5" />
            {loading ? 'Verifying Evidence...' : activeSessionId ? 'Ask Follow-Up' : 'Run Research Query'}
          </button>
        </form>

        <div className="flex flex-wrap gap-1.5">
          {SAMPLE_QUESTIONS.map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => {
                setQuestion(q);
                submitQuery(q, activeSessionId);
              }}
              className="rounded border border-slate-800 bg-slate-950/70 px-2.5 py-1 text-[11px] text-slate-300 hover:border-indigo-500/50 hover:text-white"
            >
              {q}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Research Output Grid */}
      {activeResult && (
        <div className="space-y-4">
          {/* Executive Synthesis Banner */}
          <div className="rounded-lg border border-indigo-500/30 bg-slate-950/80 p-4 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
              <span>
                INTENT: <strong className="text-indigo-300">{activeResult.intent}</strong> &bull; CUTOFF:{' '}
                {activeResult.data_cutoff_utc.slice(0, 16).replace('T', ' ')} UTC &bull; MODEL:{' '}
                {activeResult.model_version}
              </span>
              <span className="inline-flex items-center gap-1 text-emerald-400">
                <CheckCircle2 className="h-3.5 w-3.5" />
                {activeResult.all_numeric_claims_grounded
                  ? '100% Numeric Claims Grounded'
                  : `Guarded (${activeResult.unverified_claims_blocked.length} unverified blocked)`}
              </span>
            </div>
            <p className="text-xs leading-relaxed text-slate-100">{activeResult.executive_answer}</p>
          </div>

          {/* Strict Separation of Facts, Forecasts, Simulations, and AI Interpretations */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-lg border border-emerald-500/25 bg-slate-950/60 p-4 space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                1. Observed Historical Facts
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-300 leading-relaxed">
                {activeResult.historical_facts.map((line, i) => (
                  <li key={i}>&bull; {line}</li>
                ))}
              </ul>
            </div>

            <div className="rounded-lg border border-sky-500/25 bg-slate-950/60 p-4 space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-sky-400">
                2. Calibrated Model Forecasts &amp; Drift
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-300 leading-relaxed">
                {activeResult.model_forecasts.map((line, i) => (
                  <li key={i}>&bull; {line}</li>
                ))}
              </ul>
            </div>

            <div className="rounded-lg border border-amber-500/25 bg-slate-950/60 p-4 space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-amber-300">
                3. Portfolio Risk &amp; Digital Twin Simulations (SIMULATION_ONLY)
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-300 leading-relaxed">
                {activeResult.simulations.map((line, i) => (
                  <li key={i}>&bull; {line}</li>
                ))}
              </ul>
            </div>

            <div className="rounded-lg border border-violet-500/25 bg-slate-950/60 p-4 space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-violet-300">
                4. AI Interpretations &amp; Invalidation Criteria
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-300 leading-relaxed">
                {activeResult.ai_interpretations.map((line, i) => (
                  <li key={i}>&bull; {line}</li>
                ))}
                {activeResult.invalidation_triggers.map((line, i) => (
                  <li key={`inv-${i}`} className="text-amber-200/90">
                    &#9888; {line}
                  </li>
                ))}
              </ul>
            </div>
          </div>

          {activeResult.evidence_gaps.length > 0 && (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
              <strong>Disclosed Data &amp; Evidence Limitations:</strong>{' '}
              {activeResult.evidence_gaps.join(' | ')}
            </div>
          )}

          {/* Evidence Citations & Persistent Session History */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
              <div className="flex items-center gap-2">
                <FileSearch className="h-4 w-4 text-sky-400" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Source Citation Inspector ({activeResult.evidence_citations.length} records)
                </h4>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {activeResult.evidence_citations.map((cit) => (
                  <button
                    key={cit.citation_id}
                    type="button"
                    onClick={() => setSelectedCitation(cit)}
                    className={`rounded border px-2 py-1 font-mono text-[11px] ${
                      selectedCitation?.citation_id === cit.citation_id
                        ? 'border-sky-400 bg-sky-500/20 text-sky-200'
                        : 'border-slate-800 bg-slate-900 text-slate-400 hover:text-white'
                    }`}
                  >
                    [{cit.citation_id}] {cit.category}
                  </button>
                ))}
              </div>
              {selectedCitation && (
                <div className="rounded border border-slate-800 bg-slate-900/70 p-2.5 text-[11px] font-mono text-slate-300 space-y-1">
                  <div className="font-sans font-semibold text-white">{selectedCitation.title}</div>
                  <div>Module: {selectedCitation.source_module}</div>
                  <div>
                    Source: {selectedCitation.data_source} &bull; Cutoff:{' '}
                    {selectedCitation.data_cutoff_utc.slice(0, 19)}Z
                  </div>
                  <div>
                    Model: {selectedCitation.model_version} &bull; Dataset SHA:{' '}
                    {selectedCitation.dataset_hash}
                  </div>
                </div>
              )}
            </div>

            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-2.5">
              <div className="flex items-center gap-2">
                <History className="h-4 w-4 text-indigo-400" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Saved Research Sessions ({sessions.length})
                </h4>
              </div>
              <div className="max-h-36 overflow-y-auto space-y-1.5 text-xs">
                {sessions.map((s) => (
                  <div
                    key={s.session_id}
                    className={`flex items-center justify-between gap-2 rounded border px-2.5 py-1.5 ${
                      activeSessionId === s.session_id
                        ? 'border-indigo-500/50 bg-indigo-500/10'
                        : 'border-slate-800/80 bg-slate-900/50'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => handleLoadSession(s.session_id)}
                      className="min-w-0 flex-1 text-left truncate text-slate-200 hover:text-white"
                    >
                      {s.title}{' '}
                      <span className="font-mono text-[10px] text-slate-500">
                        ({s.turn_count}t)
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteSession(s.session_id)}
                      className="shrink-0 text-slate-500 hover:text-rose-400"
                      title="Delete session"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
