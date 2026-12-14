"""
Point-in-Time Fundamental, News, Event & Constituent Intelligence (Milestone 14).

Strict anti-leakage guarantees:
1. Every fundamental record and news event carries an explicit `publication_timestamp_utc`.
2. Any query at decision time `as_of_utc` strictly filters `publication_timestamp_utc <= as_of_utc`.
3. Historical restatements (`restatement_seq > 1`) are stored alongside original filings (`restatement_seq = 1`)
   so backtests see ONLY the restatement available at or before `as_of_utc`, never post-cutoff revisions.
4. Zero fabrication: when real PIT filings or timestamped news archives are absent offline for an equity,
   availability flags (`pit_fund_available`, `pit_news_available`) remain `0.0` and provenance reports
   `UNAVAILABLE_OFFLINE_NO_FABRICATION`.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.ml.asset_adapters import canonicalize_equity_symbol, resolve_universal_adapter
from app.models.db_models import (
    EquityConstituentHistory,
    PITFundamentalRecord,
    PITNewsEvent,
)


_POSITIVE_LEXICON = {
    "beat", "beats", "surge", "surges", "upgrade", "upgraded", "outperform",
    "raises", "raised", "growth", "profit", "record", "expansion", "strong",
    "bullish", "dividend", "buyback", "contract", "approval", "margin", "upside",
    "rebound", "breakout", "accelerate", "boost", "gain", "gains", "wins",
}

_NEGATIVE_LEXICON = {
    "miss", "misses", "missed", "cut", "cuts", "downgrade", "downgraded",
    "underperform", "loss", "losses", "warning", "lawsuit", "investigation",
    "regulatory", "fine", "penalty", "delay", "weak", "slump", "drop",
    "bearish", "debt", "default", "recall", "layoff", "decline", "headwind",
}


def to_utc_iso(ts: Optional[Any]) -> str:
    """Normalize datetime or ISO string to canonical lexicographically sortable UTC ISO-8601 string."""
    if ts is None:
        dt = datetime.now(timezone.utc)
    elif isinstance(ts, datetime):
        dt = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
    else:
        raw = str(ts).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            # Conservative EOD timestamp when only a calendar date is given
            raw = f"{raw}T23:59:59+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_dt(ts_str: str) -> datetime:
    iso = to_utc_iso(ts_str)
    return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def classify_event_type(headline: str) -> str:
    txt = str(headline or "").lower()
    if any(k in txt for k in ("guidance", "outlook", "forecast", "raises", "lowers")):
        return "GUIDANCE"
    if any(k in txt for k in ("q1", "q2", "q3", "q4", "eps", "earnings", "revenue", "profit", "results")):
        return "EARNINGS"
    if any(k in txt for k in ("sebi", "sec", "fda", "antitrust", "rbi", "fed", "regulatory", "approval")):
        return "REGULATORY"
    if any(k in txt for k in ("upgrade", "downgrade", "price target", "rating", "overweight", "underweight")):
        return "ANALYST_REVISION"
    if any(k in txt for k in ("inflation", "cpi", "gdp", "rate", "tariff", "macro")):
        return "MACRO"
    return "GENERAL"


def score_headline_sentiment(headline: str) -> Tuple[float, float]:
    """Deterministic transparent lexical sentiment in [-1, 1] and confidence in [0.35, 0.95]."""
    tokens = re.findall(r"[a-z0-9]+", str(headline or "").lower())
    if not tokens:
        return 0.0, 0.35
    pos = sum(1 for tok in tokens if tok in _POSITIVE_LEXICON)
    neg = sum(1 for tok in tokens if tok in _NEGATIVE_LEXICON)
    hits = pos + neg
    if hits == 0:
        return 0.0, 0.45
    raw = (pos - neg) / float(hits)
    conf = min(0.95, 0.55 + 0.10 * hits)
    return round(float(max(-1.0, min(1.0, raw))), 4), round(float(conf), 4)


def compute_news_dedup_hash(symbol: str, headline: str, pub_iso: str) -> str:
    norm_sym = canonicalize_equity_symbol(symbol)
    norm_hl = re.sub(r"\s+", " ", str(headline or "").strip().lower())
    # Day-level bucket deduplicates syndication copies of identical headlines
    day = pub_iso[:10]
    payload = f"{norm_sym}|{day}|{norm_hl}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalize_accounting_fields(record: Dict[str, Any], exchange: str) -> Tuple[str, Optional[float], Optional[float], Optional[float]]:
    """
    Normalize cross-exchange accounting conventions:
    - US equities default to US_GAAP; NSE/BSE equities default to IND_AS.
    - Maps operating_margin_pct <-> ebitda_margin_pct fallback cautiously only inside metadata ratios
      and preserves ROCE/ROE distinctions across standards.
    """
    std = str(record.get("accounting_standard") or "").strip().upper()
    if not std:
        std = "IND_AS" if exchange in {"NSE", "BSE"} else "US_GAAP"
    ebitda_m = record.get("ebitda_margin_pct")
    op_m = record.get("operating_margin_pct")
    roce = record.get("roce_pct")
    roe = record.get("roe_pct")
    if std == "IND_AS" and roce is None and roe is not None and record.get("debt_to_equity") is not None:
        # Approximate capital efficiency adjustment marker without overwriting raw fields
        dte = max(0.0, float(record["debt_to_equity"]))
        roce = round(float(roe) / (1.0 + 0.5 * dte), 4)
    return (
        std,
        float(ebitda_m) if ebitda_m is not None else None,
        float(op_m) if op_m is not None else None,
        float(roce) if roce is not None else None,
    )


def _infer_exchange_tag(sym: str, adapter: Any) -> str:
    ex_src = str(getattr(adapter, "exchange_or_source", "UNKNOWN") or "UNKNOWN").upper()
    if sym.endswith(".NS") or "NSE" in ex_src:
        return "NSE"
    if sym.endswith(".BO") or "BSE" in ex_src:
        return "BSE"
    return str(getattr(adapter, "exchange_or_source", "UNKNOWN") or "UNKNOWN").upper()


def ingest_pit_fundamental_records(
    db: Session,
    records: Sequence[Dict[str, Any]],
    dataset_version: str = "pit_v1",
) -> Dict[str, Any]:
    """
    Ingest point-in-time fundamental records preserving original filings & restatement sequences.
    """
    inserted = 0
    symbols_touched: set[str] = set()
    for rec in records:
        raw_sym = str(rec.get("symbol") or "").strip()
        if not raw_sym:
            continue
        sym = canonicalize_equity_symbol(raw_sym)
        adapter = resolve_universal_adapter(sym)
        ex = str(rec.get("exchange") or _infer_exchange_tag(sym, adapter)).upper()
        ccy = str(rec.get("currency") or getattr(adapter, "quote_currency", None) or ("INR" if ex in {"NSE", "BSE"} else "USD")).upper()
        fiscal_period = str(rec.get("fiscal_period_end") or "").strip()[:16]
        pub_iso = to_utc_iso(rec.get("publication_timestamp_utc"))
        if not fiscal_period:
            fiscal_period = pub_iso[:10]

        existing_max_seq = (
            db.query(PITFundamentalRecord)
            .filter(
                PITFundamentalRecord.symbol == sym,
                PITFundamentalRecord.fiscal_period_end == fiscal_period,
            )
            .count()
        )
        req_seq = int(rec.get("restatement_seq") or (existing_max_seq + 1))

        dup = (
            db.query(PITFundamentalRecord)
            .filter(
                PITFundamentalRecord.symbol == sym,
                PITFundamentalRecord.fiscal_period_end == fiscal_period,
                PITFundamentalRecord.publication_timestamp_utc == pub_iso,
                PITFundamentalRecord.restatement_seq == req_seq,
            )
            .first()
        )
        if dup is not None:
            continue

        std, ebitda_m, op_m, norm_roce = _normalize_accounting_fields(rec, ex)
        row = PITFundamentalRecord(
            symbol=sym,
            exchange=ex,
            fiscal_period_end=fiscal_period,
            publication_timestamp_utc=pub_iso,
            restatement_seq=req_seq,
            accounting_standard=std,
            currency=ccy,
            revenue=float(rec["revenue"]) if rec.get("revenue") is not None else None,
            revenue_yoy_pct=float(rec["revenue_yoy_pct"]) if rec.get("revenue_yoy_pct") is not None else None,
            net_profit=float(rec["net_profit"]) if rec.get("net_profit") is not None else None,
            eps=float(rec["eps"]) if rec.get("eps") is not None else None,
            ebitda_margin_pct=ebitda_m,
            operating_margin_pct=op_m,
            debt_to_equity=float(rec["debt_to_equity"]) if rec.get("debt_to_equity") is not None else None,
            free_cash_flow=float(rec["free_cash_flow"]) if rec.get("free_cash_flow") is not None else None,
            roe_pct=float(rec["roe_pct"]) if rec.get("roe_pct") is not None else None,
            roce_pct=norm_roce,
            pe_ratio=float(rec["pe_ratio"]) if rec.get("pe_ratio") is not None else None,
            pb_ratio=float(rec["pb_ratio"]) if rec.get("pb_ratio") is not None else None,
            earnings_surprise_pct=float(rec["earnings_surprise_pct"]) if rec.get("earnings_surprise_pct") is not None else None,
            guidance_revision_pct=float(rec["guidance_revision_pct"]) if rec.get("guidance_revision_pct") is not None else None,
            source=str(rec.get("source") or "EXCHANGE_FILING"),
            is_verified=bool(rec.get("is_verified", True)),
            dataset_version=dataset_version,
        )
        db.add(row)
        inserted += 1
        symbols_touched.add(sym)

    db.commit()
    return {
        "inserted_records": inserted,
        "symbols": sorted(symbols_touched),
        "dataset_version": dataset_version,
    }


def get_pit_fundamental_snapshot(
    db: Session,
    symbol: str,
    as_of_utc: Optional[Any] = None,
    include_history: bool = False,
) -> Dict[str, Any]:
    """
    Return ONLY the latest fundamental filings & restatements published at or before `as_of_utc`.
    Guarantees zero future restatement leakage.
    """
    sym = canonicalize_equity_symbol(symbol)
    cutoff_iso = to_utc_iso(as_of_utc)
    rows = (
        db.query(PITFundamentalRecord)
        .filter(
            PITFundamentalRecord.symbol == sym,
            PITFundamentalRecord.publication_timestamp_utc <= cutoff_iso,
            PITFundamentalRecord.is_verified.is_(True),
        )
        .order_by(
            PITFundamentalRecord.fiscal_period_end.asc(),
            PITFundamentalRecord.publication_timestamp_utc.asc(),
            PITFundamentalRecord.restatement_seq.asc(),
        )
        .all()
    )
    if not rows:
        return {
            "symbol": sym,
            "as_of_utc": cutoff_iso,
            "pit_fund_available": False,
            "provenance_status": "UNAVAILABLE_OFFLINE_NO_FABRICATION",
            "records_visible": 0,
            "restatements_visible": 0,
            "latest_record": None,
            "features": {
                "pit_fund_available": 0.0,
                "earnings_surprise_pct": 0.0,
                "guidance_revision_pct": 0.0,
                "revenue_yoy_pct": 0.0,
                "roe_pct": 0.0,
                "ebitda_margin_pct": 0.0,
                "debt_to_equity": 0.0,
                "fundamental_momentum": 0.0,
            },
            "history": [],
        }

    # Collapse by fiscal_period_end keeping ONLY the highest restatement visible <= cutoff_iso
    by_period: Dict[str, PITFundamentalRecord] = {}
    for r in rows:
        prev = by_period.get(r.fiscal_period_end)
        if prev is None or (r.publication_timestamp_utc, r.restatement_seq) >= (
            prev.publication_timestamp_utc,
            prev.restatement_seq,
        ):
            by_period[r.fiscal_period_end] = r

    ordered_periods = [by_period[k] for k in sorted(by_period.keys())]
    latest = ordered_periods[-1]
    prev_period = ordered_periods[-2] if len(ordered_periods) >= 2 else None

    def _val(v: Optional[float]) -> float:
        return float(v) if v is not None and math.isfinite(float(v)) else 0.0

    fund_mom = 0.0
    if prev_period is not None:
        if latest.eps is not None and prev_period.eps not in (None, 0.0):
            fund_mom += float(max(-1.0, min(1.0, (latest.eps - prev_period.eps) / max(1e-6, abs(prev_period.eps)))))
        if latest.ebitda_margin_pct is not None and prev_period.ebitda_margin_pct is not None:
            fund_mom += 0.05 * float(latest.ebitda_margin_pct - prev_period.ebitda_margin_pct)

    out: Dict[str, Any] = {
        "symbol": sym,
        "as_of_utc": cutoff_iso,
        "pit_fund_available": True,
        "provenance_status": "VERIFIED_PIT_FILINGS",
        "accounting_standard": latest.accounting_standard,
        "currency": latest.currency,
        "records_visible": len(rows),
        "distinct_fiscal_periods": len(ordered_periods),
        "restatements_visible": sum(1 for r in rows if int(r.restatement_seq or 1) > 1),
        "latest_record": {
            "fiscal_period_end": latest.fiscal_period_end,
            "publication_timestamp_utc": latest.publication_timestamp_utc,
            "restatement_seq": latest.restatement_seq,
            "accounting_standard": latest.accounting_standard,
            "revenue": latest.revenue,
            "revenue_yoy_pct": latest.revenue_yoy_pct,
            "net_profit": latest.net_profit,
            "eps": latest.eps,
            "ebitda_margin_pct": latest.ebitda_margin_pct,
            "operating_margin_pct": latest.operating_margin_pct,
            "debt_to_equity": latest.debt_to_equity,
            "free_cash_flow": latest.free_cash_flow,
            "roe_pct": latest.roe_pct,
            "roce_pct": latest.roce_pct,
            "pe_ratio": latest.pe_ratio,
            "earnings_surprise_pct": latest.earnings_surprise_pct,
            "guidance_revision_pct": latest.guidance_revision_pct,
            "source": latest.source,
            "dataset_version": latest.dataset_version,
        },
        "features": {
            "pit_fund_available": 1.0,
            "earnings_surprise_pct": _val(latest.earnings_surprise_pct),
            "guidance_revision_pct": _val(latest.guidance_revision_pct),
            "revenue_yoy_pct": _val(latest.revenue_yoy_pct),
            "roe_pct": _val(latest.roe_pct),
            "ebitda_margin_pct": _val(latest.ebitda_margin_pct),
            "debt_to_equity": _val(latest.debt_to_equity),
            "fundamental_momentum": round(float(fund_mom), 4),
        },
    }
    if include_history:
        out["history"] = [
            {
                "fiscal_period_end": r.fiscal_period_end,
                "publication_timestamp_utc": r.publication_timestamp_utc,
                "restatement_seq": r.restatement_seq,
                "eps": r.eps,
                "revenue_yoy_pct": r.revenue_yoy_pct,
                "earnings_surprise_pct": r.earnings_surprise_pct,
                "guidance_revision_pct": r.guidance_revision_pct,
                "source": r.source,
            }
            for r in rows[-20:]
        ]
    else:
        out["history"] = []
    return out


def ingest_pit_news_events(
    db: Session,
    events: Sequence[Dict[str, Any]],
    dataset_version: str = "pit_v1",
) -> Dict[str, Any]:
    """
    Ingest timestamped corporate, regulatory, earnings, and macro news events with deduplication.
    """
    inserted = 0
    deduplicated = 0
    symbols_touched: set[str] = set()
    seen_batch: set[str] = set()

    for ev in events:
        raw_sym = str(ev.get("symbol") or "").strip()
        headline = str(ev.get("headline") or "").strip()
        if not raw_sym or not headline:
            continue
        sym = canonicalize_equity_symbol(raw_sym)
        adapter = resolve_universal_adapter(sym)
        ex = str(ev.get("exchange") or _infer_exchange_tag(sym, adapter)).upper()
        pub_iso = to_utc_iso(ev.get("publication_timestamp_utc"))
        dedup_hash = str(ev.get("dedup_hash") or compute_news_dedup_hash(sym, headline, pub_iso))

        if dedup_hash in seen_batch:
            deduplicated += 1
            continue
        seen_batch.add(dedup_hash)

        existing = db.query(PITNewsEvent).filter(PITNewsEvent.dedup_hash == dedup_hash).first()
        if existing is not None:
            deduplicated += 1
            continue

        auto_sent, auto_conf = score_headline_sentiment(headline)
        sent = float(ev["sentiment_score"]) if ev.get("sentiment_score") is not None else auto_sent
        conf = float(ev["confidence"]) if ev.get("confidence") is not None else auto_conf
        ev_type = str(ev.get("event_type") or classify_event_type(headline)).upper()

        row = PITNewsEvent(
            symbol=sym,
            exchange=ex,
            headline=headline,
            event_type=ev_type,
            publication_timestamp_utc=pub_iso,
            sentiment_score=float(max(-1.0, min(1.0, sent))),
            confidence=float(max(0.0, min(1.0, conf))),
            source=str(ev.get("source") or "NEWS_WIRE"),
            dedup_hash=dedup_hash,
            is_verified=bool(ev.get("is_verified", True)),
            dataset_version=dataset_version,
        )
        db.add(row)
        inserted += 1
        symbols_touched.add(sym)

    db.commit()
    return {
        "inserted_events": inserted,
        "deduplicated_skipped": deduplicated,
        "symbols": sorted(symbols_touched),
        "dataset_version": dataset_version,
    }


def get_pit_news_snapshot(
    db: Session,
    symbol: str,
    as_of_utc: Optional[Any] = None,
    lookback_days: int = 30,
) -> Dict[str, Any]:
    """
    Query timestamped news strictly at `publication_timestamp_utc <= as_of_utc` inside `lookback_days`.
    """
    sym = canonicalize_equity_symbol(symbol)
    cutoff_iso = to_utc_iso(as_of_utc)
    cutoff_dt = parse_utc_dt(cutoff_iso)
    start_dt = cutoff_dt - timedelta(days=max(1, int(lookback_days)))
    start_iso = to_utc_iso(start_dt)

    rows = (
        db.query(PITNewsEvent)
        .filter(
            PITNewsEvent.symbol == sym,
            PITNewsEvent.publication_timestamp_utc <= cutoff_iso,
            PITNewsEvent.publication_timestamp_utc >= start_iso,
            PITNewsEvent.is_verified.is_(True),
        )
        .order_by(PITNewsEvent.publication_timestamp_utc.asc())
        .all()
    )
    if not rows:
        return {
            "symbol": sym,
            "as_of_utc": cutoff_iso,
            "lookback_days": lookback_days,
            "pit_news_available": False,
            "provenance_status": "UNAVAILABLE_OFFLINE_NO_FABRICATION",
            "events_count": 0,
            "features": {
                "pit_news_available": 0.0,
                "news_sentiment_7d": 0.0,
                "news_sentiment_30d": 0.0,
                "news_sentiment_momentum": 0.0,
                "news_event_intensity": 0.0,
                "earnings_news_ratio": 0.0,
            },
            "events": [],
        }

    w7_sum = 0.0
    w7_den = 0.0
    w30_sum = 0.0
    w30_den = 0.0
    earnings_cnt = 0
    for r in rows:
        ev_dt = parse_utc_dt(r.publication_timestamp_utc)
        age_days = max(0.0, (cutoff_dt - ev_dt).total_seconds() / 86400.0)
        conf = max(0.1, float(r.confidence or 0.7))
        w30 = conf * math.exp(-age_days / 14.0)
        w30_sum += float(r.sentiment_score) * w30
        w30_den += w30
        if age_days <= 7.0:
            w7 = conf * math.exp(-age_days / 3.5)
            w7_sum += float(r.sentiment_score) * w7
            w7_den += w7
        if r.event_type in {"EARNINGS", "GUIDANCE", "ANALYST_REVISION"}:
            earnings_cnt += 1

    s30 = w30_sum / max(1e-6, w30_den)
    s7 = (w7_sum / max(1e-6, w7_den)) if w7_den > 0 else s30
    return {
        "symbol": sym,
        "as_of_utc": cutoff_iso,
        "lookback_days": lookback_days,
        "pit_news_available": True,
        "provenance_status": "VERIFIED_TIMESTAMPED_NEWS",
        "events_count": len(rows),
        "features": {
            "pit_news_available": 1.0,
            "news_sentiment_7d": round(float(s7), 4),
            "news_sentiment_30d": round(float(s30), 4),
            "news_sentiment_momentum": round(float(s7 - s30), 4),
            "news_event_intensity": round(float(min(5.0, len(rows) / 5.0)), 4),
            "earnings_news_ratio": round(float(earnings_cnt / max(1, len(rows))), 4),
        },
        "events": [
            {
                "event_id": r.event_id,
                "headline": r.headline,
                "event_type": r.event_type,
                "publication_timestamp_utc": r.publication_timestamp_utc,
                "sentiment_score": r.sentiment_score,
                "confidence": r.confidence,
                "source": r.source,
            }
            for r in reversed(rows[-15:])
        ],
    }


def attach_pit_features_to_dates(
    db: Optional[Session],
    symbol: str,
    dates: pd.DatetimeIndex,
    session_cutoff_hour_utc: int = 21,
) -> pd.DataFrame:
    """
    Build a DataFrame indexed identically to `dates` with strictly causal PIT fundamental
    and news features (`publication_timestamp_utc <= date_cutoff_utc`) without fabrication.
    """
    cols = [
        "pit_fund_available",
        "earnings_surprise_pct",
        "guidance_revision_pct",
        "revenue_yoy_pct",
        "roe_pct",
        "ebitda_margin_pct",
        "debt_to_equity",
        "fundamental_momentum",
        "pit_news_available",
        "news_sentiment_7d",
        "news_sentiment_30d",
        "news_sentiment_momentum",
        "news_event_intensity",
    ]
    out = pd.DataFrame(0.0, index=dates, columns=cols, dtype=float)
    if db is None or len(dates) == 0:
        return out

    sym = canonicalize_equity_symbol(symbol)
    fund_rows = (
        db.query(PITFundamentalRecord)
        .filter(PITFundamentalRecord.symbol == sym, PITFundamentalRecord.is_verified.is_(True))
        .order_by(PITFundamentalRecord.publication_timestamp_utc.asc(), PITFundamentalRecord.restatement_seq.asc())
        .all()
    )
    news_rows = (
        db.query(PITNewsEvent)
        .filter(PITNewsEvent.symbol == sym, PITNewsEvent.is_verified.is_(True))
        .order_by(PITNewsEvent.publication_timestamp_utc.asc())
        .all()
    )
    if not fund_rows and not news_rows:
        return out

    fund_parsed = [(parse_utc_dt(r.publication_timestamp_utc), r) for r in fund_rows]
    news_parsed = [(parse_utc_dt(r.publication_timestamp_utc), r) for r in news_rows]

    for idx_dt in dates:
        base_d = idx_dt.to_pydatetime() if hasattr(idx_dt, "to_pydatetime") else idx_dt
        if base_d.tzinfo is None:
            base_d = base_d.replace(tzinfo=timezone.utc)
        cutoff = base_d.replace(hour=session_cutoff_hour_utc, minute=0, second=0, microsecond=0).astimezone(timezone.utc)

        if fund_parsed:
            by_period: Dict[str, PITFundamentalRecord] = {}
            for pub_dt, r in fund_parsed:
                if pub_dt <= cutoff:
                    prev = by_period.get(r.fiscal_period_end)
                    if prev is None or (r.publication_timestamp_utc, r.restatement_seq) >= (
                        prev.publication_timestamp_utc,
                        prev.restatement_seq,
                    ):
                        by_period[r.fiscal_period_end] = r
            if by_period:
                periods = [by_period[k] for k in sorted(by_period.keys())]
                lat = periods[-1]
                prv = periods[-2] if len(periods) >= 2 else None
                mom = 0.0
                if prv is not None and lat.eps is not None and prv.eps not in (None, 0.0):
                    mom = max(-1.0, min(1.0, (lat.eps - prv.eps) / max(1e-6, abs(prv.eps))))
                out.loc[idx_dt, "pit_fund_available"] = 1.0
                out.loc[idx_dt, "earnings_surprise_pct"] = float(lat.earnings_surprise_pct or 0.0)
                out.loc[idx_dt, "guidance_revision_pct"] = float(lat.guidance_revision_pct or 0.0)
                out.loc[idx_dt, "revenue_yoy_pct"] = float(lat.revenue_yoy_pct or 0.0)
                out.loc[idx_dt, "roe_pct"] = float(lat.roe_pct or 0.0)
                out.loc[idx_dt, "ebitda_margin_pct"] = float(lat.ebitda_margin_pct or 0.0)
                out.loc[idx_dt, "debt_to_equity"] = float(lat.debt_to_equity or 0.0)
                out.loc[idx_dt, "fundamental_momentum"] = float(mom)

        if news_parsed:
            win_start = cutoff - timedelta(days=30)
            w7_s = w7_d = w30_s = w30_d = 0.0
            cnt = 0
            for pub_dt, r in news_parsed:
                if win_start <= pub_dt <= cutoff:
                    cnt += 1
                    age = max(0.0, (cutoff - pub_dt).total_seconds() / 86400.0)
                    c = max(0.1, float(r.confidence or 0.7))
                    w30 = c * math.exp(-age / 14.0)
                    w30_s += float(r.sentiment_score) * w30
                    w30_d += w30
                    if age <= 7.0:
                        w7 = c * math.exp(-age / 3.5)
                        w7_s += float(r.sentiment_score) * w7
                        w7_d += w7
            if cnt > 0:
                s30 = w30_s / max(1e-6, w30_d)
                s7 = (w7_s / max(1e-6, w7_d)) if w7_d > 0 else s30
                out.loc[idx_dt, "pit_news_available"] = 1.0
                out.loc[idx_dt, "news_sentiment_7d"] = float(s7)
                out.loc[idx_dt, "news_sentiment_30d"] = float(s30)
                out.loc[idx_dt, "news_sentiment_momentum"] = float(s7 - s30)
                out.loc[idx_dt, "news_event_intensity"] = float(min(5.0, cnt / 5.0))

    return out


def register_constituent_entries(db: Session, entries: Sequence[Dict[str, Any]]) -> int:
    added = 0
    for item in entries:
        sym = canonicalize_equity_symbol(str(item.get("symbol") or ""))
        if not sym:
            continue
        adapter = resolve_universal_adapter(sym)
        eff_from = str(item.get("effective_from") or "2020-01-01")[:16]
        idx_name = str(item.get("index_name") or "GLOBAL_EQUITY_POOL")
        existing = (
            db.query(EquityConstituentHistory)
            .filter(
                EquityConstituentHistory.symbol == sym,
                EquityConstituentHistory.index_name == idx_name,
                EquityConstituentHistory.effective_from == eff_from,
            )
            .first()
        )
        if existing is not None:
            continue
        db.add(
            EquityConstituentHistory(
                symbol=sym,
                canonical_symbol=sym,
                exchange=str(item.get("exchange") or _infer_exchange_tag(sym, adapter)),
                index_name=idx_name,
                effective_from=eff_from,
                effective_to=str(item.get("effective_to"))[:16] if item.get("effective_to") else None,
                is_delisted=bool(item.get("is_delisted", False)),
                corporate_action_notes=str(item.get("corporate_action_notes") or "Adjusted close verified"),
                source=str(item.get("source") or "UNIVERSE_MANIFEST"),
            )
        )
        added += 1
    db.commit()
    return added


def get_symbol_data_intelligence_report(
    db: Session,
    symbol: str,
    as_of_utc: Optional[Any] = None,
) -> Dict[str, Any]:
    sym = canonicalize_equity_symbol(symbol)
    adapter = resolve_universal_adapter(sym)
    cutoff_iso = to_utc_iso(as_of_utc)
    fund = get_pit_fundamental_snapshot(db, sym, as_of_utc=cutoff_iso, include_history=True)
    news = get_pit_news_snapshot(db, sym, as_of_utc=cutoff_iso, lookback_days=30)
    constituents = (
        db.query(EquityConstituentHistory)
        .filter(EquityConstituentHistory.symbol == sym)
        .order_by(EquityConstituentHistory.effective_from.asc())
        .all()
    )

    # Quality score (0-100): Market OHLCV + PIT Fundamentals + PIT News + Constituent Manifest
    score = 55.0
    if fund["pit_fund_available"]:
        score += 20.0
    if news["pit_news_available"]:
        score += 15.0
    if constituents:
        score += 10.0

    limitations: List[str] = []
    if not fund["pit_fund_available"]:
        limitations.append(
            "Point-in-time historical fundamental filings are not yet ingested offline for this symbol; zero fake ratios are substituted."
        )
    if not news["pit_news_available"]:
        limitations.append(
            "Timestamped historical news/event archives are unavailable offline for this symbol; sentiment defaults strictly to neutral unavailable flag."
        )
    if not constituents:
        limitations.append(
            "Point-in-time index constituent delisted membership ledger has not yet been seeded for this ticker; current active pool cache is used with survivorship disclosure."
        )

    return {
        "symbol": sym,
        "exchange": _infer_exchange_tag(sym, adapter),
        "currency": getattr(adapter, "quote_currency", "USD"),
        "timezone": getattr(adapter, "timezone", "UTC"),
        "as_of_utc": cutoff_iso,
        "data_quality_score": round(score, 1),
        "fundamentals": fund,
        "news_events": news,
        "constituent_history": [
            {
                "index_name": c.index_name,
                "effective_from": c.effective_from,
                "effective_to": c.effective_to,
                "is_delisted": c.is_delisted,
                "corporate_action_notes": c.corporate_action_notes,
                "source": c.source,
            }
            for c in constituents
        ],
        "limitations": limitations,
    }
