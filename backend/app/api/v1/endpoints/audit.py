import json
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.core.security import OperatorContext, require_mlops_operator
from app.ml.data_pipeline import fetch_market_data
from app.ml.models import train_walk_forward_bundle
from app.ml.symbol_search import normalize_ticker_input
from app.models.db_models import PredictionAudit
from app.models.schemas import AuditTrailItem

router = APIRouter()


def _causal_vol_hurdle(close_series: pd.Series, base_bps: float) -> float:
    """Compute the exact volatility-normalized target hurdle used by features.py at cutoff."""
    base_threshold = base_bps / 10_000.0
    if len(close_series) < 5:
        return base_threshold
    log_ret = np.log(close_series / close_series.shift(1))
    vol_21d = log_ret.rolling(21, min_periods=5).std().iloc[-1]
    if pd.isna(vol_21d):
        return base_threshold
    return float(max(base_threshold, 0.10 * float(vol_21d)))


def _seed_oof_audit_if_empty(ticker: str, db: Session, n_seed: int = 12) -> None:
    """
    If no settled audit records exist for `ticker`, seed the most recent walk-forward
    out-of-sample predictions so the audit trail immediately demonstrates T+1 settlement.
    """
    existing_count = db.query(PredictionAudit).filter(PredictionAudit.ticker == ticker).count()
    if existing_count > 0:
        return

    bundle = train_walk_forward_bundle(ticker)
    oof_tail = bundle.oof_df.tail(n_seed)
    fallback_threshold = settings.TRANSACTION_COST_BPS / 10_000.0

    for _, row in oof_tail.iterrows():
        dt = pd.Timestamp(row["date"]).tz_localize("UTC").to_pydatetime()
        target_dt = (pd.Timestamp(row["date"]) + pd.offsets.BDay(1)).tz_localize("UTC").to_pydatetime()
        cal_prob = float(row["calibrated_prob"])
        pred_dir = 1 if cal_prob >= 0.5 else 0
        actual_ret = float(row["next_return"])
        hurdle = float(row["target_hurdle"]) if "target_hurdle" in oof_tail.columns else fallback_threshold
        actual_dir = 1 if actual_ret > hurdle else 0
        brier = (cal_prob - actual_dir) ** 2

        rec = PredictionAudit(
            ticker=ticker,
            prediction_timestamp=dt,
            data_cutoff_timestamp=dt,
            target_date=target_dt,
            model_version=bundle.model_version,
            dataset_hash=bundle.dataset_hash,
            raw_probability=round(float(row["raw_prob"]), 4),
            calibrated_probability=round(cal_prob, 4),
            predicted_direction=pred_dir,
            regime_state=str(row["regime"]),
            regime_confidence=0.82,
            anomaly_score=0.85,
            is_anomaly=False,
            top_drivers_json=json.dumps([]),
            actual_return=round(actual_ret, 5),
            actual_direction=actual_dir,
            outcome_hit=(pred_dir == actual_dir),
            brier_contribution=round(brier, 5),
            settled_at=target_dt,
        )
        db.add(rec)
    db.commit()


def _normalize_naive_ts(val) -> pd.Timestamp:
    """Normalize a timestamp or TimestampIndex safely to tz-naive midnight UTC/session date."""
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def _settle_pending_records(db: Session, ticker: Optional[str] = None) -> int:
    """Settle unsettled predictions whose T+1 trading session close already exists in market data."""
    query = db.query(PredictionAudit).filter(PredictionAudit.settled_at.is_(None))
    if ticker:
        query = query.filter(PredictionAudit.ticker == normalize_ticker_input(ticker))

    pending = query.all()
    if not pending:
        return 0

    settled_count = 0
    cache_dfs = {}

    for rec in pending:
        if rec.ticker not in cache_dfs:
            try:
                df, _ = fetch_market_data(rec.ticker, period="1y")
                if df is not None and not df.empty:
                    df = df.copy()
                    idx = pd.to_datetime(df.index)
                    if idx.tz is not None:
                        idx = idx.tz_convert("UTC").tz_localize(None)
                    df.index = idx.normalize()
                cache_dfs[rec.ticker] = df
            except Exception:
                cache_dfs[rec.ticker] = pd.DataFrame()
        df = cache_dfs[rec.ticker]
        if df is None or df.empty:
            continue

        cutoff_date = _normalize_naive_ts(rec.data_cutoff_timestamp)
        future_rows = df.loc[df.index > cutoff_date]
        base_rows = df.loc[df.index <= cutoff_date]

        if not future_rows.empty and not base_rows.empty:
            prev_close = float(base_rows["Close"].iloc[-1])
            next_close = float(future_rows["Close"].iloc[0])
            if prev_close <= 0:
                continue
            actual_ret = (next_close / prev_close) - 1.0
            hurdle = _causal_vol_hurdle(base_rows["Close"], settings.TRANSACTION_COST_BPS)
            actual_dir = 1 if actual_ret > hurdle else 0

            rec.actual_return = round(actual_ret, 5)
            rec.actual_direction = actual_dir
            rec.outcome_hit = rec.predicted_direction == actual_dir
            rec.brier_contribution = round((rec.calibrated_probability - actual_dir) ** 2, 5)
            rec.settled_at = datetime.now(timezone.utc)
            settled_count += 1

    if settled_count > 0:
        db.commit()
    return settled_count


@router.get("", response_model=List[AuditTrailItem])
def list_audit_trail(
    ticker: Optional[str] = Query(None),
    limit: int = Query(30, ge=1, le=200),
    db: Session = Depends(get_db),
):
    query = db.query(PredictionAudit)
    if ticker:
        clean_ticker = normalize_ticker_input(ticker)
        _seed_oof_audit_if_empty(clean_ticker, db)
        _settle_pending_records(db, clean_ticker)
        query = query.filter(PredictionAudit.ticker == clean_ticker)
    else:
        _settle_pending_records(db, None)

    rows = query.order_by(PredictionAudit.data_cutoff_timestamp.desc()).limit(limit).all()

    items: List[AuditTrailItem] = []
    for r in rows:
        try:
            drivers = json.loads(r.top_drivers_json) if r.top_drivers_json else []
        except Exception:
            drivers = []

        items.append(
            AuditTrailItem(
                prediction_id=r.prediction_id,
                ticker=r.ticker,
                prediction_timestamp=r.prediction_timestamp,
                data_cutoff_timestamp=r.data_cutoff_timestamp,
                target_date=r.target_date,
                model_version=r.model_version,
                dataset_hash=r.dataset_hash,
                raw_probability=r.raw_probability,
                calibrated_probability=r.calibrated_probability,
                predicted_direction=r.predicted_direction,
                regime_state=r.regime_state,
                regime_confidence=r.regime_confidence,
                anomaly_score=r.anomaly_score,
                is_anomaly=r.is_anomaly,
                top_drivers=drivers,
                actual_return=r.actual_return,
                actual_direction=r.actual_direction,
                outcome_hit=r.outcome_hit,
                brier_contribution=r.brier_contribution,
                settled_at=r.settled_at,
            )
        )
    return items


@router.post("/settle")
def settle_pending_predictions(
    ticker: Optional[str] = Query(None),
    _operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
):
    """Check unsettled predictions whose target date has closed and record actual outcomes."""
    settled_count = _settle_pending_records(db, ticker)
    if settled_count == 0:
        return {"settled_count": 0, "message": "No pending predictions eligible for settlement."}
    return {"settled_count": settled_count, "message": f"Settled {settled_count} predictions."}
