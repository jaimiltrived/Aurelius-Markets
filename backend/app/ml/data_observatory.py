from datetime import datetime, timezone
import json
from typing import Any, Dict, List

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import CACHE_DIR
from app.ml.asset_adapters import (
    AssetAdapterSpec,
    _UNIVERSAL_CATALOG,
    adapter_cutoff_utc,
    resolve_universal_adapter,
)
from app.ml.data_pipeline import (
    fetch_market_data_with_meta,
    sanitize_ticker_for_filename,
    validate_ohlcv_integrity,
)
from app.ml.data_providers import check_all_providers_health
from app.models.db_models import DataProvenanceLog


def audit_single_asset_provenance(spec: AssetAdapterSpec) -> Dict[str, Any]:
    """
    Audit a registered asset adapter's cached dataset for freshness, gaps/missing sessions,
    duplicates, raw pre-repair integrity warnings, and forecast readiness.
    """
    safe_name = sanitize_ticker_for_filename(spec.canonical_symbol)
    cache_path = CACHE_DIR / f"{safe_name}_5y.parquet"
    meta_path = cache_path.with_suffix(".meta.json")
    now_utc = datetime.now(timezone.utc)

    base: Dict[str, Any] = {
        "instrument_id": spec.instrument_id,
        "symbol": spec.canonical_symbol,
        "display_name": spec.display_name,
        "asset_class": spec.asset_class,
        "quote_currency": spec.quote_currency,
        "exchange_or_source": spec.exchange_or_source,
        "trading_calendar": spec.trading_calendar,
        "timezone": spec.timezone,
        "publication_lag_days": spec.publication_lag_days,
        "corporate_action_or_roll_treatment": spec.corporate_action_or_roll_treatment,
    }

    if not cache_path.exists():
        return {
            **base,
            "provider": "none",
            "data_source": "missing_offline",
            "data_available": False,
            "forecast_ready": False,
            "freshness_status": "MISSING",
            "freshness_age_hours": None,
            "data_cutoff_utc": None,
            "available_start": None,
            "available_end": None,
            "history_bars": 0,
            "missing_sessions_count": 0,
            "missing_ratio_pct": 100.0,
            "duplicate_dates_count": 0,
            "integrity_passed": False,
            "raw_integrity_warnings": ["No verified non-synthetic cache file found locally"],
        }

    meta: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    is_syn = meta.get("data_source") == "synthetic_fallback" or bool(meta.get("synthetic", False))
    if is_syn:
        return {
            **base,
            "provider": "synthetic_blocked",
            "data_source": "synthetic_fallback",
            "data_available": False,
            "forecast_ready": False,
            "freshness_status": "BLOCKED_SYNTHETIC",
            "freshness_age_hours": None,
            "data_cutoff_utc": None,
            "available_start": None,
            "available_end": None,
            "history_bars": 0,
            "missing_sessions_count": 0,
            "missing_ratio_pct": 100.0,
            "duplicate_dates_count": 0,
            "integrity_passed": False,
            "raw_integrity_warnings": ["Cache rejected due to synthetic provenance flag"],
        }

    try:
        df = pd.read_parquet(cache_path)
    except Exception as exc:
        return {
            **base,
            "provider": "corrupt_cache",
            "data_source": "read_error",
            "data_available": False,
            "forecast_ready": False,
            "freshness_status": "CORRUPT",
            "freshness_age_hours": None,
            "data_cutoff_utc": None,
            "available_start": None,
            "available_end": None,
            "history_bars": 0,
            "missing_sessions_count": 0,
            "missing_ratio_pct": 100.0,
            "duplicate_dates_count": 0,
            "integrity_passed": False,
            "raw_integrity_warnings": [f"Parquet read error: {exc}"],
        }

    if df.empty:
        return {
            **base,
            "provider": meta.get("provider", "unknown"),
            "data_source": "empty_cache",
            "data_available": False,
            "forecast_ready": False,
            "freshness_status": "MISSING",
            "freshness_age_hours": None,
            "data_cutoff_utc": None,
            "available_start": None,
            "available_end": None,
            "history_bars": 0,
            "missing_sessions_count": 0,
            "missing_ratio_pct": 100.0,
            "duplicate_dates_count": 0,
            "integrity_passed": False,
            "raw_integrity_warnings": ["Empty OHLCV cache file"],
        }

    integrity = validate_ohlcv_integrity(df)
    start_dt = pd.Timestamp(df.index[0])
    end_dt = pd.Timestamp(df.index[-1])
    cutoff_ts = adapter_cutoff_utc(end_dt, spec)
    age_hours = max(0.0, (now_utc - cutoff_ts).total_seconds() / 3600.0)

    if age_hours <= 36.0:
        fresh_status = "FRESH"
    elif age_hours <= 168.0:
        fresh_status = "AGING"
    else:
        fresh_status = "STALE"

    if spec.trading_calendar == "CRYPTO_24X7":
        expected_grid = pd.date_range(start=start_dt, end=end_dt, freq="D")
    else:
        expected_grid = pd.bdate_range(start=start_dt, end=end_dt)

    actual_dates = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize().unique()
    missing_cnt = int(max(0, len(expected_grid) - len(actual_dates)))
    missing_ratio = (missing_cnt / max(1, len(expected_grid))) * 100.0

    raw_warnings = list(meta.get("raw_integrity_warnings", [])) or list(integrity["warnings"])
    bars = int(len(df))

    return {
        **base,
        "provider": meta.get("provider", "yahoo_finance"),
        "data_source": meta.get("data_source", "verified_local_cache"),
        "adjusted": bool(meta.get("adjusted", spec.asset_class in {"equity"})),
        "retrieval_timestamp_utc": meta.get("retrieval_timestamp_utc") or meta.get("ingested_at"),
        "revision_status": meta.get("revision_status", "final_or_market_close"),
        "provider_limitation": meta.get("provider_limitation", spec.corporate_action_or_roll_treatment),
        "data_available": True,
        "forecast_ready": bool(integrity["passed"] and bars >= spec.minimum_history_bars),
        "freshness_status": fresh_status,
        "freshness_age_hours": round(age_hours, 1),
        "data_cutoff_utc": cutoff_ts.isoformat(),
        "available_start": start_dt.strftime("%Y-%m-%d"),
        "available_end": end_dt.strftime("%Y-%m-%d"),
        "history_bars": bars,
        "missing_sessions_count": missing_cnt,
        "missing_ratio_pct": round(missing_ratio, 2),
        "duplicate_dates_count": int(integrity["duplicate_dates"]),
        "integrity_passed": bool(integrity["passed"]),
        "raw_integrity_warnings": raw_warnings,
    }


def build_data_observatory_snapshot(db: Session) -> Dict[str, Any]:
    """
    Aggregate provider health, 7-asset-class coverage summary, FX pair readiness,
    per-asset data quality metrics, and recent ingestion ledger records.
    """
    providers = check_all_providers_health()
    assets = [audit_single_asset_provenance(spec) for spec in _UNIVERSAL_CATALOG]

    coverage_by_class: Dict[str, Dict[str, int]] = {}
    for row in assets:
        cls = row["asset_class"]
        if cls not in coverage_by_class:
            coverage_by_class[cls] = {"total": 0, "available": 0, "forecast_ready": 0, "stale": 0, "missing": 0}
        coverage_by_class[cls]["total"] += 1
        if row["data_available"]:
            coverage_by_class[cls]["available"] += 1
        if row["forecast_ready"]:
            coverage_by_class[cls]["forecast_ready"] += 1
        if row["freshness_status"] == "STALE":
            coverage_by_class[cls]["stale"] += 1
        if row["freshness_status"] == "MISSING":
            coverage_by_class[cls]["missing"] += 1

    fx_pairs = [a for a in assets if a["asset_class"] == "forex"]
    logs = (
        db.query(DataProvenanceLog)
        .order_by(DataProvenanceLog.ingested_at.desc())
        .limit(20)
        .all()
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "providers": providers,
        "total_catalog_assets": len(assets),
        "available_assets": sum(1 for a in assets if a["data_available"]),
        "forecast_ready_assets": sum(1 for a in assets if a["forecast_ready"]),
        "coverage_by_class": coverage_by_class,
        "fx_conversion_readiness": [
            {
                "symbol": fx["symbol"],
                "display_name": fx["display_name"],
                "freshness_status": fx["freshness_status"],
                "available": fx["data_available"],
            }
            for fx in fx_pairs
        ],
        "assets": assets,
        "recent_ingestion_logs": [
            {
                "log_id": r.log_id,
                "symbol": r.symbol,
                "asset_class": r.asset_class,
                "provider": r.provider,
                "data_source": r.data_source,
                "freshness_age_hours": r.freshness_age_hours,
                "missing_bars_count": r.missing_bars_count,
                "duplicate_bars_count": r.duplicate_bars_count,
                "integrity_passed": r.integrity_passed,
                "dataset_hash": r.dataset_hash,
                "coverage_start": r.coverage_start,
                "coverage_end": r.coverage_end,
                "ingested_at": r.ingested_at.isoformat(),
            }
            for r in logs
        ],
    }


def ingest_and_log_asset(raw_query: str, db: Session) -> Dict[str, Any]:
    """
    Explicitly trigger multi-provider refresh for `raw_query`, validate pre/post OHLCV integrity,
    and record the ingestion outcome in DataProvenanceLog.
    """
    spec = resolve_universal_adapter(raw_query)
    df, dataset_hash, snap = fetch_market_data_with_meta(spec.canonical_symbol, period="5y", force_refresh=True)
    audited = audit_single_asset_provenance(spec)

    if snap.data_source == "synthetic_fallback":
        audited["data_source"] = "synthetic_fallback"
        audited["provider"] = "none_offline_synthetic_blocked"
        audited["forecast_ready"] = False
        audited["integrity_passed"] = False

    start_s = pd.Timestamp(df.index[0]).strftime("%Y-%m-%d") if not df.empty else None
    end_s = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d") if not df.empty else None

    log_entry = DataProvenanceLog(
        symbol=spec.canonical_symbol,
        asset_class=spec.asset_class,
        provider=audited.get("provider", "unknown"),
        data_source=snap.data_source,
        freshness_age_hours=float(audited.get("freshness_age_hours") or 0.0),
        missing_bars_count=int(audited.get("missing_sessions_count") or 0),
        duplicate_bars_count=int(audited.get("duplicate_dates_count") or 0),
        integrity_passed=bool(snap.integrity_passed),
        raw_warnings_json=json.dumps(snap.raw_integrity_warnings),
        dataset_hash=dataset_hash,
        coverage_start=start_s,
        coverage_end=end_s,
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    return {
        "log_id": log_entry.log_id,
        "dataset_hash": dataset_hash,
        "snapshot_source": snap.data_source,
        "snapshot_integrity_passed": snap.integrity_passed,
        "audit": audited,
    }
