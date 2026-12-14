from typing import Any, Dict

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import OperatorContext, require_mlops_operator
from app.ml.asset_adapters import resolve_universal_adapter
from app.ml.data_observatory import (
    audit_single_asset_provenance,
    build_data_observatory_snapshot,
    ingest_and_log_asset,
)

router = APIRouter()


@router.get("/status")
def get_observatory_status(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Return Global Market Data Infrastructure health:
    5 data provider probes, 7-asset-class coverage summary, FX pair readiness,
    per-asset freshness/missing-bars/integrity table, and recent provenance logs.
    """
    return build_data_observatory_snapshot(db)


@router.get("/asset/{symbol}")
def inspect_asset_provenance(symbol: str) -> Dict[str, Any]:
    """Inspect granular provenance, freshness, gaps, and integrity audit for a single instrument."""
    spec = resolve_universal_adapter(symbol)
    return audit_single_asset_provenance(spec)


@router.post("/ingest/{symbol}")
def trigger_asset_ingestion(
    symbol: str,
    _operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Operator-authorized endpoint to refresh OHLCV via multi-provider adapters and log provenance."""
    return ingest_and_log_asset(symbol, db)
