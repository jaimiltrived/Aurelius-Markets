import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.config import ARTIFACTS_DIR
from app.core.database import SessionLocal
from app.ml.backtest import run_walk_forward_backtest
from app.ml.data_pipeline import (
    fetch_cross_asset_context,
    fetch_market_data,
    fetch_market_data_with_meta,
    infer_currency,
    infer_exchange,
    sanitize_ticker_for_filename,
)
from app.ml.drift import analyze_feature_drift
from app.ml.features import FEATURE_COLUMNS, build_features
from app.ml.global_equity_engine import (
    ASSET_CLASS_HORIZONS,
    activate_global_equity_production_snapshot,
    get_active_production_pointer,
    get_global_artifact_path,
    get_global_equity_benchmarks,
    invalidate_shared_panel_cache,
    load_production_global_equity_bundles,
)
from app.ml.models import DEFAULT_PIPELINE_CONFIG, _config_digest, train_walk_forward_bundle
from app.models.db_models import (
    GlobalEquityBenchmarkSnapshot,
    GovernanceEvent,
    ModelRegistryEntry,
    UniversalForecastRecord,
)

logger = logging.getLogger(__name__)

CORE_AUTONOMOUS_WATCHLIST = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "SPY",
    "NVDA",
]


class AutonomousCoordinator:
    """
    Self-running autonomous quantitative MLOps & auto-training coordinator.
    Runs background cycles cleanly without manual user intervention:
    1) Auto-settles matured PredictionAudit (T+1) & UniversalForecastRecord rows.
    2) Monitors market freshness, PSI drift, and Global Equity snapshot readiness.
    3) Automatically trains Challengers, checks chronological out-of-sample gates,
       and promotes verified snapshots to live production with full GovernanceEvent lineage.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cycle_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.enabled: bool = True
        self.running: bool = False
        self.interval_minutes: int = 180
        self.max_model_age_hours: float = 12.0
        self.initial_delay_seconds: int = 12
        self.cycles_completed: int = 0
        self.promoted_count: int = 0
        self.auto_settled_count: int = 0
        self.last_cycle_started_at: Optional[str] = None
        self.last_cycle_finished_at: Optional[str] = None
        self.next_scheduled_run_at: Optional[str] = None
        self.last_status: str = "IDLE"
        self.last_actions: List[str] = []
        self.last_error: Optional[str] = None

    def start(self) -> None:
        """Start background autonomous loop (skipped automatically under pytest unless forced)."""
        if os.environ.get("PYTEST_CURRENT_TEST"):
            logger.info("AutonomousCoordinator skipped under pytest test session.")
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._background_loop,
                name="aurelius-autonomous-trainer",
                daemon=True,
            )
            self._thread.start()
            logger.info("AutonomousCoordinator background daemon started (initial warmup in %ss).", self.initial_delay_seconds)

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)

    def _background_loop(self) -> None:
        if self._stop_event.wait(timeout=self.initial_delay_seconds):
            return
        while not self._stop_event.is_set():
            if self.enabled:
                try:
                    self.run_cycle_once(force_retrain=False)
                except Exception as exc:
                    logger.warning("Autonomous cycle error: %s", exc)
            wait_sec = max(60, int(self.interval_minutes * 60))
            with self._lock:
                self.next_scheduled_run_at = datetime.fromtimestamp(
                    time.time() + wait_sec, tz=timezone.utc
                ).isoformat()
            if self._stop_event.wait(timeout=wait_sec):
                break

    def set_config(
        self,
        enabled: Optional[bool] = None,
        interval_minutes: Optional[int] = None,
        max_model_age_hours: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self.enabled = bool(enabled)
            if interval_minutes is not None:
                self.interval_minutes = max(5, min(1440, int(interval_minutes)))
            if max_model_age_hours is not None:
                self.max_model_age_hours = max(1.0, min(168.0, float(max_model_age_hours)))
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        ptr = get_active_production_pointer()
        with self._lock:
            return {
                "enabled": self.enabled,
                "running": self.running,
                "thread_alive": bool(self._thread and self._thread.is_alive()),
                "interval_minutes": self.interval_minutes,
                "max_model_age_hours": self.max_model_age_hours,
                "cycles_completed": self.cycles_completed,
                "promoted_count": self.promoted_count,
                "auto_settled_count": self.auto_settled_count,
                "last_cycle_started_at": self.last_cycle_started_at,
                "last_cycle_finished_at": self.last_cycle_finished_at,
                "next_scheduled_run_at": self.next_scheduled_run_at,
                "last_status": self.last_status,
                "last_actions": list(self.last_actions),
                "last_error": self.last_error,
                "active_production_snapshot": ptr,
            }

    @staticmethod
    def _settle_universal_records(db: Any) -> int:
        pending = (
            db.query(UniversalForecastRecord)
            .filter(UniversalForecastRecord.settled_at.is_(None))
            .all()
        )
        if not pending:
            return 0
        settled = 0
        dfs: Dict[str, Any] = {}
        for rec in pending:
            if rec.symbol not in dfs:
                df, _, snap = fetch_market_data_with_meta(rec.symbol, period="1y")
                if df is not None and not df.empty and snap.integrity_passed and snap.data_source != "synthetic_fallback":
                    df = df.copy()
                    idx = pd.to_datetime(df.index)
                    if idx.tz is not None:
                        idx = idx.tz_convert("UTC").tz_localize(None)
                    df.index = idx.normalize()
                    dfs[rec.symbol] = df
                else:
                    dfs[rec.symbol] = None
            df = dfs.get(rec.symbol)
            if df is None or df.empty:
                continue
            cutoff_ts = pd.Timestamp(rec.data_cutoff_timestamp)
            if cutoff_ts.tzinfo is not None:
                cutoff_ts = cutoff_ts.tz_convert("UTC").tz_localize(None)
            future = df.loc[df.index > cutoff_ts.normalize()]
            if len(future) >= rec.horizon_sessions:
                actual_close = float(future["Close"].iloc[rec.horizon_sessions - 1])
                actual_ret = (actual_close / max(1e-8, float(rec.last_close))) - 1.0
                pred_ret = (float(rec.median_forecast_price) / max(1e-8, float(rec.last_close))) - 1.0
                abs_err_pct = abs(actual_ret - pred_ret) * 100.0
                actual_dir = 1 if actual_ret > 0.0 else 0
                within = float(rec.interval_lower_price) <= actual_close <= float(rec.interval_upper_price)
                prob_cal = float(rec.calibrated_exceed_hurdle_prob)

                rec.actual_close = round(actual_close, 4)
                rec.actual_return = round(actual_ret, 6)
                rec.actual_direction = actual_dir
                rec.abs_error_pct = round(abs_err_pct, 3)
                rec.within_interval = bool(within)
                rec.brier_contribution = round((prob_cal - actual_dir) ** 2, 5)
                rec.settled_at = datetime.now(timezone.utc)
                settled += 1
        if settled > 0:
            db.commit()
        return settled

    @staticmethod
    def _needs_global_retrain(ptr: Optional[Dict[str, Any]], max_age_hours: float) -> tuple[bool, str]:
        if ptr is None:
            return True, "no_active_production_pointer"
        u_hash = str(ptr.get("universe_hash") or "")
        horizons = [str(h).upper() for h in ptr.get("horizons", [])]
        if not u_hash or not horizons:
            return True, "incomplete_production_pointer"
        for required_h in ("1D", "5D", "1M"):
            if required_h not in horizons:
                return True, f"missing_required_horizon_{required_h}"
        for hc in horizons:
            art = get_global_artifact_path(u_hash, hc)
            if not art.exists():
                return True, f"missing_artifact_{hc}"
        load_res = load_production_global_equity_bundles()
        if int(load_res.get("loaded", 0)) < len(horizons):
            return True, "schema_or_feature_upgrade_required"
        promoted_at_raw = ptr.get("promoted_at_utc")
        if promoted_at_raw:
            try:
                ts = datetime.fromisoformat(str(promoted_at_raw).replace("Z", "+00:00"))
                age_h = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
                if age_h >= max_age_hours:
                    return True, f"scheduled_refresh_age_{age_h:.1f}h"
            except Exception:
                return True, "invalid_promoted_timestamp"
        return False, "up_to_date"

    @staticmethod
    def _persist_and_promote_global(
        bm: Dict[str, Any],
        horizons: List[str],
        db: Any,
        reason: str,
    ) -> Optional[str]:
        import json

        prim_h = bm.get("primary_horizon") or "1D"
        m_ver = str((bm.get("by_horizon", {}).get(prim_h, {}) or {}).get("model_version", "global-shared-v2.2"))
        overall = bm.get("overall_oos", {}) or {}
        primary_brier = float(overall.get("brier_score") or 0.25)
        primary_auc = float(overall.get("roc_auc") or 0.50)

        # Gate against existing same-universe Champion if one already exists and loaded cleanly
        prev_champ = (
            db.query(GlobalEquityBenchmarkSnapshot)
            .order_by(GlobalEquityBenchmarkSnapshot.created_at.desc())
            .first()
        )
        allow_promote = True
        gate_note = reason
        if prev_champ is not None and prev_champ.universe_hash == bm.get("universe_hash"):
            prev_loaded = int(load_production_global_equity_bundles().get("loaded", 0)) == len(horizons)
            if prev_loaded:
                try:
                    prev_ho = json.loads(prev_champ.holdout_metrics_json or "{}").get("overall_oos", {})
                    prev_brier = float(prev_ho.get("brier_score") or 0.25)
                    prev_auc = float(prev_ho.get("roc_auc") or 0.50)
                    if primary_brier > (prev_brier + 0.005) and primary_auc < (prev_auc - 0.01):
                        allow_promote = False
                        gate_note = f"challenger_held_back_brier_{primary_brier:.4f}_vs_{prev_brier:.4f}"
                except Exception:
                    pass

        supported_h = [hc for hc, hv in (bm.get("by_horizon") or {}).items() if hv.get("supported")]
        model_comp = {hc: hv.get("model_comparison", {}) for hc, hv in (bm.get("by_horizon") or {}).items() if hv.get("supported")}
        snap = GlobalEquityBenchmarkSnapshot(
            model_version=m_ver,
            universe_hash=str(bm["universe_hash"]),
            stock_count=int(len(bm.get("universe_stocks", []))),
            horizons_json=json.dumps(supported_h or horizons),
            universe_manifest_json=json.dumps(bm.get("universe_manifest", {})),
            holdout_metrics_json=json.dumps({
                "overall_oos": overall,
                "by_exchange_oos": bm.get("by_exchange_oos", {}),
                "aligned": bm.get("aligned_window_comparison", {}),
            }),
            model_comparison_json=json.dumps(model_comp),
            created_by="autonomous-daemon",
        )
        db.add(snap)
        db.commit()
        db.refresh(snap)

        if allow_promote:
            u_hash = str(bm.get("universe_hash", "unknown"))
            now_utc = datetime.now(timezone.utc)
            for hc in supported_h:
                hv = bm["by_horizon"][hc]
                reg_ticker = f"GLOBAL_EQUITY_{hc}"
                db.query(ModelRegistryEntry).filter(
                    ModelRegistryEntry.ticker == reg_ticker,
                    ModelRegistryEntry.stage == "CHAMPION",
                ).update({"stage": "ARCHIVED"})
                ov = hv.get("overall") or {}
                db.add(
                    ModelRegistryEntry(
                        ticker=reg_ticker,
                        model_version=f"{hv.get('model_version', f'global-shared-v2.2-{hc}')}-{u_hash[:6]}",
                        model_family="SharedMultiStockEnsemble (XGB+HGB+RF+LR+PyTorchNN)",
                        stage="CHAMPION",
                        dataset_hash=u_hash,
                        config_hash=str(snap.snapshot_id)[:16],
                        config_json=json.dumps({"horizon": hc, "calibration": hv.get("calibration_method"), "snapshot_id": snap.snapshot_id}),
                        artifact_path=str(hv.get("artifact_path") or f"global_{u_hash}_{hc}.pkl"),
                        brier_score=float(ov.get("brier_score") or 0.25),
                        ece_score=float(ov.get("ece_score") or 0.05),
                        log_loss=float(ov.get("log_loss") or 0.69),
                        roc_auc=float(ov.get("roc_auc") or 0.5),
                        accuracy=float((ov.get("directional_accuracy_pct") or 50.0) / 100.0),
                        sharpe_ratio=0.0,
                        psi_score=0.0,
                        training_duration_sec=0.0,
                        component_metrics_json=json.dumps(hv.get("model_comparison", {})),
                        promoted_at=now_utc,
                    )
                )

            activate_global_equity_production_snapshot(
                snapshot_id=snap.snapshot_id,
                universe_hash=u_hash,
                model_version=m_ver,
                horizons=supported_h or horizons,
                actor="autonomous-daemon (system)",
                action="AUTONOMOUS_PROMOTE",
            )
            db.add(
                GovernanceEvent(
                    ticker="GLOBAL_EQUITY",
                    action="AUTONOMOUS_PROMOTE",
                    model_version=m_ver,
                    previous_stage="CANDIDATE",
                    new_stage="CHAMPION",
                    rationale=(
                        f"Autonomous cycle ({gate_note}): {prim_h} OOS Acc={overall.get('directional_accuracy_pct')}% "
                        f"AUC={primary_auc:.3f} Brier={primary_brier:.4f}."
                    ),
                    actor="autonomous-daemon (system)",
                )
            )
            db.commit()
            return snap.snapshot_id

        db.add(
            GovernanceEvent(
                ticker="GLOBAL_EQUITY",
                action="AUTONOMOUS_HOLD",
                model_version=m_ver,
                previous_stage="CANDIDATE",
                new_stage="CHALLENGER",
                rationale=f"Autonomous gate kept existing Champion ({gate_note}).",
                actor="autonomous-daemon (system)",
            )
        )
        db.commit()
        return None

    @staticmethod
    def _self_heal_watchlist_ticker(ticker: str, db: Any) -> Optional[str]:
        """Auto-check cached core watchlist ticker for drift/missing v3 bundle and auto-heal via gated Challenger."""
        safe = sanitize_ticker_for_filename(ticker)
        if not (Path(__file__).resolve().parents[2] / "data" / "cache" / f"{safe}_5y.parquet").exists():
            return None

        champ = (
            db.query(ModelRegistryEntry)
            .filter(ModelRegistryEntry.ticker == ticker, ModelRegistryEntry.stage == "CHAMPION")
            .order_by(ModelRegistryEntry.promoted_at.desc())
            .first()
        )
        df, ds_hash = fetch_market_data(ticker, period="5y")
        if df.empty or len(df) < 150:
            return None
        ctx = fetch_cross_asset_context(period="5y")
        feats, _, _ = build_features(df, cross_asset=ctx, target_exchange=infer_exchange(ticker))
        if len(feats) < 150:
            return None
        drift_rep = analyze_feature_drift(feats[FEATURE_COLUMNS])
        psi_val = float(drift_rep.get("overall_psi", 0.0))

        expected_ver = f"ens-v2-{ds_hash[:6]}-{_config_digest(DEFAULT_PIPELINE_CONFIG)[:4]}"
        needs_heal = (
            champ is None
            or not Path(str(champ.artifact_path)).exists()
            or psi_val > 0.25
            or str(champ.model_version or "") != expected_ver
        )
        if not needs_heal:
            return None

        bundle = train_walk_forward_bundle(ticker, force_retrain=False)
        metrics = bundle.metrics
        if champ is not None and metrics["brier_score"] > (champ.brier_score + 0.004):
            return None

        db.query(ModelRegistryEntry).filter(
            ModelRegistryEntry.ticker == ticker,
            ModelRegistryEntry.stage == "CHAMPION",
        ).update({"stage": "ARCHIVED"})

        import json

        bt = run_walk_forward_backtest(bundle)
        artifact_file = ARTIFACTS_DIR / f"{safe}_{bundle.dataset_hash}_{bundle.config_hash}.pkl"
        entry = ModelRegistryEntry(
            ticker=ticker,
            model_version=bundle.model_version,
            model_family=bundle.model_family,
            stage="CHAMPION",
            dataset_hash=bundle.dataset_hash,
            config_hash=str(bundle.config_hash or _config_digest(DEFAULT_PIPELINE_CONFIG)),
            config_json=json.dumps(DEFAULT_PIPELINE_CONFIG),
            artifact_path=str(artifact_file),
            brier_score=float(metrics["brier_score"]),
            ece_score=float(metrics["ece_score"]),
            log_loss=float(metrics["log_loss"]),
            roc_auc=float(metrics["roc_auc"]),
            accuracy=float(metrics["accuracy"]),
            sharpe_ratio=float(bt.get("sharpe_ratio", 0.0)),
            psi_score=psi_val,
            training_duration_sec=float(getattr(bundle, "training_duration_sec", 0.0)),
            component_metrics_json=json.dumps(bundle.component_metrics),
            promoted_at=datetime.now(timezone.utc),
        )
        db.add(entry)
        db.add(
            GovernanceEvent(
                ticker=ticker,
                action="AUTONOMOUS_PROMOTE",
                model_version=bundle.model_version,
                previous_stage="CANDIDATE",
                new_stage="CHAMPION",
                rationale=f"Autonomous watchlist self-heal (PSI={psi_val:.3f}, Brier={metrics['brier_score']:.4f}, AUC={metrics['roc_auc']:.3f}).",
                actor="autonomous-daemon (system)",
            )
        )
        db.commit()
        return f"healed:{ticker}->{bundle.model_version}"

    def run_cycle_once(self, force_retrain: bool = False, horizons: Optional[List[str]] = None) -> Dict[str, Any]:
        """Execute a full autonomous maintenance, settlement, training, and gated-promotion cycle."""
        if not self._cycle_lock.acquire(blocking=False):
            return {"status": "ALREADY_RUNNING", "state": self.get_status()}

        target_horizons = horizons or ["1D", "5D", "1M", "3M"]
        actions: List[str] = []
        settled_total = 0
        promoted_delta = 0

        with self._lock:
            self.running = True
            self.last_cycle_started_at = datetime.now(timezone.utc).isoformat()
            self.last_status = "RUNNING"
            self.last_error = None

        db = SessionLocal()
        try:
            # 1. Auto-settle matured Audit Trail & Universal forecast records
            try:
                from app.api.v1.endpoints.audit import _settle_pending_records

                s_audit = _settle_pending_records(db, None)
                s_univ = self._settle_universal_records(db)
                settled_total = s_audit + s_univ
                if settled_total > 0:
                    actions.append(f"auto_settled:{s_audit}_audit,{s_univ}_universal")
            except Exception as exc:
                actions.append(f"settle_warn:{exc}")

            # 2. Check Global Shared Equity production state & train/promote if needed
            ptr = get_active_production_pointer()
            need_ge, reason = self._needs_global_retrain(ptr, self.max_model_age_hours)
            if force_retrain or need_ge:
                if force_retrain:
                    invalidate_shared_panel_cache()
                    reason = "manual_autonomous_trigger"
                bm = get_global_equity_benchmarks(target_horizons, force_retrain=force_retrain, db=db)
                snap_id = self._persist_and_promote_global(bm, target_horizons, db, reason=reason)
                if snap_id:
                    promoted_delta += 1
                    actions.append(f"promoted_global_equity:{snap_id}({reason})")
                else:
                    actions.append(f"evaluated_global_equity:held({reason})")
            else:
                actions.append(f"global_equity_healthy:{ptr.get('snapshot_id') if ptr else 'none'}")

            # 3. Core watchlist drift/staleness self-healing (capped to cached fast tickers)
            for sym in CORE_AUTONOMOUS_WATCHLIST:
                try:
                    res_s = self._self_heal_watchlist_ticker(sym, db)
                    if res_s:
                        promoted_delta += 1
                        actions.append(res_s)
                except Exception as exc:
                    actions.append(f"watchlist_warn:{sym}:{exc}")

            with self._lock:
                self.cycles_completed += 1
                self.promoted_count += promoted_delta
                self.auto_settled_count += settled_total
                self.last_cycle_finished_at = datetime.now(timezone.utc).isoformat()
                self.last_status = "COMPLETED"
                self.last_actions = actions
            return {"status": "COMPLETED", "actions": actions, "state": self.get_status()}
        except Exception as exc:
            logger.exception("Autonomous cycle failed: %s", exc)
            with self._lock:
                self.cycles_completed += 1
                self.last_cycle_finished_at = datetime.now(timezone.utc).isoformat()
                self.last_status = "FAILED"
                self.last_error = str(exc)
                self.last_actions = actions
            return {"status": "FAILED", "error": str(exc), "state": self.get_status()}
        finally:
            db.close()
            with self._lock:
                self.running = False
            self._cycle_lock.release()


autonomous_coordinator = AutonomousCoordinator()
