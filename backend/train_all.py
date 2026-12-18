"""
Master Training & Auto-Optimization Script for QuantPulse AI.
Refreshes real market data (stocks, ETFs, global indices, macro proxies, 50-year history),
runs Brier-score hyperparameter & weight search, and promotes Champion models to the Registry.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.core.config import ARTIFACTS_DIR
from app.core.database import SessionLocal, init_db
from app.ml.backtest import run_walk_forward_backtest
from app.ml.data_pipeline import fetch_market_data, sanitize_ticker_for_filename
from app.ml.global_equity_engine import (
    activate_global_equity_production_snapshot,
    get_global_equity_benchmarks,
)
from app.ml.market_intelligence import fetch_50y_history
from app.ml.models import train_walk_forward_bundle
from app.models.db_models import GlobalEquityBenchmarkSnapshot, GovernanceEvent, ModelRegistryEntry

UNIVERSE = [
    "SPY", "QQQ", "NVDA", "AAPL", "TSLA", "^GSPC", "^IXIC",
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "SBIN.NS",
    "M&M.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "BEL.NS", "HAL.NS", "ETERNAL.NS",
    "^NSEI", "^BSESN", "^NSEBANK", "^CNXIT",
]

CANDIDATE_CONFIGS = [
    {"xgb_max_depth": 3, "xgb_learning_rate": 0.035, "gru_epochs": 8, "dynamic_regime_weights": True, "weights": {"xgb": 0.50, "hgb": 0.25, "gru": 0.25}},
    {"xgb_max_depth": 2, "xgb_learning_rate": 0.03, "gru_epochs": 10, "dynamic_regime_weights": True, "weights": {"xgb": 0.35, "hgb": 0.30, "gru": 0.35}},
]


def main():
    init_db()
    db = SessionLocal()

    print("=== Refreshing Cross-Asset & Macro Benchmarks (5Y) ===")
    for macro_sym in ["SPY", "^VIX", "^TNX", "HYG", "IEF"]:
        df_m, _ = fetch_market_data(macro_sym, period="5y", force_refresh=True)
        print(f"  {macro_sym:8s} -> {len(df_m)} bars (latest {df_m.index[-1].strftime('%Y-%m-%d')})")

    print("\n=== Training & Auto-Optimizing Core Stocks & Indices ===")
    print(f"{'Ticker':<10} {'50Y Span':<10} {'Calibrator':<10} {'Brier':<8} {'AUC':<7} {'Acc%':<7} {'Sharpe':<7} {'Status'}")
    print("-" * 76)

    target_tickers = [t.upper().strip() for t in sys.argv[1:]] if len(sys.argv) > 1 else UNIVERSE
    for ticker in target_tickers:
        df, _ = fetch_market_data(ticker, period="5y", force_refresh=True)
        _, study_50y = fetch_50y_history(ticker)

        best_bundle = None
        for cfg in CANDIDATE_CONFIGS:
            b = train_walk_forward_bundle(ticker, force_retrain=True, custom_config=cfg)
            if best_bundle is None or b.metrics["brier_score"] < best_bundle.metrics["brier_score"]:
                best_bundle = b

        assert best_bundle is not None
        bt = run_walk_forward_backtest(best_bundle)
        safe_name = sanitize_ticker_for_filename(ticker)
        artifact_file = ARTIFACTS_DIR / f"{safe_name}_{best_bundle.dataset_hash}_{best_bundle.config_hash}.pkl"

        # Archive prior Champions for ticker and register new Champion
        db.query(ModelRegistryEntry).filter(
            ModelRegistryEntry.ticker == ticker,
            ModelRegistryEntry.stage == "CHAMPION",
        ).update({"stage": "ARCHIVED"})

        entry = ModelRegistryEntry(
            ticker=ticker,
            model_version=f"{best_bundle.model_version}-champ",
            model_family=best_bundle.model_family,
            stage="CHAMPION",
            dataset_hash=best_bundle.dataset_hash,
            config_hash=best_bundle.config_hash,
            config_json=json.dumps(best_bundle.config),
            artifact_path=str(artifact_file),
            brier_score=best_bundle.metrics["brier_score"],
            ece_score=best_bundle.metrics.get("ece_score", 0.0),
            log_loss=best_bundle.metrics["log_loss"],
            roc_auc=best_bundle.metrics["roc_auc"],
            accuracy=best_bundle.metrics["accuracy"],
            sharpe_ratio=bt["sharpe_ratio"],
            psi_score=best_bundle.psi_score,
            training_duration_sec=best_bundle.training_duration_sec,
            component_metrics_json=json.dumps(best_bundle.component_metrics),
            promoted_at=datetime.now(timezone.utc),
        )
        db.add(entry)
        db.add(
            GovernanceEvent(
                ticker=ticker,
                action="AUTO_OPTIMIZE",
                model_version=entry.model_version,
                previous_stage="NONE",
                new_stage="CHAMPION",
                rationale=f"Batch Champion trained on live data (Brier={best_bundle.metrics['brier_score']:.4f}, AUC={best_bundle.metrics['roc_auc']:.3f}).",
                actor="train_all",
            )
        )
        db.commit()

        print(
            f"{ticker:<10} {str(study_50y['years_covered']) + 'Y':<10} "
            f"{best_bundle.calibrator.method:<10} "
            f"{best_bundle.metrics['brier_score']:<8.4f} "
            f"{best_bundle.metrics['roc_auc']:<7.3f} "
            f"{best_bundle.metrics['accuracy'] * 100:<7.1f} "
            f"{bt['sharpe_ratio']:<7.2f} CHAMPION"
        )

    print("\n=== Training & Promoting Shared Global Equity Production Models (1D, 5D, 1M, 3M) ===")
    target_h = ["1D", "5D", "1M", "3M"]
    bm = get_global_equity_benchmarks(horizons=target_h, force_retrain=True, db=db)
    prim_h = bm.get("primary_horizon") or "1D"
    m_ver = str((bm.get("by_horizon", {}).get(prim_h, {}) or {}).get("model_version", "global-shared-v2"))
    snap = GlobalEquityBenchmarkSnapshot(
        model_version=m_ver,
        universe_hash=str(bm["universe_hash"]),
        stock_count=int(len(bm["universe_stocks"])),
        horizons_json=json.dumps(target_h),
        universe_manifest_json=json.dumps(bm.get("universe_manifest", {})),
        holdout_metrics_json=json.dumps({"overall_oos": bm["overall_oos"], "by_exchange_oos": bm["by_exchange_oos"], "aligned": bm.get("aligned_window_comparison", {})}),
        model_comparison_json=json.dumps({hc: hv.get("model_comparison", {}) for hc, hv in bm.get("by_horizon", {}).items() if hv.get("supported")}),
        created_by="train_all",
    )
    db.add(snap)
    db.commit()
    db.refresh(snap)

    for hc, hv in bm.get("by_horizon", {}).items():
        if not hv.get("supported"):
            continue
        reg_t = f"GLOBAL_EQUITY_{hc}"
        db.query(ModelRegistryEntry).filter(ModelRegistryEntry.ticker == reg_t, ModelRegistryEntry.stage == "CHAMPION").update({"stage": "ARCHIVED"})
        ov = hv.get("overall") or {}
        db.add(
            ModelRegistryEntry(
                ticker=reg_t,
                model_version=f"{hv.get('model_version', m_ver)}-{bm['universe_hash'][:6]}",
                model_family="SharedMultiStockEnsemble (XGB+HGB+RF+LR+PyTorchNN)",
                stage="CHAMPION",
                dataset_hash=str(bm["universe_hash"]),
                config_hash=snap.snapshot_id[:16],
                config_json=json.dumps({"horizon": hc, "snapshot_id": snap.snapshot_id}),
                artifact_path=f"global_{bm['universe_hash']}_{hc}.pkl",
                brier_score=float(ov.get("brier_score") or 0.25),
                ece_score=float(ov.get("ece_score") or 0.05),
                log_loss=float(ov.get("log_loss") or 0.69),
                roc_auc=float(ov.get("roc_auc") or 0.5),
                accuracy=float((ov.get("directional_accuracy_pct") or 50.0) / 100.0),
                sharpe_ratio=0.0,
                psi_score=0.0,
                training_duration_sec=0.0,
                component_metrics_json=json.dumps(hv.get("model_comparison", {})),
                promoted_at=datetime.now(timezone.utc),
            )
        )
    db.commit()

    ptr = activate_global_equity_production_snapshot(
        snapshot_id=snap.snapshot_id,
        universe_hash=str(bm["universe_hash"]),
        model_version=m_ver,
        horizons=[hc for hc, hv in bm.get("by_horizon", {}).items() if hv.get("supported")],
        actor="train_all",
        action="PROMOTE",
    )
    print(f"Promoted Global Equity Snapshot {snap.snapshot_id} -> horizons {ptr['horizons']}")

    db.close()
    print("\nAll Champion & Shared Global Equity production models trained, persisted, and promoted!")


if __name__ == "__main__":
    main()
