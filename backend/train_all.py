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
from app.ml.market_intelligence import fetch_50y_history
from app.ml.models import train_walk_forward_bundle
from app.models.db_models import GovernanceEvent, ModelRegistryEntry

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

    db.close()
    print("\nAll Champion models trained, calibrated, and registered!")


if __name__ == "__main__":
    main()
