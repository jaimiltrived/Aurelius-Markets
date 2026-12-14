from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sqlalchemy.orm import Session

from app.core.config import settings
from app.ml.data_pipeline import infer_currency, infer_exchange
from app.ml.models import TrainedModelBundle
from app.models.db_models import ModelRegistryEntry


def _safe_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-4, 1.0 - 1e-4)
    if len(y_t) == 0:
        return {"brier_score": 0.25, "log_loss": 0.6931, "accuracy_pct": 50.0, "roc_auc": None}
    brier = float(brier_score_loss(y_t, y_p))
    acc = float(accuracy_score(y_t, (y_p >= 0.5).astype(int)) * 100.0)
    if len(np.unique(y_t)) > 1:
        ll = float(log_loss(y_t, y_p, labels=[0, 1]))
        auc: float | None = round(float(roc_auc_score(y_t, y_p)), 4)
    else:
        ll = float(log_loss(y_t, y_p, labels=[0, 1]))
        auc = None
    return {
        "brier_score": round(brier, 4),
        "log_loss": round(ll, 4),
        "accuracy_pct": round(acc, 1),
        "roc_auc": auc,
    }


def compute_regime_performance_breakdown(bundle: TrainedModelBundle) -> List[Dict[str, Any]]:
    """
    Evaluate untouched out-of-sample classification & return metrics grouped by HMM regime.
    """
    oof = bundle.oof_df
    if oof.empty or "regime" not in oof.columns:
        return []

    rows: List[Dict[str, Any]] = []
    for regime_name, grp in oof.groupby("regime", sort=False):
        y_t = grp["y_true"].values
        y_p = grp["calibrated_prob"].values
        metrics = _safe_binary_metrics(y_t, y_p)
        avg_ret = float(grp["next_return"].mean() * 100.0) if "next_return" in grp.columns else 0.0
        rows.append(
            {
                "regime": str(regime_name),
                "samples": int(len(grp)),
                "base_up_rate_pct": round(float(np.mean(y_t) * 100.0), 1),
                "mean_calibrated_prob_pct": round(float(np.mean(y_p) * 100.0), 1),
                "accuracy_pct": metrics["accuracy_pct"],
                "brier_score": metrics["brier_score"],
                "log_loss": metrics["log_loss"],
                "roc_auc": metrics["roc_auc"],
                "avg_next_return_pct": round(avg_ret, 3),
            }
        )

    rows.sort(key=lambda r: r["samples"], reverse=True)
    return rows


def build_model_comparison_table(bundle: TrainedModelBundle) -> List[Dict[str, Any]]:
    """
    Compare ensemble components and simple baselines against the calibrated ensemble
    on identical out-of-sample rows.
    """
    oof = bundle.oof_df
    lr_brier = float(bundle.baseline_benchmarks.get("logistic_regression", {}).get("brier_score", 1.0))
    maj_brier = float(bundle.baseline_benchmarks.get("majority_class", {}).get("brier_score", 1.0))

    entries: List[Dict[str, Any]] = [
        {
            "model": "Calibrated Ensemble (XGB+HGB+GRU)",
            "role": "Primary Candidate",
            "brier_score": round(float(bundle.metrics["brier_score"]), 4),
            "roc_auc": round(float(bundle.metrics["roc_auc"]), 4),
            "log_loss": round(float(bundle.metrics["log_loss"]), 4),
            "accuracy_pct": round(float(bundle.metrics["accuracy"]) * 100.0, 1),
        }
    ]

    comp_specs = [
        ("xgb_prob", "XGBoost", "Tabular GBDT"),
        ("hgb_prob", "HistGradientBoosting", "Tabular Histogram"),
        ("gru_prob", "PyTorch Temporal GRU", "Sequence Deep Learning"),
    ]
    if not oof.empty:
        y_t = oof["y_true"].values
        for col, name, role in comp_specs:
            if col in oof.columns:
                m = _safe_binary_metrics(y_t, oof[col].values)
                entries.append(
                    {
                        "model": name,
                        "role": role,
                        "brier_score": m["brier_score"],
                        "roc_auc": m["roc_auc"] if m["roc_auc"] is not None else 0.5,
                        "log_loss": m["log_loss"],
                        "accuracy_pct": m["accuracy_pct"],
                    }
                )

    baseline_specs = [
        ("logistic_regression", "Logistic Regression", "Statistical Baseline"),
        ("momentum_1d", "1D Momentum", "Naive Heuristic Baseline"),
        ("majority_class", "Majority Class Prior", "Zero-Skill Frequency Baseline"),
    ]
    for key, name, role in baseline_specs:
        bm = bundle.baseline_benchmarks.get(key)
        if bm:
            entries.append(
                {
                    "model": name,
                    "role": role,
                    "brier_score": round(float(bm["brier_score"]), 4),
                    "roc_auc": round(float(bm["roc_auc"]), 4),
                    "log_loss": round(float(bm.get("log_loss", 0.6931)), 4),
                    "accuracy_pct": round(float(bm.get("accuracy", 0.5)) * 100.0, 1),
                }
            )

    for item in entries:
        item["beats_logistic_brier"] = item["brier_score"] <= lr_brier
        item["beats_majority_brier"] = item["brier_score"] <= maj_brier

    return entries


def generate_reproducible_research_report(
    ticker: str,
    bundle: TrainedModelBundle,
    backtest: Dict[str, Any],
    quant_research: Dict[str, Any],
    risk_profile: Dict[str, Any],
    strategy_lab: Dict[str, Any],
    data_source: str,
    data_cutoff_utc: datetime,
) -> Dict[str, Any]:
    """
    Produce a reproducible, provenance-stamped quantitative research dossier.
    """
    clean_ticker = ticker.upper().strip()
    exchange = infer_exchange(clean_ticker)
    ccy_code, ccy_sym = infer_currency(clean_ticker)
    oof = bundle.oof_df
    eval_start = pd.Timestamp(oof["date"].iloc[0]).strftime("%Y-%m-%d") if not oof.empty else "N/A"
    eval_end = pd.Timestamp(oof["date"].iloc[-1]).strftime("%Y-%m-%d") if not oof.empty else "N/A"

    return {
        "report_version": "aurelius-research-report-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": clean_ticker,
        "exchange": exchange,
        "currency_code": ccy_code,
        "currency_symbol": ccy_sym,
        "provenance": {
            "data_source": data_source,
            "data_cutoff_utc": data_cutoff_utc.isoformat(),
            "dataset_hash": bundle.dataset_hash,
            "config_hash": bundle.config_hash,
            "model_version": bundle.model_version,
            "model_family": bundle.model_family,
            "calibrator_method": getattr(bundle.calibrator, "method", "unknown"),
            "calibrator_version": getattr(bundle.calibrator, "cal_version", "v3"),
            "evaluation_window": {"start": eval_start, "end": eval_end, "oof_observations": int(len(oof))},
            "embargo_days": int(bundle.config.get("embargo_days", 5)),
        },
        "summary_metrics": {
            "brier_score": bundle.metrics["brier_score"],
            "ece_score": bundle.metrics.get("ece_score", 0.0),
            "mce_score": bundle.metrics.get("mce_score", 0.0),
            "log_loss": bundle.metrics["log_loss"],
            "roc_auc": bundle.metrics["roc_auc"],
            "accuracy_pct": round(float(bundle.metrics["accuracy"]) * 100.0, 1),
            "psi_score": round(float(bundle.psi_score), 4),
        },
        "model_comparison": build_model_comparison_table(bundle),
        "regime_breakdown": compute_regime_performance_breakdown(bundle),
        "execution_assumptions": {
            "entry_exit_convention": "Next session Open -> Next session Close",
            "commission_bps": settings.TRANSACTION_COST_BPS,
            "slippage_bps": 2.0,
            "total_roundtrip_cost_bps": settings.TRANSACTION_COST_BPS + 2.0,
        },
        "backtest_summary": {
            "total_return_pct": backtest["total_return_pct"],
            "benchmark_return_pct": backtest["benchmark_return_pct"],
            "sharpe_ratio": backtest["sharpe_ratio"],
            "sortino_ratio": backtest["sortino_ratio"],
            "max_drawdown_pct": backtest["max_drawdown_pct"],
            "win_rate_pct": backtest["win_rate_pct"],
            "total_trades": backtest["total_trades"],
        },
        "strategy_robustness": strategy_lab,
        "risk_snapshot": {
            "var_95_daily_pct": risk_profile.get("var_95_daily_pct"),
            "expected_shortfall_95_pct": risk_profile.get("expected_shortfall_95_pct"),
            "max_drawdown_1y_pct": risk_profile.get("max_drawdown_1y_pct"),
            "market_beta": quant_research.get("market_beta"),
            "ewma_volatility_ann_pct": quant_research.get("ewma_volatility_ann_pct"),
        },
        "scientific_disclosure": (
            "Out-of-sample metrics and simulated strategy returns are historical research artifacts, not guarantees of future performance. "
            "Probabilities reflect calibrated likelihood of exceeding the causal volatility-adjusted return hurdle."
        ),
    }


def render_research_report_markdown(report: Dict[str, Any]) -> str:
    prov = report["provenance"]
    sm = report["summary_metrics"]
    bt = report["backtest_summary"]
    ex = report["execution_assumptions"]
    lines: List[str] = [
        f"# Aurelius Markets — Quantitative Research Report ({report['ticker']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Exchange / Currency:** `{report['exchange']}` / `{report['currency_code']} ({report['currency_symbol']})`",
        f"- **Data Source & Cutoff:** `{prov['data_source']}` @ `{prov['data_cutoff_utc']}`",
        f"- **Model Version & Config Hash:** `{prov['model_version']}` (`{prov['config_hash']}`)",
        f"- **Dataset SHA-256 Digest:** `{prov['dataset_hash']}`",
        f"- **Untouched OOF Window:** `{prov['evaluation_window']['start']}` -> `{prov['evaluation_window']['end']}` (`n={prov['evaluation_window']['oof_observations']}`, embargo={prov['embargo_days']}d)",
        "",
        "## 1. Out-of-Sample Calibration & Discrimination",
        "",
        f"| Brier Score | ECE | MCE | Log Loss | ROC-AUC | Accuracy | PSI Drift |",
        f"| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {sm['brier_score']:.4f} | {sm['ece_score']:.4f} | {sm['mce_score']:.4f} | {sm['log_loss']:.4f} | {sm['roc_auc']:.4f} | {sm['accuracy_pct']:.1f}% | {sm['psi_score']:.4f} |",
        "",
        "## 2. Model Comparison vs. Simple Baselines",
        "",
        "| Model | Role | Brier | ROC-AUC | Log Loss | Accuracy | Beats Logistic |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in report["model_comparison"]:
        beats = "YES" if row["beats_logistic_brier"] else "NO"
        lines.append(
            f"| {row['model']} | {row['role']} | {row['brier_score']:.4f} | {row['roc_auc']:.4f} | {row['log_loss']:.4f} | {row['accuracy_pct']:.1f}% | {beats} |"
        )

    lines.extend(
        [
            "",
            "## 3. Out-of-Sample Performance by HMM Market Regime",
            "",
            "| Regime | Samples | Base Up % | Mean Pred % | Accuracy % | Brier | ROC-AUC | Avg Next Ret % |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["regime_breakdown"]:
        auc_str = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "N/A"
        lines.append(
            f"| {r['regime']} | {r['samples']} | {r['base_up_rate_pct']:.1f}% | {r['mean_calibrated_prob_pct']:.1f}% | {r['accuracy_pct']:.1f}% | {r['brier_score']:.4f} | {auc_str} | {r['avg_next_return_pct']:+.3f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Cost-Aware Walk-Forward Backtest",
            "",
            f"- **Execution Assumption:** {ex['entry_exit_convention']} ({ex['commission_bps']} bps fee + {ex['slippage_bps']} bps slippage = {ex['total_roundtrip_cost_bps']} bps/turnover)",
            f"- **Strategy Return:** {bt['total_return_pct']:+.2f}% vs. **Buy & Hold:** {bt['benchmark_return_pct']:+.2f}%",
            f"- **Sharpe / Sortino:** {bt['sharpe_ratio']:.2f} / {bt['sortino_ratio']:.2f} | **Max Drawdown:** {bt['max_drawdown_pct']:.2f}% | **Win Rate:** {bt['win_rate_pct']:.1f}% ({bt['total_trades']} trades)",
            "",
            "## 5. Disclosure",
            "",
            report["scientific_disclosure"],
            "",
        ]
    )
    return "\n".join(lines)


def build_multi_asset_leaderboard(db: Session) -> List[Dict[str, Any]]:
    """
    Rank all registered Champion models across supported tickers by out-of-sample Brier Score.
    """
    champs = (
        db.query(ModelRegistryEntry)
        .filter(ModelRegistryEntry.stage == "CHAMPION")
        .order_by(ModelRegistryEntry.brier_score.asc())
        .all()
    )
    board: List[Dict[str, Any]] = []
    for idx, c in enumerate(champs, start=1):
        board.append(
            {
                "rank": idx,
                "ticker": c.ticker,
                "exchange": infer_exchange(c.ticker),
                "model_version": c.model_version,
                "model_family": c.model_family,
                "brier_score": round(float(c.brier_score), 4),
                "ece_score": round(float(c.ece_score or 0.0), 4),
                "roc_auc": round(float(c.roc_auc), 4),
                "accuracy_pct": round(float(c.accuracy) * 100.0, 1),
                "sharpe_ratio": round(float(c.sharpe_ratio), 2),
                "psi_score": round(float(c.psi_score), 4),
                "dataset_hash": c.dataset_hash,
                "promoted_at": c.promoted_at.isoformat() if c.promoted_at else None,
            }
        )
    return board
