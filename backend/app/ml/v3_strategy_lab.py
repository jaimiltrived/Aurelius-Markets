from typing import Any, Dict, List
import numpy as np
from scipy.stats import norm

from app.ml.backtest import run_walk_forward_backtest
from app.ml.models import TrainedModelBundle


def run_strategy_robustness_lab(
    bundle: TrainedModelBundle,
    n_simulations: int = 500,
    horizon_days: int = 126,
) -> Dict[str, Any]:
    """
    Engine 6: Strategy Research & Scenario Lab.
    1. Parameter Sensitivity Sweep across calibrated probability thresholds (0.50 -> 0.60).
    2. Deflated Sharpe Ratio (Bailey & Lopez de Prado) penalizing multiple-testing trials.
    3. 500-path Monte Carlo Bootstrap simulation of out-of-sample strategy returns.
    """
    thresholds = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]
    sensitivity: List[Dict[str, Any]] = []
    sharpes: List[float] = []

    for th in thresholds:
        bt = run_walk_forward_backtest(bundle, long_threshold=th)
        sharpes.append(bt["sharpe_ratio"])
        sensitivity.append(
            {
                "threshold": th,
                "total_return_pct": bt["total_return_pct"],
                "sharpe_ratio": bt["sharpe_ratio"],
                "max_drawdown_pct": bt["max_drawdown_pct"],
                "win_rate_pct": bt["win_rate_pct"],
                "total_trades": bt["total_trades"],
            }
        )

    # Compute Monte Carlo Bootstrap on default 0.54 strategy daily OOF returns
    oof = bundle.oof_df
    if oof.empty:
        return {
            "ticker": bundle.ticker,
            "simulation_type": "HISTORICAL_BACKTEST_SIMULATION",
            "deflated_sharpe_prob_pct": 50.0,
            "parameter_sensitivity": sensitivity,
            "monte_carlo": {
                "n_simulations": 0,
                "horizon_days": horizon_days,
                "median_return_pct": 0.0,
                "p05_worst_case_pct": 0.0,
                "p95_best_case_pct": 0.0,
                "prob_profit_pct": 50.0,
                "prob_drawdown_gt_10pct": 0.0,
            },
        }

    probs = oof["calibrated_prob"].values
    regimes = oof["regime"].values
    next_rets = oof["next_return"].values
    positions = np.array([
        (0.5 if reg == "High-Vol Bearish" else 1.0) if p >= 0.54 else 0.0
        for p, reg in zip(probs, regimes)
    ])
    pos_changes = np.abs(np.diff(positions, prepend=0.0))
    daily_strat_rets = positions * next_rets - pos_changes * 0.0005

    rng = np.random.default_rng(42)
    sim_returns = np.zeros(n_simulations)
    sim_max_dds = np.zeros(n_simulations)

    for i in range(n_simulations):
        sampled = rng.choice(daily_strat_rets, size=horizon_days, replace=True)
        eq = np.cumprod(1.0 + sampled)
        sim_returns[i] = (eq[-1] - 1.0) * 100.0
        rmax = np.maximum.accumulate(eq)
        sim_max_dds[i] = np.min((eq - rmax) / rmax) * 100.0

    # Deflated Sharpe Ratio approximation across N=6 parameter trials
    best_sr = max(sharpes) if sharpes else 0.0
    sr_std = float(np.std(sharpes)) if len(sharpes) > 1 and np.std(sharpes) > 1e-6 else 0.3
    n_trials = len(thresholds)
    euler_gamma = 0.5772
    expected_max_sr = sr_std * ((1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / n_trials) + euler_gamma * norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
    dsr_z = (best_sr - expected_max_sr) / max(1e-4, 1.0 / np.sqrt(max(20, len(daily_strat_rets) / 252)))
    dsr_prob = float(norm.cdf(dsr_z) * 100.0)

    return {
        "ticker": bundle.ticker,
        "simulation_type": "HISTORICAL_BACKTEST_SIMULATION",
        "deflated_sharpe_prob_pct": round(dsr_prob, 1),
        "parameter_sensitivity": sensitivity,
        "monte_carlo": {
            "n_simulations": n_simulations,
            "horizon_days": horizon_days,
            "median_return_pct": round(float(np.median(sim_returns)), 2),
            "p05_worst_case_pct": round(float(np.percentile(sim_returns, 5)), 2),
            "p95_best_case_pct": round(float(np.percentile(sim_returns, 95)), 2),
            "prob_profit_pct": round(float(np.mean(sim_returns > 0) * 100.0), 1),
            "prob_drawdown_gt_10pct": round(float(np.mean(sim_max_dds <= -10.0) * 100.0), 1),
        },
    }
