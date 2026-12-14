from typing import Any, Dict, List
import numpy as np
import pandas as pd

from app.core.config import settings
from app.ml.models import TrainedModelBundle


def run_walk_forward_backtest(
    bundle: TrainedModelBundle,
    long_threshold: float = 0.54,
) -> Dict[str, Any]:
    """
    Evaluate out-of-sample walk-forward strategy returns with transaction costs
    and regime-aware position sizing against Buy & Hold benchmark.
    """
    oof = bundle.oof_df.copy()
    if oof.empty:
        return {
            "ticker": bundle.ticker,
            "total_return_pct": 0.0,
            "benchmark_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "total_trades": 0,
            "brier_score": 0.25,
            "roc_auc": 0.5,
            "equity_curve": [],
        }

    cost_rate = (settings.TRANSACTION_COST_BPS + 2.0) / 10_000.0  # commission + 2 bps slippage
    probs = oof["calibrated_prob"].values
    regimes = oof["regime"].values
    next_rets = oof["next_return"].values
    # Realistic execution: enter at next session Open -> exit at next session Close (falls back only in legacy fixtures)
    exec_rets = oof["next_open_to_close"].values if "next_open_to_close" in oof.columns else next_rets

    # Strictly causal conviction + regime core overlay:
    # 1) Smooth daily probability via causal EMA to curb high-cost daily whipsaws.
    # 2) Anchor conviction thresholds on strictly past expanding median (no lookahead).
    # 3) Maintain regime-aware core participation in Low-Vol Bullish / Sideways while cutting risk in High-Vol Bearish.
    p_smooth = pd.Series(probs).ewm(alpha=0.35, adjust=False).mean().values
    expanding_med = pd.Series(p_smooth).expanding(min_periods=20).quantile(0.50).shift(1)
    positions = np.zeros(len(oof))
    prev_pos = 0.0
    for i, (ps, reg) in enumerate(zip(p_smooth, regimes)):
        past_m = float(expanding_med.iloc[i]) if pd.notna(expanding_med.iloc[i]) else 0.50
        bull_th = min(long_threshold, max(0.495, past_m + 0.015))
        bear_th = max(0.36, past_m - 0.045)
        if reg == "High-Vol Bearish":
            target = 0.35 if ps >= bull_th + 0.02 else 0.0
        elif reg == "Low-Vol Bullish":
            if ps >= bull_th:
                target = 1.0
            elif ps <= bear_th:
                target = 0.25
            else:
                target = 0.75
        else:
            if ps >= bull_th:
                target = 0.90
            elif ps <= bear_th:
                target = 0.15
            else:
                target = 0.55

        if i == 0 or abs(target - prev_pos) >= 0.15:
            prev_pos = target
        positions[i] = prev_pos

    # Deduct transaction cost + slippage on position changes against realistic Open->Close execution
    pos_changes = np.abs(np.diff(positions, prepend=0.0))
    strat_rets = positions * exec_rets - pos_changes * cost_rate

    strat_equity = 100.0 * np.cumprod(1.0 + strat_rets)
    bench_equity = 100.0 * np.cumprod(1.0 + next_rets)

    total_ret_pct = (strat_equity[-1] / 100.0 - 1.0) * 100.0
    bench_ret_pct = (bench_equity[-1] / 100.0 - 1.0) * 100.0

    mean_ret = np.mean(strat_rets)
    std_ret = np.std(strat_rets)
    sharpe = (mean_ret / std_ret * np.sqrt(252)) if std_ret > 1e-8 else 0.0

    downside = strat_rets[strat_rets < 0]
    down_std = np.std(downside) if len(downside) > 0 else 1e-8
    sortino = (mean_ret / down_std * np.sqrt(252)) if down_std > 1e-8 else 0.0

    running_max = np.maximum.accumulate(strat_equity)
    drawdowns = (strat_equity - running_max) / running_max
    max_dd_pct = float(np.min(drawdowns) * 100.0)

    active_mask = positions > 0
    total_trades = int(np.sum(pos_changes > 0))
    if np.sum(active_mask) > 0:
        win_rate_pct = float(np.mean(strat_rets[active_mask] > 0) * 100.0)
    else:
        win_rate_pct = 0.0

    curve: List[Dict[str, Any]] = []
    for dt, se, be, reg, cp in zip(
        oof["date"], strat_equity, bench_equity, regimes, probs
    ):
        curve.append(
            {
                "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                "strategy_equity": round(float(se), 2),
                "benchmark_equity": round(float(be), 2),
                "regime": str(reg),
                "calibrated_prob": round(float(cp), 4),
            }
        )

    return {
        "ticker": bundle.ticker,
        "total_return_pct": round(float(total_ret_pct), 2),
        "benchmark_return_pct": round(float(bench_ret_pct), 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "sortino_ratio": round(float(sortino), 2),
        "max_drawdown_pct": round(float(max_dd_pct), 2),
        "win_rate_pct": round(float(win_rate_pct), 1),
        "total_trades": total_trades,
        "brier_score": bundle.metrics["brier_score"],
        "roc_auc": bundle.metrics["roc_auc"],
        "equity_curve": curve,
    }
