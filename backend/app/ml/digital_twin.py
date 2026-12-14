from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from app.ml.asset_adapters import resolve_universal_adapter
from app.ml.data_pipeline import fetch_market_data_with_meta, infer_currency
from app.ml.market_intelligence import fetch_50y_history
from app.ml.portfolio_risk import SUPPORTED_BASE_CURRENCIES, _historical_var_cvar, _resolve_fx_series
from app.ml.symbol_search import normalize_ticker_input
from app.ml.v3_risk_engine import compute_risk_profile


CRISIS_WINDOWS: List[Dict[str, str]] = [
    {
        "crisis_id": "2008_GFC",
        "name": "2008 Global Financial Crisis",
        "start_date": "2008-09-01",
        "end_date": "2009-03-31",
        "description": "Lehman collapse through March 2009 equity & credit systemic trough",
    },
    {
        "crisis_id": "2020_COVID",
        "name": "2020 COVID-19 Liquidity Shock",
        "start_date": "2020-02-19",
        "end_date": "2020-04-30",
        "description": "Rapid pandemic global risk-off drawdown and volatility spike",
    },
    {
        "crisis_id": "2022_RATE_CYCLE",
        "name": "2022 Rate-Tightening Cycle",
        "start_date": "2022-01-03",
        "end_date": "2022-10-14",
        "description": "Simultaneous equity & duration bond drawdown during aggressive Fed/global hikes",
    },
]


def _prepare_aligned_portfolio_returns(
    holdings: List[Dict[str, Any]],
    lookback_days: int,
    base_currency: str,
) -> Tuple[List[str], np.ndarray, pd.DataFrame, Dict[str, str], Dict[str, Dict[str, float]]]:
    if not holdings:
        raise ValueError("Portfolio must include at least one holding.")

    base_ccy = (base_currency or "USD").upper().strip()
    if base_ccy not in SUPPORTED_BASE_CURRENCIES:
        raise ValueError(f"Unsupported base_currency '{base_ccy}'.")

    raw_weights: Dict[str, float] = {}
    for h in holdings:
        sym = normalize_ticker_input(str(h.get("ticker", "")))
        wt = float(h.get("weight", 0.0))
        if sym and wt > 0.0:
            raw_weights[sym] = raw_weights.get(sym, 0.0) + wt
    if not raw_weights:
        raise ValueError("Portfolio must contain positive holding weights.")

    total_w = sum(raw_weights.values())
    symbols = list(raw_weights.keys())
    weights = np.array([raw_weights[s] / total_w for s in symbols], dtype=float)

    series_list: List[pd.Series] = []
    provenance: Dict[str, str] = {}
    sens_map: Dict[str, Dict[str, float]] = {}
    fx_cache: Dict[str, Any] = {}

    for sym in symbols:
        df, _, snap = fetch_market_data_with_meta(sym, period="5y")
        provenance[sym] = snap.data_source
        r_loc = df["Close"].astype(float).pct_change().dropna().rename(sym)

        q_ccy, _ = infer_currency(sym)
        fx_ret, _, _ = _resolve_fx_series(q_ccy, base_ccy, fx_cache)
        if fx_ret is not None:
            aligned_fx = fx_ret.reindex(r_loc.index).ffill(limit=3).fillna(0.0)
            r_conv = ((1.0 + r_loc) * (1.0 + aligned_fx) - 1.0).rename(sym)
        else:
            r_conv = r_loc
        series_list.append(r_conv)

        try:
            sens_map[sym] = compute_risk_profile(sym)["sensitivities"]
        except Exception:
            sens_map[sym] = {"market_beta": 1.0, "vix_sensitivity": -0.05, "rate_10y_sensitivity": -0.02}

    lookback = max(60, min(int(lookback_days), 756))
    panel = pd.concat(series_list, axis=1, sort=False).dropna().tail(lookback)
    if len(panel) < 30:
        raise ValueError("Insufficient aligned trading history (<30 sessions) across holdings.")

    return symbols, weights, panel, provenance, sens_map


def _nearest_psd_cholesky(cov: np.ndarray) -> np.ndarray:
    sym_cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym_cov)
    eigvals_clipped = np.maximum(eigvals, 1e-10)
    psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
    return np.linalg.cholesky(0.5 * (psd + psd.T))


def run_portfolio_monte_carlo(
    holdings: List[Dict[str, Any]],
    horizon_days: int = 63,
    n_paths: int = 1000,
    initial_capital: float = 100_000.0,
    lookback_days: int = 252,
    base_currency: str = "USD",
    distribution: str = "student_t",
    seed: int = 42,
    equity_shock_pct: float = 0.0,
    fx_depreciation_pct: float = 0.0,
    rate_shock_pp: float = 0.0,
    commodity_shock_pct: float = 0.0,
    volatility_multiplier: float = 1.0,
    correlation_shift: float = 0.0,
) -> Dict[str, Any]:
    """
    Milestone 5: Reproducible Financial Digital Twin Monte Carlo Simulator.
    Simulates correlated multi-asset capital trajectories under historical drift/covariance
    plus configurable simultaneous market/FX/rate/commodity/volatility/correlation shocks.
    """
    symbols, weights, panel, provenance, sens_map = _prepare_aligned_portfolio_returns(
        holdings, lookback_days=lookback_days, base_currency=base_currency
    )
    H = max(5, min(int(horizon_days), 252))
    paths_n = max(100, min(int(n_paths), 5000))
    cap0 = max(100.0, float(initial_capital))
    vol_mult = max(0.25, min(float(volatility_multiplier), 4.0))
    corr_lambda = max(0.0, min(float(correlation_shift), 0.85))
    dist_mode = "student_t" if str(distribution).lower() == "student_t" else "gaussian"

    R = panel[symbols].values  # shape (T, N)
    mu_vec = np.mean(R, axis=0)
    if len(symbols) == 1:
        cov_base = np.array([[float(np.var(R[:, 0], ddof=1))]], dtype=float)
    else:
        cov_base = np.cov(R, rowvar=False, ddof=1)

    # Apply correlation stress shift toward +1.0 & volatility multiplier
    stds = np.sqrt(np.maximum(1e-10, np.diag(cov_base))) * vol_mult
    corr_base = cov_base / np.outer(np.sqrt(np.maximum(1e-10, np.diag(cov_base))), np.sqrt(np.maximum(1e-10, np.diag(cov_base))))
    ones_mat = np.ones_like(corr_base)
    corr_stressed = (1.0 - corr_lambda) * corr_base + corr_lambda * ones_mat
    np.fill_diagonal(corr_stressed, 1.0)
    cov_stressed = corr_stressed * np.outer(stds, stds)

    chol = _nearest_psd_cholesky(cov_stressed)

    # Compute Day-1 instantaneous simultaneous multi-factor shock per asset
    day1_shock = np.zeros(len(symbols), dtype=float)
    base_ccy = (base_currency or "USD").upper().strip()
    for i, sym in enumerate(symbols):
        s = sens_map[sym]
        spec = resolve_universal_adapter(sym)
        q_ccy, _ = infer_currency(sym)

        # Equity shock scaled by beta (for equity/index/crypto/hybrid risk assets)
        eq_part = (s["market_beta"] * equity_shock_pct / 100.0) if spec.asset_class in {"equity", "index", "crypto"} else (0.3 * equity_shock_pct / 100.0)
        # Rate shock sensitivity: rate_10y_sensitivity is decimal per +1.0 pp
        rate_part = s["rate_10y_sensitivity"] * rate_shock_pp
        # Commodity direct/indirect shock
        comm_part = (commodity_shock_pct / 100.0) if spec.asset_class == "commodity" else (-0.08 * commodity_shock_pct / 100.0)
        # FX depreciation effect when holding foreign-quoted assets vs base_currency
        fx_part = (-fx_depreciation_pct / 100.0) if (base_ccy != "LOCAL" and q_ccy != base_ccy) else 0.0
        day1_shock[i] = np.clip(eq_part + rate_part + comm_part + fx_part, -0.60, 0.60)

    rng = np.random.default_rng(int(seed))
    n_assets = len(symbols)

    if dist_mode == "student_t":
        df_t = 5.0
        raw_z = rng.standard_t(df_t, size=(paths_n, H, n_assets)) * np.sqrt((df_t - 2.0) / df_t)
    else:
        raw_z = rng.standard_normal(size=(paths_n, H, n_assets))

    # Asset simulated returns shape (paths_n, H, n_assets)
    correlated_shocks = raw_z @ chol.T
    sim_asset_rets = np.clip(mu_vec[None, None, :] + correlated_shocks, -0.85, 2.50)
    sim_asset_rets[:, 0, :] = np.clip(sim_asset_rets[:, 0, :] + day1_shock[None, :], -0.85, 2.50)

    # Constant-rebalanced weight portfolio daily return paths: (paths_n, H)
    port_path_rets = np.tensordot(sim_asset_rets, weights, axes=([2], [0]))

    cap_paths = np.empty((paths_n, H + 1), dtype=float)
    cap_paths[:, 0] = cap0
    cap_paths[:, 1:] = cap0 * np.cumprod(1.0 + port_path_rets, axis=1)

    # Sample fan chart points cleanly (max ~45 steps for responsive UI charts)
    step_idx = sorted(set(list(range(0, H + 1, max(1, H // 42))) + [H]))
    fan_chart: List[Dict[str, Any]] = []
    for d in step_idx:
        col = cap_paths[:, d]
        fan_chart.append(
            {
                "day": int(d),
                "p05": round(float(np.percentile(col, 5)), 2),
                "p25": round(float(np.percentile(col, 25)), 2),
                "p50": round(float(np.percentile(col, 50)), 2),
                "p75": round(float(np.percentile(col, 75)), 2),
                "p95": round(float(np.percentile(col, 95)), 2),
            }
        )

    terminal_caps = cap_paths[:, -1]
    horizon_rets = (terminal_caps / cap0) - 1.0
    var95_ret, cvar95_ret = _historical_var_cvar(horizon_rets, 0.95)

    # Per-path maximum drawdown distribution
    running_max = np.maximum.accumulate(cap_paths, axis=1)
    path_dds = np.min((cap_paths - running_max) / running_max, axis=1) * 100.0

    return {
        "output_type": "SIMULATION_ONLY_NOT_FORECAST",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_currency": base_ccy,
        "tickers": symbols,
        "weights_pct": {s: round(float(weights[i] * 100.0), 2) for i, s in enumerate(symbols)},
        "has_synthetic_component": any(src == "synthetic_fallback" for src in provenance.values()),
        "assumptions": {
            "seed": int(seed),
            "n_paths": paths_n,
            "horizon_days": H,
            "initial_capital": cap0,
            "distribution": dist_mode,
            "student_t_df": 5 if dist_mode == "student_t" else None,
            "rebalance_rule": "Constant daily target weights (frictionless simulation)",
            "calibration_window_start": pd.Timestamp(panel.index[0]).strftime("%Y-%m-%d"),
            "calibration_window_end": pd.Timestamp(panel.index[-1]).strftime("%Y-%m-%d"),
            "aligned_sessions": int(len(panel)),
            "shocks": {
                "equity_shock_pct": float(equity_shock_pct),
                "fx_depreciation_pct": float(fx_depreciation_pct),
                "rate_shock_pp": float(rate_shock_pp),
                "commodity_shock_pct": float(commodity_shock_pct),
                "volatility_multiplier": round(vol_mult, 2),
                "correlation_shift": round(corr_lambda, 2),
            },
        },
        "summary": {
            "initial_capital": round(cap0, 2),
            "terminal_p05": round(float(np.percentile(terminal_caps, 5)), 2),
            "terminal_median": round(float(np.percentile(terminal_caps, 50)), 2),
            "terminal_mean": round(float(np.mean(terminal_caps)), 2),
            "terminal_p95": round(float(np.percentile(terminal_caps, 95)), 2),
            "median_return_pct": round(float(np.median(horizon_rets) * 100.0), 2),
            "mc_var_95_loss_pct": round(-var95_ret * 100.0, 2),
            "mc_cvar_95_loss_pct": round(-cvar95_ret * 100.0, 2),
            "median_max_drawdown_pct": round(float(np.median(path_dds)), 2),
            "p95_worst_max_drawdown_pct": round(float(np.percentile(path_dds, 5)), 2),
            "prob_loss_pct": round(float(np.mean(horizon_rets < 0.0) * 100.0), 1),
            "prob_gain_gt_10pct": round(float(np.mean(horizon_rets > 0.10) * 100.0), 1),
        },
        "fan_chart": fan_chart,
    }


def run_historical_crisis_replays(
    holdings: List[Dict[str, Any]],
    initial_capital: float = 100_000.0,
) -> List[Dict[str, Any]]:
    """
    Replay real aligned historical market crises (2008 GFC, 2020 COVID, 2022 Rate Cycle)
    using verified multi-decade OHLCV series. Unlisted assets in earlier windows are explicitly
    disclosed and excluded rather than backfilled.
    """
    if not holdings:
        return []

    raw_weights: Dict[str, float] = {}
    for h in holdings:
        sym = normalize_ticker_input(str(h.get("ticker", "")))
        wt = float(h.get("weight", 0.0))
        if sym and wt > 0.0:
            raw_weights[sym] = raw_weights.get(sym, 0.0) + wt
    if not raw_weights:
        return []

    hist_dfs: Dict[str, Tuple[pd.DataFrame, Dict[str, Any]]] = {}
    for sym in raw_weights:
        try:
            df, study = fetch_50y_history(sym)
            # Only replay genuine multi-decade or verified 5y histories; check start/end coverage honestly
            if not df.empty:
                hist_dfs[sym] = (df, study)
        except Exception:
            continue

    cap0 = max(100.0, float(initial_capital))
    replays: List[Dict[str, Any]] = []

    for cw in CRISIS_WINDOWS:
        s_dt = pd.Timestamp(cw["start_date"])
        e_dt = pd.Timestamp(cw["end_date"])
        covered_rets: List[pd.Series] = []
        covered_syms: List[str] = []
        excluded_syms: List[str] = []

        for sym in raw_weights:
            pair = hist_dfs.get(sym)
            if pair is None:
                excluded_syms.append(sym)
                continue
            df, _ = pair
            sub = df.loc[(df.index >= s_dt) & (df.index <= e_dt)]
            if len(sub) < 15:
                excluded_syms.append(sym)
                continue
            r = sub["Close"].astype(float).pct_change().dropna().rename(sym)
            covered_rets.append(r)
            covered_syms.append(sym)

        if not covered_syms:
            replays.append(
                {
                    "crisis_id": cw["crisis_id"],
                    "name": cw["name"],
                    "description": cw["description"],
                    "window": {"start_date": cw["start_date"], "end_date": cw["end_date"]},
                    "covered": False,
                    "assets_covered": [],
                    "assets_excluded_unlisted": excluded_syms,
                    "reason": "None of the selected assets had verified trading history during this crisis window.",
                }
            )
            continue

        panel = pd.concat(covered_rets, axis=1, sort=False).dropna()
        if len(panel) < 10:
            replays.append(
                {
                    "crisis_id": cw["crisis_id"],
                    "name": cw["name"],
                    "description": cw["description"],
                    "window": {"start_date": cw["start_date"], "end_date": cw["end_date"]},
                    "covered": False,
                    "assets_covered": covered_syms,
                    "assets_excluded_unlisted": excluded_syms,
                    "reason": "Insufficient overlapping trading days across covered holdings in crisis window.",
                }
            )
            continue

        sub_w = np.array([raw_weights[s] for s in covered_syms], dtype=float)
        sub_w = sub_w / np.sum(sub_w)
        p_rets = panel[covered_syms].values @ sub_w
        eq = cap0 * np.cumprod(1.0 + p_rets)
        rmax = np.maximum.accumulate(eq)
        dds = (eq - rmax) / rmax * 100.0
        cum_ret = (eq[-1] / cap0 - 1.0) * 100.0
        ann_vol = float(np.std(p_rets, ddof=1) * np.sqrt(252.0) * 100.0) if len(p_rets) > 1 else 0.0

        curve = [
            {
                "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                "portfolio_value": round(float(val), 2),
                "drawdown_pct": round(float(dd), 2),
            }
            for dt, val, dd in zip(panel.index, eq, dds)
        ]

        asset_impacts = {
            sym: round(float((np.prod(1.0 + panel[sym].values) - 1.0) * 100.0), 2)
            for sym in covered_syms
        }

        replays.append(
            {
                "crisis_id": cw["crisis_id"],
                "name": cw["name"],
                "description": cw["description"],
                "window": {
                    "start_date": pd.Timestamp(panel.index[0]).strftime("%Y-%m-%d"),
                    "end_date": pd.Timestamp(panel.index[-1]).strftime("%Y-%m-%d"),
                    "trading_days": int(len(panel)),
                },
                "covered": True,
                "assets_covered": covered_syms,
                "assets_excluded_unlisted": excluded_syms,
                "cumulative_return_pct": round(float(cum_ret), 2),
                "max_drawdown_pct": round(float(np.min(dds)), 2),
                "annualized_volatility_pct": round(ann_vol, 2),
                "ending_value": round(float(eq[-1]), 2),
                "asset_cumulative_returns_pct": asset_impacts,
                "equity_curve": curve,
            }
        )

    return replays


def compare_digital_twin_scenarios(
    current_holdings: List[Dict[str, Any]],
    candidate_holdings: List[Dict[str, Any]],
    sim_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Side-by-side Financial Digital Twin comparison between Current Allocation and Proposed Rebalanced Allocation
    under identical RNG seed, horizon, base currency, and simultaneous macro shock configuration.
    """
    seed = int(sim_kwargs.get("seed", 42))
    base_sim = run_portfolio_monte_carlo(holdings=current_holdings, **{**sim_kwargs, "seed": seed})
    cand_sim = run_portfolio_monte_carlo(holdings=candidate_holdings, **{**sim_kwargs, "seed": seed})

    bs = base_sim["summary"]
    cs = cand_sim["summary"]

    return {
        "output_type": "SIDE_BY_SIDE_SCENARIO_COMPARISON",
        "seed": seed,
        "base_currency": base_sim["base_currency"],
        "current_portfolio": base_sim,
        "candidate_portfolio": cand_sim,
        "deltas": {
            "terminal_median_delta": round(cs["terminal_median"] - bs["terminal_median"], 2),
            "median_return_delta_pct": round(cs["median_return_pct"] - bs["median_return_pct"], 2),
            "mc_cvar_95_loss_delta_pct": round(cs["mc_cvar_95_loss_pct"] - bs["mc_cvar_95_loss_pct"], 2),
            "mc_var_95_loss_delta_pct": round(cs["mc_var_95_loss_pct"] - bs["mc_var_95_loss_pct"], 2),
            "p95_max_drawdown_delta_pct": round(cs["p95_worst_max_drawdown_pct"] - bs["p95_worst_max_drawdown_pct"], 2),
            "prob_loss_delta_pct": round(cs["prob_loss_pct"] - bs["prob_loss_pct"], 1),
        },
    }
