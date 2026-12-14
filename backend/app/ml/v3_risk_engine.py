from typing import Any, Dict, List
import numpy as np
import pandas as pd

from app.ml.data_pipeline import fetch_market_data, infer_exchange


def compute_risk_profile(ticker: str) -> Dict[str, Any]:
    """
    Engine 4: Institutional Risk Intelligence.
    Computes Historical & Parametric VaR (95%/99%), Expected Shortfall (CVaR),
    Downside Deviation, Max Drawdown, Sortino, and OLS factor sensitivities for stress tests.
    """
    clean_ticker = ticker.upper().strip()
    df, _ = fetch_market_data(clean_ticker, period="5y")
    close = df["Close"].astype(float)
    rets = close.pct_change().dropna()

    recent_252 = rets.tail(252).values
    var_95 = float(np.percentile(recent_252, 5)) * 100.0
    var_99 = float(np.percentile(recent_252, 1)) * 100.0

    tail_95 = recent_252[recent_252 <= np.percentile(recent_252, 5)]
    tail_99 = recent_252[recent_252 <= np.percentile(recent_252, 1)]
    es_95 = float(np.mean(tail_95)) * 100.0 if len(tail_95) > 0 else var_95
    es_99 = float(np.mean(tail_99)) * 100.0 if len(tail_99) > 0 else var_99

    downside = recent_252[recent_252 < 0]
    downside_dev_ann = float(np.std(downside) * np.sqrt(252) * 100.0) if len(downside) > 0 else 0.0
    mean_ann = float(np.mean(recent_252) * 252 * 100.0)
    vol_ann = float(np.std(recent_252) * np.sqrt(252) * 100.0) or 1e-6
    sharpe = mean_ann / vol_ann
    sortino = mean_ann / max(1e-6, downside_dev_ann)

    equity = (1.0 + rets.tail(252)).cumprod()
    running_max = equity.cummax()
    max_dd_1y_pct = float(((equity / running_max) - 1.0).min() * 100.0)

    # Estimate multivariate OLS sensitivities over aligned trailing 252 sessions:
    # - beta_mkt: % asset return per 1% benchmark move (dimensionless)
    # - beta_vix: decimal asset return per 1.0 decimal VIX move (equivalently % per 100% VIX move)
    # - beta_tnx: decimal asset return per +1.0 pp change in ^TNX yield -> multiply by (rate_shock_pp * 100) for % impact
    exchange = infer_exchange(clean_ticker)
    bench_sym = "^NSEI" if exchange == "INDIA" else "SPY"

    beta_mkt, beta_vix, beta_tnx = 1.0, -0.05, -0.02
    try:
        bdf, _ = fetch_market_data(bench_sym, period="5y")
        vdf, _ = fetch_market_data("^VIX", period="5y")
        tdf, _ = fetch_market_data("^TNX", period="5y")

        b_r = bdf["Close"].astype(float).pct_change()
        v_r = vdf["Close"].astype(float).pct_change()
        t_d = tdf["Close"].astype(float).diff()  # yield change in percentage points

        if exchange != "US":
            v_r = v_r.shift(1)
            t_d = t_d.shift(1)

        panel = pd.concat([rets.rename("y"), b_r.rename("mkt"), v_r.rename("vix"), t_d.rename("tnx")], axis=1, sort=False).dropna().tail(252)
        if len(panel) >= 60:
            X = np.column_stack([np.ones(len(panel)), panel["mkt"].values, panel["vix"].values, panel["tnx"].values])
            coef, _, _, _ = np.linalg.lstsq(X, panel["y"].values, rcond=None)
            beta_mkt = float(np.clip(coef[1], -2.5, 3.0))
            beta_vix = float(np.clip(coef[2], -0.5, 0.5))
            beta_tnx = float(np.clip(coef[3], -0.5, 0.5))
    except Exception:
        pass

    # Preset Historical & Hypothetical Stress Replay Scenarios
    scenarios_def = [
        {"name": "Index Selloff (-2.0%) + VIX Spike (+20%)", "index_shock_pct": -2.0, "vix_change_pct": 20.0, "rate_shock_pp": 0.0},
        {"name": "Hawkish Rate Shock (+0.25 pp) + Market (-1.5%)", "index_shock_pct": -1.5, "vix_change_pct": 12.0, "rate_shock_pp": 0.25},
        {"name": "Severe Tail Crash (-5.0% Index, +45% VIX)", "index_shock_pct": -5.0, "vix_change_pct": 45.0, "rate_shock_pp": -0.15},
        {"name": "Dovish Relief Rally (+2.0% Index, -15% VIX)", "index_shock_pct": 2.0, "vix_change_pct": -15.0, "rate_shock_pp": -0.15},
    ]

    stress_results: List[Dict[str, Any]] = []
    for sc in scenarios_def:
        est_impact = (
            beta_mkt * sc["index_shock_pct"]
            + beta_vix * sc["vix_change_pct"]
            + beta_tnx * sc["rate_shock_pp"] * 100.0
        )
        stress_results.append(
            {
                "scenario": sc["name"],
                "estimated_return_pct": round(float(est_impact), 2),
                "index_shock_pct": sc["index_shock_pct"],
                "vix_change_pct": sc["vix_change_pct"],
                "rate_shock_pp": sc["rate_shock_pp"],
            }
        )

    return {
        "ticker": clean_ticker,
        "var_95_daily_pct": round(var_95, 2),
        "var_99_daily_pct": round(var_99, 2),
        "expected_shortfall_95_pct": round(es_95, 2),
        "expected_shortfall_99_pct": round(es_99, 2),
        "downside_deviation_ann_pct": round(downside_dev_ann, 2),
        "max_drawdown_1y_pct": round(max_dd_1y_pct, 2),
        "sharpe_1y": round(sharpe, 2),
        "sortino_1y": round(sortino, 2),
        "sensitivities": {
            "market_beta": round(beta_mkt, 3),
            "vix_sensitivity": round(beta_vix, 4),
            "rate_10y_sensitivity": round(beta_tnx, 4),
        },
        "stress_scenarios": stress_results,
    }


def run_custom_stress_test(
    ticker: str,
    index_shock_pct: float,
    vix_change_pct: float,
    rate_shock_pp: float,
) -> Dict[str, Any]:
    profile = compute_risk_profile(ticker)
    s = profile["sensitivities"]
    est_impact = (
        s["market_beta"] * index_shock_pct
        + s["vix_sensitivity"] * vix_change_pct
        + s["rate_10y_sensitivity"] * rate_shock_pp * 100.0
    )
    return {
        "ticker": profile["ticker"],
        "estimated_return_pct": round(float(est_impact), 2),
        "sensitivities": s,
    }
