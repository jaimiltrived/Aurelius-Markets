from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm

from app.ml.data_pipeline import (
    fetch_market_data_with_meta,
    infer_currency,
    infer_exchange,
)
from app.ml.screener import SCREENER_UNIVERSE
from app.ml.symbol_search import normalize_ticker_input
from app.ml.v3_knowledge_graph import ENTITY_METADATA
from app.ml.v3_risk_engine import compute_risk_profile


_SECTOR_LOOKUP: Dict[str, str] = {
    item["ticker"].upper(): item["sector"]
    for item in SCREENER_UNIVERSE
    if "ticker" in item and "sector" in item
}

SUPPORTED_BASE_CURRENCIES = {"USD", "INR", "GBP", "EUR", "JPY", "LOCAL"}


def resolve_asset_sector(ticker: str) -> str:
    t = ticker.upper().strip()
    if t in _SECTOR_LOOKUP:
        return _SECTOR_LOOKUP[t]
    if t in ENTITY_METADATA and "sector" in ENTITY_METADATA[t]:
        return str(ENTITY_METADATA[t]["sector"])
    ex = infer_exchange(t)
    if t.startswith("^"):
        return f"{ex} Market Index"
    return f"{ex} Equities"


def _parametric_var_cvar(mean_daily: float, std_daily: float, confidence: float) -> Tuple[float, float]:
    """
    Gaussian parametric Value-at-Risk and Conditional VaR (Expected Shortfall).
    Returns SIGNED return values (negative = loss).
    Positive-loss convention is simply -var_ret and -cvar_ret, satisfying CVaR_loss >= VaR_loss.
    """
    if std_daily <= 1e-10:
        return float(mean_daily), float(mean_daily)
    alpha = 1.0 - confidence
    z = float(norm.ppf(confidence))
    phi = float(norm.pdf(z))
    var_ret = mean_daily - z * std_daily
    cvar_ret = mean_daily - std_daily * (phi / max(1e-8, alpha))
    return float(var_ret), float(cvar_ret)


def _historical_var_cvar(returns: np.ndarray, confidence: float) -> Tuple[float, float]:
    """
    Empirical historical Value-at-Risk and Conditional VaR (Expected Shortfall).
    Returns SIGNED return values (negative = loss) computed via exact upper-tail losses:
    loss = -returns; VaR_loss = percentile(loss, 100*c); CVaR_loss = mean(loss[loss >= VaR_loss]).
    Guarantees CVaR_loss >= VaR_loss in positive-loss space (and cvar_ret <= var_ret in return space).
    """
    if len(returns) == 0:
        return 0.0, 0.0
    losses = -np.asarray(returns, dtype=float)
    var_loss = float(np.percentile(losses, confidence * 100.0))
    tail_losses = losses[losses >= var_loss - 1e-12]
    cvar_loss = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_loss
    return -var_loss, -cvar_loss


def _resolve_fx_series(
    quote_ccy: str,
    base_ccy: str,
    fx_cache: Dict[str, Tuple[pd.Series | None, str, str]],
) -> Tuple[pd.Series | None, str, str]:
    """
    Resolve causal daily FX return series converting 1 unit of `quote_ccy` into `base_ccy`:
    r_base = (1 + r_local) * (1 + r_fx) - 1.
    Never accepts synthetic_fallback as verified FX data.
    Returns (fx_return_series_or_None, pair_label, status).
    """
    if base_ccy == "LOCAL" or quote_ccy == base_ccy:
        return None, f"{quote_ccy}/{quote_ccy}", "native_currency"

    cache_key = f"{quote_ccy}->{base_ccy}"
    if cache_key in fx_cache:
        return fx_cache[cache_key]

    direct_sym = f"{quote_ccy}{base_ccy}=X"
    inv_sym = f"{base_ccy}{quote_ccy}=X"

    # Try direct pair first
    df_d, _, snap_d = fetch_market_data_with_meta(direct_sym, period="5y")
    if snap_d.integrity_passed and snap_d.data_source != "synthetic_fallback" and len(df_d) >= 30:
        fx_ret = df_d["Close"].astype(float).pct_change().dropna().rename(direct_sym)
        res = (fx_ret, direct_sym, f"fx_{snap_d.data_source}")
        fx_cache[cache_key] = res
        return res

    # Try inverse pair and invert close price cleanly: E_t = 1 / S_t
    df_i, _, snap_i = fetch_market_data_with_meta(inv_sym, period="5y")
    if snap_i.integrity_passed and snap_i.data_source != "synthetic_fallback" and len(df_i) >= 30:
        inv_close = 1.0 / df_i["Close"].astype(float).replace(0.0, np.nan)
        fx_ret = inv_close.pct_change().dropna().rename(f"1/{inv_sym}")
        res = (fx_ret, f"1/{inv_sym}", f"fx_{snap_i.data_source}")
        fx_cache[cache_key] = res
        return res

    res = (None, direct_sym, "fx_unavailable_local_fallback")
    fx_cache[cache_key] = res
    return res


def compute_portfolio_risk(
    holdings: List[Dict[str, Any]],
    lookback_days: int = 252,
    base_currency: str = "USD",
    custom_shock: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """
    Milestone 3 (Audited): Multi-Asset Portfolio Risk Engine.
    - Supports positive-loss VaR/CVaR invariants (CVaR_loss >= VaR_loss) alongside signed returns.
    - Supports point-in-time base-currency FX conversion with provenance tracking.
    - Validates covariance matrix symmetry & positive-semidefiniteness.
    - Computes exact Euler risk decomposition, correlation matrix, exposures, and stress tests.
    """
    if not holdings:
        raise ValueError("Portfolio must contain at least one holding.")

    base_ccy = (base_currency or "USD").upper().strip()
    if base_ccy not in SUPPORTED_BASE_CURRENCIES:
        raise ValueError(f"Unsupported base_currency '{base_ccy}'. Allowed: {sorted(SUPPORTED_BASE_CURRENCIES)}")

    raw_weights: Dict[str, float] = {}
    for h in holdings:
        sym = normalize_ticker_input(str(h.get("ticker", "")))
        wt = float(h.get("weight", 0.0))
        if not sym or wt <= 0.0:
            continue
        raw_weights[sym] = raw_weights.get(sym, 0.0) + wt

    if not raw_weights:
        raise ValueError("Portfolio must have positive weights for valid assets.")

    total_w = sum(raw_weights.values())
    if total_w <= 0.0:
        raise ValueError("Total portfolio weight must be strictly positive.")

    symbols = list(raw_weights.keys())
    weights = np.array([raw_weights[s] / total_w for s in symbols], dtype=float)
    lookback = max(60, min(int(lookback_days), 756))

    local_series: List[pd.Series] = []
    converted_series: List[pd.Series] = []
    provenance: Dict[str, str] = {}
    sensitivities_map: Dict[str, Dict[str, float]] = {}
    fx_notes: Dict[str, Dict[str, str]] = {}
    fx_cache: Dict[str, Tuple[pd.Series | None, str, str]] = {}

    for sym in symbols:
        df, _, snap = fetch_market_data_with_meta(sym, period="5y")
        provenance[sym] = snap.data_source
        r_local = df["Close"].astype(float).pct_change().dropna().rename(sym)
        local_series.append(r_local)

        q_ccy, _ = infer_currency(sym)
        fx_ret, pair_lbl, fx_status = _resolve_fx_series(q_ccy, base_ccy, fx_cache)
        if fx_ret is not None:
            # Causal forward alignment across non-identical holiday calendars (no bfill!)
            aligned_fx = fx_ret.reindex(r_local.index).ffill(limit=3).fillna(0.0)
            r_conv = ((1.0 + r_local) * (1.0 + aligned_fx) - 1.0).rename(sym)
        else:
            r_conv = r_local.copy()
        converted_series.append(r_conv)
        fx_notes[sym] = {
            "quote_currency": q_ccy,
            "base_currency": base_ccy,
            "fx_pair": pair_lbl,
            "fx_status": fx_status,
        }

        try:
            sensitivities_map[sym] = compute_risk_profile(sym)["sensitivities"]
        except Exception:
            sensitivities_map[sym] = {"market_beta": 1.0, "vix_sensitivity": -0.05, "rate_10y_sensitivity": -0.02}

    panel_conv = pd.concat(converted_series, axis=1, sort=False).dropna().tail(lookback)
    panel_local = pd.concat(local_series, axis=1, sort=False).reindex(panel_conv.index).dropna()
    if len(panel_conv) < 30:
        raise ValueError("Insufficient overlapping trading history (<30 aligned sessions) across selected assets.")

    R = panel_conv[symbols].values
    R_local = panel_local[symbols].values
    port_rets = R @ weights
    port_rets_local = R_local @ weights

    mean_daily = float(np.mean(port_rets))
    std_daily = float(np.std(port_rets, ddof=1)) if len(port_rets) > 1 else 0.0
    local_std_daily = float(np.std(port_rets_local, ddof=1)) if len(port_rets_local) > 1 else 0.0

    # Signed return and positive-loss VaR / CVaR
    h_var95, h_cvar95 = _historical_var_cvar(port_rets, 0.95)
    h_var99, h_cvar99 = _historical_var_cvar(port_rets, 0.99)
    p_var95, p_cvar95 = _parametric_var_cvar(mean_daily, std_daily, 0.95)
    p_var99, p_cvar99 = _parametric_var_cvar(mean_daily, std_daily, 0.99)

    ann_ret_pct = mean_daily * 252.0 * 100.0
    ann_vol_pct = std_daily * np.sqrt(252.0) * 100.0
    local_ann_vol_pct = local_std_daily * np.sqrt(252.0) * 100.0
    sharpe = (mean_daily / std_daily * np.sqrt(252.0)) if std_daily > 1e-8 else 0.0
    down = port_rets[port_rets < 0]
    down_std = float(np.std(down, ddof=1)) if len(down) > 1 else 1e-8
    sortino = (mean_daily / down_std * np.sqrt(252.0)) if down_std > 1e-8 else 0.0

    equity = np.cumprod(1.0 + port_rets)
    rmax = np.maximum.accumulate(equity)
    max_dd_pct = float(np.min((equity - rmax) / rmax) * 100.0)

    # Covariance, PSD audit, Correlation, Diversification Ratio, and Euler Risk Contribution
    if len(symbols) == 1:
        cov_daily = np.array([[float(np.var(R[:, 0], ddof=1))]], dtype=float)
        cov_local_daily = np.array([[float(np.var(R_local[:, 0], ddof=1))]], dtype=float)
        corr_mat = np.array([[1.0]], dtype=float)
    else:
        cov_daily = np.cov(R, rowvar=False, ddof=1)
        cov_daily = 0.5 * (cov_daily + cov_daily.T)
        cov_local_daily = np.cov(R_local, rowvar=False, ddof=1)
        corr_mat = np.corrcoef(R, rowvar=False)

    eigvals = np.linalg.eigvalsh(cov_daily)
    min_eig = float(np.min(eigvals))
    cov_psd_valid = min_eig >= -1e-10

    asset_vols_daily = np.sqrt(np.maximum(0.0, np.diag(cov_daily)))
    asset_local_vols_daily = np.sqrt(np.maximum(0.0, np.diag(cov_local_daily)))
    port_var_daily = float(weights.T @ cov_daily @ weights)
    port_vol_daily = float(np.sqrt(max(0.0, port_var_daily)))

    weighted_standalone_vol = float(np.sum(weights * asset_vols_daily))
    diversification_ratio = (weighted_standalone_vol / port_vol_daily) if port_vol_daily > 1e-10 else 1.0

    marginal_contrib = (cov_daily @ weights) / port_vol_daily if port_vol_daily > 1e-10 else np.zeros_like(weights)
    component_contrib = weights * marginal_contrib
    pct_risk_contrib = (
        (component_contrib / port_vol_daily) * 100.0
        if port_vol_daily > 1e-10
        else weights * 100.0
    )

    inv_vols = np.where(asset_vols_daily > 1e-8, 1.0 / asset_vols_daily, 1.0)
    risk_parity_weights = inv_vols / np.sum(inv_vols)

    holding_details: List[Dict[str, Any]] = []
    sector_map: Dict[str, Dict[str, float]] = {}
    currency_map: Dict[str, Dict[str, float]] = {}
    exchange_map: Dict[str, Dict[str, float]] = {}

    for i, sym in enumerate(symbols):
        wt_pct = float(weights[i] * 100.0)
        rc_pct = float(pct_risk_contrib[i])
        ex = infer_exchange(sym)
        ccy_code, ccy_sym = infer_currency(sym)
        sec = resolve_asset_sector(sym)
        asset_ann_vol = float(asset_vols_daily[i] * np.sqrt(252.0) * 100.0)
        asset_local_ann_vol = float(asset_local_vols_daily[i] * np.sqrt(252.0) * 100.0)

        holding_details.append(
            {
                "ticker": sym,
                "exchange": ex,
                "currency_code": ccy_code,
                "currency_symbol": ccy_sym,
                "sector": sec,
                "data_source": provenance[sym],
                "fx_pair": fx_notes[sym]["fx_pair"],
                "fx_status": fx_notes[sym]["fx_status"],
                "weight_pct": round(wt_pct, 2),
                "risk_parity_weight_pct": round(float(risk_parity_weights[i] * 100.0), 2),
                "local_standalone_vol_ann_pct": round(asset_local_ann_vol, 2),
                "standalone_vol_ann_pct": round(asset_ann_vol, 2),
                "marginal_risk_ann_pct": round(float(marginal_contrib[i] * np.sqrt(252.0) * 100.0), 3),
                "euler_risk_contribution_ann_pct": round(float(component_contrib[i] * np.sqrt(252.0) * 100.0), 3),
                "risk_contribution_pct": round(rc_pct, 2),
                "market_beta": sensitivities_map[sym]["market_beta"],
            }
        )

        for bucket, label in ((sector_map, sec), (currency_map, ccy_code), (exchange_map, ex)):
            if label not in bucket:
                bucket[label] = {"weight_pct": 0.0, "risk_share_pct": 0.0}
            bucket[label]["weight_pct"] += wt_pct
            bucket[label]["risk_share_pct"] += rc_pct

    def _finalize_exposure(mp: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
        out = [
            {
                "name": k,
                "weight_pct": round(v["weight_pct"], 2),
                "risk_share_pct": round(v["risk_share_pct"], 2),
            }
            for k, v in mp.items()
        ]
        out.sort(key=lambda x: x["weight_pct"], reverse=True)
        return out

    # Sensitivity-weighted stress scenarios:
    # market_beta is dimensionless (%/%), vix_sensitivity is dec/(dec move), rate_10y_sensitivity is dec/pp.
    port_beta_mkt = float(sum(weights[i] * sensitivities_map[sym]["market_beta"] for i, sym in enumerate(symbols)))
    port_beta_vix = float(sum(weights[i] * sensitivities_map[sym]["vix_sensitivity"] for i, sym in enumerate(symbols)))
    port_beta_tnx = float(sum(weights[i] * sensitivities_map[sym]["rate_10y_sensitivity"] for i, sym in enumerate(symbols)))

    scenarios = [
        {"name": "2008-Style Systemic Crash (-6.0% Index, +55% VIX)", "index_shock_pct": -6.0, "vix_change_pct": 55.0, "rate_shock_pp": -0.25},
        {"name": "2020 Liquidity Shock (-5.0% Index, +45% VIX)", "index_shock_pct": -5.0, "vix_change_pct": 45.0, "rate_shock_pp": -0.15},
        {"name": "2022 Hawkish Rate Cycle (+0.50 pp 10Y, -2.5% Index)", "index_shock_pct": -2.5, "vix_change_pct": 18.0, "rate_shock_pp": 0.50},
        {"name": "Risk-On Relief Rally (+2.5% Index, -18% VIX)", "index_shock_pct": 2.5, "vix_change_pct": -18.0, "rate_shock_pp": -0.10},
    ]
    if custom_shock is not None:
        scenarios.insert(
            0,
            {
                "name": "Custom Scenario Shock",
                "index_shock_pct": float(custom_shock.get("index_shock_pct", -2.0)),
                "vix_change_pct": float(custom_shock.get("vix_change_pct", 20.0)),
                "rate_shock_pp": float(custom_shock.get("rate_shock_pp", 0.25)),
            },
        )

    stress_tests = []
    for sc in scenarios:
        est = (
            port_beta_mkt * sc["index_shock_pct"]
            + port_beta_vix * sc["vix_change_pct"]
            + port_beta_tnx * sc["rate_shock_pp"] * 100.0
        )
        stress_tests.append(
            {
                "scenario": sc["name"],
                "estimated_portfolio_return_pct": round(float(est), 2),
                "index_shock_pct": sc["index_shock_pct"],
                "vix_change_pct": sc["vix_change_pct"],
                "rate_shock_pp": sc["rate_shock_pp"],
            }
        )

    corr_matrix = [
        [round(float(corr_mat[r_i, c_i]), 3) for c_i in range(len(symbols))]
        for r_i in range(len(symbols))
    ]
    cov_ann_matrix = [
        [round(float(cov_daily[r_i, c_i] * 252.0), 6) for c_i in range(len(symbols))]
        for r_i in range(len(symbols))
    ]

    fx_converted_any = any(n["fx_status"].startswith("fx_") and n["fx_status"] != "fx_unavailable_local_fallback" for n in fx_notes.values())
    fx_missing_any = any(n["fx_status"] == "fx_unavailable_local_fallback" for n in fx_notes.values())

    return {
        "tickers": symbols,
        "base_currency": base_ccy,
        "fx_conversion_applied": fx_converted_any,
        "fx_missing_fallback_used": fx_missing_any,
        "aligned_sessions": int(len(panel_conv)),
        "window": {
            "start_date": pd.Timestamp(panel_conv.index[0]).strftime("%Y-%m-%d"),
            "end_date": pd.Timestamp(panel_conv.index[-1]).strftime("%Y-%m-%d"),
        },
        "has_synthetic_component": any(src == "synthetic_fallback" for src in provenance.values()),
        "covariance_psd_valid": cov_psd_valid,
        "covariance_min_eigenvalue": round(min_eig, 10),
        "loss_convention": "positive_loss_and_signed_return",
        "summary": {
            "annualized_return_pct": round(ann_ret_pct, 2),
            "annualized_volatility_pct": round(ann_vol_pct, 2),
            "local_annualized_volatility_pct": round(local_ann_vol_pct, 2),
            "sharpe_ratio": round(float(sharpe), 2),
            "sortino_ratio": round(float(sortino), 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "diversification_ratio": round(float(diversification_ratio), 3),
            # Positive-loss VaR/CVaR (conventional: CVaR_loss >= VaR_loss)
            "historical_var_95_loss_pct": round(-h_var95 * 100.0, 2),
            "historical_cvar_95_loss_pct": round(-h_cvar95 * 100.0, 2),
            "historical_var_99_loss_pct": round(-h_var99 * 100.0, 2),
            "historical_cvar_99_loss_pct": round(-h_cvar99 * 100.0, 2),
            "parametric_var_95_loss_pct": round(-p_var95 * 100.0, 2),
            "parametric_cvar_95_loss_pct": round(-p_cvar95 * 100.0, 2),
            "parametric_var_99_loss_pct": round(-p_var99 * 100.0, 2),
            "parametric_cvar_99_loss_pct": round(-p_cvar99 * 100.0, 2),
            # Signed return equivalents preserved for backward compatibility
            "historical_var_95_pct": round(h_var95 * 100.0, 2),
            "historical_cvar_95_pct": round(h_cvar95 * 100.0, 2),
            "historical_var_99_pct": round(h_var99 * 100.0, 2),
            "historical_cvar_99_pct": round(h_cvar99 * 100.0, 2),
            "parametric_var_95_pct": round(p_var95 * 100.0, 2),
            "parametric_cvar_95_pct": round(p_cvar95 * 100.0, 2),
            "parametric_var_99_pct": round(p_var99 * 100.0, 2),
            "parametric_cvar_99_pct": round(p_cvar99 * 100.0, 2),
            "portfolio_beta": round(port_beta_mkt, 3),
            "portfolio_vix_sensitivity": round(port_beta_vix, 4),
            "portfolio_rate_sensitivity": round(port_beta_tnx, 4),
        },
        "holdings": holding_details,
        "correlation_matrix": corr_matrix,
        "covariance_ann_matrix": cov_ann_matrix,
        "exposures": {
            "by_sector": _finalize_exposure(sector_map),
            "by_currency": _finalize_exposure(currency_map),
            "by_exchange": _finalize_exposure(exchange_map),
        },
        "stress_tests": stress_tests,
    }
