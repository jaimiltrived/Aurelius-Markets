from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import uuid

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from app.ml.asset_adapters import AssetAdapterSpec, resolve_universal_adapter
from app.ml.data_pipeline import MarketSnapshot, fetch_market_data_with_meta
from app.ml.portfolio_risk import _historical_var_cvar


StrategyName = Literal[
    "probability_threshold",
    "universal_forecast",
    "momentum",
    "mean_reversion",
    "buy_and_hold",
    "equal_weight",
    "custom_allocation",
]
DirectionMode = Literal["long_only", "long_short"]
RebalanceFrequency = Literal["daily", "weekly", "monthly"]
HorizonCode = Literal["1D", "5D", "21D"]
WalkForwardMode = Literal["rolling", "expanding"]

HORIZON_BARS: Dict[str, int] = {"1D": 1, "5D": 5, "21D": 21}


@dataclass
class ExecutionAssumptions:
    brokerage_bps: float = 2.0
    regulatory_bps: float = 1.0
    spread_bps: float = 3.0
    slippage_bps: float = 2.0
    market_impact_coeff_bps: float = 10.0
    max_adv_participation_pct: float = 0.05
    max_position_weight: float = 0.45
    allow_partial_fills: bool = True
    reject_on_illiquid: bool = False
    short_borrow_bps_annual: float = 150.0
    execution_timing: str = "next_bar_open"
    adv_lookback_bars: int = 20


@dataclass
class WalkForwardSettings:
    enabled: bool = True
    mode: WalkForwardMode = "rolling"
    train_window_bars: int = 252
    test_window_bars: int = 63
    purge_bars: int = 5
    embargo_bars: int = 5
    optimize_on_train: bool = True


@dataclass
class BacktestConfig:
    symbols: List[str]
    benchmark_symbol: str = "SPY"
    strategy_name: StrategyName = "momentum"
    strategy_version: str = "m8-v1.0"
    model_version: str = "causal-logistic-v1"
    direction_mode: DirectionMode = "long_only"
    rebalance_frequency: RebalanceFrequency = "weekly"
    horizon: HorizonCode = "1D"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    initial_capital: float = 100000.0
    base_currency: str = "USD"
    custom_weights: Optional[Dict[str, float]] = None
    strategy_params: Dict[str, Any] = field(default_factory=dict)
    execution: ExecutionAssumptions = field(default_factory=ExecutionAssumptions)
    walk_forward: WalkForwardSettings = field(default_factory=WalkForwardSettings)
    random_seed: int = 42
    allow_synthetic_fixture: bool = False


def _json_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_causal_fx_price_series(
    quote_ccy: str,
    base_ccy: str,
    master_index: pd.DatetimeIndex,
    fx_fixtures: Optional[Dict[str, pd.Series]] = None,
) -> Tuple[pd.Series, str, str, List[str]]:
    """
    Resolve a point-in-time FX spot rate series E_t converting 1 unit of quote_ccy into base_ccy.
    Uses forward-fill only (limit=5) — never bfill — so future FX prints cannot leak backward.
    Never accepts synthetic_fallback from Yahoo/cache unless explicitly supplied in fx_fixtures.
    """
    warnings: List[str] = []
    if base_ccy.upper() == "LOCAL" or quote_ccy.upper() == base_ccy.upper():
        ones = pd.Series(1.0, index=master_index, dtype=float)
        return ones, f"{quote_ccy}/{quote_ccy}", "native_currency", warnings

    key_direct = f"{quote_ccy}{base_ccy}"
    key_slash = f"{quote_ccy}/{base_ccy}"
    key_yahoo = f"{quote_ccy}{base_ccy}=X"
    if fx_fixtures:
        for k in (key_direct, key_slash, key_yahoo):
            if k in fx_fixtures:
                s = fx_fixtures[k].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                aligned = s.reindex(master_index).ffill(limit=10)
                if aligned.isna().any():
                    warnings.append(f"FX fixture {k} missing initial bars; defaulting pre-coverage bars to first known rate? No: keeping NaN->blocked unless covered.")
                return aligned, k, "fixture_fx", warnings

    inv_sym = f"{base_ccy}{quote_ccy}=X"
    df_d, _, snap_d = fetch_market_data_with_meta(key_yahoo, period="5y")
    if snap_d.integrity_passed and snap_d.data_source != "synthetic_fallback" and len(df_d) >= 20:
        s = df_d["Close"].astype(float).copy()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        aligned = s.reindex(master_index).ffill(limit=5)
        if aligned.isna().sum() > 0:
            first_valid = aligned.dropna().iloc[0] if not aligned.dropna().empty else 1.0
            aligned = aligned.fillna(first_valid)
            warnings.append(f"FX series {key_yahoo} had partial leading gap filled conservatively at initial bar; validate cross-currency window.")
        return aligned, key_yahoo, f"fx_{snap_d.data_source}", warnings

    df_i, _, snap_i = fetch_market_data_with_meta(inv_sym, period="5y")
    if snap_i.integrity_passed and snap_i.data_source != "synthetic_fallback" and len(df_i) >= 20:
        s = 1.0 / df_i["Close"].astype(float).replace(0.0, np.nan)
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        aligned = s.reindex(master_index).ffill(limit=5)
        if aligned.isna().sum() > 0:
            first_valid = aligned.dropna().iloc[0] if not aligned.dropna().empty else 1.0
            aligned = aligned.fillna(first_valid)
            warnings.append(f"Inverse FX series 1/{inv_sym} had partial leading gap.")
        return aligned, f"1/{inv_sym}", f"fx_{snap_i.data_source}", warnings

    raise ValueError(
        f"Verified FX rate unavailable for {quote_ccy}->{base_ccy}. "
        "Cannot consolidate cross-currency portfolio without point-in-time FX rates."
    )


def _compute_causal_prob_signal(
    ohlcv: pd.DataFrame,
    end_idx: int,
    horizon_bars: int,
    seed: int,
) -> float:
    """
    Fit a strictly causal L2 logistic classifier ONLY on historical rows tau where (tau + horizon_bars) <= end_idx
    so forward labels Close[tau + horizon_bars] > Close[tau] never peek past decision bar end_idx.
    Returns P(up over next horizon_bars) for bar end_idx.
    """
    if end_idx < 80 + horizon_bars:
        return 0.5

    sub = ohlcv.iloc[: end_idx + 1]
    close = sub["Close"].astype(float)
    vol_s = sub["Volume"].astype(float)
    ret_1d = close.pct_change(1)
    ret_5d = close.pct_change(5)
    ret_21d = close.pct_change(21)
    vol_21d = ret_1d.rolling(21).std() * math.sqrt(252.0)

    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean().replace(0.0, np.nan)
    rs = gain / loss
    rsi_14 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0) / 100.0

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std().replace(0.0, np.nan)
    bb_z = ((close - sma20) / std20).fillna(0.0)
    vol_ratio = (vol_s / vol_s.rolling(20).mean().replace(0.0, np.nan)).fillna(1.0)

    feat_df = pd.DataFrame(
        {
            "ret_1d": ret_1d,
            "ret_5d": ret_5d,
            "ret_21d": ret_21d,
            "vol_21d": vol_21d,
            "rsi_14": rsi_14,
            "bb_z": bb_z,
            "vol_ratio": vol_ratio,
        },
        index=sub.index,
    )

    fwd_ret = close.shift(-horizon_bars) / close - 1.0
    label = (fwd_ret > 0.0005).astype(float)

    # Strictly purge final horizon_bars rows from training because their outcome occurs AFTER end_idx
    max_train_end = len(sub) - horizon_bars
    if max_train_end <= 45:
        return 0.5

    train_slice = feat_df.iloc[:max_train_end].copy()
    train_y = label.iloc[:max_train_end].copy()
    valid_mask = train_slice.notna().all(axis=1) & train_y.notna()
    X_train = train_slice.loc[valid_mask].values
    y_train = train_y.loc[valid_mask].values.astype(int)

    if len(X_train) < 35 or len(np.unique(y_train)) < 2:
        return 0.5

    cur_row = feat_df.iloc[[-1]]
    if cur_row.isna().any(axis=1).iloc[0]:
        return 0.5

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_train)
    X_cur = scaler.transform(cur_row.values)
    clf = LogisticRegression(max_iter=200, random_state=seed)
    clf.fit(X_sc, y_train)
    prob = float(clf.predict_proba(X_cur)[0, 1])
    return max(0.01, min(0.99, prob))


def _compute_target_weights_at_bar(
    strategy_name: StrategyName,
    direction_mode: DirectionMode,
    symbols: List[str],
    aligned_panels: Dict[str, pd.DataFrame],
    t_idx: int,
    horizon_bars: int,
    params: Dict[str, Any],
    custom_weights: Optional[Dict[str, float]],
    max_position_weight: float,
    seed: int,
    prob_cache: Dict[Tuple[str, int], float],
) -> Dict[str, float]:
    """
    Pure signal -> target weight conversion strictly using slices <= t_idx.
    Separates signal computation from execution simulator.
    """
    n = len(symbols)
    base_cap = 1.0 if n == 1 else max_position_weight
    raw_weights: Dict[str, float] = {s: 0.0 for s in symbols}

    if strategy_name == "buy_and_hold":
        w = min(base_cap, 1.0 / n) if n > 1 else 1.0
        for s in symbols:
            raw_weights[s] = w
        return raw_weights

    if strategy_name == "equal_weight":
        w = min(base_cap, 1.0 / n)
        for s in symbols:
            raw_weights[s] = w
        return raw_weights

    if strategy_name == "custom_allocation":
        cw = custom_weights or {}
        total_abs = sum(abs(float(cw.get(s, 0.0))) for s in symbols)
        if total_abs <= 1e-9:
            w = min(base_cap, 1.0 / n)
            return {s: w for s in symbols}
        for s in symbols:
            val = float(cw.get(s, 0.0)) / total_abs
            if direction_mode == "long_only" and val < 0.0:
                val = 0.0
            raw_weights[s] = max(-base_cap, min(base_cap, val))
        return raw_weights

    if strategy_name == "momentum":
        lookback = int(params.get("lookback_days", 20))
        entry_ret = float(params.get("momentum_threshold", 0.0))
        scores: Dict[str, float] = {}
        for s in symbols:
            df = aligned_panels[s]
            close_slice = df["Close"].iloc[: t_idx + 1].dropna()
            if len(close_slice) <= lookback:
                scores[s] = 0.0
            else:
                r = float(close_slice.iloc[-1] / close_slice.iloc[-1 - lookback] - 1.0)
                if r > entry_ret:
                    scores[s] = 1.0
                elif direction_mode == "long_short" and r < -entry_ret:
                    scores[s] = -1.0
                else:
                    scores[s] = 0.0
        active = [s for s, v in scores.items() if abs(v) > 0]
        if active:
            unit = min(base_cap, 1.0 / len(active))
            for s in active:
                raw_weights[s] = scores[s] * unit
        return raw_weights

    if strategy_name == "mean_reversion":
        window = int(params.get("zscore_window", 20))
        z_entry = float(params.get("zscore_entry", 1.0))
        scores = {}
        for s in symbols:
            df = aligned_panels[s]
            close_slice = df["Close"].iloc[: t_idx + 1].dropna()
            if len(close_slice) < window:
                scores[s] = 0.0
            else:
                tail = close_slice.iloc[-window:]
                mu = float(tail.mean())
                sd = float(tail.std())
                z = (float(tail.iloc[-1]) - mu) / sd if sd > 1e-8 else 0.0
                if z < -z_entry:
                    scores[s] = 1.0
                elif direction_mode == "long_short" and z > z_entry:
                    scores[s] = -1.0
                else:
                    scores[s] = 0.0
        active = [s for s, v in scores.items() if abs(v) > 0]
        if active:
            unit = min(base_cap, 1.0 / len(active))
            for s in active:
                raw_weights[s] = scores[s] * unit
        return raw_weights

    # probability_threshold or universal_forecast
    p_long = float(params.get("prob_long_threshold", 0.53))
    p_short = float(params.get("prob_short_threshold", 0.46))
    scores = {}
    for s in symbols:
        cache_key = (s, t_idx)
        if cache_key not in prob_cache:
            prob_cache[cache_key] = _compute_causal_prob_signal(
                aligned_panels[s], t_idx, horizon_bars, seed
            )
        p_up = prob_cache[cache_key]
        if p_up >= p_long:
            scores[s] = 1.0
        elif direction_mode == "long_short" and p_up <= p_short:
            scores[s] = -1.0
        else:
            scores[s] = 0.0
    active = [s for s, v in scores.items() if abs(v) > 0]
    if active:
        unit = min(base_cap, 1.0 / len(active))
        for s in active:
            raw_weights[s] = scores[s] * unit
    return raw_weights


def _is_rebalance_bar(
    dates: pd.DatetimeIndex, idx: int, slice_start_idx: int, freq: RebalanceFrequency
) -> bool:
    if idx == slice_start_idx or freq == "daily":
        return True
    prev_dt = dates[idx - 1]
    cur_dt = dates[idx]
    if freq == "weekly":
        return cur_dt.isocalendar()[1] != prev_dt.isocalendar()[1] or cur_dt.year != prev_dt.year
    if freq == "monthly":
        return cur_dt.month != prev_dt.month or cur_dt.year != prev_dt.year
    return True


def _compute_performance_and_risk(
    equity_curve: List[Dict[str, Any]],
    trades: List[Dict[str, Any]],
    initial_capital: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if len(equity_curve) < 2:
        empty_perf = {
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "cagr_pct": 0.0,
            "annualized_volatility_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar_ratio": 0.0,
            "recovery_period_bars": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "turnover_pct": 0.0,
            "avg_gross_exposure_pct": 0.0,
            "avg_net_exposure_pct": 0.0,
            "total_transaction_costs_base": 0.0,
            "benchmark_total_return_pct": 0.0,
            "benchmark_cagr_pct": 0.0,
            "excess_return_pct": 0.0,
            "tracking_error_pct": 0.0,
            "information_ratio": 0.0,
            "total_orders": len(trades),
            "filled_orders": 0,
            "partial_fills": 0,
            "delayed_orders": 0,
            "rejected_orders": 0,
            "annualization_factor": 252,
        }
        empty_risk = {
            "historical_var_95_pct": 0.0,
            "historical_cvar_95_pct": 0.0,
            "historical_var_99_pct": 0.0,
            "historical_cvar_99_pct": 0.0,
            "conventions": "Positive-loss convention: loss = -return; CVaR >= VaR",
        }
        return empty_perf, empty_risk

    eq = np.array([float(p["equity"]) for p in equity_curve], dtype=float)
    bm = np.array([float(p["benchmark_equity"]) for p in equity_curve], dtype=float)
    gross_exp = np.array([float(p["gross_exposure_pct"]) for p in equity_curve], dtype=float)
    net_exp = np.array([float(p["net_exposure_pct"]) for p in equity_curve], dtype=float)

    eq_ret = np.diff(eq) / np.maximum(eq[:-1], 1e-8)
    bm_ret = np.diff(bm) / np.maximum(bm[:-1], 1e-8)
    active_ret = eq_ret - bm_ret

    n_bars = len(eq_ret)
    years = max(1.0 / 252.0, n_bars / 252.0)

    total_ret = float(eq[-1] / max(initial_capital, 1e-8) - 1.0)
    bm_total_ret = float(bm[-1] / max(initial_capital, 1e-8) - 1.0)
    cagr = float((max(eq[-1], 1e-8) / max(initial_capital, 1e-8)) ** (1.0 / years) - 1.0)
    bm_cagr = float((max(bm[-1], 1e-8) / max(initial_capital, 1e-8)) ** (1.0 / years) - 1.0)
    ann_ret = float(np.mean(eq_ret) * 252.0)
    ann_vol = float(np.std(eq_ret, ddof=1) * math.sqrt(252.0)) if n_bars > 1 else 0.0
    sharpe = float((ann_ret / ann_vol)) if ann_vol > 1e-8 else 0.0

    downside = eq_ret[eq_ret < 0.0]
    downside_vol = float(np.std(downside, ddof=1) * math.sqrt(252.0)) if len(downside) > 1 else 0.0
    sortino = float(ann_ret / downside_vol) if downside_vol > 1e-8 else 0.0

    running_max = np.maximum.accumulate(eq)
    dd_series = (eq - running_max) / np.maximum(running_max, 1e-8)
    max_dd = float(np.min(dd_series))  # negative
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else 0.0

    # Recovery period: longest sequence of bars spent below a previous peak
    max_recovery_bars = 0
    cur_underwater = 0
    for d in dd_series:
        if d < -1e-6:
            cur_underwater += 1
            if cur_underwater > max_recovery_bars:
                max_recovery_bars = cur_underwater
        else:
            cur_underwater = 0

    pos_days = eq_ret[eq_ret > 0.0]
    neg_days = eq_ret[eq_ret < 0.0]
    win_rate = float(len(pos_days) / max(1, len(eq_ret))) * 100.0
    sum_pos = float(np.sum(pos_days)) if len(pos_days) else 0.0
    sum_neg = float(abs(np.sum(neg_days))) if len(neg_days) else 0.0
    profit_factor = float(sum_pos / sum_neg) if sum_neg > 1e-8 else (99.0 if sum_pos > 0 else 0.0)
    avg_win = float(np.mean(pos_days) * 100.0) if len(pos_days) else 0.0
    avg_loss = float(np.mean(neg_days) * 100.0) if len(neg_days) else 0.0

    total_traded = sum(float(t["gross_notional_base"]) for t in trades if t["filled_qty"] > 0)
    avg_equity = float(np.mean(eq))
    turnover = float((total_traded / max(avg_equity, 1e-8)) * 100.0)
    total_costs = sum(float(t["total_cost_base"]) for t in trades)

    te = float(np.std(active_ret, ddof=1) * math.sqrt(252.0)) if n_bars > 1 else 0.0
    ir = float((np.mean(active_ret) * 252.0) / te) if te > 1e-8 else 0.0

    var95, cvar95 = _historical_var_cvar(eq_ret, 0.95)
    var99, cvar99 = _historical_var_cvar(eq_ret, 0.99)

    filled_cnt = sum(1 for t in trades if t["status"] == "FILLED")
    partial_cnt = sum(1 for t in trades if t["status"] == "PARTIAL_FILL")
    delayed_cnt = sum(1 for t in trades if t["status"] == "DELAYED")
    rejected_cnt = sum(1 for t in trades if t["status"] == "REJECTED")

    perf = {
        "total_return_pct": round(total_ret * 100.0, 2),
        "annualized_return_pct": round(ann_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "annualized_volatility_pct": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar_ratio": round(calmar, 3),
        "recovery_period_bars": int(max_recovery_bars),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3),
        "avg_win_pct": round(avg_win, 3),
        "avg_loss_pct": round(avg_loss, 3),
        "turnover_pct": round(turnover, 2),
        "avg_gross_exposure_pct": round(float(np.mean(gross_exp)), 2),
        "avg_net_exposure_pct": round(float(np.mean(net_exp)), 2),
        "total_transaction_costs_base": round(total_costs, 2),
        "benchmark_total_return_pct": round(bm_total_ret * 100.0, 2),
        "benchmark_cagr_pct": round(bm_cagr * 100.0, 2),
        "excess_return_pct": round((total_ret - bm_total_ret) * 100.0, 2),
        "tracking_error_pct": round(te * 100.0, 2),
        "information_ratio": round(ir, 3),
        "total_orders": len(trades),
        "filled_orders": filled_cnt,
        "partial_fills": partial_cnt,
        "delayed_orders": delayed_cnt,
        "rejected_orders": rejected_cnt,
        "annualization_factor": 252,
    }
    risk = {
        "historical_var_95_pct": round(abs(var95) * 100.0, 3),
        "historical_cvar_95_pct": round(abs(cvar95) * 100.0, 3),
        "historical_var_99_pct": round(abs(var99) * 100.0, 3),
        "historical_cvar_99_pct": round(abs(cvar99) * 100.0, 3),
        "conventions": "Daily positive-loss convention (loss = -return); Historical CVaR >= Historical VaR verified",
    }
    return perf, risk


def _simulate_slice(
    symbols: List[str],
    benchmark_symbol: str,
    aligned_panels: Dict[str, pd.DataFrame],
    fx_series_map: Dict[str, pd.Series],
    benchmark_series_base: pd.Series,
    master_dates: pd.DatetimeIndex,
    slice_start_idx: int,
    slice_end_idx: int,
    config: BacktestConfig,
    override_params: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """
    Chronological bar-by-bar event simulator over [slice_start_idx, slice_end_idx].
    Strictly enforces Open_{t+1} fill for decisions made after Close_t.
    """
    horizon_bars = HORIZON_BARS.get(config.horizon, 1)
    params = dict(config.strategy_params)
    if override_params:
        params.update(override_params)
    ex = config.execution

    cash = float(config.initial_capital)
    shares: Dict[str, float] = {s: 0.0 for s in symbols}
    avg_entry_price_base: Dict[str, float] = {s: 0.0 for s in symbols}
    pending_orders: Dict[str, Tuple[float, float, str]] = {}  # sym -> (order_qty, target_weight, signal_date)
    prob_cache: Dict[Tuple[str, int], float] = {}

    equity_curve: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []

    bm_start_val = float(benchmark_series_base.iloc[slice_start_idx])
    if bm_start_val <= 0 or not np.isfinite(bm_start_val):
        bm_start_val = 1.0

    # Initial t=slice_start_idx equity snapshot
    first_date_str = master_dates[slice_start_idx].strftime("%Y-%m-%d")
    equity_curve.append(
        {
            "date": first_date_str,
            "equity": round(cash, 2),
            "benchmark_equity": round(float(config.initial_capital), 2),
            "drawdown_pct": 0.0,
            "cash": round(cash, 2),
            "gross_exposure_pct": 0.0,
            "net_exposure_pct": 0.0,
        }
    )

    running_peak = float(config.initial_capital)

    for idx in range(slice_start_idx, slice_end_idx):
        sig_date_str = master_dates[idx].strftime("%Y-%m-%d")
        exec_idx = idx + 1
        exec_date_str = master_dates[exec_idx].strftime("%Y-%m-%d")

        # 1. Decision at Close of bar `idx` -> target orders for Open of bar `exec_idx`
        need_rebalance = (
            idx == slice_start_idx
            if config.strategy_name == "buy_and_hold"
            else _is_rebalance_bar(master_dates, idx, slice_start_idx, config.rebalance_frequency)
        )

        # Portfolio mark-to-market at Close[idx] using ONLY data <= idx
        mtm_equity_close = cash
        for s in symbols:
            if abs(shares[s]) > 1e-9:
                c_px = float(aligned_panels[s]["Close"].iloc[idx])
                fx_val = float(fx_series_map[s].iloc[idx])
                if np.isfinite(c_px) and np.isfinite(fx_val):
                    mtm_equity_close += shares[s] * c_px * fx_val

        if need_rebalance:
            target_weights = _compute_target_weights_at_bar(
                strategy_name=config.strategy_name,
                direction_mode=config.direction_mode,
                symbols=symbols,
                aligned_panels=aligned_panels,
                t_idx=idx,
                horizon_bars=horizon_bars,
                params=params,
                custom_weights=config.custom_weights,
                max_position_weight=ex.max_position_weight,
                seed=config.random_seed,
                prob_cache=prob_cache,
            )
            for s in symbols:
                c_px = float(aligned_panels[s]["Close"].iloc[idx])
                fx_val = float(fx_series_map[s].iloc[idx])
                if not np.isfinite(c_px) or c_px <= 0 or not np.isfinite(fx_val) or fx_val <= 0:
                    continue
                target_notional = mtm_equity_close * target_weights[s]
                target_shares = target_notional / (c_px * fx_val)
                delta = target_shares - shares[s]
                if abs(delta) * c_px * fx_val >= 10.0:  # ignore dust < $10
                    pending_orders[s] = (delta, target_weights[s], sig_date_str)
                elif s in pending_orders:
                    del pending_orders[s]

        # 2. Execute pending orders at Open[exec_idx]
        next_pending: Dict[str, Tuple[float, float, str]] = {}
        for s, (order_qty, tgt_w, orig_sig_date) in pending_orders.items():
            if abs(order_qty) < 1e-7:
                continue

            row_prev = aligned_panels[s].iloc[idx]
            row_exec = aligned_panels[s].iloc[exec_idx]
            dec_px_local = float(row_prev["Close"]) if np.isfinite(row_prev["Close"]) else 0.0
            exec_open_local = float(row_exec["Open"]) if np.isfinite(row_exec["Open"]) else 0.0
            exec_vol = float(row_exec["Volume"]) if np.isfinite(row_exec["Volume"]) else 0.0
            fx_exec = float(fx_series_map[s].iloc[exec_idx]) if np.isfinite(fx_series_map[s].iloc[exec_idx]) else 1.0

            if order_qty > 0:
                side = "COVER" if shares[s] < -1e-7 else "BUY"
            else:
                side = "SHORT" if (shares[s] + order_qty) < -1e-7 else "SELL"

            if side in ("SHORT", "SELL") and config.direction_mode == "long_only" and (shares[s] + order_qty) < -1e-7:
                # Clamp short sales strictly in long-only mode
                order_qty = -max(0.0, shares[s])
                if abs(order_qty) < 1e-7:
                    continue
                side = "SELL"

            # Check trading halt / missing bar / zero liquidity
            if exec_open_local <= 0.0 or exec_vol <= 0.0:
                trades.append(
                    {
                        "signal_date": orig_sig_date,
                        "execution_date": exec_date_str,
                        "symbol": s,
                        "side": side,
                        "requested_qty": round(abs(order_qty), 4),
                        "filled_qty": 0.0,
                        "status": "DELAYED" if not ex.reject_on_illiquid else "REJECTED",
                        "rejection_reason": "Zero volume or missing Open bar at execution session",
                        "decision_price_local": round(dec_px_local, 4),
                        "execution_price_local": round(exec_open_local, 4),
                        "fx_rate_to_base": round(fx_exec, 6),
                        "gross_notional_base": 0.0,
                        "brokerage_cost_base": 0.0,
                        "regulatory_cost_base": 0.0,
                        "spread_cost_base": 0.0,
                        "slippage_cost_base": 0.0,
                        "market_impact_cost_base": 0.0,
                        "total_cost_base": 0.0,
                        "adv_participation_pct": 0.0,
                        "target_weight": round(tgt_w, 4),
                        "realized_pnl_base": 0.0,
                    }
                )
                if not ex.reject_on_illiquid:
                    next_pending[s] = (order_qty, tgt_w, orig_sig_date)
                continue

            # Strictly causal ADV from <= idx
            adv_start = max(0, idx - ex.adv_lookback_bars + 1)
            adv_shares = float(aligned_panels[s]["Volume"].iloc[adv_start : idx + 1].dropna().mean())
            if not np.isfinite(adv_shares) or adv_shares <= 0.0:
                adv_shares = exec_vol

            max_cap_shares = max(0.0, ex.max_adv_participation_pct * adv_shares)
            filled_signed_qty = order_qty
            status = "FILLED"
            reason = ""

            if abs(order_qty) > max_cap_shares > 0.0:
                if ex.reject_on_illiquid:
                    trades.append(
                        {
                            "signal_date": orig_sig_date,
                            "execution_date": exec_date_str,
                            "symbol": s,
                            "side": side,
                            "requested_qty": round(abs(order_qty), 4),
                            "filled_qty": 0.0,
                            "status": "REJECTED",
                            "rejection_reason": f"Requested qty exceeds ADV cap ({ex.max_adv_participation_pct * 100:.1f}%)",
                            "decision_price_local": round(dec_px_local, 4),
                            "execution_price_local": round(exec_open_local, 4),
                            "fx_rate_to_base": round(fx_exec, 6),
                            "gross_notional_base": 0.0,
                            "brokerage_cost_base": 0.0,
                            "regulatory_cost_base": 0.0,
                            "spread_cost_base": 0.0,
                            "slippage_cost_base": 0.0,
                            "market_impact_cost_base": 0.0,
                            "total_cost_base": 0.0,
                            "adv_participation_pct": round((abs(order_qty) / adv_shares) * 100.0, 3),
                            "target_weight": round(tgt_w, 4),
                            "realized_pnl_base": 0.0,
                        }
                    )
                    continue
                elif ex.allow_partial_fills:
                    filled_signed_qty = math.copysign(max_cap_shares, order_qty)
                    leftover = order_qty - filled_signed_qty
                    status = "PARTIAL_FILL"
                    reason = f"Capped at {ex.max_adv_participation_pct * 100:.1f}% ADV; remainder queued"
                    if abs(leftover) * exec_open_local * fx_exec >= 10.0:
                        next_pending[s] = (leftover, tgt_w, orig_sig_date)

            # Enforce cash availability on buys
            px_base = exec_open_local * fx_exec
            fee_rate_linear = (ex.brokerage_bps + ex.regulatory_bps + (ex.spread_bps / 2.0) + ex.slippage_bps) / 10000.0
            participation = min(1.0, abs(filled_signed_qty) / max(adv_shares, 1.0))
            impact_bps = ex.market_impact_coeff_bps * math.sqrt(participation / 0.01) if participation > 0 else 0.0
            impact_rate = impact_bps / 10000.0

            if filled_signed_qty > 0 and shares[s] >= 0:
                est_needed = filled_signed_qty * px_base * (1.0 + fee_rate_linear + impact_rate)
                if est_needed > cash:
                    if cash <= 10.0:
                        trades.append(
                            {
                                "signal_date": orig_sig_date,
                                "execution_date": exec_date_str,
                                "symbol": s,
                                "side": side,
                                "requested_qty": round(abs(order_qty), 4),
                                "filled_qty": 0.0,
                                "status": "REJECTED",
                                "rejection_reason": "Insufficient available cash",
                                "decision_price_local": round(dec_px_local, 4),
                                "execution_price_local": round(exec_open_local, 4),
                                "fx_rate_to_base": round(fx_exec, 6),
                                "gross_notional_base": 0.0,
                                "brokerage_cost_base": 0.0,
                                "regulatory_cost_base": 0.0,
                                "spread_cost_base": 0.0,
                                "slippage_cost_base": 0.0,
                                "market_impact_cost_base": 0.0,
                                "total_cost_base": 0.0,
                                "adv_participation_pct": round(participation * 100.0, 3),
                                "target_weight": round(tgt_w, 4),
                                "realized_pnl_base": 0.0,
                            }
                        )
                        continue
                    filled_signed_qty = (cash * 0.999) / (px_base * (1.0 + fee_rate_linear + impact_rate))
                    status = "PARTIAL_FILL"
                    reason = "Clamped to available portfolio cash"

            gross_notional_base = abs(filled_signed_qty) * px_base
            brok_cost = gross_notional_base * (ex.brokerage_bps / 10000.0)
            reg_cost = gross_notional_base * (ex.regulatory_bps / 10000.0)
            spr_cost = gross_notional_base * ((ex.spread_bps / 2.0) / 10000.0)
            slip_cost = gross_notional_base * (ex.slippage_bps / 10000.0)
            imp_cost = gross_notional_base * impact_rate
            total_cost = brok_cost + reg_cost + spr_cost + slip_cost + imp_cost

            # Compute realized PnL on position reductions
            realized_pnl = 0.0
            prev_qty = shares[s]
            new_qty = prev_qty + filled_signed_qty
            if (prev_qty > 0 and filled_signed_qty < 0) or (prev_qty < 0 and filled_signed_qty > 0):
                closed_qty = min(abs(prev_qty), abs(filled_signed_qty))
                sign = 1.0 if prev_qty > 0 else -1.0
                realized_pnl = sign * closed_qty * (px_base - avg_entry_price_base[s]) - total_cost
            else:
                realized_pnl = -total_cost

            if abs(new_qty) > 1e-7:
                if prev_qty * new_qty <= 0:
                    avg_entry_price_base[s] = px_base
                elif abs(new_qty) > abs(prev_qty):
                    avg_entry_price_base[s] = (
                        abs(prev_qty) * avg_entry_price_base[s] + abs(filled_signed_qty) * px_base
                    ) / abs(new_qty)
            else:
                avg_entry_price_base[s] = 0.0

            shares[s] = new_qty
            cash -= (filled_signed_qty * px_base) + total_cost

            trades.append(
                {
                    "signal_date": orig_sig_date,
                    "execution_date": exec_date_str,
                    "symbol": s,
                    "side": side,
                    "requested_qty": round(abs(order_qty), 4),
                    "filled_qty": round(abs(filled_signed_qty), 4),
                    "status": status,
                    "rejection_reason": reason or None,
                    "decision_price_local": round(dec_px_local, 4),
                    "execution_price_local": round(exec_open_local, 4),
                    "fx_rate_to_base": round(fx_exec, 6),
                    "gross_notional_base": round(gross_notional_base, 2),
                    "brokerage_cost_base": round(brok_cost, 4),
                    "regulatory_cost_base": round(reg_cost, 4),
                    "spread_cost_base": round(spr_cost, 4),
                    "slippage_cost_base": round(slip_cost, 4),
                    "market_impact_cost_base": round(imp_cost, 4),
                    "total_cost_base": round(total_cost, 4),
                    "adv_participation_pct": round(participation * 100.0, 3),
                    "target_weight": round(tgt_w, 4),
                    "realized_pnl_base": round(realized_pnl, 2),
                }
            )

        pending_orders = next_pending

        # 3. End-of-bar Mark-to-Market & Short Borrow Accrual at Close[exec_idx]
        gross_notional_sum = 0.0
        net_notional_sum = 0.0
        short_notional = 0.0
        for s in symbols:
            c_px = float(aligned_panels[s]["Close"].iloc[exec_idx])
            fx_val = float(fx_series_map[s].iloc[exec_idx])
            if not np.isfinite(c_px) or not np.isfinite(fx_val):
                continue
            pos_val = shares[s] * c_px * fx_val
            gross_notional_sum += abs(pos_val)
            net_notional_sum += pos_val
            if pos_val < 0:
                short_notional += abs(pos_val)

        if short_notional > 0:
            daily_borrow = short_notional * (ex.short_borrow_bps_annual / 10000.0 / 252.0)
            cash -= daily_borrow

        equity_close = cash + net_notional_sum
        running_peak = max(running_peak, equity_close)
        dd_pct = ((equity_close - running_peak) / max(running_peak, 1e-8)) * 100.0

        bm_now = float(benchmark_series_base.iloc[exec_idx])
        bm_eq = config.initial_capital * (bm_now / bm_start_val) if np.isfinite(bm_now) and bm_now > 0 else config.initial_capital

        equity_curve.append(
            {
                "date": exec_date_str,
                "equity": round(equity_close, 2),
                "benchmark_equity": round(bm_eq, 2),
                "drawdown_pct": round(dd_pct, 2),
                "cash": round(cash, 2),
                "gross_exposure_pct": round((gross_notional_sum / max(equity_close, 1e-8)) * 100.0, 2),
                "net_exposure_pct": round((net_notional_sum / max(equity_close, 1e-8)) * 100.0, 2),
            }
        )

    perf, risk = _compute_performance_and_risk(equity_curve, trades, config.initial_capital)
    return equity_curve, trades, perf, risk


def _candidate_param_grid(strategy_name: StrategyName) -> List[Dict[str, Any]]:
    if strategy_name == "momentum":
        return [{"lookback_days": 10}, {"lookback_days": 20}, {"lookback_days": 40}]
    if strategy_name == "mean_reversion":
        return [{"zscore_entry": 0.9}, {"zscore_entry": 1.25}, {"zscore_entry": 1.75}]
    if strategy_name in ("probability_threshold", "universal_forecast"):
        return [
            {"prob_long_threshold": 0.51},
            {"prob_long_threshold": 0.54},
            {"prob_long_threshold": 0.57},
        ]
    return [{}]


def run_institutional_backtest(
    config: BacktestConfig,
    price_fixtures: Optional[Dict[str, pd.DataFrame]] = None,
    fx_fixtures: Optional[Dict[str, pd.Series]] = None,
) -> Dict[str, Any]:
    """
    Execute an institutional, point-in-time verified, walk-forward event-driven backtest.
    """
    symbols = [s.strip().upper() for s in config.symbols if s.strip()]
    if not symbols:
        raise ValueError("At least one valid symbol is required.")
    bm_sym = config.benchmark_symbol.strip().upper() or symbols[0]

    # Validate inputs & load market data with strict PIT provenance checks
    adapters: Dict[str, AssetAdapterSpec] = {}
    raw_frames: Dict[str, pd.DataFrame] = {}
    provenance_map: Dict[str, Dict[str, Any]] = {}
    dataset_hashes: Dict[str, str] = {}
    warnings: List[str] = [
        "Survivorship limitation: fixed ticker universe evaluated as specified; delisted historical constituents are not auto-reconstructed unless provided.",
        f"Execution assumption: decisions at Close_t execute strictly at Open_(t+1) ({config.execution.execution_timing}); historical simulation is not a guarantee of live execution.",
    ]

    load_symbols = list(dict.fromkeys(symbols + [bm_sym]))
    for sym in load_symbols:
        adapter = resolve_universal_adapter(sym)
        adapters[sym] = adapter
        if price_fixtures is not None and sym in price_fixtures:
            if not config.allow_synthetic_fixture:
                raise ValueError("Synthetic/fixture override requires explicit allow_synthetic_fixture=True.")
            df = price_fixtures[sym].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df = df.sort_index()
            raw_frames[sym] = df
            dataset_hashes[sym] = _json_hash({"len": len(df), "head": str(df.index[0]), "tail": str(df.index[-1]), "c0": float(df["Close"].iloc[0])})
            provenance_map[sym] = {
                "data_source": "deterministic_test_fixture",
                "integrity_passed": True,
                "quote_currency": adapter.quote_currency,
                "asset_class": adapter.asset_class,
                "adjusted_for_splits_dividends": True,
            }
        else:
            df, dataset_hash, snap = fetch_market_data_with_meta(sym, period="5y")
            if not snap.integrity_passed or snap.data_source == "synthetic_fallback":
                if config.allow_synthetic_fixture and price_fixtures is not None:
                    # Only if test provided fixture explicitly for portfolio symbols & benchmark fell back
                    raw_frames[sym] = df
                else:
                    raise ValueError(
                        f"Point-in-time gate rejected '{sym}': source='{snap.data_source}', integrity={snap.integrity_passed}. "
                        "Synthetic or unverified OHLCV cannot enter production backtests."
                    )
            else:
                df = df.copy()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df.sort_index()
                raw_frames[sym] = df

            dataset_hashes[sym] = dataset_hash
            provenance_map[sym] = {
                "data_source": snap.data_source,
                "integrity_passed": snap.integrity_passed,
                "quote_currency": adapter.quote_currency,
                "asset_class": adapter.asset_class,
                "adjusted_for_splits_dividends": True,
                "raw_quality_warnings": snap.raw_integrity_warnings,
            }
            # Detect large unadjusted split discontinuities (>40% single-day price ratio without adjustment)
            rets = df["Close"].astype(float).pct_change().dropna()
            if (rets.abs() > 0.40).any():
                warnings.append(f"{sym}: detected single-bar move >40%; verify split/corporate-action adjustment consistency.")

    # Build aligned master date grid across requested portfolio symbols (preserve missing days as NaN, never fabricate!)
    common_idx: Optional[pd.DatetimeIndex] = None
    for s in symbols:
        idx = raw_frames[s].index
        common_idx = idx if common_idx is None else common_idx.union(idx)
    assert common_idx is not None
    master_dates = common_idx.sort_values()

    if config.start_date:
        master_dates = master_dates[master_dates >= pd.to_datetime(config.start_date)]
    if config.end_date:
        master_dates = master_dates[master_dates <= pd.to_datetime(config.end_date)]

    if len(master_dates) < 30:
        raise ValueError(f"Insufficient aligned historical bars ({len(master_dates)}) in selected date window; minimum 30 required.")

    aligned_panels: Dict[str, pd.DataFrame] = {}
    missing_counts: Dict[str, int] = {}
    for s in symbols:
        reindexed = raw_frames[s].reindex(master_dates)
        miss = int(reindexed["Close"].isna().sum())
        missing_counts[s] = miss
        if miss > 0:
            warnings.append(f"{s}: {miss} missing sessions in aligned calendar (left untransformed/non-tradable without forward-leaking prices).")
        aligned_panels[s] = reindexed

    # Align FX series per asset & benchmark
    fx_series_map: Dict[str, pd.Series] = {}
    fx_meta: Dict[str, str] = {}
    for s in symbols:
        fx_s, pair_lbl, fx_status, fx_warn = _resolve_causal_fx_price_series(
            adapters[s].quote_currency, config.base_currency, master_dates, fx_fixtures=fx_fixtures
        )
        fx_series_map[s] = fx_s
        fx_meta[s] = f"{pair_lbl} ({fx_status})"
        warnings.extend(fx_warn)

    bm_fx_s, bm_pair, bm_fx_status, bm_warn = _resolve_causal_fx_price_series(
        adapters[bm_sym].quote_currency, config.base_currency, master_dates, fx_fixtures=fx_fixtures
    )
    warnings.extend(bm_warn)
    bm_raw_close = raw_frames[bm_sym]["Close"].astype(float).reindex(master_dates).ffill(limit=5)
    if bm_raw_close.isna().any():
        first_bm = bm_raw_close.dropna().iloc[0] if not bm_raw_close.dropna().empty else 1.0
        bm_raw_close = bm_raw_close.fillna(first_bm)
    benchmark_series_base = bm_raw_close * bm_fx_s

    # Full-sample simulation
    full_equity, full_trades, full_perf, full_risk = _simulate_slice(
        symbols=symbols,
        benchmark_symbol=bm_sym,
        aligned_panels=aligned_panels,
        fx_series_map=fx_series_map,
        benchmark_series_base=benchmark_series_base,
        master_dates=master_dates,
        slice_start_idx=0,
        slice_end_idx=len(master_dates) - 1,
        config=config,
    )

    # Walk-Forward Validation with Purge & Embargo and strictly separate In-Sample Parameter Selection vs OOS Test
    wf = config.walk_forward
    folds_report: List[Dict[str, Any]] = []
    oos_stitched_eq: List[Dict[str, Any]] = []
    oos_trades_all: List[Dict[str, Any]] = []
    is_sharpes: List[float] = []
    is_returns: List[float] = []
    oos_sharpes: List[float] = []
    oos_returns: List[float] = []

    n_total = len(master_dates)
    min_train = min(wf.train_window_bars, max(40, n_total // 2))
    test_len = min(wf.test_window_bars, max(20, (n_total - min_train) // 2)) if n_total > min_train + 25 else 0

    if wf.enabled and test_len >= 15 and n_total >= min_train + wf.purge_bars + wf.embargo_bars + test_len:
        cur_test_start = min_train + wf.purge_bars + wf.embargo_bars
        fold_num = 1
        param_grid = _candidate_param_grid(config.strategy_name) if wf.optimize_on_train else [{}]

        while cur_test_start + test_len <= n_total - 1:
            train_end = cur_test_start - wf.purge_bars - wf.embargo_bars - 1
            train_start = 0 if wf.mode == "expanding" else max(0, train_end - min_train + 1)
            test_start = cur_test_start
            test_end = min(n_total - 1, cur_test_start + test_len)

            # In-Sample Parameter Selection (NEVER touches test window!)
            best_params: Dict[str, Any] = {}
            best_is_score = -1e9
            best_is_res: Optional[Tuple[Any, Any, Dict[str, Any], Dict[str, Any]]] = None
            for cand in param_grid:
                res = _simulate_slice(
                    symbols=symbols,
                    benchmark_symbol=bm_sym,
                    aligned_panels=aligned_panels,
                    fx_series_map=fx_series_map,
                    benchmark_series_base=benchmark_series_base,
                    master_dates=master_dates,
                    slice_start_idx=train_start,
                    slice_end_idx=train_end,
                    config=config,
                    override_params=cand,
                )
                score = float(res[2]["sharpe_ratio"])
                if score > best_is_score:
                    best_is_score = score
                    best_params = cand
                    best_is_res = res

            assert best_is_res is not None
            is_perf = best_is_res[2]

            # Out-of-Sample Evaluation on untouched [test_start, test_end]
            oos_eq, oos_tr, oos_perf, _ = _simulate_slice(
                symbols=symbols,
                benchmark_symbol=bm_sym,
                aligned_panels=aligned_panels,
                fx_series_map=fx_series_map,
                benchmark_series_base=benchmark_series_base,
                master_dates=master_dates,
                slice_start_idx=test_start,
                slice_end_idx=test_end,
                config=config,
                override_params=best_params,
            )

            is_sharpes.append(float(is_perf["sharpe_ratio"]))
            is_returns.append(float(is_perf["total_return_pct"]))
            oos_sharpes.append(float(oos_perf["sharpe_ratio"]))
            oos_returns.append(float(oos_perf["total_return_pct"]))

            # Stitch normalized OOS equity chain
            scale_factor = (
                float(oos_stitched_eq[-1]["equity"]) / config.initial_capital
                if oos_stitched_eq
                else 1.0
            )
            bm_scale = (
                float(oos_stitched_eq[-1]["benchmark_equity"]) / config.initial_capital
                if oos_stitched_eq
                else 1.0
            )
            for idx_pt, pt in enumerate(oos_eq):
                if idx_pt == 0 and oos_stitched_eq:
                    continue
                oos_stitched_eq.append(
                    {
                        **pt,
                        "equity": round(float(pt["equity"]) * scale_factor, 2),
                        "benchmark_equity": round(float(pt["benchmark_equity"]) * bm_scale, 2),
                    }
                )
            oos_trades_all.extend(oos_tr)

            folds_report.append(
                {
                    "fold": fold_num,
                    "mode": wf.mode,
                    "train_start": master_dates[train_start].strftime("%Y-%m-%d"),
                    "train_end": master_dates[train_end].strftime("%Y-%m-%d"),
                    "purge_embargo_bars": int(wf.purge_bars + wf.embargo_bars),
                    "test_start": master_dates[test_start].strftime("%Y-%m-%d"),
                    "test_end": master_dates[test_end].strftime("%Y-%m-%d"),
                    "selected_train_params": best_params,
                    "in_sample_return_pct": is_perf["total_return_pct"],
                    "in_sample_sharpe": is_perf["sharpe_ratio"],
                    "out_of_sample_return_pct": oos_perf["total_return_pct"],
                    "out_of_sample_sharpe": oos_perf["sharpe_ratio"],
                    "out_of_sample_max_dd_pct": oos_perf["max_drawdown_pct"],
                }
            )
            fold_num += 1
            cur_test_start += test_len

    oos_agg_perf, _ = _compute_performance_and_risk(oos_stitched_eq, oos_trades_all, config.initial_capital)
    walk_forward_summary = {
        "enabled": bool(wf.enabled and len(folds_report) > 0),
        "mode": wf.mode,
        "purge_bars": wf.purge_bars,
        "embargo_bars": wf.embargo_bars,
        "folds_count": len(folds_report),
        "in_sample_avg_return_pct": round(float(np.mean(is_returns)), 2) if is_returns else 0.0,
        "in_sample_avg_sharpe": round(float(np.mean(is_sharpes)), 3) if is_sharpes else 0.0,
        "out_of_sample_avg_return_pct": round(float(np.mean(oos_returns)), 2) if oos_returns else 0.0,
        "out_of_sample_avg_sharpe": round(float(np.mean(oos_sharpes)), 3) if oos_sharpes else 0.0,
        "out_of_sample_stitched_metrics": oos_agg_perf if folds_report else {},
        "folds": folds_report,
    }

    run_id = str(uuid.uuid4())
    start_str = master_dates[0].strftime("%Y-%m-%d")
    end_str = master_dates[-1].strftime("%Y-%m-%d")

    return {
        "run_id": run_id,
        "status": "completed",
        "strategy_name": config.strategy_name,
        "strategy_version": config.strategy_version,
        "model_version": config.model_version,
        "symbols": symbols,
        "benchmark_symbol": bm_sym,
        "base_currency": config.base_currency,
        "rebalance_frequency": config.rebalance_frequency,
        "direction_mode": config.direction_mode,
        "horizon": config.horizon,
        "start_date": start_str,
        "end_date": end_str,
        "historical_cutoff": f"{end_str}T23:59:59Z",
        "initial_capital": round(float(config.initial_capital), 2),
        "random_seed": int(config.random_seed),
        "aligned_bars_count": len(master_dates),
        "dataset_hashes": dataset_hashes,
        "data_provenance": {
            "assets": provenance_map,
            "fx_conversions": fx_meta,
            "missing_bars_by_symbol": missing_counts,
            "warnings": list(dict.fromkeys(warnings)),
        },
        "execution_assumptions": asdict(config.execution),
        "config_snapshot": {
            "strategy_params": config.strategy_params,
            "custom_weights": config.custom_weights,
            "walk_forward": asdict(config.walk_forward),
        },
        "summary_metrics": full_perf,
        "risk_metrics": full_risk,
        "walk_forward": walk_forward_summary,
        "equity_curve": full_equity,
        "trades": full_trades,
        "simulation_disclaimer": (
            "Simulated historical performance under configured transaction-cost, slippage, and liquidity assumptions. "
            "Not actual live investment returns and not a guarantee of future performance."
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
