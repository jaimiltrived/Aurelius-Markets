from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


FEATURE_LABELS: Dict[str, str] = {
    "ret_1d": "1-Day Log Return",
    "ret_5d": "5-Day Momentum",
    "ret_10d": "10-Day Momentum",
    "ret_21d": "21-Day Monthly Trend",
    "vol_5d": "5-Day Realized Volatility",
    "vol_21d": "21-Day Realized Volatility",
    "vol_ratio": "Volatility Ratio (5d / 21d)",
    "parkinson_vol_10d": "10-Day Parkinson Range Vol",
    "rsi_14": "14-Day RSI",
    "macd_hist": "MACD Histogram (Normalized)",
    "bb_zscore_20": "Bollinger Band Z-Score (20d)",
    "dist_sma_20": "Distance from 20-Day SMA",
    "dist_sma_50": "Distance from 50-Day SMA",
    "volume_zscore_20": "Volume Z-Score (20d)",
    "intraday_range_pct": "Intraday High-Low Range %",
    "overnight_gap_pct": "Overnight Gap %",
    "clv_close_loc": "Close Location Value (Accumulation)",
    "obv_slope_10d": "10-Day OBV Flow Slope",
    "rel_ret_5d_vs_spy": "5-Day Relative Alpha vs SPY",
    "rel_ret_21d_vs_spy": "21-Day Relative Alpha vs SPY",
    "vix_level": "VIX Volatility Index",
    "vix_change_5d": "VIX 5-Day Change",
    "tnx_change_5d": "10Y Treasury Yield 5D Shift",
    "credit_ratio_5d": "Credit Risk Appetite (HYG/IEF 5D)",
}

FEATURE_COLUMNS: List[str] = list(FEATURE_LABELS.keys())

FEATURE_METADATA: Dict[str, Dict[str, Any]] = {
    col: {
        "label": FEATURE_LABELS[col],
        "source": "cross_asset_us_session_lagged"
        if col in {"rel_ret_5d_vs_spy", "rel_ret_21d_vs_spy", "vix_level", "vix_change_5d", "tnx_change_5d", "credit_ratio_5d"}
        else "adjusted_ohlcv",
        "availability": "after_market_close",
        "uses_future_data": False,
    }
    for col in FEATURE_COLUMNS
}


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _align_causal_cross_asset(
    series: pd.Series,
    target_index: pd.Index,
    target_exchange: str,
    ffill_limit: int = 5,
) -> pd.Series:
    """
    Point-in-time availability-aware join for US macro/cross-asset benchmarks.
    - Never uses .bfill() (zero future leakage).
    - If target_exchange != 'US' (e.g. INDIA/ASIA/EUROPE closing before NYSE closes),
      shifts the US series by +1 session so day t only observes US t-1 close.
    """
    if series is None or series.empty:
        return pd.Series(np.nan, index=target_index, dtype=float)
    s = series.sort_index()
    if target_exchange != "US":
        s = s.shift(1)
    aligned = s.reindex(target_index, method="ffill", limit=ffill_limit)
    return aligned


def build_features(
    df: pd.DataFrame,
    vix_series: pd.Series | None = None,
    threshold_bps: float = 5.0,
    cross_asset: Dict[str, pd.Series] | None = None,
    vol_normalized_target: bool = True,
    target_exchange: str = "US",
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Construct strictly causal (point-in-time) technical, microstructure, and cross-asset features
    at time t using only observations available at or before the exchange cutoff t.
    """
    data = df.copy()
    open_p = data["Open"].astype(float)
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    volume = data["Volume"].astype(float)

    feats = pd.DataFrame(index=data.index)

    # Returns
    log_ret = np.log(close / close.shift(1))
    feats["ret_1d"] = log_ret
    feats["ret_5d"] = np.log(close / close.shift(5))
    feats["ret_10d"] = np.log(close / close.shift(10))
    feats["ret_21d"] = np.log(close / close.shift(21))

    # Volatility
    feats["vol_5d"] = log_ret.rolling(5).std() * np.sqrt(252)
    feats["vol_21d"] = log_ret.rolling(21).std() * np.sqrt(252)
    feats["vol_ratio"] = feats["vol_5d"] / feats["vol_21d"].replace(0.0, np.nan)

    hl_log = np.log(high / low.replace(0.0, np.nan))
    feats["parkinson_vol_10d"] = np.sqrt(
        (1.0 / (4.0 * np.log(2.0))) * (hl_log ** 2).rolling(10).mean() * 252
    )

    # Momentum & Mean Reversion
    feats["rsi_14"] = _compute_rsi(close, 14)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    feats["macd_hist"] = (macd_line - signal_line) / close

    sma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std().replace(0.0, np.nan)
    sma_50 = close.rolling(50).mean()

    feats["bb_zscore_20"] = (close - sma_20) / std_20
    feats["dist_sma_20"] = (close - sma_20) / sma_20
    feats["dist_sma_50"] = (close - sma_50) / sma_50

    # Volume & Microstructure
    vol_mean_20 = volume.rolling(20).mean()
    vol_std_20 = volume.rolling(20).std().replace(0.0, np.nan)
    feats["volume_zscore_20"] = ((volume - vol_mean_20) / vol_std_20).fillna(0.0)
    feats["intraday_range_pct"] = (high - low) / close
    feats["overnight_gap_pct"] = (open_p - close.shift(1)) / close.shift(1)

    hl_span = (high - low).replace(0.0, np.nan)
    feats["clv_close_loc"] = (((close - low) - (high - close)) / hl_span).fillna(0.0)

    obv_dir = np.sign(close.diff()).fillna(0.0)
    obv = (obv_dir * volume).cumsum()
    obv_base = volume.rolling(20).mean().replace(0.0, np.nan) * 10.0
    feats["obv_slope_10d"] = ((obv - obv.shift(10)) / obv_base).fillna(0.0)

    # Cross-Asset Relative Alpha & Macro Proxies (STRICTLY CAUSAL - NO .bfill())
    ctx = cross_asset or {}
    spy_s = ctx.get("spy", pd.Series(dtype=float))
    aligned_spy = _align_causal_cross_asset(spy_s, data.index, target_exchange)
    if aligned_spy.notna().sum() > 25:
        spy_5d = np.log(aligned_spy / aligned_spy.shift(5))
        spy_21d = np.log(aligned_spy / aligned_spy.shift(21))
        feats["rel_ret_5d_vs_spy"] = (feats["ret_5d"] - spy_5d).fillna(0.0)
        feats["rel_ret_21d_vs_spy"] = (feats["ret_21d"] - spy_21d).fillna(0.0)
    else:
        feats["rel_ret_5d_vs_spy"] = 0.0
        feats["rel_ret_21d_vs_spy"] = 0.0

    vix_src = vix_series if (vix_series is not None and not vix_series.empty) else ctx.get("vix", pd.Series(dtype=float))
    aligned_vix = _align_causal_cross_asset(vix_src, data.index, target_exchange)
    if aligned_vix.notna().sum() > 10:
        feats["vix_level"] = aligned_vix.fillna(18.0)
        feats["vix_change_5d"] = aligned_vix.pct_change(5, fill_method=None).fillna(0.0)
    else:
        feats["vix_level"] = 18.0
        feats["vix_change_5d"] = 0.0

    tnx_s = ctx.get("tnx", pd.Series(dtype=float))
    aligned_tnx = _align_causal_cross_asset(tnx_s, data.index, target_exchange)
    if aligned_tnx.notna().sum() > 10:
        feats["tnx_change_5d"] = aligned_tnx.pct_change(5, fill_method=None).fillna(0.0)
    else:
        feats["tnx_change_5d"] = 0.0

    hyg_s = _align_causal_cross_asset(ctx.get("hyg", pd.Series(dtype=float)), data.index, target_exchange)
    ief_s = _align_causal_cross_asset(ctx.get("ief", pd.Series(dtype=float)), data.index, target_exchange)
    if hyg_s.notna().sum() > 10 and ief_s.notna().sum() > 10:
        ratio = hyg_s / ief_s.replace(0.0, np.nan)
        feats["credit_ratio_5d"] = ratio.pct_change(5, fill_method=None).fillna(0.0)
    else:
        feats["credit_ratio_5d"] = 0.0

    # Anomaly detection score
    ret_z = (log_ret - log_ret.rolling(60).mean()) / log_ret.rolling(60).std().replace(0.0, np.nan)
    range_z = (
        feats["intraday_range_pct"] - feats["intraday_range_pct"].rolling(60).mean()
    ) / feats["intraday_range_pct"].rolling(60).std().replace(0.0, np.nan)
    anomaly_score = np.sqrt(
        (ret_z.fillna(0.0) ** 2 + feats["volume_zscore_20"].fillna(0.0) ** 2 + range_z.fillna(0.0) ** 2) / 3.0
    )
    feats["anomaly_score"] = anomaly_score

    feats = feats.replace([np.inf, -np.inf], np.nan)

    # Next-day target (strictly shifted -1)
    next_returns = close.shift(-1) / close - 1.0
    base_threshold = threshold_bps / 10_000.0
    if vol_normalized_target:
        daily_vol = log_ret.rolling(21).std().fillna(0.01)
        dyn_threshold = np.maximum(base_threshold, 0.10 * daily_vol)
    else:
        dyn_threshold = base_threshold

    target = (next_returns > dyn_threshold).astype(float)
    target[next_returns.isna()] = np.nan

    valid_feat_mask = feats[FEATURE_COLUMNS].notna().all(axis=1)
    feats = feats.loc[valid_feat_mask]
    target = target.loc[valid_feat_mask]
    next_returns = next_returns.loc[valid_feat_mask]

    return feats, target, next_returns
