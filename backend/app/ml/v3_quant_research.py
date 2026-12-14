from typing import Any, Dict, List
import numpy as np
import pandas as pd

from app.ml.data_pipeline import fetch_market_data, infer_exchange
from app.ml.screener import build_market_screener


def compute_quant_research(ticker: str) -> Dict[str, Any]:
    """
    Engine 3: Quantitative Research Intelligence.
    Computes dynamic rolling correlations (20D vs 120D), EWMA volatility & clustering,
    factor exposures (Momentum, Beta, Idiosyncratic Alpha), and cross-market breadth.
    """
    clean_ticker = ticker.upper().strip()
    df, _ = fetch_market_data(clean_ticker, period="5y")
    close = df["Close"].astype(float)
    ret = np.log(close / close.shift(1)).dropna()

    # EWMA Volatility (RiskMetrics lambda = 0.94)
    ewma_var = (ret ** 2).ewm(alpha=0.06, adjust=False).mean()
    ewma_vol_ann = float(np.sqrt(ewma_var.iloc[-1] * 252) * 100.0)
    realized_60d_vol = float(ret.tail(60).std() * np.sqrt(252) * 100.0)
    vol_clustering_ratio = ewma_vol_ann / max(1e-6, realized_60d_vol)

    # Dynamic Correlations vs Cross-Asset Benchmarks
    exchange = infer_exchange(clean_ticker)
    benchmarks = [("SPY", "S&P 500 ETF"), ("^VIX", "VIX Volatility"), ("^TNX", "10Y Treasury Yield"), ("^NSEI", "NIFTY 50")]
    correlations: List[Dict[str, Any]] = []

    market_beta = 1.0
    idiosyncratic_alpha_ann_pct = 0.0

    for sym, label in benchmarks:
        try:
            bdf, _ = fetch_market_data(sym, period="5y")
            b_ret = np.log(bdf["Close"].astype(float) / bdf["Close"].astype(float).shift(1)).dropna()
            if exchange != "US" and sym in {"SPY", "^VIX", "^TNX"}:
                b_ret = b_ret.shift(1)
            joined = pd.concat([ret.rename("asset"), b_ret.rename("bench")], axis=1, sort=False).dropna()
            if len(joined) >= 120:
                corr_20d = float(joined["asset"].tail(20).corr(joined["bench"].tail(20)))
                corr_120d = float(joined["asset"].tail(120).corr(joined["bench"].tail(120)))
                shift = corr_20d - corr_120d
                correlations.append(
                    {
                        "benchmark": sym,
                        "label": label,
                        "corr_20d": round(corr_20d if np.isfinite(corr_20d) else 0.0, 3),
                        "corr_120d": round(corr_120d if np.isfinite(corr_120d) else 0.0, 3),
                        "regime_shift": round(shift if np.isfinite(shift) else 0.0, 3),
                    }
                )
                primary_bench = "^NSEI" if exchange == "INDIA" else "SPY"
                if sym == primary_bench:
                    cov = float(np.cov(joined["asset"].tail(252), joined["bench"].tail(252))[0, 1])
                    var_b = float(np.var(joined["bench"].tail(252))) or 1e-8
                    market_beta = cov / var_b
                    mean_diff = float((joined["asset"].tail(252) - market_beta * joined["bench"].tail(252)).mean())
                    idiosyncratic_alpha_ann_pct = mean_diff * 252 * 100.0
        except Exception:
            continue

    # Factor Scores (Momentum 63D, Mean-Reversion 5D, Trend 200D)
    mom_63d = float((close.iloc[-1] / close.iloc[-min(64, len(close))] - 1.0) * 100.0)
    mom_21d = float((close.iloc[-1] / close.iloc[-min(22, len(close))] - 1.0) * 100.0)
    sma_200 = float(close.rolling(min(200, len(close))).mean().iloc[-1])
    trend_200d_pct = float((close.iloc[-1] / max(1e-6, sma_200) - 1.0) * 100.0)

    # Market Breadth across Screener Universe
    screener = build_market_screener(force_refresh=False)
    all_syms = screener["all_symbols"]
    n_tot = max(1, len(all_syms))
    above_sma20_pct = float(sum(1 for s in all_syms if s["above_sma20"]) / n_tot * 100.0)
    advancers = sum(1 for s in all_syms if s["change_1d_pct"] > 0)
    decliners = max(1, sum(1 for s in all_syms if s["change_1d_pct"] < 0))
    ad_ratio = advancers / decliners
    avg_rsi = float(np.mean([s["rsi_14"] for s in all_syms])) if all_syms else 50.0

    return {
        "ticker": clean_ticker,
        "ewma_volatility_pct": round(ewma_vol_ann, 2),
        "realized_60d_vol_pct": round(realized_60d_vol, 2),
        "vol_clustering_ratio": round(vol_clustering_ratio, 2),
        "market_beta": round(market_beta, 3),
        "idiosyncratic_alpha_pct": round(idiosyncratic_alpha_ann_pct, 2),
        "momentum_21d_pct": round(mom_21d, 2),
        "momentum_63d_pct": round(mom_63d, 2),
        "dist_sma200_pct": round(trend_200d_pct, 2),
        "correlations": correlations,
        "market_breadth": {
            "universe_size": len(all_syms),
            "pct_above_sma20": round(above_sma20_pct, 1),
            "advancers": advancers,
            "decliners": decliners,
            "advance_decline_ratio": round(ad_ratio, 2),
            "avg_universe_rsi": round(avg_rsi, 1),
        },
    }
