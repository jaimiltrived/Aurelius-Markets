import numpy as np
import pandas as pd
from fastapi import APIRouter

from app.ml.backtest import run_walk_forward_backtest
from app.ml.calibration import compute_calibration_curve
from app.ml.data_pipeline import fetch_cross_asset_context, fetch_market_data, fetch_vix_series, infer_currency
from app.ml.features import build_features
from app.ml.market_intelligence import (
    evaluate_book_logic,
    fetch_50y_history,
    fetch_news_and_current_affairs,
)
from app.ml.models import generate_live_prediction, train_walk_forward_bundle
from app.ml.orderblock_engine import build_orderblock_terminal_board, get_orderblock_chart_detail
from app.ml.screener import build_market_screener
from app.ml.symbol_search import normalize_ticker_input, resolve_ticker_query, search_market_symbols
from app.models.schemas import (
    BacktestResponse,
    DeepIntelligenceResponse,
    MarketOverviewResponse,
    MarketScreenerResponse,
    PricePoint,
    TelemetryResponse,
)

router = APIRouter()


@router.get("/telemetry/{ticker}", response_model=TelemetryResponse)
def get_model_telemetry(ticker: str):
    clean_ticker = normalize_ticker_input(ticker)
    bundle = train_walk_forward_bundle(clean_ticker)
    oof = bundle.oof_df.copy()

    # Rolling 30-day Brier score
    oof["brier_i"] = (oof["calibrated_prob"] - oof["y_true"]) ** 2
    oof["rolling_brier"] = oof["brier_i"].rolling(30, min_periods=10).mean()
    rolling_series = [
        {
            "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
            "brier": round(float(rb), 4),
        }
        for dt, rb in zip(oof["date"], oof["rolling_brier"])
        if not np.isnan(rb)
    ][-90:]

    psi = bundle.psi_score
    if psi >= 0.25 or bundle.metrics["brier_score"] >= 0.27:
        drift_status = "DRIFT_DETECTED"
    elif psi >= 0.10 or bundle.metrics["brier_score"] >= 0.255:
        drift_status = "WARNING"
    else:
        drift_status = "HEALTHY"

    cal_curve = compute_calibration_curve(oof["y_true"].values, oof["calibrated_prob"].values)
    return TelemetryResponse(
        ticker=clean_ticker,
        model_version=bundle.model_version,
        total_predictions=len(oof),
        settled_predictions=len(oof),
        brier_score=bundle.metrics["brier_score"],
        ece_score=bundle.metrics.get("ece_score", 0.0),
        mce_score=bundle.metrics.get("mce_score", 0.0),
        log_loss=bundle.metrics["log_loss"],
        roc_auc=bundle.metrics["roc_auc"],
        accuracy=bundle.metrics["accuracy"],
        drift_status=drift_status,
        psi_score=psi,
        rolling_brier=rolling_series,
        calibration_curve=cal_curve,
        baseline_benchmarks=getattr(bundle, "baseline_benchmarks", {}),
    )


@router.get("/backtest/{ticker}", response_model=BacktestResponse)
def get_backtest(ticker: str, long_threshold: float = 0.54):
    clean_ticker = normalize_ticker_input(ticker)
    bundle = train_walk_forward_bundle(clean_ticker)
    res = run_walk_forward_backtest(bundle, long_threshold=long_threshold)
    return BacktestResponse(**res)


@router.get("/market/{ticker}", response_model=MarketOverviewResponse)
def get_market_overview(ticker: str, days: int = 180):
    clean_ticker = normalize_ticker_input(ticker)
    bundle = train_walk_forward_bundle(clean_ticker)
    df, _ = fetch_market_data(clean_ticker, period="5y")
    cross_asset = fetch_cross_asset_context(period="5y")
    feats_df, _, _ = build_features(df, cross_asset=cross_asset)

    regimes, _ = bundle.regime_detector.predict_series(feats_df)
    current_regime = bundle.regime_detector.describe_latest(feats_df)

    merged = df.loc[feats_df.index].tail(days).copy()
    merged["regime"] = regimes.tail(days)

    prices = [
        PricePoint(
            date=pd.Timestamp(idx).strftime("%Y-%m-%d"),
            open=round(float(row["Open"]), 2),
            high=round(float(row["High"]), 2),
            low=round(float(row["Low"]), 2),
            close=round(float(row["Close"]), 2),
            volume=float(row["Volume"]),
            regime=str(row["regime"]),
        )
        for idx, row in merged.iterrows()
    ]

    return MarketOverviewResponse(
        ticker=clean_ticker,
        prices=prices,
        current_regime=current_regime,
    )


@router.get("/deep-intelligence/{ticker}", response_model=DeepIntelligenceResponse)
def get_deep_intelligence(ticker: str):
    """
    Combine 50-year secular graph study, live news & macro current affairs,
    and canonical finance book logic with the ML ensemble for Tomorrow's best prediction.
    """
    clean_ticker = normalize_ticker_input(ticker)
    pred = generate_live_prediction(clean_ticker)
    _, study_50y = fetch_50y_history(clean_ticker)
    news_data = fetch_news_and_current_affairs(clean_ticker)
    facts = pred["tomorrow_facts"]
    book_logic = evaluate_book_logic(
        last_close=pred["last_close"],
        tomorrow_facts=facts,
        study_50y=study_50y,
        regime=pred["regime"],
        news_data=news_data,
        calibrated_prob=pred["calibrated_probability"],
    )

    ml_prob_pct = round(pred["calibrated_probability"] * 100.0, 1)
    # Integrated synthesis adjusting ML conviction slightly with Book + News alignment
    score_adj = (
        (book_logic["bullish_rules"] - book_logic["bearish_rules"]) * 1.2
        + news_data["overall_sentiment_score"] * 2.5
    )
    combined_score = ml_prob_pct + score_adj

    if combined_score >= 55.0:
        final_verdict = "STRONG BUY / HIGHER TOMORROW"
    elif combined_score >= 51.5:
        final_verdict = "LEAN HIGHER TOMORROW"
    elif combined_score <= 45.0:
        final_verdict = "DEFENSIVE / LOWER TOMORROW"
    elif combined_score <= 48.5:
        final_verdict = "LEAN LOWER TOMORROW"
    else:
        final_verdict = "NEUTRAL / WAIT FOR CONFIRMATION"

    ccy_code, ccy_sym = infer_currency(clean_ticker)
    exec_summary = (
        f"Across {study_50y['years_covered']} years of price history (CAGR {study_50y['secular_cagr_pct']:+.1f}%, "
        f"{study_50y['secular_verdict']}), {news_data['headline_count']} news/current-affairs items "
        f"({news_data['overall_sentiment_label']}), and {book_logic['bullish_rules']}/{book_logic['total_rules']} "
        f"bullish book rules ({book_logic['consensus']}), our calibrated XGBoost+HistGB+GRU ensemble "
        f"({ml_prob_pct:.1f}% upward probability) projects Tomorrow High {ccy_sym}{facts['predicted_high_price']:.2f}, "
        f"Expected Close {ccy_sym}{facts['expected_median_price']:.2f}, and Low {ccy_sym}{facts['predicted_low_price']:.2f}."
    )

    return DeepIntelligenceResponse(
        ticker=clean_ticker,
        study_50y=study_50y,
        news_current_affairs=news_data,
        book_logic=book_logic,
        best_tomorrow_synthesis={
            "final_verdict": final_verdict,
            "currency_code": ccy_code,
            "currency_symbol": ccy_sym,
            "ml_probability_pct": ml_prob_pct,
            "news_sentiment_score": news_data["overall_sentiment_score"],
            "book_consensus": book_logic["consensus"],
            "secular_50y_verdict": study_50y["secular_verdict"],
            "predicted_high_price": facts["predicted_high_price"],
            "predicted_low_price": facts["predicted_low_price"],
            "expected_median_price": facts["expected_median_price"],
            "executive_summary": exec_summary,
        },
    )


@router.get("/screener", response_model=MarketScreenerResponse)
def get_market_screener(refresh: bool = False):
    """
    Return Top Trending assets, Top Gainers/Losers, Unusual Volume Leaders,
    and Global/Indian Indices Pulse across US ($) and Indian (₹) markets.
    """
    return MarketScreenerResponse(**build_market_screener(force_refresh=refresh))


@router.get("/search")
def search_symbols(q: str = "", limit: int = 8):
    """Search any worldwide or Indian company name, stock ticker, ETF, or index."""
    return {
        "query": q,
        "resolved_ticker": resolve_ticker_query(q) if q.strip() else "",
        "results": search_market_symbols(q, limit=limit),
    }


@router.get("/compare")
def compare_assets(ticker_a: str, ticker_b: str = "^NSEI", days: int = 180):
    """Compare two stocks or indices head-to-head on aligned 180D Base-100 performance, correlation, beta & volatility."""
    sym_a = normalize_ticker_input(ticker_a)
    sym_b = normalize_ticker_input(ticker_b)
    df_a, _ = fetch_market_data(sym_a, period="2y")
    df_b, _ = fetch_market_data(sym_b, period="2y")

    joined = pd.concat(
        [df_a["Close"].rename("a"), df_b["Close"].rename("b")],
        axis=1,
        sort=False,
    ).dropna().tail(max(30, min(days, 500)))

    if len(joined) < 10:
        return {
            "ticker_a": sym_a,
            "ticker_b": sym_b,
            "currency_a": infer_currency(sym_a)[1],
            "currency_b": infer_currency(sym_b)[1],
            "bars": 0,
            "correlation_60d": 0.0,
            "correlation_full": 0.0,
            "beta_a_vs_b": 1.0,
            "return_a_pct": 0.0,
            "return_b_pct": 0.0,
            "alpha_spread_pct": 0.0,
            "vol_a_pct": 0.0,
            "vol_b_pct": 0.0,
            "series": [],
        }

    rets = joined.pct_change().dropna()
    corr_full = float(rets["a"].corr(rets["b"])) if len(rets) > 5 else 0.0
    corr_60 = float(rets["a"].tail(60).corr(rets["b"].tail(60))) if len(rets) >= 20 else corr_full
    var_b = float(rets["b"].var())
    beta = float(rets["a"].cov(rets["b"]) / var_b) if var_b > 1e-12 else 1.0

    base_a = float(joined["a"].iloc[0])
    base_b = float(joined["b"].iloc[0])
    norm_a = (joined["a"] / max(1e-6, base_a)) * 100.0
    norm_b = (joined["b"] / max(1e-6, base_b)) * 100.0

    ret_a_pct = float((norm_a.iloc[-1] / 100.0 - 1.0) * 100.0)
    ret_b_pct = float((norm_b.iloc[-1] / 100.0 - 1.0) * 100.0)
    vol_a_pct = float(rets["a"].std() * np.sqrt(252) * 100.0)
    vol_b_pct = float(rets["b"].std() * np.sqrt(252) * 100.0)

    series = [
        {
            "date": pd.Timestamp(idx).strftime("%Y-%m-%d"),
            "index_a": round(float(va), 2),
            "index_b": round(float(vb), 2),
            "spread": round(float(va - vb), 2),
        }
        for idx, va, vb in zip(joined.index, norm_a, norm_b)
    ]

    return {
        "ticker_a": sym_a,
        "ticker_b": sym_b,
        "currency_a": infer_currency(sym_a)[1],
        "currency_b": infer_currency(sym_b)[1],
        "bars": len(joined),
        "correlation_60d": round(0.0 if np.isnan(corr_60) else corr_60, 3),
        "correlation_full": round(0.0 if np.isnan(corr_full) else corr_full, 3),
        "beta_a_vs_b": round(0.0 if np.isnan(beta) else beta, 2),
        "return_a_pct": round(ret_a_pct, 2),
        "return_b_pct": round(ret_b_pct, 2),
        "alpha_spread_pct": round(ret_a_pct - ret_b_pct, 2),
        "vol_a_pct": round(vol_a_pct, 2),
        "vol_b_pct": round(vol_b_pct, 2),
        "series": series,
    }


@router.get("/orderblock/terminal")
def get_orderblock_terminal(
    exchange: str = "ALL",
    sector: str | None = None,
    refresh: bool = False,
):
    """OrderBlock terminal payload: Market Picture breadth scatter, Sector Flow, and Bullish/Bearish OB boards."""
    return build_orderblock_terminal_board(
        exchange_filter=exchange,
        sector_filter=sector,
        force_refresh=refresh,
    )


@router.get("/orderblock/chart/{ticker}")
def get_orderblock_chart(ticker: str, days: int = 90):
    """Candlesticks, 20-EMA, institutional SMC Order Block boxes, invalidation & liquidity levels."""
    clean_ticker = normalize_ticker_input(ticker)
    return get_orderblock_chart_detail(clean_ticker, days=days)
