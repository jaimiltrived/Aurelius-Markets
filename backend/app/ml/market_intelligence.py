import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

from app.core.config import CACHE_DIR
from app.ml.data_pipeline import _yahoo_reachable, fetch_market_data, infer_currency, sanitize_ticker_for_filename

logger = logging.getLogger(__name__)

CATALYST_PHRASES: Dict[str, float] = {
    "beats expectations": 1.5,
    "earnings beat": 1.5,
    "raises guidance": 1.6,
    "raised guidance": 1.6,
    "price target raised": 1.3,
    "record revenue": 1.4,
    "rate cut": 1.2,
    "cooling inflation": 1.2,
    "cuts guidance": -1.6,
    "lowered guidance": -1.6,
    "earnings miss": -1.5,
    "misses expectations": -1.5,
    "price target cut": -1.3,
    "rate hike": -1.3,
    "antitrust probe": -1.4,
    "sec investigation": -1.5,
}

POSITIVE_LEXICON = {
    "beat", "beats", "surge", "surges", "rally", "rallies", "upgrade", "upgraded",
    "growth", "record", "bullish", "strong", "gain", "gains", "outperform", "profit",
    "breakout", "buy", "expansion", "optimism", "boost", "soar", "soars", "accelerate",
    "cooling", "dovish", "cut", "cuts", "approval", "partnership", "ai", "demand",
}

NEGATIVE_LEXICON = {
    "miss", "misses", "drop", "drops", "fall", "falls", "plunge", "downgrade", "downgraded",
    "slump", "bearish", "weak", "loss", "losses", "underperform", "risk", "crash", "sell",
    "recession", "inflation", "hawkish", "hike", "lawsuit", "probe", "tariff", "tariffs",
    "war", "conflict", "layoffs", "warning", "cutback", "deficit", "crisis", "decline",
}


def fetch_50y_history(ticker: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fetch up to 50 years (or max available exchange listing history) of daily OHLCV data
    and compute secular cycle statistics + downsampled 50Y chart points.
    """
    clean_ticker = ticker.upper().strip()
    safe_name = sanitize_ticker_for_filename(clean_ticker)
    cache_path = CACHE_DIR / f"{safe_name}_50y.parquet"
    df: pd.DataFrame | None = None
    history_source = "yahoo_max_history"
    is_5y_fallback = False

    if cache_path.exists():
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime, tz=timezone.utc)
        age_sec = (datetime.now(timezone.utc) - mtime).total_seconds()
        if age_sec < 12 * 3600 or not _yahoo_reachable():
            try:
                df = pd.read_parquet(cache_path)
                history_source = "cached_50y_parquet"
            except Exception:
                df = None

    if (df is None or df.empty) and _yahoo_reachable():
        try:
            raw = yf.download(clean_ticker, period="max", interval="1d", progress=False, auto_adjust=True)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(raw) >= 120:
                raw.index = pd.to_datetime(raw.index).tz_localize(None)
                cutoff_50y = pd.Timestamp.now() - pd.DateOffset(years=50)
                df = raw.loc[raw.index >= cutoff_50y]
                df.to_parquet(cache_path)
                history_source = "yahoo_max_history"
        except Exception as exc:
            logger.warning("50y yfinance download failed for %s: %s", clean_ticker, exc)

    if df is None or df.empty:
        df, _ = fetch_market_data(clean_ticker, period="5y")
        history_source = "5y_fallback_window"
        is_5y_fallback = True

    df = df.sort_index()
    close = df["Close"].astype(float)
    start_dt = pd.Timestamp(df.index[0])
    end_dt = pd.Timestamp(df.index[-1])
    years_covered = max(0.1, (end_dt - start_dt).days / 365.25)

    last_close = float(close.iloc[-1])
    first_close = float(close.iloc[0])
    ath = float(close.max())
    atl = float(close.min())
    drawdown_from_ath_pct = (last_close / max(1e-6, ath) - 1.0) * 100.0
    cagr_pct = ((last_close / max(1e-6, first_close)) ** (1.0 / years_covered) - 1.0) * 100.0

    sma_200 = float(close.rolling(min(200, len(close))).mean().iloc[-1])
    dist_sma_200_pct = (last_close / max(1e-6, sma_200) - 1.0) * 100.0

    # Historical rolling drawdown cycles (>20% bear markets)
    running_max = close.cummax()
    dd_series = (close / running_max - 1.0) * 100.0
    max_historical_dd_pct = float(dd_series.min())
    percentile_50y = float((close <= last_close).mean() * 100.0)

    # Annual returns summary & secular trend
    annual_close = close.resample("YE").last().dropna()
    annual_rets = annual_close.pct_change().dropna()
    positive_years_pct = float((annual_rets > 0).mean() * 100.0) if len(annual_rets) > 0 else 50.0
    best_year_pct = float(annual_rets.max() * 100.0) if len(annual_rets) > 0 else 0.0
    worst_year_pct = float(annual_rets.min() * 100.0) if len(annual_rets) > 0 else 0.0

    # Downsample to monthly closes for crisp 50-year chart rendering
    monthly = close.resample("ME").last().dropna()
    if len(monthly) < 24:
        monthly = close
    chart_points = [
        {"date": pd.Timestamp(idx).strftime("%Y-%m"), "close": round(float(val), 2)}
        for idx, val in monthly.items()
    ]

    _, ccy_sym = infer_currency(clean_ticker)
    coverage_disclosure = (
        f"5Y fallback dataset only ({years_covered:.1f}Y: {start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}); full 50Y history unavailable offline."
        if is_5y_fallback
        else f"Exchange listing coverage: {years_covered:.1f}Y ({start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}); earlier decades excluded where asset was unlisted."
    )
    study = {
        "ticker": clean_ticker,
        "currency_symbol": ccy_sym,
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "years_covered": round(years_covered, 1),
        "history_source": history_source,
        "is_5y_fallback": is_5y_fallback,
        "coverage_disclosure": coverage_disclosure,
        "total_trading_days": int(len(df)),
        "all_time_high": round(ath, 2),
        "all_time_low": round(atl, 2),
        "drawdown_from_ath_pct": round(drawdown_from_ath_pct, 2),
        "max_historical_drawdown_pct": round(max_historical_dd_pct, 2),
        "secular_cagr_pct": round(cagr_pct, 2),
        "sma_200": round(sma_200, 2),
        "dist_sma_200_pct": round(dist_sma_200_pct, 2),
        "price_percentile_50y": round(percentile_50y, 1),
        "positive_years_pct": round(positive_years_pct, 1),
        "best_year_pct": round(best_year_pct, 1),
        "worst_year_pct": round(worst_year_pct, 1),
        "secular_verdict": (
            "SECULAR UPTREND ABOVE 200D SMA"
            if dist_sma_200_pct >= 0
            else "CYCLICAL PULLBACK BELOW 200D SMA"
        ),
        "chart_points": chart_points[-600:],
    }
    return df, study


def _score_headline(text: str) -> float:
    lower = text.lower()
    phrase_score = 0.0
    for phrase, weight in CATALYST_PHRASES.items():
        if phrase in lower:
            phrase_score += weight

    tokens = [w.strip(".,:;!?()[]{}\"'").lower() for w in lower.split()]
    pos = sum(1 for t in tokens if t in POSITIVE_LEXICON)
    neg = sum(1 for t in tokens if t in NEGATIVE_LEXICON)
    lex_score = (pos - neg) / max(1, pos + neg) if (pos + neg) > 0 else 0.0
    combined = np.clip(0.6 * lex_score + 0.4 * np.tanh(phrase_score / 2.0), -1.0, 1.0)
    return float(combined)


def check_event_risk(ticker: str) -> Dict[str, Any]:
    """
    Check upcoming earnings calendar for binary event-jump risk within 2 trading days.
    Indices (^GSPC, ^NSEI) and broad ETFs return no single-company earnings risk.
    """
    clean_ticker = ticker.upper().strip()
    if clean_ticker.startswith("^") or clean_ticker in {"SPY", "QQQ", "DIA", "IWM"}:
        return {
            "event_risk_active": False,
            "days_to_earnings": None,
            "event_label": "Index / Broad ETF — no single-issuer earnings jump risk",
        }

    if not _yahoo_reachable():
        return {
            "event_risk_active": False,
            "days_to_earnings": None,
            "event_label": "No imminent binary earnings event detected (live calendar offline)",
        }

    try:
        cal = yf.Ticker(clean_ticker).calendar
        if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
            ed = cal["Earnings Date"][0] if isinstance(cal["Earnings Date"], list) else cal["Earnings Date"]
            ed_date = pd.Timestamp(ed).tz_localize(None).normalize()
            today = pd.Timestamp.now().normalize()
            days_diff = int((ed_date - today).days)
            if 0 <= days_diff <= 3:
                return {
                    "event_risk_active": True,
                    "days_to_earnings": days_diff,
                    "event_label": f"Earnings Event Risk in {days_diff}d ({ed_date.strftime('%Y-%m-%d')}) — widened High/Low band",
                }
            if days_diff > 3:
                return {
                    "event_risk_active": False,
                    "days_to_earnings": days_diff,
                    "event_label": f"Next earnings in {days_diff}d ({ed_date.strftime('%Y-%m-%d')})",
                }
    except Exception:
        pass

    return {
        "event_risk_active": False,
        "days_to_earnings": None,
        "event_label": "No imminent binary earnings event detected",
    }


def fetch_news_and_current_affairs(ticker: str) -> Dict[str, Any]:
    """
    Fetch live company news (yfinance) and macro/current affairs headlines (Google News RSS)
    plus macro market indicators (^GSPC, ^VIX, ^TNX 10Y Treasury Yield).
    Falls back cleanly if offline/sandboxed.
    """
    clean_ticker = ticker.upper().strip()
    headlines: List[Dict[str, Any]] = []

    # 1. Company-specific news via yfinance
    if _yahoo_reachable():
        try:
            t_obj = yf.Ticker(clean_ticker)
            raw_news = getattr(t_obj, "news", []) or []
            for item in raw_news[:8]:
                content = item.get("content", item)
                title = content.get("title") or item.get("title") or ""
                if not title:
                    continue
                provider = (
                    (content.get("provider") or {}).get("displayName")
                    or item.get("publisher")
                    or "Market Wire"
                )
                link = (content.get("canonicalUrl") or {}).get("url") or item.get("link") or ""
                pub = content.get("pubDate") or ""
                score = _score_headline(title)
                headlines.append(
                    {
                        "title": title,
                        "source": provider,
                        "category": "Company News",
                        "published_at": str(pub)[:16],
                        "sentiment_score": round(score, 2),
                        "sentiment_label": "BULLISH" if score > 0.1 else "BEARISH" if score < -0.1 else "NEUTRAL",
                        "url": link,
                    }
                )
        except Exception as exc:
            logger.debug("Company news fetch skipped/failed for %s: %s", clean_ticker, exc)

    # 2. Macro & Current Affairs RSS
    if _yahoo_reachable():
        try:
            rss_url = f"https://news.google.com/rss/search?q={clean_ticker}+stock+OR+Federal+Reserve+market+economy&hl=en-US&gl=US&ceid=US:en"
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(rss_url)
                if resp.status_code == 200 and resp.text:
                    root = ET.fromstring(resp.text)
                    for item in root.findall(".//item")[:6]:
                        title = (item.findtext("title") or "").strip()
                        pub = (item.findtext("pubDate") or "").strip()
                        link = (item.findtext("link") or "").strip()
                        if title and not any(h["title"] == title for h in headlines):
                            score = _score_headline(title)
                            headlines.append(
                                {
                                    "title": title,
                                    "source": "Current Affairs / Macro",
                                    "category": "Current Affairs",
                                    "published_at": pub[:16],
                                    "sentiment_score": round(score, 2),
                                    "sentiment_label": "BULLISH" if score > 0.1 else "BEARISH" if score < -0.1 else "NEUTRAL",
                                    "url": link,
                                }
                            )
        except Exception as exc:
            logger.debug("Current affairs RSS fetch skipped/failed: %s", exc)

    # 3. Macro Market Snapshot (^GSPC, ^VIX, ^TNX)
    macro_snapshot: Dict[str, Any] = {}
    if _yahoo_reachable():
        for sym, name in [("^GSPC", "S&P 500"), ("^VIX", "VIX Fear Index"), ("^TNX", "US 10Y Yield %")]:
            try:
                hist = yf.Ticker(sym).history(period="5d")
                if not hist.empty and len(hist) >= 2:
                    last_val = float(hist["Close"].iloc[-1])
                    prev_val = float(hist["Close"].iloc[-2])
                    chg_pct = (last_val / max(1e-6, prev_val) - 1.0) * 100.0
                    macro_snapshot[name] = {"value": round(last_val, 2), "change_pct": round(chg_pct, 2)}
            except Exception:
                pass

    live_feed = len(headlines) > 0
    if not headlines:
        headlines = [
            {
                "title": f"{clean_ticker} price & volume digest active (live news RSS unreachable in offline/sandbox mode)",
                "source": "Local Quantitative Feed",
                "category": "Market Structure",
                "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "sentiment_score": 0.0,
                "sentiment_label": "NEUTRAL",
                "url": "",
            }
        ]

    avg_sent = float(np.mean([h["sentiment_score"] for h in headlines]))
    overall_label = "BULLISH" if avg_sent > 0.1 else "BEARISH" if avg_sent < -0.1 else "NEUTRAL"

    return {
        "ticker": clean_ticker,
        "live_feed_connected": live_feed,
        "point_in_time_warning": "Retrieval-time headline snapshot only; excluded from historical walk-forward model training (no PIT news archive).",
        "overall_sentiment_score": round(avg_sent, 3),
        "overall_sentiment_label": overall_label,
        "headline_count": len(headlines),
        "headlines": headlines[:10],
        "macro_current_affairs": macro_snapshot,
    }


def evaluate_book_logic(
    last_close: float,
    tomorrow_facts: Dict[str, Any],
    study_50y: Dict[str, Any],
    regime: Dict[str, Any],
    news_data: Dict[str, Any],
    calibrated_prob: float,
) -> Dict[str, Any]:
    """
    Evaluate canonical quantitative & trading book rules:
    - John Murphy (Technical Analysis of the Financial Markets)
    - Marcos Lopez de Prado (Advances in Financial Machine Learning)
    - Benjamin Graham / Seth Klarman (Margin of Safety & Risk Asymmetry)
    - David Aronson (Evidence-Based Technical Analysis)
    """
    rules: List[Dict[str, Any]] = []

    ccy_sym = study_50y.get("currency_symbol", "$")

    # 1. John Murphy — Secular & Intermediate Trend Alignment (SMA-20/50/200)
    sma_20 = tomorrow_facts["sma_20"]
    sma_50 = tomorrow_facts["sma_50"]
    sma_200 = study_50y["sma_200"]
    if last_close > sma_20 > sma_50 and last_close > sma_200:
        murphy_signal = "BULLISH"
        murphy_note = f"Price ({ccy_sym}{last_close:.2f}) aligns above SMA-20 ({ccy_sym}{sma_20:.2f}), SMA-50 ({ccy_sym}{sma_50:.2f}), and 200D secular trend ({ccy_sym}{sma_200:.2f})."
    elif last_close < sma_20 < sma_50 and last_close < sma_200:
        murphy_signal = "BEARISH"
        murphy_note = f"Price ({ccy_sym}{last_close:.2f}) sits below SMA-20, SMA-50, and 200D SMA ({ccy_sym}{sma_200:.2f}) — structural downtrend."
    else:
        murphy_signal = "NEUTRAL"
        murphy_note = f"Mixed MA structure: Price {ccy_sym}{last_close:.2f} vs SMA-20 {ccy_sym}{sma_20:.2f} / SMA-200 {ccy_sym}{sma_200:.2f}."

    rules.append({
        "book": "Technical Analysis of the Financial Markets (John Murphy)",
        "principle": "Multi-Timeframe Moving Average Trend Stack",
        "signal": murphy_signal,
        "reasoning": murphy_note,
    })

    # 2. Marcos Lopez de Prado — Regime Conditioning & Meta-Labeling Edge
    brier = tomorrow_facts["oof_brier_score"]
    reg_label = regime["label"]
    if calibrated_prob >= 0.54 and reg_label == "Low-Vol Bullish" and brier < 0.25:
        ldp_signal = "BULLISH"
        ldp_note = f"Meta-label edge passes: {calibrated_prob*100:.1f}% prob in {reg_label} with OOF Brier {brier:.4f} (<0.25)."
    elif calibrated_prob <= 0.46 or reg_label == "High-Vol Bearish":
        ldp_signal = "BEARISH"
        ldp_note = f"Defensive regime/signal gating: {reg_label} ({calibrated_prob*100:.1f}% prob) signals reduced long exposure."
    else:
        ldp_signal = "NEUTRAL"
        ldp_note = f"No decisive meta-label edge ({calibrated_prob*100:.1f}% prob in {reg_label}); keep position size conservative."

    rules.append({
        "book": "Advances in Financial Machine Learning (Marcos López de Prado)",
        "principle": "Regime Conditioning & Purged Meta-Labeling",
        "signal": ldp_signal,
        "reasoning": ldp_note,
    })

    # 3. Benjamin Graham / Margin of Safety — Mean-Reversion & Risk/Reward Asymmetry
    rsi = tomorrow_facts["rsi_14"]
    dd_ath = study_50y["drawdown_from_ath_pct"]
    upside = abs(tomorrow_facts["bull_p90_return_pct"])
    downside = max(0.1, abs(tomorrow_facts["bear_p10_return_pct"]))
    rr_ratio = upside / downside
    if rsi <= 38 or (dd_ath <= -12.0 and rr_ratio >= 1.25):
        graham_signal = "BULLISH"
        graham_note = f"Favorable Margin of Safety: RSI={rsi:.1f}, ATH Drawdown={dd_ath:.1f}%, Upside/Downside ratio={rr_ratio:.2f}x."
    elif rsi >= 72 or rr_ratio < 0.75:
        graham_signal = "BEARISH"
        graham_note = f"Stretched valuation/momentum: RSI={rsi:.1f}, Risk/Reward ratio compressed at {rr_ratio:.2f}x."
    else:
        graham_signal = "NEUTRAL"
        graham_note = f"Balanced risk asymmetry: RSI={rsi:.1f}, Upside/Downside P90:P10 ratio={rr_ratio:.2f}x."

    rules.append({
        "book": "The Intelligent Investor & Margin of Safety (Graham / Klarman)",
        "principle": "Asymmetric Risk-Reward & Crowd Euphoria Filter",
        "signal": graham_signal,
        "reasoning": graham_note,
    })

    # 4. News & Current Affairs Catalyst Alignment
    sent = news_data["overall_sentiment_score"]
    news_sig = "BULLISH" if sent > 0.1 else "BEARISH" if sent < -0.1 else "NEUTRAL"
    rules.append({
        "book": "Behavioral Finance & Event-Driven Catalyst Analysis",
        "principle": "News Flow & Macro Current Affairs Alignment",
        "signal": news_sig,
        "reasoning": f"Aggregated news & macro sentiment score is {sent:+.2f} ({news_data['overall_sentiment_label']}) across {news_data['headline_count']} headlines.",
    })

    bull_count = sum(1 for r in rules if r["signal"] == "BULLISH")
    bear_count = sum(1 for r in rules if r["signal"] == "BEARISH")
    consensus = (
        "BULLISH CONSENSUS"
        if bull_count > bear_count
        else "BEARISH CONSENSUS"
        if bear_count > bull_count
        else "MIXED / NEUTRAL CONSENSUS"
    )

    return {
        "consensus": consensus,
        "bullish_rules": bull_count,
        "bearish_rules": bear_count,
        "total_rules": len(rules),
        "rules": rules,
    }
