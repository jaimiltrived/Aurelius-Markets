import logging
from typing import Any, Dict, List

import httpx
import yfinance as yf

from app.ml.data_pipeline import infer_currency, infer_exchange

logger = logging.getLogger(__name__)

COMMON_ALIASES: List[Dict[str, str]] = [
    {"symbol": "^NSEI", "name": "NIFTY 50 Index", "exchange": "INDIA", "type": "INDEX"},
    {"symbol": "^BSESN", "name": "BSE SENSEX Index", "exchange": "INDIA", "type": "INDEX"},
    {"symbol": "^NSEBANK", "name": "NIFTY Bank Index", "exchange": "INDIA", "type": "INDEX"},
    {"symbol": "^CNXIT", "name": "NIFTY IT Index", "exchange": "INDIA", "type": "INDEX"},
    {"symbol": "^INDIAVIX", "name": "India VIX Volatility Index", "exchange": "INDIA", "type": "INDEX"},
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "TCS.NS", "name": "Tata Consultancy Services Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "INFY.NS", "name": "Infosys Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "SBIN.NS", "name": "State Bank of India", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "TMPV.NS", "name": "Tata Motors Passenger Vehicles", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "TATASTEEL.NS", "name": "Tata Steel Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "TATAPOWER.NS", "name": "Tata Power Co. Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "WIPRO.NS", "name": "Wipro Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "HCLTECH.NS", "name": "HCL Technologies Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "TECHM.NS", "name": "Tech Mahindra Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "BHARTIARTL.NS", "name": "Bharti Airtel Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "ITC.NS", "name": "ITC Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "LT.NS", "name": "Larsen & Toubro Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "BAJFINANCE.NS", "name": "Bajaj Finance Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "BAJAJ-AUTO.NS", "name": "Bajaj Auto Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "AXISBANK.NS", "name": "Axis Bank Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "ADANIENT.NS", "name": "Adani Enterprises Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "ADANIPORTS.NS", "name": "Adani Ports & SEZ Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "MARUTI.NS", "name": "Maruti Suzuki India Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "M&M.NS", "name": "Mahindra & Mahindra Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "SUNPHARMA.NS", "name": "Sun Pharmaceutical Industries", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "DRREDDY.NS", "name": "Dr. Reddy's Laboratories Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "CIPLA.NS", "name": "Cipla Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "BEL.NS", "name": "Bharat Electronics Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "HAL.NS", "name": "Hindustan Aeronautics Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "NTPC.NS", "name": "NTPC Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "ONGC.NS", "name": "Oil & Natural Gas Corp. Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "COALINDIA.NS", "name": "Coal India Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "POWERGRID.NS", "name": "Power Grid Corp. of India", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "TITAN.NS", "name": "Titan Company Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "TRENT.NS", "name": "Trent Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "DMART.NS", "name": "Avenue Supermarts (DMart)", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "ASIANPAINT.NS", "name": "Asian Paints Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "HINDUNILVR.NS", "name": "Hindustan Unilever Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "ULTRACEMCO.NS", "name": "UltraTech Cement Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "JSWSTEEL.NS", "name": "JSW Steel Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "HINDALCO.NS", "name": "Hindalco Industries Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "IRCTC.NS", "name": "IRCTC Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "IRFC.NS", "name": "Indian Railway Finance Corp.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "RVNL.NS", "name": "Rail Vikas Nigam Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "JIOFIN.NS", "name": "Jio Financial Services Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "DLF.NS", "name": "DLF Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "INDIGO.NS", "name": "InterGlobe Aviation (IndiGo)", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "SUZLON.NS", "name": "Suzlon Energy Ltd.", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "PAYTM.NS", "name": "One97 Communications (Paytm)", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "NYKAA.NS", "name": "FSN E-Commerce (Nykaa)", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "ETERNAL.NS", "name": "Eternal Ltd. (Zomato)", "exchange": "INDIA", "type": "EQUITY"},
    {"symbol": "^GSPC", "name": "S&P 500 Index", "exchange": "US", "type": "INDEX"},
    {"symbol": "^IXIC", "name": "NASDAQ Composite Index", "exchange": "US", "type": "INDEX"},
    {"symbol": "^DJI", "name": "Dow Jones Industrial Average", "exchange": "US", "type": "INDEX"},
    {"symbol": "SPY", "name": "SPDR S&P 500 ETF Trust", "exchange": "US", "type": "ETF"},
    {"symbol": "QQQ", "name": "Invesco QQQ Trust", "exchange": "US", "type": "ETF"},
    {"symbol": "NVDA", "name": "NVIDIA Corporation", "exchange": "US", "type": "EQUITY"},
    {"symbol": "AAPL", "name": "Apple Inc.", "exchange": "US", "type": "EQUITY"},
    {"symbol": "MSFT", "name": "Microsoft Corporation", "exchange": "US", "type": "EQUITY"},
    {"symbol": "TSLA", "name": "Tesla, Inc.", "exchange": "US", "type": "EQUITY"},
    {"symbol": "GOOGL", "name": "Alphabet Inc. (Google)", "exchange": "US", "type": "EQUITY"},
    {"symbol": "AMZN", "name": "Amazon.com, Inc.", "exchange": "US", "type": "EQUITY"},
    {"symbol": "META", "name": "Meta Platforms, Inc.", "exchange": "US", "type": "EQUITY"},
    {"symbol": "AMD", "name": "Advanced Micro Devices, Inc.", "exchange": "US", "type": "EQUITY"},
    {"symbol": "NFLX", "name": "Netflix, Inc.", "exchange": "US", "type": "EQUITY"},
    {"symbol": "BTC-USD", "name": "Bitcoin USD", "exchange": "CRYPTO", "type": "CRYPTOCURRENCY"},
    {"symbol": "GC=F", "name": "Gold Futures", "exchange": "COMMODITY", "type": "FUTURE"},
]

DIRECT_SHORTCUTS: Dict[str, str] = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANKNIFTY": "^NSEBANK",
    "BANK NIFTY": "^NSEBANK",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY IT": "^CNXIT",
    "INDIA VIX": "^INDIAVIX",
    "INDIAVIX": "^INDIAVIX",
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFOSYS": "INFY.NS",
    "INFY": "INFY.NS",
    "HDFC": "HDFCBANK.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "ICICI": "ICICIBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "ICICI BANK": "ICICIBANK.NS",
    "SBI": "SBIN.NS",
    "SBIN": "SBIN.NS",
    "STATE BANK": "SBIN.NS",
    "TATAMOTORS": "TMPV.NS",
    "TATA MOTORS": "TMPV.NS",
    "TMPV": "TMPV.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "TATA STEEL": "TATASTEEL.NS",
    "TATAPOWER": "TATAPOWER.NS",
    "TATA POWER": "TATAPOWER.NS",
    "WIPRO": "WIPRO.NS",
    "HCL": "HCLTECH.NS",
    "HCLTECH": "HCLTECH.NS",
    "HCL TECH": "HCLTECH.NS",
    "TECHM": "TECHM.NS",
    "TECH MAHINDRA": "TECHM.NS",
    "AIRTEL": "BHARTIARTL.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "ITC": "ITC.NS",
    "LT": "LT.NS",
    "L&T": "LT.NS",
    "LARSEN": "LT.NS",
    "ZOMATO": "ETERNAL.NS",
    "ETERNAL": "ETERNAL.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS",
    "BAJAJ AUTO": "BAJAJ-AUTO.NS",
    "AXIS": "AXISBANK.NS",
    "AXISBANK": "AXISBANK.NS",
    "AXIS BANK": "AXISBANK.NS",
    "KOTAK": "KOTAKBANK.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "KOTAK BANK": "KOTAKBANK.NS",
    "ADANI": "ADANIENT.NS",
    "ADANIPORTS": "ADANIPORTS.NS",
    "MARUTI": "MARUTI.NS",
    "MAHINDRA": "M&M.NS",
    "M&M": "M&M.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
    "DRREDDY": "DRREDDY.NS",
    "DR REDDY": "DRREDDY.NS",
    "DR. REDDY": "DRREDDY.NS",
    "CIPLA": "CIPLA.NS",
    "BEL": "BEL.NS",
    "BHARAT ELECTRONICS": "BEL.NS",
    "HAL": "HAL.NS",
    "HINDUSTAN AERONAUTICS": "HAL.NS",
    "NTPC": "NTPC.NS",
    "ONGC": "ONGC.NS",
    "COALINDIA": "COALINDIA.NS",
    "COAL INDIA": "COALINDIA.NS",
    "POWERGRID": "POWERGRID.NS",
    "POWER GRID": "POWERGRID.NS",
    "TITAN": "TITAN.NS",
    "TRENT": "TRENT.NS",
    "DMART": "DMART.NS",
    "ASIANPAINT": "ASIANPAINT.NS",
    "ASIAN PAINTS": "ASIANPAINT.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "HUL": "HINDUNILVR.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS",
    "JSWSTEEL": "JSWSTEEL.NS",
    "JSW STEEL": "JSWSTEEL.NS",
    "HINDALCO": "HINDALCO.NS",
    "IRCTC": "IRCTC.NS",
    "IRFC": "IRFC.NS",
    "RVNL": "RVNL.NS",
    "JIOFIN": "JIOFIN.NS",
    "DLF": "DLF.NS",
    "INDIGO": "INDIGO.NS",
    "SUZLON": "SUZLON.NS",
    "PAYTM": "PAYTM.NS",
    "NYKAA": "NYKAA.NS",
    "GOOGLE": "GOOGL",
    "NVIDIA": "NVDA",
    "APPLE": "AAPL",
    "MICROSOFT": "MSFT",
    "TESLA": "TSLA",
    "AMAZON": "AMZN",
    "NETFLIX": "NFLX",
    "SP500": "^GSPC",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "DOW": "^DJI",
    "BITCOIN": "BTC-USD",
    "GOLD": "GC=F",
}


def search_market_symbols(query: str, limit: int = 8) -> List[Dict[str, Any]]:
    """
    Search any global or Indian stock, ETF, index, or company name via local alias matching
    combined with live Yahoo Finance autocomplete API.
    """
    q = query.strip()
    if not q:
        return [
            {
                **item,
                "currency_symbol": infer_currency(item["symbol"])[1],
            }
            for item in COMMON_ALIASES[:limit]
        ]

    q_upper = q.upper()
    q_lower = q.lower()
    results: List[Dict[str, Any]] = []
    seen = set()

    # 1. Exact alias shortcut match first
    if q_upper in DIRECT_SHORTCUTS:
        sym = DIRECT_SHORTCUTS[q_upper]
        match = next((a for a in COMMON_ALIASES if a["symbol"] == sym), None)
        ccy_code, ccy_sym = infer_currency(sym)
        results.append(
            {
                "symbol": sym,
                "name": match["name"] if match else sym,
                "exchange": infer_exchange(sym),
                "type": match["type"] if match else "EQUITY",
                "currency_code": ccy_code,
                "currency_symbol": ccy_sym,
            }
        )
        seen.add(sym)

    # 2. Local substring matches
    for item in COMMON_ALIASES:
        sym = item["symbol"]
        if sym in seen:
            continue
        if q_lower in sym.lower() or q_lower in item["name"].lower():
            ccy_code, ccy_sym = infer_currency(sym)
            results.append(
                {
                    "symbol": sym,
                    "name": item["name"],
                    "exchange": item["exchange"],
                    "type": item["type"],
                    "currency_code": ccy_code,
                    "currency_symbol": ccy_sym,
                }
            )
            seen.add(sym)

    # 3. Live Yahoo Finance Search API for ANY worldwide company or ticker
    yahoo_items: List[Dict[str, Any]] = []
    try:
        with httpx.Client(timeout=2.5, headers={"User-Agent": "Mozilla/5.0"}) as client:
            resp = client.get(
                "https://query2.finance.yahoo.com/v1/finance/search",
                params={"q": q, "quotesCount": max(12, limit), "newsCount": 0, "region": "IN"},
            )
            quotes = resp.json().get("quotes", []) if resp.status_code == 200 else []
            if not any(str(qt.get("symbol", "")).upper().endswith((".NS", ".BO")) for qt in quotes) and " " not in q and "." not in q and "^" not in q:
                ns_resp = client.get(
                    "https://query2.finance.yahoo.com/v1/finance/search",
                    params={"q": f"{q}.NS", "quotesCount": 4, "newsCount": 0, "region": "IN"},
                )
                if ns_resp.status_code == 200:
                    quotes = quotes + ns_resp.json().get("quotes", [])

            for qt in quotes:
                sym = str(qt.get("symbol", "")).upper()
                if not sym or sym in seen:
                    continue
                qtype = str(qt.get("quoteType", "EQUITY")).upper()
                if qtype not in {"EQUITY", "ETF", "INDEX", "CRYPTOCURRENCY", "FUTURE", "MUTUALFUND"}:
                    continue
                if qtype == "FUTURE" and "=" not in q:
                    continue
                name = qt.get("shortname") or qt.get("longname") or sym
                ccy_code, ccy_sym = infer_currency(sym)
                yahoo_items.append(
                    {
                        "symbol": sym,
                        "name": name,
                        "exchange": infer_exchange(sym),
                        "type": qtype,
                        "currency_code": ccy_code,
                        "currency_symbol": ccy_sym,
                    }
                )
                seen.add(sym)
    except Exception:
        # Fallback to yf.Search if available
        try:
            s_obj = yf.Search(q, max_results=max(10, limit))
            for qt in getattr(s_obj, "quotes", []) or []:
                sym = str(qt.get("symbol", "")).upper()
                if not sym or sym in seen:
                    continue
                name = qt.get("shortname") or qt.get("longname") or sym
                ccy_code, ccy_sym = infer_currency(sym)
                yahoo_items.append(
                    {
                        "symbol": sym,
                        "name": name,
                        "exchange": infer_exchange(sym),
                        "type": str(qt.get("quoteType", "EQUITY")).upper(),
                        "currency_code": ccy_code,
                        "currency_symbol": ccy_sym,
                    }
                )
                seen.add(sym)
        except Exception as exc:
            logger.debug("Live symbol search offline/skipped: %s", exc)

    # Prioritize Indian NSE/BSE (₹) listings over US ADR duplicates while preserving relevance order
    def _yahoo_rank(pair: tuple[int, Dict[str, Any]]) -> tuple[int, int]:
        orig_idx, item = pair
        sym = item["symbol"]
        if sym == f"{q_upper}.NS" or sym == q_upper:
            return (0, orig_idx)
        if sym.endswith(".NS"):
            return (1, orig_idx)
        if sym.endswith(".BO"):
            return (2, orig_idx)
        if item["exchange"] == "INDIA":
            return (3, orig_idx)
        return (4, orig_idx)

    yahoo_items = [item for _, item in sorted(enumerate(yahoo_items), key=_yahoo_rank)]
    results.extend(yahoo_items)

    return results[:limit]


def resolve_ticker_query(query: str) -> str:
    """Resolve user input (company name or ticker) to the best matching Yahoo symbol."""
    q = query.strip()
    if not q:
        return "SPY"
    q_upper = q.upper()
    if q_upper in DIRECT_SHORTCUTS:
        return DIRECT_SHORTCUTS[q_upper]
    # If already an explicit exchange/index ticker (e.g. AAPL, ^GSPC, TCS.NS, BTC-USD)
    if "." in q_upper or q_upper.startswith("^") or "-" in q_upper or "=" in q_upper:
        return q_upper
    matches = search_market_symbols(q, limit=3)
    if matches:
        # Prefer exact symbol match if one exists
        exact = next((m for m in matches if m["symbol"].upper() == q_upper), None)
        return exact["symbol"] if exact else matches[0]["symbol"]
    return q_upper


_EXACT_US_FASTPATH = {
    "SPY", "QQQ", "NVDA", "AAPL", "MSFT", "TSLA", "GOOGL", "AMZN", "META",
    "AMD", "NFLX", "PLTR", "AVGO", "JPM", "V", "MA", "DIA", "IWM",
}


def normalize_ticker_input(ticker: str) -> str:
    """Zero-latency fast normalization for direct API endpoints while still resolving Indian & company aliases."""
    q = ticker.strip()
    if not q:
        return "SPY"
    t = q.upper()
    if t in DIRECT_SHORTCUTS:
        return DIRECT_SHORTCUTS[t]
    if t in _EXACT_US_FASTPATH or "." in t or t.startswith("^") or "-" in t or "=" in t:
        return t
    return resolve_ticker_query(t)
