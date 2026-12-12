from datetime import datetime, timezone
from typing import Any, Dict, List

from app.ml.data_pipeline import infer_exchange

ENTITY_METADATA: Dict[str, Dict[str, Any]] = {
    "NVDA": {"sector": "Semiconductors & AI Compute", "peers": ["AMD", "AVGO", "MSFT"], "commodities": ["HBM Memory Supply", "Data Center Power"]},
    "AAPL": {"sector": "Consumer Technology & Devices", "peers": ["MSFT", "GOOGL", "AMZN"], "commodities": ["Rare Earths", "Semiconductor Foundry"]},
    "MSFT": {"sector": "Enterprise Cloud & AI", "peers": ["AMZN", "GOOGL", "META"], "commodities": ["Data Center Energy"]},
    "TSLA": {"sector": "Electric Vehicles & Autonomy", "peers": ["BYD", "GM", "F"], "commodities": ["Lithium", "Battery Metals", "Crude Oil"]},
    "RELIANCE.NS": {"sector": "Energy, Telecom & Retail (India)", "peers": ["TCS.NS", "BHARTIARTL.NS", "ONGC.NS"], "commodities": ["Brent Crude Oil", "INR/USD"]},
    "TCS.NS": {"sector": "IT Services & Consulting (India)", "peers": ["INFY.NS", "WIPRO.NS", "HCLTECH.NS"], "commodities": ["USD/INR", "US Enterprise IT Spend"]},
    "HDFCBANK.NS": {"sector": "Private Banking & Credit (India)", "peers": ["ICICIBANK.NS", "SBIN.NS"], "commodities": ["RBI Repo Rate", "INR Liquidity"]},
    "INFY.NS": {"sector": "IT Services & Digital (India)", "peers": ["TCS.NS", "WIPRO.NS"], "commodities": ["USD/INR", "US Tech Capex"]},
}


def build_knowledge_graph(
    ticker: str,
    sensitivities: Dict[str, float],
    news_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Engine 7: Dynamic Financial Knowledge Graph.
    Maps Sector, Benchmark, Competitors, Macro Sensitivities (Rates, VIX), Commodities,
    and Live News Events with source attribution and effective date.
    """
    clean_ticker = ticker.upper().strip()
    exchange = infer_exchange(clean_ticker)
    meta = ENTITY_METADATA.get(
        clean_ticker,
        {
            "sector": "India Broad Market / Equities" if exchange == "INDIA" else "US Broad Market / Equities",
            "peers": ["^NSEI", "^BSESN"] if exchange == "INDIA" else ["SPY", "QQQ"],
            "commodities": ["Global Liquidity", "Crude Oil"],
        },
    )

    benchmark = "^NSEI" if exchange == "INDIA" else "SPY"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    edges: List[Dict[str, Any]] = [
        {"source": clean_ticker, "relation": "belongs_to", "target": meta["sector"], "confidence": 0.99, "evidence": "Exchange Sector Classification", "effective_date": today},
        {"source": clean_ticker, "relation": "benchmarked_against", "target": benchmark, "confidence": 0.95, "evidence": f"OLS Market Beta = {sensitivities.get('market_beta', 1.0)}", "effective_date": today},
        {"source": clean_ticker, "relation": "sensitive_to", "target": "US 10Y Treasury Yield (^TNX)", "confidence": 0.85, "evidence": f"OLS Rate Sensitivity = {sensitivities.get('rate_10y_sensitivity', 0.0)}", "effective_date": today},
        {"source": clean_ticker, "relation": "sensitive_to", "target": "VIX Volatility (^VIX)", "confidence": 0.88, "evidence": f"OLS VIX Sensitivity = {sensitivities.get('vix_sensitivity', 0.0)}", "effective_date": today},
    ]

    for peer in meta["peers"][:3]:
        edges.append({"source": clean_ticker, "relation": "competes_with", "target": peer, "confidence": 0.90, "evidence": "Sector Peer Registry", "effective_date": today})

    for comm in meta["commodities"][:2]:
        edges.append({"source": clean_ticker, "relation": "affected_by", "target": comm, "confidence": 0.80, "evidence": "Supply-Chain / Macro Factor Link", "effective_date": today})

    for hl in news_data.get("headlines", [])[:3]:
        edges.append({
            "source": clean_ticker,
            "relation": "reported_in",
            "target": hl["title"][:80] + ("..." if len(hl["title"]) > 80 else ""),
            "confidence": 0.75,
            "evidence": f"{hl['source']} ({hl['sentiment_label']})",
            "effective_date": hl.get("published_at") or today,
        })

    return {
        "root_entity": clean_ticker,
        "sector": meta["sector"],
        "benchmark": benchmark,
        "edge_count": len(edges),
        "edges": edges,
    }
