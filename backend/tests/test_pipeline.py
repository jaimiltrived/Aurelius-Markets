import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.ml.data_pipeline import _generate_synthetic_ohlcv, validate_ohlcv_integrity
from app.ml.drift import analyze_feature_drift
from app.ml.features import FEATURE_COLUMNS, FEATURE_METADATA, build_features
from app.ml.regimes import MarketRegimeDetector


def test_zero_lookahead_and_cross_market_leakage():
    """
    Audit P0 Test:
    1. Modifying future OHLCV rows AND future cross-asset series after T must never alter features <= T.
    2. Non-US exchanges (INDIA) must shift US cross-asset benchmarks by 1 session.
    """
    df_orig = _generate_synthetic_ohlcv("TEST_LEAK", days=300)
    spy_orig = _generate_synthetic_ohlcv("SPY_MOCK", days=300)["Close"]
    vix_orig = _generate_synthetic_ohlcv("VIX_MOCK", days=300)["Close"]

    df_pert = df_orig.copy()
    df_pert.iloc[-5:, df_pert.columns.get_loc("Close")] *= 3.5
    df_pert.iloc[-5:, df_pert.columns.get_loc("Volume")] *= 10.0

    spy_pert = spy_orig.copy()
    spy_pert.iloc[-5:] *= 2.8
    vix_pert = vix_orig.copy()
    vix_pert.iloc[-5:] *= 4.0

    feats_orig, _, _ = build_features(
        df_orig, cross_asset={"spy": spy_orig, "vix": vix_orig}, target_exchange="US"
    )
    feats_pert, _, _ = build_features(
        df_pert, cross_asset={"spy": spy_pert, "vix": vix_pert}, target_exchange="US"
    )

    cutoff_idx = feats_orig.index[-6]
    pd.testing.assert_frame_equal(
        feats_orig.loc[:cutoff_idx, FEATURE_COLUMNS],
        feats_pert.loc[:cutoff_idx, FEATURE_COLUMNS],
        atol=1e-12,
    )

    # Cross-market India shift check: changing day T's US SPY must NOT change day T's INDIA feature
    spy_today_pert = spy_orig.copy()
    spy_today_pert.iloc[-1] *= 3.0
    f_in_orig, _, _ = build_features(df_orig, cross_asset={"spy": spy_orig}, target_exchange="INDIA")
    f_in_pert, _, _ = build_features(df_orig, cross_asset={"spy": spy_today_pert}, target_exchange="INDIA")
    pd.testing.assert_frame_equal(
        f_in_orig[FEATURE_COLUMNS], f_in_pert[FEATURE_COLUMNS], atol=1e-12
    )


def test_ohlcv_data_integrity_and_feature_quality_gate():
    df = _generate_synthetic_ohlcv("TEST_QUAL", days=300)
    ok = validate_ohlcv_integrity(df)
    assert ok["passed"] is True

    bad = df.copy()
    bad.iloc[10, bad.columns.get_loc("High")] = bad.iloc[10, bad.columns.get_loc("Low")] - 5.0
    bad_res = validate_ohlcv_integrity(bad)
    assert bad_res["passed"] is False

    assert len(FEATURE_COLUMNS) == 24
    assert set(FEATURE_METADATA.keys()) == set(FEATURE_COLUMNS)
    feats, _, _ = build_features(df)
    assert not feats[FEATURE_COLUMNS].isna().any().any()
    assert np.isfinite(feats[FEATURE_COLUMNS].values).all()
    assert (feats[FEATURE_COLUMNS].std() > 0).sum() >= 15


def test_causal_hmm_no_future_leakage():
    """Audit P1 Test: HMM forward filter probabilities at <= T must be invariant to future changes > T."""
    df = _generate_synthetic_ohlcv("TEST_REGIME", days=400)
    feats, _, _ = build_features(df)
    det = MarketRegimeDetector(n_states=3).fit(feats.iloc[:250])

    feats_fut = feats.copy()
    feats_fut.iloc[-10:, feats_fut.columns.get_loc("vol_21d")] *= 5.0
    feats_fut.iloc[-10:, feats_fut.columns.get_loc("ret_5d")] -= 0.25

    lbl1, conf1 = det.predict_series(feats)
    lbl2, conf2 = det.predict_series(feats_fut)

    cutoff = feats.index[-11]
    assert (lbl1.loc[:cutoff] == lbl2.loc[:cutoff]).all()
    np.testing.assert_allclose(conf1.loc[:cutoff].values, conf2.loc[:cutoff].values, atol=1e-12)


def test_feature_drift_detector():
    df = _generate_synthetic_ohlcv("TEST_DRIFT", days=400)
    feats, _, _ = build_features(df)
    report = analyze_feature_drift(feats)
    assert report["overall_status"] in {"HEALTHY", "WARNING", "DRIFT_DETECTED"}
    assert len(report["features"]) == len(FEATURE_COLUMNS)
    assert 0.0 <= report["data_quality_score"] <= 100.0


def test_fastapi_and_mlops_endpoints():
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_pred = client.get("/api/v1/predictions/SPY")
        assert r_pred.status_code == 200
        data = r_pred.json()
        assert data["currency_code"] == "USD"
        assert data["currency_symbol"] == "$"
        assert 0.0 <= data["calibrated_probability"] <= 1.0
        assert data["integrity_passed"] is True
        assert data["shap_reconstruction_error"] < 1e-2
        assert data["model_components"] is not None
        assert "temporal_gru_prob" in data["model_components"]
        assert data["tomorrow_facts"] is not None
        tf = data["tomorrow_facts"]
        assert tf["bear_p10_price"] <= tf["expected_median_price"] <= tf["bull_p90_price"]
        assert tf["predicted_low_price"] <= tf["expected_median_price"] <= tf["predicted_high_price"]
        assert len(tf["bullish_reasons"]) >= 1
        assert len(tf["bearish_reasons"]) >= 1
        assert tf["atr_14_dollar"] >= 0.0
        assert len(data["top_drivers"]) > 0

        r_audit = client.get("/api/v1/audit?ticker=SPY")
        assert r_audit.status_code == 200
        assert len(r_audit.json()) >= 1

        r_tel = client.get("/api/v1/analytics/telemetry/SPY")
        assert r_tel.status_code == 200
        tel = r_tel.json()
        assert 0.0 <= tel["brier_score"] <= 1.0
        assert "logistic_regression" in tel["baseline_benchmarks"]

        r_bt = client.get("/api/v1/analytics/backtest/SPY")
        assert r_bt.status_code == 200
        assert len(r_bt.json()["equity_curve"]) > 0

        # MLOps Registry, Challenger & Rollback
        r_reg = client.get("/api/v1/mlops/registry/SPY")
        assert r_reg.status_code == 200
        assert any(item["stage"] == "CHAMPION" for item in r_reg.json())

        r_drift = client.get("/api/v1/mlops/drift/SPY")
        assert r_drift.status_code == 200
        assert len(r_drift.json()["features"]) == len(FEATURE_COLUMNS)

        # Llama Graph Study
        r_llama = client.post(
            "/api/v1/mlops/llama/analyze-graph",
            json={"ticker": "SPY", "question": "Summarize support and regime risk."},
        )
        assert r_llama.status_code == 200
        assert "analysis_markdown" in r_llama.json()
        assert "support_20d" in r_llama.json()["chart_geometry"]

        # 50Y Secular Study + News/Current Affairs + Book Logic + Tomorrow Best Synthesis
        r_deep = client.get("/api/v1/analytics/deep-intelligence/SPY")
        assert r_deep.status_code == 200
        deep = r_deep.json()
        assert len(deep["study_50y"]["chart_points"]) > 10
        assert len(deep["news_current_affairs"]["headlines"]) >= 1
        assert len(deep["book_logic"]["rules"]) == 4
        assert "final_verdict" in deep["best_tomorrow_synthesis"]

        # Indian Index Support (^NSEI) with cross-market US session lag & INR currency
        r_idx = client.get("/api/v1/predictions/%5ENSEI")
        assert r_idx.status_code == 200
        idx_data = r_idx.json()
        assert idx_data["ticker"] == "^NSEI"
        assert idx_data["exchange"] == "INDIA"
        assert idx_data["currency_code"] == "INR"
        assert idx_data["currency_symbol"] == "₹"
        assert idx_data["tomorrow_facts"]["event_risk_active"] is False

        # Market Screener (Top Trending, Volume Leaders, Gainers/Losers, Indices Pulse)
        r_scr = client.get("/api/v1/analytics/screener")
        assert r_scr.status_code == 200
        scr = r_scr.json()
        assert scr["total_scanned"] >= 10
        assert len(scr["indices_pulse"]) >= 3
        assert len(scr["top_trending"]) >= 5
        assert len(scr["volume_leaders"]) >= 5
        assert len(scr["top_gainers"]) >= 3
        assert any(s["currency_symbol"] == "₹" for s in scr["all_symbols"])
        assert any(s["currency_symbol"] == "$" for s in scr["all_symbols"])

        # QuantPulse v3.0 Terminal (Uncertainty, Quant Research, Risk, Strategy Lab, Knowledge Graph, Governance)
        r_v3 = client.get("/api/v1/v3/terminal/SPY")
        assert r_v3.status_code == 200
        v3 = r_v3.json()
        assert v3["uncertainty"]["conformal_low_price"] <= v3["uncertainty"]["conformal_high_price"]
        assert v3["risk_profile"]["var_95_daily_pct"] <= 0.0
        assert v3["risk_profile"]["expected_shortfall_95_pct"] <= v3["risk_profile"]["var_95_daily_pct"]
        assert len(v3["quant_research"]["correlations"]) >= 2
        assert v3["strategy_lab"]["monte_carlo"]["n_simulations"] == 500
        assert v3["knowledge_graph"]["edge_count"] >= 5
        assert len(v3["governance_log"]) >= 1

        r_stress = client.post(
            "/api/v1/v3/risk/stress-test",
            json={"ticker": "SPY", "index_shock_pct": -3.0, "vix_change_pct": 25.0, "rate_shock_pp": 0.25},
        )
        assert r_stress.status_code == 200
        assert "estimated_return_pct" in r_stress.json()

        # Smart Search & Model Overview Hub
        r_search = client.get("/api/v1/analytics/search?q=reliance")
        assert r_search.status_code == 200
        search_data = r_search.json()
        assert search_data["resolved_ticker"] == "RELIANCE.NS"
        assert any(
            item["symbol"] == "RELIANCE.NS" and item["currency_symbol"] == "₹"
            for item in search_data["results"]
        )

        r_nifty = client.get("/api/v1/analytics/search?q=nifty")
        assert r_nifty.status_code == 200
        assert r_nifty.json()["resolved_ticker"] == "^NSEI"

        r_nifty_it = client.get("/api/v1/analytics/search?q=nifty%20it")
        assert r_nifty_it.status_code == 200
        assert r_nifty_it.json()["resolved_ticker"] == "^CNXIT"
        assert r_nifty_it.json()["results"][0]["currency_symbol"] == "₹"

        for indian_q, expected_sym in [("bel", "BEL.NS"), ("hal", "HAL.NS"), ("dr reddy", "DRREDDY.NS")]:
            r_ind = client.get(f"/api/v1/analytics/search?q={indian_q}")
            assert r_ind.status_code == 200
            assert r_ind.json()["resolved_ticker"] == expected_sym
            assert r_ind.json()["results"][0]["currency_symbol"] == "₹"

        # Direct API bare-alias resolution & Tomorrow Risk/Reward + Pivot Point
        r_direct_ind = client.get("/api/v1/predictions/reliance")
        assert r_direct_ind.status_code == 200
        d_ind = r_direct_ind.json()
        assert d_ind["ticker"] == "RELIANCE.NS"
        assert d_ind["currency_symbol"] == "₹"
        assert "risk_reward_ratio" in d_ind["tomorrow_facts"]
        assert d_ind["tomorrow_facts"]["pivot_point"] > 0

        # Head-to-head Asset Comparator
        r_cmp = client.get("/api/v1/analytics/compare?ticker_a=SPY&ticker_b=QQQ&days=120")
        assert r_cmp.status_code == 200
        cmp_data = r_cmp.json()
        assert cmp_data["bars"] >= 30
        assert len(cmp_data["series"]) == cmp_data["bars"]
        assert -1.0 <= cmp_data["correlation_full"] <= 1.0

        r_overview = client.get("/api/v1/mlops/models/overview?exchange=ALL")
        assert r_overview.status_code == 200
        assert isinstance(r_overview.json(), list)


def test_short_history_arbitrary_ticker(monkeypatch, tmp_path):
    """Ensure newly listed / shorter-history arbitrary tickers (~90 bars) train and predict cleanly."""
    import numpy as np
    import pandas as pd
    from app.ml import data_pipeline, models

    monkeypatch.setattr(data_pipeline, "CACHE_DIR", tmp_path / "cache")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(models, "ARTIFACTS_DIR", tmp_path / "artifacts")
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    dates = pd.bdate_range(end="2026-12-11", periods=90)
    close = 100.0 + np.cumsum(rng.normal(0.1, 1.5, size=90))
    short_df = pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.015,
            "Low": close * 0.985,
            "Close": close,
            "Volume": rng.integers(100_000, 500_000, size=90),
        },
        index=dates,
    )

    def _fake_download(ticker, *args, **kwargs):
        if ticker == "NEWIPO.NS":
            return short_df.copy()
        return pd.DataFrame()

    monkeypatch.setattr(data_pipeline.yf, "download", _fake_download)

    res = models.generate_live_prediction("NEWIPO.NS", force_retrain=True)
    assert res["ticker"] == "NEWIPO.NS"
    assert res["exchange"] == "INDIA"
    assert res["currency_symbol"] == "₹"
    assert 0.0 <= res["calibrated_probability"] <= 1.0
    facts = res["tomorrow_facts"]
    assert facts["predicted_low_price"] <= facts["expected_median_price"] <= facts["predicted_high_price"]


def test_calibrator_no_collapse_and_active_backtest():
    """Verify calibrator never collapses probabilities to a constant scalar and backtest executes trades."""
    import numpy as np
    import pandas as pd
    from app.ml.calibration import ProbabilityCalibrator, compute_calibration_curve, compute_psi
    from app.ml.backtest import run_walk_forward_backtest
    from app.ml.models import TrainedModelBundle

    rng = np.random.default_rng(123)
    raw = rng.uniform(0.32, 0.68, size=300)
    # Weak noisy signal around 47% base rate (typical volatile equity)
    probs_true = np.clip(0.47 + (raw - 0.50) * 0.25, 0.1, 0.9)
    y = rng.binomial(1, probs_true)

    cal = ProbabilityCalibrator().fit(raw[:180], y[:180])
    out = cal.transform(raw)
    assert float(np.std(out)) >= 0.025
    curve = compute_calibration_curve(y, out, n_bins=8)
    assert len(curve) >= 4
    psi = compute_psi(out[:150], out[150:])
    assert psi >= 0.0

    # Even if calibrated probabilities mostly sit around ~0.46-0.52, causal conviction sizing trades actively
    oof_df = pd.DataFrame({
        "date": pd.bdate_range("2025-01-01", periods=120),
        "calibrated_prob": np.linspace(0.44, 0.52, 120),
        "y_true": rng.binomial(1, 0.5, size=120),
        "next_return": rng.normal(0.001, 0.015, size=120),
        "regime": ["Low-Vol Bullish"] * 120,
    })
    bundle = TrainedModelBundle(
        ticker="TEST.NS",
        model_version="v_test",
        dataset_hash="h",
        config_hash="c",
        config={},
        xgb_model=None,
        hgb_model=None,
        gru_model=None,
        calibrator=cal,
        regime_detector=None,
        oof_df=oof_df,
        metrics={"brier_score": 0.24, "roc_auc": 0.52, "accuracy": 0.52, "log_loss": 0.69, "ece_score": 0.02, "mce_score": 0.04},
        calibration_curve=curve,
        psi_score=psi,
    )
    bt = run_walk_forward_backtest(bundle, long_threshold=0.53)
    assert bt["total_trades"] > 0
    assert bt["total_return_pct"] != 0.0 or bt["sharpe_ratio"] != 0.0
