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


def test_p0_synthetic_provenance_cannot_masquerade_as_real_or_pass_gate(monkeypatch, tmp_path):
    """
    P0 Audit Regression Test:
    1. Synthetic fallback data must NEVER be cached as real market data ('parquet_cache').
    2. Repeated calls for an unavailable symbol must preserve data_source='synthetic_fallback'
       and integrity_passed=False.
    3. Live prediction must strictly abstain when data_source is 'synthetic_fallback'.
    4. Full dataset hash changes if early historical rows change, and raw pre-repair OHLCV
       warnings are preserved even after structural repair.
    """
    from app.ml import data_pipeline, models

    monkeypatch.setattr(data_pipeline, "CACHE_DIR", tmp_path / "cache")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(models, "ARTIFACTS_DIR", tmp_path / "artifacts")
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(data_pipeline.yf, "download", lambda *args, **kwargs: pd.DataFrame())

    df1, hash1, snap1 = data_pipeline.fetch_market_data_with_meta("SYNTH_ONLY_TEST", period="5y")
    assert snap1.data_source == "synthetic_fallback"
    assert snap1.integrity_passed is False
    assert not (tmp_path / "cache" / "SYNTH_ONLY_TEST_5y.parquet").exists()

    # Subsequent call must STILL identify as synthetic_fallback, never parquet_cache
    _, hash2, snap2 = data_pipeline.fetch_market_data_with_meta("SYNTH_ONLY_TEST", period="5y")
    assert snap2.data_source == "synthetic_fallback"
    assert snap2.integrity_passed is False
    assert hash1 == hash2

    pred = models.generate_live_prediction("SYNTH_ONLY_TEST", force_retrain=True)
    assert pred["data_source"] == "synthetic_fallback"
    assert pred["confidence_tier"] == "ABSTAIN"
    assert "SYNTHETIC" in pred["signal_label"]

    # Raw pre-repair defect preservation + full dataset hash check
    raw_bad = _generate_synthetic_ohlcv("RAW_FIX", days=180)
    raw_bad.iloc[5, raw_bad.columns.get_loc("High")] = raw_bad.iloc[5, raw_bad.columns.get_loc("Low")] - 2.0
    monkeypatch.setattr(data_pipeline.yf, "download", lambda ticker, *args, **kwargs: raw_bad.copy() if ticker == "RAW_FIX" else pd.DataFrame())
    df_a, h_a, snap_a = data_pipeline.fetch_market_data_with_meta("RAW_FIX", period="5y", force_refresh=True)
    assert snap_a.data_source == "yahoo_finance_live"
    assert any("High < Low" in w for w in snap_a.raw_integrity_warnings)

    raw_early_mod = raw_bad.copy()
    raw_early_mod.iloc[10, raw_early_mod.columns.get_loc("Close")] *= 1.15
    monkeypatch.setattr(data_pipeline.yf, "download", lambda ticker, *args, **kwargs: raw_early_mod.copy() if ticker == "RAW_FIX" else pd.DataFrame())
    _, h_b, _ = data_pipeline.fetch_market_data_with_meta("RAW_FIX", period="5y", force_refresh=True)
    assert h_a != h_b


def test_p0_chronological_calibration_future_label_invariance(monkeypatch, tmp_path):
    """
    P0 Audit Regression Test:
    Modifying future observations/labels in the later out-of-sample tail must NEVER alter
    earlier calibrated probabilities or the prefix-fitted calibrator parameters.
    """
    from app.ml import data_pipeline, models

    monkeypatch.setattr(data_pipeline, "CACHE_DIR", tmp_path / "cache")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(models, "ARTIFACTS_DIR", tmp_path / "artifacts")
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)

    base_df = _generate_synthetic_ohlcv("CAL_LEAK", days=450)
    pert_df = base_df.copy()
    # Perturb the final 25 sessions dramatically (changes future returns & y_true labels in tail fold)
    for idx_offset in range(-25, 0, 2):
        pert_df.iloc[idx_offset, pert_df.columns.get_loc("Close")] *= 1.35
    for idx_offset in range(-24, 0, 2):
        pert_df.iloc[idx_offset, pert_df.columns.get_loc("Close")] *= 0.72
    pert_df["High"] = np.maximum.reduce([pert_df["Open"], pert_df["Close"], pert_df["High"]])
    pert_df["Low"] = np.minimum.reduce([pert_df["Open"], pert_df["Close"], pert_df["Low"]])

    monkeypatch.setattr(data_pipeline.yf, "download", lambda t, *args, **kwargs: base_df.copy() if t == "CAL_LEAK" else pd.DataFrame())
    b1 = models.train_walk_forward_bundle("CAL_LEAK", force_retrain=True)

    monkeypatch.setattr(data_pipeline.yf, "download", lambda t, *args, **kwargs: pert_df.copy() if t == "CAL_LEAK" else pd.DataFrame())
    b2 = models.train_walk_forward_bundle("CAL_LEAK", force_retrain=True)

    # All OOF predictions strictly before the perturbed final 25 sessions must remain identical
    cutoff_dt = base_df.index[-30]
    oof1 = b1.oof_df.loc[b1.oof_df["date"] <= cutoff_dt]
    oof2 = b2.oof_df.loc[b2.oof_df["date"] <= cutoff_dt]
    assert len(oof1) >= 50
    assert len(oof1) == len(oof2)
    np.testing.assert_allclose(oof1["raw_prob"].values, oof2["raw_prob"].values, atol=1e-12)
    np.testing.assert_allclose(oof1["calibrated_prob"].values, oof2["calibrated_prob"].values, atol=1e-12)
    assert "next_open_to_close" in b1.oof_df.columns
    assert "target_hurdle" in b1.oof_df.columns


def test_p1_api_auth_rbac_and_promotion_gates():
    """Verify mutation endpoints require valid API key + authorized role and promotion enforces quality gates."""
    from app.core.config import settings
    from app.core.database import SessionLocal, init_db
    from app.models.db_models import GovernanceEvent, ModelRegistryEntry

    init_db()
    valid_hdrs = {"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "mlops_operator"}
    viewer_hdrs = {"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "viewer"}
    admin_hdrs = {"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "admin"}

    db = SessionLocal()
    test_ticker = "GATE_AUDIT_TEST"
    bad_id = ""
    try:
        db.query(GovernanceEvent).filter(GovernanceEvent.ticker == test_ticker).delete()
        db.query(ModelRegistryEntry).filter(ModelRegistryEntry.ticker == test_ticker).delete()
        champ = ModelRegistryEntry(
            ticker=test_ticker,
            model_version="v-champ",
            stage="CHAMPION",
            dataset_hash="h1",
            config_hash="c1",
            config_json="{}",
            artifact_path="none",
            brier_score=0.22,
            ece_score=0.02,
            log_loss=0.65,
            roc_auc=0.58,
            accuracy=0.56,
            psi_score=0.05,
        )
        bad_challenger = ModelRegistryEntry(
            ticker=test_ticker,
            model_version="v-bad-drift",
            stage="CHALLENGER",
            dataset_hash="h2",
            config_hash="c2",
            config_json="{}",
            artifact_path="none",
            brier_score=0.31,
            ece_score=0.18,
            log_loss=0.79,
            roc_auc=0.41,
            accuracy=0.44,
            psi_score=0.39,
        )
        db.add(champ)
        db.add(bad_challenger)
        db.commit()
        db.refresh(bad_challenger)
        bad_id = bad_challenger.version_id
    finally:
        db.close()

    try:
        with TestClient(app) as client:
            # 1. Missing/invalid key -> 401
            assert client.post("/api/v1/audit/settle").status_code == 401
            assert client.post(f"/api/v1/mlops/promote/{bad_id}").status_code == 401
            assert client.post(f"/api/v1/mlops/rollback/{test_ticker}").status_code == 401
            assert client.post(f"/api/v1/predictions/{test_ticker}/retrain").status_code == 401

            # 2. Read-only role -> 403
            assert client.post("/api/v1/audit/settle", headers=viewer_hdrs).status_code == 403
            assert client.post(f"/api/v1/mlops/promote/{bad_id}", headers=viewer_hdrs).status_code == 403

            # 3. Promotion gate blocks degraded/drifted Challenger -> 422
            r_gate = client.post(f"/api/v1/mlops/promote/{bad_id}", headers=valid_hdrs)
            assert r_gate.status_code == 422

            # 4. Non-admin cannot override gate -> 403
            r_op_ov = client.post(
                f"/api/v1/mlops/promote/{bad_id}?override_gate=true&override_reason=emergency+test",
                headers=valid_hdrs,
            )
            assert r_op_ov.status_code == 403

            # 5. Admin override works with rationale & rollback restores Champion cleanly
            r_adm_ov = client.post(
                f"/api/v1/mlops/promote/{bad_id}?override_gate=true&override_reason=verified+audit+override",
                headers=admin_hdrs,
            )
            assert r_adm_ov.status_code == 200
            assert r_adm_ov.json()["stage"] == "CHAMPION"

            r_rb = client.post(f"/api/v1/mlops/rollback/{test_ticker}", headers=valid_hdrs)
            assert r_rb.status_code == 200
            assert r_rb.json()["model_version"] == "v-champ"
    finally:
        db = SessionLocal()
        try:
            db.query(GovernanceEvent).filter(GovernanceEvent.ticker == test_ticker).delete()
            db.query(ModelRegistryEntry).filter(ModelRegistryEntry.ticker == test_ticker).delete()
            db.commit()
        finally:
            db.close()


def test_milestone7_audit_retries_pit_rollback_and_concurrency(monkeypatch, tmp_path):
    """
    Milestone 7 Production Readiness Audit Regression Suite:
    1) Provider retry/backoff recovers from 429/503 transient errors and fails safely to None without synthetic fabrication.
    2) BLS First-Friday unemployment schedule & CPI mid-month release calendar align accurately; provider disclosures preserved.
    3) Database migrations upgrade -> rollback_last_migration -> re-upgrade safely.
    4) Concurrent cache persistence via atomic replace produces uncorrupted Parquet + JSON provenance.
    """
    from concurrent.futures import ThreadPoolExecutor
    import json
    from sqlalchemy import create_engine, inspect as sa_inspect
    from app.core.migrations import get_applied_migrations, rollback_last_migration, run_migrations
    from app.ml import data_pipeline, data_providers

    # 1. HTTP Retry/Backoff test (429 -> 503 -> 200) and persistent outage -> None
    calls = {"n": 0}

    class _RetryResp:
        def __init__(self, code: int, txt: str = ""):
            self.status_code = code
            self.text = txt

        def raise_for_status(self):
            if self.status_code >= 400:
                import httpx
                req = httpx.Request("GET", "https://example.test")
                raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=req, response=self)

    class _RetryClient:
        def __init__(self, mode="recover"):
            self.mode = mode

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            calls["n"] += 1
            if self.mode == "down":
                return _RetryResp(503)
            if calls["n"] == 1:
                return _RetryResp(429)
            if calls["n"] == 2:
                return _RetryResp(503)
            return _RetryResp(200, "OK")

    monkeypatch.setattr(data_providers.time, "sleep", lambda s: None)
    monkeypatch.setattr(data_providers.httpx, "Client", _RetryClient(mode="recover"))
    r_ok = data_providers._http_get_with_retry("https://example.test")
    assert r_ok is not None and calls["n"] == 3

    monkeypatch.setattr(data_providers.httpx, "Client", _RetryClient(mode="down"))
    assert data_providers._http_get_with_retry("https://example.test") is None

    # 2. Release calendars & explicit provider limitation disclosures
    assert data_providers.compute_macro_release_date("2024-12-01", "BLS_CPI_MIDMONTH", 13) == pd.Timestamp("2025-01-13")
    assert data_providers.compute_macro_release_date("2024-12-01", "BLS_FIRST_FRIDAY", 7) == pd.Timestamp("2025-01-03")
    health = {p["provider_id"]: p for p in data_providers.check_all_providers_health()}
    assert "not executable" in health["frankfurter_fx"]["limitation"].lower()
    assert "alfred" in health["fred_macro"]["limitation"].lower()

    # 3. Migration upgrade + rollback + re-upgrade
    eng = create_engine(f"sqlite:///{(tmp_path / 'mig_rb.db').as_posix()}", future=True)
    run_migrations(eng)
    assert "pit_fundamental_records" in sa_inspect(eng).get_table_names()
    rolled = rollback_last_migration(eng)
    assert rolled == "0008_pit_alpha_intelligence"
    assert "pit_fundamental_records" not in sa_inspect(eng).get_table_names()
    assert [m["version"] for m in get_applied_migrations(eng)] == [
        "0001_initial_schema",
        "0002_registry_and_audit_indices",
        "0003_universal_forecast_store",
        "0004_ai_research_sessions",
        "0005_data_observatory",
        "0006_institutional_backtests",
        "0007_global_equity_benchmarks",
    ]
    assert run_migrations(eng) == ["0008_pit_alpha_intelligence"]
    assert "pit_fundamental_records" in sa_inspect(eng).get_table_names()
    eng.dispose()

    # 4. Concurrent atomic cache persistence safety
    pq = tmp_path / "CONC_5y.parquet"
    meta_p = pq.with_suffix(".meta.json")
    sample_df = _generate_synthetic_ohlcv("CONC_TEST", days=90)

    def _write_worker(i: int):
        with data_pipeline._get_symbol_lock("CONC_TEST"):
            data_pipeline._atomic_persist_cache(
                pq,
                meta_p,
                sample_df,
                {"worker": i, "synthetic": False, "data_source": "test_atomic"},
            )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_write_worker, range(12)))

    loaded_df = pd.read_parquet(pq)
    loaded_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert len(loaded_df) == 90
    assert loaded_meta["data_source"] == "test_atomic"


def test_p1_p2_hmm_labeling_migrations_and_hurdle_framing(tmp_path):
    """
    Verify:
    1) HMM high-volatility positive-drift regime is NOT mislabeled Bearish, and posterior carries forward.
    2) Versioned schema migrations track applied versions in schema_migrations.
    3) Prediction response exposes hurdle breakdown and strictly monotonic quantile/range bounds.
    4) 50Y & news research expose fallback/PIT disclosures.
    """
    from sqlalchemy import create_engine
    from app.core.migrations import get_applied_migrations, run_migrations
    from app.ml import market_intelligence

    # 1. HMM positive drift high-vol + posterior carry-forward
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-03", periods=300, freq="B")
    ret_5d = np.concatenate([rng.normal(0.001, 0.004, 150), rng.normal(0.025, 0.015, 150)])
    vol_21d = np.concatenate([np.full(150, 0.10) + rng.normal(0, 0.01, 150), np.full(150, 0.42) + rng.normal(0, 0.02, 150)])
    park = vol_21d * 0.9
    feats_hmm = pd.DataFrame(
        {"ret_5d": ret_5d, "ret_21d": ret_5d * 2.0, "vol_21d": vol_21d, "parkinson_vol_10d": park},
        index=idx,
    )

    det = MarketRegimeDetector(n_states=3).fit(feats_hmm.iloc[:240])
    assert det.last_train_posterior_ is not None
    assert "High-Vol Bullish" in det.state_label_map.values()
    assert "High-Vol Bearish" not in det.state_label_map.values()
    desc = det.describe_latest(feats_hmm.iloc[240:])
    assert abs(sum(desc["probabilities"].values()) - 1.0) < 0.02

    # 2. Versioned schema migrations on isolated SQLite engine
    eng = create_engine(f"sqlite:///{(tmp_path / 'migrated.db').as_posix()}", future=True)
    applied_first = run_migrations(eng)
    assert applied_first == [
        "0001_initial_schema",
        "0002_registry_and_audit_indices",
        "0003_universal_forecast_store",
        "0004_ai_research_sessions",
        "0005_data_observatory",
        "0006_institutional_backtests",
        "0007_global_equity_benchmarks",
        "0008_pit_alpha_intelligence",
    ]
    assert run_migrations(eng) == []
    assert len(get_applied_migrations(eng)) == 8
    eng.dispose()

    # 3. Hurdle framing & monotonic quantiles via API
    with TestClient(app) as client:
        pred = client.get("/api/v1/predictions/SPY").json()
        assert pred["prob_exceed_hurdle"] == pred["calibrated_probability"]
        assert abs(pred["prob_exceed_hurdle"] + pred["prob_below_or_flat"] - 1.0) <= 1e-3
        assert pred["target_hurdle_pct"] >= 0.05
        tf = pred["tomorrow_facts"]
        assert (
            tf["predicted_low_price"]
            <= tf["bear_p10_price"]
            <= tf["expected_median_price"]
            <= tf["bull_p90_price"]
            <= tf["predicted_high_price"]
        )

    # 4. News PIT disclosure & 50Y fallback fields
    _, study = market_intelligence.fetch_50y_history("SPY")
    assert "is_5y_fallback" in study
    assert "coverage_disclosure" in study
    news = market_intelligence.fetch_news_and_current_affairs("SPY")
    assert "point_in_time_warning" in news
    assert len(news["point_in_time_warning"]) > 10


def test_milestone2_research_lab_and_reports():
    """
    Verify Milestone 2 Research Lab:
    1) /v3/terminal/{ticker} includes model_comparison and regime_breakdown while keeping legacy keys.
    2) /v3/research/lab/{ticker} exposes reproducible provenance, cost assumptions, and scientific disclosure.
    3) /v3/research/report/{ticker} exports valid downloadable JSON & Markdown reports.
    4) /v3/research/leaderboard returns Champion validation ranking.
    """
    from app.core.config import settings

    with TestClient(app) as client:
        r_term = client.get("/api/v1/v3/terminal/SPY")
        assert r_term.status_code == 200
        term = r_term.json()
        assert len(term["model_comparison"]) >= 5
        assert len(term["regime_breakdown"]) >= 1
        assert any(m["model"] == "Logistic Regression" for m in term["model_comparison"])

        r_lab = client.get("/api/v1/v3/research/lab/SPY")
        assert r_lab.status_code == 200
        lab = r_lab.json()
        assert lab["provenance"]["dataset_hash"]
        assert lab["execution_assumptions"]["total_roundtrip_cost_bps"] >= 7.0
        assert "scientific_disclosure" in lab

        r_json = client.get("/api/v1/v3/research/report/SPY?format=json&download=true")
        assert r_json.status_code == 200
        assert "attachment" in r_json.headers.get("content-disposition", "")
        assert r_json.json()["ticker"] == "SPY"

        r_md = client.get("/api/v1/v3/research/report/SPY?format=markdown&download=true")
        assert r_md.status_code == 200
        assert "text/markdown" in r_md.headers.get("content-type", "")
        assert "# Aurelius Markets — Quantitative Research Report (SPY)" in r_md.text
        assert "Out-of-Sample Performance by HMM Market Regime" in r_md.text

        r_lb = client.get("/api/v1/v3/research/leaderboard")
        assert r_lb.status_code == 200
        lb = r_lb.json()
        assert lb["total_models"] >= 1
        briers = [row["brier_score"] for row in lb["leaderboard"]]
        assert briers == sorted(briers)


def test_milestone3_multi_asset_portfolio_risk(monkeypatch, tmp_path):
    """
    Verify Milestone 3 Audited Multi-Asset Portfolio Risk Engine:
    1) Positive-loss VaR/CVaR convention strictly satisfies CVaR_loss >= VaR_loss and exact Gaussian values.
    2) Exact Euler risk decomposition sum(PCR_i) == 100% and sum(CR_i) == portfolio_vol.
    3) Covariance symmetry, positive semidefiniteness (min_eigenvalue >= -1e-10), correlation unit diagonal.
    4) Point-in-time base-currency FX conversion distinguishes LOCAL vs FX-converted USD/INR volatility.
    5) Custom stress shock injection and invalid request rejection (422).
    """
    from app.ml import data_pipeline, portfolio_risk

    # Exact Gaussian positive-loss VaR / CVaR check on N(0, 0.01^2)
    v95_ret, cv95_ret = portfolio_risk._parametric_var_cvar(0.0, 0.01, 0.95)
    assert abs((-v95_ret * 100.0) - 1.6449) < 0.01
    assert abs((-cv95_ret * 100.0) - 2.0627) < 0.01
    assert (-cv95_ret) > (-v95_ret)

    rng = np.random.default_rng(123)
    sample_rets = rng.normal(0.0, 0.015, size=5000)
    hv95, hcv95 = portfolio_risk._historical_var_cvar(sample_rets, 0.95)
    assert (-hcv95) >= (-hv95)

    with TestClient(app) as client:
        r_port = client.post(
            "/api/v1/v3/portfolio/risk",
            json={
                "holdings": [
                    {"ticker": "SPY", "weight": 40},
                    {"ticker": "QQQ", "weight": 30},
                    {"ticker": "RELIANCE.NS", "weight": 30},
                ],
                "lookback_days": 252,
                "base_currency": "USD",
                "index_shock_pct": -4.0,
                "vix_change_pct": 30.0,
                "rate_shock_pp": 0.25,
            },
        )
        assert r_port.status_code == 200
        data = r_port.json()
        s = data["summary"]
        holdings = data["holdings"]

        assert len(holdings) == 3
        assert data["covariance_psd_valid"] is True
        assert data["loss_convention"] == "positive_loss_and_signed_return"
        assert abs(sum(h["weight_pct"] for h in holdings) - 100.0) < 0.1
        # Exact Euler decomposition identity
        assert abs(sum(h["risk_contribution_pct"] for h in holdings) - 100.0) < 0.1
        assert abs(sum(h["euler_risk_contribution_ann_pct"] for h in holdings) - s["annualized_volatility_pct"]) < 0.05

        # Positive-loss convention: CVaR_loss >= VaR_loss and 99% >= 95%
        assert s["historical_cvar_95_loss_pct"] >= s["historical_var_95_loss_pct"]
        assert s["historical_cvar_99_loss_pct"] >= s["historical_var_99_loss_pct"]
        assert s["historical_var_99_loss_pct"] >= s["historical_var_95_loss_pct"]
        assert s["parametric_cvar_95_loss_pct"] > s["parametric_var_95_loss_pct"]
        assert s["parametric_cvar_99_loss_pct"] > s["parametric_var_99_loss_pct"]
        assert s["diversification_ratio"] >= 0.99

        # Correlation matrix symmetry & diagonal == 1.0
        corr = data["correlation_matrix"]
        for i in range(3):
            assert abs(corr[i][i] - 1.0) < 1e-3
            for j in range(3):
                assert abs(corr[i][j] - corr[j][i]) < 1e-3

        # Cross-market FX exposure
        ccys = {e["name"]: e["weight_pct"] for e in data["exposures"]["by_currency"]}
        assert abs(ccys["USD"] - 70.0) < 0.1
        assert abs(ccys["INR"] - 30.0) < 0.1
        assert data["stress_tests"][0]["scenario"] == "Custom Scenario Shock"

        # Validation error for non-positive weights
        r_bad = client.post(
            "/api/v1/v3/portfolio/risk",
            json={"holdings": [{"ticker": "SPY", "weight": 0.0}]},
        )
        assert r_bad.status_code == 422

    # Base-currency FX conversion verification on synthetic INR asset + live FX rate mock
    monkeypatch.setattr(data_pipeline, "CACHE_DIR", tmp_path / "fx_cache")
    (tmp_path / "fx_cache").mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2025-01-01", periods=140)
    asset_inr = pd.DataFrame(
        {"Open": 1000.0, "High": 1010.0, "Low": 990.0, "Close": 1000.0 * (1.001 ** np.arange(140)), "Volume": 100000},
        index=dates,
    )
    # Volatile USD/INR exchange rate moving +-1% daily -> should raise USD-converted volatility cleanly
    fx_steps = np.where(np.arange(140) % 2 == 0, 84.0, 86.0)
    usdinr_df = pd.DataFrame(
        {"Open": fx_steps, "High": fx_steps * 1.002, "Low": fx_steps * 0.998, "Close": fx_steps, "Volume": 0},
        index=dates,
    )

    def _mock_dl(ticker, *args, **kwargs):
        if ticker == "MOCKINF.NS":
            return asset_inr.copy()
        if ticker == "USDINR=X":
            return usdinr_df.copy()
        return pd.DataFrame()

    monkeypatch.setattr(data_pipeline.yf, "download", _mock_dl)
    res_local = portfolio_risk.compute_portfolio_risk([{"ticker": "MOCKINF.NS", "weight": 100}], lookback_days=100, base_currency="LOCAL")
    res_usd = portfolio_risk.compute_portfolio_risk([{"ticker": "MOCKINF.NS", "weight": 100}], lookback_days=100, base_currency="USD")
    assert res_usd["fx_conversion_applied"] is True
    assert res_usd["summary"]["annualized_volatility_pct"] > res_local["summary"]["annualized_volatility_pct"]


def test_milestone4_universal_adapters_calendars_and_garch():
    """
    Verify Part B Universal Asset Adapter Registry & GARCH(1,1) multi-step scaling:
    - All 7 asset classes resolve with accurate calendars, timezones, and treatment notes.
    - Crypto 24x7 targets advance calendar days (including weekends), Equities skip weekends.
    - GARCH(1,1) multi-step forecast mean-reverts rather than trivially multiplying 1D vol by H.
    """
    from app.ml.asset_adapters import adapter_target_utc, resolve_universal_adapter
    from app.ml.universal_forecast import fit_garch11_and_forecast

    samples = [
        ("SPY", "equity", "USD", "MON_FRI_SESSION"),
        ("NIFTY", "index", "INR", "MON_FRI_SESSION"),
        ("USD/INR", "forex", "INR", "FX_24X5"),
        ("GOLD", "commodity", "USD", "MON_FRI_SESSION"),
        ("BTC", "crypto", "USD", "CRYPTO_24X7"),
        ("US10Y", "fixed_income", "USD", "MON_FRI_SESSION"),
        ("INFLATION", "macro", "USD", "MON_FRI_SESSION"),
    ]
    for query, exp_cls, exp_ccy, exp_cal in samples:
        spec = resolve_universal_adapter(query)
        assert spec.asset_class == exp_cls
        assert spec.quote_currency == exp_ccy
        assert spec.trading_calendar == exp_cal

    # Friday 2026-12-11: Crypto +1D hits Saturday 2026-12-12; Equity +1D hits Monday 2026-12-14
    btc_spec = resolve_universal_adapter("BTC-USD")
    spy_spec = resolve_universal_adapter("SPY")
    assert adapter_target_utc("2026-12-11", 1, btc_spec).strftime("%Y-%m-%d") == "2026-12-12"
    assert adapter_target_utc("2026-12-11", 1, spy_spec).strftime("%Y-%m-%d") == "2026-12-14"

    rng = np.random.default_rng(7)
    r_series = rng.normal(0.0, 0.012, size=400)
    g1 = fit_garch11_and_forecast(r_series, horizon_sessions=1)
    g21 = fit_garch11_and_forecast(r_series, horizon_sessions=21)
    assert g21.horizon_vol_pct > g1.horizon_vol_pct
    assert g21.horizon_vol_pct < g1.horizon_vol_pct * 21.0


def test_milestone4_multi_horizon_leakage_missing_data_and_eval_store(monkeypatch, tmp_path):
    """
    Verify Parts C, D, E, F:
    1) Independent multi-horizon forecast API runs on SPY (1D..1Y) and stores into Evaluation Store.
    2) Insufficient history abstains cleanly on longer horizons (6M, 1Y) rather than extrapolating.
    3) Synthetic fallback data forces abstention across horizons.
    4) Feature causality holds when tail future bars are perturbed.
    5) /universal/evaluations returns summary and /universal/settle enforces RBAC auth.
    """
    from app.core.config import settings
    from app.ml import data_pipeline
    from app.ml.asset_adapters import resolve_universal_adapter
    from app.ml.universal_forecast import build_universal_features, generate_universal_multi_horizon_forecast

    # 1. Causality check on universal features under future tail perturbation
    base_df = _generate_synthetic_ohlcv("UNIV_LEAK", days=350)
    pert_df = base_df.copy()
    pert_df.iloc[-15:, pert_df.columns.get_loc("Close")] *= 1.4
    pert_df["High"] = np.maximum.reduce([pert_df["Open"], pert_df["Close"], pert_df["High"]])
    pert_df["Low"] = np.minimum.reduce([pert_df["Open"], pert_df["Close"], pert_df["Low"]])
    spec_eq = resolve_universal_adapter("SPY")
    f1 = build_universal_features(base_df, spec_eq, cross_asset={})
    f2 = build_universal_features(pert_df, spec_eq, cross_asset={})
    cutoff = base_df.index[-16]
    pd.testing.assert_frame_equal(f1.loc[:cutoff].dropna(), f2.loc[:cutoff].dropna())

    # 2. End-to-end API + Forecast Evaluation Store + RBAC settle on real cached SPY
    with TestClient(app) as client:
        r_ad = client.get("/api/v1/universal/adapters")
        assert r_ad.status_code == 200
        assert len(r_ad.json()["asset_classes"]) == 7

        r_fc = client.get("/api/v1/universal/forecast/SPY?horizons=1D,5D,1M,3M,6M,1Y")
        assert r_fc.status_code == 200
        fc = r_fc.json()
        assert fc["instrument"]["asset_class"] == "equity"
        assert len(fc["horizons"]) == 6
        for hz in fc["horizons"]:
            if hz["supported"]:
                assert abs(hz["prob_up"] + hz["prob_down"] + hz["prob_flat"] - 1.0) < 1e-2
                assert hz["lower_interval_price"] <= hz["median_forecast_price"] <= hz["upper_interval_price"]
                assert "brier_score" in hz["evaluation"]
                assert "empirical_interval_coverage_pct" in hz["evaluation"]

        r_ev = client.get("/api/v1/universal/evaluations?symbol=SPY")
        assert r_ev.status_code == 200
        assert r_ev.json()["summary"]["total_records"] >= 1

        assert client.post("/api/v1/universal/settle").status_code == 401
        r_set = client.post(
            "/api/v1/universal/settle?symbol=SPY",
            headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "mlops_operator"},
        )
        assert r_set.status_code == 200

    # 3. Short history abstention on 6M/1Y & synthetic fallback abstention
    monkeypatch.setattr(data_pipeline, "CACHE_DIR", tmp_path / "u_cache")
    (tmp_path / "u_cache").mkdir(parents=True, exist_ok=True)
    short_df = _generate_synthetic_ohlcv("SHORT_CRYPTO", days=310)
    monkeypatch.setattr(data_pipeline.yf, "download", lambda t, *args, **kwargs: short_df.copy() if t == "SHORT-USD" else pd.DataFrame())
    short_res = generate_universal_multi_horizon_forecast("SHORT-USD", horizons=["1D", "6M", "1Y"])
    by_h = {h["horizon_code"]: h for h in short_res["horizons"]}
    assert by_h["1D"]["supported"] is True
    assert by_h["6M"]["supported"] is False
    assert "INSUFFICIENT_HISTORY" in by_h["6M"]["abstention_status"]
    assert by_h["1Y"]["supported"] is False

    # Synthetic fallback offline -> must abstain
    monkeypatch.setattr(data_pipeline.yf, "download", lambda *args, **kwargs: pd.DataFrame())
    syn_res = generate_universal_multi_horizon_forecast("NOSUCHFX=X", horizons=["1D", "5D"])
    assert syn_res["provenance"]["data_source"] == "synthetic_fallback"
    for h in syn_res["horizons"]:
        assert h["abstention_status"] == "ABSTAIN / SYNTHETIC_FALLBACK_DATA"


def test_milestone4_audit_coverage_and_no_synthetic_storage():
    """
    Milestone 4 Production-Readiness Audit Test:
    1) /universal/adapters reports honest coverage flags (`forecast_ready`) distinguishing verified caches vs offline feeds.
    2) Synthetic fallback forecasts (e.g. uncached offline symbol) are NOT written to universal_forecast_records.
    """
    from app.core.config import settings

    with TestClient(app) as client:
        r_ad = client.get("/api/v1/universal/adapters")
        assert r_ad.status_code == 200
        ad = r_ad.json()
        assert ad["forecast_ready_count"] >= 1
        assert "coverage_summary_by_class" in ad
        assert ad["coverage_summary_by_class"]["equity"]["forecast_ready"] >= 1
        # Uncached offline crypto/commodity must honestly show forecast_ready=False in sandbox
        for row in ad["adapters"]:
            if row["data_source"] == "unavailable_offline":
                assert row["forecast_ready"] is False

        r_syn = client.get("/api/v1/universal/forecast/UNAVAILABLE_OFFLINE_FX=X?horizons=1D&log_store=true")
        assert r_syn.status_code == 200
        syn = r_syn.json()
        assert syn["provenance"]["forecast_ready"] is False
        assert syn.get("stored_forecast_ids", {}) == {}


def test_milestone5_digital_twin_monte_carlo_crises_and_compare():
    """
    Verify Milestone 5 Financial Digital Twin:
    1) Seed reproducibility: identical seed yields identical fan_chart and terminal stats.
    2) Simulation invariants: p05 <= p25 <= p50 <= p75 <= p95 and mc_cvar_95_loss_pct >= mc_var_95_loss_pct.
    3) Simultaneous shock stress (equity crash + 2x vol + correlation shift + rate hike) raises tail CVaR loss.
    4) Historical crisis replays (2008 GFC, 2020 COVID, 2022 Rate Cycle) run on verified OHLCV data without backfilling unlisted tickers.
    5) Side-by-side portfolio rebalancing comparator reports consistent risk/return deltas.
    """
    from app.core.config import settings

    with TestClient(app) as client:
        base_payload = {
            "holdings": [
                {"ticker": "SPY", "weight": 40},
                {"ticker": "NVDA", "weight": 30},
                {"ticker": "RELIANCE.NS", "weight": 30},
            ],
            "horizon_days": 63,
            "n_paths": 500,
            "initial_capital": 100000.0,
            "base_currency": "USD",
            "distribution": "student_t",
            "seed": 777,
            "include_crisis_replays": True,
        }
        r1 = client.post("/api/v1/v3/digital-twin/simulate", json=base_payload)
        r2 = client.post("/api/v1/v3/digital-twin/simulate", json=base_payload)
        assert r1.status_code == 200
        assert r2.status_code == 200
        d1 = r1.json()
        d2 = r2.json()

        mc1 = d1["simulation"]
        mc2 = d2["simulation"]
        assert mc1["output_type"] == "SIMULATION_ONLY_NOT_FORECAST"
        assert mc1["summary"] == mc2["summary"]
        assert mc1["fan_chart"] == mc2["fan_chart"]
        assert mc1["summary"]["mc_cvar_95_loss_pct"] >= mc1["summary"]["mc_var_95_loss_pct"]
        for pt in mc1["fan_chart"]:
            assert pt["p05"] <= pt["p25"] <= pt["p50"] <= pt["p75"] <= pt["p95"]

        # Crisis replays check
        crises = {c["crisis_id"]: c for c in d1["crisis_replays"]}
        assert {"2008_GFC", "2020_COVID", "2022_RATE_CYCLE"}.issubset(crises.keys())
        assert crises["2020_COVID"]["covered"] is True
        assert crises["2020_COVID"]["max_drawdown_pct"] < 0.0

        # Severe simultaneous shock worsens tail CVaR loss
        shock_payload = {
            **base_payload,
            "equity_shock_pct": -12.0,
            "volatility_multiplier": 2.0,
            "correlation_shift": 0.6,
            "rate_shock_pp": 0.5,
            "include_crisis_replays": False,
        }
        r_sh = client.post("/api/v1/v3/digital-twin/simulate", json=shock_payload)
        assert r_sh.status_code == 200
        mc_sh = r_sh.json()["simulation"]
        assert mc_sh["summary"]["mc_cvar_95_loss_pct"] > mc1["summary"]["mc_cvar_95_loss_pct"]

        # Side-by-side rebalance comparator: shifting NVDA -> IEF lowers simulated tail CVaR loss
        r_cmp = client.post(
            "/api/v1/v3/digital-twin/compare",
            json={
                "current_holdings": base_payload["holdings"],
                "candidate_holdings": [
                    {"ticker": "SPY", "weight": 45},
                    {"ticker": "IEF", "weight": 35},
                    {"ticker": "RELIANCE.NS", "weight": 20},
                ],
                "horizon_days": 63,
                "n_paths": 500,
                "seed": 777,
                "base_currency": "USD",
            },
        )
        assert r_cmp.status_code == 200
        cmp_data = r_cmp.json()
        assert cmp_data["deltas"]["mc_cvar_95_loss_delta_pct"] < 0.0


def test_milestone6_ai_analyst_evidence_persistence_and_rbac(monkeypatch, tmp_path):
    """
    Verify Milestone 6 Evidence-Grounded AI Financial Research Analyst:
    1) Evidence integrity & separation (historical_facts, model_forecasts, simulations, ai_interpretations, citations).
    2) Numerical claim verifier blocks fabricated LLM numbers ($9999.99, 88.7%) while passing grounded claims.
    3) Persistent ResearchSession & ResearchTurn follow-up retrieval + Markdown report export.
    4) Synthetic data triggers explicit BLOCKED_SYNTHETIC_OR_MISSING_DATA refusal without fabricated numbers.
    5) RBAC enforces 401/403 on DELETE /api/v1/analyst/sessions/{id} and permits mlops_operator cleanup.
    """
    from app.core.config import settings
    from app.ml import ai_analyst, data_pipeline

    # 1. Numeric Claim Verifier unit check
    grounded_set = ai_analyst.collect_grounded_numbers({"price": 705.29, "prob": 0.562, "brier": 0.2485})
    ok_g, bad_g = ai_analyst.verify_numeric_claims("Price is $705.29 with 56.2% calibrated prob and Brier 0.2485 [E1].", grounded_set)
    assert ok_g is True and bad_g == []

    ok_f, bad_f = ai_analyst.verify_numeric_claims("Target will hit $9999.99 with 88.7% certainty.", grounded_set)
    assert ok_f is False
    assert any("9999.99" in b for b in bad_f)
    assert any("88.7" in b for b in bad_f)

    # 2. Persistent session, follow-up query, hallucination blocking via mock LLM, export & RBAC delete
    with TestClient(app) as client:
        r_q1 = client.post(
            "/api/v1/analyst/query",
            json={
                "ticker": "SPY",
                "question": "Why is SPY showing upside or downside risk right now?",
                "base_currency": "USD",
            },
        )
        assert r_q1.status_code == 200
        q1 = r_q1.json()
        sess_id = q1["session_id"]
        assert sess_id and q1["turn_id"]
        assert q1["evidence_status"] in {"VERIFIED_REAL_DATA", "STALE_CACHE_WARNING"}
        assert q1["all_numeric_claims_grounded"] is True
        assert len(q1["historical_facts"]) >= 3
        assert len(q1["model_forecasts"]) >= 3
        assert len(q1["simulations"]) >= 3
        assert len(q1["evidence_citations"]) >= 6
        assert all(c["dataset_hash"] and c["data_cutoff_utc"] for c in q1["evidence_citations"])

        # Follow-up with mocked hallucinating LLM -> verifier catches & blocks fabricated numbers
        monkeypatch.setattr(
            ai_analyst,
            "_call_optional_ollama_synthesis",
            lambda **kwargs: ("SPY will definitely reach $9876.54 with 94.3% guaranteed gain [E1].", "mock-llama", True),
        )
        r_q2 = client.post(
            "/api/v1/analyst/query",
            json={
                "ticker": "SPY",
                "session_id": sess_id,
                "question": "What if equity falls 10% and volatility doubles?",
                "base_currency": "USD",
            },
        )
        assert r_q2.status_code == 200
        q2 = r_q2.json()
        assert q2["intent"] == "SCENARIO_SIMULATION"
        assert q2["all_numeric_claims_grounded"] is False
        assert len(q2["unverified_claims_blocked"]) >= 1
        assert "blocked by numeric verifier" in q2["ai_interpretations"][0]
        assert q2["grounded_evidence_payload"]["digital_twin_shocks"]["equity_shock_pct"] == -10.0

        # Restore non-hallucinating mock for remainder
        monkeypatch.setattr(ai_analyst, "_call_optional_ollama_synthesis", lambda **kwargs: (None, "deterministic-evidence-synthesizer", False))

        # Session history & export check
        r_hist = client.get(f"/api/v1/analyst/sessions/{sess_id}")
        assert r_hist.status_code == 200
        assert len(r_hist.json()["turns"]) == 2

        r_exp = client.get(f"/api/v1/analyst/sessions/{sess_id}/export?download=true")
        assert r_exp.status_code == 200
        assert "Aurelius Markets — Evidence-Grounded AI Research Report" in r_exp.text
        assert "[E1]" in r_exp.text

        # RBAC on session delete
        assert client.delete(f"/api/v1/analyst/sessions/{sess_id}").status_code == 401
        assert client.delete(
            f"/api/v1/analyst/sessions/{sess_id}",
            headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "viewer"},
        ).status_code == 403
        r_del = client.delete(
            f"/api/v1/analyst/sessions/{sess_id}",
            headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "mlops_operator"},
        )
        assert r_del.status_code == 200 and r_del.json()["deleted"] is True

    # 3. Synthetic data blocking inside AI Research Orchestrator
    monkeypatch.setattr(data_pipeline, "CACHE_DIR", tmp_path / "syn_ai_cache")
    (tmp_path / "syn_ai_cache").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(data_pipeline.yf, "download", lambda *args, **kwargs: pd.DataFrame())
    syn_res = ai_analyst.run_evidence_grounded_research("NOSUCH_AI_ASSET", "Analyze outlook.")
    assert syn_res["evidence_status"] == "BLOCKED_SYNTHETIC_OR_MISSING_DATA"
    assert "ABSTAIN" in syn_res["model_forecasts"][0]


def test_milestone6_deep_stored_records_and_edge_cases():
    """
    Deep Milestone 6 Verification (beyond simple happy-path counts):
    1) Verifies persisted SQLite rows in ai_research_sessions & ai_research_turns directly via SessionLocal.
    2) Checks stale_parquet_cache provenance flags (`is_stale`, `evidence_gaps`).
    3) Tests mixed USD+INR custom portfolio holdings, INR base_currency & FX shock parsing.
    4) Tests 404/422 edge cases (unknown session_id, short question, missing export).
    """
    import json
    from app.core.config import settings
    from app.core.database import SessionLocal
    from app.models.db_models import ResearchSession, ResearchTurn

    with TestClient(app) as client:
        # Bad session_id & validation checks
        assert client.get("/api/v1/analyst/sessions/does-not-exist").status_code == 404
        assert client.get("/api/v1/analyst/sessions/does-not-exist/export").status_code == 404
        assert (
            client.post(
                "/api/v1/analyst/query",
                json={"ticker": "SPY", "question": "hi"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/analyst/query",
                json={"ticker": "SPY", "question": "Check history", "session_id": "missing-id"},
            ).status_code
            == 404
        )

        # Mixed USD+INR custom holdings + FX shock query under INR base currency
        r_fx = client.post(
            "/api/v1/analyst/query",
            json={
                "ticker": "RELIANCE.NS",
                "question": "What happens to portfolio risk if rupee depreciates 5%?",
                "holdings": [
                    {"ticker": "SPY", "weight": 50},
                    {"ticker": "RELIANCE.NS", "weight": 50},
                ],
                "base_currency": "INR",
            },
        )
        assert r_fx.status_code == 200
        fx_res = r_fx.json()
        sess_id = fx_res["session_id"]
        turn_id = fx_res["turn_id"]
        assert fx_res["intent"] == "SCENARIO_SIMULATION"
        assert fx_res["grounded_evidence_payload"]["digital_twin_shocks"]["fx_depreciation_pct"] == 5.0
        assert any("INR base" in s for s in fx_res["simulations"])

        # Direct SQLite stored-record audit
        db = SessionLocal()
        try:
            sess_row = db.query(ResearchSession).filter(ResearchSession.session_id == sess_id).first()
            turn_row = db.query(ResearchTurn).filter(ResearchTurn.turn_id == turn_id).first()
            assert sess_row is not None and sess_row.ticker == "RELIANCE.NS"
            assert sess_row.base_currency == "INR"
            assert sess_row.last_model_version == fx_res["model_version"]
            assert turn_row is not None and turn_row.session_id == sess_id
            assert turn_row.all_numeric_claims_grounded is True

            stored_ev = json.loads(turn_row.evidence_bundle_json)
            assert stored_ev["dataset_hash"] == fx_res["dataset_hash"]
            assert len(stored_ev["citations"]) >= 6
            assert all(c["dataset_hash"] == fx_res["dataset_hash"] for c in stored_ev["citations"])
            if fx_res["evidence_status"] == "STALE_CACHE_WARNING":
                assert stored_ev["citations"][0]["is_stale"] is True
                assert len(fx_res["evidence_gaps"]) >= 1
        finally:
            db.close()

        # Cleanup stored test session via operator RBAC
        r_del = client.delete(
            f"/api/v1/analyst/sessions/{sess_id}",
            headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "mlops_operator"},
        )
        assert r_del.status_code == 200


def test_milestone7_multi_provider_and_data_observatory(monkeypatch):
    """
    Verify Milestone 7 Global Market Data Infrastructure & Data Observatory:
    1) FRED macro adapter enforces point-in-time publication lag (+30d for CPIAUCSL).
    2) Frankfurter ECB FX, CoinGecko Crypto, and Stooq CSV secondary adapters parse & validate OHLCV cleanly.
    3) /api/v1/observatory/status returns 5 providers, 7 asset-class coverage stats, and FX readiness.
    4) /api/v1/observatory/ingest/{symbol} enforces RBAC and records DataProvenanceLog rows in SQLite.
    """
    from app.core.config import settings
    from app.core.database import SessionLocal
    from app.ml import data_providers
    from app.models.db_models import DataProvenanceLog

    class _MockResp:
        def __init__(self, text_val="", json_val=None):
            self.text = text_val
            self._json = json_val or {}
            self.status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return self._json

    class _MockClientFactory:
        def __init__(self, responder):
            self._responder = responder

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get(self, url):
            return self._responder(url)

    # 1. FRED CPIAUCSL release-calendar PIT verification (BLS mid-month release after month-end)
    cpi_dates = pd.date_range("2022-01-01", periods=36, freq="MS")
    cpi_rows = ["DATE,CPIAUCSL"] + [f"{d.strftime('%Y-%m-%d')},{280.0 + i * 0.8:.2f}" for i, d in enumerate(cpi_dates)]
    monkeypatch.setattr(data_providers.httpx, "Client", _MockClientFactory(lambda url: _MockResp(text_val="\n".join(cpi_rows))))
    fred_res = data_providers.fetch_fred_macro("CPIAUCSL")
    assert fred_res is not None
    assert fred_res.publication_lag_days == 13
    assert fred_res.revision_status == "revised_latest_vintage_warning"
    assert fred_res.data_source == "fred_macro_live"
    # Latest CPI observation (2024-12-01 = 308.00) must NOT appear before 2025-01-13 (month-end + 13d)
    avail_dt = pd.Timestamp("2025-01-13")
    pre_slice = fred_res.df.loc[fred_res.df.index < avail_dt, "Close"]
    if not pre_slice.empty:
        assert float(pre_slice.max()) < 308.0 - 0.1

    # 2. Frankfurter ECB FX adapter verification
    fx_rates = {
        (pd.Timestamp("2025-01-02") + pd.offsets.BDay(i)).strftime("%Y-%m-%d"): {"INR": 84.0 + (i % 5) * 0.1}
        for i in range(45)
    }
    monkeypatch.setattr(data_providers.httpx, "Client", _MockClientFactory(lambda url: _MockResp(json_val={"rates": fx_rates})))
    fx_res = data_providers.fetch_frankfurter_fx("USDINR=X")
    assert fx_res is not None and fx_res.data_source == "frankfurter_ecb_live" and len(fx_res.df) == 45

    # 3. CoinGecko Crypto adapter verification
    cg_prices = [[int((pd.Timestamp("2025-01-01") + pd.Timedelta(days=i)).timestamp() * 1000), 90000.0 + i * 50.0] for i in range(40)]
    monkeypatch.setattr(data_providers.httpx, "Client", _MockClientFactory(lambda url: _MockResp(json_val={"prices": cg_prices, "total_volumes": []})))
    cg_res = data_providers.fetch_coingecko_crypto("BTC-USD")
    assert cg_res is not None and cg_res.data_source == "coingecko_live" and (cg_res.df["High"] >= cg_res.df["Low"]).all()

    # 4. Stooq CSV adapter verification
    stooq_rows = ["Date,Open,High,Low,Close,Volume"] + [
        f"{(pd.Timestamp('2025-01-02') + pd.offsets.BDay(i)).strftime('%Y-%m-%d')},{500+i},{502+i},{499+i},{501+i},1000000"
        for i in range(40)
    ]
    monkeypatch.setattr(data_providers.httpx, "Client", _MockClientFactory(lambda url: _MockResp(text_val="\n".join(stooq_rows))))
    stooq_res = data_providers.fetch_stooq_csv("SPY")
    assert stooq_res is not None and stooq_res.data_source == "stooq_csv_live" and len(stooq_res.df) == 40

    # 5. Observatory API + RBAC + DB ledger persistence
    with TestClient(app) as client:
        r_st = client.get("/api/v1/observatory/status")
        assert r_st.status_code == 200
        st = r_st.json()
        assert len(st["providers"]) == 5
        assert len(st["coverage_by_class"]) == 7
        assert st["forecast_ready_assets"] >= 1
        assert len(st["fx_conversion_readiness"]) >= 3

        r_cpi = client.get("/api/v1/observatory/asset/CPIAUCSL")
        assert r_cpi.status_code == 200
        assert r_cpi.json()["publication_lag_days"] == 13

        assert client.post("/api/v1/observatory/ingest/SPY").status_code == 401
        assert (
            client.post(
                "/api/v1/observatory/ingest/SPY",
                headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "viewer"},
            ).status_code
            == 403
        )
        r_ing = client.post(
            "/api/v1/observatory/ingest/SPY",
            headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "mlops_operator"},
        )
        assert r_ing.status_code == 200
        log_id = r_ing.json()["log_id"]

        db = SessionLocal()
        try:
            row = db.query(DataProvenanceLog).filter(DataProvenanceLog.log_id == log_id).first()
            assert row is not None and row.symbol == "SPY"
            db.delete(row)
            db.commit()
        finally:
            db.close()


def test_milestone7_audit_retries_pit_rollback_and_concurrency(monkeypatch, tmp_path):
    """
    Milestone 7 Production Readiness Audit Regression Suite:
    1) Provider retry/backoff recovers from 429/503 transient errors and fails safely to None without synthetic fabrication.
    2) BLS First-Friday unemployment schedule & CPI mid-month release calendar align accurately; provider disclosures preserved.
    3) Database migrations upgrade -> rollback_last_migration -> re-upgrade safely.
    4) Concurrent cache persistence via atomic replace produces uncorrupted Parquet + JSON provenance.
    """
    from concurrent.futures import ThreadPoolExecutor
    import json
    from sqlalchemy import create_engine, inspect as sa_inspect
    from app.core.migrations import get_applied_migrations, rollback_last_migration, run_migrations
    from app.ml import data_pipeline, data_providers

    # 1. HTTP Retry/Backoff test (429 -> 503 -> 200) and persistent outage -> None
    calls = {"n": 0}

    class _RetryResp:
        def __init__(self, code: int, txt: str = ""):
            self.status_code = code
            self.text = txt

        def raise_for_status(self):
            if self.status_code >= 400:
                import httpx
                req = httpx.Request("GET", "https://example.test")
                raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=req, response=self)

    class _RetryClient:
        def __init__(self, mode="recover"):
            self.mode = mode

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            calls["n"] += 1
            if self.mode == "down":
                return _RetryResp(503)
            if calls["n"] == 1:
                return _RetryResp(429)
            if calls["n"] == 2:
                return _RetryResp(503)
            return _RetryResp(200, "OK")

    monkeypatch.setattr(data_providers.time, "sleep", lambda s: None)
    monkeypatch.setattr(data_providers.httpx, "Client", _RetryClient(mode="recover"))
    r_ok = data_providers._http_get_with_retry("https://example.test")
    assert r_ok is not None and calls["n"] == 3

    monkeypatch.setattr(data_providers.httpx, "Client", _RetryClient(mode="down"))
    assert data_providers._http_get_with_retry("https://example.test") is None

    # 2. Release calendars & explicit provider limitation disclosures
    assert data_providers.compute_macro_release_date("2024-12-01", "BLS_CPI_MIDMONTH", 13) == pd.Timestamp("2025-01-13")
    assert data_providers.compute_macro_release_date("2024-12-01", "BLS_FIRST_FRIDAY", 7) == pd.Timestamp("2025-01-03")
    health = {p["provider_id"]: p for p in data_providers.check_all_providers_health()}
    assert "not executable" in health["frankfurter_fx"]["limitation"].lower()
    assert "alfred" in health["fred_macro"]["limitation"].lower()

    # 3. Migration upgrade + rollback + re-upgrade
    eng = create_engine(f"sqlite:///{(tmp_path / 'mig_rb.db').as_posix()}", future=True)
    run_migrations(eng)
    assert "pit_fundamental_records" in sa_inspect(eng).get_table_names()
    rolled = rollback_last_migration(eng)
    assert rolled == "0008_pit_alpha_intelligence"
    assert "pit_fundamental_records" not in sa_inspect(eng).get_table_names()
    assert [m["version"] for m in get_applied_migrations(eng)] == [
        "0001_initial_schema",
        "0002_registry_and_audit_indices",
        "0003_universal_forecast_store",
        "0004_ai_research_sessions",
        "0005_data_observatory",
        "0006_institutional_backtests",
        "0007_global_equity_benchmarks",
    ]
    assert run_migrations(eng) == ["0008_pit_alpha_intelligence"]
    assert "pit_fundamental_records" in sa_inspect(eng).get_table_names()
    eng.dispose()

    # 4. Concurrent atomic cache persistence safety
    pq = tmp_path / "CONC_5y.parquet"
    meta_p = pq.with_suffix(".meta.json")
    sample_df = _generate_synthetic_ohlcv("CONC_TEST", days=90)

    def _write_worker(i: int):
        with data_pipeline._get_symbol_lock("CONC_TEST"):
            data_pipeline._atomic_persist_cache(
                pq,
                meta_p,
                sample_df,
                {"worker": i, "synthetic": False, "data_source": "test_atomic"},
            )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_write_worker, range(12)))

    loaded_df = pd.read_parquet(pq)
    loaded_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert len(loaded_df) == 90
    assert loaded_meta["data_source"] == "test_atomic"


def _make_deterministic_ohlcv_fixture(
    start: str = "2023-01-02",
    periods: int = 340,
    base_price: float = 100.0,
    drift: float = 0.0007,
    volume: float = 500000.0,
    seed: int = 11,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=periods, freq="B")
    rets = drift + rng.normal(0.0, 0.011, size=periods)
    close = base_price * np.cumprod(1.0 + rets)
    open_p = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.002, size=periods))
    open_p[0] = base_price
    high = np.maximum(open_p, close) * 1.006
    low = np.minimum(open_p, close) * 0.994
    vol = np.full(periods, volume, dtype=float)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


def test_milestone8_engine_pit_execution_liquidity_fx_and_walkforward():
    """
    Milestone 8 Engine Verification (deterministic unit fixtures — explicitly allow_synthetic_fixture=True):
    1) Rejects synthetic fixture override unless explicitly opted-in.
    2) Strictly causal lookahead invariance: perturbing future bars t > cutoff leaves decisions/trades <= cutoff identical.
    3) Realistic execution costs (brokerage+reg+spread+slippage+sqrt impact) & ADV liquidity partial/rejected fills.
    4) Multi-currency FX conversion via point-in-time FX series & missing bar handling.
    5) Long/short borrow & short-blocking in long-only mode.
    6) Rolling & expanding walk-forward with purge/embargo and IS vs OOS separation + CVaR >= VaR.
    """
    from app.ml.institutional_backtester import (
        BacktestConfig,
        ExecutionAssumptions,
        WalkForwardSettings,
        run_institutional_backtest,
    )

    df_a = _make_deterministic_ohlcv_fixture(periods=340, base_price=100.0, drift=0.0008, volume=500000.0, seed=1)
    df_b = _make_deterministic_ohlcv_fixture(periods=340, base_price=50.0, drift=0.0003, volume=500000.0, seed=2)

    # 1. Explicit fixture opt-in gate
    cfg_blocked = BacktestConfig(symbols=["SPY"], benchmark_symbol="SPY", allow_synthetic_fixture=False)
    try:
        run_institutional_backtest(cfg_blocked, price_fixtures={"SPY": df_a})
        assert False, "Expected ValueError when allow_synthetic_fixture=False with fixture override"
    except ValueError as exc:
        assert "allow_synthetic_fixture" in str(exc)

    # 2. Causal look-ahead invariance test with probability_threshold strategy
    cutoff_idx = 220
    cutoff_date_str = df_a.index[cutoff_idx].strftime("%Y-%m-%d")

    df_perturbed = df_a.copy()
    df_perturbed.iloc[cutoff_idx + 1 :, df_perturbed.columns.get_loc("Open")] *= 3.5
    df_perturbed.iloc[cutoff_idx + 1 :, df_perturbed.columns.get_loc("Close")] *= 3.5

    cfg_pit = BacktestConfig(
        symbols=["SPY"],
        benchmark_symbol="SPY",
        strategy_name="probability_threshold",
        rebalance_frequency="weekly",
        horizon="5D",
        walk_forward=WalkForwardSettings(enabled=False),
        allow_synthetic_fixture=True,
        random_seed=42,
    )
    res_orig = run_institutional_backtest(cfg_pit, price_fixtures={"SPY": df_a})
    res_pert = run_institutional_backtest(cfg_pit, price_fixtures={"SPY": df_perturbed})

    eq_orig_pre = [p for p in res_orig["equity_curve"] if p["date"] <= cutoff_date_str]
    eq_pert_pre = [p for p in res_pert["equity_curve"] if p["date"] <= cutoff_date_str]
    assert eq_orig_pre == eq_pert_pre

    tr_orig_pre = [t for t in res_orig["trades"] if t["execution_date"] <= cutoff_date_str]
    tr_pert_pre = [t for t in res_pert["trades"] if t["execution_date"] <= cutoff_date_str]
    assert tr_orig_pre == tr_pert_pre
    assert all(t["execution_date"] > t["signal_date"] for t in res_orig["trades"])

    # 3. Liquidity ADV cap -> PARTIAL_FILL & 5-component cost breakdown, and REJECTED when reject_on_illiquid=True
    df_illiquid = _make_deterministic_ohlcv_fixture(periods=90, base_price=100.0, volume=100.0, seed=3)
    cfg_partial = BacktestConfig(
        symbols=["NVDA"],
        benchmark_symbol="NVDA",
        strategy_name="buy_and_hold",
        initial_capital=100000.0,
        execution=ExecutionAssumptions(
            max_adv_participation_pct=0.05,  # 5% of 100 ADV = 5 shares max per day
            allow_partial_fills=True,
            reject_on_illiquid=False,
        ),
        walk_forward=WalkForwardSettings(enabled=False),
        allow_synthetic_fixture=True,
    )
    res_part = run_institutional_backtest(cfg_partial, price_fixtures={"NVDA": df_illiquid})
    part_trades = [t for t in res_part["trades"] if t["status"] == "PARTIAL_FILL"]
    assert len(part_trades) >= 2
    assert part_trades[0]["filled_qty"] <= 5.0 + 1e-6
    cost_sum = (
        part_trades[0]["brokerage_cost_base"]
        + part_trades[0]["regulatory_cost_base"]
        + part_trades[0]["spread_cost_base"]
        + part_trades[0]["slippage_cost_base"]
        + part_trades[0]["market_impact_cost_base"]
    )
    assert abs(cost_sum - part_trades[0]["total_cost_base"]) < 1e-3
    assert part_trades[0]["market_impact_cost_base"] > 0.0

    cfg_rej = BacktestConfig(
        symbols=["NVDA"],
        benchmark_symbol="NVDA",
        strategy_name="buy_and_hold",
        initial_capital=100000.0,
        execution=ExecutionAssumptions(max_adv_participation_pct=0.05, reject_on_illiquid=True),
        walk_forward=WalkForwardSettings(enabled=False),
        allow_synthetic_fixture=True,
    )
    res_rej = run_institutional_backtest(cfg_rej, price_fixtures={"NVDA": df_illiquid})
    assert res_rej["summary_metrics"]["rejected_orders"] >= 1

    # 4. Cross-currency FX conversion + missing bars preservation
    df_inr = _make_deterministic_ohlcv_fixture(periods=120, base_price=2000.0, drift=0.0, volume=100000.0, seed=5)
    df_inr_missing = df_inr.drop(df_inr.index[45:48])  # 3 missing sessions
    fx_inr_usd = pd.Series(
        np.linspace(0.012, 0.015, len(df_a.index[:120])),  # INR appreciates 25% vs USD
        index=df_a.index[:120],
    )
    cfg_fx = BacktestConfig(
        symbols=["SPY", "TCS.NS"],
        benchmark_symbol="SPY",
        strategy_name="equal_weight",
        rebalance_frequency="monthly",
        base_currency="USD",
        walk_forward=WalkForwardSettings(enabled=False),
        allow_synthetic_fixture=True,
    )
    res_fx = run_institutional_backtest(
        cfg_fx,
        price_fixtures={"SPY": df_a.iloc[:120], "TCS.NS": df_inr_missing},
        fx_fixtures={"INRUSD": fx_inr_usd},
    )
    assert res_fx["data_provenance"]["missing_bars_by_symbol"]["TCS.NS"] >= 3
    assert "INRUSD" in res_fx["data_provenance"]["fx_conversions"]["TCS.NS"]

    # 5. Long/short mean_reversion + Walk-forward rolling with purge/embargo & IS vs OOS
    cfg_wf = BacktestConfig(
        symbols=["SPY", "QQQ"],
        benchmark_symbol="SPY",
        strategy_name="momentum",
        direction_mode="long_short",
        rebalance_frequency="weekly",
        walk_forward=WalkForwardSettings(
            enabled=True,
            mode="rolling",
            train_window_bars=120,
            test_window_bars=40,
            purge_bars=5,
            embargo_bars=5,
            optimize_on_train=True,
        ),
        allow_synthetic_fixture=True,
    )
    res_wf = run_institutional_backtest(cfg_wf, price_fixtures={"SPY": df_a, "QQQ": df_b})
    wf = res_wf["walk_forward"]
    assert wf["enabled"] is True
    assert wf["folds_count"] >= 3
    assert wf["folds"][0]["purge_embargo_bars"] == 10
    assert wf["folds"][0]["test_start"] > wf["folds"][0]["train_end"]
    # Risk tail inequality & benchmark analytics
    rm = res_wf["risk_metrics"]
    assert rm["historical_cvar_95_pct"] >= rm["historical_var_95_pct"]
    assert rm["historical_cvar_99_pct"] >= rm["historical_var_99_pct"]
    assert "tracking_error_pct" in res_wf["summary_metrics"]
    assert "information_ratio" in res_wf["summary_metrics"]
    assert "recovery_period_bars" in res_wf["summary_metrics"]


def test_milestone8_api_rbac_persistence_compare_and_reproducibility():
    """
    Milestone 8 API & Persistence Verification:
    1) RBAC enforces 401/403 on POST /api/v1/backtesting/run & /compare without operator credentials.
    2) Synthetic/unverified tickers are strictly rejected (422) on live API backtests.
    3) Identical seed + config produces deterministic reproducible metrics & persists run + trades in SQLite.
    4) GET /runs, /runs/{id}, /runs/{id}/trades, /runs/{id}/performance and POST /compare work end-to-end.
    """
    from app.core.config import settings
    admin_headers = {"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "mlops_operator"}

    with TestClient(app) as client:
        # 1. RBAC protection
        unauth = client.post(
            "/api/v1/backtesting/run",
            json={"symbols": ["SPY"], "benchmark_symbol": "SPY", "strategy_name": "buy_and_hold"},
        )
        assert unauth.status_code == 401

        viewer_cmp = client.post(
            "/api/v1/backtesting/compare",
            headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "viewer"},
            json={"run_ids": ["a", "b"]},
        )
        assert viewer_cmp.status_code == 403

        # 2. Synthetic rejection gate on API
        synth_req = client.post(
            "/api/v1/backtesting/run",
            headers=admin_headers,
            json={"symbols": ["NON_EXISTENT_SYNTH_TICKER_XYZ"], "benchmark_symbol": "SPY"},
        )
        assert synth_req.status_code == 422

        # 3. Deterministic reproducibility + SQLite persistence on real cached market history (SPY & QQQ)
        payload_1 = {
            "symbols": ["SPY", "QQQ"],
            "benchmark_symbol": "SPY",
            "strategy_name": "momentum",
            "direction_mode": "long_only",
            "rebalance_frequency": "monthly",
            "initial_capital": 100000.0,
            "base_currency": "USD",
            "walk_forward": {"enabled": True, "mode": "expanding", "train_window_bars": 252, "test_window_bars": 63, "purge_bars": 5, "embargo_bars": 5},
            "random_seed": 42,
        }
        r1 = client.post("/api/v1/backtesting/run", headers=admin_headers, json=payload_1)
        assert r1.status_code == 200, r1.text
        d1 = r1.json()

        r2 = client.post("/api/v1/backtesting/run", headers=admin_headers, json=payload_1)
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d1["summary_metrics"] == d2["summary_metrics"]
        assert d1["equity_curve"] == d2["equity_curve"]

        # Second strategy for comparison
        payload_bm = {
            "symbols": ["SPY"],
            "benchmark_symbol": "SPY",
            "strategy_name": "buy_and_hold",
            "rebalance_frequency": "monthly",
            "walk_forward": {"enabled": False},
            "random_seed": 42,
        }
        r_bm = client.post("/api/v1/backtesting/run", headers=admin_headers, json=payload_bm)
        assert r_bm.status_code == 200
        d_bm = r_bm.json()

        # 4. Persistence retrieval & comparison endpoints
        runs_list = client.get("/api/v1/backtesting/runs").json()
        run_ids_stored = {x["run_id"] for x in runs_list["runs"]}
        assert d1["run_id"] in run_ids_stored
        assert d_bm["run_id"] in run_ids_stored

        detail = client.get(f"/api/v1/backtesting/runs/{d1['run_id']}").json()
        assert detail["summary_metrics"] == d1["summary_metrics"]
        assert len(detail["equity_curve"]) == len(d1["equity_curve"])

        trades_res = client.get(f"/api/v1/backtesting/runs/{d1['run_id']}/trades").json()
        assert trades_res["count"] == len(d1["trades"])

        perf_res = client.get(f"/api/v1/backtesting/runs/{d1['run_id']}/performance").json()
        assert perf_res["summary_metrics"]["total_return_pct"] == d1["summary_metrics"]["total_return_pct"]

        cmp_res = client.post(
            "/api/v1/backtesting/compare",
            headers=admin_headers,
            json={"run_ids": [d1["run_id"], d_bm["run_id"]]},
        )
        assert cmp_res.status_code == 200
        cmp_data = cmp_res.json()
        assert cmp_data["compared_count"] == 2
        assert cmp_data["leader_by_sharpe"] in {d1["run_id"], d_bm["run_id"]}


def test_global_equity_shared_pool_causality_calibration_and_segmented_eval():
    """
    Milestone 12 P0-P5 Verification:
    1) P0 Universe Integrity: FX (`INRUSD_X`), ETFs (`SPY`, `QQQ`), and duplicates (`M_M.NS` vs `M&M.NS`) are excluded & audited.
    2) Causal Stock Features & Universal Macro Alignment: future tail perturbation invariance + lowercase cross-asset key lookup fix.
    3) P1 Untouched Chronological Holdout & Embargo: pre_holdout_cutoff < holdout_period.start separated by H-session embargo.
    4) Calibration Comparison, Prevalence Baselines, 95% CIs, Multi-Model Benchmarking, & BSE low-diversity warnings.
    5) API Non-Equity/ETF admission blocks, persistent GlobalEquityBenchmarkSnapshot, /monitoring live-vs-holdout, & RBAC.
    """
    from app.core.config import settings
    from app.ml.asset_adapters import canonicalize_equity_symbol, resolve_universal_adapter
    from app.ml.global_equity_engine import (
        GLOBAL_STOCK_FEATURES,
        build_stock_specific_features,
    )
    from app.ml.universal_forecast import build_universal_features

    # 1. Causal stock-specific feature invariance + standalone cross-asset lowercase key lookup fix
    base_df = _make_deterministic_ohlcv_fixture(periods=180, base_price=150.0, seed=19)
    pert_df = base_df.copy()
    pert_df.iloc[-12:, pert_df.columns.get_loc("Close")] *= 2.0
    pert_df["High"] = np.maximum.reduce([pert_df["Open"], pert_df["Close"], pert_df["High"]])
    pert_df["Low"] = np.minimum.reduce([pert_df["Open"], pert_df["Close"], pert_df["Low"]])

    spec_nse = resolve_universal_adapter("RELIANCE.NS")
    f1 = build_stock_specific_features(base_df, spec_nse, cross_asset={})
    f2 = build_stock_specific_features(pert_df, spec_nse, cross_asset={})
    cutoff = base_df.index[-13]
    pd.testing.assert_frame_equal(f1.loc[:cutoff, GLOBAL_STOCK_FEATURES].dropna(), f2.loc[:cutoff, GLOBAL_STOCK_FEATURES].dropna())

    # Verify standalone build_universal_features reads lowercase `vix`/`tnx` from fetch_cross_asset_context (no constant fallback!)
    vix_mock = pd.Series(np.linspace(12.0, 28.0, len(base_df)), index=base_df.index)
    uf = build_universal_features(base_df, spec_nse, cross_asset={"vix": vix_mock})
    assert uf["vix_level"].std() > 1.0

    # Verify canonicalize_equity_symbol handles sanitized M_M.NS and FX INRUSD_X
    assert canonicalize_equity_symbol("M_M.NS") == "M&M.NS"
    assert resolve_universal_adapter("INRUSD_X").asset_class == "forex"

    admin_headers = {"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "mlops_operator"}
    with TestClient(app) as client:
        # 2. P0 Universe Purity & P1 Untouched Holdout Benchmarks
        r_bm = client.get("/api/v1/universal/global-equity/benchmarks?horizons=1D,5D,1M")
        assert r_bm.status_code == 200
        bm = r_bm.json()
        assert bm["architecture"] == "global_shared_multi_stock_pool_v2"
        assert bm["primary_horizon"] == "1D"
        assert bm["target_directional_accuracy_pct"] == 80.0

        u_set = set(bm["universe_stocks"])
        assert "INRUSD_X" not in u_set
        assert "SPY" not in u_set
        assert "QQQ" not in u_set
        assert "M_M.NS" not in u_set
        assert "M&M.NS" in u_set
        assert bm["universe_manifest"]["excluded_count"] >= 3
        assert bm["unique_stock_dates_evaluated"] < bm["repeated_horizon_observations"]
        assert bm["aligned_window_comparison"]["available"] is True

        for hc in ("1D", "5D", "1M"):
            hb = bm["by_horizon"][hc]
            assert hb["supported"] is True
            hp = hb["holdout_period"]
            assert hp["pre_holdout_cutoff"] < hp["start"] <= hp["end"]
            assert "prevalence_brier_baseline" in hb["overall"]
            assert "ci_95_lower_pct" in hb["overall"] and "ci_95_upper_pct" in hb["overall"]
            assert "baseline_majority_class" in hb["model_comparison"]
            assert "xgboost" in hb["model_comparison"]
            assert "pytorch_tabular_nn" in hb["model_comparison"]
            assert "shared_calibrated_ensemble" in hb["model_comparison"]

        # Verify single-stock BSE segment carries explicit low-diversity warning (never fake BSE-wide confidence)
        bse_seg = bm["by_exchange_oos"].get("BSE_INDIA")
        if bse_seg:
            assert bse_seg["unique_stocks"] < 3
            assert "LOW_DIVERSITY_SAMPLE" in (bse_seg["diversity_warning"] or "")

        # 3. Equity inference & ETF/FX rejection guards
        for non_eq in ("SPY", "USDINR=X"):
            r_excl = client.get(f"/api/v1/universal/global-equity/forecast/{non_eq}?horizons=1D")
            assert r_excl.status_code == 200
            ex_d = r_excl.json()
            assert ex_d["provenance"]["forecast_ready"] is False
            assert ex_d["horizons"][0]["abstention_status"] == "ABSTAIN / NON_EQUITY_OR_ETF_EXCLUDED"
            assert ex_d.get("stored_forecast_ids", {}) == {}

        r_nse = client.get("/api/v1/universal/global-equity/forecast/RELIANCE.NS?horizons=1D,5D")
        assert r_nse.status_code == 200
        nse = r_nse.json()
        assert nse["instrument"]["exchange_bucket"] == "NSE_INDIA"
        assert nse["instrument"]["currency_symbol"] == "₹"
        assert nse["risk_analysis"]["daily_var_95_pct"] > 0.0
        for h in nse["horizons"]:
            assert h["supported"] is True
            assert abs(h["prob_up"] + h["prob_down"] + h["prob_flat"] - 1.0) < 1e-2
            assert h["lower_interval_price"] <= h["median_forecast_price"] <= h["upper_interval_price"]

        r_us = client.get("/api/v1/universal/global-equity/forecast/NVDA?horizons=1D,5D")
        assert r_us.status_code == 200
        assert r_us.json()["instrument"]["exchange_bucket"] == "US_NASDAQ_NYSE"

        # 4. Synthetic abstention
        r_abs = client.get("/api/v1/universal/global-equity/forecast/NOSUCH_GLOBAL_EQ_XYZ?horizons=1D,5D")
        assert r_abs.status_code == 200
        assert r_abs.json()["provenance"]["forecast_ready"] is False
        assert r_abs.json().get("stored_forecast_ids", {}) == {}

        # 5. RBAC Retrain + Snapshot persistence + Live vs Holdout Monitoring
        assert client.post("/api/v1/universal/global-equity/retrain?horizons=1D").status_code == 401
        assert (
            client.post(
                "/api/v1/universal/global-equity/retrain?horizons=1D",
                headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "viewer"},
            ).status_code
            == 403
        )
        r_ret = client.post("/api/v1/universal/global-equity/retrain?horizons=1D,5D", headers=admin_headers)
        assert r_ret.status_code == 200
        ret_data = r_ret.json()
        assert "snapshot_id" in ret_data
        assert ret_data["active_production"]["persisted_artifacts_ready"] is True

        # Verify production disk reload & primary /predictions/{ticker} linking
        from app.core.database import SessionLocal
        from app.ml.global_equity_engine import _GLOBAL_HORIZON_BUNDLES, load_production_global_equity_bundles
        from app.models.db_models import ModelRegistryEntry

        _GLOBAL_HORIZON_BUNDLES.clear()
        reloaded = load_production_global_equity_bundles()
        assert reloaded["loaded"] >= 2
        assert reloaded["active_snapshot_id"] == ret_data["snapshot_id"]
        db_chk = SessionLocal()
        try:
            assert (
                db_chk.query(ModelRegistryEntry)
                .filter(ModelRegistryEntry.ticker == "GLOBAL_EQUITY_1D", ModelRegistryEntry.stage == "CHAMPION")
                .first()
                is not None
            )
        finally:
            db_chk.close()
        r_pred_linked = client.get("/api/v1/predictions/RELIANCE.NS")
        assert r_pred_linked.status_code == 200
        ge_ctx = r_pred_linked.json().get("global_equity_context")
        assert ge_ctx is not None
        assert ge_ctx["active_production_snapshot"]["snapshot_id"] == ret_data["snapshot_id"]
        assert len(ge_ctx["horizons"]) >= 1

        # Verify Local LLM (Ollama) Global Equity bridge: offline fallback + connected numeric guardrail
        r_llm_fb = client.post(
            "/api/v1/universal/global-equity/explain/RELIANCE.NS",
            json={"question": "Summarize 1D outlook and risk", "horizons": "1D,5D", "ollama_url": "http://127.0.0.1:59999"},
        )
        assert r_llm_fb.status_code == 200
        llm_fb_j = r_llm_fb.json()
        assert llm_fb_j["symbol"] == "RELIANCE.NS"
        assert llm_fb_j["all_numeric_claims_grounded"] is True
        assert "Shared Global Equity Production Context" in llm_fb_j["analysis_markdown"]

        from app.ml import llama_analyst as llama_mod

        class _MockLLMResp:
            def __init__(self, status_code, payload):
                self.status_code = status_code
                self._payload = payload

            def json(self):
                return self._payload

        class _MockLLMClient:
            def __init__(self, bad_num=False, **_kwargs):
                self.bad_num = bad_num

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, url, **_kw):
                return _MockLLMResp(200, {"models": [{"name": "llama3.2:latest"}]})

            def post(self, url, **_kw):
                msg = (
                    "RELIANCE.NS is guaranteed to gain 99999.42% tomorrow."
                    if self.bad_num
                    else "RELIANCE.NS 1D outlook is evaluated with real cached market data only."
                )
                return _MockLLMResp(200, {"message": {"content": msg}})

        orig_client = llama_mod.httpx.Client
        try:
            llama_mod.httpx.Client = lambda **kw: _MockLLMClient(bad_num=False, **kw)
            r_llm_ok = client.post(
                "/api/v1/universal/global-equity/explain/RELIANCE.NS",
                json={"question": "Explain 1D forecast", "horizons": "1D"},
            )
            assert r_llm_ok.status_code == 200
            assert r_llm_ok.json()["mode"] == "LOCAL_LLAMA_GLOBAL_EQUITY_STUDY"
            assert r_llm_ok.json()["ollama_connected"] is True
            assert r_llm_ok.json()["all_numeric_claims_grounded"] is True

            llama_mod.httpx.Client = lambda **kw: _MockLLMClient(bad_num=True, **kw)
            r_llm_blk = client.post(
                "/api/v1/universal/global-equity/explain/RELIANCE.NS",
                json={"question": "Explain 1D forecast", "horizons": "1D"},
            )
            assert r_llm_blk.status_code == 200
            assert r_llm_blk.json()["mode"] == "LOCAL_LLAMA_BLOCKED_UNVERIFIED_NUMBERS"
            assert r_llm_blk.json()["all_numeric_claims_grounded"] is False
            assert len(r_llm_blk.json()["unverified_claims_blocked"]) >= 1
        finally:
            llama_mod.httpx.Client = orig_client

        r_mon = client.get("/api/v1/universal/global-equity/monitoring")
        assert r_mon.status_code == 200
        mon = r_mon.json()
        assert mon["live_predictions_count"] >= 1
        assert len(mon["snapshots"]) >= 1
        assert mon["snapshots"][0]["snapshot_id"] == ret_data["snapshot_id"]
        assert mon["active_production"]["snapshot_id"] == ret_data["snapshot_id"]

        # 6. Milestone 13 checks: Dual-window replication, regime gating, selective coverage, reliability bins, PIT alt filter, & rollback RBAC
        from datetime import datetime, timezone
        from app.ml.global_equity_engine import filter_pit_alt_events

        pit_res = filter_pit_alt_events(
            events=[
                {"publication_timestamp_utc": "2026-12-10T10:00:00Z", "sentiment_score": 0.45, "earnings_surprise_pct": 4.2},
                {"publication_timestamp_utc": "2026-12-15T10:00:00Z", "sentiment_score": -0.95, "earnings_surprise_pct": -18.0},
            ],
            as_of_utc=datetime(2026, 12, 11, 21, 0, tzinfo=timezone.utc),
        )
        assert pit_res["eligible_count"] == 1
        assert pit_res["rejected_post_cutoff_count"] == 1
        assert pit_res["latest_sentiment"] == 0.45

        assert bm["ci_method"] == "moving_block_bootstrap_300"
        assert bm["pit_alt_data_status"] == "UNAVAILABLE_OFFLINE_NO_FABRICATION"
        hb1 = bm["by_horizon"]["1D"]
        assert "regime_specific_gated" in hb1["model_comparison"]
        assert len(hb1["reliability_bins"]) >= 3
        assert len(hb1["selective_coverage_curve"]) == 5
        assert hb1["selective_coverage_curve"][0]["coverage_pct"] >= hb1["selective_coverage_curve"][-1]["coverage_pct"]
        assert "Low_Vol" in hb1["per_regime"] or "High_Vol" in hb1["per_regime"]
        rep1 = hb1["independent_replication"]
        assert rep1["available"] is True
        assert rep1["window_1_period"]["end"] < rep1["window_2_period"]["start"]

        snap_id = ret_data["snapshot_id"]
        assert client.post(f"/api/v1/universal/global-equity/rollback/{snap_id}").status_code == 401
        assert (
            client.post(
                f"/api/v1/universal/global-equity/rollback/{snap_id}",
                headers={"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "viewer"},
            ).status_code
            == 403
        )
        r_rb = client.post(f"/api/v1/universal/global-equity/rollback/{snap_id}", headers=admin_headers)
        assert r_rb.status_code == 200
        assert r_rb.json()["rolled_back"] is True


def test_milestone14_bootstrap_pit_intelligence_ablation_and_3m_holdout(tmp_path, monkeypatch):
    """
    Milestone 14 End-to-End Verification:
    1) P0 Bootstrap shared-index determinism & block length = horizon_sessions for 3M + effective independent periods.
    2) P0 3M 50y history holdout >= 120 unique dates + non-overlapping 3M evaluation + calibrated PyTorch NN check.
    3) P2 PIT Fundamental ingestion with restatement preservation & zero post-cutoff leakage + Ind-AS normalization.
    4) P3 PIT News deduplication, lexical sentiment, event classification & strict causal cutoff filtering.
    5) P4/P5/P7 Feature ablation (with PIT coverage > 0), adaptive regime selection, and RBAC Data Intelligence endpoints.
    """
    import numpy as np
    import pandas as pd
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.core import database as db_mod
    from app.core.config import settings
    from app.core.migrations import run_migrations
    from app.main import app
    from app.ml.global_equity_engine import (
        _get_or_build_shared_panel,
        compute_bootstrap_ci_detailed,
        train_shared_global_horizon_bundle,
    )
    from app.ml.pit_intelligence import (
        attach_pit_features_to_dates,
        get_pit_fundamental_snapshot,
        get_pit_news_snapshot,
        ingest_pit_fundamental_records,
        ingest_pit_news_events,
    )

    # 1. P0 Bootstrap Audit: exact index pairing, deterministic seed, & block length H
    dates_b = pd.bdate_range("2025-01-01", periods=200)
    rows_b = []
    for d_i, d in enumerate(dates_b):
        for s_i, sym in enumerate(("RELIANCE.NS", "TCS.NS", "NVDA")):
            y_val = 1 if (d_i + s_i) % 2 == 0 else 0
            p_val = 0.72 if (y_val == 1 and d_i % 3 != 0) else 0.31
            rows_b.append({"date": d, "symbol": sym, "y_true": y_val, "cal_prob": p_val})
    df_boot = pd.DataFrame(rows_b)
    ci_a = compute_bootstrap_ci_detailed(df_boot, prob_col="cal_prob", horizon_sessions=63, n_boot=150, seed=42)
    ci_b = compute_bootstrap_ci_detailed(df_boot, prob_col="cal_prob", horizon_sessions=63, n_boot=150, seed=42)
    assert ci_a == ci_b
    assert ci_a["shared_index_verified"] is True
    assert ci_a["block_length"] == 63
    assert ci_a["effective_independent_periods"] == round(200 / 63.0, 2)
    assert 0.0 <= ci_a["ci_low"] <= ci_a["ci_high"] <= 100.0

    # 2. Isolated DB for P2 Fundamentals & P3 News PIT leakage + API RBAC
    eng = create_engine(f"sqlite:///{(tmp_path / 'm14.db').as_posix()}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    run_migrations(eng)
    db = TestingSessionLocal()

    # Ingest Q1 original filing, Q1 restatement (published later), and Q2 future filing
    ingest_pit_fundamental_records(
        db,
        [
            {
                "symbol": "M&M.NS",
                "fiscal_period_end": "2026-03-31",
                "publication_timestamp_utc": "2026-05-10T12:00:00Z",
                "restatement_seq": 1,
                "eps": 24.5,
                "roe_pct": 18.0,
                "debt_to_equity": 0.4,
                "revenue_yoy_pct": 14.2,
                "earnings_surprise_pct": 5.5,
                "source": "NSE_EXCHANGE_FILING",
            },
            {
                "symbol": "M&M.NS",
                "fiscal_period_end": "2026-03-31",
                "publication_timestamp_utc": "2026-07-15T12:00:00Z",
                "restatement_seq": 2,
                "eps": 22.1,
                "roe_pct": 16.5,
                "debt_to_equity": 0.4,
                "revenue_yoy_pct": 11.0,
                "earnings_surprise_pct": 2.0,
                "source": "NSE_RESTATEMENT",
            },
            {
                "symbol": "M&M.NS",
                "fiscal_period_end": "2026-06-30",
                "publication_timestamp_utc": "2026-08-20T12:00:00Z",
                "restatement_seq": 1,
                "eps": 28.0,
                "earnings_surprise_pct": 9.8,
                "source": "NSE_EXCHANGE_FILING",
            },
        ],
    )
    snap_mid = get_pit_fundamental_snapshot(db, "M&M.NS", as_of_utc="2026-06-01T00:00:00Z")
    assert snap_mid["pit_fund_available"] is True
    assert snap_mid["accounting_standard"] == "IND_AS"
    assert snap_mid["latest_record"]["eps"] == 24.5
    assert snap_mid["latest_record"]["restatement_seq"] == 1
    assert snap_mid["latest_record"]["roce_pct"] is not None  # IND_AS normalization applied

    snap_after_rest = get_pit_fundamental_snapshot(db, "M&M.NS", as_of_utc="2026-07-20T00:00:00Z")
    assert snap_after_rest["latest_record"]["eps"] == 22.1
    assert snap_after_rest["restatements_visible"] == 1

    # P3 PIT News deduplication + event classification + causal cutoff
    news_res = ingest_pit_news_events(
        db,
        [
            {"symbol": "RELIANCE.NS", "headline": "Reliance Q1 profit surge and record earnings beat", "publication_timestamp_utc": "2026-06-05T09:00:00Z"},
            {"symbol": "RELIANCE.NS", "headline": "Reliance Q1 profit surge and record earnings beat", "publication_timestamp_utc": "2026-06-05T11:30:00Z"},
            {"symbol": "RELIANCE.NS", "headline": "SEC regulatory warning and investigation delay", "publication_timestamp_utc": "2026-09-01T09:00:00Z"},
        ],
    )
    assert news_res["inserted_events"] == 2
    assert news_res["deduplicated_skipped"] == 1
    ns_early = get_pit_news_snapshot(db, "RELIANCE.NS", as_of_utc="2026-06-15T21:00:00Z", lookback_days=30)
    assert ns_early["events_count"] == 1
    assert ns_early["features"]["news_sentiment_7d"] > 0.0
    assert ns_early["events"][0]["event_type"] == "EARNINGS"

    # Verify causal alignment on DatetimeIndex (zero leakage on dates prior to publication)
    test_idx = pd.bdate_range("2026-05-01", "2026-06-10")
    pit_ts = attach_pit_features_to_dates(db, "M&M.NS", test_idx)
    assert float(pit_ts.loc[pd.Timestamp("2026-05-08"), "pit_fund_available"]) == 0.0
    assert float(pit_ts.loc[pd.Timestamp("2026-05-11"), "pit_fund_available"]) == 1.0
    assert float(pit_ts.loc[pd.Timestamp("2026-06-10"), "earnings_surprise_pct"]) == 5.5

    # 3. Build 3M fixture panel (>600 dates) + ingest PIT across multiple dates to test 180+d holdout & ablation
    rng = np.random.default_rng(14)
    n_fix = 680
    d_fix = pd.bdate_range("2024-01-02", periods=n_fix)
    fixtures = {}
    for idx_s, s_name in enumerate(("RELIANCE.NS", "TCS.NS", "NVDA", "AAPL")):
        drift = 0.0004 + 0.0001 * idx_s
        rets = drift + 0.014 * rng.standard_normal(n_fix)
        px = 100.0 * np.exp(np.cumsum(rets))
        fixtures[s_name] = pd.DataFrame(
            {
                "Open": px * 0.997,
                "High": px * 1.009,
                "Low": px * 0.991,
                "Close": px,
                "Volume": np.full(n_fix, 2_000_000.0),
            },
            index=d_fix,
        )
        # Seed historical quarterly PIT records along the fixture timeline to verify multimodal ablation stage activates
        ingest_pit_fundamental_records(
            db,
            [
                {
                    "symbol": s_name,
                    "fiscal_period_end": d_fix[k].strftime("%Y-%m-%d"),
                    "publication_timestamp_utc": d_fix[k].strftime("%Y-%m-%dT12:00:00Z"),
                    "eps": 10.0 + 0.5 * (k // 60),
                    "earnings_surprise_pct": 3.0 if k % 120 == 0 else -1.5,
                    "revenue_yoy_pct": 12.0,
                }
                for k in range(80, n_fix, 65)
            ],
        )

    panel_m14 = _get_or_build_shared_panel(force_refresh=True, custom_fixtures=fixtures, db=db)
    assert panel_m14["pit_summary"]["pit_fund_rows_attached"] > 0
    b_3m = train_shared_global_horizon_bundle("3M", panel=panel_m14, force_refresh=True)
    ev_3m = b_3m["evaluation"]
    assert ev_3m["overall"]["unique_dates"] >= 120
    assert ev_3m["non_overlapping_eval"]["applicable"] is True
    assert ev_3m["non_overlapping_eval"]["independent_cycles_count"] >= 2
    assert "adaptive_regime_eval" in ev_3m
    assert ev_3m["adaptive_regime_eval"]["validation_selected_mode"] in ("pooled", "regime_gated_2state", "regime_gated_4state")
    assert "1_ohlcv_technical_only" in ev_3m["feature_ablation"]["stages"]
    assert ev_3m["feature_ablation"]["stages"]["3_plus_pit_fundamentals"]["supported"] is True
    assert ev_3m["feature_ablation"]["pit_fund_holdout_coverage_pct"] > 50.0
    assert "fundamental_only_pit" in ev_3m["model_comparison"]

    # 4. API RBAC & Data Intelligence endpoint roundtrip
    def override_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[db_mod.get_db] = override_db
    try:
        client = TestClient(app)
        viewer_h = {"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "viewer"}

        assert client.post("/api/v1/universal/data-intelligence/fundamentals", json={"records": []}).status_code == 401
        assert client.post("/api/v1/universal/data-intelligence/news", json={"events": []}, headers=viewer_h).status_code == 403

        r_di = client.get("/api/v1/universal/data-intelligence/M&M.NS?as_of_utc=2026-06-01T00:00:00Z")
        assert r_di.status_code == 200
        di_j = r_di.json()
        assert di_j["data_quality_score"] >= 75.0
        assert di_j["fundamentals"]["latest_record"]["eps"] == 24.5

        r_di_empty = client.get("/api/v1/universal/data-intelligence/HDFCBANK.NS")
        assert r_di_empty.status_code == 200
        assert r_di_empty.json()["fundamentals"]["provenance_status"] == "UNAVAILABLE_OFFLINE_NO_FABRICATION"
        assert len(r_di_empty.json()["limitations"]) >= 2
    finally:
        app.dependency_overrides.clear()
        db.close()
        eng.dispose()


def test_autonomous_coordinator_rbac_and_config():
    """Verify autonomous self-training endpoints, RBAC, and config state updates cleanly."""
    from fastapi.testclient import TestClient
    from app.core.config import settings
    from app.ml.autonomous_trainer import autonomous_coordinator

    op_h = {"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "mlops_operator"}
    viewer_h = {"X-API-Key": settings.API_ADMIN_KEY, "X-Role": "viewer"}

    client = TestClient(app)
    r_st = client.get("/api/v1/universal/global-equity/autonomous/status")
    assert r_st.status_code == 200
    st = r_st.json()
    assert "enabled" in st and "cycles_completed" in st

    # Mutation endpoints enforce RBAC
    assert client.post("/api/v1/universal/global-equity/autonomous/trigger").status_code == 401
    assert client.post("/api/v1/universal/global-equity/autonomous/config", json={"enabled": False}, headers=viewer_h).status_code == 403

    r_cfg = client.post(
        "/api/v1/universal/global-equity/autonomous/config",
        json={"enabled": False, "interval_minutes": 120},
        headers=op_h,
    )
    assert r_cfg.status_code == 200
    assert r_cfg.json()["enabled"] is False
    assert r_cfg.json()["interval_minutes"] == 120

    # Restore default enabled=True
    autonomous_coordinator.set_config(enabled=True, interval_minutes=180)


def test_orderblock_terminal_and_chart_endpoints():
    """Verify Market Picture breadth, Sector Flow, Dual OB Boards & SMC zone chart endpoints."""
    from fastapi.testclient import TestClient

    client = TestClient(app)
    r_term = client.get("/api/v1/analytics/orderblock/terminal?exchange=ALL")
    assert r_term.status_code == 200
    term = r_term.json()
    assert term["total_scanned"] >= 5
    assert "bullish_breadth_pct" in term["market_picture"]
    assert len(term["sector_flow"]) >= 1
    assert len(term["bullish_board"]) >= 1

    r_chart = client.get("/api/v1/analytics/orderblock/chart/RELIANCE.NS?days=60")
    assert r_chart.status_code == 200
    ch = r_chart.json()
    assert ch["currency_symbol"] == "₹"
    assert ch["data_source"] != "synthetic_fallback"
    assert len(ch["candles"]) >= 30
    assert ch["bsl_level"] >= ch["ssl_level"]


