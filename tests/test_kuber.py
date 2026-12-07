"""Offline unit & integration test suite for Kuber."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from kuber.api import app
from kuber.data_loader import INDIA_WATCHLIST, DEFAULT_WATCHLIST, select_watchlist_for_event
from kuber.factor_engine import fit_factor_models, run_stress_test
from kuber.news_llm import _dict_to_scenario, _extract_json
from kuber.optimizer import optimize_rebalance
from kuber.portfolio import compute_portfolio_risk
from kuber.presenter import detect_query_mode, format_price
from kuber.scenarios import find_similar_historical_windows, map_event_to_scenario
from kuber.style_factors import compute_style_exposures


def _synthetic_market_data(n_days: int = 320):
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    mkt = rng.normal(0.0004, 0.01, size=n_days)
    oil = rng.normal(0.0002, 0.02, size=n_days)
    vix = -120.0 * mkt + rng.normal(0.0, 0.8, size=n_days)

    factor_ret = pd.DataFrame({"Market": mkt, "Oil": oil, "VIX": vix}, index=dates)
    asset_ret = pd.DataFrame(
        {
            "NVDA": 1.6 * mkt - 0.1 * oil + rng.normal(0.0, 0.012, size=n_days),
            "XOM": 0.6 * mkt + 0.5 * oil + rng.normal(0.0, 0.01, size=n_days),
            "GLD": -0.2 * mkt + 0.1 * oil + rng.normal(0.0, 0.008, size=n_days),
        },
        index=dates,
    )
    prices = 100.0 * (1.0 + asset_ret).cumprod()
    return prices, asset_ret, factor_ret


def test_factor_engine_and_student_t_stress():
    _, asset_ret, factor_ret = _synthetic_market_data()
    models = fit_factor_models(asset_ret, factor_ret, crisis_regime=True)
    assert set(models.keys()) == {"NVDA", "XOM", "GLD"}
    assert models["NVDA"].betas["Market"] > 1.0
    assert models["XOM"].betas["Oil"] > 0.3

    sim_paths: dict = {}
    results, port_summary = run_stress_test(
        models=models,
        factor_returns=factor_ret,
        factor_shocks={"Market": -0.04, "Oil": 0.20, "VIX": 8.0},
        horizon_days=5,
        n_sims=2000,
        sim_paths_out=sim_paths,
    )
    assert len(results) == 3
    assert set(sim_paths.keys()) == {"NVDA", "XOM", "GLD"}
    assert port_summary["cvar_95_pct"] >= port_summary["var_95_pct"]


def test_portfolio_component_var_and_optimizer():
    _, asset_ret, factor_ret = _synthetic_market_data()
    models = fit_factor_models(asset_ret, factor_ret)
    sim_paths: dict = {}
    run_stress_test(
        models=models,
        factor_returns=factor_ret,
        factor_shocks={"Market": -0.04, "Oil": 0.20, "VIX": 8.0},
        horizon_days=5,
        n_sims=2000,
        sim_paths_out=sim_paths,
    )
    holdings = {"NVDA": 40, "XOM": 25, "GLD": 20}
    latest_px = {"NVDA": 130.0, "XOM": 160.0, "GLD": 340.0}
    report = compute_portfolio_risk(holdings, latest_px, sim_paths)
    assert report is not None
    assert abs(sum(p.risk_share_pct for p in report.positions) - 100.0) < 1e-4
    assert report.diversification_benefit >= 0.0

    cw = {p.ticker: p.weight_pct / 100.0 for p in report.positions}
    trades = optimize_rebalance(["NVDA", "XOM", "GLD"], cw, sim_paths, max_weight=0.5)
    assert abs(sum(t.target_weight_pct for t in trades) - 100.0) < 1e-4
    assert all(t.target_weight_pct <= 50.01 for t in trades)


def test_style_factors_and_historical_twins():
    prices, _, factor_ret = _synthetic_market_data()
    exposures = compute_style_exposures(prices, ["NVDA", "XOM", "GLD"])
    assert set(exposures.keys()) == {"NVDA", "XOM", "GLD"}

    twins = find_similar_historical_windows(
        prices=prices,
        factor_returns=factor_ret,
        factor_shocks={"Market": -0.03, "Oil": 0.05, "VIX": 4.0},
        tickers=["NVDA", "XOM", "GLD"],
        window_days=5,
        top_k=3,
    )
    assert len(twins) == 3


def test_watchlist_routing_and_news_guardrail():
    assert select_watchlist_for_event("indian market nifty 50 outlook", None) == INDIA_WATCHLIST
    assert select_watchlist_for_event("Nvidia stock today", None) == DEFAULT_WATCHLIST
    assert detect_query_mode("indian market headlines today", DEFAULT_WATCHLIST) == "market"
    assert detect_query_mode("Nvidia stock today", DEFAULT_WATCHLIST) == "spotlight"
    assert detect_query_mode("Iran war oil crisis", DEFAULT_WATCHLIST) == "crisis"
    assert format_price("RELIANCE.NS", 1350.5) == "₹1,350.50"
    assert format_price("^NSEI", 25600.0) == "25,600.00"

    parsed = _extract_json('<think>reasoning</think>\n{"name": "Test", "factor_shocks": {"Market": 0.05}}')
    assert parsed["name"] == "Test"

    # Negative shock query with positive LLM Market shock must trigger calibrated crisis fallback
    spec = _dict_to_scenario(
        {"name": "Bad Bull", "factor_shocks": {"Market": 0.02}},
        "ai bubble burst impact on nasdaq",
    )
    assert spec.factor_shocks["Market"] < 0


def test_fastapi_health():
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_broker_csv_importer_and_api():
    client = TestClient(app)
    zerodha_csv = "Instrument,Qty.,Exchange\nRELIANCE,10,NSE\nTCS,5,NSE\n"
    resp = client.post("/api/import-csv", json={"csv_text": zerodha_csv})
    assert resp.status_code == 200
    assert resp.json()["holdings"] == {"RELIANCE.NS": 10.0, "TCS.NS": 5.0}

    us_csv = "Symbol,Shares\nNVDA,40\nSPY,15\n"
    resp2 = client.post("/api/import-csv", json={"csv_text": us_csv})
    assert resp2.status_code == 200
    assert resp2.json()["holdings"] == {"NVDA": 40.0, "SPY": 15.0}
