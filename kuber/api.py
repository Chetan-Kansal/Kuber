"""FastAPI REST service & web dashboard backend for Kuber."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import numpy as np
from pydantic import BaseModel

from kuber.aladdin_analytics import (
    compute_asset_class_drilldown,
    compute_factor_correlation_matrix,
    evaluate_risk_limits,
    run_multi_scenario_matrix,
)
from kuber.backtest import run_out_of_sample_backtest
from kuber.data_loader import (
    DEFAULT_WATCHLIST,
    compute_factor_and_asset_returns,
    fetch_live_quotes,
    fetch_prices,
    is_india_watchlist,
    select_watchlist_for_event,
)
from kuber.factor_engine import fit_factor_models, run_stress_test
from kuber.fundamentals import fetch_asset_profiles
from kuber.news_llm import fetch_live_headlines, translate_event_with_llm
from kuber.optimizer import optimize_rebalance
from kuber.portfolio import compute_portfolio_risk, parse_holdings_csv
from kuber.presenter import display_name, signal_badge
from kuber.scenarios import (
    compute_analog_means,
    compute_historical_analog_returns,
    find_similar_historical_windows,
    map_event_to_scenario,
)
from kuber.style_factors import compute_style_exposures

app = FastAPI(title="Kuber Risk & Scenario Engine", version="1.0.0")
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class AnalyzeRequest(BaseModel):
    event: str
    tickers: list[str] | None = None
    horizon: int = 5
    live_news: bool = True
    lmstudio_model: str | None = "qwen/qwen3-vl-8b"
    holdings: dict[str, float] | None = None


class CsvImportRequest(BaseModel):
    csv_text: str


@app.get("/")
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "Kuber"}


@app.post("/api/import-csv")
def import_csv(req: CsvImportRequest) -> dict[str, dict[str, float]]:
    try:
        holdings = parse_holdings_csv(req.csv_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"holdings": holdings}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    raw_tickers = [t.strip().upper() for t in req.tickers if t.strip()] if req.tickers else None
    tickers = list(req.holdings.keys()) if req.holdings else select_watchlist_for_event(req.event, raw_tickers)
    market_region = "India" if is_india_watchlist(tickers) else "US"

    headlines = []
    mapper = "Rule-based mapper"
    if req.live_news:
        try:
            headlines = fetch_live_headlines(req.event, max_items=6, market_region=market_region)
        except Exception:
            headlines = []
        scenario, mapper = translate_event_with_llm(
            req.event,
            headlines,
            lmstudio_model=req.lmstudio_model,
            horizon_days=req.horizon,
            market_region=market_region,
        )
    else:
        scenario = map_event_to_scenario(req.event)

    prices = fetch_prices(tickers, start="1998-01-01")
    live_quotes = fetch_live_quotes(tickers)
    asset_ret, factor_ret = compute_factor_and_asset_returns(prices, tickers)

    try:
        profiles = fetch_asset_profiles(tickers)
    except Exception:
        profiles = {}

    models = fit_factor_models(asset_ret, factor_ret, crisis_regime=True)
    sim_paths: dict = {}
    stress_results, port_summary = run_stress_test(
        models=models,
        factor_returns=factor_ret,
        factor_shocks=scenario.factor_shocks,
        horizon_days=req.horizon,
        vol_multiplier=scenario.vol_multiplier,
        n_sims=5000,
        persistent=req.horizon >= 30,
        profiles=profiles or None,
        sim_paths_out=sim_paths,
    )

    analogs = compute_historical_analog_returns(prices, scenario.analog_events, tickers)
    twins = find_similar_historical_windows(
        prices=prices,
        factor_returns=factor_ret,
        factor_shocks=scenario.factor_shocks,
        tickers=tickers,
        window_days=req.horizon,
        top_k=5,
    )
    analog_means = compute_analog_means(analogs + twins, tickers, window_days=req.horizon)
    style_exposures = compute_style_exposures(prices, tickers, profiles=profiles or None)

    def _blended(r) -> float:
        am = analog_means.get(r.ticker)
        return (0.75 * r.shock_expected_pct + 0.25 * am) if am is not None else r.shock_expected_pct

    stress_sorted = sorted(stress_results, key=_blended, reverse=True)
    def _safe_px(sym: str) -> float:
        if live_quotes.get(sym):
            return float(live_quotes[sym])
        if sym in prices.columns:
            s = prices[sym].dropna()
            if not s.empty:
                return float(s.iloc[-1])
        return 0.0

    latest_px_map = {t: _safe_px(t) for t in tickers}
    valid_tickers = [t for t in tickers if latest_px_map.get(t, 0.0) > 0.0 and t in models]
    if not valid_tickers:
        raise HTTPException(
            status_code=400,
            detail=f"No valid market data found for ticker(s): {', '.join(tickers)}. Check symbol spelling.",
        )

    skipped_tickers = [t for t in tickers if t not in valid_tickers]

    portfolio_report = (
        compute_portfolio_risk(req.holdings, latest_px_map, sim_paths)
        if req.holdings
        else None
    )
    current_weights = (
        {p.ticker: p.weight_pct / 100.0 for p in portfolio_report.positions}
        if portfolio_report
        else {t: 1.0 / max(1, len(valid_tickers)) for t in valid_tickers}
    )
    rebalance = optimize_rebalance(valid_tickers, current_weights, sim_paths)
    factor_correlation = compute_factor_correlation_matrix(factor_ret)
    asset_class_drilldown = compute_asset_class_drilldown(portfolio_report, profiles)
    compliance_alerts = evaluate_risk_limits(portfolio_report, port_summary)
    scenario_matrix = run_multi_scenario_matrix(
        models=models,
        factor_returns=factor_ret,
        tickers=valid_tickers,
        horizon_days=req.horizon,
        holdings=req.holdings,
        latest_px_map=latest_px_map,
    )

    assets_out = []
    for r in stress_sorted:
        blend_val = _blended(r)
        px = latest_px_map.get(r.ticker, 0.0)
        assets_out.append({
            "ticker": r.ticker,
            "name": display_name(r.ticker, profiles),
            "price": round(px, 2),
            "target_price": round(px * (1.0 + blend_val / 100.0), 2),
            "expected_pct": round(blend_val, 2),
            "p05_pct": round(r.mc_p05_pct, 2),
            "p95_pct": round(r.mc_p95_pct, 2),
            "var_95_pct": round(r.var_95_pct, 2),
            "r_squared": round(r.r_squared, 2),
            "top_driver": r.top_driver,
            "signal": signal_badge(blend_val, r.var_95_pct),
            "style_tag": style_exposures[r.ticker].summary_tag if r.ticker in style_exposures else "",
        })

    # Compute Monte Carlo distribution histogram (30 bins) for institutional tail-risk chart
    if sim_paths:
        weights_vec = (
            {p.ticker: p.weight_pct / 100.0 for p in portfolio_report.positions}
            if portfolio_report
            else {t: 1.0 / max(1, len(sim_paths)) for t in sim_paths}
        )
        port_ret_paths = np.zeros(len(next(iter(sim_paths.values()))), dtype=float)
        for t, arr in sim_paths.items():
            port_ret_paths += weights_vec.get(t, 0.0) * arr
        counts, edges = np.histogram(port_ret_paths * 100.0, bins=28)
        mc_histogram = {
            "bins": [round(float((edges[i] + edges[i + 1]) / 2.0), 2) for i in range(len(counts))],
            "counts": [int(c) for c in counts],
            "var_95_pct": round(float(-np.percentile(port_ret_paths * 100.0, 5)), 2),
        }
    else:
        mc_histogram = {"bins": [], "counts": [], "var_95_pct": 0.0}

    return {
        "scenario": scenario.name,
        "mapper": mapper,
        "market_region": market_region,
        "horizon": req.horizon,
        "calibration_days": len(asset_ret),
        "shocks": scenario.factor_shocks,
        "transmission_channels": scenario.transmission_channels,
        "headlines": [asdict(h) for h in headlines],
        "assets": assets_out,
        "portfolio_summary": port_summary,
        "portfolio_report": asdict(portfolio_report) if portfolio_report else None,
        "rebalance_trades": [asdict(tr) for tr in rebalance],
        "mc_histogram": mc_histogram,
        "skipped_tickers": skipped_tickers,
        "factor_correlation": factor_correlation,
        "asset_class_drilldown": asset_class_drilldown,
        "compliance_alerts": compliance_alerts,
        "scenario_matrix": scenario_matrix,
        "twins": twins,
    }


@app.get("/api/backtest")
def backtest() -> dict[str, Any]:
    prices = fetch_prices(DEFAULT_WATCHLIST, start="2020-01-01")
    scores, summary = run_out_of_sample_backtest(prices, DEFAULT_WATCHLIST, horizon_days=5, crisis_regime=True)
    return {"scores": [asdict(s) for s in scores], "summary": summary}
