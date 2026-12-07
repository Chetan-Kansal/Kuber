"""CLI entry point for Kuber scenario & stress-test analysis."""

from __future__ import annotations

import argparse
from tabulate import tabulate

from kuber.alpha_engine import run_walk_forward_alpha_backtest, score_live_alpha
from kuber.backtest import run_out_of_sample_backtest
from kuber.commodity_curve import fetch_oil_curve_signal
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
from kuber.multi_agent import simulate_market_agents
from kuber.news_llm import fetch_live_headlines, translate_event_with_llm
from kuber.portfolio import compute_portfolio_risk, load_portfolio_file
from kuber.presenter import format_price, render_brief
from kuber.scenarios import (
    compute_analog_means,
    compute_historical_analog_returns,
    find_similar_historical_windows,
    map_event_to_scenario,
)
from kuber.style_factors import compute_style_exposures
from kuber.tracker import log_prediction, verify_predictions


def _format_price(ticker: str, value: float) -> str:
    if ticker.endswith((".NS", ".BO")):
        return f"₹{value:,.2f}"
    if ticker.startswith("^"):
        return f"{value:,.2f}"
    return f"${value:,.2f}"


def _signal_label(blend_pct: float, var_pct: float) -> str:
    if blend_pct >= 2.5:
        return "Bullish"
    if blend_pct >= 0.5:
        return "Mild Gain"
    if blend_pct <= -2.5 or var_pct >= 18.0:
        return "High Risk"
    if blend_pct <= -0.5:
        return "Caution"
    return "Neutral"


def _simple_reason(r, prof) -> str:
    parts = [f"Driven by {r.top_driver}"]
    if prof and prof.last_eps_surprise_pct is not None:
        parts.append(f"EPS {prof.last_eps_surprise_pct:+.1f}%")
    if prof and prof.atm_iv_pct is not None and prof.atm_iv_pct > 50:
        parts.append(f"High IV {prof.atm_iv_pct:.0f}%")
    return " | ".join(parts)


def _run_alpha_mode(tickers: list[str], start: str, horizon: int) -> None:
    print("=" * 84)
    print(f"KUBER SMART ALLOCATION — WHERE TO PUT YOUR MONEY ({horizon}-DAY REBALANCE)")
    print("=" * 84)
    prices = fetch_prices(tickers, start=start)
    picks = score_live_alpha(prices, tickers, horizon_days=horizon)
    if not picks:
        print("Not enough overlapping history/tickers for alpha ranking (need >= 3 tickers).")
        return

    def _alpha_action(z: float) -> str:
        if z >= 0.75:
            return "Top Pick"
        if z >= 0.15:
            return "Overweight"
        if z <= -0.75:
            return "Avoid / Trim"
        return "Hold Small"

    rows = [
        [
            p.ticker,
            _format_price(p.ticker, float(prices[p.ticker].dropna().iloc[-1])),
            f"{p.expected_excess_pct:+.2f}%",
            f"{p.momentum_20d_pct:+.1f}%",
            f"{p.vol_20d_ann_pct:.1f}%",
            f"{p.risk_parity_weight_pct:.1f}%",
            _alpha_action(p.alpha_z),
        ]
        for p in picks
    ]
    print("\nRanked Stocks & How Much to Invest in Each (Balanced for Risk):")
    print(tabulate(
        rows,
        headers=["Ticker", "Today", "Vs Peers", "1-Mo Trend", "Risk (Vol)", "Suggested %", "Action"],
        tablefmt="github",
    ))

    wf = run_walk_forward_alpha_backtest(prices, tickers, horizon_days=horizon, cost_bps=10.0)
    top_pick = picks[0]
    safest_big = max(picks, key=lambda p: p.risk_parity_weight_pct)
    print("\nPlain-English Summary:")
    print(f"  - Best Ranked Opportunity: {top_pick.ticker} ({top_pick.expected_excess_pct:+.2f}% vs peers, Risk {top_pick.vol_20d_ann_pct:.0f}% -> Suggested {top_pick.risk_parity_weight_pct:.1f}%)")
    print(f"  - Largest Safe Position:   {safest_big.ticker} (Suggested {safest_big.risk_parity_weight_pct:.1f}% because its risk is lower at {safest_big.vol_20d_ann_pct:.0f}%)")
    print(f"  - 18-Year Track Record ({wf.periods_tested} {wf.horizon_days}-day periods, after fees):")
    print(f"      Kuber Portfolio: {wf.long_top_cagr_pct:+.1f}%/yr avg | Worst Crash: {wf.long_top_max_dd_pct:.1f}% | Risk-Adj Score (Sharpe): {wf.long_top_sharpe:.2f}")
    print(f"      Equal-Split:     {wf.benchmark_cagr_pct:+.1f}%/yr avg | Worst Crash: {wf.benchmark_max_dd_pct:.1f}% | Risk-Adj Score (Sharpe): {wf.benchmark_sharpe:.2f}")


def _run_backtest_mode(tickers: list[str], start: str, horizon: int, crisis_regime: bool) -> None:
    print("=" * 88)
    print(f"KUBER — OUT-OF-SAMPLE HISTORICAL BACKTEST (HORIZON: {horizon}D | CRISIS REGIME: {crisis_regime})")
    print("=" * 88)
    prices = fetch_prices(tickers, start=start)
    scores, summary = run_out_of_sample_backtest(
        prices=prices,
        tickers=tickers,
        horizon_days=horizon,
        crisis_regime=crisis_regime,
    )
    rows = [
        [
            s.label,
            s.event_date,
            s.n_assets,
            f"{s.directional_acc_pct:.1f}%",
            f"{s.rank_corr:+.2f}",
            f"{s.interval_coverage_pct:.1f}%",
            f"{s.mae_pct:.2f}%",
        ]
        for s in scores
    ]
    print(tabulate(
        rows,
        headers=["Event", "Date", "Assets", "Dir Acc", "Rank Corr", "5-95% Cov", "MAE"],
        tablefmt="github",
    ))
    print("\nAggregate Out-of-Sample Scorecard:")
    print(
        f"  Events: {int(summary['events_tested'])} | "
        f"Directional Accuracy: {summary['overall_directional_acc_pct']:.1f}% | "
        f"Mean Rank Corr: {summary['mean_rank_corr']:+.2f} | "
        f"5-95% Interval Coverage: {summary['overall_interval_coverage_pct']:.1f}% (target ~90%) | "
        f"MAE: {summary['overall_mae_pct']:.2f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kuber: Real-world geopolitical & macro scenario stress-test engine."
    )
    parser.add_argument(
        "--event",
        type=str,
        default=None,
        help="Real-world event description (e.g. 'Iran war oil crisis', 'Russia Ukraine escalation', 'Jensen Huang AI chip export ban').",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Real market tickers to analyze (auto-selects India or US watchlist if omitted).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Event shock horizon in trading days (default: 5).",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="1998-01-01",
        help="Historical start date for factor calibration (default: 1998-01-01).",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=5000,
        help="Monte Carlo simulation paths (default: 5000).",
    )
    parser.add_argument(
        "--live-news",
        action="store_true",
        help="Fetch live Google News RSS headlines for the event and use LLM translation if API key or Ollama is set.",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Local open-source Ollama model name (e.g. 'qwen2.5:7b', 'llama3.2') for offline/free LLM translation.",
    )
    parser.add_argument(
        "--lmstudio-model",
        type=str,
        default=None,
        help="Local LM Studio model ID (e.g. 'local-model' or model name loaded in LM Studio server at localhost:1234).",
    )
    parser.add_argument(
        "--no-crisis-regime",
        action="store_true",
        help="Disable crisis-regime VIX up-weighting in factor calibration.",
    )
    parser.add_argument(
        "--no-fundamentals",
        action="store_true",
        help="Skip fetching live fundamentals, earnings surprises, and options IV.",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Show full quant tables (R^2, CVaR, factor betas, historical twin dates, and agent breakdown).",
    )
    parser.add_argument(
        "--persistent",
        action="store_true",
        help="Model Stage-2 multi-month earnings recession & margin compression (auto-on when horizon >= 30).",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run strict out-of-sample historical backtest across past shocks.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare previously logged predictions against actual market closes.",
    )
    parser.add_argument(
        "--alpha",
        action="store_true",
        help="Run cross-sectional ML alpha ranking, risk-parity sizing, and walk-forward Sharpe/IC backtest.",
    )
    parser.add_argument(
        "--portfolio",
        type=str,
        default=None,
        help="Path to portfolio JSON (e.g. portfolio.example.json) for dollar/rupee P&L and Component VaR.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run all 4 IEEE/Springer empirical ablation studies and export LaTeX/JSON.",
    )
    args = parser.parse_args()
    crisis_regime = not args.no_crisis_regime

    if args.verify:
        verify_predictions()
        return

    if args.benchmark:
        from kuber.research_benchmark import run_all_benchmarks
        run_all_benchmarks()
        return

    portfolio_holdings = load_portfolio_file(args.portfolio) if args.portfolio else None
    default_tickers = list(portfolio_holdings.keys()) if portfolio_holdings else args.tickers

    if args.alpha:
        _run_alpha_mode(default_tickers or DEFAULT_WATCHLIST, args.start, args.horizon)
        return

    if args.backtest:
        _run_backtest_mode(default_tickers or DEFAULT_WATCHLIST, args.start, args.horizon, crisis_regime)
        return

    def _clean_interactive_query(raw: str) -> str:
        s = raw.strip()
        while s.lower() in {"./ask", "ask"} or s.lower().startswith(("./ask ", "ask ")):
            if s.lower() in {"./ask", "ask"}:
                return ""
            for prefix in ("./ask ", "ask "):
                if s.lower().startswith(prefix):
                    s = s[len(prefix):].strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1].strip()
        return s

    if not args.event:
        print("Kuber Interactive Mode (type any event, 'backtest', 'verify', or 'quit')")
        while True:
            try:
                user_input = input("\nKuber > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not user_input or user_input.lower() in {"q", "quit", "exit"}:
                return
            if user_input.lower() == "backtest":
                _run_backtest_mode(args.tickers or DEFAULT_WATCHLIST, args.start, args.horizon, crisis_regime)
                continue
            if user_input.lower() == "verify":
                verify_predictions()
                continue
            cleaned = _clean_interactive_query(user_input)
            if not cleaned:
                continue
            resolved_tickers = select_watchlist_for_event(cleaned, default_tickers)
            _run_event_analysis(
                event_text=cleaned,
                tickers=resolved_tickers,
                start=args.start,
                horizon=args.horizon,
                sims=args.sims,
                live_news=args.live_news,
                ollama_model=args.ollama_model,
                lmstudio_model=args.lmstudio_model,
                crisis_regime=crisis_regime,
                with_fundamentals=not args.no_fundamentals,
                detailed=args.detailed,
                persistent=args.persistent or args.horizon >= 30,
                portfolio_holdings=portfolio_holdings,
            )
        return

    resolved_tickers = select_watchlist_for_event(args.event, default_tickers)
    _run_event_analysis(
        event_text=args.event,
        tickers=resolved_tickers,
        start=args.start,
        horizon=args.horizon,
        sims=args.sims,
        live_news=args.live_news,
        ollama_model=args.ollama_model,
        lmstudio_model=args.lmstudio_model,
        crisis_regime=crisis_regime,
        with_fundamentals=not args.no_fundamentals,
        detailed=args.detailed,
        persistent=args.persistent or args.horizon >= 30,
        portfolio_holdings=portfolio_holdings,
    )


def _run_event_analysis(
    event_text: str,
    tickers: list[str],
    start: str,
    horizon: int,
    sims: int,
    live_news: bool,
    ollama_model: str | None,
    lmstudio_model: str | None,
    crisis_regime: bool,
    with_fundamentals: bool = True,
    detailed: bool = False,
    persistent: bool = False,
    portfolio_holdings: dict[str, float] | None = None,
) -> None:
    headlines = []
    mapper_label = "Rule-based mapper"
    market_region = "India" if is_india_watchlist(tickers) else "US"
    if live_news:
        print(f"Fetching live news & analyzing '{event_text}'...", flush=True)
        try:
            headlines = fetch_live_headlines(
                event_text, max_items=6, market_region=market_region
            )
        except Exception as exc:
            print(f"[warn] Could not fetch live headlines: {exc}")
        scenario, mapper_label = translate_event_with_llm(
            event_text,
            headlines,
            ollama_model=ollama_model,
            lmstudio_model=lmstudio_model,
            horizon_days=horizon,
            market_region=market_region,
        )
    else:
        scenario = map_event_to_scenario(event_text)

    if detailed:
        print("=" * 88)
        print(f"SCENARIO: {scenario.name}")
        print(f"INPUT:    {event_text}")
        print(f"MAPPER:   {mapper_label} | CRISIS REGIME: {crisis_regime}")
        print(f"HORIZON:  {horizon} trading days | MONTE CARLO PATHS: {sims} | VOL MULT: {scenario.vol_multiplier}x")
        print("=" * 88)

        if headlines:
            print("\n[0] Live Headlines Fetched:")
            for h in headlines:
                print(f"  - [{h.source}] {h.title}")

        print("\n[1] Transmission Channels:")
        for ch in scenario.transmission_channels:
            print(f"  - {ch}")

        print("\n[2] Calibrated Factor Shocks:")
        shock_rows = []
        for k, v in scenario.factor_shocks.items():
            unit = "pts/pp" if k in {"VIX", "Rates10Y"} else "%"
            val_str = f"{v:+.2f}" if k in {"VIX", "Rates10Y"} else f"{v*100:+.1f}%"
            shock_rows.append([k, val_str, unit])
        print(tabulate(shock_rows, headers=["Factor", "Shock", "Unit"], tablefmt="simple"))
        print(f"\n[3] Fetching real market data for {tickers} (since {start})...")

    prices = fetch_prices(tickers, start=start)
    live_quotes = fetch_live_quotes(tickers)
    asset_ret, factor_ret = compute_factor_and_asset_returns(prices, tickers)
    if detailed:
        print(f"    Calibrated on {len(asset_ret)} trading days ({asset_ret.index.min().date()} to {asset_ret.index.max().date()}).")

    profiles = {}
    if with_fundamentals:
        if detailed:
            print("    Fetching fundamentals, earnings surprises, options IV & volume flow...")
        try:
            profiles = fetch_asset_profiles(tickers)
        except Exception as exc:
            if detailed:
                print(f"    [warn] Fundamentals/options fetch skipped: {exc}")

    oil_curve = None
    if persistent or abs(scenario.factor_shocks.get("Oil", 0.0)) >= 0.08:
        oil_curve = fetch_oil_curve_signal()

    models = fit_factor_models(asset_ret, factor_ret, crisis_regime=crisis_regime)
    sim_paths: dict = {}
    stress_results, port_summary = run_stress_test(
        models=models,
        factor_returns=factor_ret,
        factor_shocks=scenario.factor_shocks,
        horizon_days=horizon,
        vol_multiplier=scenario.vol_multiplier,
        n_sims=sims,
        persistent=persistent,
        profiles=profiles or None,
        sim_paths_out=sim_paths,
    )

    def _safe_px(sym: str) -> float:
        if live_quotes.get(sym):
            return float(live_quotes[sym])
        if sym in prices.columns:
            s = prices[sym].dropna()
            if not s.empty:
                return float(s.iloc[-1])
        return 0.0

    latest_px_map = {t: _safe_px(t) for t in tickers}
    portfolio_report = (
        compute_portfolio_risk(portfolio_holdings, latest_px_map, sim_paths)
        if portfolio_holdings
        else None
    )
    style_exposures = compute_style_exposures(prices, tickers, profiles=profiles or None)

    agents, flow_scores = simulate_market_agents(
        scenario, stress_results, models, profiles=profiles or None
    )
    analogs = compute_historical_analog_returns(prices, scenario.analog_events, tickers)
    twins = find_similar_historical_windows(
        prices=prices,
        factor_returns=factor_ret,
        factor_shocks=scenario.factor_shocks,
        tickers=tickers,
        window_days=horizon,
        top_k=5,
    )
    combined_analogs = analogs + twins
    analog_means = compute_analog_means(combined_analogs, tickers, window_days=horizon)

    def _blended(r) -> float:
        am = analog_means.get(r.ticker)
        return (0.75 * r.shock_expected_pct + 0.25 * am) if am is not None else r.shock_expected_pct

    stress_sorted = sorted(stress_results, key=_blended, reverse=True)

    # Auto-log every prediction for future ./ask verify checks
    base_date_str = str(prices.index[-1].date())
    log_items = []
    for r in stress_sorted:
        blend_val = _blended(r)
        last_px = float(prices[r.ticker].dropna().iloc[-1]) if r.ticker in prices.columns else 0.0
        target_px = last_px * (1.0 + blend_val / 100.0)
        log_items.append({
            "ticker": r.ticker,
            "base_px": last_px,
            "target_px": target_px,
            "expected_pct": blend_val,
            "p05_pct": r.mc_p05_pct,
            "p95_pct": r.mc_p95_pct,
        })
    log_prediction(
        event_text=event_text,
        scenario_name=scenario.name,
        horizon_days=horizon,
        base_date=base_date_str,
        mapper_label=mapper_label,
        items=log_items,
    )

    if not detailed:
        render_brief(
            event_text=event_text,
            scenario=scenario,
            horizon=horizon,
            mapper_label=mapper_label,
            headlines=headlines,
            stress_sorted=stress_sorted,
            blended_fn=_blended,
            prices=prices,
            profiles=profiles,
            models=models,
            port_summary=port_summary,
            analogs=analogs,
            twins=twins,
            tickers=tickers,
            oil_curve=oil_curve,
            portfolio_report=portfolio_report,
            style_exposures=style_exposures,
        )
        return

    print("\n[4] Asset Stress-Test & Risk Impact (Sorted by Blended Forecast):")
    table_rows = []
    for r in stress_sorted:
        am = analog_means.get(r.ticker)
        am_str = f"{am:+.2f}%" if am is not None else "N/A"
        blend_val = _blended(r)
        last_px = live_quotes.get(r.ticker) or (
            float(prices[r.ticker].dropna().iloc[-1]) if r.ticker in prices.columns else 0.0
        )
        target_px = last_px * (1.0 + blend_val / 100.0)
        table_rows.append([
            r.ticker,
            format_price(r.ticker, last_px),
            format_price(r.ticker, target_px),
            f"{r.shock_expected_pct:+.2f}%",
            am_str,
            f"{blend_val:+.2f}%",
            f"{r.mc_p05_pct:+.2f}%",
            f"{r.mc_p95_pct:+.2f}%",
            f"{r.var_95_pct:.2f}%",
            f"{r.r_squared:.2f}",
            r.top_driver,
            f"{flow_scores[r.ticker]:+.2f}",
        ])
    print(tabulate(
        table_rows,
        headers=["Ticker", "Last Px", "Target Px", "Factor", "Analog", "Blended", "5th %ile", "95th %ile", "95% VaR", "R^2", "Top Driver", "Flow"],
        tablefmt="github",
    ))

    if profiles:
        print("\n[4b] Fundamentals, Earnings Surprises, Options IV & Volume Flow:")
        frows = []
        for r in stress_sorted:
            p = profiles.get(r.ticker)
            if not p:
                continue
            m = models.get(r.ticker)
            rv_str = f"{m.annualized_vol*100:.1f}%" if m else "N/A"
            frows.append([
                p.ticker,
                p.sector[:16],
                f"{p.forward_pe:.1f}" if p.forward_pe is not None else "N/A",
                f"{p.revenue_growth_pct:+.1f}%" if p.revenue_growth_pct is not None else "N/A",
                f"{p.last_eps_surprise_pct:+.1f}%" if p.last_eps_surprise_pct is not None else "N/A",
                f"{p.atm_iv_pct:.1f}%" if p.atm_iv_pct is not None else "N/A",
                rv_str,
                f"{p.put_call_oi_ratio:.2f}" if p.put_call_oi_ratio is not None else "N/A",
                f"{p.rvol_5d:.2f}x" if p.rvol_5d is not None else "N/A",
                f"{p.money_flow_10d:+.2f}" if p.money_flow_10d is not None else "N/A",
            ])
        print(tabulate(
            frows,
            headers=["Ticker", "Sector", "Fwd P/E", "Rev Grw", "EPS Surp", "Opt IV", "Real Vol", "P/C OI", "RVOL 5D", "10D Flow"],
            tablefmt="github",
        ))

    print("\n[5] Equal-Weight Portfolio Risk Summary:")
    print(
        f"    Mean: {port_summary['mean_pct']:+.2f}% | "
        f"5th-95th %ile: [{port_summary['p05_pct']:+.2f}%, {port_summary['p95_pct']:+.2f}%] | "
        f"95% VaR: {port_summary['var_95_pct']:.2f}% | "
        f"95% CVaR: {port_summary['cvar_95_pct']:.2f}%"
    )

    print("\n[6] Historical Analog & Data-Driven Twin Studies (Actual Realized Returns):")
    if analogs:
        for rec in analogs:
            print(f"\n  Event: {rec['event']} (Market Day: {rec['event_date']})")
            arows = []
            for t in tickers:
                if f"{t}_1d_pct" in rec:
                    arows.append([
                        t,
                        f"{rec[f'{t}_1d_pct']:+.2f}%",
                        f"{rec[f'{t}_5d_pct']:+.2f}%",
                        f"{rec[f'{t}_20d_pct']:+.2f}%",
                    ])
            print(tabulate(arows, headers=["Ticker", "1D", "5D", "20D"], tablefmt="simple"))
    if twins:
        print(f"\n  Top {len(twins)} Factor-Matched Historical Twins ({horizon}D Windows):")
        for rec in twins:
            sim_str = f"similarity={rec['similarity']:.2f}"
            vals = " | ".join(
                f"{t}: {rec[f'{t}_{horizon}d_pct']:+.1f}%"
                for t in tickers
                if f"{t}_{horizon}d_pct" in rec
            )
            print(f"  - {rec['event']} ({sim_str}) -> {vals}")
    if not analogs and not twins:
        print("  No analog dates fell within the fetched historical window.")

    print("\n[7] Multi-Agent Order-Flow Simulation:")
    for ag in agents:
        print(f"  - {ag.agent_name} ({ag.mandate})")
        print(f"      Buys: {', '.join(ag.top_buys)} | Sells: {', '.join(ag.top_sells) if ag.top_sells else 'None'}")
        print(f"      Note: {ag.rationale}")


if __name__ == "__main__":
    main()
