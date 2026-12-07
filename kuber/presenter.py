"""Query-aware, plain-English presentation layer for Kuber."""

from __future__ import annotations

import re
from tabulate import tabulate

TICKER_NAMES: dict[str, str] = {
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq 100 ETF",
    "NVDA": "NVIDIA",
    "XOM": "Exxon Mobil",
    "LMT": "Lockheed Martin",
    "DAL": "Delta Air Lines",
    "GLD": "Gold ETF",
    "TLT": "US 20Y Bonds",
    "^NSEI": "Nifty 50",
    "^BSESN": "Sensex",
    "RELIANCE.NS": "Reliance Ind.",
    "TCS.NS": "TCS",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
    "ICICIBANK.NS": "ICICI Bank",
    "BHARTIARTL.NS": "Bharti Airtel",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet",
    "AMZN": "Amazon",
    "TSLA": "Tesla",
    "META": "Meta",
}

FACTOR_LABELS: dict[str, str] = {
    "Market": "Broad Market",
    "Oil": "Crude Oil",
    "Rates10Y": "10Y Bond Yield",
    "VIX": "Fear Index (VIX)",
    "Gold": "Gold",
    "USD": "US Dollar",
    "Semis": "Semiconductors/AI",
}


def format_price(ticker: str, value: float) -> str:
    if ticker.endswith((".NS", ".BO")):
        return f"₹{value:,.2f}"
    if ticker.startswith("^"):
        return f"{value:,.2f}"
    return f"${value:,.2f}"


def display_name(ticker: str, profiles: dict | None = None) -> str:
    name = TICKER_NAMES.get(ticker)
    if not name and profiles and ticker in profiles:
        name = getattr(profiles[ticker], "short_name", None)
    return f"{ticker} ({name})" if name else ticker


def signal_badge(blend_pct: float, var_pct: float) -> str:
    if blend_pct >= 2.5:
        return "🟢 Bullish"
    if blend_pct >= 0.5:
        return "🟢 Mild Gain"
    if blend_pct <= -2.5 or var_pct >= 18.0:
        return "🔴 High Risk"
    if blend_pct <= -0.5:
        return "🟡 Caution"
    return "⚪ Neutral"


def find_spotlight_tickers(event_text: str, tickers: list[str]) -> list[str]:
    text = event_text.lower()
    matches = []
    for t in tickers:
        base = t.split(".")[0].lstrip("^").lower()
        name = TICKER_NAMES.get(t, "").lower()
        base_hit = len(base) >= 3 and bool(re.search(rf"\b{re.escape(base)}\b", text))
        name_parts = [p for p in name.split() if len(p) >= 4 and p not in {"lines", "corp", "bank", "fund", "corp."}]
        name_hit = any(bool(re.search(rf"\b{re.escape(part)}\b", text)) for part in name_parts)
        if base_hit or name_hit:
            matches.append(t)
    return matches


def detect_query_mode(event_text: str, tickers: list[str]) -> str:
    """Classify query into 'crisis', 'spotlight', or 'market'."""
    text = event_text.lower()
    crisis_words = (
        "war", "crisis", "crash", "burst", "bubble", "ban", "recession",
        "tariff", "collapse", "shock", "escalation", "selloff", "plunge",
    )
    if any(w in text for w in crisis_words):
        return "crisis"

    if find_spotlight_tickers(event_text, tickers):
        return "spotlight"

    return "market"


def _explain_driver(r, prof) -> str:
    raw_driver = r.top_driver.split("(")[0].strip()
    pct_part = "(" + r.top_driver.split("(")[1] if "(" in r.top_driver else ""
    label = FACTOR_LABELS.get(raw_driver, raw_driver)
    parts = [f"{label} {pct_part}".strip()]
    if prof and prof.last_eps_surprise_pct is not None:
        parts.append(f"EPS {prof.last_eps_surprise_pct:+.1f}%")
    if prof and prof.atm_iv_pct is not None and prof.atm_iv_pct > 50:
        parts.append(f"High IV {prof.atm_iv_pct:.0f}%")
    return " | ".join(parts)


def _format_shocks(factor_shocks: dict[str, float]) -> str:
    parts = []
    for k, v in factor_shocks.items():
        if abs(v) <= 1e-6:
            continue
        label = FACTOR_LABELS.get(k, k)
        if k == "VIX":
            parts.append(f"{label} {v:+.1f} pts")
        elif k == "Rates10Y":
            parts.append(f"{label} {v:+.2f}%")
        else:
            parts.append(f"{label} {v*100:+.1f}%")
    return ", ".join(parts) if parts else "Neutral / Flat"


def render_brief(
    event_text: str,
    scenario,
    horizon: int,
    mapper_label: str,
    headlines: list,
    stress_sorted: list,
    blended_fn,
    prices,
    profiles: dict,
    models: dict,
    port_summary: dict,
    analogs: list[dict],
    twins: list[dict],
    tickers: list[str],
    oil_curve=None,
    portfolio_report=None,
    style_exposures: dict | None = None,
) -> None:
    """Render a query-aware, plain-English Kuber Market Brief."""
    mode = detect_query_mode(event_text, tickers)
    mkt_shock = scenario.factor_shocks.get("Market", 0.0)
    if mkt_shock >= 0.01:
        mood = "🟢 Bullish / Risk-On"
    elif mkt_shock <= -0.01:
        mood = "🔴 Bearish / Risk-Off"
    else:
        mood = "⚪ Mixed / Balanced"

    mode_tag = {
        "spotlight": "Single-Stock Spotlight",
        "crisis": "Crisis & Risk Stress-Test",
        "market": "Market & Sector Outlook",
    }[mode]

    print("\n" + "=" * 84)
    print(f"KUBER BRIEF [{mode_tag}] — {scenario.name} ({horizon}-Day Outlook)")
    print(f"Mood: {mood}  |  AI Engine: {mapper_label}")
    print("=" * 84)

    if headlines:
        print("\n📰 Latest News Driving This View:")
        for h in headlines[:3]:
            dt_prefix = f"[{h.published}] " if h.published else ""
            print(f"  • {dt_prefix}{h.title}")

    # Mode-specific top section
    if mode == "spotlight":
        focus_tickers = find_spotlight_tickers(event_text, tickers)
        for ft in focus_tickers[:2]:
            r = next((x for x in stress_sorted if x.ticker == ft), None)
            if not r:
                continue
            blend_val = blended_fn(r)
            last_px = float(prices[ft].dropna().iloc[-1])
            target_px = last_px * (1.0 + blend_val / 100.0)
            prof = profiles.get(ft)
            mod = models.get(ft)
            print(f"\n🎯 Spotlight — {display_name(ft, profiles)}:")
            print(
                f"   Price: {format_price(ft, last_px)}  →  {horizon}D Target: {format_price(ft, target_px)} "
                f"({blend_val:+.1f}%)  |  Signal: {signal_badge(blend_val, r.var_95_pct)}"
            )
            print(f"   Likely {horizon}D Range (90%): {r.mc_p05_pct:+.1f}% to {r.mc_p95_pct:+.1f}%")
            if prof:
                health = []
                if prof.forward_pe is not None:
                    health.append(f"Fwd P/E {prof.forward_pe:.1f}")
                if prof.revenue_growth_pct is not None:
                    health.append(f"Rev Growth {prof.revenue_growth_pct:+.1f}%")
                if prof.last_eps_surprise_pct is not None:
                    health.append(f"Last EPS Beat {prof.last_eps_surprise_pct:+.1f}%")
                if prof.atm_iv_pct is not None and mod:
                    health.append(f"Options IV {prof.atm_iv_pct:.0f}% (vs {mod.annualized_vol*100:.0f}% normal)")
                if prof.rvol_5d is not None:
                    health.append(f"Volume {prof.rvol_5d:.2f}x avg")
                if health:
                    print(f"   Health & Pulse: {' | '.join(health)}")
            if style_exposures and ft in style_exposures:
                print(f"   Style Tilt: {style_exposures[ft].summary_tag}")

    elif mode == "crisis":
        print("\n⚡ How This Shock Hits Markets:")
        for ch in scenario.transmission_channels[:3]:
            print(f"  • {ch}")
        winners = [r for r in stress_sorted if blended_fn(r) > 0]
        losers = [r for r in reversed(stress_sorted) if blended_fn(r) < 0]
        w_str = ", ".join(f"{r.ticker} ({blended_fn(r):+.1f}%)" for r in winners[:3]) or "None"
        l_str = ", ".join(f"{r.ticker} ({blended_fn(r):+.1f}%)" for r in losers[:3]) or "None"
        print(f"  • Potential Hedges / Winners: {w_str}")
        print(f"  • Most Exposed / At Risk:     {l_str}")

    else:  # market mode
        best = stress_sorted[0]
        worst = stress_sorted[-1]
        print(f"\n📊 Market Pulse ({horizon}-Day):")
        print(f"  • Leading: {display_name(best.ticker, profiles)} ({blended_fn(best):+.1f}%)  |  Lagging: {display_name(worst.ticker, profiles)} ({blended_fn(worst):+.1f}%)")

    # Main forecast table
    simple_rows = []
    for r in stress_sorted:
        blend_val = blended_fn(r)
        last_px = float(prices[r.ticker].dropna().iloc[-1]) if r.ticker in prices.columns else 0.0
        target_px = last_px * (1.0 + blend_val / 100.0)
        prof = profiles.get(r.ticker)
        simple_rows.append([
            display_name(r.ticker, profiles),
            format_price(r.ticker, last_px),
            format_price(r.ticker, target_px),
            f"{blend_val:+.1f}%",
            f"{r.mc_p05_pct:+.1f}% to {r.mc_p95_pct:+.1f}%",
            signal_badge(blend_val, r.var_95_pct),
            _explain_driver(r, prof),
        ])

    print(f"\n📋 {horizon}-Day Watchlist Forecast:")
    print(tabulate(
        simple_rows,
        headers=["Asset", "Today", f"{horizon}D Target", "Expected", "90% Likely Range", "Signal", "Why / Main Driver"],
        tablefmt="github",
    ))

    if portfolio_report:
        sample_t = portfolio_report.positions[0].ticker
        curr = "₹" if sample_t.endswith((".NS", ".BO")) else "$"
        print(f"\n🏦 Aladdin Portfolio Risk Decomposition (Total Value: {curr}{portfolio_report.total_value:,.2f}):")
        prows = []
        for pos in portfolio_report.positions:
            prows.append([
                display_name(pos.ticker, profiles),
                f"{pos.shares:g}",
                f"{curr}{pos.market_value:,.2f}",
                f"{pos.weight_pct:.1f}%",
                f"{curr}{pos.expected_pnl:+,.2f} ({pos.expected_pct:+.1f}%)",
                f"{curr}{pos.component_var_95:,.2f}",
                f"{pos.risk_share_pct:.1f}%",
            ])
        print(tabulate(
            prows,
            headers=["Position", "Shares", "Value", "Weight", "Exp P&L", "Comp VaR (95%)", "Risk Share"],
            tablefmt="github",
        ))
        print(
            f"   Portfolio Exp P&L: {curr}{portfolio_report.expected_pnl:+,.2f} ({portfolio_report.expected_pct:+.2f}%) | "
            f"95% VaR: {curr}{portfolio_report.portfolio_var_95:,.2f} | "
            f"95% CVaR: {curr}{portfolio_report.portfolio_cvar_95:,.2f} | "
            f"Diversification Benefit: {curr}{portfolio_report.diversification_benefit:,.2f}"
        )

    # Basis & Portfolio takeaway
    past_refs = [rec["event"] for rec in analogs[:2]] + [
        f"{rec['event_date']} ({rec['similarity']:.0%} match)" for rec in twins[:3]
    ]
    pers = getattr(scenario, "shock_persistence", "transient")
    pers_label = "Structural (Multi-Week)" if pers == "structural" else "Transient (Short-Term)"
    print("\n💡 Key Takeaways & Basis:")
    print(f"  • Portfolio (Equal-Weight): {port_summary['mean_pct']:+.1f}% expected (90% range: {port_summary['p05_pct']:+.1f}% to {port_summary['p95_pct']:+.1f}%)")
    print(f"  • Scenario Assumed ({horizon}D | {pers_label}): {_format_shocks(scenario.factor_shocks)}")
    if oil_curve:
        print(f"  • Physical Oil Curve: {oil_curve.regime} (Spot ${oil_curve.spot_price:.2f} vs {oil_curve.deferred_symbol} ${oil_curve.deferred_price:.2f}, spread {oil_curve.spread_pct:+.1f}%)")
    if past_refs:
        print(f"  • Based on Past Events/Twins: {', '.join(past_refs)}")
    print("  • Commands: add --detailed for full quant stats | ./ask verify to check past accuracy")
