"""Multi-agent market reaction layer (grounded StockAgent extension for real tickers)."""

from __future__ import annotations

from dataclasses import dataclass
from kuber.factor_engine import AssetFactorModel, StressResult
from kuber.fundamentals import AssetProfile
from kuber.scenarios import ScenarioSpec


@dataclass
class AgentReaction:
    agent_name: str
    mandate: str
    top_buys: list[str]
    top_sells: list[str]
    rationale: str


def simulate_market_agents(
    scenario: ScenarioSpec,
    stress_results: list[StressResult],
    models: dict[str, AssetFactorModel],
    profiles: dict[str, AssetProfile] | None = None,
) -> tuple[list[AgentReaction], dict[str, float]]:
    """Simulate 5 institutional/retail agent archetypes reacting to a real-world shock.

    Returns:
        (list of AgentReaction, net order-flow score per ticker in [-1, +1])
    """
    sorted_by_shock = sorted(stress_results, key=lambda r: r.shock_expected_pct, reverse=True)
    winners = [r.ticker for r in sorted_by_shock if r.shock_expected_pct > 0.5]
    losers = [r.ticker for r in sorted_by_shock if r.shock_expected_pct < -0.5][::-1]

    vix_shock = scenario.factor_shocks.get("VIX", 0.0)
    oil_shock = scenario.factor_shocks.get("Oil", 0.0)
    rates_shock = scenario.factor_shocks.get("Rates10Y", 0.0)

    flow_scores: dict[str, float] = {r.ticker: 0.0 for r in stress_results}

    # 1. Macro Hedge Fund: trades primary factor transmission immediately
    macro_buys = winners[:3]
    macro_sells = losers[:3]
    for t in macro_buys:
        flow_scores[t] += 0.30
    for t in macro_sells:
        flow_scores[t] -= 0.30
    macro_agent = AgentReaction(
        agent_name="Macro Hedge Fund",
        mandate="Event-driven factor & commodity/rates arbitrage",
        top_buys=macro_buys or ["None"],
        top_sells=macro_sells or ["None"],
        rationale=(
            f"Presses direct macro transmission (Oil {oil_shock*100:+.1f}%, "
            f"10Y {rates_shock:+.2f}pp, VIX {vix_shock:+.1f})."
        ),
    )

    # 2. Risk-Parity / Vol-Targeting Fund: deleverages highest-vol & highest-VaR assets on VIX spikes
    by_var = sorted(stress_results, key=lambda r: r.var_95_pct, reverse=True)
    rp_sells = [r.ticker for r in by_var[:3]] if vix_shock > 2.0 else []
    rp_buys = [r.ticker for r in by_var[-2:]] if vix_shock > 2.0 else []
    for t in rp_buys:
        flow_scores[t] += 0.20
    for t in rp_sells:
        flow_scores[t] -= 0.25
    rp_agent = AgentReaction(
        agent_name="Risk-Parity / Vol-Target",
        mandate="Mechanical deleveraging when realized/implied vol spikes",
        top_buys=rp_buys or ["None (holding cash)"],
        top_sells=rp_sells or ["None"],
        rationale=(
            "Cuts gross exposure in highest-VaR names as VIX expands."
            if vix_shock > 2.0
            else "Volatility contained; maintains target leverage."
        ),
    )

    # 3. Long-Only Institutional Value: buys oversold quality (or strong EPS beaters)
    oversold = [r.ticker for r in sorted_by_shock if r.shock_expected_pct < -2.5]
    if profiles:
        quality_beats = [
            r.ticker
            for r in sorted_by_shock
            if (profiles.get(r.ticker) and (profiles[r.ticker].last_eps_surprise_pct or 0.0) > 2.0)
            and (r.shock_expected_pct < -1.0 or r.shock_expected_pct > 1.0)
        ]
        value_buys = list(dict.fromkeys(oversold[-2:] + quality_beats[:2]))[:3]
    else:
        value_buys = oversold[-2:] if oversold else []
    for t in value_buys:
        flow_scores[t] += 0.15
    value_agent = AgentReaction(
        agent_name="Long-Only Value",
        mandate="Rebalances into discounted fundamentals & positive EPS beaters",
        top_buys=value_buys or ["None"],
        top_sells=[],
        rationale=(
            "Targets oversold names and companies with positive earnings surprises."
            if value_buys
            else "No deep dislocations or earnings catalysts; stays patient."
        ),
    )

    # 4. Momentum / CTA Quant: follows trend + real 10d volume-weighted money flow
    cta_buys = list(winners[:2])
    cta_sells = list(losers[:2])
    if profiles:
        for r in stress_results:
            prof = profiles.get(r.ticker)
            if prof and prof.money_flow_10d is not None:
                if prof.money_flow_10d > 0.25 and r.ticker not in cta_buys:
                    cta_buys.append(r.ticker)
                elif prof.money_flow_10d < -0.25 and r.ticker not in cta_sells:
                    cta_sells.append(r.ticker)
    for t in cta_buys[:3]:
        flow_scores[t] += 0.25
    for t in cta_sells[:3]:
        flow_scores[t] -= 0.25
    cta_agent = AgentReaction(
        agent_name="Momentum / CTA Quant",
        mandate="Systematic trend & real 10d volume-flow following",
        top_buys=cta_buys[:3] or ["None"],
        top_sells=cta_sells[:3] or ["None"],
        rationale="Combines scenario breakout direction with real 10D up/down volume flow.",
    )

    # 5. Retail Sentiment: chases headlines & high-beta names
    high_beta = sorted(
        stress_results,
        key=lambda r: abs(models[r.ticker].betas.get("Market", 0.0)),
        reverse=True,
    )
    retail_focus = [r.ticker for r in high_beta[:2]]
    for t in retail_focus:
        sign = 0.15 if next(r.shock_expected_pct for r in stress_results if r.ticker == t) > 0 else -0.15
        flow_scores[t] += sign
    retail_agent = AgentReaction(
        agent_name="Retail Sentiment",
        mandate="Headline-driven, concentrated in high-beta / popular tickers",
        top_buys=[t for t in retail_focus if flow_scores[t] > 0] or ["None"],
        top_sells=[t for t in retail_focus if flow_scores[t] < 0] or ["None"],
        rationale="Reacts to headline narrative in highest-beta names.",
    )

    # Clamp net flow scores to [-1, 1]
    flow_scores = {k: max(-1.0, min(1.0, v)) for k, v in flow_scores.items()}
    return [macro_agent, rp_agent, value_agent, cta_agent, retail_agent], flow_scores
