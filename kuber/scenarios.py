"""Scenario definitions, natural-language event mapper, and historical event studies."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ScenarioSpec:
    name: str
    description: str
    factor_shocks: dict[str, float]
    vol_multiplier: float
    analog_events: list[tuple[str, str]]  # (label, YYYY-MM-DD)
    transmission_channels: list[str]
    shock_persistence: str = "transient"  # 'transient' (1-5d) or 'structural' (multi-week)


SCENARIO_LIBRARY: dict[str, ScenarioSpec] = {
    "iran_oil_crisis": ScenarioSpec(
        name="Iran War / Middle East Oil Crisis",
        description="Severe Middle East escalation / Strait of Hormuz supply disruption.",
        factor_shocks={
            "Oil": 0.25,       # +25% crude oil spike
            "Market": -0.04,   # -4% broad equity risk-off
            "VIX": 9.0,        # +9 VIX points
            "Gold": 0.05,      # +5% safe-haven gold
            "USD": 0.015,      # +1.5% USD flight to safety
            "Rates10Y": 0.12,  # +12 bps inflation/term-premium pressure
            "Semis": -0.05,    # -5% cyclical tech/semi drawdown
        },
        vol_multiplier=1.8,
        analog_events=[
            ("Iraq War Start (2003-03-20)", "2003-03-20"),
            ("Abqaiq Oil Facility Strike (2019-09-16)", "2019-09-16"),
            ("Soleimani Strike (2020-01-03)", "2020-01-03"),
            ("Oct 2023 Middle East Conflict (2023-10-09)", "2023-10-09"),
            ("Apr 2024 Iran-Israel Escalation (2024-04-15)", "2024-04-15"),
        ],
        transmission_channels=[
            "Crude supply shock -> Energy producers up, Airlines/Logistics/Consumers squeezed",
            "Energy-driven inflation -> 10Y yields & rate-cut delays pressure long-duration tech",
            "Geopolitical risk-off -> VIX spike, Gold & Defense (LMT/RTX) bid",
        ],
    ),
    "russia_ukraine": ScenarioSpec(
        name="Russia-Ukraine War Escalation",
        description="Eastern European geopolitical escalation disrupting energy, grain, and defense.",
        factor_shocks={
            "Oil": 0.18,
            "Market": -0.035,
            "VIX": 7.5,
            "Gold": 0.04,
            "USD": 0.012,
            "Rates10Y": -0.08,  # flight-to-safety bond bid
            "Semis": -0.04,
        },
        vol_multiplier=1.65,
        analog_events=[
            ("Russia-Ukraine Invasion (2022-02-24)", "2022-02-24"),
        ],
        transmission_channels=[
            "European energy & commodity disruption -> Oil/Gas & Gold spike",
            "NATO defense spending -> Aerospace & Defense equities outperform",
            "Flight to quality -> USD and sovereign bonds bid initially",
        ],
    ),
    "jensen_ai_shock": ScenarioSpec(
        name="Jensen Huang / NVIDIA & AI Export/Capex Shock",
        description="Major AI semiconductor catalyst (export controls, capex cut, or competitive shock).",
        factor_shocks={
            "Semis": -0.10,
            "Market": -0.025,
            "VIX": 5.5,
            "Rates10Y": -0.10,
            "Gold": 0.015,
            "Oil": -0.01,
            "USD": 0.005,
        },
        vol_multiplier=1.5,
        analog_events=[
            ("US AI Chip Export Rules (2023-10-17)", "2023-10-17"),
            ("DeepSeek / NVDA Selloff (2025-01-27)", "2025-01-27"),
        ],
        transmission_channels=[
            "AI hardware & hyperscaler capex repricing -> High-beta semis (NVDA, SMH) lead",
            "Index concentration drag -> QQQ/SPY pulled down by mega-cap tech weights",
            "Rotation -> Defensive sectors, Treasuries (TLT), and Gold absorb outflows",
        ],
    ),
    "jensen_ai_boom": ScenarioSpec(
        name="Jensen Huang / AI Infrastructure Boom",
        description="Positive AI demand / sovereign AI / next-gen GPU supply beat.",
        factor_shocks={
            "Semis": 0.09,
            "Market": 0.025,
            "VIX": -2.5,
            "Rates10Y": 0.06,
            "Gold": -0.005,
            "Oil": 0.01,
            "USD": 0.003,
        },
        vol_multiplier=1.2,
        analog_events=[
            ("NVDA Q1 FY24 AI Blowout (2023-05-25)", "2023-05-25"),
            ("NVDA Q4 FY24 Earnings (2024-02-22)", "2024-02-22"),
        ],
        transmission_channels=[
            "AI capex acceleration -> Semis & power/data-center beneficiaries rally",
            "Risk-on breadth -> VIX compresses, growth equities outperform defensives",
        ],
    ),
    "political_tariff_shift": ScenarioSpec(
        name="Political Regime Change / Tariff & Fiscal Shock",
        description="Election or policy shift introducing broad tariffs, fiscal expansion, and deregulation.",
        factor_shocks={
            "USD": 0.02,
            "Rates10Y": 0.20,
            "Market": -0.015,
            "VIX": 4.0,
            "Oil": -0.02,
            "Gold": -0.01,
            "Semis": -0.025,
        },
        vol_multiplier=1.4,
        analog_events=[
            ("2016 US Election Day-After (2016-11-09)", "2016-11-09"),
            ("2018 Trade War Escalation (2018-03-22)", "2018-03-22"),
            ("2020 US Election Day-After (2020-11-04)", "2020-11-04"),
            ("2024 US Election Day-After (2024-11-06)", "2024-11-06"),
        ],
        transmission_channels=[
            "Tariff & deficit expectations -> Stronger USD and higher 10Y Treasury yields",
            "Supply-chain & multinational margin pressure -> Global/tech exporters lag domestic cyclicals",
        ],
    ),
    "housing_crash": ScenarioSpec(
        name="Housing / Credit & Banking Crisis",
        description="Systemic credit/housing unwind similar to 2008 Lehman / GFC.",
        factor_shocks={
            "Market": -0.07,
            "VIX": 15.0,
            "Rates10Y": -0.25,
            "Oil": -0.10,
            "Gold": 0.04,
            "USD": 0.02,
            "Semis": -0.08,
        },
        vol_multiplier=2.2,
        analog_events=[
            ("Lehman Brothers Collapse (2008-09-15)", "2008-09-15"),
            ("2008 Credit Freeze Crash (2008-10-06)", "2008-10-06"),
            ("COVID-19 Liquidity Shock (2020-03-09)", "2020-03-09"),
        ],
        transmission_channels=[
            "Credit & housing deleveraging -> Broad equity drawdown, VIX surge",
            "Flight to safety -> Long-duration Treasuries (TLT) & USD bid, Oil/cyclicals slump",
        ],
    ),
    "dot_com_bubble": ScenarioSpec(
        name="Tech / Dot-Com Valuation Bubble Burst",
        description="High-multiple tech/AI valuation unwind similar to 2000-2002 dot-com bust.",
        factor_shocks={
            "Semis": -0.11,
            "Market": -0.045,
            "VIX": 8.0,
            "Rates10Y": -0.12,
            "Gold": 0.02,
            "Oil": -0.02,
            "USD": 0.005,
        },
        vol_multiplier=1.7,
        analog_events=[
            ("Dot-Com Peak Reversal (2000-03-10)", "2000-03-10"),
            ("Dot-Com Tech Unwind (2000-09-01)", "2000-09-01"),
            ("2022 Tech Bear / Rate Shock (2022-06-13)", "2022-06-13"),
        ],
        transmission_channels=[
            "Multiple compression -> High-beta tech/semis (QQQ, NVDA) underperform broad value",
            "Capital rotation -> Treasuries, Gold, and defensive cash-flow names absorb outflows",
        ],
    ),
    "gold_surge": ScenarioSpec(
        name="Gold & Safe-Haven / Sovereign Debt Surge",
        description="Currency debasement, central-bank buying, or sovereign-debt fear driving gold higher.",
        factor_shocks={
            "Gold": 0.07,
            "USD": -0.015,
            "Rates10Y": -0.05,
            "VIX": 4.0,
            "Market": -0.015,
            "Oil": 0.03,
            "Semis": -0.01,
        },
        vol_multiplier=1.3,
        analog_events=[
            ("US Credit Downgrade / Gold Spike (2011-08-05)", "2011-08-05"),
            ("2020 Stimulus Gold Breakout (2020-07-20)", "2020-07-20"),
            ("2024 Gold Breakout (2024-03-04)", "2024-03-04"),
        ],
        transmission_channels=[
            "Fiat/sovereign-debt hedge -> Gold (GLD) & real assets outperform",
            "Weaker USD & lower real yields -> Precious metals and defensive hedges bid",
        ],
    ),
}


def map_event_to_scenario(event_text: str) -> ScenarioSpec:
    """Map a free-text geopolitical/macro/company event to a calibrated ScenarioSpec."""
    text = event_text.lower().strip()

    if any(k in text for k in ["housing", "lehman", "subprime", "banking crisis", "credit crash", "recession", "2008"]):
        spec = SCENARIO_LIBRARY["housing_crash"]
    elif any(k in text for k in ["dot com", "dot-com", "dotcom", "bubble burst", "2000"]):
        spec = SCENARIO_LIBRARY["dot_com_bubble"]
    elif any(k in text for k in ["gold", "bullion", "debasement", "debt downgrade"]):
        spec = SCENARIO_LIBRARY["gold_surge"]
    elif any(k in text for k in ["iran", "hormuz", "middle east", "oil crisis", "opec", "crude"]):
        spec = SCENARIO_LIBRARY["iran_oil_crisis"]
    elif any(k in text for k in ["russia", "ukraine", "putin", "nato", "kyiv"]):
        spec = SCENARIO_LIBRARY["russia_ukraine"]
    elif any(k in text for k in ["jensen", "nvidia", "nvda", "chip", "semiconductor", "ai"]):
        if any(k in text for k in ["boom", "beat", "rally", "breakthrough", "surge", "bull"]):
            spec = SCENARIO_LIBRARY["jensen_ai_boom"]
        else:
            spec = SCENARIO_LIBRARY["jensen_ai_shock"]
    elif any(k in text for k in ["election", "party", "political", "tariff", "president", "trump", "policy"]):
        spec = SCENARIO_LIBRARY["political_tariff_shift"]
    else:
        # Generic risk-off macro shock
        spec = ScenarioSpec(
            name=f"Custom Macro Shock: {event_text}",
            description=f"User-specified scenario: {event_text}",
            factor_shocks={
                "Market": -0.03,
                "VIX": 6.0,
                "Oil": 0.05,
                "Gold": 0.02,
                "Rates10Y": 0.05,
                "USD": 0.008,
                "Semis": -0.035,
            },
            vol_multiplier=1.5,
            analog_events=[("Aug 2024 Volatility Spike (2024-08-05)", "2024-08-05")],
            transmission_channels=[
                "Generic risk-off shock -> Equity drawdown, VIX expansion, safe-haven rotation"
            ],
        )

    return spec


def compute_historical_analog_returns(
    prices: pd.DataFrame,
    analog_events: list[tuple[str, str]],
    tickers: list[str],
    windows: tuple[int, ...] = (1, 5, 20),
) -> list[dict]:
    """Compute actual realized post-event returns for historical analog dates."""
    records: list[dict] = []
    idx = prices.index

    for label, date_str in analog_events:
        target_dt = pd.Timestamp(date_str)
        pos = idx.searchsorted(target_dt)
        if pos <= 0 or pos >= len(idx):
            continue

        # Pre-event close is the trading day immediately before the event date
        base_pos = pos - 1
        row_data: dict = {"event": label, "event_date": str(idx[pos].date())}

        for w in windows:
            end_pos = min(base_pos + w, len(idx) - 1)
            for t in tickers:
                if t not in prices.columns:
                    continue
                p0 = float(prices[t].iloc[base_pos])
                p1 = float(prices[t].iloc[end_pos])
                if p0 > 0:
                    row_data[f"{t}_{w}d_pct"] = (p1 / p0 - 1.0) * 100.0
        records.append(row_data)

    return records


def compute_analog_means(
    analog_records: list[dict],
    tickers: list[str],
    window_days: int = 5,
) -> dict[str, float | None]:
    """Compute empirical mean return (%) across historical analog events for each ticker."""
    means: dict[str, float | None] = {}
    for t in tickers:
        vals = [
            rec[f"{t}_{window_days}d_pct"]
            for rec in analog_records
            if f"{t}_{window_days}d_pct" in rec
        ]
        means[t] = (sum(vals) / len(vals)) if vals else None
    return means


def find_similar_historical_windows(
    prices: pd.DataFrame,
    factor_returns: pd.DataFrame,
    factor_shocks: dict[str, float],
    tickers: list[str],
    window_days: int = 5,
    top_k: int = 5,
    min_gap_days: int = 30,
) -> list[dict]:
    """Scan multi-decade history to find the top-k episodes whose factor moves best match factor_shocks.

    Works for ANY arbitrary event (no hardcoded event list required).
    """
    common_factors = [f for f in factor_returns.columns if f in factor_shocks]
    if not common_factors or len(factor_returns) < window_days + 10:
        return []

    # Rolling cumulative factor moves over window_days
    f_sub = factor_returns[common_factors].fillna(0.0)
    rolling_moves = f_sub.rolling(window=window_days).sum().dropna()
    stds = rolling_moves.std().replace(0.0, 1.0)

    target_vec = np.array([factor_shocks[f] / stds[f] for f in common_factors], dtype=float)
    target_norm = float(np.linalg.norm(target_vec))
    if target_norm == 0:
        return []

    hist_mat = (rolling_moves[common_factors] / stds[common_factors]).to_numpy(dtype=float)
    hist_norms = np.linalg.norm(hist_mat, axis=1)

    # Combine cosine similarity + magnitude proximity so calm days don't match big shocks
    cos_sim = (hist_mat @ target_vec) / np.maximum(hist_norms * target_norm, 1e-8)
    mag_ratio = np.minimum(hist_norms, target_norm) / np.maximum(np.maximum(hist_norms, target_norm), 1e-8)
    score = cos_sim * 0.7 + mag_ratio * 0.3

    ranked_indices = np.argsort(score)[::-1]
    selected_positions: list[int] = []
    for idx_pos in ranked_indices:
        if all(abs(idx_pos - p) >= min_gap_days for p in selected_positions):
            selected_positions.append(int(idx_pos))
        if len(selected_positions) >= top_k:
            break

    results: list[dict] = []
    for pos in selected_positions:
        end_dt = rolling_moves.index[pos]
        end_p_pos = int(prices.index.searchsorted(end_dt))
        start_p_pos = max(0, end_p_pos - window_days)
        if end_p_pos >= len(prices.index) or start_p_pos >= end_p_pos:
            continue

        row: dict = {
            "event": f"Historical Twin ({prices.index[start_p_pos].date()} -> {end_dt.date()})",
            "event_date": str(end_dt.date()),
            "similarity": float(score[pos]),
        }
        for t in tickers:
            if t in prices.columns:
                p0 = float(prices[t].iloc[start_p_pos])
                p1 = float(prices[t].iloc[end_p_pos])
                if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                    row[f"{t}_{window_days}d_pct"] = (p1 / p0 - 1.0) * 100.0
        results.append(row)

    return results
