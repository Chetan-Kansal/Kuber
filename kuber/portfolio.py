"""Aladdin-style portfolio valuation, P&L, and Component VaR risk decomposition."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class PositionRisk:
    ticker: str
    shares: float
    price: float
    market_value: float
    weight_pct: float
    expected_pnl: float
    expected_pct: float
    standalone_var_95: float
    component_var_95: float
    risk_share_pct: float


@dataclass
class PortfolioRiskReport:
    total_value: float
    expected_pnl: float
    expected_pct: float
    portfolio_var_95: float
    portfolio_cvar_95: float
    diversification_benefit: float
    positions: list[PositionRisk]


def load_portfolio_file(path: str | Path) -> dict[str, float]:
    """Load share counts from a JSON file (expects {'holdings': {'NVDA': 40, ...}} or flat dict)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    raw = data.get("holdings", data) if isinstance(data, dict) else {}
    return {str(k): float(v) for k, v in raw.items() if float(v) != 0.0}


def compute_portfolio_risk(
    holdings: dict[str, float],
    latest_prices: dict[str, float],
    asset_sim_returns: dict[str, np.ndarray],
) -> PortfolioRiskReport | None:
    """Compute exact dollar/rupee P&L, Component 95% VaR, and diversification benefit."""
    valid_tickers = [t for t in holdings if t in latest_prices and t in asset_sim_returns]
    if not valid_tickers:
        return None

    values = {t: holdings[t] * latest_prices[t] for t in valid_tickers}
    total_value = sum(values.values())
    if total_value <= 0:
        return None

    n_sims = len(next(iter(asset_sim_returns.values())))
    port_pnl_paths = np.zeros(n_sims, dtype=float)
    pos_pnl_paths: dict[str, np.ndarray] = {}

    for t in valid_tickers:
        pnl = values[t] * asset_sim_returns[t]
        pos_pnl_paths[t] = pnl
        port_pnl_paths += pnl

    # Portfolio 95% VaR and CVaR (positive numbers = loss)
    p05_pnl = float(np.percentile(port_pnl_paths, 5))
    tail_mask = port_pnl_paths <= p05_pnl
    port_var_95 = max(0.0, -p05_pnl)
    port_cvar_95 = max(0.0, -float(np.mean(port_pnl_paths[tail_mask]))) if np.any(tail_mask) else port_var_95

    # Component VaR via conditional expectation in the 5% tail (Euler allocation: sums to Portfolio CVaR/VaR)
    # Using tail-window expected loss per position scaled to exact Portfolio 95% VaR so Risk Share sums to 100%.
    tail_band = (port_pnl_paths <= np.percentile(port_pnl_paths, 7)) & (port_pnl_paths >= np.percentile(port_pnl_paths, 3))
    if not np.any(tail_band):
        tail_band = tail_mask

    raw_comp = {
        t: -float(np.mean(pos_pnl_paths[t][tail_band]))
        for t in valid_tickers
    }
    raw_sum = sum(raw_comp.values())
    scale = (port_var_95 / raw_sum) if abs(raw_sum) > 1e-9 else 1.0

    positions: list[PositionRisk] = []
    sum_standalone_var = 0.0
    for t in valid_tickers:
        sa_var = max(0.0, -float(np.percentile(pos_pnl_paths[t], 5)))
        sum_standalone_var += sa_var
        comp_var = raw_comp[t] * scale
        exp_pnl = float(np.mean(pos_pnl_paths[t]))
        risk_share = (comp_var / port_var_95 * 100.0) if port_var_95 > 0 else 0.0
        positions.append(
            PositionRisk(
                ticker=t,
                shares=holdings[t],
                price=latest_prices[t],
                market_value=values[t],
                weight_pct=values[t] / total_value * 100.0,
                expected_pnl=exp_pnl,
                expected_pct=(exp_pnl / values[t] * 100.0) if values[t] else 0.0,
                standalone_var_95=sa_var,
                component_var_95=comp_var,
                risk_share_pct=risk_share,
            )
        )

    positions.sort(key=lambda p: p.risk_share_pct, reverse=True)
    exp_port_pnl = float(np.mean(port_pnl_paths))
    return PortfolioRiskReport(
        total_value=total_value,
        expected_pnl=exp_port_pnl,
        expected_pct=exp_port_pnl / total_value * 100.0,
        portfolio_var_95=port_var_95,
        portfolio_cvar_95=port_cvar_95,
        diversification_benefit=max(0.0, sum_standalone_var - port_var_95),
        positions=positions,
    )
