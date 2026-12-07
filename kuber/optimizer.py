"""Mean-CVaR / Risk-Budgeted Portfolio Rebalance Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize


@dataclass
class RebalanceTrade:
    ticker: str
    current_weight_pct: float
    target_weight_pct: float
    delta_weight_pct: float
    action: str


def optimize_rebalance(
    tickers: list[str],
    current_weights: dict[str, float],
    sim_paths: dict[str, np.ndarray],
    max_weight: float = 0.35,
    risk_aversion: float = 2.0,
) -> list[RebalanceTrade]:
    """Find long-only portfolio weights maximizing expected return - risk_aversion * 95% CVaR."""
    valid = [t for t in tickers if t in sim_paths]
    if len(valid) < 2:
        return []

    mat = np.column_stack([sim_paths[t] for t in valid])  # (n_sims, n_assets)
    n_assets = len(valid)

    w0 = np.array([current_weights.get(t, 1.0 / n_assets) for t in valid], dtype=float)
    if w0.sum() <= 0:
        w0 = np.ones(n_assets) / n_assets
    else:
        w0 = w0 / w0.sum()

    def objective(w: np.ndarray) -> float:
        port_ret = mat @ w
        mean_ret = float(np.mean(port_ret))
        p05 = float(np.percentile(port_ret, 5))
        tail = port_ret[port_ret <= p05]
        cvar_loss = max(0.0, -float(np.mean(tail))) if len(tail) > 0 else max(0.0, -p05)
        return -mean_ret + risk_aversion * cvar_loss

    bounds = [(0.0, max_weight) for _ in range(n_assets)]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 100},
    )
    opt_w = res.x if res.success else w0
    opt_w = np.maximum(opt_w, 0.0)
    opt_w = opt_w / np.sum(opt_w)

    trades: list[RebalanceTrade] = []
    for i, t in enumerate(valid):
        cw = float(w0[i] * 100.0)
        tw = float(opt_w[i] * 100.0)
        dw = tw - cw
        action = "BUY" if dw > 1.5 else ("TRIM" if dw < -1.5 else "HOLD")
        trades.append(
            RebalanceTrade(
                ticker=t,
                current_weight_pct=cw,
                target_weight_pct=tw,
                delta_weight_pct=dw,
                action=action,
            )
        )
    trades.sort(key=lambda x: abs(x.delta_weight_pct), reverse=True)
    return trades
