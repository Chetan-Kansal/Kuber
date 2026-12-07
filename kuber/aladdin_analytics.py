"""Aladdin-style multi-scenario matrix, factor correlation, asset-class drill-down, and risk limits."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from kuber.factor_engine import AssetFactorModel, run_stress_test
from kuber.portfolio import PortfolioRiskReport, compute_portfolio_risk
from kuber.scenarios import SCENARIO_LIBRARY


@dataclass
class ComplianceAlert:
    rule: str
    target: str
    actual_value: str
    limit_value: str
    status: str  # "BREACH" or "PASS"


def compute_factor_correlation_matrix(factor_returns: pd.DataFrame) -> dict:
    """Compute real correlation matrix across macro factors for heatmap visualization."""
    if factor_returns.empty:
        return {"factors": [], "matrix": []}
    corr = factor_returns.corr().fillna(0.0)
    factors = list(corr.columns)
    matrix = [[round(float(corr.iloc[i, j]), 2) for j in range(len(factors))] for i in range(len(factors))]
    return {"factors": factors, "matrix": matrix}


def compute_asset_class_drilldown(
    portfolio_report: PortfolioRiskReport | None,
    profiles: dict,
) -> list[dict]:
    """Aggregate Weight % and Component VaR Risk Share % by Asset Class / Sector."""
    if not portfolio_report:
        return []

    buckets: dict[str, dict[str, float]] = {}
    for pos in portfolio_report.positions:
        prof = profiles.get(pos.ticker)
        sector = getattr(prof, "sector", None) or "Equity"
        if pos.ticker in {"TLT", "IEF", "SHY"}:
            bucket = "Fixed Income / Rates"
        elif pos.ticker in {"GLD", "SLV", "USO"}:
            bucket = "Commodities / Hedges"
        elif sector in {"ETF", "INDEX"}:
            bucket = "Broad Equity Index"
        else:
            bucket = f"Equity — {sector}"

        if bucket not in buckets:
            buckets[bucket] = {"market_value": 0.0, "weight_pct": 0.0, "risk_share_pct": 0.0, "expected_pnl": 0.0}
        buckets[bucket]["market_value"] += pos.market_value
        buckets[bucket]["weight_pct"] += pos.weight_pct
        buckets[bucket]["risk_share_pct"] += pos.risk_share_pct
        buckets[bucket]["expected_pnl"] += pos.expected_pnl

    rows = [
        {
            "bucket": k,
            "market_value": round(v["market_value"], 2),
            "weight_pct": round(v["weight_pct"], 1),
            "risk_share_pct": round(v["risk_share_pct"], 1),
            "expected_pnl": round(v["expected_pnl"], 2),
        }
        for k, v in buckets.items()
    ]
    rows.sort(key=lambda x: abs(x["risk_share_pct"]), reverse=True)
    return rows


def evaluate_risk_limits(
    portfolio_report: PortfolioRiskReport | None,
    port_summary: dict[str, float],
    max_position_weight_pct: float = 30.0,
    max_risk_share_pct: float = 35.0,
    max_portfolio_var_pct: float = 10.0,
) -> list[dict]:
    """Evaluate institutional compliance / risk limits (Aladdin Risk Alerts)."""
    alerts: list[ComplianceAlert] = []
    var_pct = float(port_summary.get("var_95_pct", 0.0))
    alerts.append(
        ComplianceAlert(
            rule="Portfolio 95% VaR Limit",
            target="Portfolio",
            actual_value=f"{var_pct:.2f}%",
            limit_value=f"<= {max_portfolio_var_pct:.1f}%",
            status="BREACH" if var_pct > max_portfolio_var_pct else "PASS",
        )
    )

    if portfolio_report:
        for pos in portfolio_report.positions:
            if pos.weight_pct > max_position_weight_pct:
                alerts.append(
                    ComplianceAlert(
                        rule="Single-Name Concentration",
                        target=pos.ticker,
                        actual_value=f"{pos.weight_pct:.1f}%",
                        limit_value=f"<= {max_position_weight_pct:.1f}%",
                        status="BREACH",
                    )
                )
            if pos.risk_share_pct > max_risk_share_pct:
                alerts.append(
                    ComplianceAlert(
                        rule="Single-Name Risk Share",
                        target=pos.ticker,
                        actual_value=f"{pos.risk_share_pct:.1f}%",
                        limit_value=f"<= {max_risk_share_pct:.1f}%",
                        status="BREACH",
                    )
                )
        if all(a.status == "PASS" for a in alerts):
            alerts.append(
                ComplianceAlert(
                    rule="Position Weight & Risk Limits",
                    target="All Holdings",
                    actual_value="Within Caps",
                    limit_value=f"Wt <= {max_position_weight_pct:.0f}%, Risk <= {max_risk_share_pct:.0f}%",
                    status="PASS",
                )
            )

    return [
        {
            "rule": a.rule,
            "target": a.target,
            "actual_value": a.actual_value,
            "limit_value": a.limit_value,
            "status": a.status,
        }
        for a in alerts
    ]


def run_multi_scenario_matrix(
    models: dict[str, AssetFactorModel],
    factor_returns: pd.DataFrame,
    tickers: list[str],
    horizon_days: int = 5,
    holdings: dict[str, float] | None = None,
    latest_px_map: dict[str, float] | None = None,
) -> dict:
    """Run 5 benchmark crisis/macro scenarios simultaneously for side-by-side comparison."""
    keys = [
        "iran_oil_crisis",
        "russia_ukraine",
        "jensen_ai_shock",
        "housing_crash",
        "jensen_ai_boom",
    ]
    scenarios_out = []
    for k in keys:
        spec = SCENARIO_LIBRARY[k]
        sim_paths: dict = {}
        results, summary = run_stress_test(
            models=models,
            factor_returns=factor_returns,
            factor_shocks=spec.factor_shocks,
            horizon_days=horizon_days,
            vol_multiplier=spec.vol_multiplier,
            n_sims=2000,
            sim_paths_out=sim_paths,
        )
        asset_map = {r.ticker: round(r.shock_expected_pct, 2) for r in results}
        port_pnl = None
        if holdings and latest_px_map:
            rep = compute_portfolio_risk(holdings, latest_px_map, sim_paths)
            if rep:
                port_pnl = round(rep.expected_pnl, 2)

        scenarios_out.append({
            "key": k,
            "name": spec.name,
            "portfolio_mean_pct": round(summary["mean_pct"], 2),
            "portfolio_var_95_pct": round(summary["var_95_pct"], 2),
            "portfolio_pnl": port_pnl,
            "assets": {t: asset_map.get(t, 0.0) for t in tickers},
        })

    return {"tickers": tickers, "scenarios": scenarios_out}
