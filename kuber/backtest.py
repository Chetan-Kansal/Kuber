"""Strict out-of-sample historical backtester for Kuber."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from kuber.data_loader import compute_factor_and_asset_returns
from kuber.factor_engine import fit_factor_models, run_stress_test
from kuber.scenarios import map_event_to_scenario


@dataclass
class BacktestEventScore:
    label: str
    event_date: str
    n_assets: int
    directional_acc_pct: float
    rank_corr: float
    interval_coverage_pct: float
    mae_pct: float


BENCHMARK_EVENTS: list[tuple[str, str, str]] = [
    ("Russia-Ukraine Invasion", "2022-02-24", "Russia Ukraine escalation"),
    ("Oct 2023 Middle East Conflict", "2023-10-09", "Iran war oil crisis"),
    ("US AI Chip Export Rules", "2023-10-17", "Jensen Huang AI chip export ban"),
    ("NVDA Q4 AI Blowout", "2024-02-22", "Jensen Huang AI boom"),
    ("Apr 2024 Iran-Israel Escalation", "2024-04-15", "Iran war oil crisis"),
    ("2024 US Election Day-After", "2024-11-06", "Political election tariff shift"),
    ("DeepSeek / NVDA Selloff", "2025-01-27", "Jensen Huang AI chip export ban"),
]


def run_out_of_sample_backtest(
    prices: pd.DataFrame,
    tickers: list[str],
    horizon_days: int = 5,
    crisis_regime: bool = True,
) -> tuple[list[BacktestEventScore], dict[str, float]]:
    """Backtest Kuber with zero lookahead bias across real historical shocks."""
    idx = prices.index
    scores: list[BacktestEventScore] = []

    all_dir_hits: list[int] = []
    all_cov_hits: list[int] = []
    all_abs_err: list[float] = []
    all_rank_corrs: list[float] = []

    for label, date_str, event_prompt in BENCHMARK_EVENTS:
        target_dt = pd.Timestamp(date_str)
        pos = int(idx.searchsorted(target_dt))
        if pos < 120 or pos + horizon_days >= len(idx):
            continue

        # Strict pre-event training slice (no lookahead)
        train_prices = prices.iloc[:pos]
        asset_ret, factor_ret = compute_factor_and_asset_returns(train_prices, tickers)
        if len(asset_ret) < 60:
            continue

        scenario = map_event_to_scenario(event_prompt)
        models = fit_factor_models(
            asset_ret, factor_ret, crisis_regime=crisis_regime
        )
        stress_results, _ = run_stress_test(
            models=models,
            factor_returns=factor_ret,
            factor_shocks=scenario.factor_shocks,
            horizon_days=horizon_days,
            vol_multiplier=scenario.vol_multiplier,
            n_sims=3000,
        )

        base_pos = pos - 1
        end_pos = min(base_pos + horizon_days, len(idx) - 1)

        preds: list[float] = []
        actuals: list[float] = []
        dir_hits: list[int] = []
        cov_hits: list[int] = []
        abs_errs: list[float] = []

        for r in stress_results:
            if r.ticker not in prices.columns:
                continue
            p0 = float(prices[r.ticker].iloc[base_pos])
            p1 = float(prices[r.ticker].iloc[end_pos])
            if p0 <= 0:
                continue
            actual_pct = (p1 / p0 - 1.0) * 100.0

            preds.append(r.shock_expected_pct)
            actuals.append(actual_pct)

            if abs(r.shock_expected_pct) > 0.1:
                dir_hits.append(int((r.shock_expected_pct > 0) == (actual_pct > 0)))
            cov_hits.append(int(r.mc_p05_pct <= actual_pct <= r.mc_p95_pct))
            abs_errs.append(abs(r.shock_expected_pct - actual_pct))

        if len(preds) < 3:
            continue

        rho, _ = spearmanr(preds, actuals)
        rho_val = float(rho) if not np.isnan(rho) else 0.0

        dir_acc = (sum(dir_hits) / len(dir_hits) * 100.0) if dir_hits else 0.0
        cov_pct = sum(cov_hits) / len(cov_hits) * 100.0
        mae = sum(abs_errs) / len(abs_errs)

        scores.append(
            BacktestEventScore(
                label=label,
                event_date=str(idx[pos].date()),
                n_assets=len(preds),
                directional_acc_pct=dir_acc,
                rank_corr=rho_val,
                interval_coverage_pct=cov_pct,
                mae_pct=mae,
            )
        )

        all_dir_hits.extend(dir_hits)
        all_cov_hits.extend(cov_hits)
        all_abs_err.extend(abs_errs)
        all_rank_corrs.append(rho_val)

    summary = {
        "events_tested": float(len(scores)),
        "overall_directional_acc_pct": (sum(all_dir_hits) / len(all_dir_hits) * 100.0) if all_dir_hits else 0.0,
        "mean_rank_corr": float(np.mean(all_rank_corrs)) if all_rank_corrs else 0.0,
        "overall_interval_coverage_pct": (sum(all_cov_hits) / len(all_cov_hits) * 100.0) if all_cov_hits else 0.0,
        "overall_mae_pct": float(np.mean(all_abs_err)) if all_abs_err else 0.0,
    }
    return scores, summary
