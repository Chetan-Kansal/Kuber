"""IEEE / Springer empirical ablation suite and Kupiec POF VaR statistical tests."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, t as student_t
from tabulate import tabulate

from kuber.backtest import BENCHMARK_EVENTS, run_out_of_sample_backtest
from kuber.data_loader import (
    DEFAULT_WATCHLIST,
    INDIA_WATCHLIST,
    US_MACRO_FACTORS,
    compute_factor_and_asset_returns,
    fetch_prices,
)
from kuber.factor_engine import fit_factor_models, run_stress_test
from kuber.optimizer import optimize_rebalance
from kuber.scenarios import map_event_to_scenario

PAPER_DIR = Path(__file__).resolve().parent.parent / "paper_results"


def kupiec_pof_test(exceedances: int, total_obs: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute Kupiec (1995) Proportion of Failures (POF) LR statistic and p-value."""
    if total_obs <= 0 or exceedances <= 0 or exceedances >= total_obs:
        return 0.0, 1.0 if exceedances == int(round(alpha * total_obs)) else 0.0
    p_hat = exceedances / total_obs
    ll_null = (total_obs - exceedances) * np.log(1.0 - alpha) + exceedances * np.log(alpha)
    ll_alt = (total_obs - exceedances) * np.log(1.0 - p_hat) + exceedances * np.log(p_hat)
    lr_pof = float(-2.0 * (ll_null - ll_alt))
    p_val = float(chi2.sf(lr_pof, df=1))
    return lr_pof, p_val


def ablation_1_kupiec_var(prices: pd.DataFrame, tickers: list[str], eval_days: int = 500) -> list[dict]:
    """Ablation 1: Rolling 1-day 95% VaR Kupiec POF test (Gaussian vs Student-t df=5 + EWMA)."""
    rows = []
    df_t = 5.0
    t_scale = np.sqrt((df_t - 2.0) / df_t)
    z_gauss = float(norm.ppf(0.05))
    z_t = float(student_t.ppf(0.05, df=df_t) * t_scale)

    for sym in tickers:
        if sym not in prices.columns:
            continue
        ret = prices[sym].pct_change().dropna()
        if len(ret) < eval_days + 252:
            continue

        # Strictly causal rolling 1-step-ahead volatility (shifted by 1 day)
        vol_static = ret.rolling(252).std().shift(1)
        vol_ewma = ret.ewm(span=20, adjust=False).std().shift(1)

        eval_slice = ret.iloc[-eval_days:]
        v_stat = vol_static.loc[eval_slice.index]
        v_ewma = vol_ewma.loc[eval_slice.index]

        var_gauss = z_gauss * v_stat
        var_student = z_t * (0.5 * v_stat + 0.5 * v_ewma)

        exc_g = int((eval_slice < var_gauss).sum())
        exc_t = int((eval_slice < var_student).sum())
        lr_g, p_g = kupiec_pof_test(exc_g, len(eval_slice), alpha=0.05)
        lr_t, p_t = kupiec_pof_test(exc_t, len(eval_slice), alpha=0.05)

        rows.append({
            "ticker": sym,
            "obs": len(eval_slice),
            "gauss_exc_pct": round(exc_g / len(eval_slice) * 100.0, 2),
            "gauss_kupiec_p": round(p_g, 4),
            "student_exc_pct": round(exc_t / len(eval_slice) * 100.0, 2),
            "student_kupiec_p": round(p_t, 4),
            "gauss_lr": round(lr_g, 3),
            "student_lr": round(lr_t, 3),
        })
    return rows


def ablation_2_regime_ols(prices: pd.DataFrame, tickers: list[str]) -> dict:
    """Ablation 2: Static Unweighted OLS vs Crisis-Regime Weighted OLS + EWMA."""
    _, sum_static = run_out_of_sample_backtest(prices, tickers, horizon_days=5, crisis_regime=False)
    _, sum_crisis = run_out_of_sample_backtest(prices, tickers, horizon_days=5, crisis_regime=True)
    return {"static_ols": sum_static, "crisis_ewma": sum_crisis}


def ablation_3_cross_market_r2(india_prices: pd.DataFrame, us_factor_prices: pd.DataFrame) -> list[dict]:
    """Ablation 3: US Macro Factors vs Native Indian Macro Factors on NSE equities."""
    india_tickers = [t for t in INDIA_WATCHLIST if t in india_prices.columns and not india_prices[t].dropna().empty]
    if not india_tickers:
        return []

    # Native Indian factors
    in_asset_ret, in_factor_ret = compute_factor_and_asset_returns(india_prices, india_tickers)
    in_models = fit_factor_models(in_asset_ret, in_factor_ret, crisis_regime=True)

    # US macro factors aligned against Indian equities
    us_cols = [sym for sym in US_MACRO_FACTORS.values() if sym in us_factor_prices.columns]
    merged = pd.concat([india_prices[india_tickers], us_factor_prices[us_cols]], axis=1).ffill()
    us_factor_df = pd.DataFrame(index=merged.index)
    for name, sym in US_MACRO_FACTORS.items():
        if sym in merged.columns:
            us_factor_df[name] = merged[sym].diff() if name in {"Rates10Y", "VIX"} else merged[sym].pct_change()
    us_factor_df = us_factor_df.dropna(how="all")
    us_asset_ret = merged[india_tickers].pct_change().loc[us_factor_df.index]
    us_models = fit_factor_models(us_asset_ret, us_factor_df, crisis_regime=True)

    rows = []
    for t in india_tickers:
        r2_us = us_models[t].r_squared if t in us_models else 0.0
        r2_in = in_models[t].r_squared if t in in_models else 0.0
        rows.append({
            "ticker": t,
            "r2_us_factors": round(r2_us, 3),
            "r2_india_factors": round(r2_in, 3),
            "r2_gain": round(r2_in - r2_us, 3),
        })
    return rows


def ablation_4_cvar_optimizer(prices: pd.DataFrame, tickers: list[str], horizon_days: int = 5) -> list[dict]:
    """Ablation 4: Equal-Weight vs Mean-CVaR Optimal Rebalanced Portfolio across real crises."""
    idx = prices.index
    rows = []
    for label, date_str, event_prompt in BENCHMARK_EVENTS:
        pos = int(idx.searchsorted(pd.Timestamp(date_str)))
        if pos < 120 or pos + horizon_days >= len(idx):
            continue

        train_prices = prices.iloc[:pos]
        asset_ret, factor_ret = compute_factor_and_asset_returns(train_prices, tickers)
        if len(asset_ret) < 60:
            continue

        scenario = map_event_to_scenario(event_prompt)
        models = fit_factor_models(asset_ret, factor_ret, crisis_regime=True)
        sim_paths: dict = {}
        _, eq_summary = run_stress_test(
            models=models,
            factor_returns=factor_ret,
            factor_shocks=scenario.factor_shocks,
            horizon_days=horizon_days,
            vol_multiplier=scenario.vol_multiplier,
            n_sims=2000,
            sim_paths_out=sim_paths,
        )

        valid = [t for t in tickers if t in sim_paths]
        eq_w = {t: 1.0 / len(valid) for t in valid}
        trades = optimize_rebalance(valid, eq_w, sim_paths, max_weight=0.35, risk_aversion=2.0)
        opt_w = {tr.ticker: tr.target_weight_pct / 100.0 for tr in trades}

        # Predicted 95% CVaR under optimal weights
        opt_port_sim = np.zeros(len(next(iter(sim_paths.values()))), dtype=float)
        for t in valid:
            opt_port_sim += opt_w.get(t, 0.0) * sim_paths[t]
        p05 = float(np.percentile(opt_port_sim, 5))
        opt_cvar = float(-np.mean(opt_port_sim[opt_port_sim <= p05]) * 100.0)

        # Actual realized 5D return
        base_pos = pos - 1
        end_pos = min(base_pos + horizon_days, len(idx) - 1)
        eq_real = 0.0
        opt_real = 0.0
        for t in valid:
            p0 = float(prices[t].iloc[base_pos])
            p1 = float(prices[t].iloc[end_pos])
            r_pct = (p1 / p0 - 1.0) * 100.0 if p0 > 0 else 0.0
            eq_real += eq_w[t] * r_pct
            opt_real += opt_w.get(t, 0.0) * r_pct

        rows.append({
            "event": label,
            "date": str(idx[pos].date()),
            "eq_cvar_95_pct": round(eq_summary["cvar_95_pct"], 2),
            "opt_cvar_95_pct": round(opt_cvar, 2),
            "eq_realized_pct": round(eq_real, 2),
            "opt_realized_pct": round(opt_real, 2),
        })
    return rows


def run_all_benchmarks() -> dict:
    """Execute all 4 IEEE/Springer empirical ablation studies and save LaTeX/JSON artifacts."""
    print("Fetching US & Indian market datasets for IEEE/Springer ablation benchmark...")
    us_prices = fetch_prices(DEFAULT_WATCHLIST, start="2018-01-01")
    in_tickers = ["^NSEI", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
    in_prices = fetch_prices(in_tickers, start="2018-01-01")

    a1 = ablation_1_kupiec_var(us_prices, DEFAULT_WATCHLIST, eval_days=500)
    a2 = ablation_2_regime_ols(us_prices, DEFAULT_WATCHLIST)
    a3 = ablation_3_cross_market_r2(in_prices, us_prices)
    a4 = ablation_4_cvar_optimizer(us_prices, DEFAULT_WATCHLIST, horizon_days=5)

    print("\n[Ablation 1] 1D 95% VaR Kupiec POF Test (500 Trading Days; p > 0.05 = Calibrated):")
    print(tabulate(
        [[r["ticker"], f"{r['gauss_exc_pct']}%", r["gauss_kupiec_p"], f"{r['student_exc_pct']}%", r["student_kupiec_p"]] for r in a1],
        headers=["Ticker", "Gauss Exc (5%)", "Gauss p-val", "Student-t Exc", "Student-t p-val"],
        tablefmt="github",
    ))

    print("\n[Ablation 2] Static OLS vs. Crisis-Regime EWMA (7 Historical Shocks):")
    print(tabulate(
        [
            ["Static Unweighted OLS", f"{a2['static_ols']['overall_directional_acc_pct']:.1f}%", f"{a2['static_ols']['mean_rank_corr']:+.2f}", f"{a2['static_ols']['overall_interval_coverage_pct']:.1f}%", f"{a2['static_ols']['overall_mae_pct']:.2f}%"],
            ["Crisis-Regime + EWMA", f"{a2['crisis_ewma']['overall_directional_acc_pct']:.1f}%", f"{a2['crisis_ewma']['mean_rank_corr']:+.2f}", f"{a2['crisis_ewma']['overall_interval_coverage_pct']:.1f}%", f"{a2['crisis_ewma']['overall_mae_pct']:.2f}%"],
        ],
        headers=["Model Variant", "Dir Acc", "Rank Corr", "90% Cov", "MAE"],
        tablefmt="github",
    ))

    print("\n[Ablation 3] Cross-Market Factor Localization (Indian Equities R^2):")
    print(tabulate(
        [[r["ticker"], r["r2_us_factors"], r["r2_india_factors"], f"{r['r2_gain']:+.3f}"] for r in a3],
        headers=["Ticker", "R^2 (US Factors)", "R^2 (India Factors)", "Gain"],
        tablefmt="github",
    ))

    print("\n[Ablation 4] Equal-Weight vs. Mean-CVaR Optimal Rebalance (Out-of-Sample Crises):")
    print(tabulate(
        [[r["event"], r["date"], f"{r['eq_cvar_95_pct']}%", f"{r['opt_cvar_95_pct']}%", f"{r['eq_realized_pct']:+.2f}%", f"{r['opt_realized_pct']:+.2f}%"] for r in a4],
        headers=["Event", "Date", "EW CVaR", "Opt CVaR", "EW Realized", "Opt Realized"],
        tablefmt="github",
    ))

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "ablation_1_kupiec_var": a1,
        "ablation_2_regime_ols": a2,
        "ablation_3_cross_market_r2": a3,
        "ablation_4_cvar_optimizer": a4,
    }
    (PAPER_DIR / "ablation_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Export IEEE/Springer LaTeX tables
    tex_lines = [
        "% Auto-generated by kuber/research_benchmark.py for IEEE/Springer manuscript",
        "\\begin{table}[h]\\centering\\caption{Kupiec POF 95\\% VaR Calibration (500 Trading Days)}",
        "\\begin{tabular}{lcccc}\\hline",
        "Ticker & Gauss Exc & Gauss $p$-val & Student-$t$ Exc & Student-$t$ $p$-val \\\\\\hline",
    ]
    for r in a1:
        tex_lines.append(f"{r['ticker']} & {r['gauss_exc_pct']}\\% & {r['gauss_kupiec_p']} & {r['student_exc_pct']}\\% & {r['student_kupiec_p']} \\\\")
    tex_lines += ["\\hline\\end{tabular}\\end{table}", ""]

    tex_lines += [
        "\\begin{table}[h]\\centering\\caption{Cross-Market Factor Localization ($R^2$ on NSE Equities)}",
        "\\begin{tabular}{lccc}\\hline",
        "Ticker & US Factors $R^2$ & India Factors $R^2$ & $\\Delta R^2$ \\\\\\hline",
    ]
    for r in a3:
        tex_lines.append(f"{r['ticker'].replace('_', '\\_')} & {r['r2_us_factors']} & {r['r2_india_factors']} & {r['r2_gain']:+.3f} \\\\")
    tex_lines += ["\\hline\\end{tabular}\\end{table}"]

    (PAPER_DIR / "ablation_tables.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"\nSaved publication artifacts to {PAPER_DIR}/ablation_summary.json and ablation_tables.tex")
    return summary_payload
