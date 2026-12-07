"""Multi-factor regression and Aladdin-style Monte Carlo stress-testing engine."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class AssetFactorModel:
    ticker: str
    betas: dict[str, float]
    alpha_daily: float
    r_squared: float
    residual_vol_daily: float
    ewma_vol_daily: float
    annualized_vol: float


@dataclass
class StressResult:
    ticker: str
    shock_expected_pct: float
    mc_mean_pct: float
    mc_median_pct: float
    mc_p05_pct: float
    mc_p95_pct: float
    var_95_pct: float
    cvar_95_pct: float
    r_squared: float
    top_driver: str


def compute_observation_weights(
    factor_returns: pd.DataFrame,
    crisis_regime: bool = False,
    halflife_days: int = 252,
) -> np.ndarray:
    """Compute exponential recency weights, optionally up-weighting stress days."""
    n_obs = len(factor_returns)
    ages = np.arange(n_obs - 1, -1, -1, dtype=float)
    weights = np.exp(-np.log(2.0) * ages / max(1, halflife_days))

    if crisis_regime and "VIX" in factor_returns.columns:
        vix_abs = np.abs(factor_returns["VIX"].to_numpy(dtype=float))
        threshold = float(np.percentile(vix_abs, 75)) if n_obs > 10 else 0.0
        stress_mask = vix_abs >= threshold
        weights = np.where(stress_mask, weights * 2.5, weights)

    weights /= np.sum(weights)
    return weights


def fit_factor_models(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    ridge_lambda: float = 1e-4,
    crisis_regime: bool = False,
    halflife_days: int = 504,
) -> dict[str, AssetFactorModel]:
    """Fit weighted regularized multi-factor OLS models for each asset.

    Aligns each asset individually with factor_returns so older assets (e.g. SPY, QQQ, XOM)
    retain multi-decade crisis history (2000 dot-com, 2008 housing crash) even when newer
    assets (e.g. DAL, GLD) have shorter histories.
    """
    factor_names = [c for c in factor_returns.columns if factor_returns[c].dropna().shape[0] >= 30]
    if not factor_names:
        return {}
    n_factors = len(factor_names)
    reg = np.diag([0.0] + [ridge_lambda] * n_factors)

    models: dict[str, AssetFactorModel] = {}
    for ticker in asset_returns.columns:
        # Fill occasional missing factor days with 0.0 after aligning on valid asset days
        asset_s = asset_returns[ticker].dropna()
        if len(asset_s) < 30:
            continue
        f_sub = factor_returns.loc[asset_s.index, factor_names].fillna(0.0)
        X_raw = f_sub.to_numpy(dtype=float)
        y = asset_s.to_numpy(dtype=float)
        n_obs = len(asset_s)

        obs_w = compute_observation_weights(
            f_sub, crisis_regime=crisis_regime, halflife_days=halflife_days
        )
        sqrt_w = np.sqrt(obs_w * n_obs)[:, None]

        X = np.column_stack([np.ones(n_obs), X_raw])
        Xw = X * sqrt_w
        XtX_inv = np.linalg.pinv(Xw.T @ Xw + reg)

        yw = y * sqrt_w[:, 0]
        coef = XtX_inv @ (Xw.T @ yw)
        alpha = float(coef[0])
        beta_vec = coef[1:]

        y_hat = X @ coef
        resid = y - y_hat
        ss_res = float(np.sum(obs_w * (resid ** 2)))
        y_mean = float(np.sum(obs_w * y))
        ss_tot = float(np.sum(obs_w * ((y - y_mean) ** 2)))
        r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        resid_vol = float(np.sqrt(ss_res))
        # 20-day EWMA residual volatility captures the current volatility regime
        ewma_var = float(pd.Series(resid).pow(2).ewm(span=20, adjust=False).mean().iloc[-1])
        ewma_vol = float(np.sqrt(max(ewma_var, 1e-10)))
        ann_vol = float(np.std(y, ddof=1) * np.sqrt(252))

        betas = {name: float(beta_vec[i]) for i, name in enumerate(factor_names)}
        models[ticker] = AssetFactorModel(
            ticker=ticker,
            betas=betas,
            alpha_daily=alpha,
            r_squared=r2,
            residual_vol_daily=resid_vol,
            ewma_vol_daily=ewma_vol,
            annualized_vol=ann_vol,
        )
    return models


def _compute_earnings_recession_drag(
    ticker: str,
    factor_shocks: dict[str, float],
    horizon_days: int,
    profiles: dict | None,
) -> float:
    """Stage-2 multi-month corporate margin & multiple compression drag for persistent shocks."""
    months = max(0.0, (horizon_days - 10) / 21.0)
    if months <= 0.0:
        return 0.0

    oil_shock = factor_shocks.get("Oil", 0.0)
    mkt_shock = factor_shocks.get("Market", 0.0)
    rates_shock = factor_shocks.get("Rates10Y", 0.0)
    if oil_shock < 0.10 and mkt_shock > -0.02:
        return 0.0

    prof = profiles.get(ticker) if profiles else None
    sector = prof.sector if prof else ""

    # Energy benefits from sustained high oil; Gold & Defense are insulated
    if sector == "Energy" or ticker in {"XOM", "CVX", "RELIANCE.NS"}:
        return 0.20 * max(0.0, oil_shock) * min(months, 3.0)
    if ticker in {"GLD", "TLT", "LMT", "RTX"}:
        return 0.0

    severity = min(1.5, max(oil_shock / 0.25, -mkt_shock / 0.05))
    drag = -0.045 * months * severity

    if prof and prof.profit_margin_pct is not None and prof.profit_margin_pct < 12.0:
        drag *= 1.5  # Thin-margin businesses (e.g. airlines) compress harder
    if prof and prof.forward_pe is not None and prof.forward_pe > 25.0 and rates_shock > 0:
        drag -= 0.025 * months * severity  # Multiple compression from sticky rates

    return max(drag, -0.35)


def run_stress_test(
    models: dict[str, AssetFactorModel],
    factor_returns: pd.DataFrame,
    factor_shocks: dict[str, float],
    horizon_days: int = 5,
    vol_multiplier: float = 1.5,
    n_sims: int = 5000,
    seed: int = 42,
    portfolio_weights: dict[str, float] | None = None,
    persistent: bool = False,
    profiles: dict | None = None,
    sim_paths_out: dict[str, np.ndarray] | None = None,
) -> tuple[list[StressResult], dict[str, float]]:
    """Run Aladdin-style scenario shock + correlated Monte Carlo simulation.

    Args:
        models: Fitted AssetFactorModel per ticker.
        factor_returns: Historical daily factor returns/changes.
        factor_shocks: Cumulative factor shock over the event window
            (e.g. {'Oil': 0.25, 'Market': -0.05, 'VIX': 10.0, 'Rates10Y': 0.20}).
        horizon_days: Event horizon in trading days.
        vol_multiplier: Crisis volatility scaling on factor & idiosyncratic noise.
        n_sims: Number of Monte Carlo paths.
        seed: Random seed for reproducibility.
        portfolio_weights: Optional weights per ticker (defaults to equal-weight).
    """
    rng = np.random.default_rng(seed)
    factor_names = list(factor_returns.columns)
    cov_daily = factor_returns.cov().to_numpy(dtype=float)

    # Scale daily covariance to horizon and apply crisis volatility regime multiplier
    cov_horizon = cov_daily * horizon_days * (vol_multiplier ** 2)
    cov_horizon = np.nan_to_num(cov_horizon, nan=0.0, posinf=1e-2, neginf=-1e-2)
    cov_horizon = 0.5 * (cov_horizon + cov_horizon.T)
    np.fill_diagonal(cov_horizon, np.maximum(np.diag(cov_horizon), 1e-8))
    # Ensure positive semi-definite
    eigvals, eigvecs = np.linalg.eigh(cov_horizon)
    eigvals = np.maximum(eigvals, 1e-10)
    cov_psd = (eigvecs * eigvals) @ eigvecs.T

    shock_mean = np.array([factor_shocks.get(f, 0.0) for f in factor_names], dtype=float)
    # Multivariate Student-t (df=5) captures real-world crisis fat tails better than Gaussian
    df_t = 5.0
    t_scale = np.sqrt((df_t - 2.0) / df_t)
    z_factors = rng.multivariate_normal(mean=np.zeros(len(factor_names)), cov=cov_psd * (t_scale ** 2), size=n_sims)
    chi_draws = rng.chisquare(df_t, size=n_sims) / df_t
    sim_factors = shock_mean + z_factors / np.sqrt(chi_draws)[:, None]

    results: list[StressResult] = []
    asset_sim_returns: dict[str, np.ndarray] = {}

    for ticker, model in models.items():
        beta_vec = np.array([model.betas.get(f, 0.0) for f in factor_names], dtype=float)

        # Deterministic factor-implied shock (+ Stage-2 persistent earnings drag if enabled)
        contributions = {
            f: model.betas.get(f, 0.0) * factor_shocks.get(f, 0.0)
            for f in factor_names
        }
        stage2_drag = (
            _compute_earnings_recession_drag(ticker, factor_shocks, horizon_days, profiles)
            if persistent
            else 0.0
        )
        det_shock = float(sum(contributions.values())) + stage2_drag
        top_driver = max(contributions, key=lambda k: abs(contributions[k]))

        # Simulated returns = alpha*horizon + factor_exposure + stage2_drag + fat-tailed Student-t idiosyncratic noise
        blended_vol = 0.5 * model.residual_vol_daily + 0.5 * model.ewma_vol_daily
        idio_std = blended_vol * np.sqrt(horizon_days) * vol_multiplier
        idio_noise = rng.standard_t(df_t, size=n_sims) * (idio_std * t_scale)
        sim_ret = (model.alpha_daily * horizon_days) + (sim_factors @ beta_vec) + stage2_drag + idio_noise
        # Floor at -99% for equity sanity
        sim_ret = np.maximum(sim_ret, -0.99)
        asset_sim_returns[ticker] = sim_ret

        p05 = float(np.percentile(sim_ret, 5))
        p95 = float(np.percentile(sim_ret, 95))
        tail = sim_ret[sim_ret <= p05]
        cvar_95 = float(np.mean(tail)) if len(tail) > 0 else p05

        results.append(
            StressResult(
                ticker=ticker,
                shock_expected_pct=det_shock * 100.0,
                mc_mean_pct=float(np.mean(sim_ret)) * 100.0,
                mc_median_pct=float(np.median(sim_ret)) * 100.0,
                mc_p05_pct=p05 * 100.0,
                mc_p95_pct=p95 * 100.0,
                var_95_pct=-p05 * 100.0,
                cvar_95_pct=-cvar_95 * 100.0,
                r_squared=model.r_squared,
                top_driver=f"{top_driver} ({contributions[top_driver]*100:+.2f}%)",
            )
        )

    # Portfolio-level summary
    tickers = list(models.keys())
    if portfolio_weights:
        w = np.array([portfolio_weights.get(t, 0.0) for t in tickers], dtype=float)
        if w.sum() > 0:
            w = w / w.sum()
    else:
        w = np.ones(len(tickers), dtype=float) / max(1, len(tickers))

    port_sim = np.zeros(n_sims, dtype=float)
    for idx, t in enumerate(tickers):
        port_sim += w[idx] * asset_sim_returns[t]

    p05_port = float(np.percentile(port_sim, 5))
    tail_port = port_sim[port_sim <= p05_port]
    cvar_port = float(np.mean(tail_port)) if len(tail_port) > 0 else p05_port

    portfolio_summary = {
        "mean_pct": float(np.mean(port_sim)) * 100.0,
        "median_pct": float(np.median(port_sim)) * 100.0,
        "p05_pct": p05_port * 100.0,
        "p95_pct": float(np.percentile(port_sim, 95)) * 100.0,
        "var_95_pct": -p05_port * 100.0,
        "cvar_95_pct": -cvar_port * 100.0,
    }
    if sim_paths_out is not None:
        sim_paths_out.update(asset_sim_returns)

    return results, portfolio_summary
