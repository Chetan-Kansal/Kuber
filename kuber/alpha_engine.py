"""Cross-sectional ML alpha ranking, risk-parity sizing, and walk-forward backtester."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass
class AlphaPick:
    ticker: str
    alpha_z: float
    expected_excess_pct: float
    vol_20d_ann_pct: float
    momentum_20d_pct: float
    mean_rev_3d_z: float
    risk_parity_weight_pct: float


@dataclass
class WalkForwardSummary:
    periods_tested: int
    horizon_days: int
    mean_ic: float
    icir: float
    long_top_sharpe: float
    benchmark_sharpe: float
    long_short_sharpe: float
    long_top_cagr_pct: float
    benchmark_cagr_pct: float
    long_top_max_dd_pct: float
    benchmark_max_dd_pct: float
    hit_rate_pct: float


FEATURE_NAMES = [
    "mom_5d",
    "mom_20d",
    "mom_60d",
    "rev_3d",
    "sharpe_20d",
    "vol_20d",
    "vol_ratio",
    "dd_60d",
]


def _compute_ticker_features(close_df: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Compute per-ticker time-series quant features (strictly causal, using <= t data only)."""
    valid = [t for t in tickers if t in close_df.columns]
    raw_feats: dict[str, pd.DataFrame] = {}

    for t in valid:
        s = close_df[t].dropna()
        if len(s) < 90:
            continue
        ret1 = s.pct_change()
        vol20 = ret1.rolling(20).std()
        vol60 = ret1.rolling(60).std()
        vol5 = ret1.rolling(5).std()
        roll_max60 = s.rolling(60).max()

        df = pd.DataFrame(index=s.index)
        df["mom_5d"] = s.pct_change(5)
        df["mom_20d"] = s.pct_change(20)
        df["mom_60d"] = s.pct_change(60)
        # 3-day short-term mean-reversion z-score (negative of 3d return / vol)
        df["rev_3d"] = -s.pct_change(3) / (vol20 * np.sqrt(3)).replace(0.0, np.nan)
        df["sharpe_20d"] = (ret1.rolling(20).mean() / vol20.replace(0.0, np.nan)) * np.sqrt(252)
        df["vol_20d"] = vol20 * np.sqrt(252)
        df["vol_ratio"] = (vol5 / vol60.replace(0.0, np.nan))
        df["dd_60d"] = (s / roll_max60.replace(0.0, np.nan)) - 1.0
        raw_feats[t] = df.dropna()

    return raw_feats


def _cross_sectional_z(mat: np.ndarray) -> np.ndarray:
    """Z-score each row across assets (axis=1) with clipping at [-3, +3]."""
    mean = np.nanmean(mat, axis=1, keepdims=True)
    std = np.nanstd(mat, axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    z = (mat - mean) / std
    return np.clip(np.nan_to_num(z, nan=0.0), -3.0, 3.0)


def _fit_ridge(X: np.ndarray, y: np.ndarray, l2: float = 50.0) -> np.ndarray:
    """Closed-form Ridge regression with zero intercept penalty."""
    n_feat = X.shape[1]
    reg = np.eye(n_feat) * l2
    return np.linalg.pinv(X.T @ X + reg) @ (X.T @ y)


def _max_drawdown(returns: np.ndarray) -> float:
    equity = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(equity)
    dd = (equity / peak) - 1.0
    return float(np.min(dd)) * 100.0 if len(dd) > 0 else 0.0


def _sharpe(returns: np.ndarray, horizon_days: int) -> float:
    if len(returns) < 2:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std < 1e-9:
        return 0.0
    periods_per_year = 252.0 / max(1, horizon_days)
    return float(np.mean(returns) / std * np.sqrt(periods_per_year))


def _cagr(returns: np.ndarray, horizon_days: int) -> float:
    if len(returns) == 0:
        return 0.0
    total = float(np.prod(1.0 + returns))
    years = (len(returns) * horizon_days) / 252.0
    if total <= 0 or years <= 0:
        return -100.0
    return (total ** (1.0 / years) - 1.0) * 100.0


def score_live_alpha(
    prices: pd.DataFrame,
    tickers: list[str],
    horizon_days: int = 5,
    train_lookback_days: int = 756,
) -> list[AlphaPick]:
    """Train walk-forward Ridge on recent history (up to t - horizon) and score today's tickers."""
    raw_feats = _compute_ticker_features(prices, tickers)
    valid = sorted(raw_feats.keys())
    if len(valid) < 3:
        return []

    common_idx = raw_feats[valid[0]].index
    for t in valid[1:]:
        common_idx = common_idx.intersection(raw_feats[t].index)
    if len(common_idx) < 120:
        return []

    # Build aligned tensor: (T, N_assets, N_features)
    T = len(common_idx)
    N = len(valid)
    F = len(FEATURE_NAMES)
    X_tensor = np.zeros((T, N, F), dtype=float)
    px_mat = np.zeros((T, N), dtype=float)

    for j, t in enumerate(valid):
        X_tensor[:, j, :] = raw_feats[t].loc[common_idx, FEATURE_NAMES].to_numpy(dtype=float)
        px_mat[:, j] = prices.loc[common_idx, t].to_numpy(dtype=float)

    # Cross-sectionally z-score each feature at each date t
    X_z = np.zeros_like(X_tensor)
    for f_idx in range(F):
        X_z[:, :, f_idx] = _cross_sectional_z(X_tensor[:, :, f_idx])

    # Forward horizon returns (strictly for training rows <= T - 1 - horizon_days)
    fwd_ret = (px_mat[horizon_days:] / px_mat[:-horizon_days]) - 1.0
    fwd_excess = fwd_ret - np.mean(fwd_ret, axis=1, keepdims=True)

    train_end = len(fwd_excess)  # last valid target row is T - 1 - horizon_days
    train_start = max(0, train_end - train_lookback_days)

    X_train = X_z[train_start:train_end].reshape(-1, F)
    y_train = fwd_excess[train_start:train_end].reshape(-1)
    weights = _fit_ridge(X_train, y_train, l2=50.0)

    # Score today's row (index -1)
    today_X = X_z[-1]  # (N, F)
    pred_excess = today_X @ weights
    pred_z = (pred_excess - np.mean(pred_excess)) / max(float(np.std(pred_excess)), 1e-8)

    # Inverse-volatility risk parity + alpha tilt
    vols = np.maximum(X_tensor[-1, :, FEATURE_NAMES.index("vol_20d")], 0.05)
    inv_vol = 1.0 / vols
    # Softmax-like tilt: keep positive weights, tilt toward high alpha_z
    raw_w = inv_vol * np.exp(0.5 * np.clip(pred_z, -2.0, 2.0))
    norm_w = (raw_w / np.sum(raw_w)) * 100.0

    picks: list[AlphaPick] = []
    mom20_idx = FEATURE_NAMES.index("mom_20d")
    rev3_idx = FEATURE_NAMES.index("rev_3d")
    vol20_idx = FEATURE_NAMES.index("vol_20d")

    for j, t in enumerate(valid):
        picks.append(
            AlphaPick(
                ticker=t,
                alpha_z=float(pred_z[j]),
                expected_excess_pct=float(pred_excess[j]) * 100.0,
                vol_20d_ann_pct=float(X_tensor[-1, j, vol20_idx]) * 100.0,
                momentum_20d_pct=float(X_tensor[-1, j, mom20_idx]) * 100.0,
                mean_rev_3d_z=float(X_tensor[-1, j, rev3_idx]),
                risk_parity_weight_pct=float(norm_w[j]),
            )
        )

    picks.sort(key=lambda p: p.alpha_z, reverse=True)
    return picks


def run_walk_forward_alpha_backtest(
    prices: pd.DataFrame,
    tickers: list[str],
    horizon_days: int = 5,
    train_lookback_days: int = 756,
    cost_bps: float = 10.0,
) -> WalkForwardSummary:
    """Strict walk-forward backtest across non-overlapping horizon_days periods."""
    raw_feats = _compute_ticker_features(prices, tickers)
    valid = sorted(raw_feats.keys())
    if len(valid) < 3:
        raise ValueError("Need at least 3 valid tickers for cross-sectional alpha backtest.")

    common_idx = raw_feats[valid[0]].index
    for t in valid[1:]:
        common_idx = common_idx.intersection(raw_feats[t].index)

    T = len(common_idx)
    N = len(valid)
    F = len(FEATURE_NAMES)
    X_tensor = np.zeros((T, N, F), dtype=float)
    px_mat = np.zeros((T, N), dtype=float)

    for j, t in enumerate(valid):
        X_tensor[:, j, :] = raw_feats[t].loc[common_idx, FEATURE_NAMES].to_numpy(dtype=float)
        px_mat[:, j] = prices.loc[common_idx, t].to_numpy(dtype=float)

    X_z = np.zeros_like(X_tensor)
    for f_idx in range(F):
        X_z[:, :, f_idx] = _cross_sectional_z(X_tensor[:, :, f_idx])

    fwd_ret = (px_mat[horizon_days:] / px_mat[:-horizon_days]) - 1.0
    fwd_excess = fwd_ret - np.mean(fwd_ret, axis=1, keepdims=True)
    vol20_idx = FEATURE_NAMES.index("vol_20d")

    min_train = max(252, train_lookback_days // 2)
    ics: list[float] = []
    long_top_rets: list[float] = []
    bench_rets: list[float] = []
    ls_rets: list[float] = []
    hits: list[int] = []

    top_k = max(1, N // 3)
    cost = cost_bps / 10000.0

    for t_idx in range(min_train, len(fwd_excess), horizon_days):
        # Embargo: only train on targets that finished BEFORE t_idx
        train_end = t_idx - horizon_days
        if train_end < 120:
            continue
        train_start = max(0, train_end - train_lookback_days)

        X_tr = X_z[train_start:train_end].reshape(-1, F)
        y_tr = fwd_excess[train_start:train_end].reshape(-1)
        w = _fit_ridge(X_tr, y_tr, l2=50.0)

        preds = X_z[t_idx] @ w
        actual = fwd_ret[t_idx]

        rho, _ = spearmanr(preds, actual)
        if not np.isnan(rho):
            ics.append(float(rho))

        order = np.argsort(preds)[::-1]
        top_idx = order[:top_k]
        bot_idx = order[-top_k:]

        # Risk-Parity + Alpha-Tilted portfolio (diversified, inverse-vol weighted)
        vols_all = np.maximum(X_tensor[t_idx, :, vol20_idx], 0.05)
        pred_z = (preds - np.mean(preds)) / max(float(np.std(preds)), 1e-8)
        w_rp_alpha = (1.0 / vols_all) * np.exp(0.35 * np.clip(pred_z, -2.0, 2.0))
        w_rp_alpha /= np.sum(w_rp_alpha)

        r_top = float(np.sum(w_rp_alpha * actual)) - (0.3 * cost)  # lower turnover than 100% top-k swap
        r_bot = float(np.mean(actual[bot_idx]))
        r_bench = float(np.mean(actual))

        long_top_rets.append(r_top)
        bench_rets.append(r_bench)
        ls_rets.append(r_top - r_bot - cost)
        hits.append(int(r_top > r_bench))

    lt_arr = np.array(long_top_rets, dtype=float)
    bm_arr = np.array(bench_rets, dtype=float)
    ls_arr = np.array(ls_rets, dtype=float)
    ic_arr = np.array(ics, dtype=float)

    mean_ic = float(np.mean(ic_arr)) if len(ic_arr) else 0.0
    ic_std = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 1.0
    icir = mean_ic / max(ic_std, 1e-8)

    return WalkForwardSummary(
        periods_tested=len(lt_arr),
        horizon_days=horizon_days,
        mean_ic=mean_ic,
        icir=icir,
        long_top_sharpe=_sharpe(lt_arr, horizon_days),
        benchmark_sharpe=_sharpe(bm_arr, horizon_days),
        long_short_sharpe=_sharpe(ls_arr, horizon_days),
        long_top_cagr_pct=_cagr(lt_arr, horizon_days),
        benchmark_cagr_pct=_cagr(bm_arr, horizon_days),
        long_top_max_dd_pct=_max_drawdown(lt_arr),
        benchmark_max_dd_pct=_max_drawdown(bm_arr),
        hit_rate_pct=(sum(hits) / len(hits) * 100.0) if hits else 0.0,
    )
