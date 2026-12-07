"""Barra-style cross-sectional equity style factors (Momentum, Value, Quality, Volatility)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from kuber.fundamentals import AssetProfile


@dataclass
class StyleExposure:
    ticker: str
    momentum_z: float
    volatility_z: float
    value_z: float
    quality_z: float
    summary_tag: str


def _zscore_dict(raw: dict[str, float]) -> dict[str, float]:
    if len(raw) < 2:
        return {k: 0.0 for k in raw}
    vals = np.array(list(raw.values()), dtype=float)
    std = float(np.std(vals))
    if std < 1e-9:
        return {k: 0.0 for k in raw}
    mean = float(np.mean(vals))
    return {k: float(np.clip((v - mean) / std, -3.0, 3.0)) for k, v in raw.items()}


def compute_style_exposures(
    prices: pd.DataFrame,
    tickers: list[str],
    profiles: dict[str, AssetProfile] | None = None,
) -> dict[str, StyleExposure]:
    """Compute cross-sectional z-scores for Momentum, Volatility, Value, and Quality."""
    raw_mom: dict[str, float] = {}
    raw_vol: dict[str, float] = {}
    raw_val: dict[str, float] = {}
    raw_qual: dict[str, float] = {}

    for t in tickers:
        if t not in prices.columns:
            continue
        s = prices[t].dropna()
        if len(s) >= 252:
            # 12M-1M Momentum (skip most recent 21 trading days)
            raw_mom[t] = float(s.iloc[-21] / s.iloc[-252] - 1.0)
        elif len(s) >= 60:
            raw_mom[t] = float(s.iloc[-1] / s.iloc[-60] - 1.0)

        if len(s) >= 60:
            ret60 = s.pct_change().dropna().tail(60)
            raw_vol[t] = float(ret60.std() * np.sqrt(252))

        if profiles and t in profiles:
            p = profiles[t]
            if p.forward_pe is not None and p.forward_pe > 0:
                raw_val[t] = 1.0 / p.forward_pe  # Earnings yield
            q_parts = []
            if p.revenue_growth_pct is not None:
                q_parts.append(p.revenue_growth_pct)
            if p.profit_margin_pct is not None:
                q_parts.append(p.profit_margin_pct)
            if p.last_eps_surprise_pct is not None:
                q_parts.append(p.last_eps_surprise_pct)
            if q_parts:
                raw_qual[t] = float(np.mean(q_parts))

    z_mom = _zscore_dict(raw_mom)
    z_vol = _zscore_dict(raw_vol)
    z_val = _zscore_dict(raw_val)
    z_qual = _zscore_dict(raw_qual)

    exposures: dict[str, StyleExposure] = {}
    for t in tickers:
        mz = z_mom.get(t, 0.0)
        vz = z_vol.get(t, 0.0)
        valz = z_val.get(t, 0.0)
        qz = z_qual.get(t, 0.0)

        tags = []
        if abs(mz) >= 0.7:
            tags.append(f"{'High' if mz > 0 else 'Low'} Mom ({mz:+.1f}σ)")
        if abs(vz) >= 0.7:
            tags.append(f"{'High' if vz > 0 else 'Low'} Vol ({vz:+.1f}σ)")
        if abs(valz) >= 0.7:
            tags.append(f"{'Value' if valz > 0 else 'Expensive'} ({valz:+.1f}σ)")
        if abs(qz) >= 0.7:
            tags.append(f"{'High' if qz > 0 else 'Weak'} Qual ({qz:+.1f}σ)")

        exposures[t] = StyleExposure(
            ticker=t,
            momentum_z=mz,
            volatility_z=vz,
            value_z=valz,
            quality_z=qz,
            summary_tag=", ".join(tags) if tags else "Style Neutral",
        )
    return exposures
