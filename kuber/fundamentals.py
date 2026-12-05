"""Real-world company fundamentals, earnings surprises, and options implied volatility."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent / "cache"
PROFILE_TTL_SECONDS = 4 * 3600  # 4 hours


@dataclass
class AssetProfile:
    ticker: str
    sector: str
    forward_pe: float | None
    revenue_growth_pct: float | None
    profit_margin_pct: float | None
    last_eps_surprise_pct: float | None
    atm_iv_pct: float | None
    put_call_oi_ratio: float | None
    rvol_5d: float | None
    money_flow_10d: float | None  # [-1, +1] real volume-weighted up/down flow
    short_name: str | None = None


def _safe_float(val) -> float | None:
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return float(val)
    except Exception:
        return None


def _fetch_single_profile(sym: str) -> AssetProfile:
    yf_logger = logging.getLogger("yfinance")
    prev_level = yf_logger.level
    yf_logger.setLevel(logging.CRITICAL)

    try:
        tk = yf.Ticker(sym)
        sector = "ETF / Macro"
        short_name: str | None = None
        quote_type = ""
        fwd_pe: float | None = None
        rev_growth: float | None = None
        margin: float | None = None
        eps_surprise: float | None = None
        atm_iv: float | None = None
        pcr: float | None = None
        rvol_5d: float | None = None
        money_flow_10d: float | None = None

        # 1. Fundamentals
        try:
            info = tk.info or {}
            quote_type = str(info.get("quoteType") or "").upper()
            sector = str(info.get("sector") or quote_type or "Unknown")
            raw_name = info.get("shortName") or info.get("longName")
            if raw_name:
                short_name = str(raw_name).strip()
            if quote_type != "ETF":
                fwd_pe = _safe_float(info.get("forwardPE"))
                rg = _safe_float(info.get("revenueGrowth"))
                rev_growth = rg * 100.0 if rg is not None else None
                pm = _safe_float(info.get("profitMargins"))
                margin = pm * 100.0 if pm is not None else None
        except Exception:
            pass

        # 2. Latest Earnings Surprise (equities only; skip ETFs to avoid 404 noise)
        if quote_type != "ETF":
            try:
                eh = tk.earnings_history
                if eh is not None and not eh.empty and "surprisePercent" in eh.columns:
                    val = _safe_float(eh["surprisePercent"].dropna().iloc[-1])
                    if val is not None:
                        eps_surprise = val * 100.0 if abs(val) <= 2.0 else val
            except Exception:
                pass

        # 3. Options Implied Volatility & Put/Call Open Interest Ratio
        try:
            expiries = tk.options
            if expiries:
                chain = tk.option_chain(expiries[0])
                calls = chain.calls
                puts = chain.puts

                spot = _safe_float(tk.fast_info.get("lastPrice"))
                if spot is None and not calls.empty:
                    spot = _safe_float(calls["strike"].median())

                if spot and not calls.empty and "impliedVolatility" in calls.columns:
                    calls_valid = calls.dropna(subset=["strike", "impliedVolatility"])
                    if not calls_valid.empty:
                        idx_atm = (calls_valid["strike"] - spot).abs().idxmin()
                        iv_val = _safe_float(calls_valid.loc[idx_atm, "impliedVolatility"])
                        if iv_val is not None and iv_val > 0:
                            atm_iv = iv_val * 100.0

                c_oi = float(calls["openInterest"].fillna(0).sum()) if "openInterest" in calls.columns else 0.0
                p_oi = float(puts["openInterest"].fillna(0).sum()) if "openInterest" in puts.columns else 0.0
                if c_oi > 0:
                    pcr = p_oi / c_oi
        except Exception:
            pass

        # 4. Real Volume Flow (Relative Volume 5d vs 60d + 10d Up/Down Volume Imbalance)
        try:
            hist = tk.history(period="4mo", auto_adjust=True)
            if hist is not None and len(hist) >= 20 and "Volume" in hist.columns:
                vol = hist["Volume"].astype(float)
                ret = hist["Close"].pct_change().fillna(0.0)
                avg60 = float(vol.tail(60).mean())
                avg5 = float(vol.tail(5).mean())
                if avg60 > 0:
                    rvol_5d = avg5 / avg60

                recent_vol = vol.tail(10)
                recent_ret = ret.tail(10)
                total_v = float(recent_vol.sum())
                if total_v > 0:
                    signed_v = float((recent_vol * np.sign(recent_ret)).sum())
                    money_flow_10d = signed_v / total_v
        except Exception:
            pass

        return AssetProfile(
            ticker=sym,
            sector=sector,
            forward_pe=fwd_pe,
            revenue_growth_pct=rev_growth,
            profit_margin_pct=margin,
            last_eps_surprise_pct=eps_surprise,
            atm_iv_pct=atm_iv,
            put_call_oi_ratio=pcr,
            rvol_5d=rvol_5d,
            money_flow_10d=money_flow_10d,
            short_name=short_name,
        )
    finally:
        yf_logger.setLevel(prev_level)


def fetch_asset_profiles(tickers: list[str], use_cache: bool = True) -> dict[str, AssetProfile]:
    """Fetch fundamentals, earnings surprise, options IV, and volume flow in parallel with caching."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = ",".join(sorted(tickers))
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    cache_file = CACHE_DIR / f"profiles_v2_{digest}.json"

    if use_cache and cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < PROFILE_TTL_SECONDS:
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                return {k: AssetProfile(**v) for k, v in raw.items()}
            except Exception:
                pass

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(tickers)))) as pool:
        results = list(pool.map(_fetch_single_profile, tickers))

    profiles = {p.ticker: p for p in results}
    if use_cache and profiles:
        try:
            cache_file.write_text(
                json.dumps({k: asdict(v) for k, v in profiles.items()}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
    return profiles
