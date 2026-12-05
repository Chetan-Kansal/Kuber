"""Real-world market and macro data loader with local disk caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
from typing import Iterable

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent / "cache"
PRICE_CACHE_TTL_SECONDS = 12 * 3600  # Refresh historical bars every 12 hours

# Core macro factor proxies used to model transmission channels
US_MACRO_FACTORS: dict[str, str] = {
    "Market": "SPY",
    "Oil": "CL=F",
    "Rates10Y": "^TNX",
    "VIX": "^VIX",
    "Gold": "GC=F",
    "USD": "DX-Y.NYB",
    "Semis": "SMH",
}

INDIA_MACRO_FACTORS: dict[str, str] = {
    "Market": "^NSEI",
    "Oil": "BZ=F",
    "Rates10Y": "^TNX",
    "VIX": "^INDIAVIX",
    "Gold": "GC=F",
    "USD": "INR=X",
    "Semis": "SMH",
}

MACRO_FACTORS: dict[str, str] = US_MACRO_FACTORS


def is_india_watchlist(tickers: Iterable[str]) -> bool:
    """Return True if the majority/any of the tickers are Indian NSE/BSE symbols."""
    t_list = list(tickers)
    if not t_list:
        return False
    india_count = sum(
        1 for t in t_list if t.endswith((".NS", ".BO")) or t in {"^NSEI", "^BSESN"}
    )
    return india_count >= max(1, len(t_list) // 2)


def get_macro_factors(tickers: Iterable[str]) -> dict[str, str]:
    """Select US or Indian macro factor proxies based on the target watchlist."""
    return INDIA_MACRO_FACTORS if is_india_watchlist(tickers) else US_MACRO_FACTORS

DEFAULT_WATCHLIST: list[str] = [
    "SPY",
    "QQQ",
    "NVDA",
    "XOM",
    "LMT",
    "DAL",
    "GLD",
    "TLT",
]

INDIA_WATCHLIST: list[str] = [
    "^NSEI",
    "^BSESN",
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "BHARTIARTL.NS",
]


def select_watchlist_for_event(event_text: str, explicit_tickers: list[str] | None) -> list[str]:
    """Auto-select Indian watchlist if user asks about India/Nifty/Sensex/NSE without --tickers."""
    if explicit_tickers:
        return explicit_tickers
    text = event_text.lower()
    india_keywords = ("india", "indian", "nifty", "sensex", "nse", "bse", "dalal", "rupee", "rbi")
    if any(k in text for k in india_keywords):
        return INDIA_WATCHLIST
    return DEFAULT_WATCHLIST


def _cache_path(tickers: list[str], start: str, end: str | None) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = f"{','.join(sorted(tickers))}_{start}_{end or 'latest'}"
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    return CACHE_DIR / f"prices_{digest}.parquet"


def fetch_prices(
    tickers: Iterable[str],
    start: str = "1998-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Download adjusted close prices for all requested tickers and macro factors."""
    t_list = list(tickers)
    factors = get_macro_factors(t_list)
    unique_tickers = sorted(set(t_list) | set(factors.values()))
    cache_file = _cache_path(unique_tickers, start, end)

    if use_cache and cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < PRICE_CACHE_TTL_SECONDS:
        try:
            df = pd.read_parquet(cache_file)
            if not df.empty:
                return df
        except Exception:
            pass
    if use_cache:
        csv_file = cache_file.with_suffix(".csv")
        if csv_file.exists() and (time.time() - csv_file.stat().st_mtime) < PRICE_CACHE_TTL_SECONDS:
            csv_df = load_cached_csv_fallback(unique_tickers, start, end)
            if csv_df is not None and not csv_df.empty:
                return csv_df

    raw = yf.download(
        unique_tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError(f"No price data returned for tickers: {unique_tickers}")

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].rename(columns={"Close": unique_tickers[0]})

    # Keep each column's full available history (do not drop early years when a newer ETF like DAL/GLD is absent)
    prices = prices.dropna(how="all").ffill()

    # Backfill any transiently failed tickers from older local cache if available
    stale_cache = load_cached_csv_fallback(unique_tickers, start, end)
    if stale_cache is not None and not stale_cache.empty:
        for col in unique_tickers:
            if (col not in prices.columns or prices[col].dropna().empty) and col in stale_cache.columns:
                prices[col] = stale_cache[col].reindex(prices.index).ffill()

    valid_cols = sum(1 for c in unique_tickers if c in prices.columns and not prices[c].dropna().empty)
    if use_cache and valid_cols >= max(1, int(0.7 * len(unique_tickers))):
        try:
            prices.to_parquet(cache_file)
        except Exception:
            # Parquet engine (pyarrow/fastparquet) may not be installed; fallback to csv
            prices.to_csv(cache_file.with_suffix(".csv"))

    return prices


def load_cached_csv_fallback(
    tickers: Iterable[str],
    start: str = "1998-01-01",
    end: str | None = None,
) -> pd.DataFrame | None:
    """Load CSV cache if parquet was unavailable."""
    t_list = list(tickers)
    factors = get_macro_factors(t_list)
    unique_tickers = sorted(set(t_list) | set(factors.values()))
    csv_file = _cache_path(unique_tickers, start, end).with_suffix(".csv")
    if csv_file.exists():
        return pd.read_csv(csv_file, index_col=0, parse_dates=True)
    return None


def compute_factor_and_asset_returns(
    prices: pd.DataFrame,
    assets: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily returns for assets and macro factors.

    Note: Rates10Y (^TNX) and VIX (^VIX) are modeled as daily point changes
    (percentage points / index points) rather than percentage returns, because
    shock scenarios specify e.g. '+0.25% yield' or '+10 VIX points'.
    """
    factors = get_macro_factors(assets)
    available_factors = {
        name: sym for name, sym in factors.items() if sym in prices.columns
    }
    factor_df = pd.DataFrame(index=prices.index)

    for name, sym in available_factors.items():
        series = prices[sym]
        if name in {"Rates10Y", "VIX"}:
            # ^TNX is quoted in % (e.g., 4.25), so diff() is percentage-point change.
            factor_df[name] = series.diff()
        else:
            factor_df[name] = series.pct_change()

    valid_assets = [a for a in assets if a in prices.columns]
    asset_returns = prices[valid_assets].pct_change()

    # Drop any factor column that failed to download (fewer than 30 valid observations)
    valid_factor_cols = [c for c in factor_df.columns if factor_df[c].dropna().shape[0] >= 30]
    factor_df = factor_df[valid_factor_cols].dropna(how="all")
    return asset_returns.loc[factor_df.index], factor_df


def _fetch_one_live_quote(sym: str) -> tuple[str, float | None]:
    try:
        price = yf.Ticker(sym).fast_info.get("lastPrice")
        return sym, (float(price) if price is not None else None)
    except Exception:
        return sym, None


def fetch_live_quotes(tickers: Iterable[str]) -> dict[str, float]:
    """Fetch fresh live/latest quotes in parallel without caching."""
    syms = list(dict.fromkeys(tickers))
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(syms)))) as pool:
        results = list(pool.map(_fetch_one_live_quote, syms))
    return {sym: px for sym, px in results if px is not None}
