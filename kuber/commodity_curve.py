"""Physical commodity tightness check via futures curve (Backwardation vs Contango)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
import yfinance as yf


@dataclass
class OilCurveSignal:
    spot_price: float
    deferred_price: float
    deferred_symbol: str
    spread_pct: float  # (spot - deferred) / deferred * 100; > 0 = backwardation (tight)
    regime: str        # "Backwardation (Tight Physical Supply)" | "Contango (Ample Supply)" | "Flat"
    persistence_multiplier: float


def _next_year_contract_symbol(months_ahead: int = 6) -> str:
    """Build a Yahoo Finance WTI futures symbol ~months_ahead out (e.g. CLM27.NYM)."""
    month_codes = {
        1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M",
        7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z",
    }
    now = datetime.now()
    total_m = (now.month - 1) + months_ahead
    year = now.year + (total_m // 12)
    month = (total_m % 12) + 1
    return f"CL{month_codes[month]}{str(year)[-2:]}.NYM"


def fetch_oil_curve_signal() -> OilCurveSignal | None:
    """Check front-month WTI (CL=F) vs ~6-month deferred WTI futures for physical tightness."""
    yf_logger = logging.getLogger("yfinance")
    prev_level = yf_logger.level
    yf_logger.setLevel(logging.CRITICAL)

    try:
        front_hist = yf.Ticker("CL=F").history(period="5d")
        if front_hist is None or front_hist.empty:
            return None
        spot = float(front_hist["Close"].dropna().iloc[-1])

        for months in (6, 9, 12, 3):
            sym = _next_year_contract_symbol(months)
            def_hist = yf.Ticker(sym).history(period="5d")
            if def_hist is not None and not def_hist.empty:
                deferred = float(def_hist["Close"].dropna().iloc[-1])
                if deferred > 0:
                    spread_pct = (spot / deferred - 1.0) * 100.0
                    if spread_pct >= 1.5:
                        regime = "Backwardation (Tight Physical Supply)"
                        mult = 1.25
                    elif spread_pct <= -1.5:
                        regime = "Contango (Ample Supply / Panic Likely Temporary)"
                        mult = 0.85
                    else:
                        regime = "Flat Curve (Balanced Physical Supply)"
                        mult = 1.0
                    return OilCurveSignal(
                        spot_price=spot,
                        deferred_price=deferred,
                        deferred_symbol=sym,
                        spread_pct=spread_pct,
                        regime=regime,
                        persistence_multiplier=mult,
                    )
        return None
    except Exception:
        return None
    finally:
        yf_logger.setLevel(prev_level)
