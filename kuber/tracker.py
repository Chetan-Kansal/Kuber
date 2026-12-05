"""Live prediction logger and out-of-sample verification tracker."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import pandas as pd
from tabulate import tabulate
import yfinance as yf

LOG_PATH = Path(__file__).resolve().parent / "cache" / "predictions.jsonl"


def _fmt_px(ticker: str, value: float) -> str:
    if ticker.endswith((".NS", ".BO")):
        return f"₹{value:,.2f}"
    if ticker.startswith("^"):
        return f"{value:,.2f}"
    return f"${value:,.2f}"


def log_prediction(
    event_text: str,
    scenario_name: str,
    horizon_days: int,
    base_date: str,
    mapper_label: str,
    items: list[dict],
) -> None:
    """Append a forecast record to kuber/cache/predictions.jsonl."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "base_date": base_date,
        "horizon_days": horizon_days,
        "event": event_text,
        "scenario": scenario_name,
        "mapper": mapper_label,
        "items": items,
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def verify_predictions() -> None:
    """Compare all logged predictions against actual realized market closes."""
    if not LOG_PATH.exists():
        print("No predictions logged yet. Run ./ask \"your event\" first.")
        return

    records = [
        json.loads(line)
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        print("No predictions logged yet.")
        return

    all_tickers = sorted({item["ticker"] for rec in records for item in rec["items"]})
    min_date = min(rec["base_date"] for rec in records)

    print(f"Checking {len(records)} logged prediction(s) against real market closes since {min_date}...")
    raw = yf.download(all_tickers, start=min_date, auto_adjust=True, progress=False, threads=True)
    if raw.empty:
        print("Could not fetch market prices for verification.")
        return

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].rename(columns={"Close": all_tickers[0]})
    prices = prices.ffill()

    dir_hits: list[int] = []
    range_hits: list[int] = []
    abs_errors: list[float] = []

    for rec in records:
        base_dt = pd.Timestamp(rec["base_date"])
        horizon = int(rec["horizon_days"])
        print("\n" + "=" * 78)
        print(f"PREDICTION ({rec['logged_at']}): {rec['scenario']}  [{horizon}D]")
        print(f"Query: {rec['event']}  |  Base Date: {rec['base_date']}")
        print("=" * 78)

        rows = []
        for item in rec["items"]:
            t = item["ticker"]
            base_px = float(item["base_px"])
            target_px = float(item["target_px"])
            exp_pct = float(item["expected_pct"])
            p05 = float(item["p05_pct"])
            p95 = float(item["p95_pct"])

            if t not in prices.columns:
                rows.append([t, _fmt_px(t, base_px), _fmt_px(t, target_px), "N/A", "Pending", "N/A", "No Data"])
                continue

            s = prices[t].dropna()
            after = s[s.index > base_dt]
            if len(after) < horizon:
                rows.append([
                    t,
                    _fmt_px(t, base_px),
                    _fmt_px(t, target_px),
                    "Pending",
                    f"{exp_pct:+.1f}% vs --",
                    "Pending",
                    f"Needs {horizon - len(after)} more trading day(s)",
                ])
                continue

            actual_px = float(after.iloc[horizon - 1])
            actual_pct = (actual_px / base_px - 1.0) * 100.0
            err_pct = abs(exp_pct - actual_pct)
            in_range = p05 <= actual_pct <= p95
            same_dir = (exp_pct >= 0) == (actual_pct >= 0)

            dir_hits.append(int(same_dir))
            range_hits.append(int(in_range))
            abs_errors.append(err_pct)

            status = f"{'Dir OK' if same_dir else 'Dir Miss'} | {'In 90%' if in_range else 'Out'}"
            rows.append([
                t,
                _fmt_px(t, base_px),
                _fmt_px(t, target_px),
                _fmt_px(t, actual_px),
                f"{exp_pct:+.1f}% vs {actual_pct:+.1f}%",
                f"{err_pct:.2f}%",
                status,
            ])

        print(tabulate(
            rows,
            headers=["Ticker", "Base Px", "Predicted", "Actual", "Exp vs Act", "Error", "Result"],
            tablefmt="github",
        ))

    if dir_hits:
        print("\nLive Accuracy Scorecard:")
        print(
            f"  Verified Picks: {len(dir_hits)} | "
            f"Direction Accuracy: {sum(dir_hits)/len(dir_hits)*100:.1f}% | "
            f"Inside 90% Range: {sum(range_hits)/len(range_hits)*100:.1f}% | "
            f"Avg Error: {sum(abs_errors)/len(abs_errors):.2f}%"
        )
    else:
        print("\nAll logged predictions are still pending future market closes.")
