"""Final verification of the shipped profiles.

Splits the month into the tuning window (trading days 1-7) and the held-out
days (8-21) and prints the full picture for both shipped profiles.

Usage: python research/verify_final.py
"""

from __future__ import annotations

import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from config.settings import load_settings  # noqa: E402
from core.debug_logger import configure_logging  # noqa: E402
from backtest.backtest_runner import run_backtest  # noqa: E402
from main import get_strategy_config  # noqa: E402

configure_logging(debug=False)
logging.getLogger("goldlab").setLevel(logging.ERROR)

SETTINGS = "GOLD_LAB/config/settings.yaml"
WINDOWS = {
    "7d  (days 1-7, tuned on)": (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 10, 23, 59)),
    "14d (days 8-21, held out)": (datetime(2026, 11, 11, 0, 0), datetime(2026, 11, 30, 23, 59)),
    "ALL (21 trading days)": (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 30, 23, 59)),
}


def run(profile, window):
    cfg = get_strategy_config(profile, load_settings(SETTINGS))
    res = run_backtest(config={"strategy": cfg}, speed="max", config_path=SETTINGS,
                       start_date=window[0], end_date=window[1])
    days = Counter(t.entry_time.date().isoformat() for t in res.trades)
    n_days = len(days)
    return res, days, n_days


for profile in ("ema9_20_chop", "ema9_20_chop_v14"):
    print(f"\n{'='*100}\n{profile}\n{'='*100}")
    for label, window in WINDOWS.items():
        res, days, n_days = run(profile, window)
        print(f"  {label:>26}: trades={res.total_trades:>4} days={n_days:>3} "
              f"avg/day={res.total_trades/max(1,n_days):>5.2f} "
              f"max/day={max(days.values()) if days else 0:>2} | "
              f"win={res.win_rate:>5.1f}% PF={res.profit_factor:>4.2f} "
              f"ret={res.total_return_pct:>+7.2f}% DD={res.max_drawdown_pct:>5.2f}% "
              f"Sharpe={res.sharpe_ratio:>5.2f}")

    res, days, _ = run(profile, WINDOWS["ALL (21 trading days)"])
    print(f"  per-day:")
    for t in res.trades:
        entry = t.entry_time.strftime("%Y-%m-%d %H:%M")
        print(f"    {entry}  {t.side:>5}  net={t.net_pnl:>+7.2f}  "
              f"{t.exit_reason:<8} {t.metadata.get('scenario','')}")
    print(f"  exits: {dict(Counter(t.exit_reason for t in res.trades))}")
