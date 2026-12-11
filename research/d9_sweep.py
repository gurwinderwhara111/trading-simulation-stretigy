"""Sweep the single EMA9-extension filter on the shipped v1.3 profile.

Checks the 7-day tuning window, the 14 held-out days and the full month for
each threshold, so an improvement that only exists in one half is visible.

Usage: python research/d9_sweep.py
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
BASE = get_strategy_config("ema9_20_chop", load_settings(SETTINGS))
W7 = (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 10, 23, 59))
W14 = (datetime(2026, 11, 11, 0, 0), datetime(2026, 11, 30, 23, 59))
WALL = (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 30, 23, 59))


def run(overrides, window):
    cfg = dict(BASE)
    cfg.update(overrides)
    res = run_backtest(config={"strategy": cfg}, speed="max", config_path=SETTINGS,
                       start_date=window[0], end_date=window[1])
    days = Counter(t.entry_time.date().isoformat() for t in res.trades)
    n_days = len(days)
    return {"trades": res.total_trades, "days": n_days,
            "avg": res.total_trades / n_days if n_days else 0.0,
            "win": res.win_rate, "pf": res.profit_factor,
            "ret": res.total_return_pct, "dd": res.max_drawdown_pct}


VARIANTS = {
    "d9 = 0.0 (shipped)": {},
    "d9 = 0.3": dict(hf_min_dist_ema9=0.3),
    "d9 = 0.5": dict(hf_min_dist_ema9=0.5),
    "d9 = 0.6": dict(hf_min_dist_ema9=0.6),
    "d9 = 0.8": dict(hf_min_dist_ema9=0.8),
    "d9 = 1.0": dict(hf_min_dist_ema9=1.0),
    "d9 = 1.3": dict(hf_min_dist_ema9=1.3),
    "d9 = 1.616": dict(hf_min_dist_ema9=1.616),
    "d9 = 0.6 + maxcp.8": dict(hf_min_dist_ema9=0.6, hf_max_close_pos=0.8),
    "d9 = 0.6 + maxcp.7": dict(hf_min_dist_ema9=0.6, hf_max_close_pos=0.7),
    "d9 = 0.6 + sl6": dict(hf_min_dist_ema9=0.6, max_sl_distance=6.0),
    "d9 = 0.6 + sl4": dict(hf_min_dist_ema9=0.6, max_sl_distance=4.0),
}

print(f"{'variant':>24} | {'7d win':>7} {'t/d':>5} {'ret':>7} | "
      f"{'14d win':>8} {'t/d':>5} {'ret':>7} | {'ALL win':>8} {'t/d':>5} "
      f"{'ret':>8} {'PF':>5} {'DD':>6}")
print("-" * 115)
for name, ov in VARIANTS.items():
    r7 = run(ov, W7)
    r14 = run(ov, W14)
    ra = run(ov, WALL)
    print(f"{name:>24} | {r7['win']:>6.1f}% {r7['avg']:>5.1f} {r7['ret']:>6.2f}% | "
          f"{r14['win']:>7.1f}% {r14['avg']:>5.1f} {r14['ret']:>6.2f}% | "
          f"{ra['win']:>7.1f}% {ra['avg']:>5.1f} {ra['ret']:>7.2f}% "
          f"{ra['pf']:>5.2f} {ra['dd']:>5.2f}%", flush=True)
