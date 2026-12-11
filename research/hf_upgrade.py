"""Can the new trigger filters also lift the 10-15 trades/day profile?

Keeps the shipped v1.3 configuration (adaptive 1:2 -> 1:3 R:R) and adds the
v1.4 trigger filters, scored on the 7-day tuning window and the full month.

Usage: python research/hf_upgrade.py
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
WALL = (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 30, 23, 59))

VARIANTS = {
    "v1.3 shipped": {},
    "v1.3 + d9.6 d50min4": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0),
    "v1.3 + d9.6 d50min4 sl6": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                     max_sl_distance=6.0),
    "v1.3 + d9.6 d50min4 sl4": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                     max_sl_distance=4.0),
    "v1.3 + d9.3 d50min2": dict(hf_min_dist_ema9=0.3, hf_min_dist_ema50=2.0),
    "v1.3 + d9.6 d50min4 atrstop1.5": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                           hf_use_atr_stop=True, atr_stop_mult=1.5),
    "v1.3 + d9.6 d50min4 maxcp.7": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                        hf_max_close_pos=0.7),
    "v1.3 + d9.6 d50min4 +ret3.3": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                        hf_min_ret3=0.3),
    "v1.3 + maxcp.7": dict(hf_max_close_pos=0.7),
    "v1.3 + maxcp.6": dict(hf_max_close_pos=0.6),
    "v1.3 + min50 4 only": dict(hf_min_dist_ema50=4.0),
    "v1.3 + min50 6 only": dict(hf_min_dist_ema50=6.0),
    "v1.3 + min50 8 only": dict(hf_min_dist_ema50=8.0),
    "v1.3 + d9.6 only": dict(hf_min_dist_ema9=0.6),
    "v1.3 + d9.6 min50 4 maxcp.8": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                         hf_max_close_pos=0.8),
}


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


print(f"{'variant':>34} | {'7d win':>7} {'t/d':>5} | {'ALL win':>8} {'t/d':>5} "
      f"{'ret':>8} {'PF':>5} {'DD':>6}")
print("-" * 100)
for name, ov in VARIANTS.items():
    r7 = run(ov, W7)
    ra = run(ov, WALL)
    print(f"{name:>34} | {r7['win']:>6.1f}% {r7['avg']:>5.1f} | "
          f"{ra['win']:>7.1f}% {ra['avg']:>5.1f} {ra['ret']:>7.2f}% "
          f"{ra['pf']:>5.2f} {ra['dd']:>5.2f}%", flush=True)
