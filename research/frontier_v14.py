"""Frontier sweep around the R1 filter family.

R1 (from research/robust_greedy.py) gives a 75% win rate on the first 7 days
and 50% out-of-sample, but only ~1.3 trades/day. This sweep loosens each
filter to find how much frequency can be bought before the win rate drops
below 50% on the tuning window.

Every config is scored on the 7-day tuning window AND on the full month, so
the in-sample/out-of-sample gap stays visible.

Usage: python research/frontier_v14.py
"""

from __future__ import annotations

import itertools
import json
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

FIXED = {
    "adaptive_rr": False, "risk_reward": 2.0, "use_m15_confirm": True,
    "fixed_lot": 0.01, "max_trades_per_day": 15,
}

GRID = {
    "hf_min_dist_ema9": [0.0, 0.3, 0.6, 1.0, 1.616],
    "hf_max_dist_ema50": [1e9, 3.0, 3.847, 6.0, 12.0],
    "hf_max_close_pos": [1.0, 0.8, 0.7, 0.6487, 0.55],
    "hf_min_body_ratio": [0.0, 0.5, 0.7],
    "hf_min_dist_ema50": [0.0, 2.0, 4.0],
}


def run(overrides: dict, window):
    cfg = dict(BASE)
    cfg.update(FIXED)
    cfg.update(overrides)
    res = run_backtest(config={"strategy": cfg}, speed="max", config_path=SETTINGS,
                       start_date=window[0], end_date=window[1])
    days = Counter(t.entry_time.date().isoformat() for t in res.trades)
    n_days = len(days)
    return {
        "trades": res.total_trades, "days": n_days,
        "avg": res.total_trades / n_days if n_days else 0.0,
        "win": res.win_rate, "pf": res.profit_factor,
        "ret": res.total_return_pct, "dd": res.max_drawdown_pct,
    }


keys = list(GRID)
rows = []
for combo in itertools.product(*(GRID[k] for k in keys)):
    ov = dict(zip(keys, combo))
    r7 = run(ov, W7)
    if r7["trades"] < 30:
        continue
    r14 = run(ov, W14)
    ra = run(ov, WALL)
    rows.append({"ov": ov, "7": r7, "14": r14, "all": ra})
    print(f"d9={ov['hf_min_dist_ema9']:<5} d50max={ov['hf_max_dist_ema50']:<6} "
          f"maxcp={ov['hf_max_close_pos']:<6} body={ov['hf_min_body_ratio']:<4} "
          f"d50min={ov['hf_min_dist_ema50']:<4} | 7d win {r7['win']:>5.1f}% "
          f"{r7['avg']:>4.1f}/d | 14d win {r14['win']:>5.1f}% {r14['avg']:>4.1f}/d | "
          f"ALL {ra['win']:>5.1f}% {ra['avg']:>4.1f}/d ret {ra['ret']:>6.2f}% "
          f"PF {ra['pf']:>4.2f}", flush=True)

rows.sort(key=lambda r: (-r["7"]["win"], -r["7"]["avg"]))
(ROOT / "research" / "frontier_v14.json").write_text(json.dumps(rows, indent=2))

print("\n=== configs with >=50% win rate on the 7-day window ===")
for r in rows:
    if r["7"]["win"] >= 50:
        print(f"  7d win {r['7']['win']:>5.1f}% {r['7']['avg']:>4.1f}/d ret {r['7']['ret']:>6.2f}% | "
              f"14d win {r['14']['win']:>5.1f}% {r['14']['avg']:>4.1f}/d | "
              f"ALL win {r['all']['win']:>5.1f}% {r['all']['avg']:>4.1f}/d "
              f"ret {r['all']['ret']:>6.2f}% PF {r['all']['pf']:>4.2f}  {r['ov']}")
print(f"\ntotal evaluated: {len(rows)}; saved -> research/frontier_v14.json")
