"""Evaluate the label-study's best rules through the REAL engine.

Each candidate is run on:
  7d   = 2026-11-02 .. 2026-11-10  (the tuning window)
  14d  = 2026-11-11 .. 2026-11-30  (held out)
  all  = the whole month

Usage: python research/eval_rules_engine.py
"""

from __future__ import annotations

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
WINDOWS = {
    "7d": (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 10, 23, 59)),
    "14d": (datetime(2026, 11, 11, 0, 0), datetime(2026, 11, 30, 23, 59)),
    "all": (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 30, 23, 59)),
}

FIXED = {
    "adaptive_rr": False, "risk_reward": 2.0, "use_m15_confirm": True,
    "fixed_lot": 0.01, "max_trades_per_day": 15,
}

CANDIDATES = {
    # label-study rules (thresholds converted from fractions to price units)
    "R1 robust-greedy": dict(hf_min_dist_ema9=1.616, hf_max_dist_ema50=3.847,
                              hf_max_close_pos=0.6487),
    "R2 ret12+atr+sep": dict(hf_min_ret12=1.2, hf_max_atr=4.327,
                              min_separation=0.4046),
    "R3 body+ret3": dict(hf_min_body_ratio=0.7927, hf_min_ret3=0.3),
    "R4 body+ret12": dict(hf_min_body_ratio=0.7927, hf_min_ret12=0.3),
    "R5 body only": dict(hf_min_body_ratio=0.7927),
    "R6 body .88": dict(hf_min_body_ratio=0.88),
    "R7 body .88 + ret3": dict(hf_min_body_ratio=0.88, hf_min_ret3=0.3),
    "R8 body .88 + maxcp .65": dict(hf_min_body_ratio=0.88, hf_max_close_pos=0.6487),
    "R9 R1 + atr stop": dict(hf_min_dist_ema9=1.616, hf_max_dist_ema50=3.847,
                             hf_max_close_pos=0.6487, hf_use_atr_stop=True,
                             atr_stop_mult=1.5),
    "R10 R1 + body .79": dict(hf_min_dist_ema9=1.616, hf_max_dist_ema50=3.847,
                              hf_max_close_pos=0.6487, hf_min_body_ratio=0.7927),
    "R11 R1 + min50 4": dict(hf_min_dist_ema9=1.616, hf_max_dist_ema50=3.847,
                             hf_max_close_pos=0.6487, hf_min_dist_ema50=4.0),
    "R12 R1 + session 9-21": dict(hf_min_dist_ema9=1.616, hf_max_dist_ema50=3.847,
                                  hf_max_close_pos=0.6487, hf_session_start=9,
                                  hf_session_end=21),
    "R13 R1 + min50 4 + body .79": dict(hf_min_dist_ema9=1.616, hf_max_dist_ema50=3.847,
                                         hf_max_close_pos=0.6487, hf_min_dist_ema50=4.0,
                                         hf_min_body_ratio=0.7927),
    "R14 atr-stop only": dict(hf_use_atr_stop=True, atr_stop_mult=1.5),
    "R15 R1 + momentum": dict(hf_min_dist_ema9=1.616, hf_max_dist_ema50=3.847,
                              hf_max_close_pos=0.6487, hf_min_ret3=0.3,
                              hf_min_ret12=1.2),
    "baseline (no filters)": dict(),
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
        "trades": res.total_trades,
        "days": n_days,
        "avg": res.total_trades / n_days if n_days else 0.0,
        "win": res.win_rate,
        "pf": res.profit_factor,
        "ret": res.total_return_pct,
        "dd": res.max_drawdown_pct,
    }


print(f"{'candidate':>26} | {'7d win':>7} {'t/d':>5} {'ret':>7} | "
      f"{'14d win':>8} {'t/d':>5} {'ret':>7} | {'ALL win':>8} {'t/d':>5} {'ret':>7} {'PF':>5}")
print("-" * 125)
for name, ov in CANDIDATES.items():
    r7 = run(ov, WINDOWS["7d"])
    r14 = run(ov, WINDOWS["14d"])
    ra = run(ov, WINDOWS["all"])
    print(f"{name:>26} | {r7['win']:>6.1f}% {r7['avg']:>5.1f} {r7['ret']:>6.2f}% | "
          f"{r14['win']:>7.1f}% {r14['avg']:>5.1f} {r14['ret']:>6.2f}% | "
          f"{ra['win']:>7.1f}% {ra['avg']:>5.1f} {ra['ret']:>6.2f}% {ra['pf']:>5.2f}",
          flush=True)
