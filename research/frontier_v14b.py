"""Targeted frontier: loosen the R1 rule one filter at a time.

Scores every config on the 7-day tuning window, the 14 held-out days and the
full month, all at a FIXED 1:2 R:R, so the frequency / win-rate / profit
trade-off is explicit.

Usage: python research/frontier_v14b.py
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
W7 = (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 10, 23, 59))
W14 = (datetime(2026, 11, 11, 0, 0), datetime(2026, 11, 30, 23, 59))
WALL = (datetime(2026, 11, 2, 0, 0), datetime(2026, 11, 30, 23, 59))

FIXED = {
    "adaptive_rr": False, "risk_reward": 2.0, "use_m15_confirm": True,
    "fixed_lot": 0.01, "max_trades_per_day": 15,
}

R1 = dict(hf_min_dist_ema9=1.616, hf_max_dist_ema50=3.847, hf_max_close_pos=0.6487)


def variant(**kw):
    v = dict(R1)
    v.update(kw)
    return v


CONFIGS = {
    "R1 (strict)": variant(),
    "R1 d9=1.0": variant(hf_min_dist_ema9=1.0),
    "R1 d9=0.6": variant(hf_min_dist_ema9=0.6),
    "R1 d9=0.3": variant(hf_min_dist_ema9=0.3),
    "R1 d9=0.0": variant(hf_min_dist_ema9=0.0),
    "R1 d50max=6": variant(hf_max_dist_ema50=6.0),
    "R1 d50max=12": variant(hf_max_dist_ema50=12.0),
    "R1 d50max=inf": variant(hf_max_dist_ema50=1e9),
    "R1 maxcp=0.7": variant(hf_max_close_pos=0.7),
    "R1 maxcp=0.8": variant(hf_max_close_pos=0.8),
    "R1 maxcp=1.0": variant(hf_max_close_pos=1.0),
    "R1 d50min=2": variant(hf_min_dist_ema50=2.0),
    "R1 d50min=4": variant(hf_min_dist_ema50=4.0),
    "R1 d50min=6": variant(hf_min_dist_ema50=6.0),
    "R1 +atrstop1.5": variant(hf_use_atr_stop=True, atr_stop_mult=1.5),
    "R1 +sl3": variant(max_sl_distance=3.0),
    "R1 +sl4": variant(max_sl_distance=4.0),
    "R1 +sl6": variant(max_sl_distance=6.0),
    "R1 +m15sep0.5": variant(m15_min_trend_sep=0.5),
    "R1 +m15sep1.0": variant(m15_min_trend_sep=1.0),
    "R1 +momentum": variant(hf_min_ret3=0.3, hf_min_ret12=1.2),
    "R1 +body0.5": variant(hf_min_body_ratio=0.5),
    "R1 +body0.7": variant(hf_min_body_ratio=0.7),
    "R1 +session9-21": variant(hf_session_start=9, hf_session_end=21),
    "R1 +session12-21": variant(hf_session_start=12, hf_session_end=21),
    "R1 +style breakout": variant(hf_entry_style="m15_breakout"),
    "R1 +style momentum": variant(hf_entry_style="momentum"),
    "R1 +style pullback": variant(hf_entry_style="pullback"),
    "R1 +lookback2": variant(pullback_lookback=2),
    "R1 +lookback5": variant(pullback_lookback=5),
    "R1 +htf50": variant(use_htf_filter=True),
    "R1 +chop70": variant(chop_max_for_entry=70.0),
    "R1 +chop50": variant(chop_max_for_entry=50.0),
    "R1 +gap1": variant(min_candles_between_trades=1),
    "R1 +gap2": variant(min_candles_between_trades=2),
    # independent robust family
    "F1 d9.6 d50min4": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0),
    "F2 d9.6 d50min4 maxcp.7": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                    hf_max_close_pos=0.7),
    "F3 d9.6 d50min6": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=6.0),
    "F4 d9.3 d50min4": dict(hf_min_dist_ema9=0.3, hf_min_dist_ema50=4.0),
    "F5 d9.3 d50min4 maxcp.7": dict(hf_min_dist_ema9=0.3, hf_min_dist_ema50=4.0,
                                    hf_max_close_pos=0.7),
    "F6 d9.6 d50min4 +atrstop1.5": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                         hf_use_atr_stop=True, atr_stop_mult=1.5),
    "F7 d9.6 d50min4 +sl4": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                 max_sl_distance=4.0),
    "F8 d9.6 d50min4 +sl6": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                 max_sl_distance=6.0),
    "F9 d9.6 d50min4 +m15sep1": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                     m15_min_trend_sep=1.0),
    "F10 d9.6 d50min4 +session12-21": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                            hf_session_start=12, hf_session_end=21),
    "F11 d9.6 d50min4 +body0.5": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                      hf_min_body_ratio=0.5),
    "F12 d9.6 d50min4 +ret3.3": dict(hf_min_dist_ema9=0.6, hf_min_dist_ema50=4.0,
                                      hf_min_ret3=0.3),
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
        "trades": res.total_trades, "days": n_days,
        "avg": res.total_trades / n_days if n_days else 0.0,
        "win": res.win_rate, "pf": res.profit_factor,
        "ret": res.total_return_pct, "dd": res.max_drawdown_pct,
    }


rows = []
print(f"{'config':>30} | {'7d win':>7} {'t/d':>5} {'ret':>7} | "
      f"{'14d win':>8} {'t/d':>5} {'ret':>7} | {'ALL win':>8} {'t/d':>5} {'ret':>7} {'PF':>5}")
print("-" * 118)
for name, ov in CONFIGS.items():
    r7 = run(ov, W7)
    r14 = run(ov, W14)
    ra = run(ov, WALL)
    rows.append({"name": name, "ov": ov, "7": r7, "14": r14, "all": ra})
    print(f"{name:>30} | {r7['win']:>6.1f}% {r7['avg']:>5.1f} {r7['ret']:>6.2f}% | "
          f"{r14['win']:>7.1f}% {r14['avg']:>5.1f} {r14['ret']:>6.2f}% | "
          f"{ra['win']:>7.1f}% {ra['avg']:>5.1f} {ra['ret']:>6.2f}% {ra['pf']:>5.2f}",
          flush=True)

(ROOT / "research" / "frontier_v14b.json").write_text(json.dumps(rows, indent=2))
print("\nsaved -> research/frontier_v14b.json")
