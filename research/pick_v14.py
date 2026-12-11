"""Pick the final v1.4 profile: combinations of the best R1 variants.

Scores each combination on the 7-day tuning window, the 14 held-out days and
the full month (all at a fixed 1:2 R:R), then checks the finalists against
the $0.30 and $0.20 spread datasets.

Usage: python research/pick_v14.py
"""

from __future__ import annotations

import json
import logging
import shutil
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
    "C1 R1": variant(),
    "C2 R1 maxcp.7": variant(hf_max_close_pos=0.7),
    "C3 R1 maxcp.8": variant(hf_max_close_pos=0.8),
    "C4 R1 maxcp1.0": variant(hf_max_close_pos=1.0),
    "C5 R1 d50min2": variant(hf_min_dist_ema50=2.0),
    "C6 R1 maxcp.7 d50min2": variant(hf_max_close_pos=0.7, hf_min_dist_ema50=2.0),
    "C7 R1 maxcp.7 sep.5": variant(hf_max_close_pos=0.7, m15_min_trend_sep=0.5),
    "C8 R1 maxcp.7 sep1": variant(hf_max_close_pos=0.7, m15_min_trend_sep=1.0),
    "C9 R1 maxcp.7 momentum": variant(hf_max_close_pos=0.7, hf_entry_style="momentum"),
    "C10 R1 maxcp.8 sep.5": variant(hf_max_close_pos=0.8, m15_min_trend_sep=0.5),
    "C11 R1 maxcp.7 atrstop": variant(hf_max_close_pos=0.7, hf_use_atr_stop=True,
                                      atr_stop_mult=1.5),
    "C12 R1 maxcp.7 sep.5 d50min2": variant(hf_max_close_pos=0.7, m15_min_trend_sep=0.5,
                                             hf_min_dist_ema50=2.0),
    "C13 R1 maxcp.7 sl4": variant(hf_max_close_pos=0.7, max_sl_distance=4.0),
    "C14 R1 maxcp.7 chop70": variant(hf_max_close_pos=0.7, chop_max_for_entry=70.0),
    "C15 R1 maxcp.7 lookback2": variant(hf_max_close_pos=0.7, pullback_lookback=2),
    "C16 R1 maxcp.7 breakout": variant(hf_max_close_pos=0.7,
                                       hf_entry_style="m15_breakout"),
    "C17 R1 maxcp.7 pullback": variant(hf_max_close_pos=0.7, hf_entry_style="pullback"),
    "C18 R1 maxcp.7 sep.5 atrstop": variant(hf_max_close_pos=0.7, m15_min_trend_sep=0.5,
                                             hf_use_atr_stop=True, atr_stop_mult=1.5),
}


def run(overrides: dict, window, settings_path=SETTINGS):
    cfg = dict(BASE)
    cfg.update(FIXED)
    cfg.update(overrides)
    res = run_backtest(config={"strategy": cfg}, speed="max", config_path=settings_path,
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
print(f"{'config':>30} | {'7d win':>7} {'n':>3} | {'14d win':>8} {'n':>3} | "
      f"{'ALL win':>8} {'n':>3} {'t/d':>5} {'ret':>7} {'PF':>5} {'DD':>6}")
print("-" * 115)
for name, ov in CONFIGS.items():
    r7 = run(ov, W7)
    r14 = run(ov, W14)
    ra = run(ov, WALL)
    rows.append({"name": name, "ov": ov, "7": r7, "14": r14, "all": ra})
    print(f"{name:>30} | {r7['win']:>6.1f}% {r7['trades']:>3} | "
          f"{r14['win']:>7.1f}% {r14['trades']:>3} | "
          f"{ra['win']:>7.1f}% {ra['trades']:>3} {ra['avg']:>5.1f} "
          f"{ra['ret']:>6.2f}% {ra['pf']:>5.2f} {ra['dd']:>5.2f}%", flush=True)

(ROOT / "research" / "v14_candidates.json").write_text(json.dumps(rows, indent=2))

# ---- finalists: must clear 50% on BOTH halves, then check spreads ----
finals = [r for r in rows
          if r["7"]["win"] >= 50 and r["14"]["win"] >= 50 and r["all"]["trades"] >= 20]
finals.sort(key=lambda r: (-r["all"]["win"], -r["all"]["trades"]))
print(f"\n=== finalists ({len(finals)}) -> spread sensitivity ===")
print(f"{'config':>30} | {'raw $0.51':>18} | {'$0.30':>18} | {'$0.20':>18}")
print("-" * 100)
for r in finals:
    cells = []
    for tag, cfgdir in (("raw", None), ("s30", "GOLD_LAB/config/spread30/settings.yaml"),
                        ("s20", "GOLD_LAB/config/spread20/settings.yaml")):
        if cfgdir:
            shutil.copy("GOLD_LAB/config/risk.yaml", Path(cfgdir).parent / "risk.yaml")
            m = run(r["ov"], WALL, cfgdir)
        else:
            m = run(r["ov"], WALL)
        cells.append(f"{m['win']:>5.1f}% {m['trades']:>3} {m['ret']:>6.2f}%")
    print(f"{r['name']:>30} | {cells[0]:>18} | {cells[1]:>18} | {cells[2]:>18}",
          flush=True)

print("\nsaved -> research/v14_candidates.json")
