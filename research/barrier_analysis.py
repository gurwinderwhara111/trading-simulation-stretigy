"""Barrier analysis on the first 7 trading days.

For each entry family / direction it reports:
  P(+kR before -S)   for k = 1, 1.5, 2, 3 and S = 2, 3, 4
  drift              mean forward return over the horizon, in R units
  expectancy of a "take profit at kR, stop at S" plan

The point is to find out whether ANY plan on this data can reach a >=50%
hit rate at 1:2 and still have positive expectancy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from core.market_data import MarketDataEngine  # noqa: E402

WIN_START = pd.Timestamp("2026-11-02", tz="UTC")
WIN_END = pd.Timestamp("2026-11-10 23:59", tz="UTC")
HORIZON = 48

md = MarketDataEngine("GOLD_LAB/config/settings.yaml")
full = md.load_data()
bid_h = full["bid_high"].to_numpy()
bid_l = full["bid_low"].to_numpy()
ask_h = full["ask_high"].to_numpy()
ask_l = full["ask_low"].to_numpy()
bid_o = full["bid_open"].to_numpy()
ask_o = full["ask_open"].to_numpy()
bid_c = full["bid_close"].to_numpy()
ask_c = full["ask_close"].to_numpy()
n = len(full)

# rebuild the candidate families exactly as entry_lab.py does
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("entry_lab", ROOT / "research" / "entry_lab.py")
# entry_lab runs on import; instead re-derive candidates from the saved lab
lab = pd.read_parquet(ROOT / "research" / "entry_lab.parquet")
cand = lab[(lab["stop"] == 2.0)].drop_duplicates(subset=["family", "i", "side"])
print(f"candidate rows: {len(cand)}")


def barrier(side: str, i: int, stop_s: float, target_r: float, horizon: int = HORIZON):
    entry_i = i + 1
    entry = ask_o[entry_i] if side == "long" else bid_o[entry_i]
    stop = entry - stop_s if side == "long" else entry + stop_s
    target = entry + stop_s * target_r if side == "long" else entry - stop_s * target_r
    end = min(n, entry_i + horizon)
    if side == "long":
        lows = bid_l[entry_i:end]
        highs = bid_h[entry_i:end]
    else:
        lows = ask_l[entry_i:end]
        highs = ask_h[entry_i:end]
    stop_hit = lows <= stop if side == "long" else highs >= stop
    tgt_hit = highs >= target if side == "long" else lows <= target
    s_idx = np.argmax(stop_hit) if stop_hit.any() else None
    t_idx = np.argmax(tgt_hit) if tgt_hit.any() else None
    if s_idx is not None and (t_idx is None or s_idx <= t_idx):
        return "loss", -1.0
    if t_idx is not None:
        return "win", target_r
    last = end - 1
    exit_px = bid_c[last] if side == "long" else ask_c[last]
    r = (exit_px - entry) / stop_s if side == "long" else (entry - exit_px) / stop_s
    return "timeout", r


STOPS = [2.0, 3.0, 4.0]
TARGETS = [1.0, 1.5, 2.0, 3.0]

for fam in sorted(cand["family"].unique()):
    print(f"\n########## {fam} ##########")
    for side in ("long", "short"):
        sub = cand[(cand["family"] == fam) & (cand["side"] == side)]
        if len(sub) == 0:
            continue
        print(f"  --- {side} (n={len(sub)}) ---")
        for st in STOPS:
            line = f"    stop={st:.0f}: "
            for tr in TARGETS:
                outs = [barrier(side, int(i), st, tr) for i in sub["i"]]
                resv = [o for o in outs if o[0] in ("win", "loss")]
                hit = sum(1 for o in resv if o[0] == "win") / len(resv) if resv else 0
                er = np.mean([o[1] for o in outs])
                line += f"  P(+{tr}R)={hit:5.1%} E[R]={er:+.2f}"
            print(line)
