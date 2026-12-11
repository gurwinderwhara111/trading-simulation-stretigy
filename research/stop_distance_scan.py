"""How does the 1:2 R:R hit rate respond to stop distance?

Recomputes labels for several stop distances on the 7-day window and reports
hit rate + sample size for the base population and for the best subsets found
by feature_scan.py.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from core.market_data import MarketDataEngine  # noqa: E402

START = datetime(2026, 11, 2, 0, 0)
END = datetime(2026, 11, 10, 23, 59)
HORIZON = 48

md = MarketDataEngine("GOLD_LAB/config/settings.yaml")
df = md.load_data()
df = df[(df.index >= pd.Timestamp(START, tz="UTC")) &
        (df.index <= pd.Timestamp(END, tz="UTC"))].copy()
n = len(df)

cand = pd.read_parquet(ROOT / "research" / "study_candidates.parquet")


def label(side: str, i: int, stop_s: float, target_r: float = 2.0, horizon: int = HORIZON):
    entry_i = i + 1
    if entry_i >= n:
        return "none"
    entry = df["ask_open"].iloc[entry_i] if side == "long" else df["bid_open"].iloc[entry_i]
    stop = entry - stop_s if side == "long" else entry + stop_s
    target = entry + stop_s * target_r if side == "long" else entry - stop_s * target_r
    for j in range(entry_i, min(n, entry_i + horizon)):
        if side == "long":
            hit_stop = df["bid_low"].iloc[j] <= stop
            hit_tgt = df["bid_high"].iloc[j] >= target
        else:
            hit_stop = df["ask_high"].iloc[j] >= stop
            hit_tgt = df["ask_low"].iloc[j] <= target
        if hit_stop:
            return "loss"
        if hit_tgt:
            return "win"
    return "timeout"


STOPS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

# build direction-aware frame with extra flags
rows = []
for side, trend in (("long", 1), ("short", -1)):
    sub = cand[cand["m15_trend"] == trend].copy()
    sub["side"] = side
    sub["dist_ref_up"] = sub["close"] - sub["m15_ph"]
    sub["dist_ref_dn"] = sub["m15_pl"] - sub["close"]
    sub["breakout"] = (((side == "long") & (sub["dist_ref_up"] > 0)) |
                       ((side == "short") & (sub["dist_ref_dn"] > 0)))
    sub["touched"] = sub["touched_up"] if side == "long" else sub["touched_dn"]
    sub["vs_ema50"] = sub["close"] - sub["ema50"]
    rows.append(sub)
D = pd.concat(rows, ignore_index=True)

SUBSETS = {
    "ALL": pd.Series(True, index=D.index),
    "breakout": D["breakout"],
    "touched": D["touched"],
    "m15chop>50": D["m15_chop"] > 50,
    "closepos>=.7": D["close_pos"] >= 0.7,
    "brk+cp.7": D["breakout"] & (D["close_pos"] >= 0.7),
    "brk+body.5": D["breakout"] & (D["body_ratio"] >= 0.5),
}

print("hit rate (wins / resolved) at 1:2 R:R, by stop distance")
hdr = f"{'subset':>12} " + " ".join(f"{s:>11}" for s in STOPS)
print(hdr)
print("-" * len(hdr))
store = {}
for name, mask in SUBSETS.items():
    idx = D.index[mask]
    cells = []
    for s in STOPS:
        outcomes = [label(D.at[i, "side"], int(D.at[i, "i"]), s) for i in idx]
        resolved = [o for o in outcomes if o in ("win", "loss")]
        wins = sum(1 for o in resolved if o == "win")
        hit = wins / len(resolved) if resolved else 0.0
        store[(name, s)] = (hit, len(resolved))
        cells.append(f"{hit:>5.1%}/{len(resolved):<5}")
    print(f"{name:>12} " + " ".join(f"{c:>11}" for c in cells))

print("\nspread sanity: avg spread on those bars = "
      f"{D['spread'].mean():.3f}, median {D['spread'].median():.3f}")
