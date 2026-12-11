"""LAB2 scan driver - sweeps every family x parameter x stop x R:R.

Scores each combination on:
  train = Nov 2-10  (the 7-day tuning window)
  test  = Nov 11-30 (14 held-out days)
  all   = the whole month

and ranks by MIN(train win%, test win%) so an in-sample-only "winner" cannot
float to the top.

Usage:
    python research/lab2_scan.py            # full sweep
    python research/lab2_scan.py --quick    # coarse subset (fast)
    python research/lab2_scan.py --family rsi_pb
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "research"))

import lab2  # noqa: E402

QUICK = "--quick" in sys.argv
FAMILY_FILTER = None
if "--family" in sys.argv:
    FAMILY_FILTER = sys.argv[sys.argv.index("--family") + 1]

# ---------------------------------------------------------------------------
# parameter grids per family
# ---------------------------------------------------------------------------
GRIDS = {
    "rsi_pb": [
        dict(trend_len=tl, rsi_len=14, lookback=lb, rsi_buy=rb, rsi_sell=rs,
             strict=st)
        for tl in (50, 100, 150, 200, 250, 300, 400)
        for lb in (1, 2, 3, 5)
        for rb, rs in ((40, 60), (45, 55), (50, 50), (35, 65), (25, 75))
        for st in (True, False)
    ],
    "bb_rev": [
        dict(bb_len=bl, bb_std=bs, trend_only=to, atr_max=am)
        for bl in (20, 30)
        for bs in (1.5, 2.0, 2.5)
        for to in (True, False)
        for am in (8.0, 99.0)
    ],
    "mom": [
        dict(mom_bars=mb, trend_len=tl, mom_atr=ma, body_min=bm)
        for mb in (3, 6, 12)
        for tl in (20, 50, 200)
        for ma in (0.0, 0.3, 0.6)
        for bm in (0.0, 0.4)
    ],
    "donch": [
        dict(chan=ch, atr_max=am, ema_trend=et, m15_trend=mt)
        for ch in (10, 20)
        for am in (6.0, 8.0, 99.0)
        for et in (True, False)
        for mt in (True, False)
    ],
    "or_break": [
        dict(sess=ss, atr_max=am)
        for ss in ("lon", "ny", "asi")
        for am in (6.0, 8.0, 99.0)
    ],
    "vwap": [
        dict(dev_atr=dv, mode=mo, atr_max=am)
        for dv in (0.5, 1.0, 1.5, 2.0)
        for mo in ("rev", "cont")
        for am in (8.0, 99.0)
    ],
    "squeeze": [
        dict(bb_len=20, w_q=wq, chan=ch)
        for wq in (0.2, 0.4)
        for ch in (10, 20)
    ],
    "adx_wr": [
        dict(adx_min=ad, wr_buy=wb, wr_sell=ws, atr_max=am)
        for ad in (15, 20, 25, 30)
        for wb, ws in ((-80, -20), (-70, -30), (-85, -15))
        for am in (8.0, 99.0)
    ],
    "m15_fade": [
        dict(rsi_lo=rl, rsi_hi=rh, atr_max=am)
        for rl, rh in ((25, 75), (30, 70), (20, 80))
        for am in (6.0, 8.0, 99.0)
    ],
    "revert_ext": [
        dict(ema_len=el, ext=ex, m15_trend=mt)
        for el in (20, 50)
        for ex in (1.5, 2.0, 3.0)
        for mt in (True, False)
    ],
    "squeeze_mom": [
        dict(w_q=wq, rsi_lo=rl, rsi_hi=rh)
        for wq in (0.2, 0.4)
        for rl, rh in ((25, 75), (30, 70))
    ],
}

if QUICK:
    GRIDS = {k: v[::max(1, len(v) // 8)] for k, v in GRIDS.items()}

STOPS = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0] if not QUICK else [4.0, 6.0, 8.0, 10.0]
RRS = [0.6, 0.75, 0.9, 1.0, 1.15, 1.25, 1.5, 1.75, 2.0] if not QUICK else \
      [0.75, 1.0, 1.25, 1.5, 2.0]
HOURS = [(0, 24), (8, 20), (12, 20), (13, 17), (8, 16)] if not QUICK else [(0, 24), (13, 17)]

rows = []
fams = [FAMILY_FILTER] if FAMILY_FILTER else list(GRIDS)

for fam in fams:
    params = GRIDS[fam]
    print(f"\n### {fam}: {len(params)} param sets", flush=True)
    for pi, p in enumerate(params):
        try:
            sig = lab2.FAMILIES[fam](p)
        except Exception as e:  # noqa: BLE001
            print(f"  !! {p} -> {e}")
            continue
        if len(sig.idx) == 0:
            continue
        for stop, rr, (hlo, hhi) in itertools.product(STOPS, RRS, HOURS):
            r = lab2.evaluate(sig, stop, rr, hour_lo=hlo, hour_hi=hhi,
                              lot=0.01, balance=200.0)
            a = r["all"]
            if a["n"] < 15:
                continue
            rows.append({
                "family": fam, "params": json.dumps(p, sort_keys=True),
                "stop": stop, "rr": rr, "h_lo": hlo, "h_hi": hhi,
                "tr_n": r["train"]["n"], "tr_win": r["train"]["win"],
                "tr_eR": r["train"]["eR"], "tr_ret": r["train"]["ret"],
                "te_n": r["test"]["n"], "te_win": r["test"]["win"],
                "te_eR": r["test"]["eR"], "te_ret": r["test"]["ret"],
                "al_n": a["n"], "al_win": a["win"], "al_eR": a["eR"],
                "al_tpd": a["tpd"], "al_ret": a["ret"], "al_dd": a["dd"],
            })
    print(f"  running total rows: {len(rows)}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "research" / "lab2_scan.csv", index=False)

df = pd.DataFrame(rows)
if len(df) == 0:
    print("no rows")
    sys.exit(1)

df["min_win"] = df[["tr_win", "te_win"]].min(axis=1)
df["avg_win"] = df[["tr_win", "te_win"]].mean(axis=1)
out = ROOT / "research" / "lab2_scan.csv"
df.to_csv(out, index=False)
print(f"\nsaved -> {out}  ({len(df)} rows)")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

print("\n================ TOP 40 by MIN(train win, test win) ================")
top = df.sort_values(["min_win", "al_tpd"], ascending=False).head(40)
print(top[["family", "stop", "rr", "h_lo", "h_hi", "tr_n", "tr_win", "te_n",
           "te_win", "al_n", "al_win", "al_tpd", "al_eR", "al_ret",
           "al_dd"]].to_string(index=False))

print("\n================ TOP 25 by train win (in-sample only) ================")
print(df.sort_values(["tr_win", "al_tpd"], ascending=False).head(25)[
    ["family", "stop", "rr", "h_lo", "h_hi", "tr_n", "tr_win", "te_n",
     "te_win", "al_n", "al_win", "al_tpd", "al_eR", "al_ret"]].to_string(index=False))

print("\n================ BEST BY FAMILY (max min_win) ================")
for fam, g in df.groupby("family"):
    b = g.sort_values(["min_win", "al_tpd"], ascending=False).iloc[0]
    print(f"{fam:>12}: min_win={b['min_win']:>5.1f}% train={b['tr_win']:>5.1f}%"
          f" test={b['te_win']:>5.1f}% stop=${b['stop']:.0f} rr={b['rr']:.2f}"
          f" tpd={b['al_tpd']:>5.1f} eR={b['al_eR']:>+6.3f} ret={b['al_ret']:>+7.2f}%"
          f"  {b['params']}")

print("\n================ TARGET: >=60% win on BOTH halves, >=8/day ================")
t60 = df[(df["tr_win"] >= 60) & (df["te_win"] >= 60) & (df["al_tpd"] >= 8)]
print(f"configs: {len(t60)}")
if len(t60):
    print(t60.sort_values(["al_ret"], ascending=False).head(30)[
        ["family", "stop", "rr", "h_lo", "h_hi", "tr_n", "tr_win", "te_n",
         "te_win", "al_n", "al_win", "al_tpd", "al_eR", "al_ret",
         "al_dd"]].to_string(index=False))

print("\n================ TARGET: >=60% win in-sample only ================")
t60i = df[(df["tr_win"] >= 60) & (df["al_tpd"] >= 8)].sort_values(
    ["tr_win", "al_tpd"], ascending=False)
print(f"configs: {len(t60i)}")
if len(t60i):
    print(t60i.head(20)[["family", "stop", "rr", "h_lo", "h_hi", "tr_n",
                         "tr_win", "te_n", "te_win", "al_tpd", "al_eR",
                         "al_ret"]].to_string(index=False))

print("\n================ $10-20/day on a $200 account ================")
# 0.01 lot = 1 oz = $1 per $1 move. Daily P&L ~= trades/day * E[R] * stop.
df["usd_per_day"] = df["al_tpd"] * df["al_eR"] * df["stop"]
money = df[(df["al_eR"] > 0) & (df["usd_per_day"] >= 10)
           & (df["al_dd"] < 40)].sort_values(
    ["min_win", "usd_per_day"], ascending=False)
print(f"configs: {len(money)}")
if len(money):
    print(money.head(30)[["family", "stop", "rr", "h_lo", "h_hi", "tr_win",
                          "te_win", "al_tpd", "al_eR", "usd_per_day",
                          "al_ret", "al_dd"]].to_string(index=False))

print("\n================ $10-20/day AND >=60% on BOTH halves AND >=10/day ================")
gate = df[(df["tr_win"] >= 60) & (df["te_win"] >= 60) & (df["al_tpd"] >= 10)
          & (df["usd_per_day"] >= 10)].sort_values("usd_per_day", ascending=False)
print(f"configs: {len(gate)}")
if len(gate):
    print(gate.head(30)[["family", "stop", "rr", "h_lo", "h_hi", "tr_n",
                         "tr_win", "te_n", "te_win", "al_tpd", "al_eR",
                         "usd_per_day", "al_ret", "al_dd"]].to_string(index=False))
