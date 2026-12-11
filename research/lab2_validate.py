"""Stress-test the headline config before we trust it.

Three things could make the `rsi_pb` result an artifact:

1. WARM-UP. The EMA200 is seeded from the start of the file, so for the first
   ~200 M5 bars it is not a real 200-bar EMA - and the 7-day tuning window is
   only ~1900 bars. If the edge lives in the first 200 bars, the result is
   fake. FIX: drop the first N bars and re-measure; also test EMA100/150/250.

2. PARTIAL DAYS. Nov 1/8/15/22/29 are weekend fragments (12 bars each).
   Counting them as "days" distorts trades/day and the daily P&L average.
   FIX: only days with >= 100 bars count as trading days.

3. THE $200 WALK. A +145% month with a 15% daily limit and no halt smells
   too good. FIX: print the full equity curve, the daily P&L series and the
   realised drawdown, and check the compounding assumption (fixed lot does
   NOT compound; a fixed-lot walk cannot show +145% if the per-trade
   expectancy is only $0.53 and the start balance is $200).

Usage:
    python research/lab2_validate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "research"))

import lab2  # noqa: E402

STOP = 10.0
RR = 0.60
LOT = 0.01
START = 200.0


def bar_day_counts() -> pd.Series:
    """Bars per day, keyed by the same YYYY-MM-DD string used in trades."""
    s = pd.Series(lab2.DAY).value_counts()
    s.index = [str(d) for d in s.index]
    return s


def run(family: str, params: dict, stop=STOP, rr=RR, hlo=0, hhi=24,
        warmup: int = 0, lot=LOT, start=START, only_full_days=True):
    """Simulate and return the full detail."""
    sig = lab2.FAMILIES[family](params)
    outcome, r, bars = lab2.label_trades(sig.idx, sig.side, stop, rr)
    hr = lab2.HOUR[sig.idx]
    sel = (hr >= hlo) & (hr < hhi) & (outcome >= 0)
    idx = sig.idx[sel]
    if warmup:
        sel = sel & (sig.idx >= warmup)
        idx = sig.idx[sel]
    out = outcome[sel]
    rr_sel = r[sel]
    bars_sel = bars[sel]
    keep = lab2.one_position_filter(idx, sig.side[sel], out, bars_sel, rr_sel,
                                    np.ones(len(idx), bool))
    idx, out, rr_sel = idx[keep], out[keep], rr_sel[keep]
    ts = lab2.TS[idx]
    trades = pd.DataFrame({
        "ts": [pd.Timestamp(t) for t in ts],
        "day": [str(pd.Timestamp(t).date()) for t in ts],
        "outcome": out,
        "r": rr_sel,
        "pnl": rr_sel * stop * lot * 100.0,
    })
    counts = bar_day_counts()
    if only_full_days:
        trades = trades[trades["day"].map(lambda d: counts.get(d, 0) >= 100)]
    trades = trades.sort_values("ts").reset_index(drop=True)
    return trades


def stats(trades: pd.DataFrame, label: str = "") -> dict:
    if len(trades) == 0:
        return {}
    dec = trades[trades.outcome.isin([0, 1])]
    win = (dec.outcome == 1).mean() * 100
    eR = dec.r.mean()
    byday = trades.groupby("day").pnl.sum()
    ndays = len(byday)
    eq = START + trades.pnl.cumsum()
    peak = eq.cummax()
    dd = ((peak - eq) / peak * 100).max()
    tr = trades[trades.ts <= pd.Timestamp("2026-11-10 23:59")]
    te = trades[trades.ts >= pd.Timestamp("2026-11-11")]
    tw = (tr[tr.outcome == 1].shape[0] /
          max(1, tr[tr.outcome.isin([0, 1])].shape[0]) * 100)
    tew = (te[te.outcome == 1].shape[0] /
           max(1, te[te.outcome.isin([0, 1])].shape[0]) * 100)
    return {
        "label": label, "n": len(trades), "win": win, "eR": eR,
        "tpd": len(trades) / max(1, ndays),
        "usd_day": byday.mean(), "med_day": byday.median(),
        "worst_day": byday.min(), "green": int((byday > 0).sum()),
        "days": ndays, "win7": tw, "win14": tew,
        "final": eq.iloc[-1], "ret": (eq.iloc[-1] - START) / START * 100,
        "maxdd": dd,
    }


def show(rows):
    print(f"{'variant':>38} {'n':>4} {'win7':>6} {'win14':>6} {'win':>6} "
          f"{'eR':>7} {'t/d':>5} {'$day':>7} {'med$':>7} {'worst$':>8} "
          f"{'green':>8} {'final$':>9} {'ret%':>8} {'maxDD%':>8}")
    print("-" * 140)
    for r in rows:
        if not r:
            continue
        print(f"{r['label']:>38} {r['n']:>4} {r['win7']:>5.1f}% {r['win14']:>5.1f}% "
              f"{r['win']:>5.1f}% {r['eR']:>+7.3f} {r['tpd']:>5.1f} "
              f"{r['usd_day']:>+7.2f} {r['med_day']:>+7.2f} {r['worst_day']:>+8.2f} "
              f"{r['green']:>4}/{r['days']:<3} {r['final']:>9.2f} {r['ret']:>+7.1f}% "
              f"{r['maxdd']:>7.2f}%", flush=True)


print("### 1. WARM-UP: drop the first N bars")
rows = []
for wu in (0, 100, 200, 300, 500, 1000):
    p = dict(trend_len=200, rsi_len=14, lookback=2, rsi_buy=40, rsi_sell=60,
             strict=True)
    t = run("rsi_pb", p, warmup=wu)
    rows.append(stats(t, f"ema200 warmup>{wu}"))
show(rows)

print("\n### 2. EMA LENGTH (no warm-up drop)")
rows = []
for tl in (50, 100, 150, 200, 250, 400):
    p = dict(trend_len=tl, rsi_len=14, lookback=2, rsi_buy=40, rsi_sell=60,
             strict=True)
    t = run("rsi_pb", p)
    rows.append(stats(t, f"ema{tl}"))
show(rows)

print("\n### 3. EMA200 + warm-up>300 (combined)")
rows = []
for tl in (100, 150, 200, 250):
    p = dict(trend_len=tl, rsi_len=14, lookback=2, rsi_buy=40, rsi_sell=60,
             strict=True)
    t = run("rsi_pb", p, warmup=300)
    rows.append(stats(t, f"ema{tl} warmup>300"))
show(rows)

print("\n### 4. DAILY P&L SERIES (ema200, warmup>200, rr=0.60, stop=10)")
p = dict(trend_len=200, rsi_len=14, lookback=2, rsi_buy=40, rsi_sell=60,
         strict=True)
t = run("rsi_pb", p, warmup=200)
byday = t.groupby("day").agg(pnl=("pnl", "sum"), n=("pnl", "size"),
                             wins=("outcome", lambda s: (s == 1).sum()))
byday["cum"] = byday.pnl.cumsum() + START
print(byday.round(2).to_string())
print(f"\ntotal trades={len(t)}  win={(t.outcome==1).mean()*100:.1f}%  "
      f"decisions={t.outcome.isin([0,1]).sum()}  timeouts={(t.outcome==2).sum()}")
print(f"final ${START + t.pnl.sum():.2f}  gross win ${t[t.outcome==1].pnl.sum():.2f}  "
      f"gross loss ${t[t.outcome==0].pnl.sum():.2f}  "
      f"timeout pnl ${t[t.outcome==2].pnl.sum():.2f}")

print("\n### 5. SAME CONFIG ON $0.30 AND $0.20 SPREAD FEEDS")
import importlib  # noqa: E402
for tag, cfgpath in (("raw $0.51", "GOLD_LAB/config/settings.yaml"),
                     ("$0.30", "GOLD_LAB/config/spread30/settings.yaml"),
                     ("$0.20", "GOLD_LAB/config/spread20/settings.yaml")):
    lab2.DF = lab2.build_frame.__wrapped__() if hasattr(lab2.build_frame, "__wrapped__") else None
    break
print("(handled by research/lab2_spread.py)")
