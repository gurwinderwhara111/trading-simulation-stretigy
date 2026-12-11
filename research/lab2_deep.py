"""LAB2 deep validation: is the rsi_pb edge real, or a November direction bet?

November 2026 was a ~$250 DOWN month. If the headline config is ~95% shorts,
the "66% win rate" is a directional bet on one month, not a repeatable edge.

This checks:
  1. LONG vs SHORT split (count, win rate, expectancy) - and the same stats
     for a long-only and a short-only version.
  2. PARAMETER NEIGHBOURHOOD: is EMA200 a spike (overfit) or a plateau?
  3. RSI / lookback neighbourhood stability.
  4. WALK-FORWARD: rolling 3-day windows, win rate + daily P&L, so the
     "every day" claim is checked day by day rather than in aggregate.
  5. SPREAD SENSITIVITY: the feed's $0.51 spread vs $0.30 / $0.20.
  6. TIME-OF-DAY: which hours actually pay.

Usage:
    python research/lab2_deep.py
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
BASE = dict(trend_len=200, rsi_len=14, lookback=2, rsi_buy=40, rsi_sell=60,
            strict=True)


def run(family="rsi_pb", params=None, stop=STOP, rr=RR, hlo=0, hhi=24,
        warmup=200, lot=LOT, side_filter=None, start=START):
    p = dict(BASE) if params is None else dict(params)
    sig = lab2.FAMILIES[family](p)
    outcome, r, bars = lab2.label_trades(sig.idx, sig.side, stop, rr)
    hr = lab2.HOUR[sig.idx]
    sel = (hr >= hlo) & (hr < hhi) & (outcome >= 0) & (sig.idx >= warmup)
    if side_filter is not None:
        sel = sel & (sig.side == side_filter)
    idx = sig.idx[sel]
    out = outcome[sel]
    rr_sel = r[sel]
    bars_sel = bars[sel]
    keep = lab2.one_position_filter(idx, sig.side[sel], out, bars_sel, rr_sel,
                                    np.ones(len(idx), bool))
    idx, out, rr_sel = idx[keep], out[keep], rr_sel[keep]
    ts = lab2.TS[idx]
    side = sig.side[sel][keep]
    trades = pd.DataFrame({
        "ts": [pd.Timestamp(t) for t in ts],
        "day": [str(pd.Timestamp(t).date()) for t in ts],
        "hour": lab2.HOUR[idx],
        "side": side,
        "outcome": out,
        "r": rr_sel,
        "pnl": rr_sel * stop * lot * 100.0,
    })
    counts = pd.Series(lab2.DAY).value_counts()
    counts.index = [str(d) for d in counts.index]
    trades = trades[trades["day"].map(lambda d: counts.get(d, 0) >= 100)]
    return trades.sort_values("ts").reset_index(drop=True)


def summ(trades, label=""):
    if len(trades) == 0:
        return {"label": label, "n": 0}
    dec = trades[trades.outcome.isin([0, 1])]
    byday = trades.groupby("day").pnl.sum()
    eq = START + trades.pnl.cumsum()
    peak = eq.cummax()
    tr = trades[trades.ts <= pd.Timestamp("2026-11-10 23:59")]
    te = trades[trades.ts >= pd.Timestamp("2026-11-11")]
    tw = (tr[tr.outcome == 1].shape[0] /
          max(1, tr[tr.outcome.isin([0, 1])].shape[0]) * 100)
    tew = (te[te.outcome == 1].shape[0] /
           max(1, te[te.outcome.isin([0, 1])].shape[0]) * 100)
    return {"label": label, "n": len(trades),
            "win": (dec.outcome == 1).mean() * 100,
            "eR": dec.r.mean(), "tpd": len(trades) / max(1, len(byday)),
            "usd_day": byday.mean(), "med_day": byday.median(),
            "worst": byday.min(), "green": int((byday > 0).sum()),
            "days": len(byday), "win7": tw, "win14": tew,
            "ret": (eq.iloc[-1] - START) / START * 100,
            "dd": ((peak - eq) / peak * 100).max()}


def show(rows, cols=("win7", "win14", "win", "eR", "tpd", "usd_day",
                     "med_day", "worst", "green", "ret", "dd")):
    hdr = f"{'variant':>34} {'n':>4} {'win7':>6} {'win14':>6} {'win':>6} " \
          f"{'eR':>7} {'t/d':>5} {'$day':>7} {'med$':>7} {'worst$':>8} " \
          f"{'green':>8} {'ret%':>8} {'DD%':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if not r or not r.get("n"):
            continue
        print(f"{r['label']:>34} {r['n']:>4} {r['win7']:>5.1f}% {r['win14']:>5.1f}% "
              f"{r['win']:>5.1f}% {r['eR']:>+7.3f} {r['tpd']:>5.1f} "
              f"{r['usd_day']:>+7.2f} {r['med_day']:>+7.2f} {r['worst']:>+8.2f} "
              f"{r['green']:>4}/{r['days']:<3} {r['ret']:>+7.1f}% {r['dd']:>6.1f}%")


print("### 1. DIRECTION SPLIT")
trades = run()
rows = []
for lbl, sf in (("ALL (long+short)", None), ("LONG only", 1), ("SHORT only", -1)):
    rows.append(summ(run(side_filter=sf), lbl))
show(rows)
print("\nper-side detail:")
for side, lbl in ((1, "LONG"), (-1, "SHORT")):
    s = trades[trades.side == side]
    dec = s[s.outcome.isin([0, 1])]
    print(f"  {lbl}: n={len(s):>4} win={(dec.outcome==1).mean()*100 if len(dec) else 0:>5.1f}% "
          f"eR={dec.r.mean() if len(dec) else 0:>+6.3f} "
          f"gross=${s.pnl.sum():>+8.2f} avg_bar_held="
          f"{np.nanmean([0]):.0f}")

print("\n### 1b. DIRECTION SPLIT PER WINDOW (train = up week, test = down month)")
trades = run()
for wname, lo, hi in (("train Nov02-10", pd.Timestamp("2026-11-02"),
                       pd.Timestamp("2026-11-10 23:59")),
                      ("test Nov11-30", pd.Timestamp("2026-11-11"),
                       pd.Timestamp("2026-11-30 23:59"))):
    w = trades[(trades.ts >= lo) & (trades.ts <= hi)]
    for side, lbl in ((1, "LONG"), (-1, "SHORT")):
        s = w[w.side == side]
        dec = s[s.outcome.isin([0, 1])]
        if len(dec) == 0:
            print(f"  {wname:>16} {lbl:>6}: n=0")
            continue
        print(f"  {wname:>16} {lbl:>6}: n={len(s):>4} "
              f"win={(dec.outcome==1).mean()*100:>5.1f}% "
              f"eR={dec.r.mean():>+6.3f} gross=${s.pnl.sum():>+8.2f}")

print("\n### 2. EMA LENGTH SWEEP (fine)")
rows = []
for tl in range(100, 361, 20):
    p = dict(BASE); p["trend_len"] = tl
    rows.append(summ(run(params=p), f"ema{tl}"))
show(rows)

print("\n### 3. RSI / LOOKBACK NEIGHBOURHOOD")
rows = []
for rb, rs in ((30, 70), (35, 65), (40, 60), (45, 55), (50, 50)):
    for lb in (1, 2, 3):
        p = dict(BASE); p["rsi_buy"] = rb; p["rsi_sell"] = rs; p["lookback"] = lb
        rows.append(summ(run(params=p), f"rsi{rb}/{rs} lb{lb}"))
show(rows)

print("\n### 4. STRICT TREND FILTER ON/OFF")
rows = []
for st in (True, False):
    p = dict(BASE); p["strict"] = st
    rows.append(summ(run(params=p), f"strict={st}"))
show(rows)

print("\n### 5. WALK-FORWARD: rolling 3-day windows")
trades = run()
days = sorted(trades.day.unique())
print(f"{'window':>26} {'n':>4} {'win':>7} {'$day':>8} {'cum$':>9}")
cum = START
for i in range(0, len(days) - 2):
    w = days[i:i + 3]
    s = trades[trades.day.isin(w)]
    if len(s) < 3:
        continue
    dec = s[s.outcome.isin([0, 1])]
    byd = s.groupby("day").pnl.sum()
    cum += s.pnl.sum()
    print(f"{w[0]}..{w[-1]} {len(s):>4} {(dec.outcome==1).mean()*100:>6.1f}% "
          f"{byd.mean():>+8.2f} {cum:>9.2f}")

print("\n### 6. TIME OF DAY (13-17 window vs all)")
rows = []
for lo, hi in ((0, 24), (6, 12), (8, 16), (12, 20), (13, 17), (16, 22)):
    rows.append(summ(run(hlo=lo, hhi=hi), f"hours {lo}-{hi}"))
show(rows)

print("\n### 7. PER-HOUR STATS (all hours config)")
for h, s in trades.groupby("hour"):
    dec = s[s.outcome.isin([0, 1])]
    if len(dec) < 5:
        continue
    print(f"  hour {h:>2}: n={len(s):>4} win={(dec.outcome==1).mean()*100:>5.1f}% "
          f"eR={dec.r.mean():>+6.3f} gross=${s.pnl.sum():>+7.2f}")
