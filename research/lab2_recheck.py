"""LAB2 re-check: correct dollar P&L, daily breakdown and $200 survival.

The first scan reported dimensionless statistics (win rate, E[R], trades/day)
which are correct, but the dollar conversion used 0.01 lot = $0.01 per $1
move instead of the real MT5 contract (0.01 lot = 1 oz = $1 per $1 move).
This re-evaluates the finalists with the right scale and adds:

  * per-day P&L (median / worst / best / green days)
  * a $200 account walk-forward with the risk limits that matter:
      - daily loss limit  (halt for the rest of the day)
      - max drawdown       (permanent halt)
  * the $10-20/day target from the brief

Usage:
    python research/lab2_recheck.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "research"))

import lab2  # noqa: E402

SCAN = ROOT / "research" / "lab2_scan.csv"

# ---- candidate shortlist from the scan -----------------------------------
BASE_RSI = dict(trend_len=200, rsi_len=14, lookback=2, rsi_buy=40,
                rsi_sell=60, strict=True)
BASE_DONCH = dict(chan=20, atr_max=6.0, ema_trend=True, m15_trend=True)
BASE_OR = dict(sess="asi", atr_max=99.0)

CANDIDATES = {
    "rsi_pb 200ema stop10 allhrs": ("rsi_pb", BASE_RSI, 10.0, 0, 24),
    "rsi_pb 200ema stop12 allhrs": ("rsi_pb", BASE_RSI, 12.0, 0, 24),
    "rsi_pb 200ema stop10 8-20":    ("rsi_pb", BASE_RSI, 10.0, 8, 20),
    "rsi_pb 200ema stop12 8-20":    ("rsi_pb", BASE_RSI, 12.0, 8, 20),
    "rsi_pb 200ema stop8 8-20":     ("rsi_pb", BASE_RSI, 8.0, 8, 20),
    "rsi_pb 200ema stop10 13-17":   ("rsi_pb", BASE_RSI, 10.0, 13, 17),
    "rsi_pb 200ema stop12 13-17":   ("rsi_pb", BASE_RSI, 12.0, 13, 17),
    "rsi_pb 200ema stop8 13-17":    ("rsi_pb", BASE_RSI, 8.0, 13, 17),
    "donch 20 stop8 12-20":         ("donch", BASE_DONCH, 8.0, 12, 20),
    "donch 20 stop10 13-17":        ("donch", BASE_DONCH, 10.0, 13, 17),
    "donch 20 stop12 13-17":        ("donch", BASE_DONCH, 12.0, 13, 17),
    "donch 20 stop10 0-24":         ("donch", BASE_DONCH, 10.0, 0, 24),
    "or_break asi stop10 13-17":    ("or_break", BASE_OR, 10.0, 13, 17),
    "or_break asi stop12 13-17":    ("or_break", BASE_OR, 12.0, 13, 17),
    "or_break asi stop10 8-20":     ("or_break", BASE_OR, 10.0, 8, 20),
}

RRS = [0.6, 0.75, 0.9, 1.0, 1.15, 1.25, 1.5, 2.0]

LOT = 0.01          # 0.01 lot = 1 oz = $1 per $1 move
START_BAL = 200.0
DAILY_LIMIT = 0.15  # 15% of the account lost in a day -> stop for the day
MAX_DD = 0.40       # 40% peak-to-trough -> permanent halt


def account_walk(trades: list, start_bal: float = START_BAL,
                 daily_limit: float = DAILY_LIMIT,
                 max_dd: float = MAX_DD) -> dict:
    """Walk the $200 account with a daily loss limit and a DD halt."""
    bal = start_bal
    peak = bal
    day_start = {}
    halted_day = set()
    dead = False
    for t in trades:
        if dead:
            break
        d = t["day"]
        if d not in day_start:
            day_start[d] = bal
        if d in halted_day:
            continue
        bal += t["pnl"]
        peak = max(peak, bal)
        if bal <= 0:
            dead = True
            break
        if (day_start[d] - bal) / day_start[d] >= daily_limit:
            halted_day.add(d)
        if (peak - bal) / peak >= max_dd:
            dead = True
            break
    return {"final": bal, "ret_pct": (bal - start_bal) / start_bal * 100,
            "halted": dead, "days_halted": len(halted_day),
            "trades_taken": len(trades)}


def trade_list(sig, stop_s, rr, hlo, hhi, lot=LOT):
    """Return the executed trades (one position at a time) as dicts."""
    outcome, r, bars = lab2.label_trades(sig.idx, sig.side, stop_s, rr)
    hr = lab2.HOUR[sig.idx]
    sel = (hr >= hlo) & (hr < hhi) & (outcome >= 0)
    idx = sig.idx[sel]
    out = outcome[sel]
    rr_sel = r[sel]
    bars_sel = bars[sel]
    keep = lab2.one_position_filter(idx, sig.side[sel], out, bars_sel, rr_sel,
                                    np.ones(len(idx), bool))
    idx, out, rr_sel = idx[keep], out[keep], rr_sel[keep]
    ts = lab2.TS[idx]
    trades = []
    for t_i, o, rr_v in zip(ts, out, rr_sel):
        t = pd.Timestamp(t_i)
        trades.append({
            "day": str(t.date()),
            "ts": t,
            "outcome": int(o),
            "r": float(rr_v),
            "pnl": float(rr_v * stop_s * lot * 100.0),
        })
    return trades


def day_window(trades):
    """Split trades into the 7-day tuning window and the 14 held-out days."""
    tr = [t for t in trades if t["ts"] <= pd.Timestamp("2026-11-10 23:59")]
    te = [t for t in trades if t["ts"] >= pd.Timestamp("2026-11-11")]
    return tr, te


rows = []
print(f"{'candidate':>32} {'rr':>5} | {'win7':>6} {'win14':>6} {'winall':>6} "
      f"{'t/d':>5} {'eR':>7} | {'$day':>7} {'med$':>7} {'worst$':>8} "
      f"{'green':>6} {'ret$200':>9} {'halt':>5}")
print("-" * 132)

for name, (fam, params, stop, hlo, hhi) in CANDIDATES.items():
    sig = lab2.FAMILIES[fam](params)
    if len(sig.idx) == 0:
        continue
    for rr in RRS:
        trades = trade_list(sig, stop, rr, hlo, hhi)
        if len(trades) < 10:
            continue
        tr, te = day_window(trades)
        allp = pd.Series([t["pnl"] for t in trades])
        byday = allp.groupby([t["day"] for t in trades]).sum()
        wins = sum(1 for t in trades if t["outcome"] == 1)
        dec = sum(1 for t in trades if t["outcome"] in (0, 1))
        win_all = wins / dec * 100 if dec else 0
        tw = sum(1 for t in tr if t["outcome"] == 1) / max(1, sum(1 for t in tr if t["outcome"] in (0, 1))) * 100
        tew = sum(1 for t in te if t["outcome"] == 1) / max(1, sum(1 for t in te if t["outcome"] in (0, 1))) * 100
        eR = allp.mean() / (stop * LOT * 100)
        walk = account_walk(trades)
        rows.append({
            "name": name, "family": fam, "params": json.dumps(params, sort_keys=True),
            "stop": stop, "rr": rr, "h_lo": hlo, "h_hi": hhi,
            "win7": tw, "win14": tew, "win_all": win_all,
            "tpd": len(trades) / max(1, len(byday)),
            "eR": eR, "usd_day": byday.mean(), "median_day": byday.median(),
            "worst_day": byday.min(), "best_day": byday.max(),
            "green_days": int((byday > 0).sum()), "n_days": len(byday),
            "ret200": walk["ret_pct"], "halted": walk["halted"],
            "final": walk["final"], "n": len(trades),
        })
        print(f"{name:>32} {rr:>5.2f} | {tw:>5.1f}% {tew:>5.1f}% {win_all:>5.1f}% "
              f"{len(trades)/max(1,len(byday)):>5.1f} {eR:>+7.3f} | "
              f"{byday.mean():>+7.2f} {byday.median():>+7.2f} {byday.min():>+8.2f} "
              f"{int((byday>0).sum())}/{len(byday):<4} {walk['ret_pct']:>+8.1f}% "
              f"{'YES' if walk['halted'] else 'no':>5}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "research" / "lab2_recheck.csv", index=False)

print("\n================ PASSES ALL GATES ================")
print("gate: >=60% win on BOTH halves, >=8 trades/day, >=$10/day, no halt, "
      "green days >= 60%")
g = df[(df.win7 >= 60) & (df.win14 >= 60) & (df.tpd >= 8)
       & (df.usd_day >= 10) & (~df.halted)
       & (df.green_days >= 0.6 * df.n_days)]
print(f"configs: {len(g)}")
if len(g):
    print(g.sort_values(["usd_day"], ascending=False)[
        ["name", "stop", "rr", "win7", "win14", "win_all", "tpd", "eR",
         "usd_day", "median_day", "worst_day", "green_days", "n_days",
         "ret200"]].to_string(index=False))

print("\n================ $10-20/day (ignoring the win-rate gate) ================")
m = df[(df.usd_day >= 10) & (~df.halted)].sort_values(
    ["win7", "win14"], ascending=False)
print(f"configs: {len(m)}")
if len(m):
    print(m.head(25)[["name", "stop", "rr", "win7", "win14", "win_all", "tpd",
                      "eR", "usd_day", "median_day", "worst_day",
                      "green_days", "n_days", "ret200"]].to_string(index=False))
