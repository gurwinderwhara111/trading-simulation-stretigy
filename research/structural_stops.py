"""Structural-stop experiment: does an adaptive stop beat a fixed dollar stop?

Fixed stops cap the risk but ignore where the market actually is. A structural
stop (beyond the M15 bar / recent swing) or an ATR stop puts the stop where
the move is "invalid" and the 2R target scales with it.

Train = trading days 1-7, test = days 8-21. Reported for every entry family.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from core.market_data import MarketDataEngine  # noqa: E402

md = MarketDataEngine("GOLD_LAB/config/settings.yaml")
full = md.load_data()
ts_index = full.index
full = full.reset_index(drop=True)
c = full["mid_close"]; h = full["mid_high"]; l = full["mid_low"]; o = full["mid_open"]
bid_h = full["bid_high"].to_numpy(); bid_l = full["bid_low"].to_numpy()
ask_h = full["ask_high"].to_numpy(); ask_l = full["ask_low"].to_numpy()
bid_o = full["bid_open"].to_numpy(); ask_o = full["ask_open"].to_numpy()
bid_c = full["bid_close"].to_numpy(); ask_c = full["ask_close"].to_numpy()
n = len(full)

ema9 = c.ewm(span=9, adjust=False).mean()
ema20 = c.ewm(span=20, adjust=False).mean()
ema50 = c.ewm(span=50, adjust=False).mean()
ema20_slope = ema20 - ema20.shift(1)
prev_c = c.shift(1)
tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
atr14 = tr.rolling(14).mean()

grp = (np.arange(n) // 3)
m15 = full.groupby(grp).agg(high=("mid_high", "max"), low=("mid_low", "min"),
                             close=("mid_close", "last"))
m15_e9 = m15["close"].ewm(span=9, adjust=False).mean()
m15_e20 = m15["close"].ewm(span=20, adjust=False).mean()
m15_e9_prev = m15_e9.shift(1)
m15_trend = pd.Series(0.0, index=m15.index)
m15_trend[(m15_e9 > m15_e20) & (m15_e9 > m15_e9_prev)] = 1
m15_trend[(m15_e9 < m15_e20) & (m15_e9 < m15_e9_prev)] = -1
m15_state = pd.DataFrame({
    "m15_trend": m15_trend, "m15_e9": m15_e9, "m15_e20": m15_e20,
    "m15_prev_high": m15["high"].shift(1), "m15_prev_low": m15["low"].shift(1),
}).reindex(np.arange(n)).ffill()

df = pd.DataFrame({
    "ts": ts_index, "o": o, "h": h, "l": l, "c": c,
    "ema9": ema9, "ema20": ema20, "ema50": ema50, "ema20_slope": ema20_slope,
    "atr": atr14, "sep": (ema9 - ema20).abs(),
    "swing_low6": l.rolling(6).min(), "swing_high6": h.rolling(6).max(),
    "swing_low12": l.rolling(12).min(), "swing_high12": h.rolling(12).max(),
    "body_ratio": (c - o).abs() / (h - l).replace(0, np.nan),
})
df = pd.concat([df, m15_state], axis=1)
df["day"] = df["ts"].dt.date.astype(str)
df["bull"] = df["c"] > df["o"]
df["bear"] = df["c"] < df["o"]

TRAIN = [f"2026-11-{d:02d}" for d in (2, 3, 4, 5, 6, 9, 10)]
df["train"] = df["day"].isin(TRAIN)
df = df[(df["ts"] >= pd.Timestamp("2026-11-02", tz="UTC")) &
        (df["ts"] <= pd.Timestamp("2026-11-30 23:59", tz="UTC"))]
df = df[df["m15_trend"] != 0]
df = df[df["atr"].notna()]

L = 3
touch_up = pd.Series(False, index=df.index)
touch_dn = pd.Series(False, index=df.index)
for k in range(1, L + 1):
    touch_up = touch_up | (df["l"].shift(k) <= df["ema9"].shift(k)).fillna(False)
    touch_dn = touch_dn | (df["h"].shift(k) >= df["ema9"].shift(k)).fillna(False)
df["touch_up"] = touch_up
df["touch_dn"] = touch_dn


def families(row, i):
    """Return the set of entry families valid at bar i."""
    out = set()
    up = row["m15_trend"] == 1
    dn = row["m15_trend"] == -1
    trend_up = row["ema9"] > row["ema20"] and row["ema20_slope"] > 0
    trend_dn = row["ema9"] < row["ema20"] and row["ema20_slope"] < 0
    if (up and trend_up and row["bull"] and row["c"] > row["ema9"] and row["touch_up"]) or \
       (dn and trend_dn and row["bear"] and row["c"] < row["ema9"] and row["touch_dn"]):
        out.add("m5_pb")
    if (up and trend_up and row["bull"] and row["c"] > row["ema9"]) or \
       (dn and trend_dn and row["bear"] and row["c"] < row["ema9"]):
        out.add("momentum")
    if (up and row["bull"] and row["c"] > row["m15_prev_high"]) or \
       (dn and row["bear"] and row["c"] < row["m15_prev_low"]):
        out.add("m15_bo")
    return out


def stop_distance(kind: str, row, side: str, entry: float) -> float:
    """Distance from entry to the stop for the given stop model."""
    if kind == "fixed":
        return float(row["stop_fixed"])
    if kind == "atr":
        return float(row["stop_atr_k"]) * float(row["atr"])
    if kind == "m15bar":
        if side == "long":
            d = entry - float(row["m15_prev_low"])
        else:
            d = float(row["m15_prev_high"]) - entry
        return max(d, 0.3)
    if kind == "swing6":
        if side == "long":
            d = entry - float(row["swing_low6"])
        else:
            d = float(row["swing_high6"]) - entry
        return max(d, 0.3)
    if kind == "swing12":
        if side == "long":
            d = entry - float(row["swing_low12"])
        else:
            d = float(row["swing_high12"]) - entry
        return max(d, 0.3)
    raise ValueError(kind)


def run(kind: str, **params) -> pd.DataFrame:
    rows = []
    for i, row in df.iterrows():
        fams = families(row, i)
        if not fams:
            continue
        side = "long" if row["m15_trend"] == 1 else "short"
        entry_i = i + 1
        if entry_i >= n:
            continue
        entry = ask_o[entry_i] if side == "long" else bid_o[entry_i]
        r = row.copy()
        for k, v in params.items():
            r[k] = v
        s = stop_distance(kind, r, side, entry)
        s = min(max(s, 0.3), 8.0)
        target = entry + 2 * s if side == "long" else entry - 2 * s
        stop = entry - s if side == "long" else entry + s
        end = min(n, entry_i + 48)
        lows = bid_l[entry_i:end] if side == "long" else ask_l[entry_i:end]
        highs = bid_h[entry_i:end] if side == "long" else ask_h[entry_i:end]
        stop_hit = (lows <= stop) if side == "long" else (highs >= stop)
        tgt_hit = (highs >= target) if side == "long" else (lows <= target)
        s_idx = np.argmax(stop_hit) if stop_hit.any() else None
        t_idx = np.argmax(tgt_hit) if tgt_hit.any() else None
        if s_idx is not None and (t_idx is None or s_idx <= t_idx):
            outcome, rmult = "loss", -1.0
        elif t_idx is not None:
            outcome, rmult = "win", 2.0
        else:
            last = end - 1
            px = bid_c[last] if side == "long" else ask_c[last]
            rmult = ((px - entry) / s) if side == "long" else ((entry - px) / s)
            outcome = "timeout"
        for fam in fams:
            rows.append({"family": fam, "i": i, "side": side, "outcome": outcome,
                         "r": rmult, "stop": s, "day": row["day"],
                         "train": row["train"], "body_ratio": row["body_ratio"],
                         "hour": row["ts"].hour})
    return pd.DataFrame(rows)


def report(tag: str, res: pd.DataFrame):
    res = res[res["outcome"].isin(["win", "loss"])]
    for fam in ["m5_pb", "m15_bo", "momentum", "ALL"]:
        sub = res if fam == "ALL" else res[res["family"] == fam]
        tr = sub[sub["train"]]; te = sub[~sub["train"]]
        h1 = (tr.outcome == "win").mean() if len(tr) else float("nan")
        h2 = (te.outcome == "win").mean() if len(te) else float("nan")
        e1 = tr.r.mean() if len(tr) else float("nan")
        e2 = te.r.mean() if len(te) else float("nan")
        print(f"{tag:>18} {fam:>9}: train {h1:5.1%} n={len(tr):>4} E[R]={e1:+.2f} | "
              f"test {h2:5.1%} n={len(te):>4} E[R]={e2:+.2f}")


print("=== FIXED stop ===")
for s in [2.0, 3.0, 4.0]:
    report(f"fixed {s:.0f}", run("fixed", stop_fixed=s))

print("\n=== ATR stop ===")
for k in [0.8, 1.0, 1.5, 2.0]:
    report(f"atr {k}", run("atr", stop_atr_k=k))

print("\n=== M15-bar structural stop ===")
report("m15bar", run("m15bar"))

print("\n=== swing stop (6 / 12 bars) ===")
report("swing6", run("swing6"))
report("swing12", run("swing12"))
