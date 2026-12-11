"""Entry lab: search several entry families for a >=50% hit rate at 1:2 R:R.

Everything is computed on the FULL dataset (so indicator warmup matches the
engine) but ONLY bars inside the first 7 trading days are used for the search:
2026-11-02 .. 2026-11-10.

Entry families tested (all with the M15-trend direction gate):
  m5_pb      pullback into M5 EMA9, reversal candle
  m15_pb     pullback into the M15 EMA20 zone, reversal candle
  m15_bo     M5 closes beyond the prior M15 bar
  bo_retest  breakout of the prior M15 high, then a retest of that level
  momentum   directional candle closing beyond EMA9

Usage:
    python research/entry_lab.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from core.market_data import MarketDataEngine  # noqa: E402

WIN_START = pd.Timestamp("2026-11-02", tz="UTC")
WIN_END = pd.Timestamp("2026-11-30 23:59", tz="UTC")
HORIZON = 48

md = MarketDataEngine("GOLD_LAB/config/settings.yaml")
full = md.load_data()
print(f"full bars: {len(full)}")

# ---------------- indicators (replicating the strategy) ----------------
# NOTE: the raw frame has a DatetimeIndex; indicators are rebuilt on a
# positional RangeIndex so they can be joined to the frame later.
ts_index = full.index
full = full.reset_index(drop=True)
c = full["mid_close"]
h = full["mid_high"]
l = full["mid_low"]
o = full["mid_open"]

ema9 = c.ewm(span=9, adjust=False).mean()
ema20 = c.ewm(span=20, adjust=False).mean()
ema50 = c.ewm(span=50, adjust=False).mean()
ema20_prev = ema20.shift(1)

prev_c = c.shift(1)
tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
atr14 = tr.rolling(14).mean()

# CHOP 14 (same formula as the strategy)
sum_tr = tr.rolling(14).sum()
hh = h.rolling(14).max()
ll = l.rolling(14).min()
chop = (100 * np.log10(sum_tr / (hh - ll).replace(0, np.nan)) / np.log10(14)).fillna(50.0)

# M15 aggregation: 3 consecutive M5 bars (same rule as the strategy)
grp = (np.arange(len(full)) // 3)
m15 = full.groupby(grp).agg(high=("mid_high", "max"), low=("mid_low", "min"),
                             close=("mid_close", "last"), ts=("mid_close", "size"))
m15_e9 = m15["close"].ewm(span=9, adjust=False).mean()
m15_e20 = m15["close"].ewm(span=20, adjust=False).mean()
m15_e9_prev = m15_e9.shift(1)
m15_e20_prev = m15_e20.shift(1)
m15_trend = pd.Series(0, index=m15.index)
up = (m15_e9 > m15_e20) & (m15_e9 > m15_e9_prev)
dn = (m15_e9 < m15_e20) & (m15_e9 < m15_e9_prev)
m15_trend[up] = 1
m15_trend[dn] = -1

# map M15 state onto every M5 bar of that M15 bar
m15_state = pd.DataFrame({
    "m15_trend": m15_trend,
    "m15_e9": m15_e9, "m15_e20": m15_e20,
    "m15_prev_high": m15["high"].shift(1), "m15_prev_low": m15["low"].shift(1),
    "m15_cur_high": m15["high"], "m15_cur_low": m15["low"],
})
m15_state = m15_state.reindex(np.arange(len(full))).ffill()

df = pd.DataFrame({
    "ts": ts_index, "o": o, "h": h, "l": l, "c": c,
    "bid_o": full["bid_open"], "bid_h": full["bid_high"], "bid_l": full["bid_low"], "bid_c": full["bid_close"],
    "ask_o": full["ask_open"], "ask_h": full["ask_high"], "ask_l": full["ask_low"], "ask_c": full["ask_close"],
    "spread": full["spread"], "volume": full["volume"],
    "ema9": ema9, "ema20": ema20, "ema50": ema50,
    "ema20_slope": ema20 - ema20_prev,
    "sep": (ema9 - ema20).abs(),
    "atr": atr14, "chop": chop,
})
df = pd.concat([df, m15_state], axis=1)
df["hour"] = df["ts"].dt.hour
df["dow"] = df["ts"].dt.dayofweek
df["body_ratio"] = (df["c"] - df["o"]).abs() / (df["h"] - df["l"]).replace(0, np.nan)
df["close_pos"] = (df["c"] - df["l"]) / (df["h"] - df["l"]).replace(0, np.nan)
df["bull"] = df["c"] > df["o"]
df["bear"] = df["c"] < df["o"]
df["ret3"] = df["c"].pct_change(3)
df["ret12"] = df["c"].pct_change(12)
df["day"] = df["ts"].dt.date

# touch of M5 EMA9 within the last L bars
L = 3
touch_up = pd.Series(False, index=df.index)
touch_dn = pd.Series(False, index=df.index)
for k in range(1, L + 1):
    touch_up = touch_up | (df["l"].shift(k) <= ema9.shift(k)).fillna(False)
    touch_dn = touch_dn | (df["h"].shift(k) >= ema9.shift(k)).fillna(False)
df["touch_up"] = touch_up
df["touch_dn"] = touch_dn
# touch of M15 EMA20 zone
df["touch_m15e20_up"] = df["l"] <= df["m15_e20"] + 0.30
df["touch_m15e20_dn"] = df["h"] >= df["m15_e20"] - 0.30

win = df[(df["ts"] >= WIN_START) & (df["ts"] <= WIN_END)].copy()
win = win[win["m15_trend"] != 0]
win = win[win["atr"].notna()]
print(f"window bars with M15 state: {len(win)}")


def entry_mask(family: str) -> pd.Series:
    up = win["m15_trend"] == 1
    dn = win["m15_trend"] == -1
    trend_up = (win["ema9"] > win["ema20"]) & (win["ema20_slope"] > 0)
    trend_dn = (win["ema9"] < win["ema20"]) & (win["ema20_slope"] < 0)
    if family == "m5_pb":
        return ((up & trend_up & win["bull"] & (win["c"] > win["ema9"]) & win["touch_up"]) |
                (dn & trend_dn & win["bear"] & (win["c"] < win["ema9"]) & win["touch_dn"]))
    if family == "m15_pb":
        return ((up & trend_up & win["bull"] & (win["c"] > win["ema9"]) & win["touch_m15e20_up"]) |
                (dn & trend_dn & win["bear"] & (win["c"] < win["ema9"]) & win["touch_m15e20_dn"]))
    if family == "m15_bo":
        return ((up & win["bull"] & (win["c"] > win["m15_prev_high"])) |
                (dn & win["bear"] & (win["c"] < win["m15_prev_low"])))
    if family == "bo_retest":
        # broke above the prior M15 high within the last 3 bars and now closes
        # back above that level
        broke = pd.Series(False, index=win.index)
        for k in range(0, 4):
            broke |= (win["c"].shift(k) > win["m15_prev_high"].shift(k)) & (win["m15_trend"] == 1)
        broke_dn = pd.Series(False, index=win.index)
        for k in range(0, 4):
            broke_dn |= (win["c"].shift(k) < win["m15_prev_low"].shift(k)) & (win["m15_trend"] == -1)
        return ((up & broke & win["bull"] & (win["c"] > win["m15_prev_high"])) |
                (dn & broke_dn & win["bear"] & (win["c"] < win["m15_prev_low"])))
    if family == "momentum":
        return ((up & trend_up & win["bull"] & (win["c"] > win["ema9"])) |
                (dn & trend_dn & win["bear"] & (win["c"] < win["ema9"])))
    raise ValueError(family)


def label_side(side: str, i: int, stop_s: float, target_r: float = 2.0, horizon: int = HORIZON):
    """Outcome for entering at the next bar's open with `stop_s` risk."""
    entry_i = i + 1
    if entry_i >= len(df):
        return "none", 0.0, 0
    entry = df["ask_o"].iloc[entry_i] if side == "long" else df["bid_o"].iloc[entry_i]
    stop = entry - stop_s if side == "long" else entry + stop_s
    target = entry + stop_s * target_r if side == "long" else entry - stop_s * target_r
    for j in range(entry_i, min(len(df), entry_i + horizon)):
        if side == "long":
            hit_stop = df["bid_l"].iloc[j] <= stop
            hit_tgt = df["bid_h"].iloc[j] >= target
        else:
            hit_stop = df["ask_h"].iloc[j] >= stop
            hit_tgt = df["ask_l"].iloc[j] <= target
        if hit_stop:
            return "loss", -1.0, j - entry_i
        if hit_tgt:
            return "win", target_r, j - entry_i
    last = min(len(df) - 1, entry_i + horizon - 1)
    exit_px = df["bid_c"].iloc[last] if side == "long" else df["ask_c"].iloc[last]
    r = (exit_px - entry) / stop_s if side == "long" else (entry - exit_px) / stop_s
    return "timeout", r, horizon


FAMILIES = ["m5_pb", "m15_pb", "m15_bo", "bo_retest", "momentum"]
STOPS = [1.0, 1.5, 2.0, 3.0, 4.0]

store = []
for fam in FAMILIES:
    m = entry_mask(fam)
    sub = win[m]
    idx_map = sub.index.to_series()
    for side, trend in (("long", 1), ("short", -1)):
        s = sub[sub["m15_trend"] == trend]
        for i in s.index:
            row = df.loc[i]
            for st in STOPS:
                o, r, bars = label_side(side, i, st)
                store.append({"family": fam, "i": i, "side": side, "stop": st,
                              "outcome": o, "r": r, "bars": bars,
                              "hour": row["hour"], "spread": row["spread"],
                              "atr": row["atr"], "chop": row["chop"],
                              "m15_chop": 0.0, "sep": row["sep"],
                              "body_ratio": row["body_ratio"], "close_pos": row["close_pos"],
                              "ret3": row["ret3"], "ret12": row["ret12"],
                              "volume": row["volume"], "day": row["day"],
                              "vs_ema50": row["c"] - row["ema50"],
                              "vs_ema9": row["c"] - row["ema9"],
                              "sep_signed": row["ema9"] - row["ema20"]})
res = pd.DataFrame(store)
res["day_idx"] = pd.to_datetime(res["day"]).rank(method="dense").astype(int)
res.to_parquet(ROOT / "research" / "entry_lab.parquet")
print("saved -> research/entry_lab.parquet")

print("\n=== hit rate by family x stop (M15-gated) ===")
hdr = f"{'family':>12} " + " ".join(f"{s:>11}" for s in STOPS)
print(hdr)
for fam in FAMILIES:
    cells = []
    for st in STOPS:
        s = res[(res["family"] == fam) & (res["stop"] == st)]
        s = s[s["outcome"].isin(["win", "loss"])]
        cells.append(f"{(s.outcome=='win').mean():>5.1%}/{len(s):<5}" if len(s) else f"{'-':>11}")
    print(f"{fam:>12} " + " ".join(f"{c:>11}" for c in cells))

print("\n=== same, split by direction (stop 2.0 / 3.0) ===")
for fam in FAMILIES:
    for side in ("long", "short"):
        line = f"{fam:>12} {side:>5} "
        for st in (2.0, 3.0):
            s = res[(res["family"] == fam) & (res["stop"] == st) & (res["side"] == side)]
            s = s[s["outcome"].isin(["win", "loss"])]
            line += f" stop{st}: {(s.outcome=='win').mean():>5.1%} (n={len(s):>4})"
        print(line)
