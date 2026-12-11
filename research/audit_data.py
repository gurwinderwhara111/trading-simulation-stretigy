"""Audit the November 2026 feed: spread and candle range by hour.

The 2026 gold-scalping literature says the cheapest hours to scalp are
13:00-15:00 GMT (spread is ~1.9% of the M5 candle range) and the worst are
04:00 / 20:00 / 22:00 GMT (4%+). This measures the same thing on OUR feed,
which has a much wider average spread ($0.51 vs their $0.17).

Usage: python research/audit_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")

bid = pd.read_csv(ROOT / "GOLD_LAB/data/raw/xauusd_m5_bid.csv")
ask = pd.read_csv(ROOT / "GOLD_LAB/data/raw/xauusd_m5_ask.csv")

bid["ts"] = pd.to_datetime(bid["timestamp"], unit="ms", utc=True)
ask["ts"] = pd.to_datetime(ask["timestamp"], unit="ms", utc=True)
m = bid.merge(ask, on="ts", suffixes=("_b", "_a"))

m["spread"] = m["close_a"] - m["close_b"]
m["range"] = m["high_b"] - m["low_b"]
m["body"] = (m["close_b"] - m["open_b"]).abs()
m["hour"] = m["ts"].dt.hour
m["date"] = m["ts"].dt.date

print(f"bars={len(m)}  {m['ts'].min()} -> {m['ts'].max()}")
print(f"spread: mean={m['spread'].mean():.4f} median={m['spread'].median():.4f} "
      f"min={m['spread'].min():.4f} max={m['spread'].max():.4f} "
      f"p10={m['spread'].quantile(.1):.4f} p90={m['spread'].quantile(.9):.4f}")
print(f"M5 range: mean={m['range'].mean():.3f} median={m['range'].median():.3f} "
      f"p90={m['range'].quantile(.9):.3f}")
print(f"body/range mean={ (m['body']/m['range'].replace(0, pd.NA)).mean():.3f}")

print("\n=== BY HOUR (UTC) ===")
g = m.groupby("hour").agg(
    bars=("spread", "size"),
    spread=("spread", "mean"),
    sprd_med=("spread", "median"),
    sprd_p90=("spread", lambda s: s.quantile(.9)),
    rng=("range", "mean"),
    rng_med=("range", "median"),
)
g["sprd_pct_rng"] = g["spread"] / g["rng"] * 100
print(g.round(3).to_string())

print("\n=== BY DAY ===")
d = m.groupby("date").agg(bars=("spread", "size"), spread=("spread", "mean"),
                           rng=("range", "mean"), first=("ts", "min"),
                           last=("ts", "max"))
print(d.round(3).to_string())

print("\n=== TRADING SESSION (continuous UTC) ===")
m["sess"] = pd.cut(
    m["hour"],
    bins=[-1, 5, 11, 15, 19, 23],
    labels=["00-06 Asia/quiet", "06-12 London", "12-16 NY overlap",
            "16-20 late NY", "20-24 rollover"],
)
s = m.groupby("sess", observed=True).agg(bars=("spread", "size"), spread=("spread", "mean"),
                                         rng=("range", "mean"))
s["sprd_pct_rng"] = s["spread"] / s["rng"] * 100
print(s.round(3).to_string())

# how much of the day does the market actually move?
print("\n=== DAILY RANGE (bid high-low) ===")
dr = m.groupby("date").agg(hi=("high_b", "max"), lo=("low_b", "min"))
dr["range"] = dr["hi"] - dr["lo"]
print(dr.round(2).to_string())
print(f"median daily range = {dr['range'].median():.2f}")
