"""Validate the candidate rules: tune on trading days 1-7, test on days 8-21.

The rule search only ever looks at the first 7 trading days; this script
reports how the same rules behave on the 14 unseen days.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")

lab = pd.read_parquet(ROOT / "research" / "entry_lab.parquet")
TRAIN_DAYS = [f"2026-11-{d:02d}" for d in (2, 3, 4, 5, 6, 9, 10)]
STOP = 3.0

d = lab[lab["stop"] == STOP].drop_duplicates(subset=["family", "i", "side"]).copy()
d = d[d["outcome"].isin(["win", "loss"])]
d["hit"] = (d["outcome"] == "win").astype(int)
d["day"] = d["day"].astype(str)
d["train"] = d["day"].isin(TRAIN_DAYS)

tr = d[d["train"]]
te = d[~d["train"]]


def show(label, mask, min_train=20, min_test=20):
    m_tr = mask(d[d["train"]])
    m_te = mask(d[~d["train"]])
    n1, k1 = int(m_tr.sum()), int(d[d["train"]].loc[m_tr, "hit"].sum())
    n2, k2 = int(m_te.sum()), int(d[~d["train"]].loc[m_te, "hit"].sum())
    h1 = k1 / n1 if n1 else 0.0
    h2 = k2 / n2 if n2 else 0.0
    flag = ""
    if n1 >= min_train and n2 >= min_test:
        flag = "  <-- OOS OK" if h2 >= 0.45 else "  <-- OOS FAILS"
    print(f"{label:>44} | train {h1:5.1%} n={n1:>4} | test {h2:5.1%} n={n2:>4}{flag}")


print("=== baseline (no filter) ===")
show("ALL", lambda x: x.index == x.index)
for fam in sorted(d["family"].unique()):
    show(f"family={fam}", lambda x, f=fam: x["family"] == f)
for side in ("long", "short"):
    show(f"side={side}", lambda x, s=side: x["side"] == s)

print("\n=== body_ratio threshold sweep (pooled) ===")
for t in [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.84, 0.88, 0.92]:
    show(f"body_ratio>={t}", lambda x, t=t: x["body_ratio"] >= t)

print("\n=== body_ratio x family ===")
for fam in sorted(d["family"].unique()):
    for t in [0.7, 0.8, 0.84, 0.9]:
        show(f"{fam} & body>={t}",
             lambda x, f=fam, t=t: (x["family"] == f) & (x["body_ratio"] >= t))

print("\n=== body_ratio x side ===")
for side in ("long", "short"):
    for t in [0.7, 0.8, 0.84, 0.9]:
        show(f"{side} & body>={t}",
             lambda x, s=side, t=t: (x["side"] == s) & (x["body_ratio"] >= t))

print("\n=== body_ratio + second filter ===")
for t in [0.7, 0.8, 0.84]:
    show(f"body>={t} & close_pos>=0.8",
         lambda x, t=t: (x["body_ratio"] >= t) & (x["close_pos"] >= 0.8))
    show(f"body>={t} & ret3>0",
         lambda x, t=t: (x["body_ratio"] >= t) & (x["ret3"] > 0))
    show(f"body>={t} & vs_ema50>0",
         lambda x, t=t: (x["body_ratio"] >= t) & (x["vs_ema50"] > 0))
    show(f"body>={t} & sep>=0.3",
         lambda x, t=t: (x["body_ratio"] >= t) & (x["sep"] >= 0.3))
    show(f"body>={t} & atr>=0.5",
         lambda x, t=t: (x["body_ratio"] >= t) & (x["atr"] >= 0.5))
    show(f"body>={t} & chop<=70",
         lambda x, t=t: (x["body_ratio"] >= t) & (x["chop"] <= 70))
    show(f"body>={t} & spread<=0.55",
         lambda x, t=t: (x["body_ratio"] >= t) & (x["spread"] <= 0.55))
    show(f"body>={t} & hour 8-20",
         lambda x, t=t: (x["body_ratio"] >= t) & (x["hour"] >= 8) & (x["hour"] <= 20))

print("\n=== monotone check: hit rate by body_ratio bucket (train vs test) ===")
edges = [0, 0.4, 0.55, 0.65, 0.75, 0.84, 0.92, 1.01]
d["b_bucket"] = pd.cut(d["body_ratio"], edges, include_lowest=True)
for b, g in d.groupby("b_bucket", observed=True):
    gtr = g[g["train"]]
    gte = g[~g["train"]]
    h1 = gtr.hit.mean() if len(gtr) else float("nan")
    h2 = gte.hit.mean() if len(gte) else float("nan")
    print(f"  body {str(b):>16}: train {h1:5.1%} n={len(gtr):>4} | test {h2:5.1%} n={len(gte):>4}")
