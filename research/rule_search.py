"""Exhaustive rule search for a >=50% hit rate at 1:2 R:R (7-day window).

Searches thresholds of every available feature, then pairs, then a small
decision tree, and reports the best subsets together with their sample size
and a Wilson confidence interval so over-fitting is visible.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")

lab = pd.read_parquet(ROOT / "research" / "entry_lab.parquet")
STOP = 3.0
d = lab[lab["stop"] == STOP].drop_duplicates(subset=["family", "i", "side"]).copy()
d = d[d["outcome"].isin(["win", "loss"])]
d["hit"] = (d["outcome"] == "win").astype(int)

print(f"pooled labelled candidates: {len(d)}  base hit {d.hit.mean():.1%}")
for fam, g in d.groupby("family"):
    print(f"   {fam:>10}: n={len(g):>4} hit={g.hit.mean():.1%}")

FEATS = ["hour", "spread", "atr", "chop", "sep", "body_ratio", "close_pos",
         "ret3", "ret12", "volume", "vs_ema50", "vs_ema9"]
CAT = ["side", "family", "day"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def scan(mask: pd.Series, label: str, min_n: int = 30, out=None):
    n = int(mask.sum())
    if n < min_n:
        return None
    k = int(d.loc[mask, "hit"].sum())
    hit = k / n
    lo, hi = wilson(k, n)
    rec = (hit, n, lo, hi, label)
    if out is not None:
        out.append(rec)
    return rec


# ---------- 1. single numeric thresholds ----------
print("\n=== single numeric thresholds (n>=30) ===")
singles = []
for f in FEATS:
    vals = d[f].dropna().unique()
    if len(vals) < 2:
        continue
    qs = np.quantile(d[f].dropna(), np.linspace(0.1, 0.9, 9))
    for t in sorted(set(qs.tolist())):
        scan(d[f] >= t, f"{f} >= {t:.4g}", 30, singles)
        scan(d[f] <= t, f"{f} <= {t:.4g}", 30, singles)
for c in CAT:
    for v in d[c].unique():
        scan(d[c] == v, f"{c} == {v}", 30, singles)
singles.sort(key=lambda r: (-r[0], -r[1]))
for hit, n, lo, hi, lab_ in singles[:20]:
    print(f"  hit={hit:6.1%} n={n:>4} CI[{lo:.0%},{hi:.0%}]  {lab_}")

# ---------- 2. pairs ----------
print("\n=== pairs of numeric thresholds (n>=30) ===")
pairs = []
thr_lists = {}
for f in FEATS:
    vals = d[f].dropna()
    if len(vals) < 2:
        continue
    qs = sorted(set(np.quantile(vals, np.linspace(0.1, 0.9, 9)).tolist()))
    thr_lists[f] = qs
for f1, f2 in itertools.combinations(thr_lists, 2):
    for t1 in thr_lists[f1]:
        m1 = d[f1] >= t1
        for t2 in thr_lists[f2]:
            m = m1 & (d[f2] >= t2)
            scan(m, f"{f1}>={t1:.4g} & {f2}>={t2:.4g}", 30, pairs)
            m = m1 & (d[f2] <= t2)
            scan(m, f"{f1}>={t1:.4g} & {f2}<={t2:.4g}", 30, pairs)
for c in CAT:
    for v in d[c].unique():
        base = d[c] == v
        for f in FEATS:
            vals = d.loc[base, f].dropna()
            if len(vals) < 2:
                continue
            for t in np.quantile(vals, np.linspace(0.15, 0.85, 7)):
                scan(base & (d[f] >= t), f"{c}=={v} & {f}>={t:.4g}", 30, pairs)
                scan(base & (d[f] <= t), f"{c}=={v} & {f}<={t:.4g}", 30, pairs)
pairs.sort(key=lambda r: (-r[0], -r[1]))
for hit, n, lo, hi, lab_ in pairs[:25]:
    print(f"  hit={hit:6.1%} n={n:>4} CI[{lo:.0%},{hi:.0%}]  {lab_}")

# ---------- 3. greedy depth-3 tree on the best single ----------
print("\n=== greedy tree (depth 3, min_leaf 15) ===")
leaf_mask = pd.Series(True, index=d.index)
path = []
for depth in range(3):
    best = None
    for f in FEATS:
        vals = d.loc[leaf_mask, f].dropna()
        if len(vals) < 2:
            continue
        for t in sorted(set(np.quantile(vals, np.linspace(0.1, 0.9, 9)).tolist())):
            for op in (">=", "<="):
                m = leaf_mask & ((d[f] >= t) if op == ">=" else (d[f] <= t))
                n = int(m.sum())
                if n < 15:
                    continue
                hit = d.loc[m, "hit"].mean()
                # penalise small samples: require n>=20 for a split
                if n < 20:
                    continue
                score = hit - 0.02 * (1 - n / len(d))
                if best is None or score > best[0]:
                    best = (score, f, op, t, m, hit, n)
    if best is None:
        break
    _, f, op, t, m, hit, n = best
    path.append(f"{f} {op} {t:.4g}")
    leaf_mask = m
    print(f"  depth {depth+1}: {path}  -> n={n} hit={hit:.1%}")

# ---------- 4. side x family x hour matrix ----------
print("\n=== side x family x hour (n>=15) ===")
best_cells = []
for (side, fam), g in d.groupby(["side", "family"]):
    for h, gg in g.groupby("hour"):
        if len(gg) < 15:
            continue
        best_cells.append((gg.hit.mean(), len(gg), f"{side}/{fam}/hour{h}"))
best_cells.sort(key=lambda r: (-r[0], -r[1]))
for hit, n, lab_ in best_cells[:15]:
    print(f"  hit={hit:6.1%} n={n:>4}  {lab_}")

print("\n=== day x family ===")
for (day, fam), g in d.groupby(["day", "family"]):
    if len(g) >= 15:
        print(f"  {day} {fam:>10}: n={len(g):>3} hit={g.hit.mean():.1%}")
