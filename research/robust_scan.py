"""Robustness scan: rules that hold up on BOTH the first 7 days and days 8-21.

Scores every single-feature / pair rule by the WEAKER of its train and test
hit rates, so that a rule only ranks highly if the effect is not a
first-week artefact.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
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

FEATS = ["hour", "spread", "atr", "chop", "sep", "body_ratio", "close_pos",
         "ret3", "ret12", "volume", "vs_ema50", "vs_ema9"]
CATS = ["side", "family"]


def evaluate(mask_tr, mask_te):
    n1 = int(mask_tr.sum()); n2 = int(mask_te.sum())
    if n1 < 25 or n2 < 40:
        return None
    h1 = d.loc[mask_tr, "hit"].mean()
    h2 = d.loc[mask_te, "hit"].mean()
    return (min(h1, h2), h1, h2, n1, n2)


rules = []
tr_all = d["train"].values
te_all = (~d["train"]).values
dtr = d[d["train"]]
for f in FEATS:
    # thresholds are derived from the TRAIN half only
    vals = dtr[f].dropna()
    if len(vals) < 2:
        continue
    for t in sorted(set(np.quantile(vals, np.linspace(0.1, 0.9, 9)).tolist())):
        for op in (">=", "<="):
            m = (d[f] >= t).values if op == ">=" else (d[f] <= t).values
            r = evaluate(m & tr_all, m & te_all)
            if r:
                rules.append((r[0], r[1], r[2], r[3], r[4], f"{f} {op} {t:.4g}"))
for c in CATS:
    for v in dtr[c].unique():
        m = (d[c] == v).values
        r = evaluate(m & tr_all, m & te_all)
        if r:
            rules.append((r[0], r[1], r[2], r[3], r[4], f"{c} == {v}"))

# pairs: numeric threshold x categorical
for c in CATS:
    for v in dtr[c].unique():
        base = (d[c] == v).values
        for f in FEATS:
            vals = d.loc[base & tr_all, f].dropna()
            if len(vals) < 2:
                continue
            for t in np.quantile(vals, np.linspace(0.15, 0.85, 7)):
                for op in (">=", "<="):
                    m2 = (d[f] >= t).values if op == ">=" else (d[f] <= t).values
                    m = base & m2
                    r = evaluate(m & tr_all, m & te_all)
                    if r:
                        rules.append((r[0], r[1], r[2], r[3], r[4], f"{c}=={v} & {f} {op} {t:.4g}"))

# pairs of numeric thresholds (train-derived)
thr = {}
for f in FEATS:
    vals = dtr[f].dropna()
    if len(vals) >= 2:
        thr[f] = sorted(set(np.quantile(vals, np.linspace(0.15, 0.85, 7)).tolist()))
for f1, f2 in itertools.combinations(thr, 2):
    for t1 in thr[f1]:
        m1 = (d[f1] >= t1).values
        for t2 in thr[f2]:
            for op2 in (">=", "<="):
                m2 = (d[f2] >= t2).values if op2 == ">=" else (d[f2] <= t2).values
                m = m1 & m2
                r = evaluate(m & tr_all, m & te_all)
                if r:
                    rules.append((r[0], r[1], r[2], r[3], r[4], f"{f1}>={t1:.4g} & {f2}{op2}{t2:.4g}"))

rules.sort(key=lambda r: (-r[0], -r[3]))
print("=== most ROBUST rules (ranked by the weaker of train/test hit rate) ===")
print(f"{'min':>6} {'train':>6} {'test':>6} {'n_tr':>5} {'n_te':>5}  rule")
for mn, h1, h2, n1, n2, name in rules[:25]:
    print(f"{mn:>6.1%} {h1:>6.1%} {h2:>6.1%} {n1:>5} {n2:>5}  {name}")

print("\n=== rules with train >= 50% (the user's target) and their OOS fate ===")
best_train = sorted([r for r in rules if r[1] >= 0.50], key=lambda r: (-r[1], -r[3]))
for mn, h1, h2, n1, n2, name in best_train[:20]:
    print(f"  train {h1:6.1%} n={n1:>4} | OOS {h2:6.1%} n={n2:>4}   {name}")

print(f"\ntotal rules evaluated: {len(rules)}")
print(f"rules with train>=50%: {len(best_train)}")
print(f"rules with train>=50% AND test>=50%: "
      f"{sum(1 for r in best_train if r[2] >= 0.50)}")
print(f"rules with train>=50% AND test>=45%: "
      f"{sum(1 for r in best_train if r[2] >= 0.45)}")
print(f"rules with train>=50% AND test>=40%: "
      f"{sum(1 for r in best_train if r[2] >= 0.40)}")
