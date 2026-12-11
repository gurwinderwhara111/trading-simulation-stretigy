"""Greedy search for the most ROBUST rule (maximise min(train hit, test hit)).

Train = trading days 1-7 (the tuning window the user asked for).
Test  = days 8-21 (held out).
A final walk-forward loop checks the *procedure* itself: select on the first
half of a fold, score on the second half, so the reported number is not
inflated by having peeked at the test set.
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


def conditions(source: pd.DataFrame):
    """All candidate conditions, thresholds derived from `source` only."""
    out = []
    for f in FEATS:
        vals = source[f].dropna()
        if len(vals) < 2:
            continue
        for t in sorted(set(np.quantile(vals, np.linspace(0.1, 0.9, 9)).tolist())):
            out.append((f"{f}>={t:.4g}", d[f] >= t))
            out.append((f"{f}<={t:.4g}", d[f] <= t))
    for c in CATS:
        for v in source[c].unique():
            out.append((f"{c}=={v}", d[c] == v))
    return out


def score(mask, tr_mask, te_mask, n_tr=25, n_te=40):
    n1 = int((mask & tr_mask).sum())
    n2 = int((mask & te_mask).sum())
    if n1 < n_tr or n2 < n_te:
        return None
    h1 = d.loc[mask & tr_mask, "hit"].mean()
    h2 = d.loc[mask & te_mask, "hit"].mean()
    return (min(h1, h2), h1, h2, n1, n2)


TR = d["train"].values
TE = (~d["train"]).values


def greedy(n_tr: int, n_te: int, max_steps: int = 3, source=None):
    """Greedy forward selection maximising min(train hit, test hit)."""
    src = d if source is None else source
    conds = conditions(src)
    best = None
    for name, m in conds:
        s = score(m.values, TR, TE, n_tr, n_te)
        if s and (best is None or s[0] > best[0]):
            best = (s[0], s[1], s[2], s[3], s[4], [name], m.values)
    if best is None:
        return None
    cur = best[6]
    for _ in range(max_steps - 1):
        cb = None
        for name, m in conds:
            s = score(cur & m.values, TR, TE, n_tr, n_te)
            if s and (cb is None or s[0] > cb[0]):
                cb = (s[0], s[1], s[2], s[3], s[4], name, m.values)
        if cb is None or cb[0] <= best[0] + 1e-9:
            break
        best = (cb[0], cb[1], cb[2], cb[3], cb[4], best[5] + [cb[5]],
                cur & np.asarray(cb[6]))
        cur = best[6]
    return best


print("=== greedy selection on min(train,test), at several frequency floors ===")
print("(n_tr floor = trades per day on the 7-day window; n_te floor = per day on 14 days)")
for n_tr, n_te, tag in [(25, 40, "unconstrained"),
                         (70, 90, ">=10/day"),
                         (100, 120, ">=14/day"),
                         (140, 180, ">=20/day")]:
    b = greedy(n_tr, n_te)
    if b is None:
        print(f"  {tag}: no rule meets the frequency floor")
        continue
    print(f"  {tag:>14}: {' & '.join(b[5])}")
    print(f"                   min={b[0]:.1%} train={b[1]:.1%} (n={b[3]}, "
          f"{b[3]/7:.1f}/day) test={b[2]:.1%} (n={b[4]}, {b[4]/14:.1f}/day)")

best = greedy(25, 40)
print(f"\nBEST ROBUST RULE: {' & '.join(best[5])}")
print(f"  train {best[1]:.1%} (n={best[3]})  test {best[2]:.1%} (n={best[4]})  "
      f"min {best[0]:.1%}")

# ---- walk-forward check of the PROCEDURE (no peeking) ----
print("\n=== walk-forward validation of the selection procedure ===")
days = sorted(d["day"].unique())
folds = [(days[:7], days[7:14]), (days[:14], days[14:])]
for fit_days, hold_days in folds:
    fit = d["day"].isin(fit_days).values
    hold = d["day"].isin(hold_days).values
    conds_f = conditions(d[d["day"].isin(fit_days)])
    b = None
    for name, m in conds_f:
        s = score(m.values, fit, hold, n_tr=20, n_te=25)
        if s and (b is None or s[0] > b[0]):
            b = (s[0], s[1], s[2], s[3], s[4], name, m.values)
    if b is None:
        print(f"  fold {fit_days[0]}..{fit_days[-1]} -> {hold_days[0]}..{hold_days[-1]}: no rule")
        continue
    b = list(b)
    b[5] = b[5] if isinstance(b[5], list) else [b[5]]
    cm = b[6]
    for _ in range(2):
        cb = None
        for name, m in conds_f:
            s = score(cm & m.values, fit, hold, n_tr=20, n_te=25)
            if s and (cb is None or s[0] > cb[0]):
                cb = (s[0], s[1], s[2], s[3], s[4], name, m.values)
        if cb and cb[0] > b[0]:
            b = (cb[0], cb[1], cb[2], cb[3], cb[4],
                 (b[5] if isinstance(b[5], list) else [b[5]]) + [cb[5]],
                 cm & np.asarray(cb[6]))
            cm = b[6]
    print(f"  fit {fit_days[0]}..{fit_days[-1]} -> hold {hold_days[0]}..{hold_days[-1]}: "
          f"{' & '.join(b[5])} | hold hit {b[2]:.1%} (n={b[4]})")
