"""Feature scan: which conditions lift the +2R-before--1R hit rate on the 7-day window?

Reads research/study_candidates.parquet and reports hit rate / sample size for
single-feature buckets, then searches single + paired filters for combinations
that reach a >=50% hit rate with enough samples to still trade often.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
cand = pd.read_parquet(ROOT / "research" / "study_candidates.parquet")

# direction-aligned frame: side, outcome, pnl
rows = []
for side, trend in (("long", 1), ("short", -1)):
    sub = cand[cand["m15_trend"] == trend].copy()
    sub["side"] = side
    sub["outcome"] = sub[f"{side}_outcome"]
    sub["pnl"] = sub[f"{side}_pnl"]
    rows.append(sub)
df = pd.concat(rows, ignore_index=True)
df = df[df["outcome"].isin(["win", "loss"])].copy()
df["hit"] = (df["outcome"] == "win").astype(int)
print(f"labelled bars: {len(df)}  base hit rate: {df.hit.mean():.1%}")

# directional features
df["dist_ref_up"] = df["close"] - df["m15_ph"]      # >0 means broke above prior M15 high
df["dist_ref_dn"] = df["m15_pl"] - df["close"]      # >0 means broke below prior M15 low
df["vs_ema50"] = df["close"] - df["ema50"]
df["vs_ema9"] = df["close"] - df["ema9"]
df["vs_ema20"] = df["close"] - df["ema20"]
df["breakout_up"] = ((df["side"] == "long") & (df["dist_ref_up"] > 0)).astype(int)
df["breakout_dn"] = ((df["side"] == "short") & (df["dist_ref_dn"] > 0)).astype(int)
df["breakout"] = df["breakout_up"] | df["breakout_dn"]
df["touched"] = np_where = df.apply(
    lambda r: r["touched_up"] if r["side"] == "long" else r["touched_dn"], axis=1)
df["day"] = pd.to_datetime(df["ts"]).dt.date.astype(str)

BUCKETS = {
    "hour": list(range(24)),
    "spread": [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60],
    "atr": [0.2, 0.4, 0.6, 0.8, 1.0, 1.5],
    "chop": [30, 40, 50, 55, 60, 70, 85],
    "m15_chop": [30, 40, 50, 60, 70, 85],
    "sep": [0.1, 0.2, 0.3, 0.5, 0.8, 1.2],
    "body_ratio": [0.2, 0.35, 0.5, 0.65, 0.8],
    "close_pos": [0.2, 0.4, 0.6, 0.8],
    "ret3": [-0.0015, -0.0008, 0.0000, 0.0008, 0.0015],
    "ret12": [-0.003, -0.0015, 0.0, 0.0015, 0.003],
    "day_pos": [0.2, 0.4, 0.6, 0.8],
    "volume": [0.2, 0.3, 0.4, 0.5, 0.6, 0.8],
    "dist_ref_up": [0.0, 0.3, 0.6, 1.0],
    "dist_ref_dn": [0.0, 0.3, 0.6, 1.0],
    "vs_ema50": [-2.0, -1.0, 0.0, 1.0, 2.0],
    "vs_ema9": [-1.0, -0.5, 0.0, 0.5, 1.0],
}


def bucket_stats(col: str, edges: list[float]) -> pd.DataFrame:
    b = pd.cut(df[col], edges, include_lowest=True)
    g = df.groupby(b, observed=True)["hit"].agg(["size", "mean"])
    return g


print("\n================ SINGLE FEATURE BUCKETS ================")
for col, edges in BUCKETS.items():
    if col == "hour":
        g = df.groupby("hour")["hit"].agg(["size", "mean"])
    else:
        g = bucket_stats(col, edges)
    best = g[g["size"] >= 25].sort_values("mean", ascending=False)
    if len(best) == 0:
        continue
    line = " | ".join(f"{idx}: {r['mean']:.0%} (n={int(r['size'])})" for idx, r in best.head(4).iterrows())
    print(f"{col:>14}: {line}")

print("\n================ FLAG FILTERS ================")
for name, mask in [
    ("breakout", df["breakout"] == 1),
    ("not breakout", df["breakout"] == 0),
    ("touched", df["touched"] == 1),
    ("not touched", df["touched"] == 0),
    ("m15_chop<=50", df["m15_chop"] <= 50),
    ("m15_chop>50", df["m15_chop"] > 50),
    ("chop<=50", df["chop"] <= 50),
    ("body>=0.5", df["body_ratio"] >= 0.5),
    ("close_pos>=0.7", df["close_pos"] >= 0.7),
    ("ret12>0", df["ret12"] > 0),
    ("spread<=0.4", df["spread"] <= 0.4),
    ("vs_ema50>0", df["vs_ema50"] > 0),
]:
    m = mask
    print(f"{name:>16}: n={int(m.sum()):>4} hit={df.loc[m,'hit'].mean():.1%}")

# ---------------- paired filter search ----------------
CANDIDATES: list[tuple[str, object]] = [
    ("breakout", df["breakout"] == 1),
    ("touched", df["touched"] == 1),
    ("body>=0.5", df["body_ratio"] >= 0.5),
    ("body>=0.35", df["body_ratio"] >= 0.35),
    ("close_pos>=0.7", df["close_pos"] >= 0.7),
    ("close_pos<=0.3", df["close_pos"] <= 0.3),
    ("m15_chop<=50", df["m15_chop"] <= 50),
    ("m15_chop<=60", df["m15_chop"] <= 60),
    ("chop<=50", df["chop"] <= 50),
    ("chop>=50", df["chop"] >= 50),
    ("sep>=0.5", df["sep"] >= 0.5),
    ("sep<=0.3", df["sep"] <= 0.3),
    ("atr>=0.6", df["atr"] >= 0.6),
    ("atr<=0.6", df["atr"] <= 0.6),
    ("ret3>0", df["ret3"] > 0),
    ("ret12>0", df["ret12"] > 0),
    ("ret12<0", df["ret12"] < 0),
    ("spread<=0.40", df["spread"] <= 0.40),
    ("spread<=0.45", df["spread"] <= 0.45),
    ("spread<=0.50", df["spread"] <= 0.50),
    ("spread>0.50", df["spread"] > 0.50),
    ("vs_ema50>0", df["vs_ema50"] > 0),
    ("vs_ema50<0", df["vs_ema50"] < 0),
    ("day_pos<0.5", df["day_pos"] < 0.5),
    ("day_pos>0.5", df["day_pos"] > 0.5),
    ("volume>=0.4", df["volume"] >= 0.4),
    ("hour>=10", df["hour"] >= 10),
    ("hour<=20", df["hour"] <= 20),
    ("hour>=12&<=20", (df["hour"] >= 12) & (df["hour"] <= 20)),
    ("hour>=13&<=19", (df["hour"] >= 13) & (df["hour"] <= 19)),
]

print("\n================ PAIRS (hit>=45%, n>=40) ================")
rows = []
for (n1, m1), (n2, m2) in itertools.combinations(CANDIDATES, 2):
    mask = m1 & m2
    n = int(mask.sum())
    if n < 40:
        continue
    hit = df.loc[mask, "hit"].mean()
    if hit >= 0.45:
        rows.append((hit, n, f"{n1} & {n2}"))
rows.sort(key=lambda r: (-r[0], -r[1]))
for hit, n, name in rows[:30]:
    print(f"  hit={hit:6.1%} n={n:>4}  {name}")

print("\n================ TRIPLES (hit>=50%, n>=40) ================")
triples = []
for combo in itertools.combinations(CANDIDATES, 3):
    mask = combo[0][1] & combo[1][1] & combo[2][1]
    n = int(mask.sum())
    if n < 40:
        continue
    hit = df.loc[mask, "hit"].mean()
    if hit >= 0.50:
        triples.append((hit, n, " & ".join(c[0] for c in combo)))
triples.sort(key=lambda r: (-r[0], -r[1]))
for hit, n, name in triples[:25]:
    print(f"  hit={hit:6.1%} n={n:>4}  {name}")
print(f"\ntriples meeting bar: {len(triples)}")
