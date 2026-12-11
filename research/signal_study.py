"""Signal-label study on the FIRST 7 TRADING DAYS ONLY (2026-11-02..11-10).

Drives the real v1.3 strategy so the indicator state is faithful, then labels
every bar with the outcome of a hypothetical 1:2 R:R trade entered at the
next bar's open (real bid/ask, conservative stop-first tie-break).

Output: research/study_candidates.parquet with one row per candidate bar.

Usage:
    python research/signal_study.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from core.market_data import MarketDataEngine  # noqa: E402
from core.event_engine import EventEngine  # noqa: E402
from core.portfolio import Portfolio  # noqa: E402
from strategies.base_strategy import Candle  # noqa: E402
from strategies.ema9_20_chop_strategy import EMA9_20_CHOPScalpStrategy  # noqa: E402

START = datetime(2026, 11, 2, 0, 0)
END = datetime(2026, 11, 10, 23, 59)
STOP_S = 2.0          # risk distance used for the label
TARGET_R = 2.0        # R:R = 1:2
HORIZON = 48          # bars (4 hours) before the trade is abandoned

md = MarketDataEngine("GOLD_LAB/config/settings.yaml")
df = md.load_data()
_df_start = pd.Timestamp(START, tz="UTC")
_df_end = pd.Timestamp(END, tz="UTC")
df = df[(df.index >= _df_start) & (df.index <= _df_end)].copy()
print(f"bars in window: {len(df)}  {df.index[0]} .. {df.index[-1]}")

config = {
    "name": "study", "symbol": "XAUUSD", "timeframe": "M5",
    "ema9_len": 9, "ema20_len": 20, "ema50_len": 50, "chop_len": 14,
    "fixed_lot": 0.01, "hf_scalp": True, "hf_entry_style": "m15_combo",
    "use_m15_confirm": True, "m15_confirm_mode": "trend", "m15_min_trend_sep": 0.0,
    "max_trades_per_day": 15, "min_candles_between_trades": 0, "min_separation": 0.0,
    "chop_max_for_entry": 100.0, "min_atr": 0.0, "stretch_threshold": 100.0,
    "atr_stop_mult": 0.5, "pullback_lookback": 3,
    "hf_session_start": 0, "hf_session_end": 24, "use_htf_filter": False,
    "adaptive_rr": False, "risk_reward": 2.0, "daily_loss_limit": 100,
    "max_sl_distance": 4.0, "sl_buffer_ema20": 1.5,
}
strat = EMA9_20_CHOPScalpStrategy(config, EventEngine(), Portfolio(initial_balance=1000.0))
strat.on_start()

rows = []
times = list(df.index)
n = len(df)

for i in range(n):
    r = df.iloc[i]
    c = Candle(
        symbol="XAUUSD", timeframe="M5", timestamp=times[i],
        open=float(r.mid_open), high=float(r.mid_high), low=float(r.mid_low),
        close=float(r.mid_close), volume=float(r.volume),
    )
    strat.on_candle(c, [])

    if i + 1 >= n:
        continue
    if strat._ema9 is None or strat._ema20 is None or strat._ema50 is None:
        continue
    if not strat._m15_ready:
        continue

    rng = c.high - c.low
    body = abs(c.close - c.open)
    body_ratio = body / rng if rng > 0 else 0.0
    close_pos = (c.close - c.low) / rng if rng > 0 else 0.5

    # lookback stats
    closes = df["mid_close"].iloc[max(0, i - 12):i + 1]
    ret3 = (c.close / df["mid_close"].iloc[max(0, i - 3)] - 1.0) if i >= 3 else 0.0
    ret12 = (c.close / closes.iloc[0] - 1.0) if len(closes) > 1 else 0.0
    ema9_hist = list(strat._ema9_history)
    touched_up = any(df["mid_low"].iloc[i - k] <= ema9_hist[-k - 1] for k in range(1, 4) if i - k >= 0 and len(ema9_hist) > k + 1)
    touched_dn = any(df["mid_high"].iloc[i - k] >= ema9_hist[-k - 1] for k in range(1, 4) if i - k >= 0 and len(ema9_hist) > k + 1)

    ref = strat._m15_breakout_ref
    ph = ref[0] if ref else float("nan")
    pl = ref[1] if ref else float("nan")

    day_start = df[df.index.date == times[i].date()]
    day_pos = (c.close - day_start["mid_low"].min()) / max(1e-9, day_start["mid_high"].max() - day_start["mid_low"].min())

    rows.append({
        "i": i, "ts": times[i], "hour": times[i].hour, "dow": times[i].dayofweek,
        "close": c.close, "open": c.open, "high": c.high, "low": c.low,
        "spread": float(r.spread), "volume": float(r.volume),
        "ema9": strat._ema9, "ema20": strat._ema20, "ema50": strat._ema50,
        "ema20_slope": strat.ema_state.ema20_slope,
        "sep": abs(strat._ema9 - strat._ema20),
        "chop": strat.chop_state.value,
        "atr": strat._atr(),
        "m15_trend": strat._m15_trend,
        "m15_chop": strat._m15_chop,
        "m15_ph": ph, "m15_pl": pl,
        "body_ratio": body_ratio, "close_pos": close_pos,
        "ret3": ret3, "ret12": ret12,
        "touched_up": touched_up, "touched_dn": touched_dn,
        "day_pos": day_pos,
        "prev_close": float(df["mid_close"].iloc[i - 1]) if i >= 1 else float("nan"),
    })

cand = pd.DataFrame(rows)
print(f"candidate bars: {len(cand)}")


def label(side: str, i: int, stop_s: float = STOP_S, target_r: float = TARGET_R,
          horizon: int = HORIZON) -> tuple[str, float, int]:
    """Outcome of entering at the next bar's open with stop_s risk, target_r R."""
    entry_i = i + 1
    if entry_i >= n:
        return "none", 0.0, 0
    entry = df["ask_open"].iloc[entry_i] if side == "long" else df["bid_open"].iloc[entry_i]
    stop = entry - stop_s if side == "long" else entry + stop_s
    target = entry + stop_s * target_r if side == "long" else entry - stop_s * target_r
    for j in range(entry_i, min(n, entry_i + horizon)):
        if side == "long":
            hit_stop = df["bid_low"].iloc[j] <= stop
            hit_tgt = df["bid_high"].iloc[j] >= target
        else:
            hit_stop = df["ask_high"].iloc[j] >= stop
            hit_tgt = df["ask_low"].iloc[j] <= target
        if hit_stop:                      # conservative: stop first on ties
            return "loss", stop - entry if side == "long" else entry - stop, j - entry_i
        if hit_tgt:
            return "win", target - entry if side == "long" else entry - target, j - entry_i
    # timeout: mark-to-close
    last = min(n - 1, entry_i + horizon - 1)
    exit_px = df["bid_close"].iloc[last] if side == "long" else df["ask_close"].iloc[last]
    return "timeout", exit_px - entry if side == "long" else entry - exit_px, horizon


for side in ("long", "short"):
    outcomes = [label(side, int(i)) for i in cand["i"]]
    cand[f"{side}_outcome"] = [o[0] for o in outcomes]
    cand[f"{side}_pnl"] = [o[1] for o in outcomes]
    cand[f"{side}_bars"] = [o[2] for o in outcomes]

cand.to_parquet(ROOT / "research" / "study_candidates.parquet")
print("saved -> research/study_candidates.parquet")

for side in ("long", "short"):
    sub = cand[cand["m15_trend"] == (1 if side == "long" else -1)]
    vc = sub[f"{side}_outcome"].value_counts()
    wins = vc.get("win", 0)
    tot = len(sub)
    print(f"{side:>5} (M15-aligned): n={tot:>4} win={wins:>3} ({wins/max(1,tot):.1%}) "
          f"loss={vc.get('loss',0):>3} timeout={vc.get('timeout',0):>3}")
