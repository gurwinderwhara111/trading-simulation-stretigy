"""LAB2 - fast, vectorised, multi-family, multi-R:R strategy lab.

Why this exists
---------------
LAB1 (`entry_lab.py`) searched for a >=50% hit rate at a FIXED 1:2 R:R with
stops of $1-4. That regime is mathematically capped: for a driftless process
P(+2R before -1R) = 1/3, and a $0.51 spread against a $2 stop eats 25% of the
risk. The 2026 gold-scalping literature (goldscalpers.com, tested on 62,894
M5 bars) shows the realistic setup is a ~$8 stop and a 1.2-1.5R target - and
even that system tested at a profit factor of 1.03 (breakeven).

So this lab sweeps:
  * R:R from 0.8 to 2.0 (a 1:1.25 target is what makes 60% attainable)
  * stops from $3 to $12 (spread-aware: $0.51 spread needs a wide stop)
  * 10 NEW entry families with different indicators
  * session / hour filters
  * and scores every combination on the 7-day tuning window AND the held-out
    14 days, so an in-sample-only "winner" is immediately visible.

Execution model (mirrors the engine):
  * signals are computed on MID prices (indicators)
  * LONG entries fill at the next bar's ASK open, exits at BID
  * SHORT entries fill at the next bar's BID open, exits at ASK
  * if a bar touches BOTH the stop and the target, the STOP wins (conservative)
  * adverse slippage is added to the entry price
  * one position at a time: a new signal is skipped while a trade is open

Usage:
    python research/lab2.py scan            # full sweep, writes lab2_scan.csv
    python research/lab2.py scan --quick    # coarse subset
    python research/lab2.py detail <family> # per-trade dump for one family
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/workspaces/trading-simulation-stretigy")
sys.path.insert(0, str(ROOT / "GOLD_LAB"))

from core.market_data import MarketDataEngine  # noqa: E402

# ----------------------------------------------------------------------------
# windows
# ----------------------------------------------------------------------------
TRAIN_START = pd.Timestamp("2026-11-02", tz="UTC")
TRAIN_END = pd.Timestamp("2026-11-10 23:59", tz="UTC")
TEST_START = pd.Timestamp("2026-11-11", tz="UTC")
TEST_END = pd.Timestamp("2026-11-30 23:59", tz="UTC")
HORIZON = 48          # bars (4 hours) before a trade is force-closed
SLIPPAGE = 0.02       # adverse price slippage per entry (0.02 = 2 ticks)


# ----------------------------------------------------------------------------
# data + indicators
# ----------------------------------------------------------------------------
def build_frame() -> pd.DataFrame:
    md = MarketDataEngine("GOLD_LAB/config/settings.yaml")
    full = md.load_data()
    ts = full.index
    df = full.reset_index(drop=True)
    c, h, l, o = (df["mid_close"], df["mid_high"], df["mid_low"], df["mid_open"])

    out = pd.DataFrame(index=df.index)
    out["ts"] = ts
    out["o"], out["h"], out["l"], out["c"] = o, h, l, c
    out["bid_o"], out["bid_h"], out["bid_l"], out["bid_c"] = (
        df["bid_open"], df["bid_high"], df["bid_low"], df["bid_close"])
    out["ask_o"], out["ask_h"], out["ask_l"], out["ask_c"] = (
        df["ask_open"], df["ask_high"], df["ask_low"], df["ask_close"])
    out["spread"] = df["spread"]
    out["volume"] = df["volume"]

    # --- trend ---
    for n in (9, 20, 50, 100, 150, 200, 250, 400):
        out[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    out["ema50_slope"] = out["ema50"] - out["ema50"].shift(5)
    out["ema20_slope"] = out["ema20"] - out["ema20"].shift(5)
    out["ema9_slope"] = out["ema9"] - out["ema9"].shift(3)

    # --- volatility ---
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    out["tr"] = tr
    out["atr14"] = tr.rolling(14).mean()
    out["atr50"] = tr.rolling(50).mean()
    sum_tr = tr.rolling(14).sum()
    hh, ll = h.rolling(14).max(), l.rolling(14).min()
    out["chop"] = (100 * np.log10(sum_tr / (hh - ll).replace(0, np.nan))
                   / np.log10(14)).fillna(50.0)

    # --- oscillators ---
    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / 14, adjust=False).mean()
    al = loss.ewm(alpha=1 / 14, adjust=False).mean()
    out["rsi14"] = 100 - 100 / (1 + ag / al.replace(0, np.nan))
    out["rsi14"] = out["rsi14"].fillna(50.0)
    out["rsi7"] = (100 - 100 / (1 +
              gain.ewm(alpha=1 / 7, adjust=False).mean() /
              loss.ewm(alpha=1 / 7, adjust=False).mean().replace(0, np.nan))).fillna(50.0)

    # Williams %R(14)
    hh14, ll14 = h.rolling(14).max(), l.rolling(14).min()
    out["wr14"] = -100 * (hh14 - c) / (hh14 - ll14).replace(0, np.nan)
    out["wr14"] = out["wr14"].fillna(-50.0)

    # ADX(14)
    up = h.diff()
    dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr14 = tr.rolling(14).sum().replace(0, np.nan)
    pdi = 100 * pd.Series(plus_dm, index=df.index).rolling(14).sum() / tr14
    mdi = 100 * pd.Series(minus_dm, index=df.index).rolling(14).sum() / tr14
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    out["adx14"] = dx.rolling(14).mean()
    out["pdi"], out["mdi"] = pdi, mdi

    # Bollinger
    mid20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    out["bb_mid"], out["bb_up"], out["bb_lo"] = mid20, mid20 + 2 * sd20, mid20 - 2 * sd20
    out["bb_width"] = (out["bb_up"] - out["bb_lo"]) / mid20.replace(0, np.nan)
    out["bb_pct"] = (c - out["bb_lo"]) / (out["bb_up"] - out["bb_lo"]).replace(0, np.nan)

    # Donchian
    out["dc_hi20"] = h.rolling(20).max().shift(1)
    out["dc_lo20"] = l.rolling(20).min().shift(1)
    out["dc_hi10"] = h.rolling(10).max().shift(1)
    out["dc_lo10"] = l.rolling(10).min().shift(1)

    # VWAP (session anchored, rolling intraday reset each UTC day)
    day_key = pd.Index(ts.date)
    tp = (h + l + c) / 3
    out["_tp"] = tp
    grp = out.groupby(day_key)
    out["vwap"] = (grp["_tp"].cumsum() * grp["volume"].cumsum()).cumsum() / \
        (grp["volume"].cumsum() * grp["volume"].cumsum()).cumsum()
    # simple volume-weighted typical price per day (correct formula)
    pv = (out["_tp"] * out["volume"]).groupby(day_key).cumsum()
    vv = out["volume"].groupby(day_key).cumsum()
    out["vwap"] = pv / vv.replace(0, np.nan)
    out["vdev"] = (c - out["vwap"]) / out["atr14"].replace(0, np.nan)

    # M15 aggregation (3 x M5)
    g15 = (np.arange(len(out)) // 3)
    m15 = out.groupby(g15).agg(high=("h", "max"), low=("l", "min"),
                               close=("c", "last"), ts=("ts", "size"))
    m15_e9 = m15["close"].ewm(span=9, adjust=False).mean()
    m15_e20 = m15["close"].ewm(span=20, adjust=False).mean()
    st = pd.DataFrame(index=m15.index)
    st["m15_trend"] = 0
    st.loc[(m15_e9 > m15_e20) & (m15_e9 > m15_e9.shift(1)), "m15_trend"] = 1
    st.loc[(m15_e9 < m15_e20) & (m15_e9 < m15_e9.shift(1)), "m15_trend"] = -1
    st["m15_e9"], st["m15_e20"] = m15_e9, m15_e20
    st["m15_prev_hi"] = m15["high"].shift(1)
    st["m15_prev_lo"] = m15["low"].shift(1)
    st["m15_atr"] = (m15["high"] - m15["low"]).rolling(14).mean()
    st = st.reindex(np.arange(len(out))).ffill()
    out = pd.concat([out, st], axis=1)

    # session open range (London 07:00 UTC, NY 12:00 UTC)
    # Session open range (London 07:00 UTC, NY 12:00 UTC, Asia 23:00 UTC).
    # The OR is the high/low of the FIRST `nbar` bars of the session and is
    # only tradeable from bar `nbar` onwards.
    hour_arr = np.asarray(ts.hour)
    for name, hh_start, nbar in (("lon", 7, 6), ("ny", 12, 6), ("asi", 23, 6)):
        sess_id = pd.Series((hour_arr == hh_start).cumsum(), index=out.index)
        pos = out.groupby(sess_id).cumcount()
        out[f"or_{name}_pos"] = pos.to_numpy()
        out[f"or_{name}_hi"] = out.groupby(sess_id)["h"].transform(
            lambda s: s.head(nbar).max())
        out[f"or_{name}_lo"] = out.groupby(sess_id)["l"].transform(
            lambda s: s.head(nbar).min())

    out["hour"] = hour_arr
    out["day"] = pd.Index(ts.date)
    out["body_ratio"] = (c - o).abs() / (h - l).replace(0, np.nan)
    out["close_pos"] = (c - l) / (h - l).replace(0, np.nan)
    out["bull"] = c > o
    out["bear"] = c < o
    out["ret1"] = c.pct_change(1)
    out["ret3"] = c.pct_change(3)
    out["ret6"] = c.pct_change(6)
    out["ret12"] = c.pct_change(12)
    out["mom3"] = c - c.shift(3)
    out["mom6"] = c - c.shift(6)
    out["mom12"] = c - c.shift(12)
    return out


DF = build_frame()
N = len(DF)
ARRAYS = {c: DF[c].to_numpy(dtype=float) for c in
          ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c")}
TS = DF["ts"].to_numpy()
if TS.dtype == object:
    TS = pd.DatetimeIndex(TS).tz_convert(None).to_numpy()
HOUR = DF["hour"].to_numpy()
DAY = DF["day"].to_numpy()


# ----------------------------------------------------------------------------
# vectorised labelling
# ----------------------------------------------------------------------------
def label_trades(idx: np.ndarray, side: np.ndarray, stop_s: float,
                 rr: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label every signal. Returns (outcome, r_multiple, bars_held).

    outcome: 1 = target hit, 0 = stop hit, 2 = timeout, -1 = invalid (no bar)
    The returned arrays are ALIGNED with the input `idx` / `side`.
    """
    n_sig = len(idx)
    if n_sig == 0:
        return np.array([]), np.array([]), np.array([])

    entry_i = idx + 1
    valid_entry = entry_i < N
    # invalid signals are dropped for the heavy computation, then re-inserted
    vpos = np.flatnonzero(valid_entry)
    if len(vpos) == 0:
        return (np.full(n_sig, -1, int), np.zeros(n_sig), np.zeros(n_sig, int))

    idx_v, side_v = idx[vpos], side[vpos]
    entry_i_v = entry_i[vpos]

    is_long = side_v > 0
    # LONG fills at the next ASK open (slips UP), SHORT fills at the next BID
    # open (slips DOWN) -> the spread is paid on every round trip.
    entry = np.where(is_long,
                     ARRAYS["ask_o"][entry_i_v] + SLIPPAGE,
                     ARRAYS["bid_o"][entry_i_v] - SLIPPAGE)

    stop_px = np.where(is_long, entry - stop_s, entry + stop_s)
    tgt_px = np.where(is_long, entry + stop_s * rr, entry - stop_s * rr)

    # forward window of the bar extremes (the bar we enter on is included:
    # the market can touch the stop/target during the entry bar itself)
    H = HORIZON
    win = np.arange(H)
    bar_idx = entry_i_v[:, None] + win[None, :]
    valid = bar_idx < N
    bar_idx_c = np.clip(bar_idx, 0, N - 1)

    lo_exit = np.where(is_long[:, None], ARRAYS["bid_l"][bar_idx_c],
                       ARRAYS["ask_l"][bar_idx_c])
    hi_exit = np.where(is_long[:, None], ARRAYS["bid_h"][bar_idx_c],
                       ARRAYS["ask_h"][bar_idx_c])

    # LONG: the stop is hit by the BID low, the target by the BID high.
    # SHORT: the stop is hit by the ASK high, the target by the ASK low.
    # (lo_exit/hi_exit already switch between bid and ask by direction.)
    hit_stop = np.where(is_long[:, None],
                        lo_exit <= stop_px[:, None],
                        hi_exit >= stop_px[:, None]) & valid
    hit_tgt = np.where(is_long[:, None],
                       hi_exit >= tgt_px[:, None],
                       lo_exit <= tgt_px[:, None]) & valid

    any_hit = hit_stop | hit_tgt
    has = any_hit.any(axis=1)
    first = np.where(has, any_hit.argmax(axis=1), H - 1)
    rows = np.arange(len(idx_v))
    s_hit = hit_stop[rows, first]
    t_hit = hit_tgt[rows, first]

    outcome_v = np.full(len(idx_v), 2, dtype=int)
    outcome_v[s_hit] = 0          # stop first on a tie (conservative)
    outcome_v[t_hit & ~s_hit] = 1

    # timeout exit at the close of the last bar
    last_i = np.clip(entry_i_v + H - 1, 0, N - 1)
    exit_px = np.where(is_long, ARRAYS["bid_c"][last_i], ARRAYS["ask_c"][last_i])
    r_v = np.where(is_long, (exit_px - entry) / stop_s, (entry - exit_px) / stop_s)
    r_v = np.where(outcome_v == 1, rr, np.where(outcome_v == 0, -1.0, r_v))
    bars_v = first + 1

    outcome = np.full(n_sig, -1, dtype=int)
    r = np.zeros(n_sig)
    bars = np.zeros(n_sig, dtype=int)
    outcome[vpos] = outcome_v
    r[vpos] = r_v
    bars[vpos] = bars_v
    return outcome, r, bars


# ----------------------------------------------------------------------------
# families
# ----------------------------------------------------------------------------
@dataclass
class Sig:
    idx: np.ndarray
    side: np.ndarray


def _slice(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(mask)


def fam_rsi_pb(f: Dict) -> Sig:
    """Literature family: EMA trend + RSI(14) pullback + turning candle."""
    tl, rl, lb = f["trend_len"], f["rsi_len"], f["lookback"]
    rb, rsl, strict = f["rsi_buy"], f["rsi_sell"], f["strict"]
    # compute the trend EMA on the fly so ANY length can be swept
    ema_s = DF["c"].ewm(span=tl, adjust=False).mean()
    ema = ema_s.to_numpy()
    ema_prev = ema_s.shift(5).to_numpy()
    rsi_s = (DF["rsi14"] if rl == 14 else
             100 - 100 / (1 + DF["c"].diff().clip(lower=0).ewm(
                 alpha=1 / rl, adjust=False).mean() /
                 (-DF["c"].diff().clip(lower=0)).ewm(
                     alpha=1 / rl, adjust=False).mean().replace(0, np.nan)))
    rsi = rsi_s.to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    c = DF["c"].to_numpy()

    up = c > ema
    dn = c < ema
    if strict:
        up &= ema > ema_prev
        dn &= ema < ema_prev

    # RSI dipped below/above in the last `lb` bars, now turned back
    dip = np.zeros(N, bool)
    rip = np.zeros(N, bool)
    for k in range(1, lb + 1):
        dip |= (rsi_s.shift(k) <= rb).fillna(False).to_numpy()
        rip |= (rsi_s.shift(k) >= rsl).fillna(False).to_numpy()
    rsi_up = rsi > rsi_s.shift(1).to_numpy()
    rsi_dn = rsi < rsi_s.shift(1).to_numpy()

    long_mask = up & dip & rsi_up & bull
    short_mask = dn & rip & rsi_dn & bear
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_bb_rev(f: Dict) -> Sig:
    """Bollinger band reversion: close back inside the band."""
    bl, bs = f["bb_len"], f["bb_std"]
    mid = DF["c"].rolling(bl).mean()
    sd = DF["c"].rolling(bl).std()
    up = (mid + bs * sd).to_numpy()
    lo = (mid - bs * sd).to_numpy()
    c = DF["c"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    atr = DF["atr14"].to_numpy()
    ema50 = DF["ema50"].to_numpy()
    above = (c > up)
    below = (c < lo)
    long_mask = below & bull
    short_mask = above & bear
    if f.get("trend_only"):
        long_mask &= c > ema50
        short_mask &= c < ema50
    if f.get("atr_max"):
        long_mask &= atr < f["atr_max"]
        short_mask &= atr < f["atr_max"]
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_mom(f: Dict) -> Sig:
    """Momentum continuation: N-bar move + EMA alignment + directional candle."""
    nb = f["mom_bars"]
    tl = f["trend_len"]
    mom = (DF["c"] - DF["c"].shift(nb)).to_numpy()
    ema = DF[f"ema{tl}"].to_numpy()
    ema_slope = (DF[f"ema{tl}"] - DF[f"ema{tl}"].shift(5)).to_numpy()
    atr = DF["atr14"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    thr = (f.get("mom_atr", 0.0)) * atr
    long_mask = (mom > thr) & (c_is_up(DF, ema)) & (ema_slope > 0) & bull
    short_mask = (mom < -thr) & (c_is_dn(DF, ema)) & (ema_slope < 0) & bear
    if f.get("body_min"):
        br = DF["body_ratio"].to_numpy()
        long_mask &= br >= f["body_min"]
        short_mask &= br >= f["body_min"]
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def c_is_up(DF, ema) -> np.ndarray:
    return DF["c"].to_numpy() > ema


def c_is_dn(DF, ema) -> np.ndarray:
    return DF["c"].to_numpy() < ema


def fam_donch(f: Dict) -> Sig:
    """Donchian channel breakout with optional ATR / EMA filters."""
    ch = f["chan"]
    hi = DF[f"dc_hi{ch}"].to_numpy()
    lo = DF[f"dc_lo{ch}"].to_numpy()
    c = DF["c"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    atr = DF["atr14"].to_numpy()
    long_mask = (c > hi) & bull
    short_mask = (c < lo) & bear
    if f.get("atr_max"):
        long_mask &= atr < f["atr_max"]
        short_mask &= atr < f["atr_max"]
    if f.get("ema_trend"):
        e9, e20 = DF["ema9"].to_numpy(), DF["ema20"].to_numpy()
        long_mask &= e9 > e20
        short_mask &= e9 < e20
    if f.get("m15_trend"):
        mt = DF["m15_trend"].to_numpy()
        long_mask &= mt == 1
        short_mask &= mt == -1
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_or_break(f: Dict) -> Sig:
    """Session open-range breakout."""
    key = f["sess"]
    hi = DF[f"or_{key}_hi"].to_numpy()
    lo = DF[f"or_{key}_lo"].to_numpy()
    pos = DF[f"or_{key}_pos"].to_numpy()
    c = DF["c"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    atr = DF["atr14"].to_numpy()
    ready = pos >= f.get("or_bars", 6)
    long_mask = ready & (c > hi) & bull
    short_mask = ready & (c < lo) & bear
    if f.get("atr_max"):
        long_mask &= atr < f["atr_max"]
        short_mask &= atr < f["atr_max"]
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_vwap(f: Dict) -> Sig:
    """VWAP deviation: reversion (f.get('mode')=='rev') or continuation."""
    dev = DF["vdev"].to_numpy()
    c = DF["c"].to_numpy()
    atr = DF["atr14"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    thr = f["dev_atr"]
    mode = f.get("mode", "rev")
    if mode == "rev":
        long_mask = (dev < -thr) & bull
        short_mask = (dev > thr) & bear
    else:
        long_mask = (dev > thr) & bull
        short_mask = (dev < -thr) & bear
    if f.get("atr_max"):
        long_mask &= atr < f["atr_max"]
        short_mask &= atr < f["atr_max"]
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_squeeze(f: Dict) -> Sig:
    """Volatility squeeze breakout: BB width below a rolling quantile, then expand."""
    bl = f["bb_len"]
    w = DF["bb_width"].to_numpy()
    wser = DF["bb_width"].rolling(50).quantile(f["w_q"]).to_numpy()
    hi = DF[f"dc_hi{f.get('chan',20)}"].to_numpy()
    lo = DF[f"dc_lo{f.get('chan',20)}"].to_numpy()
    c = DF["c"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    tight = wser <= w
    long_mask = tight & (c > hi) & bull
    short_mask = tight & (c < lo) & bear
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_adx_wr(f: Dict) -> Dict[str, Sig]:
    """ADX + Williams %R: strong-trend pullback entries."""
    adx = DF["adx14"].to_numpy()
    wr = DF["wr14"].to_numpy()
    pdi, mdi = DF["pdi"].to_numpy(), DF["mdi"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    atr = DF["atr14"].to_numpy()
    thr = f["adx_min"]
    long_mask = (adx > thr) & (pdi > mdi) & (wr < f["wr_buy"]) & bull
    short_mask = (adx > thr) & (mdi > pdi) & (wr > f["wr_sell"]) & bear
    if f.get("atr_max"):
        long_mask &= atr < f["atr_max"]
        short_mask &= atr < f["atr_max"]
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_m15_fade(f: Dict) -> Dict[str, Sig]:
    """M15 trend + M5 exhaustion fade: counter-trend at an RSI extreme.

    In a downtrend (M15 EMA9 < EMA20) we fade oversold RSI extremes when the
    M5 candle turns bullish; and vice-versa in an uptrend.
    """
    mt = DF["m15_trend"].to_numpy()
    rsi = DF["rsi14"].to_numpy()
    atr = DF["atr14"].to_numpy()
    c = DF["c"].to_numpy()
    e9 = DF["ema9"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    cp = DF["close_pos"].to_numpy()
    # a real reversal candle: closes in the upper/lower third of its range
    long_mask = (mt == -1) & (rsi < f["rsi_lo"]) & bull & (cp >= f.get("cp_min", 0.6))
    short_mask = (mt == 1) & (rsi > f["rsi_hi"]) & bear & (cp <= 1 - f.get("cp_min", 0.6))
    if f.get("ema_reclaim"):
        long_mask &= c > e9
        short_mask &= c < e9
    if f.get("atr_max"):
        long_mask &= atr < f["atr_max"]
        short_mask &= atr < f["atr_max"]
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_revert_ext(f: Dict) -> Dict[str, Sig]:
    """Pure extension fade: close is N ATR away from the EMA and reverses."""
    ema = DF[f"ema{f['ema_len']}"].to_numpy()
    atr = DF["atr14"].to_numpy()
    c = DF["c"].to_numpy()
    denom = np.where(np.abs(atr) < 1e-9, np.nan, atr)
    dist = (c - ema) / denom
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    long_mask = (dist < -f["ext"]) & bull
    short_mask = (dist > f["ext"]) & bear
    if f.get("m15_trend"):
        mt = DF["m15_trend"].to_numpy()
        long_mask &= mt != 1
        short_mask &= mt != -1
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


def fam_squeeze_mom(f: Dict) -> Dict[str, Sig]:
    """Range-bound exhaustion: tight BB + RSI extreme + reversal candle."""
    w = DF["bb_width"].to_numpy()
    wser = DF["bb_width"].rolling(50).quantile(f["w_q"]).to_numpy()
    rsi = DF["rsi14"].to_numpy()
    bull = DF["bull"].to_numpy()
    bear = DF["bear"].to_numpy()
    tight = w <= wser
    long_mask = tight & (rsi < f["rsi_lo"]) & bull
    short_mask = tight & (rsi > f["rsi_hi"]) & bear
    idx = _slice(long_mask | short_mask)
    side = np.where(long_mask[idx], 1, -1)
    return Sig(idx, side)


FAMILIES = {
    "rsi_pb": fam_rsi_pb,
    "bb_rev": fam_bb_rev,
    "mom": fam_mom,
    "donch": fam_donch,
    "or_break": fam_or_break,
    "vwap": fam_vwap,
    "squeeze": fam_squeeze,
    "adx_wr": fam_adx_wr,
    "m15_fade": fam_m15_fade,
    "revert_ext": fam_revert_ext,
    "squeeze_mom": fam_squeeze_mom,
}


# ----------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------
TRAIN = (TS >= np.datetime64(TRAIN_START.tz_convert(None))) & \
        (TS <= np.datetime64(TRAIN_END.tz_convert(None)))
TEST = (TS >= np.datetime64(TEST_START.tz_convert(None))) & \
       (TS <= np.datetime64(TEST_END.tz_convert(None)))


def one_position_filter(idx: np.ndarray, side: np.ndarray, outcome: np.ndarray,
                        bars: np.ndarray, r: np.ndarray,
                        mask: np.ndarray) -> np.ndarray:
    """Keep only trades that do not overlap the previous one (per direction)."""
    keep = np.zeros(len(idx), bool)
    last_exit = -1
    for k in range(len(idx)):
        if not mask[k]:
            continue
        if idx[k] > last_exit:
            keep[k] = True
            last_exit = idx[k] + bars[k]
    return keep


def evaluate(sig: Sig, stop_s: float, rr: float, hour_lo: int = 0,
             hour_hi: int = 24, min_gap: int = 0,
             lot: float = 0.01, balance: float = 200.0) -> Dict:
    """Full simulation of one config. Returns stats for train/test/all.

    P&L scale: 1 lot = 100 oz, so `lots` x 100 = ounces. A $1 price move on
    0.01 lot (1 oz) is $1.00. That is the MT5 contract used by the engine.
    """
    outcome, r, bars = label_trades(sig.idx, sig.side, stop_s, rr)
    if len(sig.idx) == 0:
        empty = {"n": 0, "win": 0.0, "eR": 0.0, "tpd": 0.0, "ret": 0.0,
                 "dd": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "days": 0,
                 "green_days": 0, "usd_day": 0.0, "median_day": 0.0,
                 "worst_day": 0.0, "best_day": 0.0, "expectancy_usd": 0.0}
        return {"train": dict(empty), "test": dict(empty), "all": dict(empty)}

    hr = HOUR[sig.idx]
    eligible = (hr >= hour_lo) & (hr < hour_hi) & (outcome >= 0)
    if min_gap:
        gap_ok = np.ones(len(sig.idx), bool)
        gap_ok[min_gap:] = sig.idx[min_gap:] - sig.idx[:-min_gap] >= min_gap
        eligible &= gap_ok

    # one-position-at-a-time, per window (separate simulation for each)
    res = {}
    for name, wmask in (("train", TRAIN), ("test", TEST), ("all",
                            TRAIN | TEST)):
        # a fresh simulation per window (positions never span the split)
        wm = wmask[sig.idx]
        sel = eligible & wm
        if not sel.any():
            res[name] = {"n": 0, "win": 0.0, "eR": 0.0, "tpd": 0.0,
                         "ret": 0.0, "dd": 0.0, "avg_win": 0.0,
                         "avg_loss": 0.0, "days": 0, "green_days": 0,
                         "usd_day": 0.0, "median_day": 0.0, "worst_day": 0.0,
                         "best_day": 0.0, "expectancy_usd": 0.0}
            continue
        k = one_position_filter(sig.idx[sel], sig.side[sel], outcome[sel],
                                bars[sel], r[sel], np.ones(sel.sum(), bool))
        rr_sel = r[sel][k]
        oo = outcome[sel][k]
        ii = sig.idx[sel][k]
        dd = DAY[ii]
        uniq_days = len(set(dd))
        wins = (oo == 1).sum()
        losses = (oo == 0).sum()
        decided = wins + losses
        win_rate = wins / decided if decided else 0.0
        eR = rr_sel.mean() if len(rr_sel) else 0.0
        # P&L in dollars: 1 lot = 100 oz -> 0.01 lot moves $1 per $1 of price
        pnl = rr_sel * stop_s * lot * 100.0
        eq = balance + np.cumsum(pnl)
        peak = np.maximum.accumulate(np.r_[balance, eq])[1:]
        dd_pct = float(np.max((peak - eq) / peak * 100)) if len(eq) else 0.0
        ret = float((eq[-1] - balance) / balance * 100) if len(eq) else 0.0

        # per-day breakdown
        day_pnl = pd.Series(pnl).groupby(dd).sum()
        res[name] = {
            "n": len(rr_sel), "win": float(win_rate * 100),
            "eR": float(eR), "tpd": len(rr_sel) / max(1, uniq_days),
            "ret": ret, "dd": dd_pct,
            "avg_win": float(pnl[oo == 1].mean()) if wins else 0.0,
            "avg_loss": float(pnl[oo == 0].mean()) if losses else 0.0,
            "days": uniq_days,
            "green_days": int((day_pnl > 0).sum()),
            "usd_day": float(day_pnl.mean()),
            "median_day": float(day_pnl.median()),
            "worst_day": float(day_pnl.min()),
            "best_day": float(day_pnl.max()),
            "expectancy_usd": float(pnl.mean()),
        }
    return res
