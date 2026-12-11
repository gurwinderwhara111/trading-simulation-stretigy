"""Tests for the v1.4 trigger-quality filters on the HF entry path."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.event_engine import Event, EventEngine, EventType
from core.portfolio import Portfolio
from strategies.base_strategy import Candle, SignalType
from strategies.ema9_20_chop_strategy import EMA9_20_CHOPScalpStrategy


def make_candle(index: int, close: float, *, open_=None, high=None, low=None,
                ts=None) -> Candle:
    open_ = close if open_ is None else open_
    high = max(open_, close) if high is None else high
    low = min(open_, close) if low is None else low
    timestamp = ts or datetime(2026, 11, 2, 12, 0) + timedelta(minutes=5 * index)
    return Candle(symbol="XAUUSD", timeframe="M5", timestamp=timestamp,
                  open=open_, high=high, low=low, close=close, volume=100.0)


BASE_CONFIG = {
    "name": "test_filters", "symbol": "XAUUSD", "timeframe": "M5",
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


def build(**overrides):
    cfg = dict(BASE_CONFIG)
    cfg.update(overrides)
    engine = EventEngine()
    strat = EMA9_20_CHOPScalpStrategy(cfg, engine, Portfolio(initial_balance=1000.0))
    strat.signals = []
    engine.register_handler(EventType.SIGNAL,
                            lambda ev: strat.signals.append(ev.data["signal"]))
    strat.start()
    return strat


def feed(strat, candle: Candle):
    before = len(strat.signals)
    strat.event_engine.emit(Event(event_type=EventType.CANDLE_CLOSED,
                                  data={"candle": candle}, source="test"))
    return strat.signals[before:]


def uptrend(strat, bars=60):
    """Feed a clean uptrend; returns the candles fed."""
    out = []
    for i in range(bars):
        close = 100.0 + i * 0.5
        c = make_candle(i, close, open_=close - 0.25, high=close + 0.3, low=close - 0.3)
        out.append(c)
        feed(strat, c)
    return out


class TestTriggerFilters:
    def test_no_filters_by_default_keeps_behaviour(self):
        """With no filter configured the gate never rejects a trigger."""
        strat = build()
        assert strat._hf_trigger_quality_ok(make_candle(0, 100.0), "buy") is True
        assert strat._hf_trigger_quality_ok(make_candle(0, 100.0), "sell") is True

    def test_body_ratio_gate_rejects_weak_candles(self):
        """A candle with a tiny body fails a high body-ratio requirement."""
        strat = build(hf_min_body_ratio=0.8)
        weak = make_candle(0, 100.0, open_=99.95, high=100.5, low=99.5)
        strong = make_candle(1, 100.45, open_=99.55, high=100.5, low=99.5)
        assert strat._hf_trigger_quality_ok(weak, "buy") is False
        assert strat._hf_trigger_quality_ok(strong, "buy") is True

    def test_close_position_gate_is_directional(self):
        """close_pos is measured in the direction of the trade."""
        strat = build(hf_min_close_pos=0.8)
        # closes on its high -> strong for a buy, weak for a sell
        candle = make_candle(0, 100.4, open_=99.8, high=100.5, low=99.5)
        assert strat._hf_trigger_quality_ok(candle, "buy") is True
        assert strat._hf_trigger_quality_ok(candle, "sell") is False

    def test_max_close_position_rejects_chasing_candles(self):
        """A close at the very top of the range is rejected when capped."""
        strat = build(hf_max_close_pos=0.6)
        candle = make_candle(0, 100.4, open_=99.8, high=100.5, low=99.5)
        assert strat._hf_trigger_quality_ok(candle, "buy") is False

    def test_momentum_gate_requires_history(self):
        """The ret3 gate needs three prior candles and respects direction."""
        strat = build(hf_min_ret3=0.5)
        rising = [make_candle(i, 100.0 + i) for i in range(4)]
        assert strat._hf_trigger_quality_ok(rising[-1], "buy") is False  # no history yet
        for c in rising:
            feed(strat, c)
        assert strat._hf_trigger_quality_ok(rising[-1], "buy") is True
        assert strat._hf_trigger_quality_ok(rising[-1], "sell") is False

    def test_dist_ema9_gate_requires_extension(self):
        """The extension gate compares the close with the live EMA9."""
        strat = build(hf_min_dist_ema9=2.0)
        uptrend(strat, 30)
        far = make_candle(100, strat._ema9 + 5.0)
        near = make_candle(101, strat._ema9 + 0.1)
        assert strat._hf_trigger_quality_ok(far, "buy") is True
        assert strat._hf_trigger_quality_ok(near, "buy") is False

    def test_dist_ema50_ceiling_rejects_overextended_moves(self):
        """A move that is too far from EMA50 is rejected."""
        strat = build(hf_max_dist_ema50=1.0)
        uptrend(strat, 30)
        far = make_candle(100, strat._ema50 + 9.0)
        near = make_candle(101, strat._ema50 + 0.2)
        assert strat._hf_trigger_quality_ok(far, "buy") is False
        assert strat._hf_trigger_quality_ok(near, "buy") is True

    def test_dist_ema50_ceiling_is_directional(self):
        """A deep pullback below EMA50 is not 'overextended' for a long."""
        strat = build(hf_max_dist_ema50=1.0)
        uptrend(strat, 30)
        below = make_candle(100, strat._ema50 - 5.0)
        assert strat._hf_trigger_quality_ok(below, "buy") is True
        assert strat._hf_trigger_quality_ok(below, "sell") is False

    def test_min_dist_ema50_requires_trend_continuation(self):
        """The continuation gate needs price already beyond EMA50."""
        strat = build(hf_min_dist_ema50=3.0)
        uptrend(strat, 30)
        beyond = make_candle(100, strat._ema50 + 5.0)
        inside = make_candle(101, strat._ema50 + 0.5)
        assert strat._hf_trigger_quality_ok(beyond, "buy") is True
        assert strat._hf_trigger_quality_ok(inside, "buy") is False

    def test_atr_ceiling_rejects_calm_candles_when_set(self):
        """The ATR ceiling compares the live ATR with the configured cap."""
        strat = build(hf_max_atr=0.01)
        uptrend(strat, 30)
        assert strat._hf_trigger_quality_ok(make_candle(100, 200.0), "buy") is False
        loose = build(hf_max_atr=1e9)
        uptrend(loose, 30)
        assert loose._hf_trigger_quality_ok(make_candle(100, 200.0), "buy") is True


class TestSideFilter:
    def test_long_only_blocks_shorts(self):
        """With hf_side_filter=long no short signal may be produced."""
        strat = build(hf_side_filter="long")
        signals = []
        for i in range(150):
            close = 100.0 + i * 0.5
            signals += feed(strat, make_candle(
                i, close, open_=close - 0.25, high=close + 0.3, low=close - 0.3))
        assert not [s for s in signals if s.signal_type == SignalType.SELL]


class TestAtrStop:
    def test_atr_stop_replaces_the_structural_stop(self):
        """With hf_use_atr_stop the risk is ATR x atr_stop_mult."""
        strat = build(hf_use_atr_stop=True, atr_stop_mult=1.0)
        candle = make_candle(0, 100.0, high=101.0, low=99.0)
        atr = strat._atr()
        stop = strat._hf_stop_price(candle, "buy", atr, 90.0)
        assert stop == pytest.approx(100.0 - atr)

    def test_structural_stop_is_used_by_default(self):
        """Without the flag the structural swing extreme is kept."""
        strat = build()
        candle = make_candle(0, 100.0)
        assert strat._hf_stop_price(candle, "buy", 1.0, 97.5) == 97.5
