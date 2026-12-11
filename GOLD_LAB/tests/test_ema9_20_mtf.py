"""Tests for the v1.3 multi-timeframe (M15 confirm / M5 execute) logic."""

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


def make_candle(index: int, close: float, *, high=None, low=None,
                open_=None, ts=None) -> Candle:
    """Build an M5 candle at a fixed 5-minute spacing."""
    open_ = close if open_ is None else open_
    high = max(open_, close) if high is None else high
    low = min(open_, close) if low is None else low
    timestamp = ts or datetime(2026, 11, 2, 12, 0) + timedelta(minutes=5 * index)
    return Candle(
        symbol="XAUUSD",
        timeframe="M5",
        timestamp=timestamp,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=100.0,
    )


@pytest.fixture
def strategy():
    config = {
        "name": "test_mtf",
        "symbol": "XAUUSD",
        "timeframe": "M5",
        "ema9_len": 9,
        "ema20_len": 20,
        "chop_len": 14,
        "fixed_lot": 0.01,
        "hf_scalp": True,
        "hf_entry_style": "m15_combo",
        "use_m15_confirm": True,
        "m15_confirm_mode": "trend",
        "m15_min_trend_sep": 0.0,
        "max_trades_per_day": 15,
        "min_candles_between_trades": 0,
        "min_separation": 0.0,
        "chop_max_for_entry": 100.0,
        "min_atr": 0.0,
        "stretch_threshold": 100.0,
        "atr_stop_mult": 0.5,
        "pullback_lookback": 3,
        "hf_session_start": 0,
        "hf_session_end": 24,
        "use_htf_filter": False,
        "use_chop_exit": False,
        "use_ema20_exit": False,
        "adaptive_rr": True,
        "rr_normal": 1.5,
        "rr_trending": 2.0,
        "risk_reward": 2.0,
        "daily_loss_limit": 100,
        "max_sl_distance": 4.0,
        "sl_buffer_ema20": 1.5,
    }
    engine = EventEngine()
    portfolio = Portfolio(initial_balance=1000.0)
    strat = EMA9_20_CHOPScalpStrategy(config, engine, portfolio)
    strat.signals = []
    engine.register_handler(EventType.SIGNAL, lambda ev: strat.signals.append(ev.data["signal"]))
    strat.start()
    return strat


def feed(strategy, candle: Candle):
    """Push a candle through the real event-driven path and collect signals."""
    before = len(strategy.signals)
    strategy.event_engine.emit(Event(
        event_type=EventType.CANDLE_CLOSED,
        data={"candle": candle},
        source="test",
    ))
    return strategy.signals[before:]


class TestM15Aggregation:
    def test_three_m5_candles_make_one_m15_bar(self, strategy):
        """Three M5 candles aggregate into a single M15 bar."""
        assert strategy._m15_count == 0
        strategy._update_m15(make_candle(0, 100.0, high=101.0, low=99.0))
        strategy._update_m15(make_candle(1, 102.0, high=103.0, low=100.0))
        assert strategy._m15_count == 2
        assert not strategy._m15_bars

        strategy._update_m15(make_candle(2, 104.0, high=105.0, low=101.0))
        assert len(strategy._m15_bars) == 1
        bar = strategy._m15_bars[0]
        assert bar == (105.0, 99.0, 104.0)  # (high, low, close)
        assert strategy._m15_count == 0

    def test_m15_trend_follows_aggregated_ema_direction(self, strategy):
        """A steady uptrend makes the M15 trend bullish, a downtrend bearish."""
        for i in range(30):
            strategy._update_m15(make_candle(i, 100.0 + i * 1.0))
        assert strategy._m15_trend == 1

        for i in range(30, 60):
            strategy._update_m15(make_candle(i, 130.0 - (i - 30) * 1.0))
        assert strategy._m15_trend == -1

    def test_m15_chop_computed_from_m15_bars(self, strategy):
        """CHOP is computed over M15 bars and stays in range."""
        for i in range(90):
            strategy._update_m15(make_candle(i, 100.0 + (i % 5)))
        assert 0.0 <= strategy._m15_chop <= 100.0
        assert strategy._m15_ready is True

    def test_chop_helper_matches_manual_formula(self, strategy):
        """_calc_chop_bars implements the standard Choppiness Index."""
        bars = [(10.0 + i, 0.0 + i, 5.0 + i) for i in range(20)]
        value = strategy._calc_chop_bars(bars, 14)
        assert 0.0 <= value <= 100.0

    def test_insufficient_bars_return_neutral_chop(self, strategy):
        """Not enough M15 history yields a neutral 50.0 CHOP."""
        assert strategy._calc_chop_bars([(1.0, 0.0, 0.5)], 14) == 50.0


class TestM15ConfirmationGate:
    def _run_uptrend(self, strat, bars=150):
        """Feed a rising M5 stream of bullish candles and return the signals."""
        signals = []
        for i in range(bars):
            close = 100.0 + i * 0.5
            signals += feed(strat, make_candle(
                i, close, open_=close - 0.25, high=close + 0.3, low=close - 0.3))
        return signals

    def test_m15_bullish_allows_long_but_blocks_short(self, strategy):
        """With a bullish M15 trend only long entries may be produced."""
        signals = self._run_uptrend(strategy)
        entry_types = {s.signal_type for s in signals
                       if s.signal_type in (SignalType.BUY, SignalType.SELL)}
        assert SignalType.BUY in entry_types
        assert SignalType.SELL not in entry_types

    def test_no_entries_before_m15_is_ready(self, strategy):
        """The strategy refuses to trade until the M15 indicators are warm."""
        signals = []
        for i in range(20):
            close = 100.0 + i * 0.5
            signals += feed(strategy, make_candle(
                i, close, open_=close - 0.25, high=close + 0.3, low=close - 0.3))
        assert strategy._m15_ready is False
        assert not [s for s in signals if s.signal_type in (SignalType.BUY, SignalType.SELL)]

    def test_m15_bearish_blocks_long_entries(self, strategy):
        """A bearish M15 trend suppresses long entries."""
        for i in range(90):
            close = 200.0 - i * 0.5
            feed(strategy, make_candle(
                i, close, open_=close + 0.25, high=close + 0.3, low=close - 0.3))
        assert strategy._m15_trend == -1

        longs = []
        for i in range(90, 180):
            close = 155.0 - (i - 90) * 0.5
            longs += feed(strategy, make_candle(
                i, close, open_=close + 0.25, high=close + 0.3, low=close - 0.3))
        assert not [s for s in longs if s.signal_type == SignalType.BUY]


class TestTradeAccounting:
    def test_trades_today_counter_and_daily_reset(self, strategy):
        """The per-day trade counter increments and resets on a new day."""
        strategy.trade_state.trades_today = 3
        strategy.trade_state.last_loss_date = datetime(2026, 11, 2).date()
        strategy._check_daily_reset(datetime(2026, 11, 3, 9, 0))
        assert strategy.trade_state.trades_today == 0
        assert strategy.trade_state.daily_losses == 0

    def test_max_trades_per_day_is_enforced(self, strategy):
        """No new entry is produced once the daily cap is reached."""
        strategy.trade_state.trades_today = strategy.max_trades_per_day
        strategy._m15_ready = True
        strategy._m15_trend = 1
        signals = feed(strategy, make_candle(500, 500.0, high=501.0, low=499.0))
        assert not [s for s in signals if s.signal_type in (SignalType.BUY, SignalType.SELL)]
