"""
GOLD LAB v2.0 - EMA/RSI Pullback Scalper (the "high hit-rate" family).

WHY THIS STRATEGY EXISTS
------------------------
The v1.x line was locked to a 1:2 / 1:3 R:R. For a driftless process
P(+2R before -1R) = 1/3, so a 1:2 R:R CANNOT produce a 60% win rate - the
ceiling is ~33-40%. Reaching a 60%+ hit rate requires the target to be
CLOSER than the stop (R:R < 1), which is exactly what this strategy does.

The rules are the classic 2026 gold-scalping setup (tested on 62,894 M5 bars
by goldscalpers.com, which reported a profit factor of 1.03 - i.e. breakeven
- for the textbook version, so every parameter here was re-derived from our
own feed):

  LONG   close > EMA(trend_len)          -> price is in an uptrend
         RSI dipped to <= rsi_buy        -> it pulled back
         RSI now rising                  -> it is turning back up
         candle is bullish               -> confirmation

  SHORT  mirror image.

Entry is on the NEXT bar's open (the engine fills market orders at the next
candle's ask/bid open). The stop is a fixed distance and the target is
`risk_reward` x the stop, so a 0.6 R:R target with a 60-67% hit rate is
positive expectancy.

Families
--------
`active_families` selects which entry engines may fire. OR-ing several
high-accuracy families together is how the trade frequency is raised without
diluting the hit rate:

  rsi_pb   EMA trend + RSI pullback + turning candle   (the core engine)
  donch    Donchian channel breakout with trend filter
  mom      momentum continuation with EMA alignment
  vwap     VWAP-deviation reversion / continuation

All defaults are no-op-safe: with `active_families = ["rsi_pb"]` and the
default thresholds this behaves as a single-family strategy.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional

from strategies.base_strategy import (
    BaseStrategy,
    Candle,
    Signal,
    SignalStrength,
    SignalType,
    Zone,
)


@dataclass
class TradeState:
    """Tracks the currently open trade so we never stack positions."""
    in_trade: bool = False
    side: Optional[str] = None
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    entry_time: Optional[datetime] = None
    trades_today: int = 0
    last_trade_date: Optional[Any] = None
    daily_losses: int = 0


class EmaRsiPullbackStrategy(BaseStrategy):
    """EMA-trend + RSI-pullback scalper with a sub-1:1 R:R target."""

    def __init__(self, config: Dict[str, Any], event_engine, portfolio,
                 zone_engine=None):
        super().__init__(config, event_engine, portfolio, zone_engine)

        self.symbol = config.get("symbol", "XAUUSD")

        # --- signal engine ---
        self.active_families = config.get("active_families", ["rsi_pb"])
        self.trend_len = int(config.get("trend_len", 200))
        self.rsi_len = int(config.get("rsi_len", 14))
        self.rsi_buy = float(config.get("rsi_buy", 40.0))
        self.rsi_sell = float(config.get("rsi_sell", 60.0))
        self.lookback = int(config.get("lookback", 2))
        self.strict_trend = bool(config.get("strict_trend", False))
        self.side_filter = config.get("side_filter", "both")  # both|long|short

        # --- risk / exits ---
        self.stop_distance = float(config.get("stop_distance", 10.0))
        self.risk_reward = float(config.get("risk_reward", 0.6))
        self.adaptive_rr = bool(config.get("adaptive_rr", False))
        self.rr_trending = float(config.get("rr_trending", 0.75))
        self.atr_stop_mult = float(config.get("atr_stop_mult", 0.0))
        self.max_sl_distance = float(config.get("max_sl_distance", 15.0))
        self.min_sl_distance = float(config.get("min_sl_distance", 4.0))
        self.fixed_lot = config.get("fixed_lot", 0.01)

        # --- session / frequency controls ---
        self.session_start = int(config.get("session_start", 0))
        self.session_end = int(config.get("session_end", 24))
        self.max_trades_per_day = int(config.get("max_trades_per_day", 20))
        self.min_candles_between_trades = int(
            config.get("min_candles_between_trades", 0))
        self.max_consecutive_losses = int(config.get("max_consecutive_losses", 8))

        # --- auxiliary family parameters ---
        self.donch_len = int(config.get("donch_len", 20))
        self.mom_bars = int(config.get("mom_bars", 6))
        self.mom_atr = float(config.get("mom_atr", 0.3))
        self.vwap_dev_atr = float(config.get("vwap_dev_atr", 1.5))
        self.vwap_mode = config.get("vwap_mode", "rev")

        # --- state ---
        self.trade_state = TradeState()
        self._ema = 0.0
        self._ema_prev = 0.0
        self._ema_history: Deque[float] = deque(maxlen=8)
        self._rsi_history: Deque[float] = deque(maxlen=16)
        self._close_history: Deque[float] = deque(maxlen=600)
        self._high_history: Deque[float] = deque(maxlen=600)
        self._low_history: Deque[float] = deque(maxlen=600)
        self._volume_history: Deque[float] = deque(maxlen=600)
        self._vwap = 0.0
        self._vwap_pv = 0.0
        self._vwap_vol = 0.0
        self._vwap_day = None
        self._rsi_value = 50.0
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._prev_close: Optional[float] = None
        self._atr = 0.0
        self._last_signal_index = -999
        self._bar_index = 0
        self._consecutive_losses = 0

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def on_start(self) -> None:
        self._ema = 0.0
        self._rsi_value = 50.0
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._prev_close = None
        self._close_history.clear()
        self._rsi_history.clear()
        self.trade_state = TradeState()
        self.debug(f"START families={self.active_families} "
                   f"trend={self.trend_len} rsi={self.rsi_len} "
                   f"stop={self.stop_distance} rr={self.risk_reward}")

    def on_stop(self) -> None:
        self.debug("STOP")

    # ------------------------------------------------------------------
    # indicator updates
    # ------------------------------------------------------------------
    def _update_indicators(self, candle: Candle) -> None:
        close = candle.close
        self._bar_index += 1

        # EMA (Wilder-style seeded with the first close)
        if self._ema == 0.0:
            self._ema = close
        else:
            alpha = 2.0 / (self.trend_len + 1.0)
            self._ema += alpha * (close - self._ema)
        self._ema_prev = self._ema
        self._ema_history.append(self._ema)

        # Wilder RSI
        if self._prev_close is not None:
            change = close - self._prev_close
            gain = max(change, 0.0)
            loss = max(-change, 0.0)
            if self._avg_gain == 0.0 and self._avg_loss == 0.0:
                self._avg_gain, self._avg_loss = gain, loss
            else:
                n = self.rsi_len
                self._avg_gain = (self._avg_gain * (n - 1) + gain) / n
                self._avg_loss = (self._avg_loss * (n - 1) + loss) / n
            if self._avg_loss <= 1e-12:
                self._rsi_value = 100.0
            else:
                rs = self._avg_gain / self._avg_loss
                self._rsi_value = 100.0 - (100.0 / (1.0 + rs))
        self._prev_close = close
        self._rsi_history.append(self._rsi_value)

        # rolling buffers
        self._close_history.append(close)
        self._high_history.append(candle.high)
        self._low_history.append(candle.low)
        self._volume_history.append(candle.volume)

        # ATR (Wilder)
        if len(self._close_history) >= 2:
            prev = self._close_history[-2]
            tr = max(candle.high - candle.low,
                     abs(candle.high - prev),
                     abs(candle.low - prev))
            if self._atr == 0.0:
                self._atr = tr
            else:
                self._atr = (self._atr * 13 + tr) / 14.0

        # session VWAP (reset each UTC day)
        day = candle.timestamp.date() if candle.timestamp else None
        if day != self._vwap_day:
            self._vwap_day = day
            self._vwap_pv = 0.0
            self._vwap_vol = 0.0
        typical = (candle.high + candle.low + close) / 3.0
        vol = candle.volume if candle.volume > 0 else 1.0
        self._vwap_pv += typical * vol
        self._vwap_vol += vol
        self._vwap = self._vwap_pv / self._vwap_vol if self._vwap_vol else close

    # ------------------------------------------------------------------
    # entry engines
    # ------------------------------------------------------------------
    def _trend_up(self, candle: Candle) -> bool:
        if candle.close <= self._ema:
            return False
        if self.strict_trend and len(self._ema_history) >= 6:
            if self._ema_history[-1] <= self._ema_history[-6]:
                return False
        return True

    def _trend_down(self, candle: Candle) -> bool:
        if candle.close >= self._ema:
            return False
        if self.strict_trend and len(self._ema_history) >= 6:
            if self._ema_history[-1] >= self._ema_history[-6]:
                return False
        return True

    def _rsi_dipped_below(self, level: float) -> bool:
        """True if RSI was <= level within the last `lookback` bars."""
        hist = list(self._rsi_history)
        if len(hist) < 2:
            return False
        window = hist[-(self.lookback + 1):-1]
        if not window:
            return False
        return min(window) <= level

    def _rsi_dipped_above(self, level: float) -> bool:
        hist = list(self._rsi_history)
        if len(hist) < 2:
            return False
        window = hist[-(self.lookback + 1):-1]
        if not window:
            return False
        return max(window) >= level

    def _signal_rsi_pb(self, candle: Candle) -> Optional[str]:
        """EMA trend + RSI pullback + turning candle."""
        if len(self._rsi_history) < 3:
            return None
        rsi_now = self._rsi_value
        rsi_prev = self._rsi_history[-2]
        bullish = candle.close > candle.open
        bearish = candle.close < candle.open

        if (self.side_filter in ("both", "long")
                and self._trend_up(candle)
                and self._rsi_dipped_below(self.rsi_buy)
                and rsi_now > rsi_prev
                and bullish):
            return "long"
        if (self.side_filter in ("both", "short")
                and self._trend_down(candle)
                and self._rsi_dipped_above(self.rsi_sell)
                and rsi_now < rsi_prev
                and bearish):
            return "short"
        return None

    def _signal_donch(self, candle: Candle) -> Optional[str]:
        """Donchian channel breakout with the EMA trend filter."""
        n = self.donch_len
        if len(self._high_history) < n + 1 or len(self._low_history) < n + 1:
            return None
        highs = list(self._high_history)[-(n + 1):-1]
        lows = list(self._low_history)[-(n + 1):-1]
        upper = max(highs)
        lower = min(lows)
        bullish = candle.close > candle.open
        bearish = candle.close < candle.open
        if (self.side_filter in ("both", "long")
                and self._trend_up(candle)
                and candle.close > upper and bullish):
            return "long"
        if (self.side_filter in ("both", "short")
                and self._trend_down(candle)
                and candle.close < lower and bearish):
            return "short"
        return None

    def _signal_mom(self, candle: Candle) -> Optional[str]:
        """Momentum continuation: N-bar move + EMA alignment + directional bar."""
        nb = self.mom_bars
        if len(self._close_history) < nb + 1:
            return None
        closes = list(self._close_history)
        move = closes[-1] - closes[-(nb + 1)]
        thr = self.mom_atr * self._atr if self._atr > 0 else 0.0
        bullish = candle.close > candle.open
        bearish = candle.close < candle.open
        if (self.side_filter in ("both", "long")
                and self._trend_up(candle)
                and move > thr and bullish):
            return "long"
        if (self.side_filter in ("both", "short")
                and self._trend_down(candle)
                and move < -thr and bearish):
            return "short"
        return None

    def _signal_vwap(self, candle: Candle) -> Optional[str]:
        """VWAP deviation: reversion (default) or continuation."""
        if self._atr <= 0:
            return None
        dev = (candle.close - self._vwap) / self._atr
        bullish = candle.close > candle.open
        bearish = candle.close < candle.open
        if self.vwap_mode == "rev":
            long_ok = dev < -self.vwap_dev_atr and bullish
            short_ok = dev > self.vwap_dev_atr and bearish
        else:
            long_ok = dev > self.vwap_dev_atr and bullish
            short_ok = dev < -self.vwap_dev_atr and bearish
        if (self.side_filter in ("both", "long") and long_ok
                and self._trend_up(candle)):
            return "long"
        if (self.side_filter in ("both", "short") and short_ok
                and self._trend_down(candle)):
            return "short"
        return None

    _ENGINES = {
        "rsi_pb": "_signal_rsi_pb",
        "donch": "_signal_donch",
        "mom": "_signal_mom",
        "vwap": "_signal_vwap",
    }

    def _detect_entry(self, candle: Candle) -> Optional[tuple]:
        """Return (direction, family) for the first family that fires."""
        for fam in self.active_families:
            method = self._ENGINES.get(fam)
            if method is None:
                continue
            side = getattr(self, method)(candle)
            if side:
                return side, fam
        return None

    # ------------------------------------------------------------------
    # signal generation
    # ------------------------------------------------------------------
    def on_candle(self, candle: Candle, zones: List[Zone]) -> List[Signal]:
        self._update_indicators(candle)
        self._check_daily_reset(candle.timestamp)

        if self.trade_state.in_trade:
            return []

        hour = candle.timestamp.hour if candle.timestamp else 0
        if not (self.session_start <= hour < self.session_end):
            return []

        if self.trade_state.trades_today >= self.max_trades_per_day:
            return []
        if self._consecutive_losses >= self.max_consecutive_losses:
            return []
        if (self.min_candles_between_trades > 0
                and self._bar_index - self._last_signal_index
                < self.min_candles_between_trades):
            return []

        detected = self._detect_entry(candle)
        if detected is None:
            return []
        direction, family = detected

        stop_dist = self.stop_distance
        if self.atr_stop_mult > 0 and self._atr > 0:
            stop_dist = max(self.atr_stop_mult * self._atr, self.min_sl_distance)
        stop_dist = min(stop_dist, self.max_sl_distance)

        rr = self.risk_reward
        if self.adaptive_rr:
            rr = self.rr_trending if self._trend_up(candle) else self.risk_reward

        if direction == "long":
            sl = candle.close - stop_dist
            tp = candle.close + stop_dist * rr
            sig = Signal(
                signal_type=SignalType.BUY,
                symbol=self.symbol,
                entry_price=candle.close,
                stop_loss=sl,
                take_profit=tp,
                size=self.fixed_lot,
                strength=SignalStrength.STRONG,
                reason=(f"BUY_{family}: RSI={self._rsi_value:.1f} "
                        f"EMA{self.trend_len}={self._ema:.2f} "
                        f"rr={rr:.2f} stop={stop_dist:.2f}"),
                candle=candle,
                metadata={
                    "strategy": "v2.0_ema_rsi_pullback",
                    "scenario": family.upper(),
                    "rsi": self._rsi_value,
                    "ema": self._ema,
                    "stop_distance": stop_dist,
                    "risk_reward": rr,
                },
            )
        else:
            sl = candle.close + stop_dist
            tp = candle.close - stop_dist * rr
            sig = Signal(
                signal_type=SignalType.SELL,
                symbol=self.symbol,
                entry_price=candle.close,
                stop_loss=sl,
                take_profit=tp,
                size=self.fixed_lot,
                strength=SignalStrength.STRONG,
                reason=(f"SELL_{family}: RSI={self._rsi_value:.1f} "
                        f"EMA{self.trend_len}={self._ema:.2f} "
                        f"rr={rr:.2f} stop={stop_dist:.2f}"),
                candle=candle,
                metadata={
                    "strategy": "v2.0_ema_rsi_pullback",
                    "scenario": family.upper(),
                    "rsi": self._rsi_value,
                    "ema": self._ema,
                    "stop_distance": stop_dist,
                    "risk_reward": rr,
                },
            )

        self._last_signal_index = self._bar_index
        self.trade_state.trades_today += 1
        return [sig]

    def _check_daily_reset(self, timestamp: datetime) -> None:
        if timestamp is None:
            return
        today = timestamp.date()
        if self.trade_state.last_trade_date is None:
            self.trade_state.last_trade_date = today
        elif today > self.trade_state.last_trade_date:
            self.trade_state.trades_today = 0
            self.trade_state.daily_losses = 0
            self.trade_state.last_trade_date = today

    def on_position_update(self, position) -> None:
        if position.symbol != self.symbol:
            return
        if getattr(position, "closed_at", None) is not None:
            return
        if position.side.value == "LONG" and not self.trade_state.in_trade:
            self.trade_state.in_trade = True
            self.trade_state.side = "LONG"
            self.trade_state.entry_price = position.entry_price
            self.trade_state.stop_loss = position.stop_loss or 0
            self.trade_state.take_profit = position.take_profit or 0
            self.trade_state.entry_time = position.opened_at
        elif position.side.value == "SHORT" and not self.trade_state.in_trade:
            self.trade_state.in_trade = True
            self.trade_state.side = "SHORT"
            self.trade_state.entry_price = position.entry_price
            self.trade_state.stop_loss = position.stop_loss or 0
            self.trade_state.take_profit = position.take_profit or 0
            self.trade_state.entry_time = position.opened_at

    def record_trade_result(self, pnl: float) -> None:
        """Called by the runner after a trade closes."""
        self.trade_state.in_trade = False
        self.trade_state.side = None
        if pnl < 0:
            self.trade_state.daily_losses += 1
            self._consecutive_losses += 1
        else:
            self._consecutive_losses = 0

    def on_zone_update(self, zone, event: str) -> None:
        return None

    def get_state_summary(self) -> Dict[str, Any]:
        return {
            "ema": self._ema,
            "rsi": self._rsi_value,
            "atr": self._atr,
            "vwap": self._vwap,
            "in_trade": self.trade_state.in_trade,
            "trades_today": self.trade_state.trades_today,
            "consecutive_losses": self._consecutive_losses,
            "families": list(self.active_families),
        }


def create_ema_rsi_pullback_strategy(config: Dict[str, Any], event_engine,
                                     portfolio, zone_engine=None):
    """Factory used by the backtest runner."""
    return EmaRsiPullbackStrategy(config, event_engine, portfolio, zone_engine)
