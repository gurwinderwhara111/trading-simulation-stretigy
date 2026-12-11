"""
v1.3 EMA 9/20 + CHOP 14 Scalp Strategy for Gold (M5)
Exact implementation of ASTER_IF_ELSE_DECISION_TREE v1.0
Only EMA 9, EMA 20, CHOP 14 — no EMA 50, no VWAP, no zones.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from collections import deque

from strategies.base_strategy import BaseStrategy, Signal, SignalType, SignalStrength, Candle
from core.event_engine import EventEngine
from core.portfolio import Portfolio


@dataclass
class EMAPairState:
    """State of EMA 9 & 20 pair."""
    ema9: float = 0.0
    ema20: float = 0.0
    ema9_slope: float = 0.0
    ema20_slope: float = 0.0
    separation: float = 0.0
    bullish_aligned: bool = False
    bearish_aligned: bool = False
    touching: bool = False
    price_above_both: bool = False
    price_below_both: bool = False


@dataclass
class CHOPState:
    """State of CHOP 14."""
    value: float = 50.0
    prev_value: float = 50.0
    slope: float = 0.0
    regime: str = "UNKNOWN"  # CHOP_SIDEWAYS, CHOP_GREEN_LIGHT, CHOP_EXHAUSTED
    rolling_max_20: float = 50.0
    was_above_55: bool = False


@dataclass
class TradeState:
    """Track in-trade management state."""
    in_trade: bool = False
    side: Optional[str] = None
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    entry_time: Optional[datetime] = None
    daily_losses: int = 0
    trades_today: int = 0
    last_loss_date: Optional[datetime] = None


class EMA9_20_CHOPScalpStrategy(BaseStrategy):
    """
    EMA 9/20 + CHOP 14 Scalp Strategy for Gold (M5).
    
    Gates (from ASTER_IF_ELSE_DECISION_TREE):
    GATE 1: CHOP 14 regime check
    GATE 2: EMA 9/20 directional alignment
    GATE 3A/3B: Bullish/Bearish entry execution
    GATE 4: Stop-loss, take-profit & in-trade management
    
    Daily circuit breaker: 2 losses = stop for day.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        event_engine: EventEngine,
        portfolio: Portfolio,
        zone_engine: Optional[Any] = None,
    ):
        super().__init__(config, event_engine, portfolio, zone_engine)

        # === Strategy Parameters (from JSON spec) ===
        self.symbol = config.get("symbol", "XAUUSD")
        self.timeframe = config.get("timeframe", "M5")

        # EMA lengths
        self.ema9_len = config.get("ema9_len", 9)
        self.ema20_len = config.get("ema20_len", 20)

        # CHOP settings
        self.chop_len = config.get("chop_len", 14)
        self.chop_exhausted = config.get("chop_exhausted", 38.2)
        self.chop_green_max = config.get("chop_green_max", 52.0)
        self.chop_chop_min = config.get("chop_chop_min", 55.0)
        self.chop_green_min = config.get("chop_green_min", 38.5)
        self.chop_prev_high_min = config.get("chop_prev_high_min", 55.0)
        self.chop_sharply_down_threshold = config.get("chop_sharply_down_threshold", -1.5)

        # Gold-specific parameters
        self.sl_buffer_ema20 = config.get("sl_buffer_ema20", 1.50)  # $ behind EMA 20
        self.risk_reward = config.get("risk_reward", 2.0)
        self.fixed_lot = config.get("fixed_lot", 0.03)
        self.max_sl_distance = config.get("max_sl_distance", 4.00)  # max $ from entry to SL

        # Entry quality filters
        self.max_pullback_candles = config.get("max_pullback_candles", 3)
        self.min_body_ratio_pullback = config.get("min_body_ratio_pullback", 0.5)
        self.min_body_ratio_breakout = config.get("min_body_ratio_breakout", 1.5)
        self.stretch_threshold = config.get("stretch_threshold", 2.0)
        self.clean_space_min = config.get("clean_space_min", 0.30)

        # Risk settings
        self.risk_per_trade_pct = config.get("risk_per_trade_pct", 100.0)  # ignored with fixed_lot
        self.daily_loss_limit = config.get("daily_loss_limit", 2)

        # === High-frequency scalp mode (v1.3 HF) ===
        # When enabled, the strict ASTER gates are relaxed and the strategy is
        # allowed to take many small trades per day (target 10-15).
        self.hf_scalp = config.get("hf_scalp", False)
        self.max_trades_per_day = config.get("max_trades_per_day", 15)
        self.min_candles_between_trades = config.get("min_candles_between_trades", 2)
        self.min_separation = config.get("min_separation", 0.05)
        self.chop_max_for_entry = config.get("chop_max_for_entry", 55.0)
        self.adaptive_rr = config.get("adaptive_rr", True)
        self.rr_normal = config.get("rr_normal", 2.0)
        self.rr_trending = config.get("rr_trending", 3.0)
        self.trend_sep_threshold = config.get("trend_sep_threshold", 1.0)
        self.use_chop_exit = config.get("use_chop_exit", True)
        self.use_ema20_exit = config.get("use_ema20_exit", True)
        self.min_atr = config.get("min_atr", 0.6)
        self.atr_stop_mult = config.get("atr_stop_mult", 1.0)
        self.pullback_lookback = config.get("pullback_lookback", 3)
        # "pullback" (default) or "momentum" entry trigger for the HF variant.
        self.hf_entry_style = config.get("hf_entry_style", "pullback")
        self.ema50_len = config.get("ema50_len", 50)
        self.use_htf_filter = config.get("use_htf_filter", True)
        self.hf_session_start = config.get("hf_session_start", 0)
        self.hf_session_end = config.get("hf_session_end", 24)
        self._ema50: Optional[float] = None
        self._prev_ema50: Optional[float] = None
        self._candle_index = 0
        self._last_entry_candle = -10_000

        # === v1.4 trigger-quality filters ============================
        # These gate the *trigger candle* that fires the entry. They were
        # derived from a bar-by-bar label study (research/entry_lab.py) and
        # are all disabled (no-op) by default so older behaviour is unchanged.
        self.hf_min_body_ratio = config.get("hf_min_body_ratio", 0.0)
        self.hf_max_body_ratio = config.get("hf_max_body_ratio", 1.0)
        self.hf_min_close_pos = config.get("hf_min_close_pos", 0.0)
        self.hf_max_close_pos = config.get("hf_max_close_pos", 1.0)
        self.hf_min_ret3 = config.get("hf_min_ret3", 0.0)
        self.hf_min_ret12 = config.get("hf_min_ret12", 0.0)
        self.hf_max_atr = config.get("hf_max_atr", 1e9)
        self.hf_min_dist_ema9 = config.get("hf_min_dist_ema9", 0.0)
        self.hf_max_dist_ema50 = config.get("hf_max_dist_ema50", 1e9)
        self.hf_min_dist_ema50 = config.get("hf_min_dist_ema50", 0.0)
        # "both" | "long" | "short" - which directions may open a position
        self.hf_side_filter = config.get("hf_side_filter", "both")
        # ATR-normalised stop: risk = ATR x atr_stop_mult instead of the
        # structural swing stop (more consistent R across volatility regimes).
        self.hf_use_atr_stop = config.get("hf_use_atr_stop", False)

        # === Multi-timeframe confirmation: M15 confirms, M5 executes ===
        # M15 bars are aggregated from the incoming M5 stream (3 M5 = 1 M15).
        # The M15 trend/CHOP gates the direction; the M5 candle times the order.
        self.use_m15_confirm = config.get("use_m15_confirm", False)
        self.m15_confirm_mode = config.get("m15_confirm_mode", "trend")  # trend|chop|both
        self.m15_confirm_chop_max = config.get("m15_confirm_chop_max", 100.0)
        self.m15_ema9_len = config.get("m15_ema9_len", 9)
        self.m15_ema20_len = config.get("m15_ema20_len", 20)
        self.m15_chop_len = config.get("m15_chop_len", 14)
        self.m15_min_trend_sep = config.get("m15_min_trend_sep", 0.0)
        self._m15_bars: deque = deque(maxlen=max(self.m15_chop_len + 5, self.m15_ema20_len + 5))
        self._m15_cur_high: Optional[float] = None
        self._m15_cur_low: Optional[float] = None
        self._m15_cur_close: Optional[float] = None
        self._m15_count = 0
        self._m15_ema9: Optional[float] = None
        self._m15_ema20: Optional[float] = None
        self._m15_prev_ema9: Optional[float] = None
        self._m15_prev_ema20: Optional[float] = None
        self._m15_trend = 0
        self._m15_chop = 50.0
        self._m15_ready = False
        self._m15_last_bar: Optional[tuple] = None
        self._m15_breakout_ref: Optional[tuple] = None

        # === Internal State ===
        self.ema_state = EMAPairState()
        self.chop_state = CHOPState()
        self.trade_state = TradeState()

        # Calculation buffers
        self._close_prices: deque = deque(maxlen=max(self.ema20_len, self.chop_len) + 50)
        self._high_prices: deque = deque(maxlen=self.chop_len + 50)
        self._low_prices: deque = deque(maxlen=self.chop_len + 50)
        self._atr_values: deque = deque(maxlen=self.chop_len + 50)
        self._body_sizes: deque = deque(maxlen=50)

        # EMA history
        self._ema9_history: deque = deque(maxlen=100)
        self._ema20_history: deque = deque(maxlen=100)
        self._chop_history: deque = deque(maxlen=100)

        # EMA values (incremental)
        self._ema9: Optional[float] = None
        self._ema20: Optional[float] = None
        self._prev_ema9: Optional[float] = None
        self._prev_ema20: Optional[float] = None

        # CHOP calculation
        self._chop_values: deque = deque(maxlen=50)

        # Warmup
        self._warmup_candles = 0
        self._min_warmup = max(self.ema20_len, self.chop_len) + 10

        # Crossover detection
        self._ema9_crossed_above_ema20 = False
        self._ema9_crossed_below_ema20 = False

    def on_start(self) -> None:
        self.log("EMA9_20_CHOPScalpStrategy started for XAUUSD M5")
        self.trade_state.daily_losses = 0
        self.trade_state.trades_today = 0
        self.trade_state.last_loss_date = None
        self._candle_index = 0
        self._last_entry_candle = -10_000
        self._m15_bars.clear()
        self._m15_cur_high = self._m15_cur_low = self._m15_cur_close = None
        self._m15_count = 0
        self._m15_ema9 = self._m15_ema20 = None
        self._m15_prev_ema9 = self._m15_prev_ema20 = None
        self._m15_trend = 0
        self._m15_chop = 50.0
        self._m15_ready = False
        self._m15_last_bar = None
        self._m15_breakout_ref = None
        if self.hf_scalp:
            self.log(
                f"HF_SCALP enabled: max {self.max_trades_per_day} trades/day, "
                f"cooldown {self.min_candles_between_trades} candles, "
                f"RR {self.rr_normal:.1f}-{self.rr_trending:.1f} adaptive"
            )

    def on_stop(self) -> None:
        self.log("EMA9_20_CHOPScalpStrategy stopped")

    def on_candle(self, candle: Candle, zones: List[Any]) -> List[Signal]:
        """Main strategy logic - process M5 candle through all gates."""
        if candle.symbol != self.symbol or candle.timeframe != self.timeframe:
            return []

        signals = []
        self._candle_index += 1

        # Update price buffers
        self._close_prices.append(candle.close)
        self._high_prices.append(candle.high)
        self._low_prices.append(candle.low)
        self._body_sizes.append(candle.body_size)

        # Calculate ATR for CHOP
        if len(self._close_prices) >= 2:
            prev_close = self._close_prices[-2]
            tr = max(
                candle.high - candle.low,
                abs(candle.high - prev_close),
                abs(candle.low - prev_close)
            )
            self._atr_values.append(tr)

        # Warmup period
        self._warmup_candles += 1
        if self._warmup_candles < self._min_warmup:
            self._update_emas(candle.close)
            self._update_chop()
            # Keep aggregating M15 bars during warmup, otherwise the
            # higher-timeframe confirmation would lag ~30 candles behind.
            self._update_m15(candle)
            return []

        # Update indicators
        self._update_emas(candle.close)
        self._update_chop()
        self._update_ema_state(candle)
        self._update_m15(candle)
        
        self.debug(f"CANDLE close={candle.close:.3f} EMA9={self._ema9:.3f} EMA20={self._ema20:.3f} "
                   f"CHOP={self.chop_state.value:.2f} slope={self.chop_state.slope:.2f} "
                   f"regime={self.chop_state.regime} bull={self.ema_state.bullish_aligned} "
                   f"bear={self.ema_state.bearish_aligned} sep={self.ema_state.separation:.3f}")

        # Check daily loss reset
        self._check_daily_reset(candle.timestamp)

        # === GATE 4: In-Trade Management (always evaluated first) ===
        # Exits must be processed even when Gate 1 would block new entries,
        # otherwise open trades never see the CHOP-exhaustion / EMA20 exits.
        if self.trade_state.in_trade:
            mgmt_signal = self._gate4_in_trade_management(candle)
            if mgmt_signal:
                return [mgmt_signal]

        # Daily circuit breaker: stop opening new trades after N losses.
        if self.trade_state.daily_losses >= self.daily_loss_limit:
            self.debug(
                f"DAILY_LOSS_LIMIT reached ({self.trade_state.daily_losses}/{self.daily_loss_limit})"
                " - no new entries"
            )
            return signals

        # === High-frequency scalp mode ===
        if self.hf_scalp:
            return self._hf_entry_signals(candle)

        # === GATE 1: CHOP 14 Market Regime Check ===
        gate1_result = self._gate1_chop_check()
        self.debug(f"GATE1: {gate1_result['action']} | CHOP={self.chop_state.value:.2f} slope={self.chop_state.slope:.2f} regime={self.chop_state.regime}")
        
        if gate1_result["action"] in ("DO_NOT_TRADE", "NO_NEW_ENTRIES"):
            if gate1_result["action"] == "NO_NEW_ENTRIES" and self.trade_state.in_trade:
                signals.append(self._create_close_signal(candle, "CHOP_EXHAUSTED"))
                self._reset_trade_state()
            return signals

        # === GATE 2: EMA 9/20 Directional Alignment ===
        gate2_result = self._gate2_ema_alignment()
        self.debug(f"GATE2: {gate2_result['bias'] or gate2_result['action']} | EMA9={self._ema9:.3f} EMA20={self._ema20:.3f} sep={self.ema_state.separation:.3f}")
        
        if gate2_result["bias"] == "NONE":
            return signals

        # === GATE 3: Entry Execution ===
        if gate2_result["bias"] == "BULLISH":
            entry_signal = self._gate3a_bullish_entry(candle)
            if entry_signal:
                signals.append(entry_signal)
            else:
                self.debug("GATE3A: NO_ENTRY")
        elif gate2_result["bias"] == "BEARISH":
            entry_signal = self._gate3b_bearish_entry(candle)
            if entry_signal:
                signals.append(entry_signal)
            else:
                self.debug("GATE3B: NO_ENTRY")

        return signals

    # ==================== Indicator Calculations ====================

    def _update_emas(self, close: float) -> None:
        """Update EMAs incrementally."""
        alpha9 = 2.0 / (self.ema9_len + 1)
        if self._ema9 is None:
            self._ema9 = close
        else:
            self._prev_ema9 = self._ema9
            self._ema9 = alpha9 * close + (1 - alpha9) * self._ema9

        alpha20 = 2.0 / (self.ema20_len + 1)
        if self._ema20 is None:
            self._ema20 = close
        else:
            self._prev_ema20 = self._ema20
            self._ema20 = alpha20 * close + (1 - alpha20) * self._ema20

        # EMA50 higher-timeframe trend filter (M5).
        alpha50 = 2.0 / (self.ema50_len + 1)
        if self._ema50 is None:
            self._ema50 = close
        else:
            self._prev_ema50 = self._ema50
            self._ema50 = alpha50 * close + (1 - alpha50) * self._ema50

        self._ema9_history.append(self._ema9)
        self._ema20_history.append(self._ema20)

        # Detect crossovers
        if self._prev_ema9 is not None and self._prev_ema20 is not None:
            self._ema9_crossed_above_ema20 = (self._prev_ema9 <= self._prev_ema20 and self._ema9 > self._ema20)
            self._ema9_crossed_below_ema20 = (self._prev_ema9 >= self._prev_ema20 and self._ema9 < self._ema20)

    def _update_chop(self) -> None:
        """Calculate Choppiness Index (CHOP 14)."""
        if len(self._high_prices) < self.chop_len or len(self._atr_values) < self.chop_len:
            return

        highs = list(self._high_prices)[-self.chop_len:]
        lows = list(self._low_prices)[-self.chop_len:]
        atrs = list(self._atr_values)[-self.chop_len:]

        tr_sum = sum(atrs)
        highest_high = max(highs)
        lowest_low = min(lows)
        price_range = highest_high - lowest_low

        if price_range > 0:
            chop = 100 * math.log10(tr_sum / price_range) / math.log10(self.chop_len)
            self.chop_state.prev_value = self.chop_state.value
            self.chop_state.value = chop
            self.chop_state.slope = chop - self.chop_state.prev_value
            self._chop_values.append(chop)

            # Update rolling max for "previous high >= 55" check
            self.chop_state.rolling_max_20 = max(list(self._chop_values)[-20:]) if len(self._chop_values) >= 20 else max(self._chop_values)
            self.chop_state.was_above_55 = self.chop_state.rolling_max_20 >= 55.0

            # Determine regime
            if chop <= self.chop_exhausted:
                self.chop_state.regime = "CHOP_EXHAUSTED"
            elif chop > self.chop_chop_min and self.chop_state.slope >= 0:
                self.chop_state.regime = "CHOP_SIDEWAYS"
            elif (self.chop_state.was_above_55 and 
                  self.chop_green_min <= chop <= self.chop_green_max and 
                  self.chop_state.slope < self.chop_sharply_down_threshold):
                self.chop_state.regime = "CHOP_GREEN_LIGHT"
            else:
                self.chop_state.regime = "CHOP_TRANSITION"

    def _update_ema_state(self, candle: Candle) -> None:
        """Update EMA pair state for Gate 2."""
        if self._ema9 is None or self._ema20 is None:
            return

        # Slopes
        if self._prev_ema9 is not None:
            self.ema_state.ema9_slope = self._ema9 - self._prev_ema9
        if self._prev_ema20 is not None:
            self.ema_state.ema20_slope = self._ema20 - self._prev_ema20

        self.ema_state.ema9 = self._ema9
        self.ema_state.ema20 = self._ema20
        self.ema_state.separation = abs(self._ema9 - self._ema20)

        # Alignment checks
        self.ema_state.bullish_aligned = (
            self._ema9 > self._ema20 and
            self.ema_state.ema9_slope > 0 and
            self.ema_state.ema20_slope > 0
        )
        self.ema_state.bearish_aligned = (
            self._ema9 < self._ema20 and
            self.ema_state.ema9_slope < 0 and
            self.ema_state.ema20_slope < 0
        )
        self.ema_state.touching = self.ema_state.separation < self.clean_space_min

        # Price position
        self.ema_state.price_above_both = candle.close > self._ema9 and candle.close > self._ema20
        self.ema_state.price_below_both = candle.close < self._ema9 and candle.close < self._ema20

    # ==================== Gate Implementations ====================

    def _gate1_chop_check(self) -> Dict[str, Any]:
        """GATE 1: CHOP 14 Market Regime Check."""
        chop = self.chop_state.value
        slope = self.chop_state.slope
        regime = self.chop_state.regime

        # RULE G1_SIDEWAYS: CHOP > 55 OR slope flat/up
        if chop > self.chop_chop_min or slope >= 0:
            return {"action": "DO_NOT_TRADE", "reason": "sideways_chop"}

        # RULE G1_EXHAUSTED: CHOP <= 38.2
        if chop <= self.chop_exhausted:
            return {"action": "NO_NEW_ENTRIES", "reason": "trend_exhausted"}

        # RULE G1_GREEN_LIGHT: was above 55, now 38.5-52, sharply down
        if (self.chop_state.was_above_55 and
            self.chop_green_min <= chop <= self.chop_green_max and
            slope < self.chop_sharply_down_threshold):
            return {"action": "GREEN_LIGHT", "reason": "proceed"}

        return {"action": "DO_NOT_TRADE", "reason": "chop_not_ready"}

    def _gate2_ema_alignment(self) -> Dict[str, Any]:
        """GATE 2: EMA 9/20 Directional Alignment."""
        # WAIT conditions
        if self.ema_state.touching:
            return {"bias": "NONE", "action": "WAIT", "reason": "emas_touching"}

        # BULLISH: EMA9 > EMA20, both up, price above both
        if (self.ema_state.bullish_aligned and 
            self.ema_state.price_above_both):
            return {"bias": "BULLISH"}

        # BEARISH: EMA9 < EMA20, both down, price below both
        if (self.ema_state.bearish_aligned and 
            self.ema_state.price_below_both):
            return {"bias": "BEARISH"}

        return {"bias": "NONE", "action": "WAIT", "reason": "no_alignment"}

    def _gate3a_bullish_entry(self, candle: Candle) -> Optional[Signal]:
        """GATE 3A: Bullish Buy Execution."""
        # SCENARIO 1: Fresh Breakout Crossover
        if (self._ema9_crossed_above_ema20 and
            self.chop_state.was_above_55 and
            self.chop_state.rolling_max_20 > 60.0 and
            candle.is_bullish and
            candle.body_size > self._avg_body_size() * self.min_body_ratio_breakout and
            candle.close > self._ema9 and
            candle.close > self._ema20 and
            self.chop_state.value < self.chop_green_max):
            
            return self._create_buy_signal(candle, "FRESH_BREAKOUT")

        # SCENARIO 2: Trend Pullback Continuation
        if self._check_pullback_bullish(candle):
            return self._create_buy_signal(candle, "PULLBACK_CONTINUATION")

        # DO NOT CHASE
        if candle.close > self._ema9 + self.stretch_threshold:
            self.debug("GATE3A: PRICE_STRETCHED - WAIT_FOR_DIP")
            return None

        return None

    def _gate3b_bearish_entry(self, candle: Candle) -> Optional[Signal]:
        """GATE 3B: Bearish Sell Execution."""
        # SCENARIO 1: Fresh Breakdown Crossover
        if (self._ema9_crossed_below_ema20 and
            self.chop_state.rolling_max_20 >= self.chop_prev_high_min and
            candle.is_bearish and
            candle.body_size > self._avg_body_size() * self.min_body_ratio_breakout and
            candle.close < self._ema9 and
            candle.close < self._ema20 and
            self.chop_state.value < self.chop_green_max):
            
            return self._create_sell_signal(candle, "FRESH_BREAKDOWN")

        # SCENARIO 2: Trend Pullback Continuation
        if self._check_pullback_bearish(candle):
            return self._create_sell_signal(candle, "PULLBACK_CONTINUATION")

        # DO NOT CHASE
        if candle.close < self._ema9 - self.stretch_threshold:
            self.debug("GATE3B: PRICE_STRETCHED - WAIT_FOR_BOUNCE")
            return None

        return None

    def _check_pullback_bullish(self, candle: Candle) -> bool:
        """Check for bullish pullback: 1-3 red candles touch EMA9/20 without closing below EMA20, then green close above EMA9."""
        candles = self.get_candles(self.symbol)
        if len(candles) < 5 or len(self._ema9_history) < 5 or len(self._ema20_history) < 5:
            return False

        # Need current candle to be green and close above EMA9
        if not (candle.is_bullish and candle.close > self._ema9):
            return False

        # Look back 1-3 candles for red pullback to EMA9/20
        pullback_count = 0
        for i in range(1, min(self.max_pullback_candles + 1, len(candles))):
            if i >= len(candles) or i >= len(self._ema9_history) or i >= len(self._ema20_history):
                break
            prev_candle = candles[-i-1]
            ema9_at_candle = self._ema9_history[-i-1]
            ema20_at_candle = self._ema20_history[-i-1]

            if (prev_candle.is_bearish and 
                prev_candle.low <= ema9_at_candle and 
                prev_candle.close > ema20_at_candle and
                prev_candle.body_size < self._avg_body_size() * self.min_body_ratio_pullback):
                pullback_count += 1
            else:
                break

        return 1 <= pullback_count <= self.max_pullback_candles

    def _check_pullback_bearish(self, candle: Candle) -> bool:
        """Check for bearish pullback: 1-3 green candles touch EMA9/20 without closing above EMA20, then red close below EMA9."""
        candles = self.get_candles(self.symbol)
        if len(candles) < 5 or len(self._ema9_history) < 5 or len(self._ema20_history) < 5:
            return False

        # Need current candle to be red and close below EMA9
        if not (candle.is_bearish and candle.close < self._ema9):
            return False

        # Look back 1-3 candles for green pullback to EMA9/20
        pullback_count = 0
        for i in range(1, min(self.max_pullback_candles + 1, len(candles))):
            if i >= len(candles) or i >= len(self._ema9_history) or i >= len(self._ema20_history):
                break
            prev_candle = candles[-i-1]
            ema9_at_candle = self._ema9_history[-i-1]
            ema20_at_candle = self._ema20_history[-i-1]

            if (prev_candle.is_bullish and 
                prev_candle.high >= ema9_at_candle and 
                prev_candle.close < ema20_at_candle and
                prev_candle.body_size < self._avg_body_size() * self.min_body_ratio_pullback):
                pullback_count += 1
            else:
                break

        return 1 <= pullback_count <= self.max_pullback_candles

    def _avg_body_size(self) -> float:
        """Average body size of last 20 candles."""
        if not self._body_sizes:
            return 1.0
        recent = list(self._body_sizes)[-20:]
        return sum(recent) / len(recent)

    def _gate4_in_trade_management(self, candle: Candle) -> Optional[Signal]:
        """GATE 4: In-Trade Management (Exit Overrides in Order)."""
        if not self.trade_state.in_trade:
            return None

        # EXIT 1: TP Hit
        if self.trade_state.side == "LONG" and candle.high >= self.trade_state.take_profit:
            return self._create_close_signal(candle, "TP_HIT")
        if self.trade_state.side == "SHORT" and candle.low <= self.trade_state.take_profit:
            return self._create_close_signal(candle, "TP_HIT")

        # EXIT 2: CHOP Exhausted (<= 38.2) - optional (HF mode lets TP/SL run)
        if self.use_chop_exit and self.chop_state.value <= self.chop_exhausted:
            return self._create_close_signal(candle, "CHOP_EXHAUSTED")

        # EXIT 3: Full 5m candle closes past EMA 20 against direction (optional)
        if self.use_ema20_exit:
            if self.trade_state.side == "LONG" and candle.close < self._ema20:
                return self._create_close_signal(candle, "EMA20_CLOSE_AGAINST")
            if self.trade_state.side == "SHORT" and candle.close > self._ema20:
                return self._create_close_signal(candle, "EMA20_CLOSE_AGAINST")

        # EXIT 4: SL Hit (handled by execution engine, but defensive)
        if self.trade_state.side == "LONG" and candle.low <= self.trade_state.stop_loss:
            return self._create_close_signal(candle, "SL_HIT")
        if self.trade_state.side == "SHORT" and candle.high >= self.trade_state.stop_loss:
            return self._create_close_signal(candle, "SL_HIT")

        return None

    # ==================== M15 Confirmation (M5 -> M15 aggregation) ====================

    def _update_m15(self, candle: Candle) -> None:
        """Aggregate M5 candles into M15 bars and update M15 trend/CHOP."""
        if self._m15_cur_high is None:
            self._m15_cur_high = candle.high
            self._m15_cur_low = candle.low
        else:
            self._m15_cur_high = max(self._m15_cur_high, candle.high)
            self._m15_cur_low = min(self._m15_cur_low, candle.low)
        self._m15_cur_close = candle.close
        self._m15_count += 1

        if self._m15_count < 3:
            # The current candle is inside the still-forming M15 bar, so the
            # breakout reference remains the last fully completed bar.
            self._m15_breakout_ref = self._m15_last_bar
            return

        h = self._m15_cur_high
        low = self._m15_cur_low
        c = self._m15_cur_close

        # The bar that just closed contains the current candle, so a breakout
        # must be measured against the previously completed M15 bar.
        self._m15_breakout_ref = self._m15_last_bar
        self._m15_last_bar = (h, low, c)
        self._m15_bars.append((h, low, c))

        # M15 EMAs
        self._m15_prev_ema9 = self._m15_ema9
        self._m15_prev_ema20 = self._m15_ema20
        a9 = 2.0 / (self.m15_ema9_len + 1)
        a20 = 2.0 / (self.m15_ema20_len + 1)
        self._m15_ema9 = c if self._m15_ema9 is None else a9 * c + (1 - a9) * self._m15_ema9
        self._m15_ema20 = c if self._m15_ema20 is None else a20 * c + (1 - a20) * self._m15_ema20

        # M15 trend: EMA9/20 alignment plus EMA9 slope, with a separation floor.
        if self._m15_ema9 is not None and self._m15_ema20 is not None:
            slope9 = (
                self._m15_ema9 - self._m15_prev_ema9
                if self._m15_prev_ema9 is not None else 0.0
            )
            sep = self._m15_ema9 - self._m15_ema20
            if sep > self.m15_min_trend_sep and slope9 > 0:
                self._m15_trend = 1
            elif sep < -self.m15_min_trend_sep and slope9 < 0:
                self._m15_trend = -1
            else:
                self._m15_trend = 0

        self._m15_chop = self._calc_chop_bars(list(self._m15_bars), self.m15_chop_len)
        self._m15_ready = len(self._m15_bars) >= max(self.m15_chop_len, self.m15_ema20_len) + 2

        # Reset the in-progress M15 bar.
        self._m15_count = 0
        self._m15_cur_high = None
        self._m15_cur_low = None

    @staticmethod
    def _calc_chop_bars(bars, n: int) -> float:
        """Choppiness Index over a list of (high, low, close) bars."""
        if len(bars) < n + 1:
            return 50.0
        subset = bars[-(n + 1):]
        highs = [b[0] for b in subset]
        lows = [b[1] for b in subset]
        closes = [b[2] for b in subset]
        tr_sum = 0.0
        for i in range(1, n + 1):
            tr = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )
            tr_sum += tr
        hh = max(highs[1:])
        ll = min(lows[1:])
        if hh - ll <= 0 or tr_sum <= 0:
            return 50.0
        return 100.0 * math.log10(tr_sum / (hh - ll)) / math.log10(n)

    def _hf_trigger_quality_ok(self, candle: Candle, direction: str) -> bool:
        """Quality gate applied to the candle that triggers an HF entry.

        Every check is disabled by default, so the strategy behaves exactly
        as before unless the corresponding config key is set.

        - body ratio      : how much of the candle's range is real body
                            (a decisive, marubozu-style trigger bar)
        - close position  : how far the close sits toward the trade direction
        - ret3            : 3-bar momentum in the trade direction
        - distance to EMA : extension from EMA9 / distance from EMA50
        """
        if self.hf_min_body_ratio <= 0 and self.hf_max_body_ratio >= 1 and \
                self.hf_min_close_pos <= 0 and self.hf_max_close_pos >= 1 and \
                self.hf_min_ret3 <= 0 and self.hf_min_ret12 <= 0 and \
                self.hf_max_atr >= 1e9 and self.hf_min_dist_ema9 <= 0 and \
                self.hf_max_dist_ema50 >= 1e9 and self.hf_min_dist_ema50 <= 0:
            return True

        if self.hf_max_atr < 1e9 and self._atr_values:
            if self._atr() > self.hf_max_atr:
                return False

        rng = candle.high - candle.low
        if rng > 0:
            body_ratio = abs(candle.close - candle.open) / rng
            if body_ratio < self.hf_min_body_ratio:
                return False
            if body_ratio > self.hf_max_body_ratio:
                return False
            if direction == "buy":
                close_pos = (candle.close - candle.low) / rng
            else:
                close_pos = (candle.high - candle.close) / rng
            if close_pos < self.hf_min_close_pos:
                return False
            if close_pos > self.hf_max_close_pos:
                return False

        if self.hf_min_ret3 > 0 or self.hf_min_ret12 > 0:
            candles = self.get_candles(self.symbol)
            if not candles:
                # no history yet -> the momentum requirement cannot be met
                return False
            # the engine appends the current candle before on_candle()
            has_current = candles[-1].timestamp == candle.timestamp
            for bars, threshold in ((3, self.hf_min_ret3), (12, self.hf_min_ret12)):
                if threshold <= 0:
                    continue
                idx = -(bars + 1) if has_current else -bars
                if len(candles) < abs(idx):
                    return False
                ref = candles[idx].close
                mom = candle.close - ref
                if direction == "buy" and mom < threshold:
                    return False
                if direction == "sell" and mom > -threshold:
                    return False

        if self.hf_min_dist_ema9 > 0 and self._ema9 is not None:
            # directional: how far the close sits beyond EMA9 in the trade
            # direction (long: above EMA9, short: below EMA9)
            if direction == "buy":
                dist = candle.close - self._ema9
            else:
                dist = self._ema9 - candle.close
            if dist < self.hf_min_dist_ema9:
                return False

        if self.hf_max_dist_ema50 < 1e9 and self._ema50 is not None:
            # directional: how far the close has run beyond EMA50 in the
            # trade direction; blocks chasing over-extended moves
            if direction == "buy":
                dist = candle.close - self._ema50
            else:
                dist = self._ema50 - candle.close
            if dist > self.hf_max_dist_ema50:
                return False

        if self.hf_min_dist_ema50 > 0 and self._ema50 is not None:
            # directional: price must already be at least this far from
            # EMA50 in the trade direction (trend continuation, not reversal)
            if direction == "buy":
                dist = candle.close - self._ema50
            else:
                dist = self._ema50 - candle.close
            if dist < self.hf_min_dist_ema50:
                return False

        return True

    def _hf_stop_price(self, candle: Candle, direction: str, atr: float,
                       swing_extreme: float) -> float:
        """Stop price for an HF entry.

        With `hf_use_atr_stop` the risk is ATR-normalised (ATR x
        atr_stop_mult); otherwise the structural swing extreme is used.
        """
        if self.hf_use_atr_stop:
            if direction == "buy":
                return candle.close - atr * self.atr_stop_mult
            return candle.close + atr * self.atr_stop_mult
        return swing_extreme

    # ==================== High-Frequency Scalp Mode ====================

    def _hf_entry_signals(self, candle: Candle) -> List[Signal]:
        """Relaxed, higher-frequency pullback-continuation scalp.

        Trade with the EMA 9/20 trend after a short pullback into EMA9, entering
        on the reversal candle. Stops sit beyond the pullback low/high plus an
        ATR buffer, targets use adaptive 1:2 / 1:3 R:R.
        """
        signals: List[Signal] = []

        if self.trade_state.in_trade:
            return signals
        if self.trade_state.trades_today >= self.max_trades_per_day:
            self.debug(
                f"HF_MAX_TRADES reached ({self.trade_state.trades_today}/"
                f"{self.max_trades_per_day})"
            )
            return signals
        if self.hf_side_filter in ("long", "short"):
            wanted = 1 if self.hf_side_filter == "long" else -1
            if self._m15_trend != 0 and self._m15_trend != wanted:
                return signals
        if self._candle_index - self._last_entry_candle < self.min_candles_between_trades:
            return signals
        if self.chop_state.value <= 0 or self.chop_state.value > self.chop_max_for_entry:
            return signals
        if self.ema_state.separation < self.min_separation:
            return signals

        atr = self._atr()
        if atr < self.min_atr:
            return signals

        hour = candle.timestamp.hour
        if not (self.hf_session_start <= hour < self.hf_session_end):
            return signals

        # === M15 confirmation: higher timeframe gates the direction ===
        m15_long_ok = True
        m15_short_ok = True
        if self.use_m15_confirm:
            if not self._m15_ready:
                return signals
            if self.m15_confirm_mode in ("trend", "both"):
                m15_long_ok = self._m15_trend > 0
                m15_short_ok = self._m15_trend < 0
            if self.m15_confirm_mode in ("chop", "both"):
                chop_ok = self._m15_chop <= self.m15_confirm_chop_max
                m15_long_ok = m15_long_ok and chop_ok
                m15_short_ok = m15_short_ok and chop_ok

        htf_up = htf_down = True
        if self.use_htf_filter and self._ema50 is not None:
            slope50 = (
                self._ema50 - self._prev_ema50
                if self._prev_ema50 is not None else 0.0
            )
            htf_up = candle.close > self._ema50 and slope50 > 0
            htf_down = candle.close < self._ema50 and slope50 < 0

        candles = self.get_candles(self.symbol)
        lookback = self.pullback_lookback
        if len(candles) < lookback + 2 or len(self._ema9_history) < lookback + 2:
            return signals

        # Trend must be real: EMA20 slope aligned, not just EMA9 above EMA20.
        trend_up = self._ema9 > self._ema20 and self.ema_state.ema20_slope > 0
        trend_down = self._ema9 < self._ema20 and self.ema_state.ema20_slope < 0

        if self.hf_entry_style in ("m15_breakout", "m15_combo"):
            # M15 trend confirms direction; M5 closes beyond the prior M15 bar.
            if not self._m15_ready or self._m15_breakout_ref is None:
                return signals
            ph, pl, _pc = self._m15_breakout_ref
            if self._m15_trend > 0 and m15_long_ok and candle.is_bullish and candle.close > ph:
                sl_price = min(pl, candle.close - atr * self.atr_stop_mult) - self.sl_buffer_ema20
                sl_price = self._hf_stop_price(candle, "buy", atr, sl_price)
                if not self._hf_trigger_quality_ok(candle, "buy"):
                    return signals
                signals.append(
                    self._create_buy_signal(candle, "HF_M15_BREAKOUT", sl_price=sl_price)
                )
                return signals
            if self._m15_trend < 0 and m15_short_ok and candle.is_bearish and candle.close < pl:
                sl_price = max(ph, candle.close + atr * self.atr_stop_mult) + self.sl_buffer_ema20
                sl_price = self._hf_stop_price(candle, "sell", atr, sl_price)
                if not self._hf_trigger_quality_ok(candle, "sell"):
                    return signals
                signals.append(
                    self._create_sell_signal(candle, "HF_M15_BREAKOUT", sl_price=sl_price)
                )
                return signals
            if self.hf_entry_style == "m15_breakout":
                return signals
            # m15_combo: no breakout this bar, fall through to the M5 pullback.

        if self.hf_entry_style == "momentum":
            # Enter immediately on a directional candle closing beyond EMA9.
            if trend_up and htf_up and m15_long_ok and candle.is_bullish and candle.close > self._ema9:
                if (candle.close - self._ema9) <= self.stretch_threshold:
                    sl_price = candle.close - atr * self.atr_stop_mult - self.sl_buffer_ema20
                    sl_price = self._hf_stop_price(candle, "buy", atr, sl_price)
                    if not self._hf_trigger_quality_ok(candle, "buy"):
                        return signals
                    signals.append(
                        self._create_buy_signal(candle, "HF_MOMENTUM", sl_price=sl_price)
                    )
                return signals
            if trend_down and htf_down and m15_short_ok and candle.is_bearish and candle.close < self._ema9:
                if (self._ema9 - candle.close) <= self.stretch_threshold:
                    sl_price = candle.close + atr * self.atr_stop_mult + self.sl_buffer_ema20
                    sl_price = self._hf_stop_price(candle, "sell", atr, sl_price)
                    if not self._hf_trigger_quality_ok(candle, "sell"):
                        return signals
                    signals.append(
                        self._create_sell_signal(candle, "HF_MOMENTUM", sl_price=sl_price)
                    )
                return signals
            return signals

        if trend_up and htf_up and m15_long_ok and candle.is_bullish and candle.close > self._ema9:
            # Did price pull back into EMA9 during the last few candles?
            touched = False
            swing_low = candle.low
            for i in range(1, lookback + 1):
                prev = candles[-i - 1]
                ema9_prev = self._ema9_history[-i - 1]
                swing_low = min(swing_low, prev.low)
                if prev.low <= ema9_prev:
                    touched = True
            if touched and (candle.close - self._ema9) <= self.stretch_threshold:
                sl_price = min(swing_low, candle.close - atr * self.atr_stop_mult) - self.sl_buffer_ema20
                sl_price = self._hf_stop_price(candle, "buy", atr, sl_price)
                if not self._hf_trigger_quality_ok(candle, "buy"):
                    return signals
                signals.append(self._create_buy_signal(candle, "HF_PULLBACK", sl_price=sl_price))
            return signals

        if trend_down and htf_down and m15_short_ok and candle.is_bearish and candle.close < self._ema9:
            touched = False
            swing_high = candle.high
            for i in range(1, lookback + 1):
                prev = candles[-i - 1]
                ema9_prev = self._ema9_history[-i - 1]
                swing_high = max(swing_high, prev.high)
                if prev.high >= ema9_prev:
                    touched = True
            if touched and (self._ema9 - candle.close) <= self.stretch_threshold:
                sl_price = max(swing_high, candle.close + atr * self.atr_stop_mult) + self.sl_buffer_ema20
                sl_price = self._hf_stop_price(candle, "sell", atr, sl_price)
                if not self._hf_trigger_quality_ok(candle, "sell"):
                    return signals
                signals.append(self._create_sell_signal(candle, "HF_PULLBACK", sl_price=sl_price))
            return signals

        return signals

    def _atr(self, period: int = 14) -> float:
        """Average true range from the TR buffer."""
        if not self._atr_values:
            return 0.0
        recent = list(self._atr_values)[-period:]
        return sum(recent) / len(recent)

    def _current_risk_reward(self) -> float:
        """Adaptive R:R: 1:3 in a strong trend, 1:2 otherwise."""
        if not self.adaptive_rr:
            return self.risk_reward
        strong_trend = (
            self.ema_state.separation >= self.trend_sep_threshold
            or self.chop_state.value <= 45.0
        )
        return self.rr_trending if strong_trend else self.rr_normal

    # ==================== Signal Creation ====================

    def _create_buy_signal(self, candle: Candle, scenario: str,
                           sl_price: Optional[float] = None) -> Signal:
        """Create BUY signal with SL/TP."""
        if sl_price is None:
            # SL behind EMA20, but cap max distance from entry.
            sl_price = self._ema20 - self.sl_buffer_ema20
        sl_price = max(sl_price, candle.close - self.max_sl_distance)
        risk = candle.close - sl_price
        rr = self._current_risk_reward()
        tp_price = candle.close + (risk * rr)

        return Signal(
            signal_type=SignalType.BUY,
            symbol=self.symbol,
            entry_price=candle.close,
            stop_loss=sl_price,
            take_profit=tp_price,
            size=self.fixed_lot,
            strength=SignalStrength.STRONG,
            reason=f"BUY_{scenario}: EMA9={self._ema9:.2f} EMA20={self._ema20:.2f} CHOP={self.chop_state.value:.2f}",
            candle=candle,
            metadata={
                "strategy": "v1.3_ema9_20_chop",
                "scenario": scenario,
                "ema9": self._ema9,
                "ema20": self._ema20,
                "chop": self.chop_state.value,
                "chop_regime": self.chop_state.regime,
            }
        )

    def _create_sell_signal(self, candle: Candle, scenario: str,
                            sl_price: Optional[float] = None) -> Signal:
        """Create SELL signal with SL/TP."""
        if sl_price is None:
            # SL behind EMA20, but cap max distance from entry.
            sl_price = self._ema20 + self.sl_buffer_ema20
        sl_price = min(sl_price, candle.close + self.max_sl_distance)
        risk = sl_price - candle.close
        rr = self._current_risk_reward()
        tp_price = candle.close - (risk * rr)

        return Signal(
            signal_type=SignalType.SELL,
            symbol=self.symbol,
            entry_price=candle.close,
            stop_loss=sl_price,
            take_profit=tp_price,
            size=self.fixed_lot,
            strength=SignalStrength.STRONG,
            reason=f"SELL_{scenario}: EMA9={self._ema9:.2f} EMA20={self._ema20:.2f} CHOP={self.chop_state.value:.2f}",
            candle=candle,
            metadata={
                "strategy": "v1.3_ema9_20_chop",
                "scenario": scenario,
                "ema9": self._ema9,
                "ema20": self._ema20,
                "chop": self.chop_state.value,
                "chop_regime": self.chop_state.regime,
            }
        )

    def _create_close_signal(self, candle: Candle, reason: str) -> Signal:
        """Create close signal for current position."""
        signal_type = SignalType.CLOSE_LONG if self.trade_state.side == "LONG" else SignalType.CLOSE_SHORT
        return Signal(
            signal_type=signal_type,
            symbol=self.symbol,
            entry_price=candle.close,
            strength=SignalStrength.MODERATE,
            reason=reason,
            candle=candle,
            metadata={"exit_reason": reason}
        )

    def _reset_trade_state(self) -> None:
        """Reset trade state after position close."""
        self.trade_state.in_trade = False
        self.trade_state.side = None
        self.trade_state.entry_price = 0.0
        self.trade_state.stop_loss = 0.0
        self.trade_state.take_profit = 0.0
        self.trade_state.entry_time = None

    def _check_daily_reset(self, timestamp: datetime) -> None:
        """Reset daily counters at the start of a new simulated day."""
        if self.trade_state.last_loss_date is None:
            self.trade_state.last_loss_date = timestamp.date()
        elif timestamp.date() > self.trade_state.last_loss_date:
            self.trade_state.daily_losses = 0
            self.trade_state.trades_today = 0
            self.trade_state.last_loss_date = timestamp.date()
            self.debug("HF_DAILY_RESET losses=0 trades_today=0")

    def on_position_update(self, position) -> None:
        """Track position updates for trade state."""
        if position.symbol != self.symbol:
            return

        # The same callback fires when a position closes; do not re-mark it
        # as an open trade then.
        if getattr(position, "closed_at", None) is not None:
            return

        if position.side.value == "LONG" and not self.trade_state.in_trade:
            self.trade_state.in_trade = True
            self.trade_state.side = "LONG"
            self.trade_state.entry_price = position.entry_price
            self.trade_state.stop_loss = position.stop_loss or 0
            self.trade_state.take_profit = position.take_profit or 0
            self.trade_state.entry_time = position.opened_at
            self.trade_state.trades_today += 1
            self._last_entry_candle = self._candle_index
        elif position.side.value == "SHORT" and not self.trade_state.in_trade:
            self.trade_state.in_trade = True
            self.trade_state.side = "SHORT"
            self.trade_state.entry_price = position.entry_price
            self.trade_state.stop_loss = position.stop_loss or 0
            self.trade_state.take_profit = position.take_profit or 0
            self.trade_state.entry_time = position.opened_at
            self.trade_state.trades_today += 1
            self._last_entry_candle = self._candle_index

    def on_zone_update(self, zone, event: str) -> None:
        """Not used for this strategy (no zones)."""
        pass

    def record_trade_result(self, pnl: float) -> None:
        """Record trade result for daily loss tracking."""
        if pnl < 0:
            self.trade_state.daily_losses += 1
            if self.trade_state.daily_losses >= self.daily_loss_limit:
                self.log(f"DAILY LOSS LIMIT REACHED: {self.trade_state.daily_losses} losses - stopping for day")
        self._reset_trade_state()

    def get_state_summary(self) -> Dict[str, Any]:
        """Get current strategy state for debugging."""
        return {
            "ema9": self._ema9,
            "ema20": self._ema20,
            "ema_separation": self.ema_state.separation,
            "bullish_aligned": self.ema_state.bullish_aligned,
            "bearish_aligned": self.ema_state.bearish_aligned,
            "chop": self.chop_state.value,
            "chop_slope": self.chop_state.slope,
            "chop_regime": self.chop_state.regime,
            "chop_was_above_55": self.chop_state.was_above_55,
            "in_trade": self.trade_state.in_trade,
            "trade_side": self.trade_state.side,
            "daily_losses": self.trade_state.daily_losses,
        }


def create_ema9_20_chop_strategy(
    event_engine: EventEngine,
    portfolio: Portfolio,
    config: Optional[Dict[str, Any]] = None,
) -> EMA9_20_CHOPScalpStrategy:
    """Factory function to create EMA9_20_CHOPScalpStrategy with default config."""
    default_config = {
        "name": "EMA9_20_CHOP_Scalp_Gold_M5",
        "symbol": "XAUUSD",
        "timeframe": "M5",
        "ema9_len": 9,
        "ema20_len": 20,
        "chop_len": 14,
        "chop_exhausted": 38.2,
        "chop_green_max": 52.0,
        "chop_chop_min": 55.0,
        "chop_green_min": 38.5,
        "chop_prev_high_min": 55.0,
        "chop_sharply_down_threshold": -1.5,
        "sl_buffer_ema20": 1.50,
        "risk_reward": 2.0,
        "fixed_lot": 0.03,
        "max_pullback_candles": 3,
        "min_body_ratio_pullback": 0.5,
        "min_body_ratio_breakout": 1.5,
        "stretch_threshold": 2.0,
        "clean_space_min": 0.30,
        "risk_per_trade_pct": 100.0,
        "daily_loss_limit": 2,
        "enabled": True,
    }
    if config:
        default_config.update(config)

    strategy = EMA9_20_CHOPScalpStrategy(default_config, event_engine, portfolio)

    # Register strategy
    from strategies.strategy_registry import StrategyRegistry
    StrategyRegistry.register_strategy("ema9_20_chop", EMA9_20_CHOPScalpStrategy)

    return strategy