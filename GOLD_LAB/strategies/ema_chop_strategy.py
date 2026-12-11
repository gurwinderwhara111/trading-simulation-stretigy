"""
3-EMA + Choppiness Index Strategy for Gold (M5 timeframe only).
Based on the complete trading manual: EMA 9, EMA 20, EMA 50 + CHOP 14.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from collections import deque

from strategies.base_strategy import BaseStrategy, Signal, SignalType, SignalStrength, Candle, Zone
from core.event_engine import EventEngine, EventType
from core.portfolio import Portfolio, Position, PositionSide


@dataclass
class EMARibbonState:
    """State of the 3-EMA ribbon."""
    ema9: float = 0.0
    ema20: float = 0.0
    ema50: float = 0.0
    slope_ema9: float = 0.0
    slope_ema20: float = 0.0
    slope_ema50: float = 0.0
    bullish_fan: bool = False
    bearish_fan: bool = False
    tangled: bool = False
    price_above_ema9: bool = False
    price_below_ema9: bool = False
    distance_to_ema50: float = 0.0  # In price units


@dataclass
class CHOPState:
    """State of the Choppiness Index."""
    value: float = 50.0
    prev_value: float = 50.0
    slope: float = 0.0  # Negative = trending, Positive = chopping
    regime: str = "UNKNOWN"  # CHOP_HIGH, CHOP_TRENDING, CHOP_EXHAUSTED
    was_high: bool = False


@dataclass
class TradeState:
    """Track in-trade management state."""
    in_trade: bool = False
    side: Optional[str] = None  # "LONG" or "SHORT"
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    entry_time: Optional[datetime] = None
    highest_since_entry: float = 0.0
    lowest_since_entry: float = 0.0
    chop_exhaustion_exit: bool = False
    ema20_close_exit: bool = False


class EMAChopStrategy(BaseStrategy):
    """
    3-EMA + Choppiness Index Strategy for Gold (M5).
    
    Gates (from manual):
    GATE 1: Spread check (adapted for Gold)
    GATE 2: CHOP 14 regime check (5m)
    GATE 3: 3-EMA alignment & distance to EMA 50
    GATE 4A/4B: Bullish/Bearish trigger (pullback to EMA 9/20, confirmation candle)
    GATE 5: In-trade management (TP, CHOP exhaustion, EMA 20 close against, SL)
    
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
        
        # === Strategy Parameters (Gold-adapted) ===
        self.symbol = config.get("symbol", "XAUUSD")
        self.timeframe = config.get("timeframe", "M5")
        
        # EMA lengths
        self.ema9_len = config.get("ema9_len", 9)
        self.ema20_len = config.get("ema20_len", 20)
        self.ema50_len = config.get("ema50_len", 50)
        
        # CHOP settings
        self.chop_len = config.get("chop_len", 14)
        self.chop_high_threshold = config.get("chop_high_threshold", 55.0)
        self.chop_trend_threshold = config.get("chop_trend_threshold", 52.0)
        self.chop_exhaustion_threshold = config.get("chop_exhaustion_threshold", 38.2)
        
        # Gold-specific parameters (converted from pips)
        # Standard Gold: 1 pip = $0.10 per 0.01 lot = $10 per lot
        # 10 pip SL = $100 risk per lot
        # At 0.5% risk on $5000 = $25 risk = 0.25 lots? No, that's too big.
        # Let's use: SL $3.50 behind EMA 20, TP $7.00 (1:2)
        self.sl_distance = config.get("sl_distance", 3.50)  # $ behind EMA 20
        self.tp_distance = config.get("tp_distance", 7.00)  # $ (1:2 R:R)
        self.max_sl_distance = config.get("max_sl_distance", 4.00)  # Max $ SL
        
        # EMA 50 distance threshold (was 8 pips forex)
        # For Gold, price moves are larger - use $5.00
        self.max_ema50_distance = config.get("max_ema50_distance", 5.00)  # $ from EMA 50
        
        # Spread filter (Gold typical spread $0.30-0.50)
        self.max_spread = config.get("max_spread", 0.60)  # $ max spread
        
        # Pullback candles allowed
        self.max_pullback_candles = config.get("max_pullback_candles", 3)
        
        # Risk settings
        self.risk_per_trade_pct = config.get("risk_per_trade_pct", 0.5)  # 0.5%
        self.max_daily_losses = config.get("max_daily_losses", 2)
        
        # === Internal State ===
        self.ema_ribbon = EMARibbonState()
        self.chop_state = CHOPState()
        self.trade_state = TradeState()
        
        # Calculation buffers
        self._close_prices: deque = deque(maxlen=max(self.ema50_len, self.chop_len) + 50)
        self._high_prices: deque = deque(maxlen=self.chop_len + 50)
        self._low_prices: deque = deque(maxlen=self.chop_len + 50)
        self._atr_values: deque = deque(maxlen=self.chop_len + 50)
        
        # EMA history for pullback detection (store EMA values for each candle)
        self._ema9_history: deque = deque(maxlen=100)
        self._ema20_history: deque = deque(maxlen=100)
        self._ema50_history: deque = deque(maxlen=100)
        
        # EMA values (calculated incrementally)
        self._ema9: Optional[float] = None
        self._ema20: Optional[float] = None
        self._ema50: Optional[float] = None
        self._prev_ema9: Optional[float] = None
        self._prev_ema20: Optional[float] = None
        self._prev_ema50: Optional[float] = None
        
        # CHOP calculation
        self._chop_values: deque = deque(maxlen=50)
        
        # Daily loss tracking
        self._daily_losses = 0
        self._last_reset_date: Optional[datetime] = None
        self._daily_halt = False
        
        # Warmup period
        self._warmup_candles = 0
        self._min_warmup = max(self.ema50_len, self.chop_len) + 10
        
        # Register additional handlers
        self.event_engine.register_handler(EventType.RISK_CHECK, self._on_risk_check)
    
    def _on_risk_check(self, event: Event) -> None:
        """Handle risk check events - reset daily losses at new day."""
        data = event.data
        if data.get("reset_daily"):
            self._daily_losses = 0
            self._last_reset_date = datetime.now()
    
    def on_start(self) -> None:
        """Initialize strategy state."""
        self.log("EMAChopStrategy started for XAUUSD M5")
        self._daily_losses = 0
        # Leave unset so the first simulated candle initialises the day.
        self._last_reset_date = None
        self._daily_halt = False
    
    def on_stop(self) -> None:
        """Cleanup on stop."""
        self.log("EMAChopStrategy stopped")
    
    def on_candle(self, candle: Candle, zones: List[Zone]) -> List[Signal]:
        """
        Main strategy logic - process M5 candle through all gates.
        Only processes if symbol matches.
        """
        if candle.symbol != self.symbol:
            return []
        
        if candle.timeframe != self.timeframe:
            return []
        
        signals = []
        
        # Update price buffers
        self._close_prices.append(candle.close)
        self._high_prices.append(candle.high)
        self._low_prices.append(candle.low)
        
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
            # Still calculate EMAs for warmup
            self._update_emas(candle.close)
            self.debug(
                f"WARMUP {self._warmup_candles}/{self._min_warmup} "
                f"close={candle.close:.3f} ema9={self._ema9:.3f}"
            )
            return []
        
        # Update indicators
        self._update_emas(candle.close)
        self._update_chop()
        self._update_ribbon_state(candle)
        self.debug(
            f"CANDLE close={candle.close:.3f} O={candle.open:.3f} H={candle.high:.3f} "
            f"L={candle.low:.3f} EMA9={self._ema9:.3f} EMA20={self._ema20:.3f} "
            f"EMA50={self._ema50:.3f} CHOP={self.chop_state.value:.2f} "
            f"CHOP_prev={self.chop_state.prev_value:.2f} slope={self.chop_state.slope:.2f} "
            f"regime={self.chop_state.regime} bull_fan={self.ema_ribbon.bullish_fan} "
            f"bear_fan={self.ema_ribbon.bearish_fan} tangled={self.ema_ribbon.tangled} "
            f"dist50={self.ema_ribbon.distance_to_ema50:.3f}"
        )
        
        # Check daily loss reset
        self._check_daily_reset(candle.timestamp)

        # Daily circuit breaker: block new entries for the rest of the day.
        if self._daily_halt and not self.trade_state.in_trade:
            self.debug("DAILY_HALT active - no new entries today")
            return []
        
        # === GATE 1: Spread Check ===
        gate1 = self._gate1_spread_check(candle)
        if not gate1:
            self.debug(
                f"GATE1_BLOCK range={candle.high - candle.low:.3f} "
                f"max_range={self.max_spread * 3:.3f}"
            )
            return []
        self.debug("GATE1_PASS")
        
        # === GATE 2: CHOP Regime Check ===
        chop_gate = self._gate2_chop_check()
        self.debug(
            f"GATE2 {chop_gate} CHOP={self.chop_state.value:.2f} "
            f"prev={self.chop_state.prev_value:.2f} slope={self.chop_state.slope:.2f}"
        )
        if chop_gate == "BLOCK":
            return []
        elif chop_gate == "CLOSE_EXISTING":
            # CHOP <= 38.2 - close any open trades
            if self.trade_state.in_trade:
                signals.append(self._create_close_signal(candle, "CHOP_EXHAUSTION"))
                self._reset_trade_state()
            return signals
        # chop_gate == "PROCEED" - continue to Gate 3
        
        # === GATE 3: EMA Alignment & Distance ===
        bias = self._gate3_ema_alignment(candle)
        self.debug(f"GATE3 {bias}")
        if bias == "NONE":
            return []
        
        # === GATE 4: Entry Triggers ===
        if bias == "BULLISH":
            entry_signal = self._gate4a_bullish_trigger(candle)
            if entry_signal:
                signals.append(entry_signal)
            else:
                self.debug("GATE4A_NO_TRIGGER")
        elif bias == "BEARISH":
            entry_signal = self._gate4b_bearish_trigger(candle)
            if entry_signal:
                signals.append(entry_signal)
            else:
                self.debug("GATE4B_NO_TRIGGER")
        
        # === GATE 5: In-Trade Management ===
        if self.trade_state.in_trade:
            management_signal = self._gate5_in_trade_management(candle)
            if management_signal:
                signals.append(management_signal)
        
        return signals
    
    def on_zone_update(self, zone: Zone, event: str) -> None:
        """Not used for this strategy (no zones)."""
        pass
    
    def on_position_update(self, position: Position) -> None:
        """Track position updates for trade state."""
        if position.symbol != self.symbol:
            return
        
        if position.side == PositionSide.LONG:
            self.trade_state.in_trade = True
            self.trade_state.side = "LONG"
        elif position.side == PositionSide.SHORT:
            self.trade_state.in_trade = True
            self.trade_state.side = "SHORT"
        
        # If position closed, reset trade state
        # (handled by GATE 5 or risk manager)
    
    # ==================== Indicator Calculations ====================
    
    def _update_emas(self, close: float) -> None:
        """Update EMAs incrementally."""
        # EMA 9
        alpha9 = 2.0 / (self.ema9_len + 1)
        if self._ema9 is None:
            self._ema9 = close
        else:
            self._prev_ema9 = self._ema9
            self._ema9 = alpha9 * close + (1 - alpha9) * self._ema9
        
        # EMA 20
        alpha20 = 2.0 / (self.ema20_len + 1)
        if self._ema20 is None:
            self._ema20 = close
        else:
            self._prev_ema20 = self._ema20
            self._ema20 = alpha20 * close + (1 - alpha20) * self._ema20
        
        # EMA 50
        alpha50 = 2.0 / (self.ema50_len + 1)
        if self._ema50 is None:
            self._ema50 = close
        else:
            self._prev_ema50 = self._ema50
            self._ema50 = alpha50 * close + (1 - alpha50) * self._ema50
        
        # Store EMA values for historical pullback detection
        self._ema9_history.append(self._ema9)
        self._ema20_history.append(self._ema20)
        self._ema50_history.append(self._ema50)
        
        self.ema_ribbon.ema9 = self._ema9
        self.ema_ribbon.ema20 = self._ema20
        self.ema_ribbon.ema50 = self._ema50
    
    def _update_chop(self) -> None:
        """Calculate Choppiness Index (CHOP 14)."""
        if len(self._high_prices) < self.chop_len or len(self._atr_values) < self.chop_len:
            return
        
        # Get last N values
        highs = list(self._high_prices)[-self.chop_len:]
        lows = list(self._low_prices)[-self.chop_len:]
        atrs = list(self._atr_values)[-self.chop_len:]
        
        # Sum of ATR(1) over period
        tr_sum = sum(atrs)
        
        # Highest high - Lowest low over period
        highest_high = max(highs)
        lowest_low = min(lows)
        price_range = highest_high - lowest_low
        
        if price_range > 0:
            # CHOP = 100 * log10(TR_SUM / PRICE_RANGE) / log10(N)
            chop = 100 * math.log10(tr_sum / price_range) / math.log10(self.chop_len)
            self.chop_state.prev_value = self.chop_state.value
            self.chop_state.value = chop
            self.chop_state.slope = chop - self.chop_state.prev_value
            self._chop_values.append(chop)
            
            # Determine regime
            if chop >= self.chop_high_threshold:
                self.chop_state.regime = "CHOP_HIGH"
            elif chop <= self.chop_exhaustion_threshold:
                self.chop_state.regime = "CHOP_EXHAUSTED"
            elif self.chop_state.slope < 0 and self.chop_state.prev_value >= self.chop_high_threshold:
                self.chop_state.regime = "CHOP_TRENDING"  # Breaking down from high chop
            elif chop < self.chop_trend_threshold and self.chop_state.slope < 0:
                self.chop_state.regime = "CHOP_TRENDING"
            else:
                self.chop_state.regime = "CHOP_TRANSITION"
    
    def _update_ribbon_state(self, candle: Candle) -> None:
        """Update EMA ribbon state for Gate 3."""
        if self._ema9 is None or self._ema20 is None or self._ema50 is None:
            return
        
        # Slopes
        if self._prev_ema9 is not None:
            self.ema_ribbon.slope_ema9 = self._ema9 - self._prev_ema9
        if self._prev_ema20 is not None:
            self.ema_ribbon.slope_ema20 = self._ema20 - self._prev_ema20
        if self._prev_ema50 is not None:
            self.ema_ribbon.slope_ema50 = self._ema50 - self._prev_ema50
        
        # Fan alignment
        self.ema_ribbon.bullish_fan = (
            self._ema9 > self._ema20 > self._ema50 and
            self.ema_ribbon.slope_ema9 > 0 and
            self.ema_ribbon.slope_ema20 > 0 and
            self.ema_ribbon.slope_ema50 > 0
        )
        
        self.ema_ribbon.bearish_fan = (
            self._ema50 > self._ema20 > self._ema9 and
            self.ema_ribbon.slope_ema9 < 0 and
            self.ema_ribbon.slope_ema20 < 0 and
            self.ema_ribbon.slope_ema50 < 0
        )
        
        # Tangled check (EMAs within small range)
        ema_spread = max(self._ema9, self._ema20, self._ema50) - min(self._ema9, self._ema20, self._ema50)
        self.ema_ribbon.tangled = ema_spread < 0.50  # $0.50 threshold for Gold
        
        # Price position relative to EMA 9
        self.ema_ribbon.price_above_ema9 = candle.close > self._ema9
        self.ema_ribbon.price_below_ema9 = candle.close < self._ema9
        
        # Distance to EMA 50
        self.ema_ribbon.distance_to_ema50 = abs(candle.close - self._ema50)
    
    # ==================== Gate Implementations ====================
    
    def _gate1_spread_check(self, candle: Candle) -> bool:
        """GATE 1: Spread check (adapted for Gold)."""
        # Use actual spread from market data when available
        if candle.spread is not None:
            actual_spread = candle.spread
        else:
            # Fallback: estimate from mid range (conservative)
            actual_spread = candle.high - candle.low
        
        self.debug(
            f"GATE1_SPREAD actual={actual_spread:.3f} max_allowed={self.max_spread:.3f}"
        )
        if actual_spread > self.max_spread:
            return False
        return True
    
    def _gate2_chop_check(self) -> str:
        """GATE 2: CHOP 14 regime check.
        
        Returns:
            "PROCEED" - Continue to Gate 3
            "BLOCK" - Wait, don't trade
            "CLOSE_EXISTING" - Close open trades (exhaustion)
        """
        chop = self.chop_state.value
        slope = self.chop_state.slope
        
        # CHOP <= 38.2: Trend exhaustion - close trades, no new entries
        if chop <= self.chop_exhaustion_threshold:
            return "CLOSE_EXISTING"
        
        # CHOP >= 55: High chop - no trades
        if chop >= self.chop_high_threshold:
            return "BLOCK"
        
        # CHOP was high (>=55) and now dropping sharply toward 38.5
        if (self.chop_state.prev_value >= self.chop_high_threshold and 
            self.chop_trend_threshold > chop > self.chop_exhaustion_threshold and
            slope < 0):
            return "PROCEED"
        
        # CHOP between 38.5 and 52, sloping down
        if (self.chop_exhaustion_threshold < chop < self.chop_trend_threshold and
            slope < 0):
            return "PROCEED"
        
        return "BLOCK"
    
    def _gate3_ema_alignment(self, candle: Candle) -> str:
        """GATE 3: 3-EMA alignment & distance to EMA 50.
        
        Returns: "BULLISH", "BEARISH", or "NONE"
        """
        # Check for tangled EMAs
        if self.ema_ribbon.tangled:
            return "NONE"
        
        # Check distance to EMA 50 (must be <= threshold)
        if self.ema_ribbon.distance_to_ema50 > self.max_ema50_distance:
            return "NONE"
        
        # Bullish: EMA 9 > EMA 20 > EMA 50, all sloping up, price above EMA 9
        if (self.ema_ribbon.bullish_fan and 
            self.ema_ribbon.price_above_ema9):
            return "BULLISH"
        
        # Bearish: EMA 50 > EMA 20 > EMA 9, all sloping down, price below EMA 9
        if (self.ema_ribbon.bearish_fan and 
            self.ema_ribbon.price_below_ema9):
            return "BEARISH"
        
        return "NONE"
    
    def _gate4a_bullish_trigger(self, candle: Candle) -> Optional[Signal]:
        """GATE 4A: Bullish trigger (buy execution).
        
        Two scenarios:
        1. Fresh breakout crossover: EMA 9 crosses above EMA 20 out of high CHOP squeeze
        2. Trend pullback: 1-3 red candles touch EMA 9/20 without closing below EMA 20, next green closes above EMA 9
        """
        # Need recent candle history
        candles = self.get_candles(self.symbol)
        if len(candles) < 5:
            return None
        
        recent = candles[-5:]
        current = recent[-1]
        prev1 = recent[-2]
        prev2 = recent[-3] if len(recent) >= 3 else None
        prev3 = recent[-4] if len(recent) >= 4 else None
        
        # We need historical EMA values for the pullback candles
        # The EMA history is updated after each candle, so:
        # - current candle's EMAs are at index -1
        # - prev1's EMAs are at index -2
        # etc.
        if len(self._ema9_history) < 5:
            return None
        
        # Check for pullback pattern (Scenario 2 - safest)
        # 1 to 3 small red candles dip to touch EMA 9 or EMA 20 WITHOUT closing below EMA 20
        pullback_count = 0
        for i, c in enumerate([prev1, prev2, prev3]):
            if c is None:
                break
            
            # Get EMA values at the time of this candle
            ema9_at_candle = self._ema9_history[-(i+2)]
            ema20_at_candle = self._ema20_history[-(i+2)]
            
            if c.is_bearish and c.low <= ema9_at_candle and c.close > ema20_at_candle:
                pullback_count += 1
            else:
                break
        
        if 1 <= pullback_count <= self.max_pullback_candles:
            # Next candle (current) closes GREEN above EMA 9
            if current.is_bullish and current.close > self._ema9:
                # Valid entry!
                sl_price = self._ema20 - self.sl_distance
                sl_price = max(sl_price, current.close - self.max_sl_distance)
                tp_price = current.close + self.tp_distance
                
                size = self._calculate_position_size(current.close, sl_price)
                
                return Signal(
                    signal_type=SignalType.BUY,
                    symbol=self.symbol,
                    entry_price=current.close,
                    stop_loss=sl_price,
                    take_profit=tp_price,
                    size=size,
                    strength=SignalStrength.STRONG,
                    reason=f"BULLISH_PULLBACK: {pullback_count} red candles to EMA 9/20, green close above EMA 9",
                    candle=current,
                    metadata={
                        "gate": "4A",
                        "scenario": "pullback",
                        "pullback_candles": pullback_count,
                        "ema9": self._ema9,
                        "ema20": self._ema20,
                        "ema50": self._ema50,
                        "chop": self.chop_state.value,
                    }
                )
        
        # Scenario 1: Fresh breakout crossover (EMA 9 crosses above EMA 20)
        # Check if EMA 9 just crossed above EMA 20
        if (self._prev_ema9 is not None and self._prev_ema20 is not None and
            self._prev_ema9 <= self._prev_ema20 and
            self._ema9 > self._ema20 and
            self.chop_state.prev_value >= self.chop_high_threshold and
            self.chop_state.value < self.chop_trend_threshold and
            self.chop_state.slope < 0 and
            current.is_bullish and current.close > self._ema9):
            
            sl_price = self._ema20 - self.sl_distance
            sl_price = max(sl_price, current.close - self.max_sl_distance)
            tp_price = current.close + self.tp_distance
            
            size = self._calculate_position_size(current.close, sl_price)
            
            return Signal(
                signal_type=SignalType.BUY,
                symbol=self.symbol,
                entry_price=current.close,
                stop_loss=sl_price,
                take_profit=tp_price,
                size=size,
                strength=SignalStrength.VERY_STRONG,
                reason="BULLISH_BREAKOUT: EMA 9 crossed above EMA 20 out of CHOP squeeze",
                candle=current,
                metadata={
                    "gate": "4A",
                    "scenario": "breakout",
                    "ema9": self._ema9,
                    "ema20": self._ema20,
                    "ema50": self._ema50,
                    "chop": self.chop_state.value,
                }
            )
        
        return None
    
    def _gate4b_bearish_trigger(self, candle: Candle) -> Optional[Signal]:
        """GATE 4B: Bearish trigger (sell execution).
        
        Two scenarios:
        1. Fresh breakdown crossover: EMA 9 crosses below EMA 20 out of high CHOP squeeze
        2. Trend pullback: 1-3 green candles bounce to touch EMA 9/20 without closing above EMA 20, next red closes below EMA 9
        """
        candles = self.get_candles(self.symbol)
        if len(candles) < 5:
            return None
        
        recent = candles[-5:]
        current = recent[-1]
        prev1 = recent[-2]
        prev2 = recent[-3] if len(recent) >= 3 else None
        prev3 = recent[-4] if len(recent) >= 4 else None
        
        # We need historical EMA values for the pullback candles
        if len(self._ema9_history) < 5:
            return None
        
        # Pullback pattern (Scenario 2)
        pullback_count = 0
        for i, c in enumerate([prev1, prev2, prev3]):
            if c is None:
                break
            
            # Get EMA values at the time of this candle
            ema9_at_candle = self._ema9_history[-(i+2)]
            ema20_at_candle = self._ema20_history[-(i+2)]
            
            if c.is_bullish and c.high >= ema9_at_candle and c.close < ema20_at_candle:
                pullback_count += 1
            else:
                break
        
        if 1 <= pullback_count <= self.max_pullback_candles:
            # Next candle closes RED below EMA 9
            if current.is_bearish and current.close < self._ema9:
                sl_price = self._ema20 + self.sl_distance
                sl_price = min(sl_price, current.close + self.max_sl_distance)
                tp_price = current.close - self.tp_distance
                
                size = self._calculate_position_size(current.close, sl_price)
                
                return Signal(
                    signal_type=SignalType.SELL,
                    symbol=self.symbol,
                    entry_price=current.close,
                    stop_loss=sl_price,
                    take_profit=tp_price,
                    size=size,
                    strength=SignalStrength.STRONG,
                    reason=f"BEARISH_PULLBACK: {pullback_count} green candles to EMA 9/20, red close below EMA 9",
                    candle=current,
                    metadata={
                        "gate": "4B",
                        "scenario": "pullback",
                        "pullback_candles": pullback_count,
                        "ema9": self._ema9,
                        "ema20": self._ema20,
                        "ema50": self._ema50,
                        "chop": self.chop_state.value,
                    }
                )
        
        # Scenario 1: Fresh breakdown crossover
        if (self._prev_ema9 is not None and self._prev_ema20 is not None and
            self._prev_ema9 >= self._prev_ema20 and
            self._ema9 < self._ema20 and
            self.chop_state.prev_value >= self.chop_high_threshold and
            self.chop_state.value < self.chop_trend_threshold and
            self.chop_state.slope < 0 and
            current.is_bearish and current.close < self._ema9):
            
            sl_price = self._ema20 + self.sl_distance
            sl_price = min(sl_price, current.close + self.max_sl_distance)
            tp_price = current.close - self.tp_distance
            
            size = self._calculate_position_size(current.close, sl_price)
            
            return Signal(
                signal_type=SignalType.SELL,
                symbol=self.symbol,
                entry_price=current.close,
                stop_loss=sl_price,
                take_profit=tp_price,
                size=size,
                strength=SignalStrength.VERY_STRONG,
                reason="BEARISH_BREAKDOWN: EMA 9 crossed below EMA 20 out of CHOP squeeze",
                candle=current,
                metadata={
                    "gate": "4B",
                    "scenario": "breakdown",
                    "ema9": self._ema9,
                    "ema20": self._ema20,
                    "ema50": self._ema50,
                    "chop": self.chop_state.value,
                }
            )
        
        return None
    
    def _gate5_in_trade_management(self, candle: Candle) -> Optional[Signal]:
        """GATE 5: In-trade management and circuit breaker.
        
        Exit conditions:
        1. TP hit
        2. CHOP <= 38.2 (exhaustion)
        3. Full 5m candle closes past EMA 20 against position
        4. SL hit (handled by execution engine)
        5. Daily loss limit (2 losses = stop for day)
        """
        if not self.trade_state.in_trade:
            return None
        
        # Update trade extremes
        if self.trade_state.side == "LONG":
            self.trade_state.highest_since_entry = max(
                self.trade_state.highest_since_entry, candle.high
            )
        else:
            self.trade_state.lowest_since_entry = min(
                self.trade_state.lowest_since_entry, candle.low
            )
        
        # Check CHOP exhaustion
        if self.chop_state.value <= self.chop_exhaustion_threshold:
            self.log(f"CHOP exhaustion exit: {self.chop_state.value}")
            return self._create_close_signal(candle, "CHOP_EXHAUSTION")
        
        # Check EMA 20 close against position
        if self.trade_state.side == "LONG":
            if candle.close < self._ema20 and candle.is_bearish:
                self.log("EMA 20 close against LONG position")
                return self._create_close_signal(candle, "EMA20_CLOSE_AGAINST")
        else:
            if candle.close > self._ema20 and candle.is_bullish:
                self.log("EMA 20 close against SHORT position")
                return self._create_close_signal(candle, "EMA20_CLOSE_AGAINST")
        
        return None
    
    # ==================== Helper Methods ====================
    
    def _calculate_position_size(self, entry_price: float, stop_loss: float) -> float:
        """Calculate position size based on risk per trade or fixed lot size."""
        # Check if fixed lot size is configured
        fixed_lot = self.config.get("fixed_lot_size", None)
        self.debug(f"POS_SIZE calc: fixed_lot={fixed_lot} entry={entry_price:.2f} SL={stop_loss:.2f}")
        if fixed_lot is not None and fixed_lot > 0:
            self.debug(f"POS_SIZE using fixed: {fixed_lot}")
            return fixed_lot
        
        equity = self.portfolio.equity
        risk_amount = equity * (self.risk_per_trade_pct / 100.0)
        
        price_diff = abs(entry_price - stop_loss)
        if price_diff == 0:
            return 0.0
        
        # Gold: 1 lot = 100 oz, tick = 0.01, $1/tick/lot = $100/pip/lot
        value_per_price_unit = 100.0  # $100 per $1 price move per lot
        
        size = risk_amount / (price_diff * value_per_price_unit)
        
        # Round to lot step (0.01)
        lot_step = 0.01
        size = round(size / lot_step) * lot_step
        
        # Clamp to limits
        min_lot = 0.01
        max_lot = 10.0
        size = max(min_lot, min(max_lot, size))
        
        return size
    
    def _create_close_signal(self, candle: Candle, reason: str) -> Signal:
        """Create a close signal for current position."""
        signal_type = SignalType.CLOSE_LONG if self.trade_state.side == "LONG" else SignalType.CLOSE_SHORT
        
        return Signal(
            signal_type=signal_type,
            symbol=self.symbol,
            entry_price=candle.close,
            strength=SignalStrength.MODERATE,
            reason=f"EXIT_{reason}",
            candle=candle,
            metadata={
                "exit_reason": reason,
                "trade_side": self.trade_state.side,
                "entry_price": self.trade_state.entry_price,
                "chop": self.chop_state.value,
                "ema20": self._ema20,
            }
        )
    
    def _reset_trade_state(self) -> None:
        """Reset trade state after position close."""
        self.trade_state = TradeState()
    
    def _check_daily_reset(self, timestamp: datetime) -> None:
        """Reset daily loss counter at new day."""
        if self._last_reset_date is None:
            self._last_reset_date = timestamp
            return
        
        if timestamp.date() > self._last_reset_date.date():
            self._daily_losses = 0
            self._daily_halt = False
            self._last_reset_date = timestamp
    
    def record_trade_result(self, pnl: float) -> None:
        """Record trade result for daily loss tracking."""
        if pnl < 0:
            self._daily_losses += 1
            self.log(f"Daily losses: {self._daily_losses}/{self.max_daily_losses}")
        
        if self._daily_losses >= self.max_daily_losses and not self._daily_halt:
            self._daily_halt = True
            self.log("DAILY LOSS LIMIT REACHED - no new entries until next day")

        # Reset in-trade state so a new position can be tracked (SL/TP exits
        # are handled by the execution engine, not Gate 5).
        self.trade_state = TradeState()
    
    def get_indicator_state(self) -> Dict[str, Any]:
        """Get current indicator state for dashboard/logging."""
        return {
            "ema9": round(self.ema_ribbon.ema9, 2),
            "ema20": round(self.ema_ribbon.ema20, 2),
            "ema50": round(self.ema_ribbon.ema50, 2),
            "ema9_slope": round(self.ema_ribbon.slope_ema9, 4),
            "ema20_slope": round(self.ema_ribbon.slope_ema20, 4),
            "ema50_slope": round(self.ema_ribbon.slope_ema50, 4),
            "bullish_fan": self.ema_ribbon.bullish_fan,
            "bearish_fan": self.ema_ribbon.bearish_fan,
            "tangled": self.ema_ribbon.tangled,
            "distance_to_ema50": round(self.ema_ribbon.distance_to_ema50, 2),
            "chop_value": round(self.chop_state.value, 2),
            "chop_slope": round(self.chop_state.slope, 4),
            "chop_regime": self.chop_state.regime,
            "in_trade": self.trade_state.in_trade,
            "trade_side": self.trade_state.side,
            "daily_losses": self._daily_losses,
        }


def create_ema_chop_strategy(
    event_engine: EventEngine,
    portfolio: Portfolio,
    config: Optional[Dict[str, Any]] = None,
) -> EMAChopStrategy:
    """Factory function to create EMAChopStrategy with default config."""
    default_config = {
        "name": "EMAChop_Gold_M5",
        "symbol": "XAUUSD",
        "timeframe": "M5",
        "ema9_len": 9,
        "ema20_len": 20,
        "ema50_len": 50,
        "chop_len": 14,
        "chop_high_threshold": 55.0,
        "chop_trend_threshold": 52.0,
        "chop_exhaustion_threshold": 38.2,
        "sl_distance": 3.50,
        "tp_distance": 7.00,
        "max_sl_distance": 4.00,
        "max_ema50_distance": 2.50,
        "max_spread": 0.60,
        "max_pullback_candles": 3,
        "risk_per_trade_pct": 0.5,
        "max_daily_losses": 2,
        "enabled": True,
    }
    
    if config:
        default_config.update(config)
    
    strategy = EMAChopStrategy(default_config, event_engine, portfolio)
    
    # Register strategy
    from strategies.strategy_registry import StrategyRegistry
    StrategyRegistry.register_strategy("ema_chop", EMAChopStrategy)
    
    return strategy