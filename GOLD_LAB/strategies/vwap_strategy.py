"""
v1.2 VWAP Mean Reversion Strategy with Bollinger Bands
M5 timeframe only - Gold (XAUUSD)
Session: London/NY Overlap (13:00-17:00 UTC)
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Dict, List, Optional, Any, Tuple
from collections import deque

from strategies.base_strategy import BaseStrategy, Signal, SignalType, SignalStrength, Candle, Zone
from core.event_engine import EventEngine, EventType
from core.portfolio import Portfolio, Position, PositionSide
from strategies.strategy_registry import StrategyRegistry


@dataclass
class VWAPState:
    """VWAP and Bollinger Bands state."""
    vwap: float = 0.0
    upper_band: float = 0.0
    lower_band: float = 0.0
    middle_band: float = 0.0
    std_dev: float = 0.0
    typical_prices: deque = field(default_factory=lambda: deque(maxlen=20))
    vwap_values: deque = field(default_factory=lambda: deque(maxlen=20))
    cumulative_pv: float = 0.0  # Price * Volume
    cumulative_volume: float = 0.0
    last_reset_date: Optional[datetime] = None


class VWAPStrategy(BaseStrategy):
    """
    VWAP Mean Reversion Strategy with Bollinger Bands.
    
    Logic:
    1. Calculate VWAP incrementally (reset daily at 00:00 UTC)
    2. Bollinger Bands on VWAP (20 period, 2 std dev)
    3. Entry: Price touches upper/lower band with reversal candle
    4. Trend filter: EMA 50 slope direction
    5. SL: Behind VWAP
    6. TP: Back to VWAP (mean reversion) or 1:1.5 R:R
    7. Session filter: London/NY overlap only (13:00-17:00 UTC)
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        event_engine: EventEngine,
        portfolio: Portfolio,
        zone_engine: Optional[Any] = None,
    ):
        super().__init__(config, event_engine, portfolio, zone_engine)
        
        # === Strategy Parameters ===
        self.symbol = config.get("symbol", "XAUUSD")
        self.timeframe = config.get("timeframe", "M5")
        
        # VWAP parameters
        self.vwap_period = config.get("vwap_period", 20)  # For BB on VWAP
        self.bb_std_dev = config.get("bb_std_dev", 2.0)
        
        # EMA 50 trend filter
        self.ema50_len = config.get("ema50_len", 50)
        
        # Entry parameters
        self.rejection_body_ratio = config.get("rejection_body_ratio", 0.4)
        self.min_wick_size = config.get("min_wick_size", 0.3)
        
        # Risk parameters
        self.sl_buffer = config.get("sl_buffer", 0.5)  # $ behind VWAP
        self.risk_reward = config.get("risk_reward", 1.5)  # 1.5:1 R:R for mean reversion
        self.risk_per_trade_pct = config.get("risk_per_trade_pct", 0.5)
        self.max_positions = config.get("max_positions", 1)
        
        # Session filter - London/NY overlap
        self.session_start = config.get("session_start", 13)  # 13:00 UTC
        self.session_end = config.get("session_end", 17)  # 17:00 UTC
        self.use_session_filter = config.get("use_session_filter", True)
        
        # === Internal State ===
        self.vwap_state = VWAPState()
        self._close_prices: deque = deque(maxlen=self.ema50_len + 50)
        self._high_prices: deque = deque(maxlen=50)
        self._low_prices: deque = deque(maxlen=50)
        
        # EMA 50
        self._ema50: Optional[float] = None
        self._prev_ema50: Optional[float] = None
        
        # Trade state
        self.in_trade = False
        self.trade_side: Optional[str] = None
        self.trade_entry_price: float = 0.0
        self.trade_stop_loss: float = 0.0
        self.trade_take_profit: float = 0.0
        
        # Warmup
        self._warmup_candles = 0
        self._min_warmup = max(self.vwap_period, self.ema50_len) + 20
        
        # Register handlers
        self.event_engine.register_handler(EventType.RISK_CHECK, self._on_risk_check)
    
    def _on_risk_check(self, event) -> None:
        data = event.data
        if data.get("reset_daily"):
            self.vwap_state = VWAPState()  # Reset VWAP
    
    def on_start(self) -> None:
        self.log("VWAPStrategy v1.2 started for XAUUSD M5")
    
    def on_stop(self) -> None:
        self.log("VWAPStrategy v1.2 stopped")
    
    def on_candle(self, candle: Candle, zones: List[Zone]) -> List[Signal]:
        if candle.symbol != self.symbol or candle.timeframe != self.timeframe:
            return []
        
        signals = []
        
        # Update price buffers
        self._close_prices.append(candle.close)
        self._high_prices.append(candle.high)
        self._low_prices.append(candle.low)
        
        # Update EMA 50
        self._update_ema50(candle.close)
        
        # Reset VWAP daily
        self._check_vwap_reset(candle.timestamp)
        
        # Update VWAP
        self._update_vwap(candle)
        
        # Update Bollinger Bands on VWAP
        self._update_bollinger_bands()
        
        # Warmup
        self._warmup_candles += 1
        if self._warmup_candles < self._min_warmup:
            return []
        
        # Session filter
        if self.use_session_filter:
            hour = candle.timestamp.hour
            if hour < self.session_start or hour >= self.session_end:
                return []
        
        # Check trend filter
        trend = self._get_trend()
        if trend == "UNKNOWN":
            return []
        
        # Check for entry signals
        entry_signal = self._check_entry(candle, trend)
        if entry_signal:
            signals.append(entry_signal)
        
        # Check exit signals
        if self.in_trade:
            exit_signal = self._check_exit(candle)
            if exit_signal:
                signals.append(exit_signal)
        
        return signals
    
    def on_zone_update(self, zone: Zone, event: str) -> None:
        pass
    
    def on_position_update(self, position: Position) -> None:
        if position.symbol != self.symbol:
            return
        
        if position.side == PositionSide.LONG:
            self.in_trade = True
            self.trade_side = "LONG"
        elif position.side == PositionSide.SHORT:
            self.in_trade = True
            self.trade_side = "SHORT"
    
    def record_trade_result(self, pnl: float) -> None:
        self.in_trade = False
        self.trade_side = None
    
    # ==================== Indicator Calculations ====================
    
    def _update_ema50(self, close: float) -> None:
        """Update EMA 50 incrementally."""
        alpha = 2.0 / (self.ema50_len + 1)
        if self._ema50 is None:
            self._ema50 = close
        else:
            self._prev_ema50 = self._ema50
            self._ema50 = alpha * close + (1 - alpha) * self._ema50
    
    def _get_trend(self) -> str:
        """Get trend direction from EMA 50 slope."""
        if self._ema50 is None or self._prev_ema50 is None:
            return "UNKNOWN"
        
        slope = self._ema50 - self._prev_ema50
        if slope > 0.01:
            return "BULLISH"
        elif slope < -0.01:
            return "BEARISH"
        return "SIDEWAYS"
    
    def _check_vwap_reset(self, timestamp: datetime) -> None:
        """Reset VWAP at start of new day (00:00 UTC)."""
        current_date = timestamp.date()
        if self.vwap_state.last_reset_date is None:
            self.vwap_state.last_reset_date = current_date
            return
        
        if current_date > self.vwap_state.last_reset_date:
            self.vwap_state = VWAPState()
            self.vwap_state.last_reset_date = current_date
            self.log(f"VWAP reset for new day: {current_date}")
    
    def _update_vwap(self, candle: Candle) -> None:
        """Update VWAP incrementally."""
        # Typical price = (H + L + C) / 3
        typical_price = (candle.high + candle.low + candle.close) / 3
        volume = candle.volume
        
        self.vwap_state.cumulative_pv += typical_price * volume
        self.vwap_state.cumulative_volume += volume
        
        if self.vwap_state.cumulative_volume > 0:
            self.vwap_state.vwap = self.vwap_state.cumulative_pv / self.vwap_state.cumulative_volume
        
        # Store for Bollinger Bands calculation
        self.vwap_state.typical_prices.append(typical_price)
        self.vwap_state.vwap_values.append(self.vwap_state.vwap)
    
    def _update_bollinger_bands(self) -> None:
        """Calculate VWAP bands from price dispersion around VWAP.

        The bands must measure how far price has travelled from the session
        VWAP. Averaging the VWAP's own values (the previous implementation)
        produces bands only a few cents wide, so price "touches" them on almost
        every candle and the setup is meaningless.
        """
        if len(self.vwap_state.typical_prices) < self.vwap_period:
            return

        vwap = self.vwap_state.vwap
        recent = list(self.vwap_state.typical_prices)[-self.vwap_period:]
        deviations = [p - vwap for p in recent]
        mean_dev = sum(deviations) / len(deviations)
        variance = sum((d - mean_dev) ** 2 for d in deviations) / len(deviations)
        self.vwap_state.std_dev = math.sqrt(variance)

        self.vwap_state.middle_band = vwap
        self.vwap_state.upper_band = vwap + (self.bb_std_dev * self.vwap_state.std_dev)
        self.vwap_state.lower_band = vwap - (self.bb_std_dev * self.vwap_state.std_dev)
    
    def _check_entry(self, candle: Candle, trend: str) -> Optional[Signal]:
        """Check for VWAP band rejection entry signals."""
        if self.in_trade:
            return None
        
        # Need valid bands
        if self.vwap_state.upper_band == 0 or self.vwap_state.lower_band == 0:
            return None
        
        # Mean reversion: trade against band touch, but filter by trend
        # Long: Price touches lower band, trend is bullish or sideways
        # Short: Price touches upper band, trend is bearish or sideways
        
        # Check lower band touch (potential long)
        if candle.low <= self.vwap_state.lower_band and candle.close > self.vwap_state.lower_band:
            # Rejection candle: closed back above lower band
            if self._is_rejection_candle(candle, "long"):
                if trend in ["BULLISH", "SIDEWAYS"]:
                    return self._create_long_signal(candle)
        
        # Check upper band touch (potential short)
        if candle.high >= self.vwap_state.upper_band and candle.close < self.vwap_state.upper_band:
            # Rejection candle: closed back below upper band
            if self._is_rejection_candle(candle, "short"):
                if trend in ["BEARISH", "SIDEWAYS"]:
                    return self._create_short_signal(candle)
        
        return None
    
    def _is_rejection_candle(self, candle: Candle, direction: str) -> bool:
        """Check if candle shows rejection at band."""
        body_size = abs(candle.close - candle.open)
        if body_size == 0:
            return False
        
        if direction == "long":
            # Lower wick into lower band
            lower_wick = min(candle.open, candle.close) - candle.low
            upper_wick = candle.high - max(candle.open, candle.close)
            
            if lower_wick < self.min_wick_size:
                return False
            
            if lower_wick / body_size < self.rejection_body_ratio:
                return False
            
            # Close should be in upper half of candle (bullish rejection)
            if candle.close < (candle.high + candle.low) / 2:
                return False
            
            return True
        
        else:  # short
            # Upper wick into upper band
            upper_wick = candle.high - max(candle.open, candle.close)
            lower_wick = min(candle.open, candle.close) - candle.low
            
            if upper_wick < self.min_wick_size:
                return False
            
            if upper_wick / body_size < self.rejection_body_ratio:
                return False
            
            # Close should be in lower half of candle (bearish rejection)
            if candle.close > (candle.high + candle.low) / 2:
                return False
            
            return True
    
    def _create_long_signal(self, candle: Candle) -> Optional[Signal]:
        """Create buy signal for lower band rejection."""
        vwap = self.vwap_state.vwap
        # The mean-reversion target is VWAP, so a valid long must still be
        # below it. Otherwise price has already reverted and the target would
        # sit below the entry (an instant "take profit" at a loss).
        if vwap <= 0 or candle.close >= vwap:
            return None

        # Stop behind the rejection candle, not behind VWAP (VWAP is above a
        # long entry, so using it as the stop would invert the trade).
        sl_price = min(candle.low, candle.close) - self.sl_buffer
        risk = candle.close - sl_price
        if risk <= 0:
            return None

        # Mean-reversion target: back to VWAP.
        tp_price = vwap

        size = self._calculate_position_size(candle.close, sl_price)
        
        return Signal(
            signal_type=SignalType.BUY,
            symbol=self.symbol,
            entry_price=candle.close,
            stop_loss=sl_price,
            take_profit=tp_price,
            size=size,
            strength=SignalStrength.STRONG,
            reason=f"VWAP_LOWER_BAND_REJECTION: VWAP={self.vwap_state.vwap:.2f}, LowerBand={self.vwap_state.lower_band:.2f}",
            candle=candle,
            metadata={
                "strategy": "v1.2_vwap",
                "vwap": self.vwap_state.vwap,
                "upper_band": self.vwap_state.upper_band,
                "lower_band": self.vwap_state.lower_band,
                "band_touch": "lower",
                "ema50": self._ema50,
                "trend": self._get_trend(),
            }
        )
    
    def _create_short_signal(self, candle: Candle) -> Optional[Signal]:
        """Create sell signal for upper band rejection."""
        vwap = self.vwap_state.vwap
        # A valid short must still be above VWAP so its target is below entry.
        if vwap <= 0 or candle.close <= vwap:
            return None

        sl_price = max(candle.high, candle.close) + self.sl_buffer
        risk = sl_price - candle.close
        if risk <= 0:
            return None

        # Mean-reversion target: back to VWAP.
        tp_price = vwap

        size = self._calculate_position_size(candle.close, sl_price)
        
        return Signal(
            signal_type=SignalType.SELL,
            symbol=self.symbol,
            entry_price=candle.close,
            stop_loss=sl_price,
            take_profit=tp_price,
            size=size,
            strength=SignalStrength.STRONG,
            reason=f"VWAP_UPPER_BAND_REJECTION: VWAP={self.vwap_state.vwap:.2f}, UpperBand={self.vwap_state.upper_band:.2f}",
            candle=candle,
            metadata={
                "strategy": "v1.2_vwap",
                "vwap": self.vwap_state.vwap,
                "upper_band": self.vwap_state.upper_band,
                "lower_band": self.vwap_state.lower_band,
                "band_touch": "upper",
                "ema50": self._ema50,
                "trend": self._get_trend(),
            }
        )
    
    def _check_exit(self, candle: Candle) -> Optional[Signal]:
        """Check for early exit signals."""
        if not self.in_trade:
            return None
        
        # Exit if price reaches VWAP (mean reversion complete)
        if self.trade_side == "LONG" and candle.high >= self.vwap_state.vwap:
            return Signal(
                signal_type=SignalType.CLOSE_LONG,
                symbol=self.symbol,
                entry_price=candle.close,
                strength=SignalStrength.MODERATE,
                reason="MEAN_REVERSION_COMPLETE: Price reached VWAP",
                candle=candle,
            )
        elif self.trade_side == "SHORT" and candle.low <= self.vwap_state.vwap:
            return Signal(
                signal_type=SignalType.CLOSE_SHORT,
                symbol=self.symbol,
                entry_price=candle.close,
                strength=SignalStrength.MODERATE,
                reason="MEAN_REVERSION_COMPLETE: Price reached VWAP",
                candle=candle,
            )
        
        # Exit if trend reverses strongly
        trend = self._get_trend()
        if self.trade_side == "LONG" and trend == "BEARISH":
            return Signal(
                signal_type=SignalType.CLOSE_LONG,
                symbol=self.symbol,
                entry_price=candle.close,
                strength=SignalStrength.MODERATE,
                reason="TREND_REVERSAL: EMA 50 turned bearish",
                candle=candle,
            )
        elif self.trade_side == "SHORT" and trend == "BULLISH":
            return Signal(
                signal_type=SignalType.CLOSE_SHORT,
                symbol=self.symbol,
                entry_price=candle.close,
                strength=SignalStrength.MODERATE,
                reason="TREND_REVERSAL: EMA 50 turned bullish",
                candle=candle,
            )
        
        return None
    
    def _calculate_position_size(self, entry_price: float, stop_loss: float) -> float:
        """Calculate position size based on risk."""
        equity = self.portfolio.equity
        risk_amount = equity * (self.risk_per_trade_pct / 100.0)
        price_diff = abs(entry_price - stop_loss)
        
        if price_diff == 0:
            return 0.0
        
        # Gold: $100 per $1 move per lot
        value_per_price_unit = 100.0
        size = risk_amount / (price_diff * value_per_price_unit)
        
        # Round to lot step
        lot_step = 0.01
        size = round(size / lot_step) * lot_step
        
        # Clamp
        size = max(0.01, min(10.0, size))
        
        return size
    
    def get_indicator_state(self) -> Dict[str, Any]:
        return {
            "vwap": round(self.vwap_state.vwap, 2),
            "upper_band": round(self.vwap_state.upper_band, 2),
            "lower_band": round(self.vwap_state.lower_band, 2),
            "middle_band": round(self.vwap_state.middle_band, 2),
            "ema50": round(self._ema50, 2) if self._ema50 else 0,
            "trend": self._get_trend(),
            "in_session": self.session_start <= datetime.now().hour < self.session_end if self.use_session_filter else True,
            "in_trade": self.in_trade,
            "trade_side": self.trade_side,
        }


def create_vwap_strategy(
    event_engine: EventEngine,
    portfolio: Portfolio,
    config: Optional[Dict[str, Any]] = None,
) -> VWAPStrategy:
    default_config = {
        "name": "VWAP_MeanReversion_Gold_M5",
        "symbol": "XAUUSD",
        "timeframe": "M5",
        "vwap_period": 20,
        "bb_std_dev": 2.0,
        "ema50_len": 50,
        "rejection_body_ratio": 0.4,
        "min_wick_size": 0.3,
        "sl_buffer": 0.5,
        "risk_reward": 1.5,
        "risk_per_trade_pct": 0.5,
        "max_positions": 1,
        "session_start": 13,
        "session_end": 17,
        "use_session_filter": True,
        "enabled": True,
    }
    if config:
        default_config.update(config)
    return VWAPStrategy(default_config, event_engine, portfolio)


# Register strategy
StrategyRegistry.register_strategy("vwap_mean_reversion", VWAPStrategy)