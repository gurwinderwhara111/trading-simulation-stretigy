"""
v1.1 Support & Resistance Strategy with EMA 200 Trend Filter
M5 timeframe only - Gold (XAUUSD)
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
from strategies.strategy_registry import StrategyRegistry


@dataclass
class SRLevel:
    """Support or Resistance level."""
    price: float
    level_type: str  # "support" or "resistance"
    strength: int  # Number of touches
    first_touch: datetime
    last_touch: datetime
    is_active: bool = True
    zone_top: float = 0.0
    zone_bottom: float = 0.0


@dataclass
class SwingPoint:
    """Swing high or low point."""
    index: int
    price: float
    timestamp: datetime
    point_type: str  # "high" or "low"


class SupportResistanceStrategy(BaseStrategy):
    """
    Support & Resistance Strategy with EMA 200 Trend Filter.
    
    Logic:
    1. Detect swing highs/lows (lookback 20 candles)
    2. Cluster nearby swings into S/R zones
    3. EMA 200 as trend filter (above = long only, below = short only)
    4. Entry: Price tests S/R level with rejection candle
    5. SL: Behind the S/R level
    6. TP: 2:1 R:R or next S/R level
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
        
        # Swing detection
        self.swing_lookback = config.get("swing_lookback", 20)
        self.min_swing_distance = config.get("min_swing_distance", 1.0)  # $ minimum between swings
        
        # S/R clustering
        self.cluster_threshold = config.get("cluster_threshold", 2.0)  # $ to cluster swings
        self.min_touches = config.get("min_touches", 2)  # Minimum touches for valid level
        
        # EMA 200 trend filter
        self.ema200_len = config.get("ema200_len", 200)
        
        # Entry parameters
        self.rejection_body_ratio = config.get("rejection_body_ratio", 0.3)  # Wick/body ratio
        self.min_wick_size = config.get("min_wick_size", 0.5)  # Minimum wick in $
        
        # Risk parameters
        self.sl_buffer = config.get("sl_buffer", 1.0)  # $ behind S/R level
        self.risk_reward = config.get("risk_reward", 2.0)  # 2:1 R:R
        self.risk_per_trade_pct = config.get("risk_per_trade_pct", 0.5)
        self.max_positions = config.get("max_positions", 1)
        
        # Session filter (optional)
        self.use_session_filter = config.get("use_session_filter", False)
        self.session_start = config.get("session_start", 13)  # 13:00 UTC
        self.session_end = config.get("session_end", 17)  # 17:00 UTC
        
        # === Internal State ===
        self._close_prices: deque = deque(maxlen=self.ema200_len + 50)
        self._high_prices: deque = deque(maxlen=self.swing_lookback * 3)
        self._low_prices: deque = deque(maxlen=self.swing_lookback * 3)
        self._timestamps: deque = deque(maxlen=self.swing_lookback * 3)
        self._opens: deque = deque(maxlen=self.swing_lookback * 3)
        
        # EMA 200
        self._ema200: Optional[float] = None
        self._prev_ema200: Optional[float] = None
        
        # S/R Levels
        self.sr_levels: List[SRLevel] = []
        self.swing_points: List[SwingPoint] = []
        
        # Trade state
        self.in_trade = False
        self.trade_side: Optional[str] = None
        self.trade_entry_price: float = 0.0
        self.trade_stop_loss: float = 0.0
        self.trade_take_profit: float = 0.0
        
        # Warmup
        self._warmup_candles = 0
        self._min_warmup = max(self.ema200_len, self.swing_lookback * 2) + 10
        
        # Register handlers
        self.event_engine.register_handler(EventType.RISK_CHECK, self._on_risk_check)
    
    def _on_risk_check(self, event) -> None:
        data = event.data
        if data.get("reset_daily"):
            pass  # Daily reset if needed
    
    def on_start(self) -> None:
        self.log("SupportResistanceStrategy v1.1 started for XAUUSD M5")
    
    def on_stop(self) -> None:
        self.log("SupportResistanceStrategy v1.1 stopped")
    
    def on_candle(self, candle: Candle, zones: List[Zone]) -> List[Signal]:
        if candle.symbol != self.symbol or candle.timeframe != self.timeframe:
            return []
        
        signals = []
        
        # Update price buffers
        self._close_prices.append(candle.close)
        self._high_prices.append(candle.high)
        self._low_prices.append(candle.low)
        self._opens.append(candle.open)
        self._timestamps.append(candle.timestamp)
        
        # Update EMA 200
        self._update_ema200(candle.close)
        
        # Warmup
        self._warmup_candles += 1
        if self._warmup_candles < self._min_warmup:
            self._detect_swings()
            return []
        
        # Detect swings and update S/R levels
        self._detect_swings()
        self._update_sr_levels(candle)
        
        # Check session filter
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
        
        # Check exit signals (in-trade management)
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
        """Called when trade closes."""
        self.in_trade = False
        self.trade_side = None
    
    # ==================== Indicator Calculations ====================
    
    def _update_ema200(self, close: float) -> None:
        """Update EMA 200 incrementally."""
        alpha = 2.0 / (self.ema200_len + 1)
        if self._ema200 is None:
            self._ema200 = close
        else:
            self._prev_ema200 = self._ema200
            self._ema200 = alpha * close + (1 - alpha) * self._ema200
    
    def _get_trend(self) -> str:
        """Get trend direction from EMA 200."""
        if self._ema200 is None or self._prev_ema200 is None:
            return "UNKNOWN"
        
        # Need price relative to EMA 200
        if len(self._close_prices) == 0:
            return "UNKNOWN"
        
        current_price = self._close_prices[-1]
        
        if current_price > self._ema200 and self._ema200 > self._prev_ema200:
            return "BULLISH"
        elif current_price < self._ema200 and self._ema200 < self._prev_ema200:
            return "BEARISH"
        return "UNKNOWN"
    
    def _detect_swings(self) -> None:
        """Detect swing highs and lows."""
        if len(self._high_prices) < self.swing_lookback * 2:
            return
        
        highs = list(self._high_prices)
        lows = list(self._low_prices)
        timestamps = list(self._timestamps)
        
        # Find swing highs (higher than N candles on each side)
        n = self.swing_lookback
        for i in range(n, len(highs) - n):
            if all(highs[i] > highs[j] for j in range(i - n, i + n + 1) if j != i):
                # Check if this swing is already recorded
                existing = any(abs(sp.price - highs[i]) < self.min_swing_distance and sp.point_type == "high" for sp in self.swing_points)
                if not existing:
                    self.swing_points.append(SwingPoint(
                        index=i,
                        price=highs[i],
                        timestamp=timestamps[i],
                        point_type="high"
                    ))
        
        # Find swing lows
        for i in range(n, len(lows) - n):
            if all(lows[i] < lows[j] for j in range(i - n, i + n + 1) if j != i):
                existing = any(abs(sp.price - lows[i]) < self.min_swing_distance and sp.point_type == "low" for sp in self.swing_points)
                if not existing:
                    self.swing_points.append(SwingPoint(
                        index=i,
                        price=lows[i],
                        timestamp=timestamps[i],
                        point_type="low"
                    ))
    
    def _update_sr_levels(self, candle: Candle) -> None:
        """Cluster swing points into S/R levels and update touch counts."""
        # Cluster swing highs into resistance levels
        highs = [sp.price for sp in self.swing_points if sp.point_type == "high"]
        lows = [sp.price for sp in self.swing_points if sp.point_type == "low"]
        
        # Process resistance levels
        for price in highs:
            self._add_or_update_level(price, "resistance", candle.timestamp)
        
        # Process support levels
        for price in lows:
            self._add_or_update_level(price, "support", candle.timestamp)
        
        # Check for level touches on current candle
        for level in self.sr_levels:
            if not level.is_active:
                continue
            
            # Check if price tested this level
            if level.level_type == "support":
                if candle.low <= level.zone_top and candle.close >= level.zone_bottom:
                    level.strength += 1
                    level.last_touch = candle.timestamp
            else:  # resistance
                if candle.high >= level.zone_bottom and candle.close <= level.zone_top:
                    level.strength += 1
                    level.last_touch = candle.timestamp
        
        # Remove old/inactive levels (keep last 50)
        self.sr_levels = [l for l in self.sr_levels if l.is_active][-50:]
    
    def _add_or_update_level(self, price: float, level_type: str, timestamp: datetime) -> None:
        """Add new level or update existing cluster."""
        zone_size = self.cluster_threshold
        zone_top = price + zone_size / 2
        zone_bottom = price - zone_size / 2
        
        # Check if close to existing level
        for level in self.sr_levels:
            if level.level_type == level_type:
                if level.zone_bottom <= price <= level.zone_top:
                    # Update existing level
                    level.price = (level.price * level.strength + price) / (level.strength + 1)
                    level.zone_top = level.price + zone_size / 2
                    level.zone_bottom = level.price - zone_size / 2
                    level.last_touch = timestamp
                    return
        
        # Create new level
        new_level = SRLevel(
            price=price,
            level_type=level_type,
            strength=1,
            first_touch=timestamp,
            last_touch=timestamp,
            zone_top=zone_top,
            zone_bottom=zone_bottom,
        )
        self.sr_levels.append(new_level)
    
    def _check_entry(self, candle: Candle, trend: str) -> Optional[Signal]:
        """Check for S/R rejection entry signals."""
        if self.in_trade:
            return None
        
        # Check each active level
        for level in self.sr_levels:
            if not level.is_active or level.strength < self.min_touches:
                continue
            
            # Trend filter
            if trend == "BULLISH" and level.level_type != "support":
                continue
            if trend == "BEARISH" and level.level_type != "resistance":
                continue
            
            # Check for rejection pattern
            rejection = self._check_rejection(candle, level)
            if not rejection:
                continue
            
            # Valid entry found
            if level.level_type == "support" and trend == "BULLISH":
                return self._create_long_signal(candle, level)
            elif level.level_type == "resistance" and trend == "BEARISH":
                return self._create_short_signal(candle, level)
        
        return None
    
    def _check_rejection(self, candle: Candle, level: SRLevel) -> bool:
        """Check if candle shows rejection at level."""
        body_size = abs(candle.close - candle.open)
        if body_size == 0:
            return False
        
        if level.level_type == "support":
            # Price dipped into support zone and closed back up
            lower_wick = min(candle.open, candle.close) - candle.low
            upper_wick = candle.high - max(candle.open, candle.close)
            
            # Must have significant lower wick into the zone
            if lower_wick < self.min_wick_size:
                return False
            
            # Lower wick should be larger than body (rejection)
            if lower_wick / body_size < self.rejection_body_ratio:
                return False
            
            # Close should be above zone bottom (rejection confirmed)
            if candle.close < level.zone_bottom:
                return False
            
            return True
        
        else:  # resistance
            # Price spiked into resistance zone and closed back down
            upper_wick = candle.high - max(candle.open, candle.close)
            lower_wick = min(candle.open, candle.close) - candle.low
            
            if upper_wick < self.min_wick_size:
                return False
            
            if upper_wick / body_size < self.rejection_body_ratio:
                return False
            
            if candle.close > level.zone_top:
                return False
            
            return True
    
    def _create_long_signal(self, candle: Candle, level: SRLevel) -> Signal:
        """Create buy signal for support rejection."""
        sl_price = level.zone_bottom - self.sl_buffer
        risk = candle.close - sl_price
        tp_price = candle.close + (risk * self.risk_reward)
        
        # Cap TP at next resistance level
        for res_level in self.sr_levels:
            if res_level.level_type == "resistance" and res_level.price > candle.close:
                if res_level.price < tp_price:
                    tp_price = res_level.price - 0.5  # Slightly below resistance
                break
        
        size = self._calculate_position_size(candle.close, sl_price)
        
        return Signal(
            signal_type=SignalType.BUY,
            symbol=self.symbol,
            entry_price=candle.close,
            stop_loss=sl_price,
            take_profit=tp_price,
            size=size,
            strength=SignalStrength.STRONG,
            reason=f"SUPPORT_REJECTION: Level at {level.price:.2f} (touches={level.strength})",
            candle=candle,
            metadata={
                "strategy": "v1.1_sr",
                "level_price": level.price,
                "level_strength": level.strength,
                "level_type": "support",
                "ema200": self._ema200,
            }
        )
    
    def _create_short_signal(self, candle: Candle, level: SRLevel) -> Signal:
        """Create sell signal for resistance rejection."""
        sl_price = level.zone_top + self.sl_buffer
        risk = sl_price - candle.close
        tp_price = candle.close - (risk * self.risk_reward)
        
        # Cap TP at next support level
        for sup_level in self.sr_levels:
            if sup_level.level_type == "support" and sup_level.price < candle.close:
                if sup_level.price > tp_price:
                    tp_price = sup_level.price + 0.5  # Slightly above support
                break
        
        size = self._calculate_position_size(candle.close, sl_price)
        
        return Signal(
            signal_type=SignalType.SELL,
            symbol=self.symbol,
            entry_price=candle.close,
            stop_loss=sl_price,
            take_profit=tp_price,
            size=size,
            strength=SignalStrength.STRONG,
            reason=f"RESISTANCE_REJECTION: Level at {level.price:.2f} (touches={level.strength})",
            candle=candle,
            metadata={
                "strategy": "v1.1_sr",
                "level_price": level.price,
                "level_strength": level.strength,
                "level_type": "resistance",
                "ema200": self._ema200,
            }
        )
    
    def _check_exit(self, candle: Candle) -> Optional[Signal]:
        """Check for exit signals (SL/TP handled by execution engine, this is for early exits)."""
        if not self.in_trade:
            return None
        
        # Exit if trend reverses (price crosses EMA 200)
        if self.trade_side == "LONG" and candle.close < self._ema200:
            return Signal(
                signal_type=SignalType.CLOSE_LONG,
                symbol=self.symbol,
                entry_price=candle.close,
                strength=SignalStrength.MODERATE,
                reason="TREND_REVERSAL: Price crossed below EMA 200",
                candle=candle,
            )
        elif self.trade_side == "SHORT" and candle.close > self._ema200:
            return Signal(
                signal_type=SignalType.CLOSE_SHORT,
                symbol=self.symbol,
                entry_price=candle.close,
                strength=SignalStrength.MODERATE,
                reason="TREND_REVERSAL: Price crossed above EMA 200",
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
            "ema200": round(self._ema200, 2) if self._ema200 else 0,
            "trend": self._get_trend(),
            "sr_levels_count": len(self.sr_levels),
            "active_supports": len([l for l in self.sr_levels if l.level_type == "support" and l.is_active]),
            "active_resistances": len([l for l in self.sr_levels if l.level_type == "resistance" and l.is_active]),
            "in_trade": self.in_trade,
            "trade_side": self.trade_side,
        }


def create_support_resistance_strategy(
    event_engine: EventEngine,
    portfolio: Portfolio,
    config: Optional[Dict[str, Any]] = None,
) -> SupportResistanceStrategy:
    default_config = {
        "name": "SupportResistance_Gold_M5",
        "symbol": "XAUUSD",
        "timeframe": "M5",
        "swing_lookback": 20,
        "min_swing_distance": 1.0,
        "cluster_threshold": 2.0,
        "min_touches": 2,
        "ema200_len": 200,
        "rejection_body_ratio": 0.3,
        "min_wick_size": 0.5,
        "sl_buffer": 1.0,
        "risk_reward": 2.0,
        "risk_per_trade_pct": 0.5,
        "max_positions": 1,
        "use_session_filter": False,
        "session_start": 13,
        "session_end": 17,
        "enabled": True,
    }
    if config:
        default_config.update(config)
    return SupportResistanceStrategy(default_config, event_engine, portfolio)


# Register strategy
StrategyRegistry.register_strategy("support_resistance", SupportResistanceStrategy)