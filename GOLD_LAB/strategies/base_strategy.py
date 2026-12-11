"""
Abstract base strategy class for trading strategies.
All strategies must inherit from BaseStrategy and implement required methods.
"""

from __future__ import annotations
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Any, Optional, Callable
from enum import Enum

from core.event_engine import EventEngine, Event, EventType
from core.portfolio import Portfolio, Position, PositionSide, Order, OrderSide, OrderType
from core.debug_logger import get_logger


class SignalType(Enum):
    """Types of trading signals."""
    BUY = "BUY"
    SELL = "SELL"
    CLOSE_LONG = "CLOSE_LONG"
    CLOSE_SHORT = "CLOSE_SHORT"
    CLOSE_ALL = "CLOSE_ALL"
    MODIFY_SL = "MODIFY_SL"
    MODIFY_TP = "MODIFY_TP"


class SignalStrength(Enum):
    """Signal strength/confidence levels."""
    WEAK = 1
    MODERATE = 2
    STRONG = 3
    VERY_STRONG = 4


@dataclass
class Candle:
    """OHLCV candle data with optional bid/ask for spread-aware strategies."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    symbol: str = ""
    timeframe: str = "M1"
    # Bid/ask prices (optional, populated by backtest runner when available)
    bid_open: Optional[float] = None
    bid_high: Optional[float] = None
    bid_low: Optional[float] = None
    bid_close: Optional[float] = None
    ask_open: Optional[float] = None
    ask_high: Optional[float] = None
    ask_low: Optional[float] = None
    ask_close: Optional[float] = None
    spread: Optional[float] = None
    
    @property
    def body_size(self) -> float:
        """Absolute body size."""
        return abs(self.close - self.open)
    
    @property
    def range_size(self) -> float:
        """Total candle range."""
        return self.high - self.low
    
    @property
    def is_bullish(self) -> bool:
        """True if close > open."""
        return self.close > self.open
    
    @property
    def is_bearish(self) -> bool:
        """True if close < open."""
        return self.close < self.open
    
    @property
    def upper_wick(self) -> float:
        """Upper wick size."""
        return self.high - max(self.open, self.close)
    
    @property
    def lower_wick(self) -> float:
        """Lower wick size."""
        return min(self.open, self.close) - self.low
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
        }


@dataclass
class Zone:
    """Price zone (support/resistance, supply/demand, order block, etc.)."""
    zone_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    zone_type: str = "zone"  # support, resistance, supply, demand, order_block, fvg, etc.
    symbol: str = ""
    timeframe: str = ""
    top_price: float = 0.0
    bottom_price: float = 0.0
    strength: float = 1.0  # 0.0 to 1.0
    created_at: datetime = field(default_factory=datetime.now)
    tested_count: int = 0
    last_tested: Optional[datetime] = None
    is_active: bool = True
    is_fresh: bool = True  # Not yet tested
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def mid_price(self) -> float:
        """Middle price of zone."""
        return (self.top_price + self.bottom_price) / 2
    
    @property
    def zone_height(self) -> float:
        """Height of zone."""
        return abs(self.top_price - self.bottom_price)
    
    def contains_price(self, price: float) -> bool:
        """Check if price is within zone."""
        low = min(self.top_price, self.bottom_price)
        high = max(self.top_price, self.bottom_price)
        return low <= price <= high
    
    def distance_to_zone(self, price: float) -> float:
        """Distance from price to nearest zone edge (in price units)."""
        low = min(self.top_price, self.bottom_price)
        high = max(self.top_price, self.bottom_price)
        if price < low:
            return low - price
        elif price > high:
            return price - high
        return 0.0  # Inside zone
    
    def mark_tested(self, timestamp: Optional[datetime] = None) -> None:
        """Mark zone as tested."""
        self.tested_count += 1
        self.last_tested = timestamp or datetime.now()
        self.is_fresh = False
    
    def invalidate(self) -> None:
        """Mark zone as invalidated."""
        self.is_active = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "zone_type": self.zone_type,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "top_price": self.top_price,
            "bottom_price": self.bottom_price,
            "strength": self.strength,
            "created_at": self.created_at.isoformat(),
            "tested_count": self.tested_count,
            "last_tested": self.last_tested.isoformat() if self.last_tested else None,
            "is_active": self.is_active,
            "is_fresh": self.is_fresh,
            "metadata": self.metadata,
        }


@dataclass
class Signal:
    """Trading signal generated by strategy."""
    signal_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    strategy_name: str = ""
    symbol: str = ""
    signal_type: SignalType = SignalType.BUY
    strength: SignalStrength = SignalStrength.MODERATE
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    size: Optional[float] = None  # Position size in lots (None = use risk-based sizing)
    timestamp: datetime = field(default_factory=datetime.now)
    candle: Optional[Candle] = None
    zone: Optional[Zone] = None
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    expires_at: Optional[datetime] = None  # Signal expiration
    
    def to_order(self, portfolio: Portfolio) -> Order:
        """Convert signal to an order (requires portfolio for sizing)."""
        side = OrderSide.BUY if self.signal_type in (SignalType.BUY, SignalType.CLOSE_SHORT) else OrderSide.SELL
        order_type = OrderType.MARKET if self.entry_price is None else OrderType.LIMIT
        
        # Calculate size if not specified
        size = self.size
        if size is None and self.entry_price:
            # This would use risk-based sizing - simplified here
            size = 0.1
        
        return Order(
            symbol=self.symbol,
            side=side,
            order_type=order_type,
            size=size or 0.1,
            price=self.entry_price,
            stop_loss=self.stop_loss,
            take_profit=self.take_profit,
            metadata={
                "signal_id": self.signal_id,
                "strategy": self.strategy_name,
                "reason": self.reason,
            }
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "strategy_name": self.strategy_name,
            "symbol": self.symbol,
            "signal_type": self.signal_type.value,
            "strength": self.strength.name,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "size": self.size,
            "timestamp": self.timestamp.isoformat(),
            "reason": self.reason,
            "metadata": self.metadata,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
        }


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.
    
    Strategies receive market data and zone updates via the event engine,
    and generate signals which are emitted as SIGNAL events.
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        event_engine: EventEngine,
        portfolio: Portfolio,
        zone_engine: Optional[Any] = None,  # ZoneEngine type hint avoided for circular import
    ):
        """
        Initialize strategy.
        
        Args:
            config: Strategy configuration dictionary.
            event_engine: Event engine for emitting/receiving events.
            portfolio: Portfolio for account/position info.
            zone_engine: Optional zone engine for zone management.
        """
        self.config = config
        self.event_engine = event_engine
        self.portfolio = portfolio
        self.zone_engine = zone_engine
        
        self.name = config.get("name", self.__class__.__name__)
        self.symbols = config.get("symbols", ["XAUUSD"])
        self.timeframes = config.get("timeframes", ["M15", "H1", "H4"])
        self.enabled = config.get("enabled", True)
        self.debug_enabled = config.get("debug", False)
        self._logger = get_logger(f"strategies.{self.__class__.__name__}")
        
        # Strategy state
        self._is_running = False
        self._candle_buffer: Dict[str, List[Candle]] = {}  # symbol -> candles
        self._max_candles = config.get("max_candles", 500)
        self._last_signal_time: Dict[str, datetime] = {}
        self._signal_cooldown = config.get("signal_cooldown_seconds", 60)
        
        # Register event handlers
        self._register_handlers()
    
    def _register_handlers(self) -> None:
        """Register event handlers for this strategy."""
        self.event_engine.register_handler(EventType.CANDLE_CLOSED, self._on_candle_event)
        self.event_engine.register_handler(EventType.ZONE_UPDATE, self._on_zone_event)
        self.event_engine.register_handler(EventType.POSITION_OPENED, self._on_position_opened)
        self.event_engine.register_handler(EventType.POSITION_CLOSED, self._on_position_closed)
        self.event_engine.register_handler(EventType.STRATEGY_START, self._on_strategy_start)
        self.event_engine.register_handler(EventType.STRATEGY_STOP, self._on_strategy_stop)
    
    def _on_candle_event(self, event: Event) -> None:
        """Handle incoming candle event."""
        if not self._is_running:
            return
        
        data = event.data
        candle = data.get("candle")
        if not candle:
            return
        
        symbol = candle.symbol
        if symbol not in self.symbols:
            return
        
        # Add to buffer
        if symbol not in self._candle_buffer:
            self._candle_buffer[symbol] = []
        
        self._candle_buffer[symbol].append(candle)
        if len(self._candle_buffer[symbol]) > self._max_candles:
            self._candle_buffer[symbol].pop(0)
        
        # Get current zones for this symbol/timeframe
        zones = self._get_current_zones(symbol, candle.timeframe)
        
        # Process candle
        signals = self.on_candle(candle, zones)
        
        # Emit signals
        for signal in signals:
            self._emit_signal(signal)
    
    def _on_zone_event(self, event: Event) -> None:
        """Handle zone update event."""
        if not self._is_running:
            return
        
        data = event.data
        zone = data.get("zone")
        event_type = data.get("event_type", "updated")
        
        if zone and zone.symbol in self.symbols:
            self.on_zone_update(zone, event_type)
    
    def _on_position_opened(self, event: Event) -> None:
        """Handle position opened event."""
        position = event.data.get("position")
        if position:
            self.on_position_update(position)
    
    def _on_position_closed(self, event: Event) -> None:
        """Handle position closed event."""
        position = event.data.get("position")
        if position:
            self.on_position_update(position)
    
    def _on_strategy_start(self, event: Event) -> None:
        """Handle strategy start event."""
        if event.data.get("strategy_name") == self.name:
            self.start()
    
    def _on_strategy_stop(self, event: Event) -> None:
        """Handle strategy stop event."""
        if event.data.get("strategy_name") == self.name:
            self.stop()
    
    def _get_current_zones(self, symbol: str, timeframe: str) -> List[Zone]:
        """Get current active zones for symbol/timeframe."""
        if self.zone_engine:
            return self.zone_engine.get_zones(symbol, timeframe, active_only=True)
        return []
    
    def _emit_signal(self, signal: Signal) -> None:
        """Emit a signal event with cooldown check."""
        # Use the simulated candle time (not wall-clock time) so cooldowns and
        # timestamps behave deterministically in backtests.
        key = f"{signal.symbol}_{signal.signal_type.value}"
        now = signal.candle.timestamp if signal.candle is not None else datetime.now()
        
        if key in self._last_signal_time:
            elapsed = (now - self._last_signal_time[key]).total_seconds()
            if elapsed < self._signal_cooldown:
                self.debug(
                    f"SIGNAL_DROPPED cooldown={self._signal_cooldown - elapsed:.1f}s "
                    f"type={signal.signal_type.value} reason={signal.reason}"
                )
                return
        
        signal.strategy_name = self.name
        signal.timestamp = now
        
        self.debug(
            f"SIGNAL_EMITTED type={signal.signal_type.value} entry={signal.entry_price} "
            f"SL={signal.stop_loss} TP={signal.take_profit} size={signal.size} "
            f"reason={signal.reason}"
        )
        event = Event(
            event_type=EventType.SIGNAL,
            data={"signal": signal},
            source=self.name
        )
        self.event_engine.emit(event)
        self._last_signal_time[key] = now
    
    def start(self) -> None:
        """Start the strategy."""
        self._is_running = True
        self.on_start()
    
    def stop(self) -> None:
        """Stop the strategy."""
        self._is_running = False
        self.on_stop()
    
    def is_running(self) -> bool:
        """Check if strategy is running."""
        return self._is_running
    
    def get_candles(self, symbol: str, count: Optional[int] = None) -> List[Candle]:
        """Get recent candles for a symbol."""
        candles = self._candle_buffer.get(symbol, [])
        if count:
            return candles[-count:]
        return candles
    
    def get_latest_candle(self, symbol: str) -> Optional[Candle]:
        """Get the most recent candle for a symbol."""
        candles = self._candle_buffer.get(symbol, [])
        return candles[-1] if candles else None
    
    # ==================== Abstract Methods ====================
    
    @abstractmethod
    def on_candle(self, candle: Candle, zones: List[Zone]) -> List[Signal]:
        """
        Process a new candle and generate trading signals.
        
        Args:
            candle: The new closed candle.
            zones: Current active zones for the symbol/timeframe.
            
        Returns:
            List of Signal objects (empty if no signals).
        """
        pass
    
    @abstractmethod
    def on_zone_update(self, zone: Zone, event: str) -> None:
        """
        Handle zone updates (touched, invalidated, created, etc.).
        
        Args:
            zone: The zone that was updated.
            event: Type of event - "created", "touched", "invalidated", "strength_changed".
        """
        pass
    
    # ==================== Optional Hooks ====================
    
    def on_start(self) -> None:
        """Called when strategy starts. Override for initialization."""
        pass
    
    def on_stop(self) -> None:
        """Called when strategy stops. Override for cleanup."""
        pass
    
    def on_position_update(self, position: Position) -> None:
        """
        Called when a position is opened/closed/modified.
        Override to track positions or adjust strategy.
        """
        pass
    
    def on_tick(self, bid: float, ask: float, symbol: str) -> None:
        """
        Called on each price tick (if subscribed).
        Override for tick-based strategies.
        """
        pass
    
    def on_risk_check(self, event: Event) -> None:
        """
        Called when risk check event occurs.
        Override for custom risk handling.
        """
        pass
    
    # ==================== Utility Methods ====================
    
    def calculate_position_size(
        self,
        entry_price: float,
        stop_loss: float,
        risk_pct: float = 1.0,
        symbol: str = "XAUUSD"
    ) -> float:
        """
        Calculate position size based on risk percentage.
        
        Args:
            entry_price: Planned entry price.
            stop_loss: Stop loss price.
            risk_pct: Risk as percentage of equity (e.g., 1.0 = 1%).
            symbol: Trading symbol.
            
        Returns:
            Position size in lots.
        """
        equity = self.portfolio.equity
        risk_amount = equity * (risk_pct / 100.0)
        
        price_diff = abs(entry_price - stop_loss)
        if price_diff == 0:
            return 0.0
        
        spec = self.portfolio.get_contract_spec(symbol)
        pip_value = spec.point_value * spec.lot_size
        size = risk_amount / (price_diff * pip_value)
        
        # Round to lot step
        lot_step = spec.lot_step
        size = round(size / lot_step) * lot_step
        
        # Clamp to limits
        size = max(spec.min_lot, min(spec.max_lot, size))
        
        return size
    
    def get_account_risk(self) -> Dict[str, Any]:
        """Get current account risk metrics."""
        return {
            "equity": self.portfolio.equity,
            "balance": self.portfolio.balance,
            "used_margin": self.portfolio.used_margin,
            "free_margin": self.portfolio.free_margin,
            "margin_level": self.portfolio.margin_level,
            "open_positions": self.portfolio.open_position_count,
            "unrealized_pnl": self.portfolio.unrealized_pnl,
            "drawdown_pct": self.portfolio.drawdown,
        }
    
    def log(self, message: str, level: str = "INFO") -> None:
        """Log a message via event engine."""
        event = Event(
            event_type=EventType.ERROR if level == "ERROR" else EventType.MARKET_DATA,
            data={"log": message, "level": level, "strategy": self.name},
            source=self.name
        )
        self.event_engine.emit(event)

    def debug(self, message: str) -> None:
        """Write a detailed strategy decision trace when debug mode is enabled."""
        if self.debug_enabled:
            self._logger.debug("%s | %s", self.name, message)


# Strategy mixins for common functionality

class TrendFollowingMixin:
    """Mixin for trend-following strategies."""
    
    def get_trend(self, candles: List[Candle], period: int = 50) -> str:
        """Determine trend direction using SMA."""
        if len(candles) < period:
            return "UNKNOWN"
        
        recent = candles[-period:]
        sma = sum(c.close for c in recent) / period
        current = candles[-1].close
        
        if current > sma * 1.005:
            return "BULLISH"
        elif current < sma * 0.995:
            return "BEARISH"
        return "SIDEWAYS"


class MeanReversionMixin:
    """Mixin for mean reversion strategies."""
    
    def get_bollinger_bands(self, candles: List[Candle], period: int = 20, std_dev: float = 2.0) -> Dict[str, float]:
        """Calculate Bollinger Bands."""
        if len(candles) < period:
            return {"upper": 0, "middle": 0, "lower": 0}
        
        recent = candles[-period:]
        closes = [c.close for c in recent]
        mean = sum(closes) / period
        variance = sum((c - mean) ** 2 for c in closes) / period
        std = variance ** 0.5
        
        return {
            "upper": mean + std_dev * std,
            "middle": mean,
            "lower": mean - std_dev * std,
        }
    
    def get_rsi(self, candles: List[Candle], period: int = 14) -> float:
        """Calculate RSI."""
        if len(candles) < period + 1:
            return 50.0
        
        gains = []
        losses = []
        
        for i in range(-period, 0):
            change = candles[i].close - candles[i-1].close
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
        
        avg_gain = sum(gains) / period
        avg_loss = sum(losses) / period
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))


class BreakoutMixin:
    """Mixin for breakout strategies."""
    
    def get_donchian_channel(self, candles: List[Candle], period: int = 20) -> Dict[str, float]:
        """Calculate Donchian Channel."""
        if len(candles) < period:
            return {"upper": 0, "lower": 0, "middle": 0}
        
        recent = candles[-period:]
        upper = max(c.high for c in recent)
        lower = min(c.low for c in recent)
        
        return {
            "upper": upper,
            "lower": lower,
            "middle": (upper + lower) / 2,
        }
    
    def is_breakout(self, candle: Candle, upper: float, lower: float) -> Optional[str]:
        """Check if candle breaks Donchian channel."""
        if candle.close > upper:
            return "LONG"
        elif candle.close < lower:
            return "SHORT"
        return None
