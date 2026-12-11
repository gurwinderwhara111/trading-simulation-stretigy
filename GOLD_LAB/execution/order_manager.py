"""
Order Management System for GOLD LAB Execution Engine.

Handles order lifecycle: CREATED → SUBMITTED → ACCEPTED → PARTIALLY_FILLED / FILLED / CANCELLED / REJECTED
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, List
from datetime import datetime, timezone
import uuid

from core.debug_logger import get_logger


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LOSS = "STOP_LOSS"
    TAKE_PROFIT = "TAKE_PROFIT"


class OrderStatus(Enum):
    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"
    ACCEPTED = "ACCEPTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class Order:
    """
    Represents a trading order with full lifecycle tracking.
    
    Attributes:
        order_id: Unique identifier for the order
        symbol: Trading symbol (e.g., "XAUUSD")
        side: BUY or SELL
        order_type: MARKET, LIMIT, STOP, STOP_LOSS, TAKE_PROFIT
        price: Limit/stop price (None for MARKET orders)
        size: Order quantity in lots
        status: Current order status
        created_at: Timestamp when order was created
        filled_at: Timestamp when order was fully filled
        filled_price: Average fill price
        filled_size: Total filled quantity
        parent_order_id: For SL/TP orders linked to a position
        stop_price: Stop trigger price (for STOP orders)
        stop_loss: Stop loss price (for position protection)
        take_profit: Take profit price (for position protection)
        time_in_force: Order validity (GTC, IOC, FOK, DAY)
        metadata: Additional strategy-specific data
    """
    order_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.MARKET
    price: Optional[float] = None
    size: float = 0.0
    status: OrderStatus = OrderStatus.CREATED
    created_at: Optional[datetime] = field(default_factory=lambda: datetime.now(timezone.utc))
    filled_at: Optional[datetime] = None
    filled_price: float = 0.0
    filled_size: float = 0.0
    parent_order_id: Optional[str] = None
    stop_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    time_in_force: str = "GTC"
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        if self.stop_price is None and self.order_type in (OrderType.STOP, OrderType.STOP_LOSS, OrderType.TAKE_PROFIT):
            self.stop_price = self.price
    
    @property
    def remaining_size(self) -> float:
        """Returns unfilled quantity."""
        return max(0.0, self.size - self.filled_size)
    
    @property
    def is_active(self) -> bool:
        """Returns True if order can still be filled."""
        return self.status in (OrderStatus.SUBMITTED, OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED)
    
    @property
    def is_complete(self) -> bool:
        """Returns True if order is in a terminal state."""
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED)
    
    @property
    def fill_ratio(self) -> float:
        """Returns fill ratio (0.0 to 1.0)."""
        if self.size == 0:
            return 0.0
        return self.filled_size / self.size
    
    def to_dict(self) -> Dict:
        """Serializes order to dictionary."""
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "order_type": self.order_type.value,
            "price": self.price,
            "size": self.size,
            "status": self.status.value,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "filled_at": self.filled_at.isoformat() if self.filled_at else None,
            "filled_price": self.filled_price,
            "filled_size": self.filled_size,
            "parent_order_id": self.parent_order_id,
            "stop_price": self.stop_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "time_in_force": self.time_in_force,
            "metadata": self.metadata,
        }


class OrderManager:
    """
    Manages order lifecycle and state transitions.
    
    Emits events: ORDER_SUBMITTED, ORDER_ACCEPTED, ORDER_FILLED, ORDER_PARTIALLY_FILLED,
    ORDER_CANCELLED, ORDER_REJECTED, ORDER_EXPIRED
    """
    
    def __init__(self):
        self._orders: Dict[str, Order] = {}
        self._open_orders_by_symbol: Dict[str, List[str]] = {}
        self._event_handlers: Dict[str, List[callable]] = {}
        self._logger = get_logger("execution.order_manager")
    
    def register_event_handler(self, event_type: str, handler: callable):
        """Register a callback for order events."""
        if event_type not in self._event_handlers:
            self._event_handlers[event_type] = []
        self._event_handlers[event_type].append(handler)
    
    def _emit(self, event_type: str, order: Order, **kwargs):
        """Emit event to registered handlers."""
        for handler in self._event_handlers.get(event_type, []):
            try:
                handler(order, **kwargs)
            except Exception as e:
                # Log error but don't break order processing
                self._logger.exception(
                    "Event handler error event=%s order=%s", event_type, order.order_id
                )
    
    def submit_order(self, order: Order) -> Order:
        """
        Validate and submit an order.
        
        Transitions: CREATED → SUBMITTED → ACCEPTED
        Emits: ORDER_SUBMITTED, ORDER_ACCEPTED
        """
        # Validate order
        validation_error = self._validate_order(order)
        if validation_error:
            order.status = OrderStatus.REJECTED
            self._logger.warning(
                "ORDER_REJECTED id=%s reason=%s", order.order_id, validation_error
            )
            self._emit("ORDER_REJECTED", order, reason=validation_error)
            return order
        
        # Assign ID if not provided
        if not order.order_id or order.order_id in self._orders:
            order.order_id = str(uuid.uuid4())[:8]
        
        # Transition to SUBMITTED
        order.status = OrderStatus.SUBMITTED
        self._orders[order.order_id] = order
        
        # Add to symbol index
        if order.symbol not in self._open_orders_by_symbol:
            self._open_orders_by_symbol[order.symbol] = []
        self._open_orders_by_symbol[order.symbol].append(order.order_id)
        
        self._logger.debug(
            "ORDER_SUBMITTED id=%s type=%s side=%s size=%.4f price=%s SL=%s TP=%s",
            order.order_id, order.order_type.value, order.side.value, order.size,
            order.price, order.stop_loss, order.take_profit,
        )
        self._emit("ORDER_SUBMITTED", order)
        
        # Auto-accept (in real broker this would be async)
        return self._accept_order(order.order_id)
    
    def _validate_order(self, order: Order) -> Optional[str]:
        """Validate order parameters. Returns error message or None if valid."""
        if not order.symbol:
            return "Symbol is required"
        if order.size <= 0:
            return "Order size must be positive"
        if order.order_type in (OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LOSS, OrderType.TAKE_PROFIT):
            if order.price is None or order.price <= 0:
                return f"{order.order_type.value} order requires a valid price"
        return None
    
    def _accept_order(self, order_id: str) -> Order:
        """Accept a submitted order."""
        order = self._orders.get(order_id)
        if not order:
            return None
        
        if order.status != OrderStatus.SUBMITTED:
            return order
        
        order.status = OrderStatus.ACCEPTED
        self._logger.debug(
            "ORDER_ACCEPTED id=%s type=%s side=%s size=%.4f",
            order.order_id, order.order_type.value, order.side.value, order.size,
        )
        self._emit("ORDER_ACCEPTED", order)
        return order
    
    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an open order.
        
        Transitions: SUBMITTED/ACCEPTED/PARTIALLY_FILLED → CANCELLED
        Emits: ORDER_CANCELLED
        """
        order = self._orders.get(order_id)
        if not order:
            return False
        
        if not order.is_active:
            return False
        
        order.status = OrderStatus.CANCELLED
        self._remove_from_symbol_index(order)
        self._logger.debug(
            "ORDER_CANCELLED id=%s type=%s reason=explicit_or_sibling",
            order.order_id, order.order_type.value,
        )
        self._emit("ORDER_CANCELLED", order)
        return True
    
    def cancel_all_orders(self, symbol: Optional[str] = None) -> int:
        """Cancel all open orders for a symbol or all symbols."""
        cancelled = 0
        orders_to_cancel = []
        
        if symbol:
            orders_to_cancel = [
                self._orders[oid] for oid in self._open_orders_by_symbol.get(symbol, [])
                if self._orders[oid].is_active
            ]
        else:
            orders_to_cancel = [o for o in self._orders.values() if o.is_active]
        
        for order in orders_to_cancel:
            if self.cancel_order(order.order_id):
                cancelled += 1
        
        return cancelled
    
    def _remove_from_symbol_index(self, order: Order):
        """Remove order from symbol index."""
        if order.symbol in self._open_orders_by_symbol:
            try:
                self._open_orders_by_symbol[order.symbol].remove(order.order_id)
            except ValueError:
                pass
            if not self._open_orders_by_symbol[order.symbol]:
                del self._open_orders_by_symbol[order.symbol]
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID."""
        return self._orders.get(order_id)
    
    def get_open_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all open (active) orders, optionally filtered by symbol."""
        if symbol:
            return [
                self._orders[oid] for oid in self._open_orders_by_symbol.get(symbol, [])
                if self._orders[oid].is_active
            ]
        return [o for o in self._orders.values() if o.is_active]
    
    def get_orders_by_parent(self, parent_order_id: str) -> List[Order]:
        """Get all orders linked to a parent order (e.g., SL/TP for a position)."""
        return [
            o for o in self._orders.values()
            if o.parent_order_id == parent_order_id
        ]
    
    def update_fill(self, order_id: str, fill_price: float, fill_size: float, fill_time: datetime) -> bool:
        """
        Update order with a fill (partial or complete).
        
        Called by FillEngine when an order executes.
        Emits: ORDER_PARTIALLY_FILLED, ORDER_FILLED
        """
        order = self._orders.get(order_id)
        if not order or not order.is_active:
            return False
        
        if fill_size <= 0:
            return False
        
        # Calculate new average fill price
        total_filled_value = order.filled_price * order.filled_size + fill_price * fill_size
        order.filled_size += fill_size
        order.filled_price = total_filled_value / order.filled_size if order.filled_size > 0 else 0
        
        if order.filled_size >= order.size:
            # Fully filled
            order.filled_size = order.size
            order.status = OrderStatus.FILLED
            order.filled_at = fill_time
            self._remove_from_symbol_index(order)
            self._logger.debug(
                "ORDER_FILLED id=%s type=%s side=%s fill=%.3f size=%.4f",
                order.order_id, order.order_type.value, order.side.value,
                fill_price, fill_size,
            )
            self._emit("ORDER_FILLED", order, fill_price=fill_price, fill_size=fill_size)
        else:
            # Partially filled
            order.status = OrderStatus.PARTIALLY_FILLED
            self._logger.debug(
                "ORDER_PARTIALLY_FILLED id=%s filled=%.4f/%.4f fill=%.3f",
                order.order_id, order.filled_size, order.size, fill_price,
            )
            self._emit("ORDER_PARTIALLY_FILLED", order, fill_price=fill_price, fill_size=fill_size)
        
        return True
    
    def trigger_stop_order(self, order_id: str, trigger_price: float, trigger_time: datetime) -> bool:
        """
        Convert a STOP order to MARKET when trigger price is hit.
        
        Emits: ORDER_TRIGGERED
        """
        order = self._orders.get(order_id)
        if not order or order.status != OrderStatus.ACCEPTED:
            return False
        
        if order.order_type not in (OrderType.STOP, OrderType.STOP_LOSS, OrderType.TAKE_PROFIT):
            return False
        
        # Convert to market order
        order.order_type = OrderType.MARKET
        order.price = None
        order.stop_price = trigger_price
        self._emit("ORDER_TRIGGERED", order, trigger_price=trigger_price, trigger_time=trigger_time)
        return True
    
    def reject_order(self, order_id: str, reason: str) -> bool:
        """Reject an order."""
        order = self._orders.get(order_id)
        if not order:
            return False
        
        order.status = OrderStatus.REJECTED
        self._remove_from_symbol_index(order)
        self._emit("ORDER_REJECTED", order, reason=reason)
        return True
    
    def get_order_history(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all orders (including completed) for a symbol."""
        if symbol:
            return [o for o in self._orders.values() if o.symbol == symbol]
        return list(self._orders.values())
    
    def clear(self):
        """Clear all orders (for new backtest run)."""
        self._orders.clear()
        self._open_orders_by_symbol.clear()
