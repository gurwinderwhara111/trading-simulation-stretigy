"""
Portfolio and position management for trading simulation.
Handles positions, orders, margin calculations, and equity tracking.
"""

from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP


class PositionSide(Enum):
    """Position direction."""
    LONG = "LONG"
    SHORT = "SHORT"


class OrderType(Enum):
    """Order types."""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


class OrderSide(Enum):
    """Order side."""
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(Enum):
    """Order status."""
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class ContractSpec:
    """Contract specifications for margin calculation."""
    symbol: str
    lot_size: float = 100000.0  # Standard lot = 100,000 units
    min_lot: float = 0.01
    max_lot: float = 100.0
    lot_step: float = 0.01
    margin_rate: float = 0.01  # 1% margin requirement
    swap_long: float = 0.0
    swap_short: float = 0.0
    point_value: float = 1.0  # Value per point per lot
    digits: int = 5


@dataclass
class Position:
    """Represents an open trading position."""
    symbol: str
    side: PositionSide
    size: float  # In lots
    entry_price: float
    current_price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    opened_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    closed_at: Optional[datetime] = None
    position_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    commission: float = 0.0
    swap: float = 0.0
    contract_spec: Optional[ContractSpec] = None
    
    def update_price(self, bid: float, ask: float) -> None:
        """Update current price and recalculate unrealized PnL."""
        if self.side == PositionSide.LONG:
            self.current_price = bid
            price_diff = bid - self.entry_price
        else:
            self.current_price = ask
            price_diff = self.entry_price - ask
        
        if self.contract_spec:
            self.unrealized_pnl = price_diff * self.size * self.contract_spec.point_value * self.contract_spec.lot_size
        else:
            self.unrealized_pnl = price_diff * self.size * 100000  # Default
    
    def get_margin_used(self) -> float:
        """Calculate margin used by this position."""
        if self.contract_spec:
            return self.size * self.contract_spec.lot_size * self.entry_price * self.contract_spec.margin_rate
        return self.size * 100000 * self.entry_price * 0.01  # Default 1%
    
    def get_pips(self) -> float:
        """Get profit/loss in pips."""
        if self.contract_spec:
            pip_size = 10 ** (-self.contract_spec.digits)
            if self.side == PositionSide.LONG:
                return (self.current_price - self.entry_price) / pip_size
            else:
                return (self.entry_price - self.current_price) / pip_size
        return 0.0
    
    def is_stop_loss_hit(self, bid: float, ask: float) -> bool:
        """Check if stop loss is hit."""
        if self.stop_loss is None:
            return False
        if self.side == PositionSide.LONG:
            return bid <= self.stop_loss
        return ask >= self.stop_loss
    
    def is_take_profit_hit(self, bid: float, ask: float) -> bool:
        """Check if take profit is hit."""
        if self.take_profit is None:
            return False
        if self.side == PositionSide.LONG:
            return bid >= self.take_profit
        return ask <= self.take_profit
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "size": self.size,
            "entry_price": self.entry_price,
            "current_price": self.current_price,
            "unrealized_pnl": self.unrealized_pnl,
            "realized_pnl": self.realized_pnl,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "opened_at": self.opened_at.isoformat(),
            "closed_at": self.closed_at.isoformat() if self.closed_at else None,
            "commission": self.commission,
            "swap": self.swap,
        }


@dataclass
class Order:
    """Represents a trading order."""
    symbol: str
    side: OrderSide
    order_type: OrderType
    size: float  # In lots
    price: Optional[float] = None  # Limit/stop price
    stop_price: Optional[float] = None  # For stop-limit orders
    order_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    status: OrderStatus = OrderStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    filled_at: Optional[datetime] = None
    filled_price: Optional[float] = None
    filled_size: float = 0.0
    remaining_size: float = 0.0
    commission: float = 0.0
    position_id: Optional[str] = None  # Link to position if opened
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    expiry: Optional[datetime] = None  # For pending orders
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        self.remaining_size = self.size
    
    def fill(self, fill_price: float, fill_size: float, commission: float = 0.0) -> None:
        """Mark order as filled (fully or partially)."""
        self.filled_size += fill_size
        self.remaining_size = self.size - self.filled_size
        self.filled_price = fill_price
        self.commission += commission
        
        if self.remaining_size <= 1e-8:
            self.status = OrderStatus.FILLED
            self.filled_at = datetime.now()
        else:
            self.status = OrderStatus.PARTIAL
    
    def cancel(self) -> None:
        """Cancel the order."""
        self.status = OrderStatus.CANCELLED
        self.remaining_size = 0.0
    
    def reject(self, reason: str = "") -> None:
        """Reject the order."""
        self.status = OrderStatus.REJECTED
        self.metadata["reject_reason"] = reason
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "order_type": self.order_type.value,
            "size": self.size,
            "price": self.price,
            "stop_price": self.stop_price,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "filled_at": self.filled_at.isoformat() if self.filled_at else None,
            "filled_price": self.filled_price,
            "filled_size": self.filled_size,
            "remaining_size": self.remaining_size,
            "commission": self.commission,
            "position_id": self.position_id,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
        }


class Portfolio:
    """
    Portfolio management class handling positions, orders, and account metrics.
    """
    
    DEFAULT_CONTRACT_SPECS = {
        "XAUUSD": ContractSpec(
            symbol="XAUUSD",
            lot_size=100.0,  # Gold: 1 lot = 100 oz
            min_lot=0.01,
            max_lot=100.0,
            lot_step=0.01,
            margin_rate=0.01,  # 1% margin
            point_value=1.0,   # $1 per point per lot
            digits=2,
        ),
        "EURUSD": ContractSpec(
            symbol="EURUSD",
            lot_size=100000.0,
            min_lot=0.01,
            max_lot=100.0,
            lot_step=0.01,
            margin_rate=0.01,
            point_value=10.0,  # $10 per pip per lot
            digits=5,
        ),
        "GBPUSD": ContractSpec(
            symbol="GBPUSD",
            lot_size=100000.0,
            min_lot=0.01,
            max_lot=100.0,
            lot_step=0.01,
            margin_rate=0.01,
            point_value=10.0,
            digits=5,
        ),
        "USDJPY": ContractSpec(
            symbol="USDJPY",
            lot_size=100000.0,
            min_lot=0.01,
            max_lot=100.0,
            lot_step=0.01,
            margin_rate=0.01,
            point_value=1000.0,  # JPY pairs different
            digits=3,
        ),
    }
    
    def __init__(
        self,
        initial_balance: float = 10000.0,
        contract_specs: Optional[Dict[str, ContractSpec]] = None,
        commission_per_lot: float = 7.0,  # $7 per round trip per lot
        swap_enabled: bool = True,
    ):
        """
        Initialize portfolio.
        
        Args:
            initial_balance: Starting cash balance.
            contract_specs: Custom contract specifications.
            commission_per_lot: Commission per lot (round trip).
            swap_enabled: Whether to calculate swap fees.
        """
        self._balance = float(initial_balance)
        self._initial_balance = float(initial_balance)
        self._commission_per_lot = commission_per_lot
        self._swap_enabled = swap_enabled
        
        # Contract specifications
        self._contract_specs = self.DEFAULT_CONTRACT_SPECS.copy()
        if contract_specs:
            self._contract_specs.update(contract_specs)
        
        # Positions and orders
        self._positions: Dict[str, Position] = {}  # position_id -> Position
        self._symbol_positions: Dict[str, List[str]] = {}  # symbol -> list of position_ids
        self._pending_orders: List[Order] = []
        self._order_history: List[Order] = []
        self._closed_positions: List[Position] = []
        
        # Account metrics
        self._total_commission = 0.0
        self._total_swap = 0.0
        self._peak_equity = self._balance
        self._max_drawdown = 0.0
        self._daily_pnl = 0.0
        self._last_update = datetime.now()
        
        # Risk tracking
        self._consecutive_losses = 0
        self._consecutive_wins = 0
        self._daily_trades = 0
        self._daily_start_balance = self._balance
    
    @property
    def balance(self) -> float:
        """Current cash balance (closed PnL only)."""
        return self._balance
    
    @property
    def equity(self) -> float:
        """Total equity = balance + unrealized PnL."""
        unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        return self._balance + unrealized
    
    @property
    def used_margin(self) -> float:
        """Total margin used by open positions."""
        return sum(p.get_margin_used() for p in self._positions.values())
    
    @property
    def free_margin(self) -> float:
        """Free margin = equity - used_margin."""
        return self.equity - self.used_margin
    
    @property
    def margin_level(self) -> float:
        """Margin level = (equity / used_margin) * 100."""
        if self.used_margin == 0:
            return float('inf')
        return (self.equity / self.used_margin) * 100
    
    @property
    def unrealized_pnl(self) -> float:
        """Total unrealized PnL."""
        return sum(p.unrealized_pnl for p in self._positions.values())
    
    @property
    def realized_pnl(self) -> float:
        """Total realized PnL (from closed positions)."""
        return sum(p.realized_pnl for p in self._closed_positions)
    
    @property
    def total_pnl(self) -> float:
        """Total PnL (realized + unrealized)."""
        return self.realized_pnl + self.unrealized_pnl
    
    @property
    def drawdown(self) -> float:
        """Current drawdown from peak equity."""
        if self._peak_equity == 0:
            return 0.0
        return ((self._peak_equity - self.equity) / self._peak_equity) * 100
    
    @property
    def max_drawdown(self) -> float:
        """Maximum drawdown seen."""
        return self._max_drawdown
    
    @property
    def peak_equity(self) -> float:
        """Peak equity reached."""
        return self._peak_equity
    
    @property
    def daily_pnl(self) -> float:
        """Daily PnL."""
        return self._daily_pnl
    
    @property
    def positions(self) -> Dict[str, Position]:
        """Get all open positions as dictionary."""
        return self._positions.copy()
    
    @property
    def open_positions(self) -> List[Position]:
        """Get all open positions as list (for compatibility)."""
        return list(self._positions.values())
    
    @property
    def pending_orders(self) -> List[Order]:
        """Get pending orders."""
        return self._pending_orders.copy()
    
    @property
    def order_history(self) -> List[Order]:
        """Get all orders (filled, cancelled, rejected)."""
        return self._order_history.copy()
    
    @property
    def closed_positions(self) -> List[Position]:
        """Get closed positions history."""
        return self._closed_positions.copy()
    
    @property
    def open_position_count(self) -> int:
        """Number of open positions."""
        return len(self._positions)
    
    def get_positions_by_symbol(self, symbol: str) -> List[Position]:
        """Get all open positions for a symbol."""
        position_ids = self._symbol_positions.get(symbol, [])
        return [self._positions[pid] for pid in position_ids if pid in self._positions]
    
    def get_contract_spec(self, symbol: str) -> ContractSpec:
        """Get contract specification for a symbol."""
        return self._contract_specs.get(symbol, ContractSpec(symbol=symbol))
    
    def update_prices(self, bid: float, ask: float, symbol: str) -> None:
        """
        Mark positions to market with new prices.
        
        Args:
            bid: Current bid price.
            ask: Current ask price.
            symbol: Trading symbol.
        """
        for position in self.get_positions_by_symbol(symbol):
            position.update_price(bid, ask)
        
        # Update peak equity and drawdown
        current_equity = self.equity
        if current_equity > self._peak_equity:
            self._peak_equity = current_equity
        dd = self.drawdown
        if dd > self._max_drawdown:
            self._max_drawdown = dd
        
        self._last_update = datetime.now()
    
    def update_all_prices(self, prices: Dict[str, tuple]) -> None:
        """
        Update prices for multiple symbols.
        
        Args:
            prices: Dict of symbol -> (bid, ask)
        """
        for symbol, (bid, ask) in prices.items():
            self.update_prices(bid, ask, symbol)
    
    def get_margin_requirement(self, size: float, price: float, symbol: str) -> float:
        """
        Calculate margin requirement for a position size.
        
        Args:
            size: Position size in lots.
            price: Entry price.
            symbol: Trading symbol.
            
        Returns:
            Required margin in account currency.
        """
        spec = self.get_contract_spec(symbol)
        return size * spec.lot_size * price * spec.margin_rate
    
    def can_open_position(self, size: float, price: float, symbol: str) -> bool:
        """Check if there's enough free margin to open a position."""
        required = self.get_margin_requirement(size, price, symbol)
        return self.free_margin >= required
    
    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        size: float,
        entry_price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        commission: Optional[float] = None,
    ) -> Position:
        """
        Open a new position.
        
        Args:
            symbol: Trading symbol.
            side: LONG or SHORT.
            size: Position size in lots.
            entry_price: Entry price.
            stop_loss: Optional stop loss price.
            take_profit: Optional take profit price.
            commission: Optional commission (uses default if not provided).
            
        Returns:
            The created Position object.
            
        Raises:
            ValueError: If insufficient margin or invalid parameters.
        """
        # Validate
        if size <= 0:
            raise ValueError("Position size must be positive")
        
        spec = self.get_contract_spec(symbol)
        if size < spec.min_lot or size > spec.max_lot:
            raise ValueError(f"Size {size} outside limits [{spec.min_lot}, {spec.max_lot}]")
        
        # Check margin
        if not self.can_open_position(size, entry_price, symbol):
            raise ValueError("Insufficient free margin")
        
        # Calculate commission
        if commission is None:
            commission = size * self._commission_per_lot
        
        # Create position
        position = Position(
            symbol=symbol,
            side=side,
            size=size,
            entry_price=entry_price,
            current_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            contract_spec=spec,
            commission=commission,
        )
        
        # Deduct commission from balance
        self._balance -= commission
        self._total_commission += commission
        
        # Store position
        self._positions[position.position_id] = position
        if symbol not in self._symbol_positions:
            self._symbol_positions[symbol] = []
        self._symbol_positions[symbol].append(position.position_id)
        
        return position
    
    def close_position(
        self,
        position_id: str,
        exit_price: float,
        commission: Optional[float] = None,
    ) -> Position:
        """
        Close an open position.
        
        Args:
            position_id: ID of position to close.
            exit_price: Exit price.
            commission: Optional commission.
            
        Returns:
            The closed Position object.
            
        Raises:
            KeyError: If position not found.
        """
        if position_id not in self._positions:
            raise KeyError(f"Position {position_id} not found")
        
        position = self._positions[position_id]
        
        # Calculate realized PnL
        if position.side == PositionSide.LONG:
            price_diff = exit_price - position.entry_price
        else:
            price_diff = position.entry_price - exit_price
        
        if position.contract_spec:
            realized_pnl = price_diff * position.size * position.contract_spec.point_value * position.contract_spec.lot_size
        else:
            realized_pnl = price_diff * position.size * 100000
        
        # Calculate commission
        if commission is None:
            commission = position.size * self._commission_per_lot
        
        # Update balance
        net_pnl = realized_pnl - commission
        self._balance += net_pnl
        self._total_commission += commission
        
        # Update position
        position.current_price = exit_price
        position.realized_pnl = realized_pnl
        position.unrealized_pnl = 0.0
        position.commission += commission
        position.closed_at = datetime.now()
        
        # Move to closed positions
        del self._positions[position_id]
        self._symbol_positions[position.symbol].remove(position_id)
        if not self._symbol_positions[position.symbol]:
            del self._symbol_positions[position.symbol]
        
        self._closed_positions.append(position)
        
        # Update consecutive wins/losses
        if realized_pnl > 0:
            self._consecutive_wins += 1
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            self._consecutive_wins = 0
        
        return position
    
    def close_all_positions(self, prices: Dict[str, tuple]) -> List[Position]:
        """
        Close all open positions at current market prices.
        
        Args:
            prices: Dict of symbol -> (bid, ask)
            
        Returns:
            List of closed positions.
        """
        closed = []
        for position in list(self._positions.values()):
            bid, ask = prices.get(position.symbol, (position.current_price, position.current_price))
            exit_price = bid if position.side == PositionSide.LONG else ask
            closed.append(self.close_position(position.position_id, exit_price))
        return closed
    
    def modify_position(
        self,
        position_id: str,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> Position:
        """
        Modify position stop loss or take profit.
        
        Args:
            position_id: Position to modify.
            stop_loss: New stop loss (None to keep current).
            take_profit: New take profit (None to keep current).
            
        Returns:
            Modified Position object.
        """
        if position_id not in self._positions:
            raise KeyError(f"Position {position_id} not found")
        
        position = self._positions[position_id]
        
        if stop_loss is not None:
            position.stop_loss = stop_loss
        if take_profit is not None:
            position.take_profit = take_profit
        
        return position
    
    def add_pending_order(self, order: Order) -> Order:
        """Add a pending order to the queue."""
        self._pending_orders.append(order)
        return order
    
    def remove_pending_order(self, order_id: str) -> Optional[Order]:
        """Remove and return a pending order by ID."""
        for i, order in enumerate(self._pending_orders):
            if order.order_id == order_id:
                return self._pending_orders.pop(i)
        return None
    
    def fill_order(self, order_id: str, fill_price: float, fill_size: Optional[float] = None) -> Order:
        """
        Fill a pending order (simulate execution).
        
        Args:
            order_id: Order to fill.
            fill_price: Fill price.
            fill_size: Amount to fill (default: remaining size).
            
        Returns:
            The filled Order object.
        """
        order = self.remove_pending_order(order_id)
        if not order:
            raise KeyError(f"Order {order_id} not found in pending orders")
        
        if fill_size is None:
            fill_size = order.remaining_size
        
        commission = fill_size * self._commission_per_lot
        order.fill(fill_price, fill_size, commission)
        
        # If order opens a position, create it
        if order.status == OrderStatus.FILLED and order.position_id is None:
            side = PositionSide.LONG if order.side == OrderSide.BUY else PositionSide.SHORT
            position = self.open_position(
                symbol=order.symbol,
                side=side,
                size=order.filled_size,
                entry_price=order.filled_price,
                stop_loss=order.stop_loss,
                take_profit=order.take_profit,
                commission=order.commission,
            )
            order.position_id = position.position_id
        
        self._order_history.append(order)
        return order
    
    def cancel_order(self, order_id: str) -> Order:
        """Cancel a pending order."""
        order = self.remove_pending_order(order_id)
        if not order:
            raise KeyError(f"Order {order_id} not found")
        order.cancel()
        self._order_history.append(order)
        return order
    
    def apply_swap(self) -> float:
        """Apply overnight swap fees to all positions. Returns total swap charged."""
        if not self._swap_enabled:
            return 0.0
        
        total_swap = 0.0
        for position in self._positions.values():
            if position.contract_spec:
                if position.side == PositionSide.LONG:
                    swap = position.size * position.contract_spec.swap_long
                else:
                    swap = position.size * position.contract_spec.swap_short
                
                position.swap += swap
                total_swap += swap
        
        self._balance += total_swap
        self._total_swap += total_swap
        return total_swap
    
    def reset_daily_stats(self) -> None:
        """Reset daily statistics (call at start of new trading day)."""
        self._daily_pnl = 0.0
        self._daily_trades = 0
        self._daily_start_balance = self._balance
    
    def get_account_summary(self) -> Dict[str, Any]:
        """Get complete account summary."""
        return {
            "balance": round(self._balance, 2),
            "equity": round(self.equity, 2),
            "used_margin": round(self.used_margin, 2),
            "free_margin": round(self.free_margin, 2),
            "margin_level": round(self.margin_level, 2) if self.margin_level != float('inf') else "N/A",
            "unrealized_pnl": round(self.unrealized_pnl, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "total_pnl": round(self.total_pnl, 2),
            "drawdown_pct": round(self.drawdown, 2),
            "max_drawdown_pct": round(self._max_drawdown, 2),
            "open_positions": self.open_position_count,
            "pending_orders": len(self._pending_orders),
            "total_commission": round(self._total_commission, 2),
            "total_swap": round(self._total_swap, 2),
            "consecutive_losses": self._consecutive_losses,
            "consecutive_wins": self._consecutive_wins,
            "initial_balance": self._initial_balance,
            "return_pct": round(((self.equity - self._initial_balance) / self._initial_balance) * 100, 2),
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize portfolio to dictionary."""
        return {
            "balance": self._balance,
            "equity": self.equity,
            "positions": [p.to_dict() for p in self._positions.values()],
            "pending_orders": [o.to_dict() for o in self._pending_orders],
            "closed_positions": [p.to_dict() for p in self._closed_positions],
            "account_summary": self.get_account_summary(),
        }
