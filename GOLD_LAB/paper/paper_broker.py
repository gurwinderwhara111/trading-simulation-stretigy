"""
Paper trading broker - simulates live trading with virtual money.
Uses the same execution engine as backtest but with live data feed.
"""

from __future__ import annotations
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable
from collections import deque

from core.event_engine import EventEngine, Event, EventType
from core.portfolio import Portfolio, Position, PositionSide, Order, OrderSide, OrderType, OrderStatus
from execution.order_manager import OrderManager
from execution.fill_engine import FillEngine
from execution.spread_model import DynamicSpreadModel
from execution.slippage_model import VolumeSlippageModel
from execution.commission_model import PerLotCommissionModel
from risk.risk_manager import RiskManager
from risk.position_sizing import FixedRiskSizer
from strategies.base_strategy import BaseStrategy, Signal, SignalType


@dataclass
class PaperTrade:
    """Record of a paper trade."""
    trade_id: str
    symbol: str
    side: str
    entry_time: datetime
    exit_time: Optional[datetime]
    entry_price: float
    exit_price: Optional[float]
    size: float
    stop_loss: float
    take_profit: float
    gross_pnl: float = 0.0
    commission: float = 0.0
    net_pnl: float = 0.0
    exit_reason: str = ""
    is_open: bool = True


class PaperBroker:
    """
    Virtual broker for paper trading.
    
    Features:
    - Same execution logic as backtest (spread, slippage, commission)
    - Live price feed integration (MT5, WebSocket, REST)
    - Real-time P&L updates
    - Risk management enforcement
    - Trade logging and reporting
    - Pause/resume/stop controls
    """
    
    def __init__(
        self,
        portfolio: Portfolio,
        event_engine: EventEngine,
        risk_manager: RiskManager,
        position_sizer: FixedRiskSizer,
        config: Dict[str, Any],
    ):
        self.portfolio = portfolio
        self.event_engine = event_engine
        self.risk_manager = risk_manager
        self.position_sizer = position_sizer
        self.config = config
        
        # Execution models
        self.spread_model = DynamicSpreadModel(config.get("spread", {}))
        self.slippage_model = VolumeSlippageModel(config.get("slippage", {}))
        self.commission_model = PerLotCommissionModel(
            commission_per_lot=config.get("commission_per_lot", 7.0),
            per_side=True,
        )
        
        # Order manager
        self.order_manager = OrderManager(event_engine)
        
        # Fill engine
        self.fill_engine = FillEngine(
            order_manager=self.order_manager,
            portfolio=self.portfolio,
            spread_model=self.spread_model,
            slippage_model=self.slippage_model,
            commission_model=self.commission_model,
            event_engine=event_engine,
        )
        
        # Strategy
        self.strategy: Optional[BaseStrategy] = None
        
        # State
        self._is_running = False
        self._is_paused = False
        self._trades: List[PaperTrade] = []
        self._open_trade_state: Dict[str, Dict] = {}
        self._current_bid = 0.0
        self._current_ask = 0.0
        self._last_price_time: Optional[datetime] = None
        
        # Price feed
        self._price_feed_thread: Optional[threading.Thread] = None
        self._price_callback: Optional[Callable[[float, float], None]] = None
        
        # Callbacks
        self._on_trade_open: Optional[Callable[[PaperTrade], None]] = None
        self._on_trade_close: Optional[Callable[[PaperTrade], None]] = None
        self._on_error: Optional[Callable[[Exception], None]] = None
        
        # Register handlers
        self._register_handlers()
    
    def _register_handlers(self) -> None:
        """Register event handlers."""
        self.event_engine.register_handler(EventType.SIGNAL, self._on_signal)
        self.event_engine.register_handler(EventType.ORDER_FILLED, self._on_order_filled)
        self.event_engine.register_handler(EventType.POSITION_OPENED, self._on_position_opened)
        self.event_engine.register_handler(EventType.POSITION_CLOSED, self._on_position_closed)
        self.event_engine.register_handler(EventType.RISK_CHECK, self._on_risk_check)
    
    def set_strategy(self, strategy: BaseStrategy) -> None:
        """Set the trading strategy."""
        self.strategy = strategy
        self.strategy.start()
    
    def set_price_callback(self, callback: Callable[[float, float], None]) -> None:
        """Set callback for price updates: callback(bid, ask)."""
        self._price_callback = callback
    
    def set_trade_callbacks(
        self,
        on_open: Optional[Callable[[PaperTrade], None]] = None,
        on_close: Optional[Callable[[PaperTrade], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        """Set trade callbacks."""
        self._on_trade_open = on_open
        self._on_trade_close = on_close
        self._on_error = on_error
    
    def start(self) -> None:
        """Start paper trading."""
        if self._is_running:
            return
        
        self._is_running = True
        self._is_paused = False
        
        # Emit strategy start
        if self.strategy:
            event = Event(
                event_type=EventType.STRATEGY_START,
                data={"strategy_name": self.strategy.name},
                source="PaperBroker"
            )
            self.event_engine.emit(event)
        
        print(f"Paper broker started: {self.portfolio.equity:.2f} equity")
    
    def stop(self) -> None:
        """Stop paper trading and close all positions."""
        self._is_running = False
        self._is_paused = False
        
        # Close all positions
        if self._current_bid > 0 and self._current_ask > 0:
            prices = {self.config.get("symbol", "XAUUSD"): (self._current_bid, self._current_ask)}
            self.portfolio.close_all_positions(prices)
        
        if self.strategy:
            event = Event(
                event_type=EventType.STRATEGY_STOP,
                data={"strategy_name": self.strategy.name},
                source="PaperBroker"
            )
            self.event_engine.emit(event)
        
        print(f"Paper broker stopped: {len(self._trades)} trades completed")
    
    def pause(self) -> None:
        """Pause trading (keep positions open)."""
        self._is_paused = True
        print("Paper broker paused")
    
    def resume(self) -> None:
        """Resume trading."""
        self._is_paused = False
        print("Paper broker resumed")
    
    def on_price_update(self, bid: float, ask: float, timestamp: Optional[datetime] = None) -> None:
        """
        Process live price update.
        Call this from your price feed (MT5, WebSocket, etc.)
        """
        if not self._is_running or self._is_paused:
            return
        
        self._current_bid = bid
        self._current_ask = ask
        self._last_price_time = timestamp or datetime.now()
        
        # Update portfolio
        symbol = self.config.get("symbol", "XAUUSD")
        self.portfolio.update_prices(bid, ask, symbol)
        
        # Process fills
        mid = (bid + ask) / 2
        spread = ask - bid
        self.fill_engine.process_orders(bid, ask, mid, spread)
        
        # Process event queue
        self.event_engine.process_queue()
        
        # Callback for UI
        if self._price_callback:
            self._price_callback(bid, ask)
        
        # Check risk
        self._check_risk()
    
    def _check_risk(self) -> None:
        """Check risk limits."""
        violations = self.risk_manager.check_portfolio(self.portfolio)
        for violation in violations:
            if violation.severity == "CRITICAL":
                print(f"CRITICAL RISK: {violation.message}")
                self.stop()
                break
    
    def _on_signal(self, event: Event) -> None:
        """Handle strategy signal."""
        signal = event.data.get("signal")
        if not signal:
            return
        
        # Convert signal to order
        side = OrderSide.BUY if signal.signal_type in (SignalType.BUY, SignalType.CLOSE_SHORT) else OrderSide.SELL
        order_type = OrderType.MARKET if signal.entry_price is None else OrderType.LIMIT
        
        size = signal.size
        if size is None and signal.stop_loss and signal.entry_price:
            size = self.position_sizer.calculate_size(
                equity=self.portfolio.equity,
                risk_pct=self.config.get("risk_per_trade_pct", 0.5),
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                symbol=signal.symbol,
                portfolio=self.portfolio,
            )
        
        if size <= 0:
            return
        
        order = Order(
            symbol=signal.symbol,
            side=side,
            order_type=order_type,
            size=size,
            price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            metadata=signal.metadata,
        )
        
        # Risk check
        approved, reason, adjusted_size = self.risk_manager.check_new_order(
            order, self.portfolio, [], current_time=datetime.now()
        )
        
        if not approved:
            print(f"Order rejected: {reason}")
            return
        
        if adjusted_size != size:
            order.size = adjusted_size
        
        self.order_manager.submit_order(order)
    
    def _on_order_filled(self, event: Event) -> None:
        """Track paper trade on fill."""
        order = event.data.get("order")
        if not order or not order.position_id:
            return
        
        self._open_trade_state[order.position_id] = {
            "entry_time": order.filled_at or datetime.now(),
            "entry_price": order.filled_price,
            "side": "LONG" if order.side == OrderSide.BUY else "SHORT",
            "size": order.filled_size,
            "stop_loss": order.stop_loss,
            "take_profit": order.take_profit,
            "commission": order.commission,
            "trade_id": order.position_id,
        }
    
    def _on_position_opened(self, event: Event) -> None:
        """Notify trade opened."""
        position = event.data.get("position")
        if not position or position.position_id not in self._open_trade_state:
            return
        
        info = self._open_trade_state[position.position_id]
        trade = PaperTrade(
            trade_id=info["trade_id"],
            symbol=position.symbol,
            side=info["side"],
            entry_time=info["entry_time"],
            exit_time=None,
            entry_price=info["entry_price"],
            exit_price=None,
            size=info["size"],
            stop_loss=info["stop_loss"],
            take_profit=info["take_profit"],
            commission=info["commission"],
            is_open=True,
        )
        
        self._trades.append(trade)
        
        if self._on_trade_open:
            self._on_trade_open(trade)
    
    def _on_position_closed(self, event: Event) -> None:
        """Record completed paper trade."""
        position = event.data.get("position")
        if not position:
            return
        
        info = self._open_trade_state.pop(position.position_id, None)
        if not info:
            return
        
        # Find and update trade record
        trade = next((t for t in self._trades if t.trade_id == info["trade_id"]), None)
        if not trade:
            return
        
        entry_price = info["entry_price"]
        exit_price = position.current_price
        size = info["size"]
        side = info["side"]
        
        if position.contract_spec:
            pip_size = 10 ** (-position.contract_spec.digits)
            if side == "LONG":
                pnl_pips = (exit_price - entry_price) / pip_size
            else:
                pnl_pips = (entry_price - exit_price) / pip_size
        else:
            pnl_pips = 0
        
        gross_pnl = position.realized_pnl
        commission = info["commission"] + position.commission
        net_pnl = gross_pnl - commission
        
        # Determine exit reason
        exit_reason = "UNKNOWN"
        if position.stop_loss and (
            (side == "LONG" and exit_price <= position.stop_loss) or
            (side == "SHORT" and exit_price >= position.stop_loss)
        ):
            exit_reason = "SL"
        elif position.take_profit and (
            (side == "LONG" and exit_price >= position.take_profit) or
            (side == "SHORT" and exit_price <= position.take_profit)
        ):
            exit_reason = "TP"
        elif "exit_reason" in info:
            exit_reason = info["exit_reason"]
        
        trade.exit_time = datetime.now()
        trade.exit_price = exit_price
        trade.gross_pnl = gross_pnl
        trade.commission = commission
        trade.net_pnl = net_pnl
        trade.exit_reason = exit_reason
        trade.is_open = False
        
        # Update strategy
        if hasattr(self.strategy, 'record_trade_result'):
            self.strategy.record_trade_result(net_pnl)
        
        # Update risk manager
        self.risk_manager.on_trade_closed({
            "pnl": net_pnl,
            "side": side,
            "symbol": position.symbol,
        }, self.portfolio, update_counters=False)
        
        if self._on_trade_close:
            self._on_trade_close(trade)
    
    def _on_risk_check(self, event: Event) -> None:
        """Handle risk check events."""
        data = event.data
        if data.get("reset_daily"):
            self.risk_manager.reset_daily(self.portfolio)
    
    def get_account_summary(self) -> Dict[str, Any]:
        """Get current account summary."""
        summary = self.portfolio.get_account_summary()
        summary.update({
            "open_trades": len([t for t in self._trades if t.is_open]),
            "total_trades": len(self._trades),
            "current_bid": self._current_bid,
            "current_ask": self._current_ask,
            "spread": self._current_ask - self._current_bid,
            "is_running": self._is_running,
            "is_paused": self._is_paused,
        })
        return summary
    
    def get_open_trades(self) -> List[PaperTrade]:
        """Get currently open trades."""
        return [t for t in self._trades if t.is_open]
    
    def get_closed_trades(self) -> List[PaperTrade]:
        """Get closed trades."""
        return [t for t in self._trades if not t.is_open]
    
    def get_trade_history(self) -> List[PaperTrade]:
        """Get all trades."""
        return self._trades.copy()
    
    def manual_close(self, trade_id: str) -> bool:
        """Manually close a trade by ID."""
        trade = next((t for t in self._trades if t.trade_id == trade_id and t.is_open), None)
        if not trade:
            return False
        
        position = self.portfolio.positions.get(trade_id)
        if not position:
            return False
        
        # Mark for manual close
        if trade_id in self._open_trade_state:
            self._open_trade_state[trade_id]["exit_reason"] = "MANUAL"
        
        # Close at current market
        bid, ask = self._current_bid, self._current_ask
        if trade.side == "LONG":
            exit_price = bid
        else:
            exit_price = ask
        
        self.portfolio.close_position(trade_id, exit_price)
        return True
    
    def modify_position_sl_tp(self, trade_id: str, stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> bool:
        """Modify stop loss or take profit for open position."""
        position = self.portfolio.positions.get(trade_id)
        if not position:
            return False
        
        self.portfolio.modify_position(trade_id, stop_loss, take_profit)
        
        if trade_id in self._open_trade_state:
            if stop_loss is not None:
                self._open_trade_state[trade_id]["stop_loss"] = stop_loss
            if take_profit is not None:
                self._open_trade_state[trade_id]["take_profit"] = take_profit
        
        return True


def create_paper_broker(
    portfolio: Portfolio,
    event_engine: EventEngine,
    risk_manager: RiskManager,
    position_sizer: FixedRiskSizer,
    config: Dict[str, Any],
) -> PaperBroker:
    """Factory function to create PaperBroker."""
    return PaperBroker(portfolio, event_engine, risk_manager, position_sizer, config)