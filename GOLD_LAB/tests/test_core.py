"""
Tests for core trading infrastructure: event engine, portfolio, base strategy.
"""

import unittest
import threading
import time
from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import Mock, MagicMock, patch

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.event_engine import EventEngine, Event, EventType
from core.portfolio import (
    Portfolio, Position, Order, ContractSpec,
    PositionSide, OrderSide, OrderType, OrderStatus
)
from strategies.base_strategy import (
    BaseStrategy, Signal, SignalType, SignalStrength,
    Candle, Zone, TrendFollowingMixin, MeanReversionMixin, BreakoutMixin
)
from strategies.strategy_registry import StrategyRegistry, register_strategy


class TestEventEngine(unittest.TestCase):
    """Tests for EventEngine class."""
    
    def setUp(self):
        self.engine = EventEngine(live_mode=False)
    
    def test_register_and_emit_sync(self):
        """Test synchronous event handling."""
        received = []
        
        def handler(event):
            received.append(event)
        
        self.engine.register_handler(EventType.MARKET_DATA, handler)
        
        event = Event(event_type=EventType.MARKET_DATA, data={"price": 100.0})
        self.engine.emit(event)
        
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].event_type, EventType.MARKET_DATA)
        self.assertEqual(received[0].data["price"], 100.0)
    
    def test_multiple_handlers(self):
        """Test multiple handlers for same event type."""
        received = []
        
        def handler1(event):
            received.append(("h1", event))
        
        def handler2(event):
            received.append(("h2", event))
        
        self.engine.register_handler(EventType.SIGNAL, handler1)
        self.engine.register_handler(EventType.SIGNAL, handler2)
        
        event = Event(event_type=EventType.SIGNAL, data={"signal": "buy"})
        self.engine.emit(event)
        
        self.assertEqual(len(received), 2)
    
    def test_unregister_handler(self):
        """Test unregistering a handler."""
        received = []
        
        def handler(event):
            received.append(event)
        
        self.engine.register_handler(EventType.ORDER_SUBMITTED, handler)
        self.engine.unregister_handler(EventType.ORDER_SUBMITTED, handler)
        
        event = Event(event_type=EventType.ORDER_SUBMITTED)
        self.engine.emit(event)
        
        self.assertEqual(len(received), 0)
    
    def test_event_history(self):
        """Test event history tracking."""
        for i in range(5):
            self.engine.emit(Event(event_type=EventType.MARKET_DATA, data={"i": i}))
        
        history = self.engine.get_history(EventType.MARKET_DATA, limit=3)
        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1].data["i"], 4)
    
    def test_live_mode_threading(self):
        """Test live mode with worker thread."""
        live_engine = EventEngine(live_mode=True)
        received = []
        event_received = threading.Event()
        
        def handler(event):
            received.append(event)
            event_received.set()
        
        live_engine.register_handler(EventType.MARKET_DATA, handler)
        live_engine.start()
        
        event = Event(event_type=EventType.MARKET_DATA, data={"test": "live"})
        live_engine.emit(event)
        
        # Wait for processing
        event_received.wait(timeout=1.0)
        
        live_engine.stop()
        
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].data["test"], "live")
    
    def test_context_manager(self):
        """Test using engine as context manager."""
        received = []
        
        def handler(event):
            received.append(event)
        
        with EventEngine(live_mode=True) as engine:
            engine.register_handler(EventType.MARKET_DATA, handler)
            engine.emit(Event(event_type=EventType.MARKET_DATA, data={"ctx": True}))
            time.sleep(0.1)
        
        self.assertEqual(len(received), 1)


class TestPortfolio(unittest.TestCase):
    """Tests for Portfolio class."""
    
    def setUp(self):
        self.portfolio = Portfolio(initial_balance=10000.0)
    
    def test_initial_state(self):
        """Test initial portfolio state."""
        self.assertEqual(self.portfolio.balance, 10000.0)
        self.assertEqual(self.portfolio.equity, 10000.0)
        self.assertEqual(self.portfolio.used_margin, 0.0)
        self.assertEqual(self.portfolio.free_margin, 10000.0)
        self.assertEqual(self.portfolio.open_position_count, 0)
    
    def test_open_long_position(self):
        """Test opening a long position."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
            stop_loss=1990.0,
            take_profit=2020.0,
        )
        
        self.assertEqual(position.symbol, "XAUUSD")
        self.assertEqual(position.side, PositionSide.LONG)
        self.assertEqual(position.size, 1.0)
        self.assertEqual(position.entry_price, 2000.0)
        self.assertEqual(self.portfolio.open_position_count, 1)
        # Balance reduced by commission
        self.assertLess(self.portfolio.balance, 10000.0)
    
    def test_open_short_position(self):
        """Test opening a short position."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.SHORT,
            size=0.5,
            entry_price=2000.0,
        )
        
        self.assertEqual(position.side, PositionSide.SHORT)
        self.assertEqual(position.size, 0.5)
    
    def test_update_prices_long(self):
        """Test price update for long position."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
        )
        
        # Price moves up - profit
        self.portfolio.update_prices(bid=2010.0, ask=2010.5, symbol="XAUUSD")
        
        self.assertGreater(position.unrealized_pnl, 0)
        self.assertEqual(position.current_price, 2010.0)
    
    def test_update_prices_short(self):
        """Test price update for short position."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.SHORT,
            size=1.0,
            entry_price=2000.0,
        )
        
        # Price moves down - profit
        self.portfolio.update_prices(bid=1990.0, ask=1990.5, symbol="XAUUSD")
        
        self.assertGreater(position.unrealized_pnl, 0)
        self.assertEqual(position.current_price, 1990.5)
    
    def test_close_position_profit(self):
        """Test closing a position with profit."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
        )
        
        # Update to profit
        self.portfolio.update_prices(bid=2020.0, ask=2020.5, symbol="XAUUSD")
        
        closed = self.portfolio.close_position(position.position_id, 2020.0)
        
        self.assertGreater(closed.realized_pnl, 0)
        self.assertEqual(self.portfolio.open_position_count, 0)
        self.assertEqual(len(self.portfolio.closed_positions), 1)
    
    def test_close_position_loss(self):
        """Test closing a position with loss."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
        )
        
        closed = self.portfolio.close_position(position.position_id, 1990.0)
        
        self.assertLess(closed.realized_pnl, 0)
    
    def test_margin_calculation(self):
        """Test margin requirement calculation."""
        margin = self.portfolio.get_margin_requirement(size=1.0, price=2000.0, symbol="XAUUSD")
        
        # XAUUSD: 1 lot = 100 oz, margin_rate = 1%
        # Margin = 1 * 100 * 2000 * 0.01 = 2000
        self.assertEqual(margin, 2000.0)
    
    def test_insufficient_margin(self):
        """Test opening position with insufficient margin."""
        # Open position using most of margin
        self.portfolio.open_position("XAUUSD", PositionSide.LONG, 4.0, 2000.0)
        
        # Try to open another - should fail
        with self.assertRaises(ValueError):
            self.portfolio.open_position("XAUUSD", PositionSide.LONG, 4.0, 2000.0)
    
    def test_pending_orders(self):
        """Test pending order management."""
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            size=1.0,
            price=1990.0,
        )
        
        self.portfolio.add_pending_order(order)
        self.assertEqual(len(self.portfolio.pending_orders), 1)
        
        # Fill order
        filled = self.portfolio.fill_order(order.order_id, 1990.0)
        
        self.assertEqual(filled.status, OrderStatus.FILLED)
        self.assertEqual(len(self.portfolio.pending_orders), 0)
        self.assertEqual(self.portfolio.open_position_count, 1)
    
    def test_cancel_order(self):
        """Test cancelling a pending order."""
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            size=1.0,
            price=1990.0,
        )
        
        self.portfolio.add_pending_order(order)
        cancelled = self.portfolio.cancel_order(order.order_id)
        
        self.assertEqual(cancelled.status, OrderStatus.CANCELLED)
        self.assertEqual(len(self.portfolio.pending_orders), 0)
    
    def test_modify_position(self):
        """Test modifying stop loss and take profit."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
            stop_loss=1990.0,
            take_profit=2020.0,
        )
        
        modified = self.portfolio.modify_position(
            position.position_id,
            stop_loss=1985.0,
            take_profit=2030.0,
        )
        
        self.assertEqual(modified.stop_loss, 1985.0)
        self.assertEqual(modified.take_profit, 2030.0)
    
    def test_stop_loss_hit(self):
        """Test stop loss detection."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
            stop_loss=1990.0,
        )
        
        self.assertFalse(position.is_stop_loss_hit(1995.0, 1995.5))
        self.assertTrue(position.is_stop_loss_hit(1989.0, 1989.5))
    
    def test_take_profit_hit(self):
        """Test take profit detection."""
        position = self.portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
            take_profit=2020.0,
        )
        
        self.assertFalse(position.is_take_profit_hit(2015.0, 2015.5))
        self.assertTrue(position.is_take_profit_hit(2021.0, 2021.5))
    
    def test_equity_calculation(self):
        """Test equity calculation with multiple positions."""
        self.portfolio.open_position("XAUUSD", PositionSide.LONG, 1.0, 2000.0)
        self.portfolio.open_position("XAUUSD", PositionSide.SHORT, 0.5, 2000.0)
        
        self.portfolio.update_prices(bid=2010.0, ask=2010.5, symbol="XAUUSD")
        
        # Equity = balance + unrealized PnL
        self.assertEqual(self.portfolio.equity, self.portfolio.balance + self.portfolio.unrealized_pnl)
    
    def test_drawdown_tracking(self):
        """Test drawdown tracking."""
        self.portfolio.open_position("XAUUSD", PositionSide.LONG, 1.0, 2000.0)
        
        # Profit
        self.portfolio.update_prices(bid=2050.0, ask=2050.5, symbol="XAUUSD")
        peak_equity = self.portfolio.equity
        
        # Loss
        self.portfolio.update_prices(bid=1980.0, ask=1980.5, symbol="XAUUSD")
        
        self.assertGreater(self.portfolio.drawdown, 0)
        self.assertGreaterEqual(self.portfolio.max_drawdown, self.portfolio.drawdown)
    
    def test_account_summary(self):
        """Test account summary generation."""
        self.portfolio.open_position("XAUUSD", PositionSide.LONG, 1.0, 2000.0)
        summary = self.portfolio.get_account_summary()
        
        self.assertIn("balance", summary)
        self.assertIn("equity", summary)
        self.assertIn("used_margin", summary)
        self.assertIn("free_margin", summary)
        self.assertIn("margin_level", summary)
        self.assertIn("unrealized_pnl", summary)
        self.assertIn("drawdown_pct", summary)
    
    def test_apply_swap(self):
        """Test swap application."""
        portfolio = Portfolio(initial_balance=10000.0, swap_enabled=True)
        portfolio._contract_specs["XAUUSD"] = ContractSpec(
            symbol="XAUUSD", lot_size=100, margin_rate=0.01,
            swap_long=-1.0, swap_short=0.5
        )
        
        portfolio.open_position("XAUUSD", PositionSide.LONG, 1.0, 2000.0)
        # Get balance after position opened (commission deducted)
        balance_before = portfolio.balance
        
        swap = portfolio.apply_swap()
        
        self.assertLess(swap, 0)  # Negative swap for long
        self.assertLess(portfolio.balance, balance_before)
    
    def test_position_sizing(self):
        """Test risk-based position sizing."""
        spec = self.portfolio.get_contract_spec("XAUUSD")
        self.assertEqual(spec.symbol, "XAUUSD")
        self.assertEqual(spec.lot_size, 100.0)
        self.assertEqual(spec.digits, 2)


class TestPosition(unittest.TestCase):
    """Tests for Position dataclass."""
    
    def test_position_pnl_calculation_long(self):
        """Test PnL calculation for long position."""
        spec = ContractSpec(symbol="XAUUSD", lot_size=100, point_value=1.0, digits=2, margin_rate=0.01)
        position = Position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
            current_price=2000.0,  # Will be updated
            contract_spec=spec,
        )
        
        # Update price to calculate PnL
        position.update_price(bid=2010.0, ask=2010.5)
        
        # PnL = (2010 - 2000) * 1 * 1 * 100 = 1000
        self.assertEqual(position.unrealized_pnl, 1000.0)
    
    def test_position_pnl_calculation_short(self):
        """Test PnL calculation for short position."""
        spec = ContractSpec(symbol="XAUUSD", lot_size=100, point_value=1.0, digits=2, margin_rate=0.01)
        position = Position(
            symbol="XAUUSD",
            side=PositionSide.SHORT,
            size=1.0,
            entry_price=2000.0,
            current_price=2000.0,  # Will be updated
            contract_spec=spec,
        )
        
        # Update price to calculate PnL
        position.update_price(bid=1990.0, ask=1990.5)
        
        # PnL = (2000 - 1990.5) * 1 * 1 * 100 = 950 (using ask for short)
        # Actually the code uses ask for short: entry_price - ask
        self.assertEqual(position.unrealized_pnl, 950.0)
    
    def test_margin_used(self):
        """Test margin used calculation."""
        spec = ContractSpec(symbol="XAUUSD", lot_size=100, point_value=1.0, digits=2, margin_rate=0.01)
        position = Position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
            current_price=2000.0,
            contract_spec=spec,
        )
        
        margin = position.get_margin_used()
        self.assertEqual(margin, 2000.0)  # 1 * 100 * 2000 * 0.01


class TestOrder(unittest.TestCase):
    """Tests for Order dataclass."""
    
    def test_order_fill_full(self):
        """Test full order fill."""
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0,
        )
        
        order.fill(2000.0, 1.0, 7.0)
        
        self.assertEqual(order.status, OrderStatus.FILLED)
        self.assertEqual(order.filled_size, 1.0)
        self.assertEqual(order.remaining_size, 0.0)
        self.assertEqual(order.commission, 7.0)
    
    def test_order_fill_partial(self):
        """Test partial order fill."""
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            size=2.0,
            price=1990.0,
        )
        
        order.fill(1990.0, 1.0, 3.5)
        
        self.assertEqual(order.status, OrderStatus.PARTIAL)
        self.assertEqual(order.filled_size, 1.0)
        self.assertEqual(order.remaining_size, 1.0)
    
    def test_order_cancel(self):
        """Test order cancellation."""
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            size=1.0,
            price=1990.0,
        )
        
        order.cancel()
        
        self.assertEqual(order.status, OrderStatus.CANCELLED)
        self.assertEqual(order.remaining_size, 0.0)


class TestCandle(unittest.TestCase):
    """Tests for Candle dataclass."""
    
    def test_bullish_candle(self):
        """Test bullish candle properties."""
        candle = Candle(
            timestamp=datetime.now(),
            open=100.0,
            high=105.0,
            low=99.0,
            close=103.0,
            volume=1000,
        )
        
        self.assertTrue(candle.is_bullish)
        self.assertFalse(candle.is_bearish)
        self.assertEqual(candle.body_size, 3.0)
        self.assertEqual(candle.range_size, 6.0)
        self.assertEqual(candle.upper_wick, 2.0)
        self.assertEqual(candle.lower_wick, 1.0)
    
    def test_bearish_candle(self):
        """Test bearish candle properties."""
        candle = Candle(
            timestamp=datetime.now(),
            open=103.0,
            high=105.0,
            low=99.0,
            close=100.0,
            volume=1000,
        )
        
        self.assertFalse(candle.is_bullish)
        self.assertTrue(candle.is_bearish)


class TestZone(unittest.TestCase):
    """Tests for Zone dataclass."""
    
    def test_zone_contains_price(self):
        """Test zone price containment."""
        zone = Zone(
            zone_type="support",
            symbol="XAUUSD",
            timeframe="H1",
            top_price=2000.0,
            bottom_price=1990.0,
        )
        
        self.assertTrue(zone.contains_price(1995.0))
        self.assertTrue(zone.contains_price(2000.0))
        self.assertTrue(zone.contains_price(1990.0))
        self.assertFalse(zone.contains_price(1989.0))
        self.assertFalse(zone.contains_price(2001.0))
    
    def test_zone_distance(self):
        """Test distance to zone."""
        zone = Zone(
            zone_type="resistance",
            symbol="XAUUSD",
            timeframe="H1",
            top_price=2010.0,
            bottom_price=2000.0,
        )
        
        self.assertEqual(zone.distance_to_zone(1995.0), 5.0)
        self.assertEqual(zone.distance_to_zone(2015.0), 5.0)
        self.assertEqual(zone.distance_to_zone(2005.0), 0.0)
    
    def test_zone_test_tracking(self):
        """Test zone test tracking."""
        zone = Zone(zone_type="support", symbol="XAUUSD", timeframe="H1", top_price=2000, bottom_price=1990)
        
        self.assertTrue(zone.is_fresh)
        self.assertEqual(zone.tested_count, 0)
        
        zone.mark_tested()
        
        self.assertFalse(zone.is_fresh)
        self.assertEqual(zone.tested_count, 1)
        self.assertIsNotNone(zone.last_tested)


class TestSignal(unittest.TestCase):
    """Tests for Signal dataclass."""
    
    def test_signal_to_order(self):
        """Test signal to order conversion."""
        portfolio = Portfolio(initial_balance=10000.0)
        
        signal = Signal(
            strategy_name="test",
            symbol="XAUUSD",
            signal_type=SignalType.BUY,
            strength=SignalStrength.STRONG,
            entry_price=2000.0,
            stop_loss=1990.0,
            take_profit=2020.0,
            size=1.0,
            reason="Zone breakout",
        )
        
        order = signal.to_order(portfolio)
        
        self.assertEqual(order.symbol, "XAUUSD")
        self.assertEqual(order.side, OrderSide.BUY)
        self.assertEqual(order.size, 1.0)
        self.assertEqual(order.price, 2000.0)
        self.assertEqual(order.stop_loss, 1990.0)
        self.assertEqual(order.take_profit, 2020.0)


class TestStrategyRegistry(unittest.TestCase):
    """Tests for StrategyRegistry."""
    
    def setUp(self):
        StrategyRegistry.clear()
    
    def test_register_strategy(self):
        """Test strategy registration."""
        @register_strategy("test_strategy")
        class TestStrategy(BaseStrategy):
            def on_candle(self, candle, zones):
                return []
            def on_zone_update(self, zone, event):
                pass
        
        self.assertIn("test_strategy", StrategyRegistry.list_strategies())
    
    def test_get_strategy(self):
        """Test strategy instantiation."""
        @register_strategy("test_strategy2")
        class TestStrategy2(BaseStrategy):
            def on_candle(self, candle, zones):
                return []
            def on_zone_update(self, zone, event):
                pass
        
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        
        strategy = StrategyRegistry.get_strategy("test_strategy2", {}, engine, portfolio)
        
        self.assertIsInstance(strategy, TestStrategy2)
        self.assertEqual(strategy.name, "test_strategy2")
    
    def test_load_config(self):
        """Test loading config from YAML."""
        import tempfile
        import yaml
        
        config_data = {
            "strategies": {
                "test_strat": {
                    "enabled": True,
                    "symbols": ["XAUUSD"],
                    "param1": 10,
                }
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name
        
        try:
            configs = StrategyRegistry.load_config(config_path)
            self.assertIn("test_strat", configs)
            self.assertEqual(configs["test_strat"]["param1"], 10)
        finally:
            os.unlink(config_path)


class TestStrategyMixins(unittest.TestCase):
    """Tests for strategy mixins."""
    
    def test_trend_following_mixin(self):
        """Test trend following mixin."""
        class TestStrategy(BaseStrategy, TrendFollowingMixin):
            def on_candle(self, candle, zones):
                return []
            def on_zone_update(self, zone, event):
                pass
        
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        strategy = TestStrategy({}, engine, portfolio)
        
        # Create candles with uptrend
        candles = []
        base = 100.0
        for i in range(60):
            candles.append(Candle(
                timestamp=datetime.now() - timedelta(minutes=60-i),
                open=base + i * 0.1,
                high=base + i * 0.1 + 0.5,
                low=base + i * 0.1 - 0.5,
                close=base + i * 0.1 + 0.2,
            ))
        
        trend = strategy.get_trend(candles, period=50)
        self.assertEqual(trend, "BULLISH")
    
    def test_mean_reversion_mixin(self):
        """Test mean reversion mixin."""
        class TestStrategy(BaseStrategy, MeanReversionMixin):
            def on_candle(self, candle, zones):
                return []
            def on_zone_update(self, zone, event):
                pass
        
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        strategy = TestStrategy({}, engine, portfolio)
        
        # Create ranging candles
        candles = []
        for i in range(30):
            candles.append(Candle(
                timestamp=datetime.now() - timedelta(minutes=30-i),
                open=100.0 + (i % 2) * 0.5,
                high=100.5 + (i % 2) * 0.5,
                low=99.5 + (i % 2) * 0.5,
                close=100.0 + (i % 2) * 0.5,
            ))
        
        bands = strategy.get_bollinger_bands(candles, period=20)
        self.assertGreater(bands["upper"], bands["middle"])
        self.assertLess(bands["lower"], bands["middle"])
        
        rsi = strategy.get_rsi(candles, period=14)
        self.assertGreaterEqual(rsi, 0)
        self.assertLessEqual(rsi, 100)
    
    def test_breakout_mixin(self):
        """Test breakout mixin."""
        class TestStrategy(BaseStrategy, BreakoutMixin):
            def on_candle(self, candle, zones):
                return []
            def on_zone_update(self, zone, event):
                pass
        
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        strategy = TestStrategy({}, engine, portfolio)
        
        # Create 20 candles for channel, then breakout candle
        candles = []
        for i in range(20):
            candles.append(Candle(
                timestamp=datetime.now() - timedelta(minutes=20-i),
                open=100.0,
                high=105.0,
                low=95.0,
                close=100.0,
            ))
        
        channel = strategy.get_donchian_channel(candles, period=20)
        self.assertEqual(channel["upper"], 105.0)
        self.assertEqual(channel["lower"], 95.0)
        
        # Breakout candle
        breakout_candle = Candle(
            timestamp=datetime.now(),
            open=100.0,
            high=106.0,
            low=95.0,
            close=106.0,  # Breaks upper
        )
        
        breakout = strategy.is_breakout(breakout_candle, channel["upper"], channel["lower"])
        self.assertEqual(breakout, "LONG")


class TestBaseStrategy(unittest.TestCase):
    """Tests for BaseStrategy abstract class."""
    
    def test_abstract_methods_required(self):
        """Test that abstract methods must be implemented."""
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        
        # This should fail - missing abstract methods
        class IncompleteStrategy(BaseStrategy):
            pass
        
        with self.assertRaises(TypeError):
            IncompleteStrategy({}, engine, portfolio)
    
    def test_concrete_strategy_works(self):
        """Test a complete strategy implementation."""
        class CompleteStrategy(BaseStrategy):
            def on_candle(self, candle, zones):
                return []
            def on_zone_update(self, zone, event):
                pass
        
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        strategy = CompleteStrategy({"name": "test"}, engine, portfolio)
        
        self.assertEqual(strategy.name, "test")
        self.assertFalse(strategy.is_running())
        
        strategy.start()
        self.assertTrue(strategy.is_running())
        
        strategy.stop()
        self.assertFalse(strategy.is_running())
    
    def test_candle_buffer(self):
        """Test candle buffer management."""
        class CompleteStrategy(BaseStrategy):
            def on_candle(self, candle, zones):
                return []
            def on_zone_update(self, zone, event):
                pass
        
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        strategy = CompleteStrategy({"max_candles": 3}, engine, portfolio)
        strategy.start()
        
        # Emit 5 candles
        for i in range(5):
            candle = Candle(
                timestamp=datetime.now(),
                open=100+i, high=101+i, low=99+i, close=100.5+i,
                symbol="XAUUSD", timeframe="M15"
            )
            event = Event(event_type=EventType.CANDLE_CLOSED, data={"candle": candle})
            engine.emit(event)
        
        # Buffer should only keep last 3
        candles = strategy.get_candles("XAUUSD")
        self.assertEqual(len(candles), 3)
        self.assertEqual(candles[0].close, 102.5)  # 3rd candle
        self.assertEqual(candles[-1].close, 104.5)  # 5th candle
    
    def test_signal_cooldown(self):
        """Test signal cooldown prevents duplicate signals."""
        class CompleteStrategy(BaseStrategy):
            def on_candle(self, candle, zones):
                signal = Signal(
                    strategy_name=self.name,
                    symbol=candle.symbol,
                    signal_type=SignalType.BUY,
                    entry_price=candle.close,
                )
                return [signal]
            def on_zone_update(self, zone, event):
                pass
        
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        strategy = CompleteStrategy(
            {"name": "test", "signal_cooldown_seconds": 60},
            engine, portfolio
        )
        strategy.start()
        
        signals_received = []
        def signal_handler(event):
            signals_received.append(event.data["signal"])
        engine.register_handler(EventType.SIGNAL, signal_handler)
        
        # Emit same candle multiple times
        candle = Candle(
            timestamp=datetime.now(),
            open=100, high=101, low=99, close=100.5,
            symbol="XAUUSD", timeframe="M15"
        )
        
        for _ in range(5):
            event = Event(event_type=EventType.CANDLE_CLOSED, data={"candle": candle})
            engine.emit(event)
        
        # Should only get 1 signal due to cooldown
        self.assertEqual(len(signals_received), 1)
    
    def test_calculate_position_size(self):
        """Test risk-based position sizing."""
        class CompleteStrategy(BaseStrategy):
            def on_candle(self, candle, zones):
                return []
            def on_zone_update(self, zone, event):
                pass
        
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        strategy = CompleteStrategy({}, engine, portfolio)
        
        # Risk 1% of 10000 = 100
        # SL distance = 10 points
        # Point value = 100 (XAUUSD: 1 lot = 100 oz, $1 per point)
        # Size = 100 / (10 * 100) = 0.1 lots
        size = strategy.calculate_position_size(
            entry_price=2000.0,
            stop_loss=1990.0,
            risk_pct=1.0,
            symbol="XAUUSD"
        )
        
        self.assertEqual(size, 0.1)


class TestIntegration(unittest.TestCase):
    """Integration tests for core components working together."""
    
    def test_full_trade_lifecycle(self):
        """Test complete trade: open -> update -> close."""
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        
        # Open position
        position = portfolio.open_position(
            symbol="XAUUSD",
            side=PositionSide.LONG,
            size=1.0,
            entry_price=2000.0,
            stop_loss=1990.0,
            take_profit=2020.0,
        )
        
        # Verify position opened event would work
        event = Event(
            event_type=EventType.POSITION_OPENED,
            data={"position": position},
            source="test"
        )
        engine.emit(event)
        
        # Price moves favorably
        portfolio.update_prices(bid=2015.0, ask=2015.5, symbol="XAUUSD")
        
        self.assertGreater(position.unrealized_pnl, 0)
        
        # Close at profit
        closed = portfolio.close_position(position.position_id, 2015.0)
        
        self.assertGreater(closed.realized_pnl, 0)
        self.assertEqual(portfolio.open_position_count, 0)
        
        # Verify equity increased
        self.assertGreater(portfolio.equity, 10000.0)
    
    def test_strategy_generates_signal_through_event_engine(self):
        """Test strategy -> event engine -> portfolio flow."""
        engine = EventEngine(live_mode=False)
        portfolio = Portfolio(initial_balance=10000.0)
        
        class SignalStrategy(BaseStrategy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.signal_generated = False
            
            def on_candle(self, candle, zones):
                if not self.signal_generated:
                    self.signal_generated = True
                    return [Signal(
                        strategy_name=self.name,
                        symbol=candle.symbol,
                        signal_type=SignalType.BUY,
                        entry_price=candle.close,
                        stop_loss=candle.close - 10,
                        take_profit=candle.close + 20,
                        size=0.1,
                    )]
                return []
            
            def on_zone_update(self, zone, event):
                pass
        
        strategy = SignalStrategy({"name": "signal_test"}, engine, portfolio)
        strategy.start()
        
        # Track signals
        signals = []
        def signal_handler(event):
            signals.append(event.data["signal"])
        engine.register_handler(EventType.SIGNAL, signal_handler)
        
        # Emit candle
        candle = Candle(
            timestamp=datetime.now(),
            open=2000, high=2010, low=1995, close=2005,
            symbol="XAUUSD", timeframe="M15"
        )
        engine.emit(Event(event_type=EventType.CANDLE_CLOSED, data={"candle": candle}))
        
        self.assertEqual(len(signals), 1)
        signal = signals[0]
        self.assertEqual(signal.signal_type, SignalType.BUY)
        self.assertEqual(signal.symbol, "XAUUSD")
        
        # Convert signal to order and fill
        order = signal.to_order(portfolio)
        portfolio.add_pending_order(order)
        portfolio.fill_order(order.order_id, signal.entry_price)
        
        self.assertEqual(portfolio.open_position_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
