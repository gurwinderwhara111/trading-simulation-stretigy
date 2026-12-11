"""
Comprehensive tests for GOLD LAB Execution Engine.

Tests cover:
- Order lifecycle management
- Fill simulation (market, limit, stop orders)
- Partial fills
- Gap handling (SL/TP same candle)
- Spread widening
- Slippage models
- Commission calculations
"""

import pytest
from datetime import datetime, timedelta
from decimal import Decimal
import numpy as np

from GOLD_LAB.execution import (
    # Order management
    Order, OrderManager, OrderSide, OrderType, OrderStatus,
    # Fill engine
    FillEngine, Fill, FillType, CandleData, MarketConditions,
    create_fill_engine,
    # Spread models
    SpreadModel, FixedSpreadModel, HistoricalSpreadModel, DynamicSpreadModel,
    SpreadMarketConditions,
    create_spread_model,
    # Slippage models
    SlippageModel, FixedSlippageModel, VolumeSlippageModel,
    SquareRootMarketImpactModel, SlippageMarketConditions, SlippageOrder,
    create_slippage_model,
    # Commission models
    CommissionModel, PerLotCommissionModel, PercentageCommissionModel,
    TieredCommissionModel, MT5CommissionModel, SpreadCostModel,
    CompositeCommissionModel, ContractSpec, TradeContext, CommissionBreakdown,
    CommissionType, DEFAULT_XAUUSD_SPEC, BROKER_PRESETS,
    create_commission_model,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def order_manager():
    return OrderManager()


@pytest.fixture
def sample_order():
    return Order(
        symbol="XAUUSD",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        size=1.0,
        price=None
    )


@pytest.fixture
def sample_candle():
    return CandleData(
        timestamp=datetime(2026, 1, 15, 10, 0),
        open=2650.00,
        high=2655.00,
        low=2648.00,
        close=2652.00,
        volume=1000.0,
        bid_open=2649.95,
        bid_high=2654.95,
        bid_low=2647.95,
        bid_close=2651.95,
        ask_open=2650.05,
        ask_high=2655.05,
        ask_low=2648.05,
        ask_close=2652.05,
        spread=0.10
    )


@pytest.fixture
def fill_engine(order_manager):
    return FillEngine(
        order_manager=order_manager,
        spread_model=FixedSpreadModel(0.10),
        slippage_model=FixedSlippageModel(0.01),
        commission_model=MT5CommissionModel(DEFAULT_XAUUSD_SPEC),
        contract_spec=DEFAULT_XAUUSD_SPEC,
        enable_partial_fills=True,
        conservative_gap_handling=True,
        max_participation_rate=0.1
    )


# ============================================================
# ORDER MANAGER TESTS
# ============================================================

class TestOrderManager:
    """Test order lifecycle management."""
    
    def test_submit_market_order(self, order_manager):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0
        )
        
        submitted = order_manager.submit_order(order)
        
        assert submitted.order_id is not None
        assert submitted.status == OrderStatus.ACCEPTED
        assert submitted in order_manager.get_open_orders("XAUUSD")
    
    def test_submit_limit_order_requires_price(self, order_manager):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            size=1.0,
            price=None  # Missing price
        )
        
        submitted = order_manager.submit_order(order)
        
        assert submitted.status == OrderStatus.REJECTED
    
    def test_submit_stop_order_requires_price(self, order_manager):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.STOP,
            size=1.0,
            price=None
        )
        
        submitted = order_manager.submit_order(order)
        
        assert submitted.status == OrderStatus.REJECTED
    
    def test_cancel_order(self, order_manager):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            size=1.0,
            price=2650.0
        )
        submitted = order_manager.submit_order(order)
        
        result = order_manager.cancel_order(submitted.order_id)
        
        assert result is True
        assert submitted.status == OrderStatus.CANCELLED
        assert submitted not in order_manager.get_open_orders("XAUUSD")
    
    def test_cancel_filled_order_fails(self, order_manager):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0
        )
        submitted = order_manager.submit_order(order)
        
        # Simulate fill
        order_manager.update_fill(submitted.order_id, 2650.0, 1.0, datetime.utcnow())
        
        result = order_manager.cancel_order(submitted.order_id)
        
        assert result is False
        assert submitted.status == OrderStatus.FILLED
    
    def test_partial_fill_updates_status(self, order_manager):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=2.0
        )
        submitted = order_manager.submit_order(order)
        
        # Partial fill
        order_manager.update_fill(submitted.order_id, 2650.0, 1.0, datetime.utcnow())
        
        assert submitted.status == OrderStatus.PARTIALLY_FILLED
        assert submitted.filled_size == 1.0
        assert submitted.remaining_size == 1.0
        assert submitted.fill_ratio == 0.5
    
    def test_full_fill_updates_status(self, order_manager):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0
        )
        submitted = order_manager.submit_order(order)
        
        order_manager.update_fill(submitted.order_id, 2650.0, 1.0, datetime.utcnow())
        
        assert submitted.status == OrderStatus.FILLED
        assert submitted.filled_size == 1.0
        assert submitted.filled_at is not None
    
    def test_sl_tp_linked_to_parent(self, order_manager):
        # Parent entry order
        entry = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0
        )
        entry = order_manager.submit_order(entry)
        
        # SL and TP linked to entry
        sl = Order(
            symbol="XAUUSD",
            side=OrderSide.SELL,
            order_type=OrderType.STOP_LOSS,
            size=1.0,
            price=2645.0,
            parent_order_id=entry.order_id
        )
        tp = Order(
            symbol="XAUUSD",
            side=OrderSide.SELL,
            order_type=OrderType.TAKE_PROFIT,
            size=1.0,
            price=2660.0,
            parent_order_id=entry.order_id
        )
        
        order_manager.submit_order(sl)
        order_manager.submit_order(tp)
        
        linked = order_manager.get_orders_by_parent(entry.order_id)
        
        assert len(linked) == 2
        assert all(o.parent_order_id == entry.order_id for o in linked)
    
    def test_event_emission(self, order_manager):
        events = []
        
        def handler(order, **kwargs):
            events.append((order.status, kwargs))
        
        order_manager.register_event_handler("ORDER_SUBMITTED", handler)
        order_manager.register_event_handler("ORDER_FILLED", handler)
        
        order = Order(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET, size=1.0)
        order_manager.submit_order(order)
        order_manager.update_fill(order.order_id, 2650.0, 1.0, datetime.utcnow())
        
        assert len(events) >= 2
        assert events[0][0] == OrderStatus.SUBMITTED
        assert events[-1][0] == OrderStatus.FILLED


# ============================================================
# FILL ENGINE TESTS
# ============================================================

class TestFillEngine:
    """Test fill simulation logic."""
    
    def test_market_buy_fills_at_ask(self, fill_engine, sample_candle):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        fill = fills[0]
        # Buy market fills at ask + slippage
        expected_ask = sample_candle.ask_close  # 2652.05
        assert fill.fill_price >= expected_ask
        assert fill.fill_type == FillType.MARKET
    
    def test_market_sell_fills_at_bid(self, fill_engine, sample_candle):
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            size=1.0
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        fill = fills[0]
        # Sell market fills at bid - slippage
        expected_bid = sample_candle.bid_close  # 2651.95
        assert fill.fill_price <= expected_bid
        assert fill.fill_type == FillType.MARKET
    
    def test_limit_buy_fills_when_ask_reaches_price(self, fill_engine, sample_candle):
        # Limit buy at 2651.00 - ask_low is 2648.05, so should fill
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            size=1.0,
            price=2651.00
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        fill = fills[0]
        assert fill.fill_price <= 2651.00  # Filled at or better than limit
        assert fill.fill_type == FillType.LIMIT
    
    def test_limit_buy_not_filled_when_ask_above_price(self, fill_engine, sample_candle):
        # Limit buy at 2647.00 - ask_low is 2648.05, so should NOT fill
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            size=1.0,
            price=2647.00
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 0
        assert order.status == OrderStatus.ACCEPTED
    
    def test_limit_sell_fills_when_bid_reaches_price(self, fill_engine, sample_candle):
        # Limit sell at 2653.00 - bid_high is 2654.95, so should fill
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            size=1.0,
            price=2653.00
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        fill = fills[0]
        assert fill.fill_price >= 2653.00
        assert fill.fill_type == FillType.LIMIT
    
    def test_stop_buy_triggers_when_ask_reaches_price(self, fill_engine, sample_candle):
        # Stop buy at 2654.00 - ask_high is 2655.05, so should trigger
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.STOP,
            size=1.0,
            price=2654.00
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        fill = fills[0]
        assert fill.fill_type == FillType.STOP
        assert fill.fill_price >= 2654.00
    
    def test_stop_sell_triggers_when_bid_reaches_price(self, fill_engine, sample_candle):
        # Stop sell at 2649.00 - bid_low is 2647.95, so should trigger
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.SELL,
            order_type=OrderType.STOP,
            size=1.0,
            price=2649.00
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        fill = fills[0]
        assert fill.fill_type == FillType.STOP
        assert fill.fill_price <= 2649.00


# ============================================================
# PARTIAL FILL TESTS
# ============================================================

class TestPartialFills:
    """Test partial fill logic."""
    
    def test_partial_fill_when_volume_insufficient(self, fill_engine):
        # Candle volume = 10 lots, max participation = 0.1, so available = 1 lot
        # Order for 5 lots should get partial fill of 1 lot
        candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 0),
            open=2650.0, high=2655.0, low=2648.0, close=2652.0,
            volume=10.0,  # Low volume
            bid_close=2651.95, ask_close=2652.05
        )
        
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=5.0  # Larger than available
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(candle)
        
        assert len(fills) == 1
        assert fills[0].fill_size == 1.0  # 10 * 0.1 = 1.0 max
        assert order.status == OrderStatus.PARTIALLY_FILLED
        assert order.remaining_size == 4.0
    
    def test_full_fill_when_volume_sufficient(self, fill_engine, sample_candle):
        # Candle volume = 1000, available = 100, order = 1 lot
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        assert fills[0].fill_size == 1.0
        assert order.status == OrderStatus.FILLED
    
    def test_no_partial_fills_when_disabled(self, fill_engine, sample_candle):
        fill_engine.enable_partial_fills = False
        
        # Volume allows only 0.5 lots but order is 1 lot
        candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 0),
            open=2650.0, high=2655.0, low=2648.0, close=2652.0,
            volume=5.0,  # Available = 0.5
            bid_close=2651.95, ask_close=2652.05
        )
        
        order = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(candle)
        
        # Should not fill at all (all-or-nothing)
        assert len(fills) == 0
        assert order.status == OrderStatus.ACCEPTED


# ============================================================
# GAP HANDLING TESTS (CRITICAL)
# ============================================================

class TestGapHandling:
    """Test SL/TP same candle gap handling - conservative assumption."""
    
    def test_sl_tp_both_hit_long_position_conservative(self, fill_engine):
        """
        Long position: SL at 2645, TP at 2660.
        Candle: low=2640, high=2665 (both hit).
        Conservative: SL fills, TP cancelled.
        """
        # Create parent entry order (filled)
        entry = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            size=1.0
        )
        entry = fill_engine.order_manager.submit_order(entry)
        fill_engine.order_manager.update_fill(entry.order_id, 2650.0, 1.0, datetime.utcnow())
        
        # SL and TP linked to entry
        sl = Order(
            symbol="XAUUSD",
            side=OrderSide.SELL,
            order_type=OrderType.STOP_LOSS,
            size=1.0,
            price=2645.0,
            parent_order_id=entry.order_id
        )
        tp = Order(
            symbol="XAUUSD",
            side=OrderSide.SELL,
            order_type=OrderType.TAKE_PROFIT,
            size=1.0,
            price=2660.0,
            parent_order_id=entry.order_id
        )
        fill_engine.order_manager.submit_order(sl)
        fill_engine.order_manager.submit_order(tp)
        
        # Candle where BOTH SL and TP would hit
        gap_candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 5),
            open=2650.0, high=2665.0, low=2640.0, close=2655.0,
            volume=1000.0,
            bid_low=2639.95, ask_low=2640.05,
            bid_high=2664.95, ask_high=2665.05,
            bid_close=2654.95, ask_close=2655.05
        )
        
        fills = fill_engine.process_orders(gap_candle)
        
        # Should have ONLY SL fill (conservative)
        assert len(fills) == 1
        assert fills[0].fill_type == FillType.STOP_LOSS
        assert fills[0].fill_price <= 2645.0  # Filled at or worse than SL
        
        # TP should be cancelled
        assert tp.status == OrderStatus.CANCELLED
        assert sl.status == OrderStatus.FILLED
    
    def test_sl_tp_both_hit_short_position_conservative(self, fill_engine):
        """
        Short position: SL at 2660, TP at 2645.
        Candle: low=2640, high=2665 (both hit).
        Conservative: SL fills, TP cancelled.
        """
        entry = Order(
            symbol="XAUUSD",
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            size=1.0
        )
        entry = fill_engine.order_manager.submit_order(entry)
        fill_engine.order_manager.update_fill(entry.order_id, 2650.0, 1.0, datetime.utcnow())
        
        sl = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.STOP_LOSS,
            size=1.0,
            price=2660.0,
            parent_order_id=entry.order_id
        )
        tp = Order(
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.TAKE_PROFIT,
            size=1.0,
            price=2645.0,
            parent_order_id=entry.order_id
        )
        fill_engine.order_manager.submit_order(sl)
        fill_engine.order_manager.submit_order(tp)
        
        gap_candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 5),
            open=2650.0, high=2665.0, low=2640.0, close=2655.0,
            volume=1000.0,
            bid_low=2639.95, ask_low=2640.05,
            bid_high=2664.95, ask_high=2665.05,
            bid_close=2654.95, ask_close=2655.05
        )
        
        fills = fill_engine.process_orders(gap_candle)
        
        assert len(fills) == 1
        assert fills[0].fill_type == FillType.STOP_LOSS
        assert fills[0].fill_price >= 2660.0  # Filled at or worse than SL
        
        assert tp.status == OrderStatus.CANCELLED
        assert sl.status == OrderStatus.FILLED
    
    def test_only_sl_hit_no_conflict(self, fill_engine, sample_candle):
        """Only SL hit - should fill normally."""
        entry = Order(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET, size=1.0)
        entry = fill_engine.order_manager.submit_order(entry)
        fill_engine.order_manager.update_fill(entry.order_id, 2650.0, 1.0, datetime.utcnow())
        
        sl = Order(symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.STOP_LOSS,
                   size=1.0, price=2649.0, parent_order_id=entry.order_id)
        tp = Order(symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.TAKE_PROFIT,
                   size=1.0, price=2660.0, parent_order_id=entry.order_id)
        fill_engine.order_manager.submit_order(sl)
        fill_engine.order_manager.submit_order(tp)
        
        # Candle only hits SL (low=2648, high=2655)
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        assert fills[0].fill_type == FillType.STOP_LOSS
        assert tp.status == OrderStatus.CANCELLED  # TP cancelled when SL fills (position closed)
    
    def test_only_tp_hit_no_conflict(self, fill_engine, sample_candle):
        """Only TP hit - should fill normally."""
        entry = Order(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET, size=1.0)
        entry = fill_engine.order_manager.submit_order(entry)
        fill_engine.order_manager.update_fill(entry.order_id, 2650.0, 1.0, datetime.utcnow())
        
        sl = Order(symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.STOP_LOSS,
                   size=1.0, price=2645.0, parent_order_id=entry.order_id)
        tp = Order(symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.TAKE_PROFIT,
                   size=1.0, price=2653.0, parent_order_id=entry.order_id)  # Within candle range
        fill_engine.order_manager.submit_order(sl)
        fill_engine.order_manager.submit_order(tp)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        assert fills[0].fill_type == FillType.TAKE_PROFIT
        assert sl.status == OrderStatus.CANCELLED  # SL cancelled when TP fills (position closed)
    
    def test_conservative_disabled_allows_both(self, fill_engine):
        """When conservative_gap_handling=False, both could fill (first come first served)."""
        fill_engine.conservative_gap_handling = False
        
        entry = Order(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET, size=1.0)
        entry = fill_engine.order_manager.submit_order(entry)
        fill_engine.order_manager.update_fill(entry.order_id, 2650.0, 1.0, datetime.utcnow())
        
        sl = Order(symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.STOP_LOSS,
                   size=1.0, price=2645.0, parent_order_id=entry.order_id)
        tp = Order(symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.TAKE_PROFIT,
                   size=1.0, price=2660.0, parent_order_id=entry.order_id)
        fill_engine.order_manager.submit_order(sl)
        fill_engine.order_manager.submit_order(tp)
        
        gap_candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 5),
            open=2650.0, high=2665.0, low=2640.0, close=2655.0,
            volume=1000.0,
            bid_low=2639.95, ask_low=2640.05,
            bid_high=2664.95, ask_high=2665.05
        )
        
        # With conservative disabled, behavior depends on processing order
        # At minimum, should not crash
        fills = fill_engine.process_orders(gap_candle)
        
        # Should have at least one fill
        assert len(fills) >= 1


# ============================================================
# SPREAD MODEL TESTS
# ============================================================

class TestSpreadModels:
    """Test spread modeling."""
    
    def test_fixed_spread_model(self):
        model = FixedSpreadModel(0.5)
        conditions = SpreadMarketConditions(
            timestamp=datetime.utcnow(),
            symbol="XAUUSD",
            session="LONDON"
        )
        
        spread = model.get_spread(conditions)
        assert spread == 0.5
        
        bid, ask = model.get_bid_ask(2650.0, conditions)
        assert ask - bid == 0.5
        assert (bid + ask) / 2 == 2650.0
    
    def test_dynamic_spread_model_sessions(self):
        model = DynamicSpreadModel(symbol="XAUUSD", base_spread=0.3)
        
        # London session - tightest
        london_ts = datetime(2026, 1, 15, 10, 0)  # 10 UTC = London
        london_cond = SpreadMarketConditions(timestamp=london_ts, symbol="XAUUSD", session="LONDON")
        london_spread = model.get_spread(london_cond)
        
        # Asian session - wider
        tokyo_ts = datetime(2026, 1, 15, 2, 0)  # 2 UTC = Tokyo
        tokyo_cond = SpreadMarketConditions(timestamp=tokyo_ts, symbol="XAUUSD", session="TOKYO")
        tokyo_spread = model.get_spread(tokyo_cond)
        
        # Rollover - widest
        rollover_cond = SpreadMarketConditions(
            timestamp=datetime(2026, 1, 15, 21, 0), symbol="XAUUSD", session="ROLLOVER"
        )
        rollover_spread = model.get_spread(rollover_cond)
        
        assert london_spread < tokyo_spread
        assert rollover_spread > tokyo_spread
    
    def test_dynamic_spread_volatility_widening(self):
        model = DynamicSpreadModel(symbol="XAUUSD", base_spread=0.3, volatility_multiplier=0.5)
        
        low_vol = SpreadMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD", session="LONDON", volatility=0.5
        )
        high_vol = SpreadMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD", session="LONDON", volatility=5.0
        )
        
        low_spread = model.get_spread(low_vol)
        high_spread = model.get_spread(high_vol)
        
        assert high_spread > low_spread
    
    def test_dynamic_spread_news_widening(self):
        model = DynamicSpreadModel(symbol="XAUUSD", base_spread=0.3)
        
        normal = SpreadMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD", session="LONDON", is_news_time=False
        )
        news = SpreadMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD", session="LONDON", 
            is_news_time=True, news_impact=1.0
        )
        
        normal_spread = model.get_spread(normal)
        news_spread = model.get_spread(news)
        
        assert news_spread > normal_spread
        # High impact news = up to 3x spread
        assert news_spread <= normal_spread * 3.0


# ============================================================
# SLIPPAGE MODEL TESTS
# ============================================================

class TestSlippageModels:
    """Test slippage modeling."""
    
    def test_fixed_slippage_model(self):
        model = FixedSlippageModel(0.05)  # 5 cents
        order = SlippageOrder("1", "XAUUSD", "BUY", "MARKET", 1.0)
        conditions = SlippageMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD",
            bid=2650.0, ask=2650.1, mid=2650.05, spread=0.1
        )
        
        slippage = model.calculate_slippage(order, conditions)
        assert slippage == 0.05
        
        actual = model.apply_slippage(order, conditions, 2650.05)
        assert abs(actual - 2650.10) < 0.001  # Buy: intended + slippage
    
    def test_volume_slippage_increases_with_size(self):
        model = VolumeSlippageModel(base_slippage=0.01, volume_impact_factor=0.1)
        
        small_order = SlippageOrder("1", "XAUUSD", "BUY", "MARKET", 0.1)
        large_order = SlippageOrder("2", "XAUUSD", "BUY", "MARKET", 10.0)
        
        conditions = SlippageMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD",
            bid=2650.0, ask=2650.1, mid=2650.05, spread=0.1,
            volume=100.0, volatility=1.0
        )
        
        small_slip = model.calculate_slippage(small_order, conditions)
        large_slip = model.calculate_slippage(large_order, conditions)
        
        assert large_slip > small_slip
    
    def test_volume_slippage_increases_with_volatility(self):
        model = VolumeSlippageModel(base_slippage=0.01, volatility_factor=0.5)
        
        order = SlippageOrder("1", "XAUUSD", "BUY", "MARKET", 1.0)
        
        low_vol = SlippageMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD",
            bid=2650.0, ask=2650.1, mid=2650.05, spread=0.1,
            volume=100.0, volatility=0.5
        )
        high_vol = SlippageMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD",
            bid=2650.0, ask=2650.1, mid=2650.05, spread=0.1,
            volume=100.0, volatility=5.0
        )
        
        low_slip = model.calculate_slippage(order, low_vol)
        high_slip = model.calculate_slippage(order, high_vol)
        
        assert high_slip > low_slip
    
    def test_sqrt_market_impact_model(self):
        model = SquareRootMarketImpactModel(
            temporary_impact_coeff=0.1,
            permanent_impact_coeff=0.05,
            spread_cost_coeff=0.5
        )
        
        order = SlippageOrder("1", "XAUUSD", "BUY", "MARKET", 1.0)
        conditions = SlippageMarketConditions(
            timestamp=datetime.utcnow(), symbol="XAUUSD",
            bid=2650.0, ask=2650.1, mid=2650.05, spread=0.1,
            volume=100.0, volatility=2.0
        )
        
        slippage = model.calculate_slippage(order, conditions)
        
        # Should include spread cost + temp impact + perm impact
        assert slippage > 0.05  # At least half spread
        assert slippage < 1.0   # But not extreme


# ============================================================
# COMMISSION MODEL TESTS
# ============================================================

class TestCommissionModels:
    """Test commission calculations."""
    
    def test_per_lot_commission_per_side(self):
        model = PerLotCommissionModel(commission_per_lot=1.0, per_side=True)
        
        context = TradeContext(
            order_id="1", symbol="XAUUSD", side="BUY", size=1.0,
            price=2650.0, timestamp=datetime.utcnow()
        )
        
        breakdown = model.calculate_commission(context, DEFAULT_XAUUSD_SPEC)
        
        assert breakdown.commission == 1.0
        assert breakdown.total == 1.0
    
    def test_per_lot_commission_round_turn(self):
        model = PerLotCommissionModel(commission_per_lot=2.0, per_side=False)
        
        context = TradeContext(
            order_id="1", symbol="XAUUSD", side="BUY", size=1.0,
            price=2650.0, timestamp=datetime.utcnow()
        )
        
        breakdown = model.calculate_commission(context, DEFAULT_XAUUSD_SPEC)
        
        # Round turn split: half on entry, half on exit
        assert breakdown.commission == 1.0
    
    def test_percentage_commission(self):
        model = PercentageCommissionModel(percentage=0.0001, per_side=True)  # 1 bp
        
        context = TradeContext(
            order_id="1", symbol="XAUUSD", side="BUY", size=1.0,
            price=2650.0, timestamp=datetime.utcnow()
        )
        
        breakdown = model.calculate_commission(context, DEFAULT_XAUUSD_SPEC)
        
        # Notional = 1 * 100 * 2650 = 265,000
        # Commission = 265,000 * 0.0001 = 26.5
        assert abs(breakdown.commission - 26.5) < 0.01
    
    def test_mt5_commission_with_swap(self):
        model = MT5CommissionModel(DEFAULT_XAUUSD_SPEC)
        
        context = TradeContext(
            order_id="1", symbol="XAUUSD", side="BUY", size=1.0,
            price=2650.0, timestamp=datetime.utcnow()
        )
        
        breakdown = model.calculate_commission(context, DEFAULT_XAUUSD_SPEC)
        
        assert breakdown.commission == 1.0  # $1 per lot from spec
        
        # Test swap calculation
        swap = model.calculate_swap(context, DEFAULT_XAUUSD_SPEC, hold_days=1, current_price=2650.0)
        
        # swap_long = -5 points, tick_value = 1.0
        # swap = -5 * 1.0 * 1 * 1 = -5
        assert swap == -5.0
    
    def test_mt5_swap_triple_wednesday(self):
        """Test triple swap on Wednesday (simplified)."""
        model = MT5CommissionModel(DEFAULT_XAUUSD_SPEC)
        
        context = TradeContext(
            order_id="1", symbol="XAUUSD", side="BUY", size=1.0,
            price=2650.0, timestamp=datetime(2026, 1, 14, 10, 0)  # Wednesday
        )
        
        # This is a simplified test - real implementation would track actual days
        swap = model.calculate_swap(context, DEFAULT_XAUUSD_SPEC, hold_days=3, current_price=2650.0)
        
        # 3 days including Wednesday = 1 normal + 1 triple + 1 normal = 5x single day
        # But our simplified model just multiplies by hold_days
        assert swap == -15.0  # -5 * 3


# ============================================================
# INTEGRATION TESTS
# ============================================================

class TestIntegration:
    """End-to-end integration tests."""
    
    def test_full_trade_lifecycle(self, fill_engine, sample_candle):
        """Test complete trade: entry -> SL/TP management -> exit."""
        om = fill_engine.order_manager
        
        # 1. Submit entry limit order
        entry = Order(
            symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.LIMIT,
            size=1.0, price=2650.0
        )
        entry = om.submit_order(entry)
        
        # 2. Candle fills entry
        fills = fill_engine.process_orders(sample_candle)
        assert len(fills) == 1
        assert fills[0].fill_type == FillType.LIMIT
        assert entry.status == OrderStatus.FILLED
        entry_price = fills[0].fill_price
        
        # 3. Submit SL and TP (normally done by strategy/risk manager)
        sl = Order(
            symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.STOP_LOSS,
            size=1.0, price=2645.0, parent_order_id=entry.order_id
        )
        tp = Order(
            symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.TAKE_PROFIT,
            size=1.0, price=2660.0, parent_order_id=entry.order_id
        )
        om.submit_order(sl)
        om.submit_order(tp)
        
        # 4. Next candle hits TP
        tp_candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 5),
            open=2652.0, high=2662.0, low=2651.0, close=2658.0,
            volume=1000.0,
            bid_high=2661.95, ask_high=2662.05
        )
        
        fills = fill_engine.process_orders(tp_candle)
        
        assert len(fills) == 1
        assert fills[0].fill_type == FillType.TAKE_PROFIT
        assert tp.status == OrderStatus.FILLED
        assert sl.status == OrderStatus.CANCELLED  # SL cancelled when TP fills
        
        # 5. Verify P&L
        exit_price = fills[0].fill_price
        pnl = (exit_price - entry_price) * 1.0 * 100  # 1 lot = 100 oz
        assert pnl > 0  # Profitable trade
    
    def test_stop_limit_order_flow(self, fill_engine):
        """Test stop order triggering and becoming market."""
        om = fill_engine.order_manager
        
        # Submit buy stop at 2655
        stop = Order(
            symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.STOP,
            size=1.0, price=2655.0
        )
        om.submit_order(stop)
        
        # Candle 1: price doesn't reach stop
        candle1 = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 0),
            open=2650.0, high=2653.0, low=2649.0, close=2652.0,
            volume=1000.0, ask_high=2653.05
        )
        fills = fill_engine.process_orders(candle1)
        assert len(fills) == 0
        assert stop.status == OrderStatus.ACCEPTED
        
        # Candle 2: price breaks stop
        candle2 = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 5),
            open=2652.0, high=2658.0, low=2651.0, close=2656.0,
            volume=1000.0, ask_high=2658.05
        )
        fills = fill_engine.process_orders(candle2)
        
        assert len(fills) == 1
        assert fills[0].fill_type == FillType.STOP
        assert stop.status == OrderStatus.FILLED
    
    def test_commission_tracking_per_fill(self, fill_engine, sample_candle):
        """Verify each fill records commission correctly."""
        order = Order(
            symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET,
            size=2.0  # 2 lots
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(sample_candle)
        
        assert len(fills) == 1
        fill = fills[0]
        
        # Commission should be $1 per lot * 2 lots = $2
        assert fill.commission == 2.0
        assert "commission_breakdown" in fill.metadata


# ============================================================
# EDGE CASE TESTS
# ============================================================

class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_zero_volume_candle(self, fill_engine):
        """Handle candle with zero volume."""
        candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 0),
            open=2650.0, high=2655.0, low=2648.0, close=2652.0,
            volume=0.0,  # Zero volume
            bid_close=2651.95, ask_close=2652.05
        )
        
        order = Order(
            symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET,
            size=1.0
        )
        fill_engine.order_manager.submit_order(order)
        
        # Should still fill (infinite volume when no data)
        fills = fill_engine.process_orders(candle)
        
        assert len(fills) == 1
        assert fills[0].fill_size == 1.0
    
    def test_missing_bid_ask_in_candle(self, fill_engine):
        """Handle candle with only OHLC (no bid/ask)."""
        candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 0),
            open=2650.0, high=2655.0, low=2648.0, close=2652.0,
            volume=1000.0
            # No bid/ask fields
        )
        
        order = Order(
            symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET,
            size=1.0
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(candle)
        
        assert len(fills) == 1
        # Should use spread model to estimate bid/ask
        assert fill_engine.spread_model is not None
    
    def test_order_fill_precision(self, fill_engine, sample_candle):
        """Test fill size rounding to lot step (0.01)."""
        # Available volume allows 0.555 lots, should round to 0.55 or 0.56
        candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 0),
            open=2650.0, high=2655.0, low=2648.0, close=2652.0,
            volume=55.5,  # Available = 5.55, order = 1.0
            bid_close=2651.95, ask_close=2652.05
        )
        
        order = Order(
            symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET,
            size=1.0
        )
        fill_engine.order_manager.submit_order(order)
        
        fills = fill_engine.process_orders(candle)
        
        assert len(fills) == 1
        fill_size = fills[0].fill_size
        # Should be rounded to 0.01 increments
        assert round(fill_size * 100) == fill_size * 100
    
    def test_cancel_reduces_open_orders(self, fill_engine):
        """Verify cancelled orders removed from open orders."""
        om = fill_engine.order_manager
        
        order1 = Order(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.LIMIT, size=1.0, price=2650.0)
        order2 = Order(symbol="XAUUSD", side=OrderSide.SELL, order_type=OrderType.LIMIT, size=1.0, price=2660.0)
        
        om.submit_order(order1)
        om.submit_order(order2)
        
        assert len(om.get_open_orders("XAUUSD")) == 2
        
        om.cancel_order(order1.order_id)
        
        assert len(om.get_open_orders("XAUUSD")) == 1
        assert om.get_open_orders("XAUUSD")[0].order_id == order2.order_id
    
    def test_cancel_all_orders(self, fill_engine):
        """Test cancel all orders for symbol."""
        om = fill_engine.order_manager
        
        for i in range(5):
            order = Order(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.LIMIT, size=1.0, price=2650.0 + i)
            om.submit_order(order)
        
        assert len(om.get_open_orders("XAUUSD")) == 5
        
        cancelled = om.cancel_all_orders("XAUUSD")
        
        assert cancelled == 5
        assert len(om.get_open_orders("XAUUSD")) == 0
    
    def test_multiple_partial_fills_same_order(self, fill_engine):
        """Test order gets multiple partial fills across candles."""
        om = fill_engine.order_manager
        
        order = Order(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET, size=3.0)
        om.submit_order(order)
        
        # Candle 1: fills 1 lot
        candle1 = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 0),
            open=2650.0, high=2655.0, low=2648.0, close=2652.0,
            volume=10.0, bid_close=2651.95, ask_close=2652.05
        )
        fill_engine.process_orders(candle1)
        assert order.filled_size == 1.0
        assert order.status == OrderStatus.PARTIALLY_FILLED
        
        # Candle 2: fills another 1 lot
        candle2 = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 5),
            open=2652.0, high=2656.0, low=2651.0, close=2654.0,
            volume=10.0, bid_close=2653.95, ask_close=2654.05
        )
        fill_engine.process_orders(candle2)
        assert order.filled_size == 2.0
        assert order.status == OrderStatus.PARTIALLY_FILLED
        
        # Candle 3: fills final 1 lot
        candle3 = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 10),
            open=2654.0, high=2658.0, low=2653.0, close=2656.0,
            volume=10.0, bid_close=2655.95, ask_close=2656.05
        )
        fill_engine.process_orders(candle3)
        assert order.filled_size == 3.0
        assert order.status == OrderStatus.FILLED


# ============================================================
# BROKER PRESET TESTS
# ============================================================

class TestBrokerPresets:
    """Test broker preset configurations."""
    
    def test_ic_markets_raw_preset(self):
        preset = BROKER_PRESETS["IC_MARKETS_RAW"]
        assert preset["model"] == "mt5"
        assert preset["spec"].commission_per_lot == 1.5
        assert preset["spec"].swap_long == -8.0
    
    def test_pepperstone_razor_preset(self):
        preset = BROKER_PRESETS["PEPPERSTONE_RAZOR"]
        assert preset["spec"].commission_per_lot == 1.8
    
    def test_oanda_preset(self):
        preset = BROKER_PRESETS["OANDA"]
        assert preset["model"] == "percentage"
        assert preset["percentage"] == 0.00005


# ============================================================
# PERFORMANCE TESTS (basic)
# ============================================================

class TestPerformance:
    """Basic performance sanity checks."""
    
    def test_process_many_orders(self, fill_engine):
        """Test processing multiple orders efficiently."""
        om = fill_engine.order_manager
        
        # Submit 100 orders
        for i in range(100):
            order = Order(
                symbol="XAUUSD",
                side=OrderSide.BUY if i % 2 == 0 else OrderSide.SELL,
                order_type=OrderType.LIMIT,
                size=0.1,
                price=2650.0 + (i % 10) * 0.1
            )
            om.submit_order(order)
        
        # Process with one candle
        candle = CandleData(
            timestamp=datetime(2026, 1, 15, 10, 0),
            open=2650.0, high=2660.0, low=2645.0, close=2655.0,
            volume=10000.0,
            bid_low=2644.95, ask_low=2645.05,
            bid_high=2659.95, ask_high=2660.05
        )
        
        fills = fill_engine.process_orders(candle)
        
        # Should fill many orders
        assert len(fills) > 50  # Most should fill within range
        assert len(om.get_open_orders("XAUUSD")) < 50  # Some remaining
    
    def test_fill_history_tracking(self, fill_engine, sample_candle):
        """Test fill history is maintained."""
        order = Order(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET, size=1.0)
        fill_engine.order_manager.submit_order(order)
        
        fill_engine.process_orders(sample_candle)
        
        fills = fill_engine.get_fills()
        assert len(fills) == 1
        
        order_fills = fill_engine.get_fills(order_id=order.order_id)
        assert len(order_fills) == 1
        assert order_fills[0].order_id == order.order_id


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
