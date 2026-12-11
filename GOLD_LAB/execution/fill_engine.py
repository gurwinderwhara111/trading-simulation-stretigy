"""
Fill Engine for GOLD LAB Execution Engine.

THE CRITICAL PART - Realistic fill simulation with:
- Market/Limit/Stop order handling
- Partial fills based on volume
- Gap handling (SL/TP same candle = conservative)
- Spread and slippage integration
- Bid/Ask price modeling
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Tuple, Callable, Any
from datetime import datetime
import math
import numpy as np
from collections import deque

from .order_manager import Order, OrderManager, OrderType, OrderSide, OrderStatus
from .spread_model import SpreadModel, SpreadMarketConditions, DynamicSpreadModel
from .slippage_model import SlippageModel, MarketConditions as SlippageMarketConditions, VolumeSlippageModel, Order as SlippageOrder
from .commission_model import CommissionModel, TradeContext, ContractSpec, MT5CommissionModel, DEFAULT_XAUUSD_SPEC
from core.debug_logger import get_logger


class FillType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LOSS = "STOP_LOSS"
    TAKE_PROFIT = "TAKE_PROFIT"
    PARTIAL = "PARTIAL"


@dataclass
class Fill:
    """Represents a single fill/execution."""
    fill_id: str
    order_id: str
    symbol: str
    side: str
    fill_price: float
    fill_size: float
    fill_time: datetime
    fill_type: FillType
    slippage: float = 0.0
    spread: float = 0.0
    commission: float = 0.0
    metadata: Dict = field(default_factory=dict)


@dataclass
class CandleData:
    """OHLCV candle data with bid/ask support."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    bid_open: Optional[float] = None
    bid_high: Optional[float] = None
    bid_low: Optional[float] = None
    bid_close: Optional[float] = None
    ask_open: Optional[float] = None
    ask_high: Optional[float] = None
    ask_low: Optional[float] = None
    ask_close: Optional[float] = None
    spread: Optional[float] = None
    
    def get_bid_ask(self, price_type: str = 'close') -> Tuple[float, float]:
        """Get bid/ask for a price type (open/high/low/close)."""
        if price_type == 'open':
            bid = self.bid_open if self.bid_open is not None else self.open
            ask = self.ask_open if self.ask_open is not None else self.open
        elif price_type == 'high':
            bid = self.bid_high if self.bid_high is not None else self.high
            ask = self.ask_high if self.ask_high is not None else self.high
        elif price_type == 'low':
            bid = self.bid_low if self.bid_low is not None else self.low
            ask = self.ask_low if self.ask_low is not None else self.low
        else:  # close
            bid = self.bid_close if self.bid_close is not None else self.close
            ask = self.ask_close if self.ask_close is not None else self.close
        
        # If only mid prices available, estimate bid/ask from spread
        if self.spread and bid == ask:
            half = self.spread / 2
            bid = bid - half
            ask = ask + half
        
        return bid, ask
    
    def get_mid(self, price_type: str = 'close') -> float:
        bid, ask = self.get_bid_ask(price_type)
        return (bid + ask) / 2


@dataclass 
class MarketConditions:
    """Unified market conditions for fill engine."""
    timestamp: datetime
    symbol: str
    bid: float
    ask: float
    mid: float
    spread: float
    high: float
    low: float
    volume: float
    volatility: float = 0.0
    session: str = "UNKNOWN"
    is_news_time: bool = False
    news_impact: float = 0.0
    order_flow_imbalance: float = 0.0
    candle: Optional[CandleData] = None


class FillEngine:
    """
    Core fill simulation engine.
    
    Processes orders against market data, applying:
    - Spread (bid/ask)
    - Slippage
    - Partial fills
    - Gap handling (conservative SL/TP)
    - Commission
    """
    
    def __init__(self,
                 order_manager: OrderManager,
                 spread_model: SpreadModel = None,
                 slippage_model: SlippageModel = None,
                 commission_model: CommissionModel = None,
                 contract_spec: ContractSpec = None,
                 enable_partial_fills: bool = True,
                 conservative_gap_handling: bool = True,
                 max_participation_rate: float = 0.1,
                 volume_scale_factor: float = 1.0,
                 market_fill_at_open: bool = False):
        """
        Args:
            order_manager: OrderManager instance
            spread_model: SpreadModel for bid/ask
            slippage_model: SlippageModel for execution slippage
            commission_model: CommissionModel for costs
            contract_spec: ContractSpec for instrument details
            enable_partial_fills: Allow partial fills when volume insufficient
            conservative_gap_handling: If both SL and TP hit in same candle, assume worst case
            max_participation_rate: Max fraction of candle volume we can consume
            volume_scale_factor: Converts provider volume units to estimated lots.
            market_fill_at_open: Fill market orders at the candle open instead of close.
        """
        self.order_manager = order_manager
        self.spread_model = spread_model or DynamicSpreadModel()
        self.slippage_model = slippage_model or VolumeSlippageModel()
        self.commission_model = commission_model or MT5CommissionModel(contract_spec or DEFAULT_XAUUSD_SPEC)
        self.contract_spec = contract_spec or DEFAULT_XAUUSD_SPEC
        self.enable_partial_fills = enable_partial_fills
        self.conservative_gap_handling = conservative_gap_handling
        self.max_participation_rate = max_participation_rate
        self.volume_scale_factor = max(0.0, volume_scale_factor)
        self.market_fill_at_open = market_fill_at_open
        self._logger = get_logger("execution.fill_engine")
        
        # Fill history
        self.fills: List[Fill] = []
        self._fill_id_counter = 0
        
        # Callbacks
        self.on_fill: Optional[Callable[[Fill], None]] = None
        self.on_order_filled: Optional[Callable[[Order, Fill], None]] = None
    
    def process_orders(self, candle: CandleData) -> List[Fill]:
        """
        Process all open orders against a candle.
        
        This is the main entry point - called once per candle in backtest.
        
        Args:
            candle: CandleData with OHLCV and optional bid/ask
            
        Returns:
            List of fills generated
        """
        market_conditions = self._build_market_conditions(candle)
        
        # Get all active orders for this symbol
        open_orders = self.order_manager.get_open_orders()
        symbol_orders = [o for o in open_orders if o.symbol == self.contract_spec.symbol]
        
        if symbol_orders:
            self._logger.debug(
                "ORDERS_ACTIVE count=%d ts=%s bid=%.3f ask=%.3f spread=%.3f "
                "volume_raw=%.6f volume_effective=%.3f",
                len(symbol_orders), candle.timestamp, market_conditions.bid,
                market_conditions.ask, market_conditions.spread,
                market_conditions.volume, self._effective_volume(market_conditions.volume),
            )
            for order in symbol_orders:
                self._logger.debug(
                    "ORDER id=%s type=%s side=%s status=%s size=%.4f remaining=%.4f "
                    "price=%s stop=%s SL=%s TP=%s parent=%s",
                    order.order_id, order.order_type.value, order.side.value,
                    order.status.value, order.size, order.remaining_size, order.price,
                    order.stop_price, order.stop_loss, order.take_profit,
                    order.parent_order_id,
                )
        
        # First, check for SL/TP conflicts and pre-cancel TP orders if both hit
        # This must happen BEFORE processing individual orders
        self._resolve_sl_tp_conflicts(symbol_orders, market_conditions)
        
        if symbol_orders:
            self._logger.debug(
                "FILL_PHASE ts=%s active_before=%d", candle.timestamp, len(symbol_orders)
            )
        
        # Now process each order
        fills = []
        for order in symbol_orders:
            # Skip orders that were cancelled during conflict resolution
            if not order.is_active:
                continue
            order_fills = self._process_order(order, market_conditions)
            fills.extend(order_fills)
        
        return fills
    
    def _build_market_conditions(self, candle: CandleData) -> MarketConditions:
        """Build market conditions from candle data."""
        bid, ask = candle.get_bid_ask('close')
        mid = candle.get_mid('close')
        spread = ask - bid
        
        # Use candle high/low for bid/ask extremes
        bid_high, ask_high = candle.get_bid_ask('high')
        bid_low, ask_low = candle.get_bid_ask('low')
        
        return MarketConditions(
            timestamp=candle.timestamp,
            symbol=self.contract_spec.symbol,
            bid=bid,
            ask=ask,
            mid=mid,
            spread=spread,
            high=max(bid_high, ask_high),
            low=min(bid_low, ask_low),
            volume=candle.volume,
            candle=candle
        )
    
    def _resolve_sl_tp_conflicts(self, orders: List[Order], conditions: MarketConditions):
        """
        Pre-process all orders to find SL/TP pairs that both hit in this candle.
        For each conflicting pair, cancel the TP (conservative assumption).
        """
        if not self.conservative_gap_handling or not conditions.candle:
            return
        
        # Group orders by parent_order_id
        parent_groups: Dict[str, List[Order]] = {}
        for order in orders:
            if order.parent_order_id and order.order_type in (OrderType.STOP_LOSS, OrderType.TAKE_PROFIT):
                if order.parent_order_id not in parent_groups:
                    parent_groups[order.parent_order_id] = []
                parent_groups[order.parent_order_id].append(order)
        
        if not parent_groups:
            return
        
        bid_low, ask_low = conditions.candle.get_bid_ask('low')
        bid_high, ask_high = conditions.candle.get_bid_ask('high')
        
        for parent_id, siblings in parent_groups.items():
            sl_orders = [o for o in siblings if o.order_type == OrderType.STOP_LOSS]
            tp_orders = [o for o in siblings if o.order_type == OrderType.TAKE_PROFIT]
            
            if not sl_orders or not tp_orders:
                continue
            
            sl_order = sl_orders[0]
            tp_order = tp_orders[0]
            
            # Find parent order to determine position side
            # Parent might be filled already, so look it up in order manager
            parent_order = self.order_manager.get_order(parent_id)
            if parent_order is None:
                continue
            parent_side = parent_order.side
            
            sl_triggered = False
            tp_triggered = False
            
            if parent_side == OrderSide.BUY:  # Long position
                sl_price = sl_order.stop_price or sl_order.price
                tp_price = tp_order.price
                
                # SL triggers when bid <= sl_price
                if bid_low <= sl_price:
                    sl_triggered = True
                # TP triggers when bid >= tp_price
                if bid_high >= tp_price:
                    tp_triggered = True
            elif parent_side == OrderSide.SELL:  # Short position
                sl_price = sl_order.stop_price or sl_order.price
                tp_price = tp_order.price
                
                # SL triggers when ask >= sl_price
                if ask_high >= sl_price:
                    sl_triggered = True
                # TP triggers when ask <= tp_price
                if ask_low <= tp_price:
                    tp_triggered = True
            
            if sl_triggered and tp_triggered:
                # BOTH HIT - CONSERVATIVE: cancel TP, SL will be processed normally
                self.order_manager.cancel_order(tp_order.order_id)
    
    def _process_order(self, order: Order, conditions: MarketConditions) -> List[Fill]:
        """Process a single order against market conditions."""
        fills = []
        
        if order.order_type == OrderType.MARKET:
            fills = self._process_market_order(order, conditions)
        elif order.order_type == OrderType.LIMIT:
            fills = self._process_limit_order(order, conditions)
        elif order.order_type == OrderType.STOP:
            fills = self._process_stop_order(order, conditions)
        elif order.order_type == OrderType.STOP_LOSS:
            fills = self._process_stop_loss_order(order, conditions)
        elif order.order_type == OrderType.TAKE_PROFIT:
            fills = self._process_take_profit_order(order, conditions)
        
        return fills
    
    def _process_market_order(self, order: Order, conditions: MarketConditions) -> List[Fill]:
        """Process MARKET order - fills at ask (buy) or bid (sell) + slippage."""
        fills = []
        
        # Determine fill price (before slippage). Backtests fill eligible
        # market orders at the next candle's open; unit tests can retain the
        # legacy close-price behavior through market_fill_at_open=False.
        if self.market_fill_at_open and conditions.candle:
            if order.side == OrderSide.BUY:
                intended_price = conditions.candle.ask_open
            else:
                intended_price = conditions.candle.bid_open
        elif order.side == OrderSide.BUY:
            intended_price = conditions.ask
        else:
            intended_price = conditions.bid
        
        self._logger.debug(
            "MARKET_CHECK id=%s side=%s intended=%.3f bid=%.3f ask=%.3f remaining=%.4f",
            order.order_id, order.side.value, intended_price, conditions.bid,
            conditions.ask, order.remaining_size,
        )
        
        # Calculate available volume for this candle
        available_volume = self._calculate_available_volume(conditions, order.side)
        
        # Determine fill size (partial fill logic)
        fill_size = self._determine_fill_size(order, available_volume)
        if fill_size <= 0:
            return fills
        
        # Apply slippage
        slippage_order = SlippageOrder(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side.value,
            order_type=order.order_type.value,
            size=fill_size,
            price=order.price
        )
        
        slippage_conditions = SlippageMarketConditions(
            timestamp=conditions.timestamp,
            symbol=conditions.symbol,
            bid=conditions.bid,
            ask=conditions.ask,
            mid=conditions.mid,
            spread=conditions.spread,
            volume=self._effective_volume(conditions.volume),
            volatility=conditions.volatility,
            session=conditions.session,
            is_news_time=conditions.is_news_time,
            news_impact=conditions.news_impact,
            order_flow_imbalance=conditions.order_flow_imbalance,
            metadata={'order_size': fill_size}
        )
        
        actual_price = self.slippage_model.apply_slippage(
            slippage_order, slippage_conditions, intended_price
        )
        slippage = abs(actual_price - intended_price)
        
        # Create fill
        fill = self._create_fill(
            order=order,
            fill_price=actual_price,
            fill_size=fill_size,
            fill_time=conditions.timestamp,
            fill_type=FillType.MARKET,
            slippage=slippage,
            spread=conditions.spread
        )
        
        fills.append(fill)
        self._apply_fill(order, fill)
        
        return fills
    
    def _process_limit_order(self, order: Order, conditions: MarketConditions) -> List[Fill]:
        """Process LIMIT order - fills when price reaches limit."""
        fills = []
        
        if not conditions.candle:
            return fills
        
        # Check if limit price is reachable in this candle
        ask_open = conditions.candle.get_bid_ask('open')[1]
        ask_low = conditions.candle.get_bid_ask('low')[1]
        bid_open = conditions.candle.get_bid_ask('open')[0]
        bid_high = conditions.candle.get_bid_ask('high')[0]
        
        if order.side == OrderSide.BUY:
            # Buy limit fills when ASK <= limit_price
            can_fill = ask_low <= order.price
            intended_price = ask_open if ask_open <= order.price else order.price
        else:
            # Sell limit fills when BID >= limit_price
            can_fill = bid_high >= order.price
            intended_price = bid_open if bid_open >= order.price else order.price
        
        self._logger.debug(
            "LIMIT_CHECK id=%s side=%s limit=%.3f ask_low=%.3f bid_high=%.3f reachable=%s intended=%.3f",
            order.order_id, order.side.value, order.price, ask_low, bid_high,
            can_fill, intended_price,
        )
        
        if not can_fill:
            return fills
        
        # Calculate available volume at or better than limit price
        available_volume = self._calculate_available_volume_at_price(conditions, order)
        
        fill_size = self._determine_fill_size(order, available_volume)
        if fill_size <= 0:
            self._logger.warning(
                "LIMIT_NO_FILL_ZERO_SIZE id=%s available=%.8f remaining=%.4f "
                "(volume_scale=%.2f)", order.order_id, available_volume,
                order.remaining_size, self.volume_scale_factor,
            )
            return fills
        
        # For limit orders, fills happen AT the limit price or better (price improvement)
        # No adverse slippage for limit orders - they only get price improvement
        actual_price = intended_price
        slippage = 0.0
        
        fill = self._create_fill(
            order=order,
            fill_price=actual_price,
            fill_size=fill_size,
            fill_time=conditions.timestamp,
            fill_type=FillType.LIMIT,
            slippage=slippage,
            spread=conditions.spread
        )
        
        fills.append(fill)
        self._apply_fill(order, fill)
        
        return fills
    
    def _process_stop_order(self, order: Order, conditions: MarketConditions) -> List[Fill]:
        """Process STOP order - triggers when price crosses stop_price, then becomes MARKET."""
        return self._process_stop_generic(order, conditions, FillType.STOP)
    
    def _process_stop_loss_order(self, order: Order, conditions: MarketConditions) -> List[Fill]:
        """Process STOP_LOSS order - stop order to exit at loss threshold."""
        return self._process_stop_generic(order, conditions, FillType.STOP_LOSS)
    
    def _process_take_profit_order(self, order: Order, conditions: MarketConditions) -> List[Fill]:
        """
        Process TAKE_PROFIT order - LIMIT order to exit at profit target.
        
        Take profit is a LIMIT order, not a stop order!
        """
        fills = []
        
        if not conditions.candle:
            return fills
        
        # Check if take profit price is reachable in this candle
        ask_open = conditions.candle.get_bid_ask('open')[1]
        ask_low = conditions.candle.get_bid_ask('low')[1]
        bid_open = conditions.candle.get_bid_ask('open')[0]
        bid_high = conditions.candle.get_bid_ask('high')[0]
        
        if order.side == OrderSide.BUY:
            # Buy take profit (closing short) - fills when ASK <= tp_price
            can_fill = ask_low <= order.price
            intended_price = ask_open if ask_open <= order.price else order.price
        else:
            # Sell take profit (closing long) - fills when BID >= tp_price
            can_fill = bid_high >= order.price
            intended_price = bid_open if bid_open >= order.price else order.price
        
        self._logger.debug(
            "TP_CHECK id=%s side=%s target=%.3f ask_low=%.3f bid_high=%.3f reachable=%s intended=%.3f",
            order.order_id, order.side.value, order.price, ask_low, bid_high,
            can_fill, intended_price,
        )
        
        if not can_fill:
            return fills
        
        # Calculate available volume at or better than take profit price
        available_volume = self._calculate_available_volume_at_price(conditions, order)
        
        fill_size = self._determine_fill_size(order, available_volume)
        if fill_size <= 0:
            self._logger.warning(
                "TP_NO_FILL_ZERO_SIZE id=%s available=%.8f remaining=%.4f",
                order.order_id, available_volume, order.remaining_size,
            )
            return fills
        
        # Take profit fills at limit price or better (no adverse slippage)
        actual_price = intended_price
        slippage = 0.0
        
        fill = self._create_fill(
            order=order,
            fill_price=actual_price,
            fill_size=fill_size,
            fill_time=conditions.timestamp,
            fill_type=FillType.TAKE_PROFIT,
            slippage=slippage,
            spread=conditions.spread
        )
        
        fills.append(fill)
        self._apply_fill(order, fill)
        
        return fills
    
    def _process_stop_generic(self, order: Order, conditions: MarketConditions, fill_type: FillType) -> List[Fill]:
        """
        Generic stop order processing (STOP, STOP_LOSS).
        
        Critical logic:
        - Stop triggers when price crosses stop_price
        - Once triggered, becomes MARKET order
        """
        fills = []
        stop_price = order.stop_price or order.price
        
        if not conditions.candle:
            return fills
        
        # Check if stop was triggered in this candle
        triggered = False
        trigger_price = stop_price
        
        ask_open = conditions.candle.get_bid_ask('open')[1]
        ask_high = conditions.candle.get_bid_ask('high')[1]
        bid_open = conditions.candle.get_bid_ask('open')[0]
        bid_low = conditions.candle.get_bid_ask('low')[0]
        
        if order.side == OrderSide.BUY:
            # Buy stop triggers when ASK >= stop_price
            if ask_high >= stop_price:
                triggered = True
                trigger_price = ask_open if ask_open >= stop_price else stop_price
        else:
            # Sell stop triggers when BID <= stop_price
            if bid_low <= stop_price:
                triggered = True
                trigger_price = bid_open if bid_open <= stop_price else stop_price
        
        self._logger.debug(
            "STOP_CHECK id=%s type=%s side=%s stop=%.3f ask_high=%.3f bid_low=%.3f triggered=%s",
            order.order_id, fill_type.value, order.side.value, stop_price,
            ask_high, bid_low, triggered,
        )
        
        if not triggered:
            return fills
        
        # STOP ORDER TRIGGERED - convert to market
        self.order_manager.trigger_stop_order(order.order_id, trigger_price, conditions.timestamp)
        
        # Now process as market order but with gap consideration.
        # If the candle opened beyond the stop, use that worse open price.
        intended_price = trigger_price
        
        available_volume = self._calculate_available_volume(conditions, order.side)
        fill_size = self._determine_fill_size(order, available_volume)
        if fill_size <= 0:
            self._logger.warning(
                "STOP_NO_FILL_ZERO_SIZE id=%s available=%.8f remaining=%.4f",
                order.order_id, available_volume, order.remaining_size,
            )
            return fills
        
        # Apply slippage (typically worse for stop orders due to momentum)
        slippage_order = SlippageOrder(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side.value,
            order_type=order.order_type.value,
            size=fill_size,
            price=stop_price
        )
        
        slippage_conditions = SlippageMarketConditions(
            timestamp=conditions.timestamp,
            symbol=conditions.symbol,
            bid=conditions.bid,
            ask=conditions.ask,
            mid=conditions.mid,
            spread=conditions.spread,
            volume=self._effective_volume(conditions.volume),
            volatility=conditions.volatility,
            session=conditions.session,
            is_news_time=conditions.is_news_time,
            news_impact=conditions.news_impact,
            order_flow_imbalance=conditions.order_flow_imbalance,
            metadata={'order_size': fill_size, 'is_stop': True}
        )
        
        actual_price = self.slippage_model.apply_slippage(
            slippage_order, slippage_conditions, intended_price
        )
        slippage = abs(actual_price - intended_price)
        
        fill = self._create_fill(
            order=order,
            fill_price=actual_price,
            fill_size=fill_size,
            fill_time=conditions.timestamp,
            fill_type=fill_type,
            slippage=slippage,
            spread=conditions.spread
        )
        
        fills.append(fill)
        self._apply_fill(order, fill)
        
        return fills
    
    def _effective_volume(self, raw_volume: float) -> float:
        """Convert provider volume units into estimated executable lots."""
        if raw_volume <= 0:
            return 0.0
        return raw_volume * self.volume_scale_factor

    def _calculate_available_volume(self, conditions: MarketConditions, side: OrderSide) -> float:
        """Calculate available volume for filling in this candle."""
        if conditions.volume <= 0:
            return float('inf')  # No volume data = assume unlimited
        
        # We can participate up to max_participation_rate of effective volume.
        effective_volume = self._effective_volume(conditions.volume)
        return effective_volume * self.max_participation_rate
    
    def _calculate_available_volume_at_price(self, conditions: MarketConditions, order: Order) -> float:
        """Calculate volume available at or better than limit price."""
        # Simplified: assume uniform distribution, prorate by price penetration
        base_volume = self._calculate_available_volume(conditions, order.side)
        
        if conditions.candle:
            if order.side == OrderSide.BUY:
                _, ask_low = conditions.candle.get_bid_ask('low')
                _, ask_high = conditions.candle.get_bid_ask('high')
                if ask_high <= order.price:
                    return base_volume  # Entire candle below limit
                elif ask_low >= order.price:
                    return 0  # Entire candle above limit
                else:
                    # Partial - linear interpolation
                    penetration = (order.price - ask_low) / (ask_high - ask_low)
                    return base_volume * max(0, min(1, penetration))
            else:
                bid_low, _ = conditions.candle.get_bid_ask('low')
                bid_high, _ = conditions.candle.get_bid_ask('high')
                if bid_low >= order.price:
                    return base_volume
                elif bid_high <= order.price:
                    return 0
                else:
                    penetration = (bid_high - order.price) / (bid_high - bid_low)
                    return base_volume * max(0, min(1, penetration))
        
        return base_volume
    
    def _determine_fill_size(self, order: Order, available_volume: float) -> float:
        """Determine actual fill size considering partial fills."""
        remaining = order.remaining_size
        
        if not self.enable_partial_fills:
            # All or nothing
            fill_size = remaining if remaining <= available_volume else 0.0
            self._logger.debug(
                "FILL_SIZE id=%s remaining=%.4f available=%.8f all_or_nothing=%.4f",
                order.order_id, remaining, available_volume, fill_size,
            )
            return fill_size
        
        # Partial fill allowed
        fill_size = min(remaining, available_volume)
        
        # Round down to lot precision so the fill never exceeds the available
        # liquidity cap (0.01 lots is the standard MT5 minimum).
        lot_step = 0.01
        fill_size = math.floor((fill_size + 1e-12) / lot_step) * lot_step
        
        self._logger.debug(
            "FILL_SIZE id=%s remaining=%.4f available=%.8f raw=%.8f rounded=%.4f partial=%s",
            order.order_id, remaining, available_volume, min(remaining, available_volume),
            fill_size, fill_size < remaining,
        )
        
        return max(0.0, fill_size)
    
    def _create_fill(self, order: Order, fill_price: float, fill_size: float,
                     fill_time: datetime, fill_type: FillType,
                     slippage: float, spread: float) -> Fill:
        """Create a Fill record."""
        self._fill_id_counter += 1
        
        # Calculate commission
        context = TradeContext(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side.value,
            size=fill_size,
            price=fill_price,
            timestamp=fill_time,
            account_currency=self.contract_spec.margin_currency,
            is_entry=(order.order_type not in (OrderType.STOP_LOSS, OrderType.TAKE_PROFIT)),
            position_id=order.parent_order_id
        )
        commission_breakdown = self.commission_model.calculate_commission(context, self.contract_spec)
        
        fill = Fill(
            fill_id=f"FILL_{self._fill_id_counter:06d}",
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side.value,
            fill_price=fill_price,
            fill_size=fill_size,
            fill_time=fill_time,
            fill_type=fill_type,
            slippage=slippage,
            spread=spread,
            commission=commission_breakdown.total,
            metadata={
                "commission_breakdown": commission_breakdown.details,
                "order_type": order.order_type.value,
                "intended_price": fill_price - (slippage if order.side == OrderSide.BUY else -slippage)
            }
        )
        
        self.fills.append(fill)
        self._logger.debug(
            "FILL id=%s order=%s type=%s side=%s price=%.3f size=%.4f "
            "slippage=%.3f spread=%.3f commission=%.4f",
            fill.fill_id, fill.order_id, fill.fill_type.value, fill.side,
            fill.fill_price, fill.fill_size, fill.slippage, fill.spread,
            fill.commission,
        )
        
        # Callbacks
        if self.on_fill:
            self.on_fill(fill)
        
        return fill
    
    def _apply_fill(self, order: Order, fill: Fill):
        """Apply fill to order and update order manager."""
        success = self.order_manager.update_fill(
            order_id=order.order_id,
            fill_price=fill.fill_price,
            fill_size=fill.fill_size,
            fill_time=fill.fill_time
        )
        
        if success and self.on_order_filled:
            self.on_order_filled(order, fill)
        
        # If SL/TP filled, cancel the other one (normal case - position closed)
        # Conflict case (both hit same candle) is handled in _resolve_sl_tp_conflicts
        if fill.fill_type in (FillType.STOP_LOSS, FillType.TAKE_PROFIT) and order.parent_order_id:
            siblings = self.order_manager.get_orders_by_parent(order.parent_order_id)
            for sib in siblings:
                if sib.order_id != order.order_id and sib.is_active:
                    self.order_manager.cancel_order(sib.order_id)
    
    def get_fills(self, order_id: str = None, symbol: str = None) -> List[Fill]:
        """Get fill history, optionally filtered."""
        fills = self.fills
        if order_id:
            fills = [f for f in fills if f.order_id == order_id]
        if symbol:
            fills = [f for f in fills if f.symbol == symbol]
        return fills
    
    def clear_fills(self):
        """Clear fill history (for new backtest)."""
        self.fills.clear()
        self._fill_id_counter = 0


class TickFillEngine(FillEngine):
    """
    Tick-level fill engine for higher precision.
    
    Processes orders against tick data (bid/ask stream) instead of candles.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tick_buffer = deque(maxlen=10000)
    
    def process_tick(self, timestamp: datetime, bid: float, ask: float, 
                     volume: float = 0.0) -> List[Fill]:
        """Process orders against a single tick."""
        # Build minimal market conditions from tick
        conditions = MarketConditions(
            timestamp=timestamp,
            symbol=self.contract_spec.symbol,
            bid=bid,
            ask=ask,
            mid=(bid + ask) / 2,
            spread=ask - bid,
            high=max(bid, ask),
            low=min(bid, ask),
            volume=volume
        )
        
        # Process orders (similar to candle but with tick precision)
        fills = []
        open_orders = self.order_manager.get_open_orders(self.contract_spec.symbol)
        
        for order in open_orders:
            if order.order_type == OrderType.MARKET:
                # Market orders fill immediately at current bid/ask
                pass  # Implementation similar to candle but simpler
        
        return fills


def create_fill_engine(order_manager: OrderManager, 
                       spread_model_type: str = "dynamic",
                       slippage_model_type: str = "volume",
                       commission_model_type: str = "mt5",
                       **kwargs) -> FillEngine:
    """Factory function to create fill engine with configured models."""
    from .spread_model import create_spread_model
    from .slippage_model import create_slippage_model
    from .commission_model import create_commission_model
    
    spread_model = create_spread_model(spread_model_type, **kwargs.get('spread_params', {}))
    slippage_model = create_slippage_model(slippage_model_type, **kwargs.get('slippage_params', {}))
    commission_model = create_commission_model(commission_model_type, **kwargs.get('commission_params', {}))
    
    return FillEngine(
        order_manager=order_manager,
        spread_model=spread_model,
        slippage_model=slippage_model,
        commission_model=commission_model,
        **kwargs.get('engine_params', {})
    )
