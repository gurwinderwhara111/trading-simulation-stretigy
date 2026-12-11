"""
Historical backtest runner for GOLD LAB.
Event-driven replay using MarketDataEngine, strategies, execution, and risk engines.
"""

from __future__ import annotations
import json
import pickle
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path
from collections import defaultdict

import pandas as pd

from core.market_data import MarketDataEngine
from core.clock import SimulatedClock
from core.event_engine import EventEngine, Event, EventType
from core.portfolio import Portfolio, Position, PositionSide
from execution.order_manager import Order, OrderSide, OrderType, OrderStatus
from execution.order_manager import OrderManager
from execution.fill_engine import FillEngine, FillType
from execution.spread_model import HistoricalSpreadModel
from execution.slippage_model import VolumeSlippageModel
from execution.commission_model import PerLotCommissionModel
from risk.risk_manager import RiskManager, RiskViolation, RiskViolationType
from risk.position_sizing import FixedRiskSizer
from strategies.base_strategy import BaseStrategy, Signal, SignalType
from strategies.ema_chop_strategy import EMAChopStrategy, create_ema_chop_strategy
from strategies.support_resistance_strategy import create_support_resistance_strategy
from strategies.vwap_strategy import create_vwap_strategy
from strategies.ema9_20_chop_strategy import create_ema9_20_chop_strategy
from strategies.ema_rsi_pullback_strategy import create_ema_rsi_pullback_strategy
from config.settings import load_settings
from core.debug_logger import get_logger


@dataclass
class TradeRecord:
    """Complete record of a closed trade."""
    trade_id: str
    symbol: str
    side: str  # LONG/SHORT
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    size: float  # lots
    stop_loss: float
    take_profit: float
    gross_pnl: float  # Before commission
    commission: float
    net_pnl: float
    pnl_pips: float
    duration_minutes: int
    exit_reason: str  # TP, SL, CHOP_EXHAUSTION, EMA20_CLOSE, MANUAL
    mae: float  # Maximum adverse excursion
    mfe: float  # Maximum favorable excursion
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BacktestResult:
    """Complete backtest results."""
    # Config
    symbol: str
    timeframe: str
    start_date: datetime
    end_date: datetime
    initial_balance: float
    
    # Performance
    final_balance: float
    total_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    gross_profit: float
    gross_loss: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    avg_win_pips: float
    avg_loss_pips: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    
    # Risk
    max_drawdown_pct: float
    max_drawdown_usd: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    
    # Trade details
    trades: List[TradeRecord] = field(default_factory=list)
    
    # Equity curve (timestamp, equity)
    equity_curve: List[Tuple[datetime, float]] = field(default_factory=list)
    
    # Daily PnL
    daily_pnl: Dict[str, float] = field(default_factory=dict)
    
    # Metadata
    strategy_name: str = ""
    strategy_config: Dict[str, Any] = field(default_factory=dict)
    execution_config: Dict[str, Any] = field(default_factory=dict)
    risk_config: Dict[str, Any] = field(default_factory=dict)


class BacktestRunner:
    """
    Event-driven historical backtest runner.
    
    Architecture:
    - MarketDataEngine provides candle-by-candle replay
    - SimulatedClock controls time progression
    - EventEngine coordinates all components
    - Strategy generates signals
    - OrderManager handles order lifecycle
    - FillEngine simulates realistic execution
    - RiskManager enforces risk limits
    - Portfolio tracks positions and equity
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        settings_path: Optional[str] = None,
    ):
        self.config = config or {}
        self.settings = load_settings(settings_path) if settings_path else load_settings()
        self.debug_enabled = bool(self.config.get("debug", False))
        self._logger = get_logger("backtest.runner")
        
        # Components (initialized in run())
        self.market_data: Optional[MarketDataEngine] = None
        self.clock: Optional[SimulatedClock] = None
        self.event_engine: Optional[EventEngine] = None
        self.portfolio: Optional[Portfolio] = None
        self.order_manager: Optional[OrderManager] = None
        self.fill_engine: Optional[FillEngine] = None
        self.risk_manager: Optional[RiskManager] = None
        self.strategy: Optional[BaseStrategy] = None
        self.spread_model: Optional[HistoricalSpreadModel] = None
        self.slippage_model: Optional[VolumeSlippageModel] = None
        self.commission_model: Optional[PerLotCommissionModel] = None
        
        # State
        self._trades: List[TradeRecord] = []
        self._equity_curve: List[Tuple[datetime, float]] = []
        self._daily_pnl: Dict[str, float] = defaultdict(float)
        self._open_trade_state: Dict[str, Dict] = {}  # position_id -> trade tracking
        self._current_candle: Optional[Any] = None
        self._is_running = False
        self._progress_callback: Optional[Callable[[int, int], None]] = None
        
        # Statistics
        self._total_candles = 0
        self._processed_candles = 0
        self._signals_generated = 0
        self._orders_submitted = 0
        self._orders_filled = 0
        self._orders_rejected = 0
    
    def set_progress_callback(self, callback: Callable[[int, int], None]) -> None:
        """Set callback for progress updates: callback(current, total)."""
        self._progress_callback = callback
    
    def run(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        speed: str = "max",
    ) -> BacktestResult:
        """
        Run the backtest.
        
        Args:
            start_date: Start date (None = earliest available)
            end_date: End date (None = latest available)
            speed: Replay speed - "1x", "10x", "100x", "1000x", "max"
            
        Returns:
            BacktestResult with complete performance metrics
        """
        self._initialize_components()
        self._setup_event_handlers()
        
        # Set date range
        if start_date:
            self.market_data.seek_to_date(start_date)
        if end_date:
            self.market_data.set_end_date(end_date)
        
        self._total_candles = self._calculate_replay_candle_count(start_date, end_date)
        self._processed_candles = 0
        
        # Configure clock with initial time from market data
        if self.market_data._data is not None and len(self.market_data._data) > 0:
            first_time = self.market_data._data.index[0]
            self.clock = SimulatedClock(initial_time=first_time)
        self.clock.set_speed(speed)
        self.clock.start()
        
        self._is_running = True
        self._log(f"Starting backtest: {self._total_candles} candles, speed={speed}")
        
        # Main replay loop
        try:
            while self._is_running and not self.market_data.is_finished:
                # Get next candle
                candle_data = self.market_data.step()
                if candle_data is None:
                    break
                
                self._current_candle = candle_data
                self._processed_candles += 1
                
                # Advance clock
                self.clock.step(candle_data.timestamp)
                
                # Execute orders that were already active before this candle.
                # Signals generated from this candle's close are submitted after
                # this phase, so they can only execute on the next candle.
                self._update_portfolio_prices(candle_data)
                
                # Emit the closed candle to the strategy.
                self._emit_candle_event(candle_data)
                
                # Process signal/order events synchronously.
                self.event_engine.process_queue()
                
                # Record equity curve
                self._equity_curve.append((candle_data.timestamp, self.portfolio.equity))
                
                # Update daily PnL
                self._update_daily_pnl(candle_data.timestamp)
                
                # Progress callback
                if self._progress_callback and self._processed_candles % 100 == 0:
                    self._progress_callback(self._processed_candles, self._total_candles)
                
                # Check risk limits
                self._check_risk_limits()
            
            # Close any remaining positions at end
            self._close_all_positions("BACKTEST_END")
            
            self._log(
                f"Backtest complete: {len(self._trades)} trades | "
                f"candles={self._processed_candles}/{self._total_candles} | "
                f"signals={self._signals_generated} | "
                f"orders submitted={self._orders_submitted} filled={self._orders_filled} "
                f"rejected={self._orders_rejected} | "
                f"balance=${self.portfolio.balance:.2f} equity=${self.portfolio.equity:.2f}"
            )
            
        except Exception as e:
            self._log(f"Backtest error: {e}", "ERROR")
            raise
        finally:
            self._is_running = False
            self.clock.finish()
        
        return self._generate_result()

    def _calculate_replay_candle_count(
        self,
        start_date: Optional[datetime],
        end_date: Optional[datetime],
    ) -> int:
        """Count candles in the inclusive replay range."""
        if self.market_data is None or self.market_data._data is None:
            return 0

        index = self.market_data._data.index
        mask = pd.Series(True, index=index)
        if start_date is not None:
            start_ts = pd.Timestamp(start_date)
            start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
            mask &= index >= start_ts
        if end_date is not None:
            end_ts = pd.Timestamp(end_date)
            end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
            mask &= index <= end_ts
        return int(mask.sum())
    
    def _initialize_components(self) -> None:
        """Initialize all backtest components."""
        # Market data
        config_path = self.config.get("config_path", "config/settings.yaml")
        self.market_data = MarketDataEngine(config_path)
        self.market_data.load_data()
        
        # Clock
        self.clock = SimulatedClock()
        
        # Event engine (replay mode = synchronous)
        self.event_engine = EventEngine(live_mode=False)
        
        # Portfolio
        self.portfolio = Portfolio(
            initial_balance=self.settings.simulation.initial_balance,
            commission_per_lot=self.settings.simulation.commission_per_lot,
        )
        
        # Execution models
        # Build spread data from market data (after load_data, _data is populated)
        spread_data = {}
        if self.market_data._data is not None:
            for _, row in self.market_data._data.iterrows():
                ts = row.name
                if hasattr(ts, 'to_pydatetime'):
                    ts = ts.to_pydatetime()
                spread_data[ts] = row['spread']
        self.spread_model = HistoricalSpreadModel(spread_data)
        self.slippage_model = VolumeSlippageModel()
        self.commission_model = PerLotCommissionModel(
            commission_per_lot=self.settings.simulation.commission_per_lot,
            per_side=True,
        )
        
        # Order manager
        self.order_manager = OrderManager()
        
        # Fill engine
        from execution.commission_model import DEFAULT_XAUUSD_SPEC
        self.fill_engine = FillEngine(
            order_manager=self.order_manager,
            spread_model=self.spread_model,
            slippage_model=self.slippage_model,
            commission_model=self.commission_model,
            contract_spec=DEFAULT_XAUUSD_SPEC,
            volume_scale_factor=self.settings.simulation.volume_scale_factor,
            market_fill_at_open=True,
        )
        self._logger.info(
            "EXECUTION_CONFIG volume_scale_factor=%.2f max_participation=%.3f "
            "market_fill_at_open=%s",
            self.settings.simulation.volume_scale_factor,
            self.fill_engine.max_participation_rate,
            self.fill_engine.market_fill_at_open,
        )
        # Set callback for order fills - wrap to match fill engine signature (order, fill)
        def _on_fill_engine_order_filled(order, fill):
            # Create a synthetic event for the existing handler
            from core.event_engine import Event, EventType
            event = Event(event_type=EventType.ORDER_FILLED, data={"order": order, "fill": fill})
            self._on_order_filled(event)
        self.fill_engine.on_order_filled = _on_fill_engine_order_filled
        
        # Risk manager
        risk_config_path = self.config.get("config_path", "GOLD_LAB/config/settings.yaml").replace("settings.yaml", "risk.yaml")
        self.risk_manager = RiskManager(risk_config_path)
        
        # Position sizer
        self.position_sizer = FixedRiskSizer(self.risk_manager.config)
        
        # Strategy
        strategy_config = self.config.get("strategy", {}).copy()
        strategy_config["debug"] = self.debug_enabled
        strategy_key = strategy_config.get("strategy_type", "ema_chop")
        strategy_factories = {
            "ema_chop": create_ema_chop_strategy,
            "support_resistance": create_support_resistance_strategy,
            "vwap_mean_reversion": create_vwap_strategy,
            "ema9_20_chop": create_ema9_20_chop_strategy,
            "ema_rsi_pullback": create_ema_rsi_pullback_strategy,
        }
        if strategy_key not in strategy_factories:
            raise ValueError(
                f"Unknown strategy '{strategy_key}'. Available: {sorted(strategy_factories)}"
            )
        self._logger.debug("STRATEGY_CONFIG keys=%s fixed_lot_size=%s", list(strategy_config.keys()), strategy_config.get("fixed_lot_size"))
        self.strategy = strategy_factories[strategy_key](
            event_engine=self.event_engine,
            portfolio=self.portfolio,
            config=strategy_config,
        )
        self._logger.info(
            "STRATEGY_STARTED key=%s name=%s symbol=%s timeframe=%s",
            strategy_key, self.strategy.name, self.settings.simulation.symbol, "M5",
        )
        self.strategy.start()
    
    def _setup_event_handlers(self) -> None:
        """Connect event handlers between components."""
        # Strategy signals -> Order manager
        self.event_engine.register_handler(EventType.SIGNAL, self._on_signal)
        
        # Order fills -> Trade tracking
        self.event_engine.register_handler(EventType.ORDER_FILLED, self._on_order_filled)
        
        # Position events -> Strategy
        self.event_engine.register_handler(EventType.POSITION_OPENED, self._on_position_opened)
        self.event_engine.register_handler(EventType.POSITION_CLOSED, self._on_position_closed)
        
        # Risk checks
        self.event_engine.register_handler(EventType.RISK_CHECK, self._on_risk_check)
    
    def _emit_candle_event(self, candle_data) -> None:
        """Emit candle closed event for strategy."""
        from strategies.base_strategy import Candle
        
        candle = Candle(
            timestamp=candle_data.timestamp,
            open=candle_data.mid_open,
            high=candle_data.mid_high,
            low=candle_data.mid_low,
            close=candle_data.mid_close,
            volume=candle_data.volume,
            symbol=self.settings.simulation.symbol,
            timeframe="M5",
            bid_open=candle_data.bid_open,
            bid_high=candle_data.bid_high,
            bid_low=candle_data.bid_low,
            bid_close=candle_data.bid_close,
            ask_open=candle_data.ask_open,
            ask_high=candle_data.ask_high,
            ask_low=candle_data.ask_low,
            ask_close=candle_data.ask_close,
            spread=candle_data.spread,
        )
        
        event = Event(
            event_type=EventType.CANDLE_CLOSED,
            data={"candle": candle},
            timestamp=candle_data.timestamp,
            source="MarketDataEngine"
        )
        self.event_engine.emit(event)
    
    def _update_portfolio_prices(self, candle_data) -> None:
        """Update portfolio with current bid/ask prices."""
        from execution.fill_engine import CandleData as FillCandleData
        from datetime import datetime
        
        bid = candle_data.bid_close
        ask = candle_data.ask_close
        self._logger.debug(
            "CANDLE ts=%s bid=%.3f/%.3f/%.3f/%.3f ask=%.3f/%.3f/%.3f/%.3f "
            "mid=%.3f spread=%.3f volume_raw=%.6f equity=%.2f",
            candle_data.timestamp,
            candle_data.bid_open, candle_data.bid_high,
            candle_data.bid_low, candle_data.bid_close,
            candle_data.ask_open, candle_data.ask_high,
            candle_data.ask_low, candle_data.ask_close,
            candle_data.mid_close, candle_data.spread, candle_data.volume,
            self.portfolio.equity,
        )
        
        # Track excursion using executable bid/ask extremes.
        for position in self.portfolio.open_positions:
            trade_info = self._open_trade_state.get(position.position_id)
            if not trade_info:
                continue
            if position.side == PositionSide.LONG:
                trade_info["max_favorable"] = max(
                    trade_info["max_favorable"], candle_data.bid_high
                )
                trade_info["max_adverse"] = min(
                    trade_info["max_adverse"], candle_data.bid_low
                )
            else:
                trade_info["max_favorable"] = min(
                    trade_info["max_favorable"], candle_data.ask_low
                )
                trade_info["max_adverse"] = max(
                    trade_info["max_adverse"], candle_data.ask_high
                )
        
        self.portfolio.update_prices(bid, ask, self.settings.simulation.symbol)
        
        # Create FillEngine CandleData
        fill_candle = FillCandleData(
            timestamp=candle_data.timestamp.to_pydatetime() if hasattr(candle_data.timestamp, 'to_pydatetime') else candle_data.timestamp,
            open=candle_data.mid_open,
            high=candle_data.mid_high,
            low=candle_data.mid_low,
            close=candle_data.mid_close,
            volume=candle_data.volume,
            bid_open=candle_data.bid_open,
            bid_high=candle_data.bid_high,
            bid_low=candle_data.bid_low,
            bid_close=candle_data.bid_close,
            ask_open=candle_data.ask_open,
            ask_high=candle_data.ask_high,
            ask_low=candle_data.ask_low,
            ask_close=candle_data.ask_close,
            spread=candle_data.spread,
        )
        
        # Process fills with current prices
        self.fill_engine.process_orders(fill_candle)
    
    def _update_daily_pnl(self, timestamp: datetime) -> None:
        """Track daily PnL."""
        date_key = timestamp.date().isoformat()
        # This is a simplified daily PnL tracking
        pass
    
    def _check_risk_limits(self) -> None:
        """Check portfolio risk limits."""
        violations = self.risk_manager.check_portfolio(self.portfolio)
        for violation in violations:
            if violation.severity == "CRITICAL":
                self._log(f"CRITICAL RISK VIOLATION: {violation.message}", "ERROR")
                # Could stop backtest here
    
    def _on_signal(self, event: Event) -> None:
        """Convert a strategy signal into a risk-checked order."""
        signal = event.data.get("signal")
        if not signal:
            return
        
        self._signals_generated += 1
        entry_price_str = (
            f"{signal.entry_price:.3f}" if signal.entry_price is not None else "MARKET"
        )
        self._logger.info(
            "SIGNAL #%d type=%s entry=%s SL=%s TP=%s size=%s reason=%s",
            self._signals_generated, signal.signal_type.value, entry_price_str,
            signal.stop_loss, signal.take_profit, signal.size, signal.reason,
        )
        self._logger.debug(
            "SIGNAL_DETAIL signal_id=%s strategy=%s metadata=%s",
            signal.signal_id, signal.strategy_name, signal.metadata,
        )
        
        is_entry_signal = signal.signal_type in (SignalType.BUY, SignalType.SELL)
        is_close_signal = signal.signal_type in (
            SignalType.CLOSE_LONG, SignalType.CLOSE_SHORT, SignalType.CLOSE_ALL,
        )
        
        if is_close_signal:
            self._submit_exit_orders(signal)
            return
        if not is_entry_signal:
            self._logger.warning(
                "SIGNAL_UNSUPPORTED type=%s reason=%s", signal.signal_type.value, signal.reason
            )
            return
        
        side = OrderSide.BUY if signal.signal_type == SignalType.BUY else OrderSide.SELL
        risk_entry_price = signal.entry_price

        # Reject internally inconsistent signals: for a BUY the stop must sit
        # below and the target above the intended entry (vice-versa for SELL).
        # Otherwise a wrong-side take-profit can "fill" at a loss.
        if risk_entry_price:
            if side == OrderSide.BUY:
                bad_sl = signal.stop_loss is not None and signal.stop_loss >= risk_entry_price
                bad_tp = signal.take_profit is not None and signal.take_profit <= risk_entry_price
            else:
                bad_sl = signal.stop_loss is not None and signal.stop_loss <= risk_entry_price
                bad_tp = signal.take_profit is not None and signal.take_profit >= risk_entry_price
            if bad_sl or bad_tp:
                self._logger.warning(
                    "SIGNAL_REJECTED reason=invalid_sl_tp side=%s entry=%.3f SL=%s TP=%s",
                    side.value, risk_entry_price, signal.stop_loss, signal.take_profit,
                )
                return

        size = signal.size
        # A size explicitly set by the strategy is honoured by the risk
        # manager (still clamped by lot-size and open-risk limits). If the
        # strategy did not set one, the risk manager's sizer decides.
        size_explicit = size is not None
        if size is None and signal.stop_loss and risk_entry_price:
            size = self.position_sizer.calculate_size(
                equity=self.portfolio.equity,
                risk_pct=self.settings.risk.risk_per_trade_pct,
                entry_price=risk_entry_price,
                stop_loss=signal.stop_loss,
                symbol=signal.symbol,
                portfolio=self.portfolio,
            )
        
        if size is None or size <= 0:
            self._logger.warning(
                "SIGNAL_REJECTED reason=invalid_size size=%s", size
            )
            return
        
        metadata = dict(signal.metadata or {})
        metadata.update({
            "signal_id": signal.signal_id,
            "strategy": signal.strategy_name,
            "reason": signal.reason,
            "signal_type": signal.signal_type.value,
        })
        order = Order(
            symbol=signal.symbol,
            side=side,
            order_type=OrderType.MARKET,
            size=size,
            price=None,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            metadata=metadata,
        )
        
        approved, reason, adjusted_size = self._check_order_risk(
            order, risk_entry_price, current_time=self._candle_datetime(),
            requested_size=size if size_explicit else None
        )
        self._logger.info(
            "RISK_DECISION approved=%s reason=%s requested_size=%.4f adjusted_size=%.4f",
            approved, reason, size, adjusted_size,
        )
        if not approved:
            self._orders_rejected += 1
            return
        
        if adjusted_size != size:
            order.size = adjusted_size
            self._logger.info(
                "ORDER_SIZE_ADJUSTED original=%.4f adjusted=%.4f", size, adjusted_size
            )
        
        self._logger.info(
            "ORDER_SUBMIT id=%s side=%s type=%s size=%.4f entry_ref=%s SL=%s TP=%s",
            order.order_id, order.side.value, order.order_type.value, order.size,
            risk_entry_price, order.stop_loss, order.take_profit,
        )
        submitted = self.order_manager.submit_order(order)
        if submitted.status == OrderStatus.REJECTED:
            self._orders_rejected += 1
            self._logger.warning("ORDER_MANAGER_REJECTED id=%s", order.order_id)
            return
        self._orders_submitted += 1

    def _submit_exit_orders(self, signal) -> None:
        """Submit market exit orders for matching open positions."""
        positions = [
            position for position in self.portfolio.open_positions
            if position.symbol == signal.symbol
        ]
        if signal.signal_type == SignalType.CLOSE_LONG:
            positions = [p for p in positions if p.side == PositionSide.LONG]
        elif signal.signal_type == SignalType.CLOSE_SHORT:
            positions = [p for p in positions if p.side == PositionSide.SHORT]
        
        if not positions:
            self._logger.warning(
                "EXIT_SIGNAL_NO_POSITION type=%s symbol=%s", signal.signal_type.value, signal.symbol
            )
            return
        
        for position in positions:
            side = OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY
            metadata = dict(signal.metadata or {})
            metadata.update({
                "signal_id": signal.signal_id,
                "strategy": signal.strategy_name,
                "reason": signal.reason,
                "exit_reason": signal.reason,
                "position_id": position.position_id,
                "is_exit": True,
            })
            order = Order(
                symbol=position.symbol,
                side=side,
                order_type=OrderType.MARKET,
                size=position.size,
                price=None,
                metadata=metadata,
            )
            self._logger.info(
                "EXIT_ORDER_SUBMIT id=%s position=%s side=%s size=%.4f reason=%s",
                order.order_id, position.position_id, side.value, order.size, signal.reason,
            )
            self.order_manager.submit_order(order)
            self._orders_submitted += 1

    def _candle_datetime(self) -> Optional[datetime]:
        """Current candle timestamp as a plain datetime (simulated time)."""
        if self._current_candle is None:
            return None
        ts = self._current_candle.timestamp
        return ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts

    def _check_order_risk(self, order: Order, risk_entry_price: Optional[float],
                          current_time: Optional[datetime] = None,
                          requested_size: Optional[float] = None):
        """Run the RiskManager using adapter objects for its legacy API."""
        class RiskOrderAdapter:
            def __init__(self, order, entry_price):
                self.symbol = order.symbol
                self.direction = "buy" if order.side == OrderSide.BUY else "sell"
                self.entry_price = entry_price if entry_price is not None else 0.0
                self.stop_loss = order.stop_loss
                self.take_profit = order.take_profit
                self.size = order.size
                self.metadata = order.metadata or {}
        
        class RiskPositionAdapter:
            def __init__(self, position):
                self.symbol = position.symbol
                self.direction = "buy" if position.side == PositionSide.LONG else "sell"
                self.size = position.size
                self.entry_price = position.entry_price
                self.stop_loss = position.stop_loss
                self.current_price = position.current_price
                self.unrealized_pnl = position.unrealized_pnl
        
        class RiskPortfolioAdapter:
            def __init__(self, portfolio):
                self._real = portfolio
                self.equity = portfolio.equity
                self.balance = portfolio.balance
                self.peak_equity = portfolio.peak_equity
                self.daily_pnl = portfolio.daily_pnl
                self.consecutive_losses = getattr(portfolio, '_consecutive_losses', 0)
                self.total_trades = getattr(portfolio, '_total_trades', 0)
                self.winning_trades = getattr(portfolio, '_winning_trades', 0)
                self.open_positions = [RiskPositionAdapter(p) for p in portfolio.open_positions]

            def reset_consecutive_losses(self):
                """Write through to the real portfolio (adapter is ephemeral)."""
                self.consecutive_losses = 0
                try:
                    self._real._consecutive_losses = 0
                except Exception:
                    pass
        
        return self.risk_manager.check_new_order(
            RiskOrderAdapter(order, risk_entry_price),
            RiskPortfolioAdapter(self.portfolio),
            [],
            current_time=current_time,
            requested_size=requested_size,
        )
    
    def _on_order_filled(self, event: Event) -> None:
        """Handle an execution fill and update portfolio/trade state."""
        order = event.data.get("order")
        fill = event.data.get("fill")
        if not order:
            return
        
        self._orders_filled += 1
        fill_type = fill.fill_type if fill else FillType.MARKET
        metadata = order.metadata or {}
        is_exit = (
            fill_type in (FillType.STOP_LOSS, FillType.TAKE_PROFIT)
            or bool(metadata.get("is_exit"))
        )
        self._logger.info(
            "ORDER_FILL id=%s type=%s side=%s price=%.3f size=%.4f exit=%s",
            order.order_id, fill_type.value, order.side.value,
            getattr(fill, "fill_price", order.filled_price),
            getattr(fill, "fill_size", order.filled_size), is_exit,
        )
        
        if is_exit:
            self._close_position_from_fill(order, fill, metadata)
            return
        
        fill_size = getattr(fill, "fill_size", order.filled_size)
        if fill_size <= 0:
            self._logger.warning("ENTRY_FILL_ZERO_SIZE id=%s", order.order_id)
            return
        
        side = PositionSide.LONG if order.side == OrderSide.BUY else PositionSide.SHORT
        entry_px = order.filled_price
        sl = order.stop_loss
        tp = order.take_profit

        # A signal valid at candle close can still be invalid after the next-open
        # fill (e.g. price gapped through VWAP). A wrong-side TP would otherwise
        # trigger a fake "take profit" at a loss, so drop it.
        if tp is not None:
            if side == PositionSide.LONG and tp <= entry_px:
                self._logger.warning(
                    "INVALID_TP_DROPPED id=%s side=LONG entry=%.3f TP=%.3f",
                    order.order_id, entry_px, tp,
                )
                tp = None
            elif side == PositionSide.SHORT and tp >= entry_px:
                self._logger.warning(
                    "INVALID_TP_DROPPED id=%s side=SHORT entry=%.3f TP=%.3f",
                    order.order_id, entry_px, tp,
                )
                tp = None

        try:
            position = self.portfolio.open_position(
                symbol=order.symbol,
                side=side,
                size=fill_size,
                entry_price=order.filled_price,
                stop_loss=sl,
                take_profit=tp,
                commission=getattr(fill, "commission", 0.0),
            )
        except Exception as exc:
            self._logger.exception(
                "POSITION_OPEN_FAILED order=%s symbol=%s size=%.4f error=%s",
                order.order_id, order.symbol, fill_size, exc,
            )
            return
        
        position_id = position.position_id
        # Anchor the position to simulated time (portfolio defaults to wall clock).
        position.opened_at = order.filled_at or self._candle_datetime() or position.opened_at
        self._open_trade_state[position_id] = {
            "entry_time": order.filled_at or position.opened_at,
            "entry_price": order.filled_price,
            "side": "LONG" if side == PositionSide.LONG else "SHORT",
            "size": fill_size,
            "stop_loss": sl,
            "take_profit": tp,
            "max_favorable": order.filled_price,
            "max_adverse": order.filled_price,
            "metadata": dict(metadata),
            "entry_order_id": order.order_id,
        }
        self._logger.info(
            "POSITION_OPENED id=%s side=%s size=%.4f entry=%.3f SL=%s TP=%s equity=%.2f",
            position_id, side.value, fill_size, order.filled_price,
            order.stop_loss, order.take_profit, self.portfolio.equity,
        )
        
        self._create_protective_orders(order, position)
        
        pos_event = Event(
            event_type=EventType.POSITION_OPENED,
            data={"position": position},
            timestamp=position.opened_at,
            source="BacktestRunner",
        )
        self.event_engine.emit(pos_event)
    
    def _create_protective_orders(self, entry_order: Order, position) -> None:
        """Attach real SL/TP orders to a newly opened position."""
        if not position.stop_loss and not position.take_profit:
            return
        
        exit_side = OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY
        common_metadata = {
            "position_id": position.position_id,
            "entry_order_id": entry_order.order_id,
            "is_exit": True,
            "protective": True,
        }
        
        if position.stop_loss:
            stop_order = Order(
                symbol=position.symbol,
                side=exit_side,
                order_type=OrderType.STOP_LOSS,
                size=position.size,
                price=position.stop_loss,
                stop_price=position.stop_loss,
                parent_order_id=entry_order.order_id,
                metadata={**common_metadata, "exit_reason": "SL"},
            )
            self.order_manager.submit_order(stop_order)
            self._orders_submitted += 1
            self._logger.info(
                "PROTECTIVE_SL_SUBMIT id=%s position=%s side=%s price=%.3f size=%.4f",
                stop_order.order_id, position.position_id, exit_side.value,
                position.stop_loss, position.size,
            )
        
        if position.take_profit:
            take_profit = Order(
                symbol=position.symbol,
                side=exit_side,
                order_type=OrderType.TAKE_PROFIT,
                size=position.size,
                price=position.take_profit,
                stop_price=position.take_profit,
                parent_order_id=entry_order.order_id,
                metadata={**common_metadata, "exit_reason": "TP"},
            )
            self.order_manager.submit_order(take_profit)
            self._orders_submitted += 1
            self._logger.info(
                "PROTECTIVE_TP_SUBMIT id=%s position=%s side=%s price=%.3f size=%.4f",
                take_profit.order_id, position.position_id, exit_side.value,
                position.take_profit, position.size,
            )
    
    def _close_position_from_fill(self, order: Order, fill, metadata: Dict) -> None:
        """Close the portfolio position associated with an exit fill."""
        position_id = metadata.get("position_id")
        position = self.portfolio.positions.get(position_id) if position_id else None
        if position is None:
            candidates = [
                candidate for candidate in self.portfolio.open_positions
                if candidate.symbol == order.symbol
                and (
                    (position is None)
                    or candidate.side == position.side
                )
            ]
            position = candidates[0] if candidates else None
        if position is None:
            self._logger.warning(
                "EXIT_FILL_NO_POSITION order=%s position_id=%s", order.order_id, position_id
            )
            return
        
        exit_price = getattr(fill, "fill_price", order.filled_price)
        exit_commission = getattr(fill, "commission", 0.0)
        exit_reason = metadata.get("exit_reason")
        if not exit_reason and fill is not None:
            exit_reason = (
                "SL" if fill.fill_type == FillType.STOP_LOSS
                else "TP" if fill.fill_type == FillType.TAKE_PROFIT
                else "MARKET_EXIT"
            )
        
        trade_info = self._open_trade_state.get(position.position_id)
        if trade_info is not None:
            trade_info["metadata"]["exit_reason"] = exit_reason
        
        try:
            closed_position = self.portfolio.close_position(
                position.position_id,
                exit_price=exit_price,
                commission=exit_commission,
            )
            if fill is not None and getattr(fill, "fill_time", None) is not None:
                closed_position.closed_at = fill.fill_time
        except Exception as exc:
            self._logger.exception(
                "POSITION_CLOSE_FAILED position=%s price=%.3f error=%s",
                position.position_id, exit_price, exc,
            )
            return
        
        self._logger.info(
            "POSITION_CLOSED id=%s side=%s entry=%.3f exit=%.3f reason=%s "
            "gross=%.2f commission=%.2f net=%.2f equity=%.2f",
            closed_position.position_id, closed_position.side.value,
            closed_position.entry_price, closed_position.current_price,
            exit_reason, closed_position.realized_pnl, closed_position.commission,
            closed_position.realized_pnl - closed_position.commission,
            self.portfolio.equity,
        )
        
        # A strategy exit must cancel any still-active protective orders.
        for sibling in self.order_manager.get_orders_by_parent(
            trade_info.get("entry_order_id", "") if trade_info else ""
        ):
            if sibling.is_active:
                self.order_manager.cancel_order(sibling.order_id)
        
        close_event = Event(
            event_type=EventType.POSITION_CLOSED,
            data={"position": closed_position},
            timestamp=closed_position.closed_at,
            source="BacktestRunner",
        )
        self.event_engine.emit(close_event)
    
    def _on_position_opened(self, event: Event) -> None:
        """Track position opened."""
        position = event.data.get("position")
        if position and position.position_id in self._open_trade_state:
            trade_info = self._open_trade_state[position.position_id]
            # Keep the simulated fill time; only fall back to the position
            # timestamp if it was not already recorded at fill time.
            if not trade_info.get("entry_time"):
                trade_info["entry_time"] = position.opened_at
    
    def _on_position_closed(self, event: Event) -> None:
        """Record completed trade."""
        position = event.data.get("position")
        if not position:
            return
        
        trade_info = self._open_trade_state.pop(position.position_id, None)
        if not trade_info:
            return
        
        # Calculate trade metrics
        entry_price = trade_info["entry_price"]
        exit_price = position.current_price
        size = trade_info["size"]
        side = trade_info["side"]
        
        if position.contract_spec:
            pip_size = 10 ** (-position.contract_spec.digits)
            if side == "LONG":
                pnl_pips = (exit_price - entry_price) / pip_size
            else:
                pnl_pips = (entry_price - exit_price) / pip_size
        else:
            pnl_pips = 0.0
        
        gross_pnl = position.realized_pnl
        commission = position.commission
        net_pnl = gross_pnl - commission
        
        # MAE/MFE
        max_fav = trade_info["max_favorable"]
        max_adv = trade_info["max_adverse"]
        if side == "LONG":
            mfe = (max_fav - entry_price) * size * 100.0  # Gold: $100 per $1 move per lot
            mae = (entry_price - max_adv) * size * 100.0
        else:
            mfe = (entry_price - max_fav) * size * 100.0
            mae = (max_adv - entry_price) * size * 100.0
        
        # Determine exit reason. Explicit fill metadata is authoritative,
        # especially for gap fills where the exit price is beyond the level.
        exit_reason = trade_info["metadata"].get("exit_reason", "UNKNOWN")
        if exit_reason == "UNKNOWN":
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
        
        trade = TradeRecord(
            trade_id=position.position_id,
            symbol=position.symbol,
            side=side,
            entry_time=trade_info["entry_time"],
            exit_time=position.closed_at or position.opened_at,
            entry_price=entry_price,
            exit_price=exit_price,
            size=size,
            stop_loss=trade_info["stop_loss"],
            take_profit=trade_info["take_profit"],
            gross_pnl=gross_pnl,
            commission=commission,
            net_pnl=net_pnl,
            pnl_pips=pnl_pips,
            duration_minutes=int(
                ((position.closed_at or position.opened_at) - trade_info["entry_time"]).total_seconds() / 60
            ),
            exit_reason=exit_reason,
            mae=mae,
            mfe=mfe,
            metadata=trade_info["metadata"],
        )
        
        self._trades.append(trade)
        trade_date = (trade.exit_time or trade.entry_time).date().isoformat()
        self._daily_pnl[trade_date] += trade.net_pnl
        self._logger.info(
            "TRADE_CLOSED id=%s side=%s entry=%.3f exit=%.3f size=%.4f "
            "gross=%.2f commission=%.2f net=%.2f reason=%s duration=%dm",
            trade.trade_id, trade.side, trade.entry_price, trade.exit_price,
            trade.size, trade.gross_pnl, trade.commission, trade.net_pnl,
            trade.exit_reason, trade.duration_minutes,
        )
        
        # Update strategy with trade result
        if hasattr(self.strategy, 'record_trade_result'):
            self.strategy.record_trade_result(net_pnl)
        
        # Update risk manager. Portfolio.close_position already updated the
        # consecutive win/loss counters, so avoid double-counting them here.
        self.risk_manager.on_trade_closed({
            "pnl": net_pnl,
            "side": side,
            "symbol": position.symbol,
        }, self.portfolio, update_counters=False)
    
    def _on_risk_check(self, event: Event) -> None:
        """Handle risk check events."""
        pass
    
    def _close_all_positions(self, reason: str) -> None:
        """Close all open positions at end of backtest."""
        prices = {self.settings.simulation.symbol: (
            self._current_candle.bid_close if self._current_candle else 0,
            self._current_candle.ask_close if self._current_candle else 0
        )}
        
        for position in list(self.portfolio.positions.values()):
            # Mark with exit reason
            if position.position_id in self._open_trade_state:
                self._open_trade_state[position.position_id]["metadata"]["exit_reason"] = reason
        
        closed_positions = self.portfolio.close_all_positions(prices)
        close_time = (
            self._current_candle.timestamp.to_pydatetime()
            if self._current_candle is not None and hasattr(self._current_candle.timestamp, "to_pydatetime")
            else datetime.now()
        )
        for closed_position in closed_positions:
            closed_position.closed_at = close_time
            self._logger.info(
                "POSITION_CLOSED id=%s side=%s exit=%.3f reason=%s equity=%.2f",
                closed_position.position_id, closed_position.side.value,
                closed_position.current_price, reason, self.portfolio.equity,
            )
            self.event_engine.emit(Event(
                event_type=EventType.POSITION_CLOSED,
                data={"position": closed_position},
                timestamp=close_time,
                source="BacktestRunner",
            ))
        self.order_manager.cancel_all_orders(self.settings.simulation.symbol)
    
    def _result_date_range(self):
        """Return the first and last timestamps actually replayed."""
        if self._equity_curve:
            return self._equity_curve[0][0], self._equity_curve[-1][0]
        md = self.market_data._data if self.market_data is not None else None
        if md is not None and len(md) > 0:
            return md.index[0], md.index[-1]
        return datetime.now(), datetime.now()

    def _generate_result(self) -> BacktestResult:
        """Generate comprehensive backtest result."""
        # Report the actual replay range, not the full source dataset.
        start_dt, end_dt = self._result_date_range()
        
        if not self._trades:
            return BacktestResult(
                symbol=self.settings.simulation.symbol,
                timeframe="M5",
                start_date=start_dt,
                end_date=end_dt,
                initial_balance=self.settings.simulation.initial_balance,
                final_balance=self.portfolio.equity,
                total_return_pct=0.0,
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate=0.0,
                gross_profit=0.0,
                gross_loss=0.0,
                profit_factor=0.0,
                avg_win=0.0,
                avg_loss=0.0,
                avg_win_pips=0.0,
                avg_loss_pips=0.0,
                max_consecutive_wins=0,
                max_consecutive_losses=0,
                max_drawdown_pct=self.portfolio.max_drawdown,
                max_drawdown_usd=0.0,
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                calmar_ratio=0.0,
                trades=[],
                equity_curve=self._equity_curve,
                daily_pnl=dict(self._daily_pnl),
                strategy_name=self.strategy.name if self.strategy else "Unknown",
                strategy_config=self.config.get("strategy", {}),
                execution_config={},
                risk_config=self.settings.risk,
            )
        
        # Calculate metrics
        winning = [t for t in self._trades if t.net_pnl > 0]
        losing = [t for t in self._trades if t.net_pnl <= 0]
        
        gross_profit = sum(t.net_pnl for t in winning)
        gross_loss = abs(sum(t.net_pnl for t in losing))
        
        # Consecutive wins/losses
        max_consec_wins = 0
        max_consec_losses = 0
        current_wins = 0
        current_losses = 0
        
        for t in self._trades:
            if t.net_pnl > 0:
                current_wins += 1
                current_losses = 0
                max_consec_wins = max(max_consec_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_consec_losses = max(max_consec_losses, current_losses)
        
        # Risk-adjusted metrics from daily equity returns. Annualising
        # per-trade returns over M5 bars (252*288) badly distorts results.
        import numpy as np
        sharpe = 0.0
        sortino = 0.0
        try:
            if self._equity_curve:
                eq = pd.Series(
                    [v for _, v in self._equity_curve],
                    index=pd.DatetimeIndex([ts for ts, _ in self._equity_curve]),
                )
                daily = eq.resample("1D").last().dropna()
                daily_ret = daily.pct_change().dropna()
                if len(daily_ret) > 1 and daily_ret.std() > 0:
                    sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252))
                downside = daily_ret[daily_ret < 0]
                if len(downside) > 1 and downside.std() > 0:
                    sortino = float(daily_ret.mean() / downside.std() * np.sqrt(252))
        except Exception:
            sharpe = 0.0
            sortino = 0.0
        
        # Calmar ratio
        total_return = (self.portfolio.equity - self.settings.simulation.initial_balance) / self.settings.simulation.initial_balance
        calmar = total_return / (self.portfolio.max_drawdown / 100) if self.portfolio.max_drawdown > 0 else 0
        
        start_dt, end_dt = self._result_date_range()
        
        return BacktestResult(
            symbol=self.settings.simulation.symbol,
            timeframe="M5",
            start_date=start_dt,
            end_date=end_dt,
            initial_balance=self.settings.simulation.initial_balance,
            final_balance=self.portfolio.equity,
            total_return_pct=total_return * 100,
            total_trades=len(self._trades),
            winning_trades=len(winning),
            losing_trades=len(losing),
            win_rate=len(winning) / len(self._trades) * 100 if self._trades else 0,
            gross_profit=gross_profit,
            gross_loss=gross_loss,
            profit_factor=gross_profit / gross_loss if gross_loss > 0 else float('inf'),
            avg_win=gross_profit / len(winning) if winning else 0,
            avg_loss=gross_loss / len(losing) if losing else 0,
            avg_win_pips=sum(t.pnl_pips for t in winning) / len(winning) if winning else 0,
            avg_loss_pips=sum(t.pnl_pips for t in losing) / len(losing) if losing else 0,
            max_consecutive_wins=max_consec_wins,
            max_consecutive_losses=max_consec_losses,
            max_drawdown_pct=self.portfolio.max_drawdown,
            max_drawdown_usd=self.settings.simulation.initial_balance * self.portfolio.max_drawdown / 100,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            trades=self._trades,
            equity_curve=self._equity_curve,
            daily_pnl=dict(self._daily_pnl),
            strategy_name=self.strategy.name if self.strategy else "Unknown",
            strategy_config=self.config.get("strategy", {}),
            execution_config={},
            risk_config=self.settings.risk,
        )
    
    def _log(self, message: str, level: str = "INFO") -> None:
        """Log a runner message through the central logger."""
        log_method = {
            "DEBUG": self._logger.debug,
            "INFO": self._logger.info,
            "WARNING": self._logger.warning,
            "ERROR": self._logger.error,
        }.get(level.upper(), self._logger.info)
        log_method(message)


def run_backtest(
    config: Optional[Dict[str, Any]] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    speed: str = "max",
    save_path: Optional[str] = None,
    config_path: str = "GOLD_LAB/config/settings.yaml",
) -> BacktestResult:
    """Convenience function to run a backtest."""
    if config is None:
        config = {}
    config["config_path"] = config_path
    runner = BacktestRunner(config=config, settings_path=config_path)
    result = runner.run(start_date=start_date, end_date=end_date, speed=speed)
    
    if save_path:
        save_result(result, save_path)
    
    return result


def save_result(result: BacktestResult, path: str) -> None:
    """Save backtest result to file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to serializable dict
    data = asdict(result)
    
    # Convert datetime objects to ISO strings
    def convert(obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, (list, tuple)):
            return [convert(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj
    
    data = convert(data)
    
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Results saved to {path}")


def load_result(path: str) -> BacktestResult:
    """Load backtest result from file."""
    with open(path, 'r') as f:
        data = json.load(f)
    
    # Convert ISO strings back to datetime
    def convert(obj):
        if isinstance(obj, str):
            try:
                return datetime.fromisoformat(obj)
            except ValueError:
                return obj
        elif isinstance(obj, list):
            return [convert(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj
    
    data = convert(data)
    
    # Reconstruct TradeRecord objects
    trades = []
    for t in data.get("trades", []):
        trades.append(TradeRecord(**t))
    data["trades"] = trades
    
    return BacktestResult(**data)