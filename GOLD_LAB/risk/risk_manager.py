"""
Risk Manager - Enforces risk limits and portfolio protection rules.
"""

from dataclasses import dataclass, field
from datetime import datetime, time
from enum import Enum
from typing import List, Optional, Dict, Any
import yaml
from pathlib import Path

from .position_sizing import (
    BasePositionSizer,
    FixedRiskSizer,
    PositionSizerConfig,
    create_sizer
)


class RiskViolationType(Enum):
    """Types of risk violations."""
    PER_TRADE_RISK = "per_trade_risk"
    DAILY_LOSS_LIMIT = "daily_loss_limit"
    MAX_POSITIONS = "max_positions"
    MAX_OPEN_RISK = "max_open_risk"
    MAX_CONSECUTIVE_LOSSES = "max_consecutive_losses"
    MAX_DRAWDOWN = "max_drawdown"
    TRADING_HOURS = "trading_hours"
    NEWS_FILTER = "news_filter"
    MIN_LOT_SIZE = "min_lot_size"
    MAX_LOT_SIZE = "max_lot_size"


@dataclass
class RiskViolation:
    """Represents a risk limit violation."""
    violation_type: RiskViolationType
    message: str
    current_value: float
    limit_value: float
    severity: str = "error"  # "error", "warning"


@dataclass
class Order:
    """Represents a trading order."""
    symbol: str
    direction: str  # "buy" or "sell"
    entry_price: float
    stop_loss: float
    take_profit: Optional[float] = None
    size: float = 0.0
    timestamp: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Position:
    """Represents an open position."""
    symbol: str
    direction: str
    size: float
    entry_price: float
    stop_loss: float
    current_price: float
    unrealized_pnl: float = 0.0
    timestamp: Optional[datetime] = None


@dataclass
class Portfolio:
    """Represents the current portfolio state."""
    equity: float
    balance: float
    open_positions: List[Position] = field(default_factory=list)
    daily_pnl: float = 0.0
    peak_equity: float = 0.0
    consecutive_losses: int = 0
    total_trades: int = 0
    winning_trades: int = 0


@dataclass
class TradeResult:
    """Result of a closed trade."""
    symbol: str
    direction: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    timestamp: datetime
    duration_seconds: float


class TradingSession:
    """Trading session definitions."""
    SESSIONS = {
        "London": (time(8, 0), time(17, 0)),      # 08:00-17:00 UTC
        "NewYork": (time(13, 0), time(22, 0)),    # 13:00-22:00 UTC
        "Overlap": (time(13, 0), time(17, 0)),    # 13:00-17:00 UTC
        "Asian": (time(0, 0), time(9, 0)),        # 00:00-09:00 UTC
    }

    @classmethod
    def is_session_active(cls, session_name: str, check_time: Optional[datetime] = None) -> bool:
        """Check if a trading session is currently active."""
        if session_name not in cls.SESSIONS:
            return False
        if check_time is None:
            check_time = datetime.now()
        start, end = cls.SESSIONS[session_name]
        current_time = check_time.time()
        return start <= current_time <= end

    @classmethod
    def is_any_session_active(cls, sessions: List[str], check_time: Optional[datetime] = None) -> bool:
        """Check if any of the allowed sessions are active."""
        return any(cls.is_session_active(s, check_time) for s in sessions)


class RiskManager:
    """
    Risk Manager enforcing all risk limits and portfolio protection rules.
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize RiskManager with configuration.

        Args:
            config_path: Path to risk.yaml config file. If None, uses defaults.
        """
        self.config = self._load_config(config_path)
        self._setup_sizer()
        self._reset_daily_state()

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load risk configuration from YAML file."""
        defaults = {
            'risk_per_trade_pct': 0.5,
            'daily_loss_limit_pct': 2.0,
            'max_positions': 3,
            'max_open_risk_pct': 5.0,
            'max_consecutive_losses': 5,
            'max_drawdown_pct': 10.0,
            'max_lot_size': 10.0,
            'min_lot_size': 0.01,
            'lot_step': 0.01,
            'trading_sessions': ["London", "NewYork", "Overlap"],
            'news_filter_enabled': False,
            'news_impact_threshold': "high",
            'sizer_type': 'fixed_risk',
            'sizer_params': {},
        }

        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                if user_config:
                    defaults.update(user_config)

        return defaults

    def _setup_sizer(self):
        """Initialize position sizer from config."""
        sizer_config = PositionSizerConfig(
            max_lot_size=self.config['max_lot_size'],
            min_lot_size=self.config['min_lot_size'],
            lot_step=self.config['lot_step'],
        )
        self.sizer: BasePositionSizer = create_sizer(
            self.config['sizer_type'],
            sizer_config,
            **self.config.get('sizer_params', {})
        )

    def _reset_daily_state(self):
        """Reset daily tracking variables."""
        self._daily_pnl = 0.0
        self._daily_trades = 0
        self._day_start_equity = 0.0
        self._last_reset_date = None

    def check_new_order(
        self,
        order: Order,
        portfolio: Portfolio,
        zones: Optional[List[Dict]] = None,
        current_time: Optional[datetime] = None,
        requested_size: Optional[float] = None
    ) -> tuple[bool, str, float]:
        """
        Check if a new order passes all risk checks.

        Args:
            order: The proposed order
            portfolio: Current portfolio state
            zones: Optional list of supply/demand zones for context
            current_time: Current timestamp (defaults to now)
            requested_size: Optional explicit size (in lots) requested by the
                strategy. When provided it is used as the base lot size instead
                of the configured sizer, so each strategy can pick its own
                fixed size while still being clamped by min/max lot size and
                the max open-risk limit.

        Returns:
            Tuple of (approved: bool, reason: str, adjusted_size: float)
        """
        provided_time = current_time is not None
        if current_time is None:
            # No simulated timestamp supplied: use wall clock for daily
            # bookkeeping, but do not enforce session hours (the caller has
            # not told us which session it is).
            current_time = datetime.now()

        # Update daily tracking if new day
        self._maybe_reset_daily(portfolio, current_time)

        violations = []

        # 1. Check trading hours (only when an explicit timestamp is given)
        if provided_time and not self._check_trading_hours(current_time):
            violations.append(RiskViolation(
                violation_type=RiskViolationType.TRADING_HOURS,
                message=f"Outside allowed trading sessions: {self.config['trading_sessions']}",
                current_value=0,
                limit_value=1,
            ))

        # 2. Check max positions
        if len(portfolio.open_positions) >= self.config['max_positions']:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.MAX_POSITIONS,
                message=f"Max positions ({self.config['max_positions']}) reached",
                current_value=len(portfolio.open_positions),
                limit_value=self.config['max_positions'],
            ))

        # 3. Check max consecutive losses
        if portfolio.consecutive_losses >= self.config['max_consecutive_losses']:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.MAX_CONSECUTIVE_LOSSES,
                message=f"Max consecutive losses ({self.config['max_consecutive_losses']}) reached",
                current_value=portfolio.consecutive_losses,
                limit_value=self.config['max_consecutive_losses'],
            ))

        # 4. Check max drawdown
        if portfolio.peak_equity > 0:
            drawdown_pct = (portfolio.peak_equity - portfolio.equity) / portfolio.peak_equity * 100
            if drawdown_pct >= self.config['max_drawdown_pct']:
                violations.append(RiskViolation(
                    violation_type=RiskViolationType.MAX_DRAWDOWN,
                    message=f"Max drawdown ({self.config['max_drawdown_pct']}%) exceeded",
                    current_value=drawdown_pct,
                    limit_value=self.config['max_drawdown_pct'],
                ))

        # 5. Check daily loss limit
        daily_loss_pct = abs(min(0, self._daily_pnl)) / portfolio.equity * 100 if portfolio.equity > 0 else 0
        if daily_loss_pct >= self.config['daily_loss_limit_pct']:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.DAILY_LOSS_LIMIT,
                message=f"Daily loss limit ({self.config['daily_loss_limit_pct']}%) exceeded",
                current_value=daily_loss_pct,
                limit_value=self.config['daily_loss_limit_pct'],
            ))

        # 6. Check per-trade risk and calculate size
        if order.stop_loss <= 0:
            return False, "Invalid stop loss", 0.0

        # Calculate risk budget for this trade
        risk_budget = portfolio.equity * (self.config['risk_per_trade_pct'] / 100)

        # Calculate position size using sizer
        # For XAUUSD: tick_value ~ $1 per pip per lot, contract_size = 100
        tick_value = order.metadata.get('tick_value', 1.0)
        contract_size = order.metadata.get('contract_size', 100.0)

        stop_distance = abs(order.entry_price - order.stop_loss)

        if requested_size is not None and requested_size > 0:
            # Strategy explicitly asked for a size: honour it (still clamped
            # to min/max lot size and the max open-risk limit below).
            adjusted_size = self.sizer._apply_constraints(requested_size)
        else:
            adjusted_size = self.sizer.calculate_size(
                risk_budget=risk_budget,
                stop_distance=stop_distance,
                tick_value=tick_value,
                contract_size=contract_size,
                equity=portfolio.equity,
            )

        if adjusted_size <= 0:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.MIN_LOT_SIZE,
                message="Calculated position size below minimum",
                current_value=adjusted_size,
                limit_value=self.config['min_lot_size'],
            ))

        # Check if adjusted size exceeds max lot size
        if adjusted_size > self.config['max_lot_size']:
            adjusted_size = self.config['max_lot_size']

        # 7. Check max open risk (sum of position risks)
        open_risk = self._calculate_open_risk(portfolio, tick_value, contract_size)
        new_trade_risk = adjusted_size * stop_distance * tick_value * contract_size
        total_risk_pct = (open_risk + new_trade_risk) / portfolio.equity * 100 if portfolio.equity > 0 else 0

        max_open_risk_exceeded = False
        if total_risk_pct > self.config['max_open_risk_pct']:
            max_open_risk_exceeded = True
            # Try to reduce size to fit within max open risk
            max_allowed_risk = portfolio.equity * (self.config['max_open_risk_pct'] / 100) - open_risk
            if max_allowed_risk > 0:
                max_size = max_allowed_risk / (stop_distance * tick_value * contract_size)
                adjusted_size = min(adjusted_size, max_size)
                adjusted_size = self._round_to_step(adjusted_size)
                # Recalculate risk with adjusted size
                new_trade_risk = adjusted_size * stop_distance * tick_value * contract_size
                total_risk_pct = (open_risk + new_trade_risk) / portfolio.equity * 100 if portfolio.equity > 0 else 0
            else:
                adjusted_size = 0.0

        # Only add violation if we couldn't reduce size to fit
        if max_open_risk_exceeded and adjusted_size <= 0:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.MAX_OPEN_RISK,
                message=f"Max open risk ({self.config['max_open_risk_pct']}%) exceeded and cannot reduce size",
                current_value=total_risk_pct,
                limit_value=self.config['max_open_risk_pct'],
            ))
        elif max_open_risk_exceeded and adjusted_size > 0:
            # Add as warning since we adjusted
            violations.append(RiskViolation(
                violation_type=RiskViolationType.MAX_OPEN_RISK,
                message=f"Max open risk ({self.config['max_open_risk_pct']}%) would be exceeded, size reduced",
                current_value=total_risk_pct,
                limit_value=self.config['max_open_risk_pct'],
                severity="warning"
            ))

        # 8. News filter (placeholder)
        if self.config.get('news_filter_enabled', False):
            if self._check_news_filter(current_time, order.symbol):
                violations.append(RiskViolation(
                    violation_type=RiskViolationType.NEWS_FILTER,
                    message="High-impact news event detected",
                    current_value=1,
                    limit_value=0,
                ))

        # Check if any violations are blocking (errors vs warnings)
        blocking_violations = [v for v in violations if v.severity == "error"]

        if blocking_violations:
            reasons = "; ".join(v.message for v in blocking_violations)
            return False, reasons, 0.0

        # Return approval with adjusted size
        warning_msgs = [v.message for v in violations if v.severity == "warning"]
        reason = "Approved" + (f" (warnings: {'; '.join(warning_msgs)})" if warning_msgs else "")
        return True, reason, adjusted_size

    def check_portfolio(self, portfolio: Portfolio) -> List[RiskViolation]:
        """
        Check portfolio for risk violations.

        Args:
            portfolio: Current portfolio state

        Returns:
            List of RiskViolation objects
        """
        violations = []

        # Max positions
        if len(portfolio.open_positions) > self.config['max_positions']:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.MAX_POSITIONS,
                message=f"Exceeds max positions: {len(portfolio.open_positions)} > {self.config['max_positions']}",
                current_value=len(portfolio.open_positions),
                limit_value=self.config['max_positions'],
            ))

        # Max drawdown
        if portfolio.peak_equity > 0:
            drawdown_pct = (portfolio.peak_equity - portfolio.equity) / portfolio.peak_equity * 100
            if drawdown_pct > self.config['max_drawdown_pct']:
                violations.append(RiskViolation(
                    violation_type=RiskViolationType.MAX_DRAWDOWN,
                    message=f"Drawdown {drawdown_pct:.2f}% exceeds limit {self.config['max_drawdown_pct']}%",
                    current_value=drawdown_pct,
                    limit_value=self.config['max_drawdown_pct'],
                ))

        # Daily loss limit
        if portfolio.equity > 0:
            daily_loss_pct = abs(min(0, portfolio.daily_pnl)) / portfolio.equity * 100
            if daily_loss_pct > self.config['daily_loss_limit_pct']:
                violations.append(RiskViolation(
                    violation_type=RiskViolationType.DAILY_LOSS_LIMIT,
                    message=f"Daily loss {daily_loss_pct:.2f}% exceeds limit {self.config['daily_loss_limit_pct']}%",
                    current_value=daily_loss_pct,
                    limit_value=self.config['daily_loss_limit_pct'],
                ))

        # Max open risk
        tick_value = 1.0  # Default, should be passed per symbol
        contract_size = 100.0
        open_risk = self._calculate_open_risk(portfolio, tick_value, contract_size)
        open_risk_pct = open_risk / portfolio.equity * 100 if portfolio.equity > 0 else 0
        if open_risk_pct > self.config['max_open_risk_pct']:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.MAX_OPEN_RISK,
                message=f"Open risk {open_risk_pct:.2f}% exceeds limit {self.config['max_open_risk_pct']}%",
                current_value=open_risk_pct,
                limit_value=self.config['max_open_risk_pct'],
            ))

        return violations

    @staticmethod
    def _assign_attr(obj, attr: str, value) -> None:
        """Set a public attribute, falling back to its private backing field.

        Core Portfolio exposes read-only properties, while the risk-manager
        test double uses plain dataclass fields. This supports both.
        """
        if obj is None:
            return
        try:
            setattr(obj, attr, value)
        except Exception:
            try:
                setattr(obj, f"_{attr}", value)
            except Exception:
                pass

    def on_trade_closed(self, trade_result, portfolio: Optional[Portfolio] = None,
                        update_counters: bool = True):
        """
        Update risk state after a trade is closed.

        Accepts either a TradeResult object or a plain dict (the backtest and
        paper brokers pass a dict).
        """
        pnl = (
            trade_result.get("pnl", 0.0)
            if isinstance(trade_result, dict)
            else trade_result.pnl
        )

        # Update daily PnL (drives the daily-loss circuit breaker).
        self._daily_pnl += pnl
        self._daily_trades += 1

        if update_counters and portfolio is not None:
            current = getattr(portfolio, "consecutive_losses", 0) or 0
            self._assign_attr(
                portfolio, "consecutive_losses", 0 if pnl > 0 else current + 1
            )
            total = (getattr(portfolio, "total_trades", 0) or 0) + 1
            self._assign_attr(portfolio, "total_trades", total)
            if pnl > 0:
                wins = (getattr(portfolio, "winning_trades", 0) or 0) + 1
                self._assign_attr(portfolio, "winning_trades", wins)

        # Mirror daily PnL for reporting.
        self._assign_attr(portfolio, "daily_pnl", self._daily_pnl)

        # Update peak equity defensively.
        if portfolio is not None and portfolio.equity > portfolio.peak_equity:
            self._assign_attr(portfolio, "peak_equity", portfolio.equity)

    def reset_daily(self, portfolio: Portfolio):
        """
        Reset daily tracking at session rollover.

        Args:
            portfolio: Portfolio to update with reset values
        """
        self._daily_pnl = 0.0
        self._daily_trades = 0
        self._day_start_equity = portfolio.equity
        self._last_reset_date = datetime.now().date()
        self._assign_attr(portfolio, "daily_pnl", 0.0)
        # Consecutive-loss protection is a per-day circuit breaker. Without a
        # daily reset it can lock the account out permanently after a bad run.
        self._reset_consecutive_losses(portfolio)

    def _maybe_reset_daily(self, portfolio: Portfolio, current_time: datetime):
        """Check if we need to reset daily tracking (new day)."""
        current_date = current_time.date()
        if self._last_reset_date is None:
            # First simulated timestamp of the run - initialise the day.
            self._last_reset_date = current_date
            return
        if current_date > self._last_reset_date:
            self.reset_daily(portfolio)
            self._last_reset_date = current_date

    @staticmethod
    def _reset_consecutive_losses(portfolio) -> None:
        """Reset the per-day consecutive-loss breaker.

        Backtests pass an ephemeral adapter, so prefer a write-through method
        and fall back to attribute assignment for plain test doubles.
        """
        reset_fn = getattr(portfolio, "reset_consecutive_losses", None)
        if callable(reset_fn):
            reset_fn()
        else:
            try:
                portfolio.consecutive_losses = 0
            except Exception:
                try:
                    portfolio._consecutive_losses = 0
                except Exception:
                    pass

    def _check_trading_hours(self, current_time: datetime) -> bool:
        """Check if current time is within allowed trading sessions."""
        allowed_sessions = self.config.get('trading_sessions', [])
        return TradingSession.is_any_session_active(allowed_sessions, current_time)

    def _check_news_filter(self, current_time: datetime, symbol: str) -> bool:
        """
        Placeholder for news filter integration.
        Returns True if high-impact news is detected.
        """
        # TODO: Integrate with economic calendar API
        return False

    def _calculate_open_risk(
        self,
        portfolio: Portfolio,
        tick_value: float,
        contract_size: float
    ) -> float:
        """Calculate total open risk across all positions."""
        total_risk = 0.0
        for pos in portfolio.open_positions:
            stop_distance = abs(pos.entry_price - pos.stop_loss)
            risk = pos.size * stop_distance * tick_value * contract_size
            total_risk += risk
        return total_risk

    def _round_to_step(self, size: float) -> float:
        """Round size to lot step."""
        step = self.config['lot_step']
        return round(size / step) * step

    def get_risk_summary(self, portfolio: Portfolio) -> Dict[str, Any]:
        """Get a summary of current risk metrics."""
        tick_value = 1.0
        contract_size = 100.0
        open_risk = self._calculate_open_risk(portfolio, tick_value, contract_size)

        drawdown_pct = 0.0
        if portfolio.peak_equity > 0:
            drawdown_pct = (portfolio.peak_equity - portfolio.equity) / portfolio.peak_equity * 100

        daily_loss_pct = 0.0
        if portfolio.equity > 0:
            daily_loss_pct = abs(min(0, self._daily_pnl)) / portfolio.equity * 100

        return {
            'equity': portfolio.equity,
            'peak_equity': portfolio.peak_equity,
            'drawdown_pct': drawdown_pct,
            'max_drawdown_pct': self.config['max_drawdown_pct'],
            'daily_pnl': self._daily_pnl,
            'daily_loss_pct': daily_loss_pct,
            'daily_loss_limit_pct': self.config['daily_loss_limit_pct'],
            'open_positions': len(portfolio.open_positions),
            'max_positions': self.config['max_positions'],
            'open_risk': open_risk,
            'open_risk_pct': open_risk / portfolio.equity * 100 if portfolio.equity > 0 else 0,
            'max_open_risk_pct': self.config['max_open_risk_pct'],
            'consecutive_losses': portfolio.consecutive_losses,
            'max_consecutive_losses': self.config['max_consecutive_losses'],
            'total_trades': portfolio.total_trades,
            'winning_trades': portfolio.winning_trades,
            'win_rate': portfolio.winning_trades / portfolio.total_trades if portfolio.total_trades > 0 else 0,
        }
