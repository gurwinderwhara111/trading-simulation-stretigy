"""
Tests for Risk Management Engine.
Verifies each risk limit triggers correctly.
"""

import pytest
from datetime import datetime, time, timedelta
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, '/workspaces/trading-simulation-stretigy/GOLD_LAB')

from risk.position_sizing import (
    PositionSizerConfig,
    FixedRiskSizer,
    FixedLotSizer,
    KellySizer,
    VolatilitySizer,
    create_sizer,
)
from risk.risk_manager import (
    RiskManager,
    RiskViolationType,
    Order,
    Position,
    Portfolio,
    TradeResult,
    TradingSession,
)


class TestPositionSizers:
    """Test position sizing algorithms."""

    @pytest.fixture
    def sizer_config(self):
        return PositionSizerConfig(
            max_lot_size=10.0,
            min_lot_size=0.01,
            lot_step=0.01
        )

    def test_fixed_risk_sizer_basic(self, sizer_config):
        """Test FixedRiskSizer calculates correct size."""
        sizer = FixedRiskSizer(sizer_config)

        # Risk $50, stop 10 pips, tick_value $1, contract_size 100
        # Risk per lot = 10 * 1 * 100 = $1000
        # Size = 50 / 1000 = 0.05 lots
        size = sizer.calculate_size(
            risk_budget=50.0,
            stop_distance=10.0,
            tick_value=1.0,
            contract_size=100.0
        )
        assert size == 0.05

    def test_fixed_risk_sizer_respects_max_lot(self, sizer_config):
        """Test FixedRiskSizer respects max_lot_size."""
        sizer = FixedRiskSizer(sizer_config)

        # Very small stop -> huge size, should be capped at max_lot_size
        size = sizer.calculate_size(
            risk_budget=10000.0,
            stop_distance=0.1,
            tick_value=1.0,
            contract_size=100.0
        )
        assert size == 10.0  # max_lot_size

    def test_fixed_risk_sizer_respects_min_lot(self, sizer_config):
        """Test FixedRiskSizer returns 0 for size below min."""
        sizer = FixedRiskSizer(sizer_config)

        # Tiny risk budget -> size < min_lot_size
        size = sizer.calculate_size(
            risk_budget=0.01,
            stop_distance=100.0,
            tick_value=1.0,
            contract_size=100.0
        )
        assert size == 0.0

    def test_fixed_risk_sizer_respects_lot_step(self, sizer_config):
        """Test FixedRiskSizer rounds to lot_step."""
        sizer = FixedRiskSizer(sizer_config)

        # Size = 0.056, should round to 0.06 (step 0.01)
        size = sizer.calculate_size(
            risk_budget=56.0,
            stop_distance=10.0,
            tick_value=1.0,
            contract_size=100.0
        )
        assert size == 0.06

    def test_fixed_lot_sizer(self, sizer_config):
        """Test FixedLotSizer returns fixed size."""
        sizer = FixedLotSizer(sizer_config, fixed_lots=2.5)

        size = sizer.calculate_size(
            risk_budget=100.0,
            stop_distance=10.0,
            tick_value=1.0,
            contract_size=100.0
        )
        assert size == 2.5

    def test_fixed_lot_sizer_respects_constraints(self, sizer_config):
        """Test FixedLotSizer respects min/max/step."""
        sizer = FixedLotSizer(sizer_config, fixed_lots=15.0)  # Above max

        size = sizer.calculate_size(
            risk_budget=100.0,
            stop_distance=10.0,
            tick_value=1.0,
            contract_size=100.0
        )
        assert size == 10.0  # Capped at max

    def test_kelly_sizer(self, sizer_config):
        """Test KellySizer calculates size based on win rate."""
        sizer = KellySizer(
            sizer_config,
            win_rate=0.55,
            avg_win=2.0,
            avg_loss=1.0,
            kelly_fraction=0.25
        )

        size = sizer.calculate_size(
            risk_budget=50.0,  # Not used directly
            stop_distance=10.0,
            tick_value=1.0,
            contract_size=100.0,
            equity=10000.0
        )
        # Kelly % = 0.55 - 0.45/2 = 0.55 - 0.225 = 0.325
        # Fractional Kelly = 0.325 * 0.25 = 0.08125 (capped at 0.25)
        # Risk budget = 10000 * 0.08125 = 812.5
        # Size = 812.5 / (10 * 1 * 100) = 0.8125 -> 0.81
        assert size > 0
        assert size <= 10.0

    def test_volatility_sizer(self, sizer_config):
        """Test VolatilitySizer adjusts for ATR."""
        sizer = VolatilitySizer(
            sizer_config,
            reference_atr=1.0,
            base_risk_pct=0.005
        )

        # Normal volatility (ATR = reference)
        size_normal = sizer.calculate_size(
            risk_budget=50.0,
            stop_distance=10.0,
            tick_value=1.0,
            contract_size=100.0,
            current_atr=1.0,
            equity=10000.0
        )

        # High volatility (ATR = 2x reference) -> half size
        size_high_vol = sizer.calculate_size(
            risk_budget=50.0,
            stop_distance=10.0,
            tick_value=1.0,
            contract_size=100.0,
            current_atr=2.0,
            equity=10000.0
        )

        assert size_high_vol < size_normal

    def test_create_sizer_factory(self, sizer_config):
        """Test sizer factory function."""
        sizer = create_sizer('fixed_risk', sizer_config)
        assert isinstance(sizer, FixedRiskSizer)

        sizer = create_sizer('fixed_lot', sizer_config, fixed_lots=1.0)
        assert isinstance(sizer, FixedLotSizer)

        sizer = create_sizer('kelly', sizer_config, win_rate=0.5)
        assert isinstance(sizer, KellySizer)

        sizer = create_sizer('volatility', sizer_config)
        assert isinstance(sizer, VolatilitySizer)

        with pytest.raises(ValueError):
            create_sizer('unknown', sizer_config)


class TestTradingSession:
    """Test trading session logic."""

    def test_london_session(self):
        """Test London session hours."""
        london_start = datetime(2026, 1, 1, 8, 0)  # 08:00 UTC
        london_mid = datetime(2026, 1, 1, 12, 0)   # 12:00 UTC
        london_end = datetime(2026, 1, 1, 17, 0)   # 17:00 UTC
        outside = datetime(2026, 1, 1, 6, 0)       # 06:00 UTC

        assert TradingSession.is_session_active("London", london_start)
        assert TradingSession.is_session_active("London", london_mid)
        assert TradingSession.is_session_active("London", london_end)
        assert not TradingSession.is_session_active("London", outside)

    def test_newyork_session(self):
        """Test New York session hours."""
        ny_start = datetime(2026, 1, 1, 13, 0)  # 13:00 UTC
        ny_mid = datetime(2026, 1, 1, 17, 0)    # 17:00 UTC
        ny_end = datetime(2026, 1, 1, 22, 0)    # 22:00 UTC

        assert TradingSession.is_session_active("NewYork", ny_start)
        assert TradingSession.is_session_active("NewYork", ny_mid)
        assert TradingSession.is_session_active("NewYork", ny_end)

    def test_overlap_session(self):
        """Test London/NY overlap session."""
        overlap = datetime(2026, 1, 1, 15, 0)  # 15:00 UTC
        assert TradingSession.is_session_active("Overlap", overlap)

    def test_any_session_active(self):
        """Test checking multiple sessions."""
        sessions = ["London", "NewYork", "Overlap"]
        london_time = datetime(2026, 1, 1, 10, 0)
        ny_time = datetime(2026, 1, 1, 15, 0)
        asian_time = datetime(2026, 1, 1, 3, 0)

        assert TradingSession.is_any_session_active(sessions, london_time)
        assert TradingSession.is_any_session_active(sessions, ny_time)
        assert not TradingSession.is_any_session_active(sessions, asian_time)


class TestRiskManager:
    """Test RiskManager enforcement of all limits."""

    @pytest.fixture
    def risk_manager(self):
        """Create RiskManager with test config."""
        config = {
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
            'sizer_type': 'fixed_risk',
            'sizer_params': {},
        }
        import yaml
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config, f)
            config_path = f.name
        return RiskManager(config_path)

    @pytest.fixture
    def sample_portfolio(self):
        """Create a sample portfolio."""
        return Portfolio(
            equity=10000.0,
            balance=10000.0,
            open_positions=[],
            daily_pnl=0.0,
            peak_equity=10000.0,
            consecutive_losses=0,
            total_trades=0,
            winning_trades=0,
        )

    @pytest.fixture
    def sample_order(self):
        """Create a sample order."""
        return Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=1990.0,  # 10 pip stop
            take_profit=2020.0,
            size=0.0,
            timestamp=datetime.utcnow(),
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )

    def test_per_trade_risk_limit(self, risk_manager, sample_portfolio, sample_order):
        """Test per-trade risk limit (0.5% of equity)."""
        # Equity = 10000, risk_per_trade = 0.5% = $50
        # Stop = 10 pips, tick_value = 1, contract_size = 100
        # Risk per lot = 10 * 1 * 100 = $1000
        # Size = 50 / 1000 = 0.05 lots

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio
        )

        assert approved is True
        assert size == 0.05
        assert "Approved" in reason

    def test_per_trade_risk_zero_stop(self, risk_manager, sample_portfolio):
        """Test order with zero stop distance is rejected."""
        order = Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=2000.0,  # Zero stop distance
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )

        approved, reason, size = risk_manager.check_new_order(
            order, sample_portfolio
        )

        assert approved is False
        assert size == 0.0

    def test_max_positions_limit(self, risk_manager, sample_portfolio, sample_order):
        """Test max simultaneous positions limit."""
        # Fill portfolio with 3 positions (max_positions = 3)
        for i in range(3):
            pos = Position(
                symbol="XAUUSD",
                direction="buy",
                size=0.1,
                entry_price=2000.0 + i,
                stop_loss=1990.0 + i,
                current_price=2005.0 + i,
            )
            sample_portfolio.open_positions.append(pos)

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio
        )

        assert approved is False
        assert "Max positions" in reason
        assert size == 0.0

    def test_max_open_risk_limit(self, risk_manager, sample_portfolio, sample_order):
        """Test max open risk limit (5% of equity)."""
        # Add positions that use up most of the 5% risk budget
        # Equity = 10000, max_open_risk = 5% = $500
        # Each position: size 0.2, stop 10 pips -> risk = 0.2 * 10 * 1 * 100 = $200
        # 2 positions = $400 risk (4%)
        # New trade would add $100 risk (0.1 lots * 10 * 1 * 100) -> total 5%
        # But sizer calculates 0.05 lots -> $50 risk -> total 4.5%, should pass

        for i in range(2):
            pos = Position(
                symbol="XAUUSD",
                direction="buy",
                size=0.2,
                entry_price=2000.0 + i,
                stop_loss=1990.0 + i,
                current_price=2005.0 + i,
            )
            sample_portfolio.open_positions.append(pos)

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio
        )

        assert approved is True  # 4.5% < 5%
        assert size == 0.05

    def test_max_open_risk_exceeded(self, risk_manager, sample_portfolio):
        """Test max open risk reduces size when exceeded."""
        # Add positions using 4.9% risk
        # Need: risk = 490, each lot risks 10*1*100 = 1000 per lot
        # So 0.49 lots total risk = $490
        pos = Position(
            symbol="XAUUSD",
            direction="buy",
            size=0.49,
            entry_price=2000.0,
            stop_loss=1990.0,
            current_price=2005.0,
        )
        sample_portfolio.open_positions.append(pos)

        # New order with 0.1 lots would add $100 risk -> 5.9% > 5%
        order = Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=1990.0,
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )

        approved, reason, size = risk_manager.check_new_order(
            order, sample_portfolio
        )

        # Should be approved but size reduced to fit within 5%
        assert approved is True
        assert size < 0.1  # Reduced from calculated size

    def test_max_consecutive_losses(self, risk_manager, sample_portfolio, sample_order):
        """Test max consecutive losses halts trading."""
        sample_portfolio.consecutive_losses = 5  # max_consecutive_losses = 5

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio
        )

        assert approved is False
        assert "Max consecutive losses" in reason
        assert size == 0.0

    def test_max_drawdown(self, risk_manager, sample_portfolio, sample_order):
        """Test max drawdown halts trading."""
        sample_portfolio.peak_equity = 10000.0
        sample_portfolio.equity = 8900.0  # 11% drawdown > 10% limit

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio
        )

        assert approved is False
        assert "Max drawdown" in reason
        assert size == 0.0

    def test_daily_loss_limit(self, risk_manager, sample_portfolio, sample_order):
        """Test daily loss limit halts trading."""
        # Simulate daily loss of 2.5% > 2% limit
        risk_manager._daily_pnl = -250.0  # $250 loss on $10000 = 2.5%

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio
        )

        assert approved is False
        assert "Daily loss limit" in reason
        assert size == 0.0

    def test_trading_hours_filter(self, risk_manager, sample_portfolio, sample_order):
        """Test trading hours filter blocks outside sessions."""
        # Asian session (not in allowed sessions)
        asian_time = datetime(2026, 1, 1, 3, 0)  # 03:00 UTC

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio, current_time=asian_time
        )

        assert approved is False
        assert "Outside allowed trading sessions" in reason
        assert size == 0.0

    def test_trading_hours_allowed(self, risk_manager, sample_portfolio, sample_order):
        """Test trading hours allows during London session."""
        london_time = datetime(2026, 1, 1, 10, 0)  # 10:00 UTC

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio, current_time=london_time
        )

        assert approved is True

    def test_on_trade_closed_updates_state(self, risk_manager, sample_portfolio):
        """Test on_trade_closed updates consecutive losses and daily PnL."""
        trade = TradeResult(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            exit_price=1990.0,  # Loss
            size=0.1,
            pnl=-100.0,
            timestamp=datetime.utcnow(),
            duration_seconds=3600.0
        )

        risk_manager.on_trade_closed(trade, sample_portfolio)

        assert sample_portfolio.consecutive_losses == 1
        assert sample_portfolio.daily_pnl == -100.0
        assert sample_portfolio.total_trades == 1
        assert sample_portfolio.winning_trades == 0

    def test_on_trade_closed_winning_resets_losses(self, risk_manager, sample_portfolio):
        """Test winning trade resets consecutive losses."""
        # First a loss
        sample_portfolio.consecutive_losses = 3

        trade = TradeResult(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            exit_price=2010.0,  # Win
            size=0.1,
            pnl=100.0,
            timestamp=datetime.utcnow(),
            duration_seconds=3600.0
        )

        risk_manager.on_trade_closed(trade, sample_portfolio)

        assert sample_portfolio.consecutive_losses == 0
        assert sample_portfolio.winning_trades == 1

    def test_reset_daily(self, risk_manager, sample_portfolio):
        """Test daily reset at session rollover."""
        risk_manager._daily_pnl = -500.0
        risk_manager._daily_trades = 10
        sample_portfolio.daily_pnl = -500.0

        risk_manager.reset_daily(sample_portfolio)

        assert risk_manager._daily_pnl == 0.0
        assert risk_manager._daily_trades == 0
        assert sample_portfolio.daily_pnl == 0.0

    def test_check_portfolio_violations(self, risk_manager, sample_portfolio):
        """Test check_portfolio returns violations."""
        # Set up violations
        sample_portfolio.equity = 8900.0
        sample_portfolio.peak_equity = 10000.0
        sample_portfolio.daily_pnl = -250.0

        # Add 4 positions (max 3)
        for i in range(4):
            pos = Position(
                symbol="XAUUSD",
                direction="buy",
                size=0.1,
                entry_price=2000.0,
                stop_loss=1990.0,
                current_price=2005.0,
            )
            sample_portfolio.open_positions.append(pos)

        violations = risk_manager.check_portfolio(sample_portfolio)

        # Should have max_positions, max_drawdown, daily_loss_limit violations
        violation_types = [v.violation_type for v in violations]
        assert RiskViolationType.MAX_POSITIONS in violation_types
        assert RiskViolationType.MAX_DRAWDOWN in violation_types
        assert RiskViolationType.DAILY_LOSS_LIMIT in violation_types

    def test_min_lot_size_enforced(self, risk_manager, sample_portfolio):
        """Test orders below min lot size are rejected."""
        # Very wide stop -> tiny size
        order = Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=1900.0,  # 100 pip stop
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )
        # Risk budget = $50, risk per lot = 100 * 1 * 100 = $10000
        # Size = 50/10000 = 0.005 < 0.01 min

        approved, reason, size = risk_manager.check_new_order(
            order, sample_portfolio
        )

        assert approved is False
        assert "below minimum" in reason

    def test_max_lot_size_enforced(self, risk_manager, sample_portfolio):
        """Test orders above max lot size are capped."""
        # Very tight stop -> huge size
        order = Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=1999.9,  # 0.1 pip stop
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )
        # Risk budget = $50, risk per lot = 0.1 * 1 * 100 = $10
        # Size = 50/10 = 5.0 lots (within max)
        # Let's make it even tighter
        order.stop_loss = 1999.99  # 0.01 pip stop
        # Risk per lot = 0.01 * 1 * 100 = $1
        # Size = 50/1 = 50 lots -> capped at 10

        approved, reason, size = risk_manager.check_new_order(
            order, sample_portfolio
        )

        assert approved is True
        assert size == 10.0  # Capped at max_lot_size

    def test_lot_step_rounding(self, risk_manager, sample_portfolio):
        """Test position size rounded to lot_step."""
        # Size should be 0.056 -> rounded to 0.06
        order = Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=1990.0,  # 10 pip stop
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )
        # Risk budget = $50, risk per lot = 1000
        # Need risk_budget = 56 to get 0.056
        sample_portfolio.equity = 11200.0  # 0.5% = 56

        approved, reason, size = risk_manager.check_new_order(
            order, sample_portfolio
        )

        assert approved is True
        assert size == 0.06  # Rounded to step 0.01

    def test_get_risk_summary(self, risk_manager, sample_portfolio):
        """Test risk summary provides all metrics."""
        sample_portfolio.equity = 9500.0
        sample_portfolio.peak_equity = 10000.0
        sample_portfolio.open_positions = [
            Position("XAUUSD", "buy", 0.1, 2000.0, 1990.0, 2005.0)
        ]
        risk_manager._daily_pnl = -100.0

        summary = risk_manager.get_risk_summary(sample_portfolio)

        assert 'equity' in summary
        assert 'drawdown_pct' in summary
        assert 'daily_pnl' in summary
        assert 'open_positions' in summary
        assert 'open_risk_pct' in summary
        assert 'consecutive_losses' in summary
        assert summary['drawdown_pct'] == 5.0  # (10000-9500)/10000 * 100
        assert abs(summary['daily_loss_pct'] - 1.0526) < 0.01  # 100/9500 * 100

    def test_news_filter_placeholder(self, risk_manager, sample_portfolio, sample_order):
        """Test news filter placeholder (currently always allows)."""
        risk_manager.config['news_filter_enabled'] = True

        approved, reason, size = risk_manager.check_new_order(
            sample_order, sample_portfolio
        )

        # Placeholder returns False (no news detected)
        assert approved is True


class TestRequestedPositionSize:
    """Strategy-requested position sizes are honoured but still risk-clamped."""

    @pytest.fixture
    def fixed_lot_manager(self):
        """RiskManager configured with a 0.03 fixed-lot sizer."""
        config = {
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
            'sizer_type': 'fixed_lot',
            'sizer_params': {'fixed_lots': 0.03},
        }
        import yaml
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config, f)
            config_path = f.name
        return RiskManager(config_path)

    @pytest.fixture
    def sample_portfolio(self):
        return Portfolio(
            equity=10000.0,
            balance=10000.0,
            open_positions=[],
            daily_pnl=0.0,
            peak_equity=10000.0,
            consecutive_losses=0,
            total_trades=0,
            winning_trades=0,
        )

    @pytest.fixture
    def sample_order(self):
        return Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=1999.0,
            take_profit=2002.0,
            size=0.01,
            timestamp=datetime.utcnow(),
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )

    def test_requested_size_overrides_sizer(self, fixed_lot_manager, sample_portfolio, sample_order):
        """A smaller strategy-requested size wins over the configured 0.03 lot."""
        approved, reason, size = fixed_lot_manager.check_new_order(
            sample_order, sample_portfolio, requested_size=0.01
        )
        assert approved is True
        assert size == 0.01

    def test_no_requested_size_uses_configured_sizer(self, fixed_lot_manager, sample_portfolio, sample_order):
        """Without an explicit request the configured sizer decides the size."""
        approved, reason, size = fixed_lot_manager.check_new_order(
            sample_order, sample_portfolio
        )
        assert approved is True
        assert size == 0.03

    def test_requested_size_below_min_lot_is_rejected(self, fixed_lot_manager, sample_portfolio, sample_order):
        """A request below the minimum lot size is rejected, not silently rounded up."""
        approved, reason, size = fixed_lot_manager.check_new_order(
            sample_order, sample_portfolio, requested_size=0.001
        )
        assert approved is False
        assert size == 0.0

    def test_requested_size_above_max_lot_is_clamped(self, fixed_lot_manager, sample_portfolio, sample_order):
        """A request above the maximum lot size is clamped down."""
        # Tight stop so the max-lot clamp, not the open-risk cap, is binding.
        sample_order.stop_loss = 1999.99
        approved, reason, size = fixed_lot_manager.check_new_order(
            sample_order, sample_portfolio, requested_size=50.0
        )
        assert approved is True
        assert size == 10.0

    def test_requested_size_still_blocked_by_risk_limits(self, fixed_lot_manager, sample_portfolio, sample_order):
        """Explicit sizing does not bypass the drawdown circuit breaker."""
        sample_portfolio.peak_equity = 10000.0
        sample_portfolio.equity = 8900.0  # 11% drawdown > 10% limit
        approved, reason, size = fixed_lot_manager.check_new_order(
            sample_order, sample_portfolio, requested_size=0.01
        )
        assert approved is False
        assert "drawdown" in reason.lower()


class TestRiskManagerIntegration:
    """Integration tests for complete risk workflow."""

    def test_full_trading_session_workflow(self):
        """Test complete workflow: orders, trades, daily reset."""
        import yaml
        import tempfile

        config = {
            'risk_per_trade_pct': 1.0,  # 1% for easier math
            'daily_loss_limit_pct': 5.0,
            'max_positions': 2,
            'max_open_risk_pct': 10.0,
            'max_consecutive_losses': 3,
            'max_drawdown_pct': 20.0,
            'max_lot_size': 5.0,
            'min_lot_size': 0.01,
            'lot_step': 0.01,
            'trading_sessions': ["London"],
            'news_filter_enabled': False,
            'sizer_type': 'fixed_risk',
            'sizer_params': {},
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config, f)
            config_path = f.name

        rm = RiskManager(config_path)

        portfolio = Portfolio(
            equity=10000.0,
            balance=10000.0,
            peak_equity=10000.0,
        )

        london_time = datetime(2026, 1, 1, 10, 0)

        # Place first trade
        order1 = Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=1990.0,
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )
        approved, reason, size = rm.check_new_order(order1, portfolio, current_time=london_time)
        assert approved
        assert size == 0.1  # 1% of 10000 = 100 risk, 10*1*100 = 1000 per lot -> 0.1 lots

        # Simulate position opened
        pos1 = Position("XAUUSD", "buy", size, 2000.0, 1990.0, 2000.0)
        portfolio.open_positions.append(pos1)

        # Place second trade (max 2 positions)
        order2 = Order(
            symbol="XAUUSD",
            direction="sell",
            entry_price=2000.0,
            stop_loss=2010.0,
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )
        approved, reason, size = rm.check_new_order(order2, portfolio, current_time=london_time)
        assert approved

        # Simulate second position opened
        pos2 = Position("XAUUSD", "sell", size, 2000.0, 2010.0, 2000.0)
        portfolio.open_positions.append(pos2)

        # Third trade should be blocked (max positions)
        order3 = Order(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            stop_loss=1990.0,
            metadata={'tick_value': 1.0, 'contract_size': 100.0}
        )
        approved, reason, size = rm.check_new_order(order3, portfolio, current_time=london_time)
        assert not approved

        # Close first trade at a loss
        trade_result = TradeResult(
            symbol="XAUUSD",
            direction="buy",
            entry_price=2000.0,
            exit_price=1990.0,
            size=0.1,
            pnl=-100.0,
            timestamp=london_time,
            duration_seconds=3600.0
        )
        rm.on_trade_closed(trade_result, portfolio)
        assert portfolio.consecutive_losses == 1
        assert portfolio.daily_pnl == -100.0

        # Remove closed position
        portfolio.open_positions.pop(0)

        # Continue trading...
        # Daily reset
        next_day = london_time + timedelta(days=1)
        rm.reset_daily(portfolio)
        assert portfolio.daily_pnl == 0.0
        assert rm._daily_pnl == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
