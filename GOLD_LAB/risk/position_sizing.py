"""
Position Sizing Algorithms for Risk Management Engine.

All sizers respect: max_lot_size, min_lot_size, lot_step
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import math


@dataclass
class PositionSizerConfig:
    """Configuration for position sizers."""
    max_lot_size: float = 10.0
    min_lot_size: float = 0.01
    lot_step: float = 0.01


class BasePositionSizer(ABC):
    """Abstract base class for position sizers."""

    def __init__(self, config: PositionSizerConfig):
        self.config = config

    @abstractmethod
    def calculate_size(
        self,
        risk_budget: float,
        stop_distance: float,
        tick_value: float,
        contract_size: float,
        **kwargs
    ) -> float:
        """
        Calculate position size in lots.

        Args:
            risk_budget: Maximum risk amount in account currency
            stop_distance: Distance to stop loss in price units
            tick_value: Value of one tick/pip in account currency per lot
            contract_size: Contract size (e.g., 100 for XAUUSD)
            **kwargs: Additional parameters for specific sizers

        Returns:
            Position size in lots, respecting min/max/step constraints
        """
        pass

    def _apply_constraints(self, size: float) -> float:
        """Apply min/max/step constraints to position size."""
        if size < self.config.min_lot_size:
            return 0.0
        if size > self.config.max_lot_size:
            size = self.config.max_lot_size
        # Round to nearest step
        size = round(size / self.config.lot_step) * self.config.lot_step
        # Ensure we don't exceed max after rounding
        if size > self.config.max_lot_size:
            size = self.config.max_lot_size
        if size < self.config.min_lot_size:
            return 0.0
        return size


class FixedRiskSizer(BasePositionSizer):
    """
    Fixed Risk Position Sizer.

    size = risk_budget / (stop_distance * tick_value * contract_size)

    This ensures each trade risks exactly the risk_budget amount.
    """

    def calculate_size(
        self,
        risk_budget: float,
        stop_distance: float,
        tick_value: float,
        contract_size: float,
        **kwargs
    ) -> float:
        if stop_distance <= 0 or tick_value <= 0 or contract_size <= 0:
            return 0.0

        # Risk per lot = stop_distance * tick_value * contract_size
        risk_per_lot = stop_distance * tick_value * contract_size

        if risk_per_lot <= 0:
            return 0.0

        size = risk_budget / risk_per_lot
        return self._apply_constraints(size)


class FixedLotSizer(BasePositionSizer):
    """
    Fixed Lot Position Sizer.

    Always returns a fixed lot size regardless of risk parameters.
    """

    def __init__(self, config: PositionSizerConfig, fixed_lots: float = 1.0):
        super().__init__(config)
        self.fixed_lots = fixed_lots

    def calculate_size(
        self,
        risk_budget: float,
        stop_distance: float,
        tick_value: float,
        contract_size: float,
        **kwargs
    ) -> float:
        return self._apply_constraints(self.fixed_lots)


class KellySizer(BasePositionSizer):
    """
    Kelly Criterion Position Sizer (for research purposes).

    Kelly % = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
    Or simplified: Kelly % = win_rate - (1 - win_rate) / (avg_win / avg_loss)

    Position size = Kelly % * equity / (stop_distance * tick_value * contract_size)

    WARNING: Full Kelly is aggressive. Use fractional Kelly (e.g., 0.25x) in practice.
    """

    def __init__(
        self,
        config: PositionSizerConfig,
        win_rate: float = 0.5,
        avg_win: float = 1.0,
        avg_loss: float = 1.0,
        kelly_fraction: float = 0.25
    ):
        super().__init__(config)
        self.win_rate = win_rate
        self.avg_win = avg_win
        self.avg_loss = avg_loss
        self.kelly_fraction = kelly_fraction  # Fraction of full Kelly to use

    def calculate_size(
        self,
        risk_budget: float,
        stop_distance: float,
        tick_value: float,
        contract_size: float,
        equity: float = 10000.0,
        **kwargs
    ) -> float:
        if stop_distance <= 0 or tick_value <= 0 or contract_size <= 0:
            return 0.0
        if equity <= 0:
            return 0.0

        # Calculate Kelly percentage
        if self.avg_win <= 0:
            return 0.0

        win_loss_ratio = self.avg_win / self.avg_loss if self.avg_loss > 0 else 1.0
        kelly_pct = self.win_rate - (1 - self.win_rate) / win_loss_ratio

        # Apply fractional Kelly
        kelly_pct *= self.kelly_fraction

        # Cap Kelly at reasonable maximum
        kelly_pct = max(0.0, min(kelly_pct, 0.25))

        # Risk budget based on Kelly
        kelly_risk_budget = equity * kelly_pct

        risk_per_lot = stop_distance * tick_value * contract_size
        if risk_per_lot <= 0:
            return 0.0

        size = kelly_risk_budget / risk_per_lot
        return self._apply_constraints(size)

    def update_stats(self, win_rate: float, avg_win: float, avg_loss: float):
        """Update historical statistics for Kelly calculation."""
        self.win_rate = win_rate
        self.avg_win = avg_win
        self.avg_loss = avg_loss


class VolatilitySizer(BasePositionSizer):
    """
    Volatility-Based Position Sizer.

    Size inversely proportional to ATR (Average True Range).
    Higher volatility -> smaller position size.

    size = base_size * (reference_atr / current_atr)
    """

    def __init__(
        self,
        config: PositionSizerConfig,
        reference_atr: float = 1.0,
        base_risk_pct: float = 0.005  # 0.5% base risk
    ):
        super().__init__(config)
        self.reference_atr = reference_atr
        self.base_risk_pct = base_risk_pct

    def calculate_size(
        self,
        risk_budget: float,
        stop_distance: float,
        tick_value: float,
        contract_size: float,
        current_atr: float = 1.0,
        equity: float = 10000.0,
        **kwargs
    ) -> float:
        if stop_distance <= 0 or tick_value <= 0 or contract_size <= 0:
            return 0.0
        if current_atr <= 0:
            current_atr = self.reference_atr

        # Adjust risk budget based on volatility
        vol_factor = self.reference_atr / current_atr
        # Cap volatility factor to prevent extreme sizes
        vol_factor = max(0.25, min(vol_factor, 4.0))

        adjusted_risk_budget = equity * self.base_risk_pct * vol_factor

        risk_per_lot = stop_distance * tick_value * contract_size
        if risk_per_lot <= 0:
            return 0.0

        size = adjusted_risk_budget / risk_per_lot
        return self._apply_constraints(size)


def create_sizer(
    sizer_type: str,
    config: PositionSizerConfig,
    **kwargs
) -> BasePositionSizer:
    """Factory function to create position sizers."""
    sizers = {
        'fixed_risk': FixedRiskSizer,
        'fixed_lot': FixedLotSizer,
        'kelly': KellySizer,
        'volatility': VolatilitySizer,
    }

    if sizer_type not in sizers:
        raise ValueError(f"Unknown sizer type: {sizer_type}. Available: {list(sizers.keys())}")

    return sizers[sizer_type](config, **kwargs)
