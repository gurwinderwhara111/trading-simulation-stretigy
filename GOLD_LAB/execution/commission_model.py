"""
Commission Modeling for GOLD LAB Execution Engine.

Models trading costs: commissions, swaps (overnight financing), and fees.
Compatible with MT5 broker specifications.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from enum import Enum


class CommissionType(Enum):
    PER_LOT = "PER_LOT"
    PERCENTAGE = "PERCENTAGE"
    PER_TRADE = "PER_TRADE"
    TIERED = "TIERED"


@dataclass
class ContractSpec:
    """Broker contract specification for a symbol."""
    symbol: str
    lot_size: float = 100.0           # Units per lot (100 oz for XAUUSD)
    tick_size: float = 0.01           # Minimum price movement
    tick_value: float = 1.0           # Value of 1 tick per lot (in account currency)
    contract_size: float = 100.0      # Same as lot_size typically
    margin_currency: str = "USD"
    profit_calculation_mode: str = "FOREX"  # FOREX, CFD, FUTURES
    swap_long: float = -1.0           # Swap for long positions (points)
    swap_short: float = -1.0          # Swap for short positions (points)
    swap_mode: str = "POINTS"         # POINTS, CURRENCY, PERCENTAGE, INTEREST
    commission_per_lot: float = 0.0   # Commission per lot (round turn)
    commission_type: CommissionType = CommissionType.PER_LOT
    min_commission: float = 0.0
    max_leverage: float = 500.0
    margin_hedged: float = 0.0        # Margin for hedged positions
    exchange: str = ""
    description: str = ""


# Default XAUUSD (Gold) specification for typical MT5 broker
DEFAULT_XAUUSD_SPEC = ContractSpec(
    symbol="XAUUSD",
    lot_size=100.0,
    tick_size=0.01,
    tick_value=1.0,          # $1 per 0.01 move per lot
    contract_size=100.0,
    margin_currency="USD",
    profit_calculation_mode="CFD",
    swap_long=-5.0,          # Example: -5 points per night
    swap_short=-3.0,         # Example: -3 points per night
    swap_mode="POINTS",
    commission_per_lot=1.0,  # $1 per lot per side ($2 round turn)
    commission_type=CommissionType.PER_LOT,
    min_commission=0.0,
    max_leverage=200.0,
    exchange="METALS",
    description="Gold vs US Dollar"
)


@dataclass
class TradeContext:
    """Context for commission calculation."""
    order_id: str
    symbol: str
    side: str              # "BUY" or "SELL"
    size: float            # Lots
    price: float           # Fill price
    timestamp: datetime
    account_currency: str = "USD"
    leverage: float = 100.0
    is_entry: bool = True  # True for entry, False for exit
    position_id: Optional[str] = None
    metadata: Dict[str, Any] = None


@dataclass
class CommissionBreakdown:
    """Detailed commission breakdown."""
    commission: float = 0.0
    swap: float = 0.0
    spread_cost: float = 0.0
    other_fees: float = 0.0
    total: float = 0.0
    currency: str = "USD"
    details: Dict[str, Any] = None
    
    def __post_init__(self):
        self.total = self.commission + self.swap + self.spread_cost + self.other_fees
        if self.details is None:
            self.details = {}


class CommissionModel(ABC):
    """Base class for commission models."""
    
    @abstractmethod
    def calculate_commission(self, context: TradeContext, spec: ContractSpec) -> CommissionBreakdown:
        """
        Calculate commission for a trade.
        
        Args:
            context: Trade context
            spec: Contract specification
            
        Returns:
            CommissionBreakdown with all cost components
        """
        pass
    
    def calculate_swap(self, context: TradeContext, spec: ContractSpec, 
                       hold_days: int, current_price: float) -> float:
        """Calculate swap/overnight financing (default implementation)."""
        return 0.0


class PerLotCommissionModel(CommissionModel):
    """Fixed commission per lot (round turn or per side)."""
    
    def __init__(self, commission_per_lot: float = 1.0, 
                 per_side: bool = True,
                 min_commission: float = 0.0,
                 max_commission: float = float('inf')):
        """
        Args:
            commission_per_lot: Commission per lot
            per_side: If True, commission applies per side (entry + exit); 
                     if False, commission is round-turn
            min_commission: Minimum commission per trade
            max_commission: Maximum commission per trade
        """
        self.commission_per_lot = commission_per_lot
        self.per_side = per_side
        self.min_commission = min_commission
        self.max_commission = max_commission
    
    def calculate_commission(self, context: TradeContext, spec: ContractSpec) -> CommissionBreakdown:
        lots = context.size
        commission = self.commission_per_lot * lots
        
        if not self.per_side:
            # Round turn - charge half on entry, half on exit
            commission = commission / 2.0
        
        commission = max(self.min_commission, min(commission, self.max_commission))
        
        return CommissionBreakdown(
            commission=commission,
            currency=spec.margin_currency,
            details={
                "model": "per_lot",
                "per_lot": self.commission_per_lot,
                "lots": lots,
                "per_side": self.per_side
            }
        )


class PercentageCommissionModel(CommissionModel):
    """Commission as percentage of notional value."""
    
    def __init__(self, percentage: float = 0.0001,  # 1 basis point
                 per_side: bool = True,
                 min_commission: float = 0.0,
                 max_commission: float = float('inf')):
        """
        Args:
            percentage: Commission as decimal (0.0001 = 0.01% = 1 bp)
            per_side: If True, applies per side
            min_commission: Minimum commission
            max_commission: Maximum commission
        """
        self.percentage = percentage
        self.per_side = per_side
        self.min_commission = min_commission
        self.max_commission = max_commission
    
    def calculate_commission(self, context: TradeContext, spec: ContractSpec) -> CommissionBreakdown:
        # Notional value = lots * contract_size * price
        notional = context.size * spec.contract_size * context.price
        commission = notional * self.percentage
        
        if not self.per_side:
            commission = commission / 2.0
        
        commission = max(self.min_commission, min(commission, self.max_commission))
        
        return CommissionBreakdown(
            commission=commission,
            currency=spec.margin_currency,
            details={
                "model": "percentage",
                "percentage": self.percentage,
                "notional": notional,
                "per_side": self.per_side
            }
        )


class TieredCommissionModel(CommissionModel):
    """Tiered commission based on monthly volume."""
    
    def __init__(self, tiers: list,  # [(volume_threshold, rate_per_lot), ...]
                 per_side: bool = True,
                 volume_tracker: Optional[Any] = None):
        """
        Args:
            tiers: List of (monthly_volume_lots, commission_per_lot) tuples, 
                   sorted by volume ascending
            per_side: If True, applies per side
            volume_tracker: Object with get_monthly_volume() method
        """
        self.tiers = sorted(tiers, key=lambda x: x[0])
        self.per_side = per_side
        self.volume_tracker = volume_tracker
    
    def calculate_commission(self, context: TradeContext, spec: ContractSpec) -> CommissionBreakdown:
        # Get current monthly volume
        monthly_volume = 0.0
        if self.volume_tracker and hasattr(self.volume_tracker, 'get_monthly_volume'):
            monthly_volume = self.volume_tracker.get_monthly_volume()
        
        # Find applicable tier
        rate = self.tiers[-1][1]  # Default to highest tier
        for threshold, tier_rate in self.tiers:
            if monthly_volume < threshold:
                rate = tier_rate
                break
        
        commission = rate * context.size
        if not self.per_side:
            commission = commission / 2.0
        
        return CommissionBreakdown(
            commission=commission,
            currency=spec.margin_currency,
            details={
                "model": "tiered",
                "rate_per_lot": rate,
                "monthly_volume": monthly_volume,
                "lots": context.size,
                "per_side": self.per_side
            }
        )


class MT5CommissionModel(CommissionModel):
    """
    MT5-compatible commission model with:
    - Per-lot commission (entry + exit)
    - Swap/overnight financing
    - Spread cost tracking
    """
    
    def __init__(self, spec: ContractSpec = None):
        self.spec = spec or DEFAULT_XAUUSD_SPEC
    
    def calculate_commission(self, context: TradeContext, spec: ContractSpec = None) -> CommissionBreakdown:
        spec = spec or self.spec
        
        # Commission from spec
        commission_per_lot = spec.commission_per_lot
        if spec.commission_type == CommissionType.PERCENTAGE:
            notional = context.size * spec.contract_size * context.price
            commission = notional * commission_per_lot
        else:
            commission = commission_per_lot * context.size
        
        # Apply per side
        if context.is_entry:
            # Charge full per-lot on entry (MT5 typically charges per side)
            pass
        else:
            # Exit also charged
            pass
        
        commission = max(spec.min_commission, commission)
        
        return CommissionBreakdown(
            commission=commission,
            currency=spec.margin_currency,
            details={
                "model": "mt5",
                "commission_per_lot": spec.commission_per_lot,
                "commission_type": spec.commission_type.value,
                "lots": context.size
            }
        )
    
    def calculate_swap(self, context: TradeContext, spec: ContractSpec = None, 
                       hold_days: int = 1, current_price: float = 0.0) -> float:
        """
        Calculate swap (overnight financing) per MT5 specification.
        
        MT5 Swap modes:
        - POINTS: Swap in points (pipettes), converted to currency
        - CURRENCY: Swap in account currency directly
        - PERCENTAGE: Annual percentage rate
        - INTEREST: Based on interest rate differential
        """
        spec = spec or self.spec
        
        if hold_days <= 0:
            return 0.0
        
        if spec.swap_mode == "POINTS":
            # Swap in points per lot per night
            if context.side == "BUY":
                swap_points = spec.swap_long
            else:
                swap_points = spec.swap_short
            
            # Convert points to currency
            # 1 point = tick_size for most brokers
            swap_per_lot = swap_points * spec.tick_size * spec.tick_value / spec.tick_size
            # Actually: swap_points * tick_value (since tick_value is per tick)
            swap_per_lot = swap_points * spec.tick_value
            
            total_swap = swap_per_lot * context.size * hold_days
            
        elif spec.swap_mode == "CURRENCY":
            # Direct currency amount per lot per night
            if context.side == "BUY":
                swap_per_lot = spec.swap_long
            else:
                swap_per_lot = spec.swap_short
            total_swap = swap_per_lot * context.size * hold_days
            
        elif spec.swap_mode == "PERCENTAGE":
            # Annual percentage on notional
            notional = context.size * spec.contract_size * current_price
            if context.side == "BUY":
                rate = spec.swap_long / 100.0  # Convert from basis points or %
            else:
                rate = spec.swap_short / 100.0
            daily_rate = rate / 365.0
            total_swap = notional * daily_rate * hold_days
            
        else:
            total_swap = 0.0
        
        # Triple swap on Wednesday (for FX/Metals settling T+2)
        # Wednesday night holds positions for Sat+Sun
        # This is a simplified version - real implementation needs exact day tracking
        return total_swap


class SpreadCostModel(CommissionModel):
    """Models spread cost as implicit commission (half spread per side)."""
    
    def __init__(self, spread_model=None):
        self.spread_model = spread_model
    
    def calculate_commission(self, context: TradeContext, spec: ContractSpec) -> CommissionBreakdown:
        # Spread cost = half spread * contract_size * lots
        # This is typically handled in fill engine, but can be tracked here
        spread_cost = 0.0
        
        if self.spread_model and context.metadata:
            conditions = context.metadata.get('market_conditions')
            if conditions:
                spread = conditions.spread
                spread_cost = (spread / 2.0) * context.size * spec.contract_size
        
        return CommissionBreakdown(
            spread_cost=spread_cost,
            currency=spec.margin_currency,
            details={
                "model": "spread_cost",
                "spread": context.metadata.get('market_conditions', {}).get('spread', 0) if context.metadata else 0
            }
        )


class CompositeCommissionModel(CommissionModel):
    """Combines multiple commission models."""
    
    def __init__(self, models: list):
        self.models = models
    
    def calculate_commission(self, context: TradeContext, spec: ContractSpec) -> CommissionBreakdown:
        total = CommissionBreakdown(currency=spec.margin_currency)
        
        for model in self.models:
            breakdown = model.calculate_commission(context, spec)
            total.commission += breakdown.commission
            total.swap += breakdown.swap
            total.spread_cost += breakdown.spread_cost
            total.other_fees += breakdown.other_fees
            total.details.update(breakdown.details)
        
        total.total = total.commission + total.swap + total.spread_cost + total.other_fees
        return total
    
    def calculate_swap(self, context: TradeContext, spec: ContractSpec, 
                       hold_days: int, current_price: float) -> float:
        total_swap = 0.0
        for model in self.models:
            if hasattr(model, 'calculate_swap'):
                total_swap += model.calculate_swap(context, spec, hold_days, current_price)
        return total_swap


def create_commission_model(model_type: str, **kwargs) -> CommissionModel:
    """Factory function to create commission models."""
    models = {
        "per_lot": PerLotCommissionModel,
        "percentage": PercentageCommissionModel,
        "tiered": TieredCommissionModel,
        "mt5": MT5CommissionModel,
        "spread_cost": SpreadCostModel,
        "composite": CompositeCommissionModel,
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown commission model: {model_type}. Available: {list(models.keys())}")
    
    return models[model_type](**kwargs)


# Preset configurations for common brokers
BROKER_PRESETS = {
    "IC_MARKETS_RAW": {
        "model": "mt5",
        "spec": ContractSpec(
            symbol="XAUUSD",
            lot_size=100.0,
            tick_size=0.01,
            tick_value=1.0,
            commission_per_lot=1.5,  # $1.5 per lot per side
            commission_type=CommissionType.PER_LOT,
            swap_long=-8.0,
            swap_short=-5.0,
            swap_mode="POINTS",
        )
    },
    "PEPPERSTONE_RAZOR": {
        "model": "mt5",
        "spec": ContractSpec(
            symbol="XAUUSD",
            lot_size=100.0,
            tick_size=0.01,
            tick_value=1.0,
            commission_per_lot=1.8,
            commission_type=CommissionType.PER_LOT,
            swap_long=-7.5,
            swap_short=-4.5,
            swap_mode="POINTS",
        )
    },
    "OANDA": {
        "model": "percentage",
        "percentage": 0.00005,  # 0.5 bp
        "per_side": True,
    },
    "FXCM": {
        "model": "per_lot",
        "commission_per_lot": 0.5,  # $0.5 per lot per side (no commission, spread markup)
        "per_side": True,
    },
}
