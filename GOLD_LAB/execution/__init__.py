"""
GOLD LAB Execution Engine Package.

Realistic order management, fill simulation, spread/slippage/commission models.
"""

from .order_manager import (
    Order, OrderManager, OrderSide, OrderType, OrderStatus
)
from .fill_engine import (
    FillEngine, Fill, FillType, CandleData, MarketConditions,
    create_fill_engine
)
from .spread_model import (
    SpreadModel, FixedSpreadModel, HistoricalSpreadModel, DynamicSpreadModel,
    TieredSpreadModel, SpreadMarketConditions,
    create_spread_model
)
from .slippage_model import (
    SlippageModel, FixedSlippageModel, VolumeSlippageModel,
    SquareRootMarketImpactModel, LatencySlippageModel, CompositeSlippageModel,
    MarketConditions as SlippageMarketConditions, Order as SlippageOrder,
    create_slippage_model
)
from .commission_model import (
    CommissionModel, PerLotCommissionModel, PercentageCommissionModel,
    TieredCommissionModel, MT5CommissionModel, SpreadCostModel,
    CompositeCommissionModel, ContractSpec, TradeContext, CommissionBreakdown,
    CommissionType, DEFAULT_XAUUSD_SPEC, BROKER_PRESETS,
    create_commission_model
)

__all__ = [
    # Order Management
    "Order", "OrderManager", "OrderSide", "OrderType", "OrderStatus",
    # Fill Engine
    "FillEngine", "Fill", "FillType", "CandleData", "MarketConditions",
    "create_fill_engine",
    # Spread Models
    "SpreadModel", "FixedSpreadModel", "HistoricalSpreadModel", 
    "DynamicSpreadModel", "TieredSpreadModel", "SpreadMarketConditions",
    "create_spread_model",
    # Slippage Models
    "SlippageModel", "FixedSlippageModel", "VolumeSlippageModel",
    "SquareRootMarketImpactModel", "LatencySlippageModel", "CompositeSlippageModel",
    "SlippageMarketConditions", "SlippageOrder", "create_slippage_model",
    # Commission Models
    "CommissionModel", "PerLotCommissionModel", "PercentageCommissionModel",
    "TieredCommissionModel", "MT5CommissionModel", "SpreadCostModel",
    "CompositeCommissionModel", "ContractSpec", "TradeContext", "CommissionBreakdown",
    "CommissionType", "DEFAULT_XAUUSD_SPEC", "BROKER_PRESETS",
    "create_commission_model",
]

__version__ = "1.0.0"
