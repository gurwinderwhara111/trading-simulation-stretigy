"""
Slippage Modeling for GOLD LAB Execution Engine.

Models slippage - the difference between expected fill price and actual fill price.
Supports fixed, volume-based, volatility-based, and market impact models.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Dict, Any
import numpy as np


@dataclass
class MarketConditions:
    """Market conditions for slippage calculation."""
    timestamp: datetime
    symbol: str
    bid: float
    ask: float
    mid: float
    spread: float
    volume: float = 0.0          # Candle/period volume
    volatility: float = 0.0      # ATR or std dev
    session: str = "UNKNOWN"
    is_news_time: bool = False
    news_impact: float = 0.0
    order_flow_imbalance: float = 0.0  # -1 to 1, positive = buying pressure
    metadata: Dict[str, Any] = None


@dataclass
class Order:
    """Simplified order for slippage calculation."""
    order_id: str
    symbol: str
    side: str          # "BUY" or "SELL"
    order_type: str    # "MARKET", "LIMIT", "STOP", "STOP_LOSS", "TAKE_PROFIT"
    size: float        # In lots
    price: Optional[float] = None  # Limit/stop price
    stop_price: Optional[float] = None


class SlippageModel(ABC):
    """Base class for slippage models."""
    
    @abstractmethod
    def calculate_slippage(self, order: Order, conditions: MarketConditions) -> float:
        """
        Calculate slippage in price units (positive = worse for trader).
        
        For BUY orders: positive slippage = higher fill price (worse)
        For SELL orders: positive slippage = lower fill price (worse)
        
        Args:
            order: Order being filled
            conditions: Current market conditions
            
        Returns:
            Slippage in price units (always >= 0)
        """
        pass
    
    def apply_slippage(self, order: Order, conditions: MarketConditions, 
                       intended_price: float) -> float:
        """
        Apply slippage to intended fill price.
        
        Args:
            order: Order being filled
            conditions: Market conditions
            intended_price: Price without slippage
            
        Returns:
            Actual fill price with slippage applied
        """
        slippage = self.calculate_slippage(order, conditions)
        
        if order.side == "BUY":
            return intended_price + slippage
        else:
            return intended_price - slippage


class FixedSlippageModel(SlippageModel):
    """Fixed slippage per trade (in price units or pips)."""
    
    def __init__(self, slippage: float, in_pips: bool = False, pip_size: float = 0.01):
        """
        Args:
            slippage: Fixed slippage amount
            in_pips: If True, slippage is in pips; otherwise in price units
            pip_size: Pip size for conversion (0.01 for XAUUSD, 0.0001 for major FX)
        """
        self.slippage = slippage
        self.in_pips = in_pips
        self.pip_size = pip_size
    
    def calculate_slippage(self, order: Order, conditions: MarketConditions) -> float:
        if self.in_pips:
            return self.slippage * self.pip_size
        return self.slippage


class VolumeSlippageModel(SlippageModel):
    """
    Slippage based on order size relative to available volume.
    
    Slippage increases when:
    - Order size is large relative to candle volume
    - Market volatility is high
    - Spread is wide
    """
    
    def __init__(self, base_slippage: float = 0.01,
                 volume_impact_factor: float = 0.1,
                 volatility_factor: float = 0.5,
                 max_slippage_multiplier: float = 10.0):
        """
        Args:
            base_slippage: Base slippage in price units
            volume_impact_factor: How much order/volume ratio affects slippage
            volatility_factor: How much volatility (ATR) affects slippage
            max_slippage_multiplier: Cap on slippage multiplier
        """
        self.base_slippage = base_slippage
        self.volume_impact_factor = volume_impact_factor
        self.volatility_factor = volatility_factor
        self.max_slippage_multiplier = max_slippage_multiplier
    
    def calculate_slippage(self, order: Order, conditions: MarketConditions) -> float:
        # Base slippage
        slippage = self.base_slippage
        
        # Volume impact: order size / available volume
        if conditions.volume > 0:
            participation_rate = order.size / conditions.volume
            # Square root model for market impact
            volume_mult = 1.0 + self.volume_impact_factor * np.sqrt(max(participation_rate, 0))
            slippage *= volume_mult
        
        # Volatility impact
        if conditions.volatility > 0:
            # Normalize volatility by price (ATR as % of price)
            vol_pct = conditions.volatility / conditions.mid if conditions.mid > 0 else 0
            vol_mult = 1.0 + self.volatility_factor * vol_pct * 10000  # Scale for readability
            slippage *= min(vol_mult, self.max_slippage_multiplier)
        
        # Spread impact (wider spread = more slippage)
        if conditions.spread > 0:
            spread_pct = conditions.spread / conditions.mid if conditions.mid > 0 else 0
            spread_mult = 1.0 + spread_pct * 100  # 1% spread = 2x slippage
            slippage *= spread_mult
        
        # News impact
        if conditions.is_news_time:
            slippage *= (1.0 + conditions.news_impact * 3.0)
        
        # Order flow imbalance (adverse selection)
        if order.side == "BUY" and conditions.order_flow_imbalance > 0:
            # Buying into buying pressure = more slippage
            slippage *= (1.0 + conditions.order_flow_imbalance * 0.5)
        elif order.side == "SELL" and conditions.order_flow_imbalance < 0:
            # Selling into selling pressure = more slippage
            slippage *= (1.0 + abs(conditions.order_flow_imbalance) * 0.5)
        
        return max(slippage, 0.0)


class SquareRootMarketImpactModel(SlippageModel):
    """
    Almgren-Chriss style square-root market impact model.
    
    Slippage = spread_cost + temporary_impact + permanent_impact
    
    Temporary impact ~ σ * √(Q/V)  (execution cost)
    Permanent impact ~ σ * (Q/V)    (information cost)
    """
    
    def __init__(self, 
                 volatility_estimator: str = "atr",  # "atr" or "std"
                 temporary_impact_coeff: float = 0.1,
                 permanent_impact_coeff: float = 0.05,
                 spread_cost_coeff: float = 0.5):
        """
        Args:
            volatility_estimator: How to estimate volatility
            temporary_impact_coeff: Coefficient for temporary impact
            permanent_impact_coeff: Coefficient for permanent impact  
            spread_cost_coeff: Fraction of spread paid (0.5 = half spread)
        """
        self.volatility_estimator = volatility_estimator
        self.temporary_impact_coeff = temporary_impact_coeff
        self.permanent_impact_coeff = permanent_impact_coeff
        self.spread_cost_coeff = spread_cost_coeff
    
    def calculate_slippage(self, order: Order, conditions: MarketConditions) -> float:
        # Spread cost (half spread typically)
        spread_cost = conditions.spread * self.spread_cost_coeff
        
        # Volatility (use ATR or fallback)
        volatility = conditions.volatility
        if volatility <= 0:
            volatility = conditions.mid * 0.001  # 0.1% default
        
        # Participation rate
        if conditions.volume > 0:
            participation = order.size / conditions.volume
        else:
            participation = 0.01  # Assume 1% if no volume data
        
        # Square root temporary impact
        temp_impact = self.temporary_impact_coeff * volatility * np.sqrt(participation)
        
        # Linear permanent impact
        perm_impact = self.permanent_impact_coeff * volatility * participation
        
        total_slippage = spread_cost + temp_impact + perm_impact
        
        # News/volatility regime adjustment
        if conditions.is_news_time:
            total_slippage *= (1.0 + conditions.news_impact * 2.0)
        
        return max(total_slippage, 0.0)


class LatencySlippageModel(SlippageModel):
    """
    Slippage due to execution latency.
    
    Price moves during the time between signal generation and fill.
    """
    
    def __init__(self, latency_ms: float = 100.0,
                 price_velocity_factor: float = 1.0):
        """
        Args:
            latency_ms: Round-trip latency in milliseconds
            price_velocity_factor: Scaling factor for price movement per ms
        """
        self.latency_ms = latency_ms
        self.price_velocity_factor = price_velocity_factor
    
    def calculate_slippage(self, order: Order, conditions: MarketConditions) -> float:
        # Estimate price velocity from volatility
        # Volatility per minute -> per millisecond
        if conditions.volatility > 0:
            # Assume volatility is per minute (ATR on M1)
            vol_per_ms = conditions.volatility / 60000.0
        else:
            vol_per_ms = conditions.mid * 0.0001 / 60000.0  # Default 10 pips/min
        
        # Random walk during latency
        price_move = vol_per_ms * np.sqrt(self.latency_ms) * self.price_velocity_factor
        
        # Directional bias from order flow
        if conditions.order_flow_imbalance != 0:
            bias = conditions.order_flow_imbalance * 0.1
            if order.side == "BUY":
                price_move *= (1 + bias)
            else:
                price_move *= (1 - bias)
        
        return abs(price_move)


class CompositeSlippageModel(SlippageModel):
    """Combines multiple slippage models."""
    
    def __init__(self, models: list, weights: list = None):
        """
        Args:
            models: List of SlippageModel instances
            weights: Optional weights for each model (normalized to sum=1)
        """
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        
        if len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")
    
    def calculate_slippage(self, order: Order, conditions: MarketConditions) -> float:
        total = 0.0
        for model, weight in zip(self.models, self.weights):
            total += model.calculate_slippage(order, conditions) * weight
        return total


def create_slippage_model(model_type: str, **kwargs) -> SlippageModel:
    """Factory function to create slippage models."""
    models = {
        "fixed": FixedSlippageModel,
        "volume": VolumeSlippageModel,
        "sqrt_impact": SquareRootMarketImpactModel,
        "latency": LatencySlippageModel,
        "composite": CompositeSlippageModel,
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown slippage model: {model_type}. Available: {list(models.keys())}")
    
    return models[model_type](**kwargs)
