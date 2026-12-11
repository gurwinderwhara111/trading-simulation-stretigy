"""
Spread Modeling for GOLD LAB Execution Engine.

Models bid-ask spread behavior including historical spreads, session-based widening,
and news/event-based volatility adjustments.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, time
from typing import Optional, Dict, List
import numpy as np


@dataclass
class SpreadMarketConditions:
    """Current market conditions for spread calculation."""
    timestamp: datetime
    symbol: str
    session: str = "UNKNOWN"  # "SYDNEY", "TOKYO", "LONDON", "NEW_YORK", "OVERLAP_LONDON_NY", "CLOSED"
    volatility: float = 0.0  # ATR or similar measure
    volume: float = 0.0
    is_news_time: bool = False
    news_impact: float = 0.0  # 0.0 to 1.0
    bid: float = 0.0
    ask: float = 0.0
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class SpreadModel(ABC):
    """Base class for spread models."""
    
    @abstractmethod
    def get_spread(self, conditions: SpreadMarketConditions) -> float:
        """
        Get current spread in price units (e.g., pips for forex, dollars for gold).
        
        Args:
            conditions: Current market conditions
            
        Returns:
            Spread in price units (ask - bid)
        """
        pass
    
    def get_bid_ask(self, mid_price: float, conditions: SpreadMarketConditions) -> tuple:
        """
        Calculate bid/ask from mid price and spread.
        
        Args:
            mid_price: Mid price (bid + ask) / 2
            conditions: Market conditions
            
        Returns:
            (bid, ask) tuple
        """
        spread = self.get_spread(conditions)
        half_spread = spread / 2.0
        return mid_price - half_spread, mid_price + half_spread


class FixedSpreadModel(SpreadModel):
    """Fixed spread model - constant spread regardless of conditions."""
    
    def __init__(self, spread: float):
        """
        Args:
            spread: Fixed spread in price units
        """
        self.spread = spread
    
    def get_spread(self, conditions: SpreadMarketConditions) -> float:
        return self.spread


class HistoricalSpreadModel(SpreadModel):
    """
    Uses actual historical bid/ask spread from data.
    
    Requires data with bid/ask columns or pre-computed spread series.
    """
    
    def __init__(self, spread_data: Dict[datetime, float], default_spread: float = 0.5):
        """
        Args:
            spread_data: Dictionary mapping timestamp to spread value
            default_spread: Fallback spread when timestamp not found
        """
        self.spread_data = spread_data
        self.default_spread = default_spread
        # Sort timestamps for efficient lookup
        self._sorted_timestamps = sorted(spread_data.keys())
    
    def get_spread(self, conditions: SpreadMarketConditions) -> float:
        # Find closest timestamp (exact or previous)
        ts = conditions.timestamp
        if ts in self.spread_data:
            return self.spread_data[ts]
        
        # Binary search for closest previous timestamp
        idx = np.searchsorted(self._sorted_timestamps, ts, side='right') - 1
        if idx >= 0:
            return self.spread_data[self._sorted_timestamps[idx]]
        
        return self.default_spread
    
    @classmethod
    def from_dataframe(cls, df, timestamp_col: str = 'timestamp', 
                       bid_col: str = 'bid', ask_col: str = 'ask',
                       default_spread: float = 0.5):
        """Create from DataFrame with bid/ask columns."""
        spread_data = {}
        for _, row in df.iterrows():
            ts = row[timestamp_col]
            if hasattr(ts, 'to_pydatetime'):
                ts = ts.to_pydatetime()
            spread = row[ask_col] - row[bid_col]
            spread_data[ts] = spread
        return cls(spread_data, default_spread)


class DynamicSpreadModel(SpreadModel):
    """
    Dynamic spread model that widens during:
    - Low liquidity sessions (Asian session, rollover)
    - High volatility periods
    - News events
    - Session overlaps (can be tighter or wider)
    """
    
    # Base spreads per symbol (in price units, e.g., $0.50 for XAUUSD)
    BASE_SPREADS = {
        "XAUUSD": 0.30,   # ~30 cents typical
        "XAUUSDm": 0.30,
        "GOLD": 0.30,
        "EURUSD": 0.0001,  # 1 pip
        "GBPUSD": 0.00015,
        "USDJPY": 0.015,
    }
    
    # Session multipliers (relative to base spread)
    SESSION_MULTIPLIERS = {
        "SYDNEY": 1.5,
        "TOKYO": 1.3,
        "LONDON": 1.0,
        "NEW_YORK": 1.0,
        "OVERLAP_LONDON_NY": 0.8,  # Tightest spreads
        "OVERLAP_TOKYO_LONDON": 1.1,
        "ROLLOVER": 3.0,  # 5pm-6pm NY - very wide
        "CLOSED": 5.0,    # Weekend
    }
    
    # Volatility impact: spread widens with volatility
    VOLATILITY_MULTIPLIER = 0.5  # Additional spread per ATR unit
    
    def __init__(self, symbol: str = "XAUUSD", base_spread: Optional[float] = None,
                 session_multipliers: Optional[Dict[str, float]] = None,
                 volatility_multiplier: float = 0.5):
        """
        Args:
            symbol: Trading symbol
            base_spread: Override base spread (uses BASE_SPREADS default if None)
            session_multipliers: Override session multipliers
            volatility_multiplier: How much volatility widens spread
        """
        self.symbol = symbol
        self.base_spread = base_spread or self.BASE_SPREADS.get(symbol, 0.5)
        self.session_multipliers = session_multipliers or self.SESSION_MULTIPLIERS
        self.volatility_multiplier = volatility_multiplier
    
    def get_session(self, timestamp: datetime) -> str:
        """Determine trading session from timestamp (UTC)."""
        hour = timestamp.hour
        minute = timestamp.minute
        weekday = timestamp.weekday()  # 0=Monday
        
        # Weekend
        if weekday >= 5:  # Saturday, Sunday
            return "CLOSED"
        
        # Rollover (5pm-6pm ET = 21:00-22:00 UTC in winter, 22:00-23:00 in summer)
        # Approximate as 21:00-22:00 UTC
        if hour == 21:
            return "ROLLOVER"
        
        # Session times in UTC (approximate, no DST handling)
        # Sydney: 21:00 - 06:00 UTC
        # Tokyo: 00:00 - 09:00 UTC
        # London: 08:00 - 17:00 UTC
        # New York: 13:00 - 22:00 UTC
        
        if 13 <= hour < 17:  # London/NY overlap
            return "OVERLAP_LONDON_NY"
        elif 8 <= hour < 9:  # Tokyo/London overlap
            return "OVERLAP_TOKYO_LONDON"
        elif 8 <= hour < 17:  # London
            return "LONDON"
        elif 13 <= hour < 22:  # New York
            return "NEW_YORK"
        elif 0 <= hour < 9:  # Tokyo
            return "TOKYO"
        elif 21 <= hour < 24:  # Sydney (late)
            return "SYDNEY"
        else:  # 22-24 and 0-8 gap
            return "SYDNEY"
    
    def get_spread(self, conditions: SpreadMarketConditions) -> float:
        session = conditions.session or self.get_session(conditions.timestamp)
        session_mult = self.session_multipliers.get(session, 1.0)
        
        # Base spread adjusted for session
        spread = self.base_spread * session_mult
        
        # Volatility widening
        if conditions.volatility > 0:
            spread += conditions.volatility * self.volatility_multiplier
        
        # News impact widening
        if conditions.is_news_time:
            spread *= (1.0 + conditions.news_impact * 2.0)  # Up to 3x during high impact news
        
        # Volume impact (low volume = wider spread)
        if conditions.volume > 0:
            # Normalize volume (assume 1000 as baseline)
            vol_ratio = min(1.0, 1000.0 / max(conditions.volume, 1))
            spread *= (1.0 + vol_ratio * 0.5)  # Up to 1.5x for very low volume
        
        return max(spread, 0.01)  # Minimum spread floor


class TieredSpreadModel(SpreadModel):
    """
    Spread model with tiers based on order size (larger orders = wider spread).
    Simulates market depth / liquidity consumption.
    """
    
    def __init__(self, base_model: SpreadModel, 
                 tier_sizes: List[float] = None,
                 tier_multipliers: List[float] = None):
        """
        Args:
            base_model: Underlying spread model
            tier_sizes: Order size thresholds (e.g., [1.0, 5.0, 10.0] lots)
            tier_multipliers: Spread multiplier for each tier
        """
        self.base_model = base_model
        self.tier_sizes = tier_sizes or [1.0, 5.0, 10.0, 20.0]
        self.tier_multipliers = tier_multipliers or [1.0, 1.2, 1.5, 2.0, 3.0]
    
    def get_spread(self, conditions: SpreadMarketConditions) -> float:
        base_spread = self.base_model.get_spread(conditions)
        
        # Find tier based on order size (passed in conditions.metadata)
        order_size = conditions.metadata.get('order_size', 1.0) if conditions.metadata else 1.0
        
        tier_idx = 0
        for i, size in enumerate(self.tier_sizes):
            if order_size > size:
                tier_idx = i + 1
            else:
                break
        
        return base_spread * self.tier_multipliers[tier_idx]


def create_spread_model(model_type: str, **kwargs) -> SpreadModel:
    """Factory function to create spread models."""
    models = {
        "fixed": FixedSpreadModel,
        "historical": HistoricalSpreadModel,
        "dynamic": DynamicSpreadModel,
        "tiered": TieredSpreadModel,
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown spread model: {model_type}. Available: {list(models.keys())}")
    
    return models[model_type](**kwargs)
