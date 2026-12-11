"""
Supply/Demand Zone Detection Engine - Optimized for XAU/USD M5
Detects zones algorithmically from raw price action with NO look-ahead bias.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Literal
from enum import Enum
import pandas as pd
import numpy as np
import uuid


class ZoneStatus(Enum):
    ACTIVE = "Active"
    TOUCHED = "Touched"
    CONSUMED = "Consumed"
    INVALIDATED = "Invalidated"


class ZoneType(Enum):
    DEMAND = "Demand"
    SUPPLY = "Supply"


@dataclass
class Zone:
    """Supply/Demand zone with full metadata."""
    zone_id: str
    zone_type: ZoneType
    timeframe: str
    proximal: float
    distal: float
    created_at: datetime
    confirmed_at: datetime
    invalidation_price: float
    status: ZoneStatus = ZoneStatus.ACTIVE
    base_candles: List[int] = field(default_factory=list)
    move_candles: List[int] = field(default_factory=list)
    strength: float = 0.0
    retest_count: int = 0
    last_retest_at: Optional[datetime] = None
    consumed_at: Optional[datetime] = None
    invalidated_at: Optional[datetime] = None

    def to_dict(self) -> dict:
        return {
            "zone_id": self.zone_id,
            "zone_type": self.zone_type.value,
            "timeframe": self.timeframe,
            "proximal": self.proximal,
            "distal": self.distal,
            "created_at": self.created_at.isoformat(),
            "confirmed_at": self.confirmed_at.isoformat(),
            "invalidation_price": self.invalidation_price,
            "status": self.status.value,
            "base_candles": self.base_candles,
            "move_candles": self.move_candles,
            "strength": self.strength,
            "retest_count": self.retest_count,
            "last_retest_at": self.last_retest_at.isoformat() if self.last_retest_at else None,
            "consumed_at": self.consumed_at.isoformat() if self.consumed_at else None,
            "invalidated_at": self.invalidated_at.isoformat() if self.invalidated_at else None,
        }

    def contains_price(self, price: float) -> bool:
        """Check if price is within zone boundaries.
        For Demand: proximal <= price <= distal (proximal=low, distal=high)
        For Supply: distal <= price <= proximal (proximal=high, distal=low)
        """
        if self.zone_type == ZoneType.DEMAND:
            return self.proximal <= price <= self.distal
        else:
            return self.distal <= price <= self.proximal

    def is_broken(self, price: float, zone_type: ZoneType) -> bool:
        """Check if zone is invalidated by price breaking distal with conviction."""
        if zone_type == ZoneType.DEMAND:
            return price < self.invalidation_price
        else:
            return price > self.invalidation_price


class ZoneDetector:
    """
    Detects supply/demand zones from price action algorithmically.
    
    Patterns:
    - Demand: Drop-Base-Rally (strong rally away from consolidation base)
    - Supply: Rally-Base-Drop (strong drop away from consolidation base)
    
    Uses ONLY historical data available at each point in time (no future candles).
    
    Thresholds tuned for XAU/USD M5:
    - Base candles: small body (< 30% of range), low volume (< 90% of avg)
    - Move candles: large body (> 60% of range), high volume (> 120% of avg), 
      range > 1.0 * ATR
    """

    def __init__(
        self,
        timeframe: str = "M5",
        base_min_candles: int = 3,
        base_max_candles: int = 10,
        move_min_candles: int = 3,
        base_body_threshold: float = 0.30,   # max body/range ratio for base candles
        base_volume_threshold: float = 0.90,  # max volume ratio vs average for base
        move_body_threshold: float = 0.60,    # min body/range ratio for move candles
        move_volume_threshold: float = 1.20,  # min volume ratio vs average for move
        move_min_atr_mult: float = 1.0,       # min move size in ATR units
        lookback_window: int = 100,
    ):
        self.timeframe = timeframe
        self.base_min_candles = base_min_candles
        self.base_max_candles = base_max_candles
        self.move_min_candles = move_min_candles
        self.base_body_threshold = base_body_threshold
        self.base_volume_threshold = base_volume_threshold
        self.move_body_threshold = move_body_threshold
        self.move_volume_threshold = move_volume_threshold
        self.move_min_atr_mult = move_min_atr_mult
        self.lookback_window = lookback_window

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        high = df['high']
        low = df['low']
        close = df['close'].shift(1)
        
        tr1 = high - low
        tr2 = (high - close).abs()
        tr3 = (low - close).abs()
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    def _calculate_candle_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate candle body size, range, and volume metrics."""
        df = df.copy()
        df['range'] = df['high'] - df['low']
        df['body'] = (df['close'] - df['open']).abs()
        df['body_ratio'] = df['body'] / df['range'].replace(0, np.nan)
        df['direction'] = np.where(df['close'] > df['open'], 1, -1)
        
        # Volume metrics
        df['volume_ma'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma'].replace(0, np.nan)
        
        return df

    def _is_base_candle(self, row: pd.Series) -> bool:
        """Check if a candle qualifies as a base candle (small body, low volume)."""
        return (
            row['body_ratio'] <= self.base_body_threshold and
            row['volume_ratio'] <= self.base_volume_threshold and
            not np.isnan(row['body_ratio']) and
            not np.isnan(row['volume_ratio'])
        )

    def _is_move_candle(self, row: pd.Series, direction: int, atr: float) -> bool:
        """Check if a candle qualifies as an explosive move candle."""
        if np.isnan(row['body_ratio']) or np.isnan(row['volume_ratio']) or np.isnan(atr):
            return False
        return (
            row['body_ratio'] >= self.move_body_threshold and
            row['volume_ratio'] >= self.move_volume_threshold and
            row['direction'] == direction and
            row['range'] >= atr * self.move_min_atr_mult
        )

    def _find_base_regions(self, df: pd.DataFrame, end_idx: int) -> List[tuple]:
        """
        Find consolidation base regions ending at or before end_idx.
        Returns list of (start_idx, end_idx) for base regions.
        OPTIMIZED: Only check recent area and use vectorized operations.
        """
        bases = []
        start_search = max(0, end_idx - self.lookback_window)
        
        # Pre-compute base candle mask for vectorized check
        base_mask = df['body_ratio'] <= self.base_body_threshold
        base_mask &= df['volume_ratio'] <= self.base_volume_threshold
        base_mask &= df['body_ratio'].notna()
        base_mask &= df['volume_ratio'].notna()
        
        # Find consecutive base candles
        i = end_idx
        while i >= start_search:
            if not base_mask.iloc[i]:
                i -= 1
                continue
            
            # Found potential base end, check lengths
            for base_len in range(self.base_min_candles, self.base_max_candles + 1):
                start = i - base_len + 1
                if start < start_search:
                    break
                    
                if base_mask.iloc[start:i+1].all():
                    bases.append((start, i))
            
            i -= 1
            
        return bases

    def _detect_demand_zone(self, df: pd.DataFrame, base_start: int, base_end: int, 
                           move_start: int, current_idx: int, atr_series: pd.Series) -> Optional[Zone]:
        """
        Detect demand zone (Drop-Base-Rally).
        Base must be followed by strong bullish move.
        """
        base_candles = df.iloc[base_start:base_end+1]
        move_candles = df.iloc[move_start:current_idx+1]
        
        # Move must be strongly bullish
        move_direction = move_candles['direction'].mean()
        if move_direction <= 0.3:
            return None
            
        # Zone boundaries: proximal = base low (closest to rally), distal = base high
        proximal = base_candles['low'].min()
        distal = base_candles['high'].max()
        
        # Invalidation: break below base low with buffer
        atr_val = atr_series.iloc[base_end] if not np.isnan(atr_series.iloc[base_end]) else (distal - proximal)
        invalidation_price = proximal - atr_val * 0.5
        
        # Calculate strength
        base_quality = 1.0 - (base_candles['body_ratio'].mean() / self.base_body_threshold)
        base_quality = max(0, min(1, base_quality))
        volume_score = min(move_candles['volume_ratio'].mean() / 2.0, 1.0)
        move_length_score = min(len(move_candles) / 5.0, 1.0)
        
        strength = (base_quality * 0.3 + volume_score * 0.3 + move_length_score * 0.4)
        strength = max(0.0, min(1.0, strength))
        
        if strength < 0.3:
            return None
        
        return Zone(
            zone_id=str(uuid.uuid4())[:8],
            zone_type=ZoneType.DEMAND,
            timeframe=self.timeframe,
            proximal=proximal,
            distal=distal,
            created_at=pd.to_datetime(df.iloc[base_end]['timestamp'], unit='ms'),
            confirmed_at=pd.to_datetime(df.iloc[current_idx]['timestamp'], unit='ms'),
            invalidation_price=invalidation_price,
            status=ZoneStatus.ACTIVE,
            base_candles=list(range(base_start, base_end + 1)),
            move_candles=list(range(move_start, current_idx + 1)),
            strength=strength,
        )

    def _detect_supply_zone(self, df: pd.DataFrame, base_start: int, base_end: int,
                           move_start: int, current_idx: int, atr_series: pd.Series) -> Optional[Zone]:
        """
        Detect supply zone (Rally-Base-Drop).
        Base must be followed by strong bearish move.
        """
        base_candles = df.iloc[base_start:base_end+1]
        move_candles = df.iloc[move_start:current_idx+1]
        
        # Move must be strongly bearish
        move_direction = move_candles['direction'].mean()
        if move_direction >= -0.3:
            return None
            
        # Zone boundaries: proximal = base high (closest to drop), distal = base low
        proximal = base_candles['high'].max()
        distal = base_candles['low'].min()
        
        # Invalidation: break above base high with buffer
        atr_val = atr_series.iloc[base_end] if not np.isnan(atr_series.iloc[base_end]) else (proximal - distal)
        invalidation_price = proximal + atr_val * 0.5
        
        # Calculate strength
        base_quality = 1.0 - (base_candles['body_ratio'].mean() / self.base_body_threshold)
        base_quality = max(0, min(1, base_quality))
        volume_score = min(move_candles['volume_ratio'].mean() / 2.0, 1.0)
        move_length_score = min(len(move_candles) / 5.0, 1.0)
        
        strength = (base_quality * 0.3 + volume_score * 0.3 + move_length_score * 0.4)
        strength = max(0.0, min(1.0, strength))
        
        if strength < 0.3:
            return None
        
        return Zone(
            zone_id=str(uuid.uuid4())[:8],
            zone_type=ZoneType.SUPPLY,
            timeframe=self.timeframe,
            proximal=proximal,
            distal=distal,
            created_at=pd.to_datetime(df.iloc[base_end]['timestamp'], unit='ms'),
            confirmed_at=pd.to_datetime(df.iloc[current_idx]['timestamp'], unit='ms'),
            invalidation_price=invalidation_price,
            status=ZoneStatus.ACTIVE,
            base_candles=list(range(base_start, base_end + 1)),
            move_candles=list(range(move_start, current_idx + 1)),
            strength=strength,
        )

    def detect_zones_at_index(self, df: pd.DataFrame, current_idx: int, 
                              atr_series: pd.Series) -> List[Zone]:
        """
        Detect zones that are confirmed at current_idx.
        Only uses data up to current_idx (no look-ahead).
        """
        zones = []
        
        min_required = self.base_min_candles + self.move_min_candles
        if current_idx < min_required:
            return zones
        
        # Find base regions ending before current_idx
        bases = self._find_base_regions(df, current_idx - self.move_min_candles)
        
        for base_start, base_end in bases:
            move_start = base_end + 1
            if move_start + self.move_min_candles - 1 > current_idx:
                continue
                
            atr_val = atr_series.iloc[base_end] if not np.isnan(atr_series.iloc[base_end]) else 1.0
            move_candles = df.iloc[move_start:current_idx+1]
            
            # Quick vectorized check for move candles
            bullish_mask = (
                (move_candles['body_ratio'] >= self.move_body_threshold) &
                (move_candles['volume_ratio'] >= self.move_volume_threshold) &
                (move_candles['direction'] == 1) &
                (move_candles['range'] >= atr_val * self.move_min_atr_mult)
            )
            bearish_mask = (
                (move_candles['body_ratio'] >= self.move_body_threshold) &
                (move_candles['volume_ratio'] >= self.move_volume_threshold) &
                (move_candles['direction'] == -1) &
                (move_candles['range'] >= atr_val * self.move_min_atr_mult)
            )
            
            bullish_moves = bullish_mask.sum()
            bearish_moves = bearish_mask.sum()
            
            # Demand: strong bullish move away from base
            if bullish_moves >= self.move_min_candles:
                zone = self._detect_demand_zone(df, base_start, base_end, 
                                               move_start, current_idx, atr_series)
                if zone:
                    zones.append(zone)
            
            # Supply: strong bearish move away from base
            if bearish_moves >= self.move_min_candles:
                zone = self._detect_supply_zone(df, base_start, base_end,
                                               move_start, current_idx, atr_series)
                if zone:
                    zones.append(zone)
        
        return zones

    def detect_all_zones(self, df: pd.DataFrame) -> List[Zone]:
        """
        Detect all zones in historical data.
        This is for analysis/export - each zone's confirmed_at is when it was detectable.
        OPTIMIZED: Process in chunks, use vectorized operations.
        """
        df = self._calculate_candle_metrics(df)
        atr_series = self._calculate_atr(df)
        
        all_zones = []
        
        # Process in batches for progress tracking
        batch_size = 1000
        for batch_start in range(0, len(df), batch_size):
            batch_end = min(batch_start + batch_size, len(df))
            
            for i in range(batch_start, batch_end):
                zones_at_i = self.detect_zones_at_index(df, i, atr_series)
                all_zones.extend(zones_at_i)
            
            # Progress
            print(f"  Processed {batch_end}/{len(df)} candles...")
        
        # Deduplicate
        return self._deduplicate_zones(all_zones)

    def _deduplicate_zones(self, zones: List[Zone]) -> List[Zone]:
        """Remove overlapping zones, keeping the strongest."""
        if not zones:
            return []
        
        # Sort by confirmed_at, then by strength descending
        zones_sorted = sorted(zones, key=lambda z: (z.confirmed_at, -z.strength))
        
        unique = []
        for zone in zones_sorted:
            overlaps = False
            for existing in unique:
                if (zone.zone_type == existing.zone_type and
                    not (zone.distal > existing.proximal or zone.proximal < existing.distal)):
                    overlaps = True
                    break
            if not overlaps:
                unique.append(zone)
        
        return unique


def load_market_data(bid_path: str, ask_path: str) -> pd.DataFrame:
    """Load and merge bid/ask data to create mid-price OHLCV.
    
    Keeps timestamp in milliseconds for ZoneDetector compatibility.
    """
    bid_df = pd.read_csv(bid_path)
    ask_df = pd.read_csv(ask_path)
    
    # Merge on raw timestamp (milliseconds)
    merged = pd.merge(bid_df, ask_df, on='timestamp', suffixes=('_bid', '_ask'))
    
    # Calculate mid prices
    merged['open'] = (merged['open_bid'] + merged['open_ask']) / 2
    merged['high'] = (merged['high_bid'] + merged['high_ask']) / 2
    merged['low'] = (merged['low_bid'] + merged['low_ask']) / 2
    merged['close'] = (merged['close_bid'] + merged['close_ask']) / 2
    merged['volume'] = (merged['volume_bid'] + merged['volume_ask']) / 2
    merged['spread'] = merged['close_ask'] - merged['close_bid']
    
    # Keep timestamp as milliseconds
    merged = merged.rename(columns={'timestamp': 'timestamp_ms'})
    
    return merged[['timestamp_ms', 'open', 'high', 'low', 'close', 'volume', 'spread']].rename(
        columns={'timestamp_ms': 'timestamp'}
    )


if __name__ == "__main__":
    # Test with sample data
    bid_path = "/workspaces/trading-simulation-stretigy/From date:      Nov 1, 2026, 12:00 AM To date:    Dec 1, 2026, 12:00 AM/xauusd-m5-bid-2026-11-01-2026-12-01.csv"
    ask_path = "/workspaces/trading-simulation-stretigy/From date:      Nov 1, 2026, 12:00 AM To date:    Dec 1, 2026, 12:00 AM/xauusd-m5-ask-2026-11-01-2026-12-01.csv"
    
    print("Loading market data...")
    df = load_market_data(bid_path, ask_path)
    print(f"Loaded {len(df)} candles")
    print(f"First timestamp (ms): {df['timestamp'].iloc[0]}")
    print(f"Date range: {pd.to_datetime(df['timestamp'].iloc[0], unit='ms')} to {pd.to_datetime(df['timestamp'].iloc[-1], unit='ms')}")
    
    print("\nDetecting zones...")
    detector = ZoneDetector(timeframe="M5")
    zones = detector.detect_all_zones(df)
    
    print(f"\nDetected {len(zones)} zones:")
    demand_count = len([z for z in zones if z.zone_type == ZoneType.DEMAND])
    supply_count = len([z for z in zones if z.zone_type == ZoneType.SUPPLY])
    print(f"  Demand: {demand_count}, Supply: {supply_count}")
    
    for z in zones[:30]:  # Show first 30
        print(f"  {z.zone_id} | {z.zone_type.value} | {z.proximal:.2f}-{z.distal:.2f} | "
              f"Created: {z.created_at} | Confirmed: {z.confirmed_at} | Strength: {z.strength:.2f}")
    
    if len(zones) > 30:
        print(f"  ... and {len(zones) - 30} more")
    
    # Export to CSV
    output_path = "/workspaces/trading-simulation-stretigy/GOLD_LAB/data/zones/supply_demand_zones.csv"
    zone_df = pd.DataFrame([z.to_dict() for z in zones])
    zone_df.to_csv(output_path, index=False)
    print(f"\nExported to {output_path}")
