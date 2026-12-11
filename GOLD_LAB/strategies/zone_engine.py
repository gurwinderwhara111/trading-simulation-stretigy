"""
Zone Engine - Incremental zone detection and management for replay/backtesting.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict, Literal
from enum import Enum
import pandas as pd
import numpy as np

from .zone_detector import ZoneDetector, Zone, ZoneType, ZoneStatus


@dataclass
class ZoneRetest:
    """Record of a zone retest."""
    zone_id: str
    retest_at: datetime
    price: float
    candle_idx: int
    reacted: bool  # Did price bounce from zone?


class ZoneEngine:
    """
    Manages supply/demand zones incrementally as new candles arrive.
    
    Features:
    - Runs ZoneDetector incrementally (no look-ahead)
    - Maintains active zones list
    - Updates zone status on each candle (touched, consumed, invalidated)
    - Tracks zone retests
    - Provides get_active_zones(current_price) method
    """

    def __init__(
        self,
        detector: Optional[ZoneDetector] = None,
        timeframe: str = "M5",
        touch_buffer_atr_mult: float = 0.1,  # Buffer for "touching" zone
        consumption_atr_mult: float = 0.3,   # Buffer for "consuming" zone
    ):
        self.detector = detector or ZoneDetector(timeframe=timeframe)
        self.timeframe = timeframe
        self.touch_buffer_atr_mult = touch_buffer_atr_mult
        self.consumption_atr_mult = consumption_atr_mult
        
        # State
        self.all_zones: List[Zone] = []
        self.active_zones: List[Zone] = []
        self.retests: List[ZoneRetest] = []
        self.current_idx: int = -1
        self.df: Optional[pd.DataFrame] = None
        self.atr_series: Optional[pd.Series] = None
        
        # For incremental detection - track what we've processed
        self._last_detection_idx: int = -1

    def initialize(self, df: pd.DataFrame):
        """Initialize with full historical data (for replay)."""
        self.df = self.detector._calculate_candle_metrics(df.copy())
        self.atr_series = self.detector._calculate_atr(self.df)
        self.current_idx = -1
        self._last_detection_idx = -1
        self.all_zones = []
        self.active_zones = []
        self.retests = []

    def next_candle(self) -> Optional[pd.Series]:
        """Advance to next candle and return it. Returns None if no more data."""
        if self.df is None or self.current_idx + 1 >= len(self.df):
            return None
        
        self.current_idx += 1
        candle = self.df.iloc[self.current_idx]
        
        # Detect new zones confirmed at this candle
        self._detect_new_zones()
        
        # Update existing zone statuses
        self._update_zone_statuses(candle)
        
        return candle

    def _detect_new_zones(self):
        """Detect zones confirmed at current_idx (incremental, no look-ahead)."""
        if self.current_idx < 0:
            return
            
        new_zones = self.detector.detect_zones_at_index(
            self.df, self.current_idx, self.atr_series
        )
        
        for zone in new_zones:
            # Check if we already have this zone (avoid duplicates)
            is_duplicate = False
            for existing in self.all_zones:
                if (existing.zone_type == zone.zone_type and
                    abs(existing.proximal - zone.proximal) < 0.01 and
                    abs(existing.distal - zone.distal) < 0.01):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                self.all_zones.append(zone)
                self.active_zones.append(zone)

    def _update_zone_statuses(self, candle: pd.Series):
        """Update status of all active zones based on current candle."""
        current_price = candle['close']
        high = candle['high']
        low = candle['low']
        atr = self.atr_series.iloc[self.current_idx] if not np.isnan(self.atr_series.iloc[self.current_idx]) else 1.0
        
        zones_to_remove = []
        
        for zone in self.active_zones:
            # Check invalidation first
            if zone.zone_type == ZoneType.DEMAND:
                if low < zone.invalidation_price:
                    zone.status = ZoneStatus.INVALIDATED
                    zone.invalidated_at = pd.to_datetime(candle['timestamp'], unit='ms')
                    zones_to_remove.append(zone)
                    continue
            else:  # SUPPLY
                if high > zone.invalidation_price:
                    zone.status = ZoneStatus.INVALIDATED
                    zone.invalidated_at = pd.to_datetime(candle['timestamp'], unit='ms')
                    zones_to_remove.append(zone)
                    continue
            
            # Check touch/consumption
            touch_buffer = atr * self.touch_buffer_atr_mult
            consumption_buffer = atr * self.consumption_atr_mult
            
            if zone.zone_type == ZoneType.DEMAND:
                # Demand zone: price comes down to zone
                zone_low = zone.distal - touch_buffer
                zone_consumed = zone.distal - consumption_buffer
                
                if low <= zone_low:
                    if zone.status == ZoneStatus.ACTIVE:
                        zone.status = ZoneStatus.TOUCHED
                    
                    # Check for retest reaction (bounce)
                    if low <= zone_consumed:
                        zone.status = ZoneStatus.CONSUMED
                        zone.consumed_at = pd.to_datetime(candle['timestamp'], unit='ms')
                        zones_to_remove.append(zone)
                    else:
                        # Record retest
                        self._record_retest(zone, candle, reacted=(current_price > zone.distal))
                        
            else:  # SUPPLY
                # Supply zone: price goes up to zone
                zone_high = zone.proximal + touch_buffer
                zone_consumed = zone.proximal + consumption_buffer
                
                if high >= zone_high:
                    if zone.status == ZoneStatus.ACTIVE:
                        zone.status = ZoneStatus.TOUCHED
                    
                    if high >= zone_consumed:
                        zone.status = ZoneStatus.CONSUMED
                        zone.consumed_at = pd.to_datetime(candle['timestamp'], unit='ms')
                        zones_to_remove.append(zone)
                    else:
                        # Record retest
                        self._record_retest(zone, candle, reacted=(current_price < zone.proximal))
        
        # Remove consumed/invalidated zones from active list
        for zone in zones_to_remove:
            if zone in self.active_zones:
                self.active_zones.remove(zone)

    def _record_retest(self, zone: Zone, candle: pd.Series, reacted: bool):
        """Record a zone retest."""
        retest = ZoneRetest(
            zone_id=zone.zone_id,
            retest_at=pd.to_datetime(candle['timestamp'], unit='ms'),
            price=candle['close'],
            candle_idx=self.current_idx,
            reacted=reacted
        )
        self.retests.append(retest)
        zone.retest_count += 1
        zone.last_retest_at = retest.retest_at

    def get_active_zones(self, current_price: Optional[float] = None) -> List[Zone]:
        """
        Get currently active zones.
        Optionally filter by proximity to current_price.
        """
        if current_price is None:
            return self.active_zones.copy()
        
        # Return zones sorted by proximity to current price
        zones_with_dist = []
        for zone in self.active_zones:
            if zone.zone_type == ZoneType.DEMAND:
                dist = current_price - zone.proximal
            else:
                dist = zone.distal - current_price
            zones_with_dist.append((zone, abs(dist)))
        
        zones_with_dist.sort(key=lambda x: x[1])
        return [z for z, _ in zones_with_dist]

    def get_zones_for_backtest(self, simulation_time: datetime) -> List[Zone]:
        """
        Get zones that are confirmed and valid at simulation_time.
        CRITICAL: Only returns zones where confirmed_at <= simulation_time.
        This prevents look-ahead bias in backtesting.
        """
        valid_zones = []
        for zone in self.all_zones:
            if zone.confirmed_at <= simulation_time:
                # Check if zone was still active at simulation_time
                if zone.status == ZoneStatus.ACTIVE or zone.status == ZoneStatus.TOUCHED:
                    valid_zones.append(zone)
                elif zone.consumed_at and zone.consumed_at > simulation_time:
                    valid_zones.append(zone)
                elif zone.invalidated_at and zone.invalidated_at > simulation_time:
                    valid_zones.append(zone)
        return valid_zones

    def export_zones(self, output_path: str):
        """Export all detected zones to CSV."""
        zone_data = [z.to_dict() for z in self.all_zones]
        df = pd.DataFrame(zone_data)
        df.to_csv(output_path, index=False)
        print(f"Exported {len(df)} zones to {output_path}")

    def get_stats(self) -> Dict:
        """Get engine statistics."""
        status_counts = {}
        for zone in self.all_zones:
            status_counts[zone.status.value] = status_counts.get(zone.status.value, 0) + 1
        
        type_counts = {}
        for zone in self.all_zones:
            type_counts[zone.zone_type.value] = type_counts.get(zone.zone_type.value, 0) + 1
        
        return {
            "total_zones": len(self.all_zones),
            "active_zones": len(self.active_zones),
            "by_status": status_counts,
            "by_type": type_counts,
            "total_retests": len(self.retests),
            "current_candle": self.current_idx,
        }


def run_full_detection(bid_path: str, ask_path: str, output_path: str) -> ZoneEngine:
    """Convenience function to run full detection and export."""
    from .zone_detector import load_market_data
    
    df = load_market_data(bid_path, ask_path)
    
    engine = ZoneEngine()
    engine.initialize(df)
    
    # Process all candles
    while engine.next_candle() is not None:
        pass
    
    engine.export_zones(output_path)
    return engine


if __name__ == "__main__":
    bid_path = "/workspaces/trading-simulation-stretigy/From date:      Nov 1, 2026, 12:00 AM To date:    Dec 1, 2026, 12:00 AM/xauusd-m5-bid-2026-11-01-2026-12-01.csv"
    ask_path = "/workspaces/trading-simulation-stretigy/From date:      Nov 1, 2026, 12:00 AM To date:    Dec 1, 2026, 12:00 AM/xauusd-m5-ask-2026-11-01-2026-12-01.csv"
    output_path = "/workspaces/trading-simulation-stretigy/GOLD_LAB/data/zones/supply_demand_zones.csv"
    
    engine = run_full_detection(bid_path, ask_path, output_path)
    print(f"\nEngine stats: {engine.get_stats()}")
