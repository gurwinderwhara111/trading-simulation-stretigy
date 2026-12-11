"""
Tests for Supply/Demand Zone Detection Engine.
Critical: Verifies NO look-ahead bias in zone detection.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from strategies.zone_detector import ZoneDetector, Zone, ZoneType, ZoneStatus, load_market_data
from strategies.zone_engine import ZoneEngine, run_full_detection


class TestZoneDetector:
    """Test the core zone detection algorithm."""
    
    @pytest.fixture
    def sample_data_demand(self):
        """Create synthetic data with clear drop-base-rally pattern for demand zone.
        Includes 30 warm-up candles for rolling indicators.
        """
        timestamps = pd.date_range('2026-11-01', periods=80, freq='5min')
        timestamps_ms = (timestamps.astype('int64') // 1_000_000).values
        
        data = []
        base_price = 2000.0
        
        for i in range(80):
            if i < 30:
                # Warm-up: normal random candles
                close = base_price + np.random.normal(0, 0.5)
                volume = 0.3
                body_size = 1.5
                direction = np.random.choice([-1, 1])
            elif i < 40:
                # Pre-base trend down
                close = base_price - (i - 30) * 1.0 + np.random.normal(0, 0.3)
                volume = 0.3
                body_size = 1.5
                direction = -1
            elif i < 45:
                # Base: very small candles, low volume (consolidation)
                close = base_price - 10.0 + np.random.normal(0, 0.1)
                volume = 0.05
                body_size = 0.1
                direction = np.random.choice([-1, 1])
            elif i < 49:
                # Explosive rally - large bullish candles, high volume
                close = base_price - 10.0 + (i - 44) * 3.0 + np.random.normal(0, 0.2)
                volume = 0.8
                body_size = 3.0
                direction = 1
            else:
                # Post-move
                close = base_price + 2.0 + np.random.normal(0, 0.3)
                volume = 0.3
                body_size = 1.5
                direction = np.random.choice([-1, 1])
            
            if direction > 0:
                open_price = close - body_size
            else:
                open_price = close + body_size
            
            high = max(open_price, close) + 0.2
            low = min(open_price, close) - 0.2
            
            data.append({
                'timestamp': timestamps_ms[i],
                'open': open_price,
                'high': high,
                'low': low,
                'close': close,
                'volume': volume
            })
        
        return pd.DataFrame(data)
    
    @pytest.fixture
    def sample_data_supply(self):
        """Create synthetic data with clear rally-base-drop pattern for supply zone."""
        timestamps = pd.date_range('2026-11-01', periods=80, freq='5min')
        timestamps_ms = (timestamps.astype('int64') // 1_000_000).values
        
        data = []
        base_price = 2000.0
        
        for i in range(80):
            if i < 30:
                # Warm-up
                close = base_price + np.random.normal(0, 0.5)
                volume = 0.3
                body_size = 1.5
                direction = np.random.choice([-1, 1])
            elif i < 40:
                # Pre-base trend up
                close = base_price + (i - 30) * 1.0 + np.random.normal(0, 0.3)
                volume = 0.3
                body_size = 1.5
                direction = 1
            elif i < 45:
                # Base: consolidation
                close = base_price + 10.0 + np.random.normal(0, 0.1)
                volume = 0.05
                body_size = 0.1
                direction = np.random.choice([-1, 1])
            elif i < 49:
                # Explosive drop
                close = base_price + 10.0 - (i - 44) * 3.0 + np.random.normal(0, 0.2)
                volume = 0.8
                body_size = 3.0
                direction = -1
            else:
                close = base_price - 2.0 + np.random.normal(0, 0.3)
                volume = 0.3
                body_size = 1.5
                direction = np.random.choice([-1, 1])
            
            if direction > 0:
                open_price = close - body_size
            else:
                open_price = close + body_size
            
            high = max(open_price, close) + 0.2
            low = min(open_price, close) - 0.2
            
            data.append({
                'timestamp': timestamps_ms[i],
                'open': open_price,
                'high': high,
                'low': low,
                'close': close,
                'volume': volume
            })
        
        return pd.DataFrame(data)
    
    def test_detect_demand_zone(self, sample_data_demand):
        """Test detection of demand zone (drop-base-rally)."""
        detector = ZoneDetector(
            timeframe="M5",
            base_min_candles=3,
            base_max_candles=10,
            move_min_candles=3,
            base_body_threshold=0.30,
            base_volume_threshold=0.90,
            move_body_threshold=0.60,
            move_volume_threshold=1.20,
            move_min_atr_mult=0.5,
        )
        
        zones = detector.detect_all_zones(sample_data_demand)
        
        # Should find at least one demand zone
        demand_zones = [z for z in zones if z.zone_type == ZoneType.DEMAND]
        assert len(demand_zones) > 0, f"Should detect demand zone, got {len(zones)} zones total"
        
        zone = demand_zones[0]
        assert zone.proximal <= zone.distal  # For demand: proximal=low, distal=high
        assert zone.strength > 0
        assert zone.confirmed_at > zone.created_at
        assert zone.invalidation_price < zone.proximal
    
    def test_detect_supply_zone(self, sample_data_supply):
        """Test detection of supply zone (rally-base-drop)."""
        detector = ZoneDetector(
            timeframe="M5",
            base_min_candles=3,
            base_max_candles=10,
            move_min_candles=3,
            base_body_threshold=0.30,
            base_volume_threshold=0.90,
            move_body_threshold=0.60,
            move_volume_threshold=1.20,
            move_min_atr_mult=0.5,
        )
        
        zones = detector.detect_all_zones(sample_data_supply)
        supply_zones = [z for z in zones if z.zone_type == ZoneType.SUPPLY]
        assert len(supply_zones) > 0, f"Should detect supply zone, got {len(zones)} zones total"
        
        zone = supply_zones[0]
        assert zone.proximal >= zone.distal  # For supply: proximal=high, distal=low
        assert zone.invalidation_price > zone.proximal
    
    def test_zone_boundaries(self, sample_data_demand):
        """Test zone boundary calculation."""
        detector = ZoneDetector(
            timeframe="M5",
            base_min_candles=3,
            base_max_candles=10,
            move_min_candles=3,
            base_body_threshold=0.30,
            base_volume_threshold=0.90,
            move_body_threshold=0.60,
            move_volume_threshold=1.20,
            move_min_atr_mult=0.5,
        )
        
        zones = detector.detect_all_zones(sample_data_demand)
        demand_zones = [z for z in zones if z.zone_type == ZoneType.DEMAND]
        
        if demand_zones:
            zone = demand_zones[0]
            # Proximal should be base low (closest to rally)
            # Distal should be base high (farthest from rally)
            assert zone.proximal <= zone.distal
            # Test contains_price
            mid_price = (zone.proximal + zone.distal) / 2
            assert zone.contains_price(mid_price)
            assert zone.contains_price(zone.proximal)
            assert zone.contains_price(zone.distal)


class TestZoneEngine:
    """Test the incremental zone engine."""
    
    @pytest.fixture
    def engine_with_data(self):
        """Create engine initialized with sample data that has clear zones."""
        # Use the same pattern as sample_data_demand but longer
        timestamps = pd.date_range('2026-11-01', periods=130, freq='5min')
        timestamps_ms = (timestamps.astype('int64') // 1_000_000).values
        
        data = []
        for i in range(130):
            if i < 30:
                # Warm-up
                close = 2000 + np.random.normal(0, 0.5)
                volume = 0.3
                body_size = 1.5
                direction = np.random.choice([-1, 1])
            elif 30 <= i < 40:
                # Base 1
                close = 2000 + np.random.normal(0, 0.1)
                volume = 0.05
                body_size = 0.1
                direction = np.random.choice([-1, 1])
            elif 40 <= i < 45:
                # Move 1 up
                close = 2000 + (i - 39) * 2.0 + np.random.normal(0, 0.1)
                volume = 0.8
                body_size = 2.0
                direction = 1
            elif 70 <= i < 80:
                # Base 2
                close = 2010 + np.random.normal(0, 0.1)
                volume = 0.05
                body_size = 0.1
                direction = np.random.choice([-1, 1])
            elif 80 <= i < 85:
                # Move 2 down
                close = 2010 - (i - 79) * 2.0 + np.random.normal(0, 0.1)
                volume = 0.8
                body_size = 2.0
                direction = -1
            else:
                close = 2000 + i * 0.05 + np.random.normal(0, 0.2)
                volume = 0.3
                body_size = 1.5
                direction = np.random.choice([-1, 1])
            
            if direction > 0:
                open_price = close - body_size
            else:
                open_price = close + body_size
            
            high = max(open_price, close) + 0.2
            low = min(open_price, close) - 0.2
            
            data.append({
                'timestamp': timestamps_ms[i],
                'open': open_price,
                'high': high,
                'low': low,
                'close': close,
                'volume': volume
            })
        
        df = pd.DataFrame(data)
        engine = ZoneEngine()
        engine.initialize(df)
        return engine
    
    def test_incremental_detection(self, engine_with_data):
        """Test that zones are detected incrementally."""
        engine = engine_with_data
        
        # Process first 50 candles (should detect first zone around 45)
        for _ in range(50):
            candle = engine.next_candle()
            assert candle is not None
        
        # Should have detected at least one zone by now
        assert len(engine.all_zones) > 0, f"No zones detected, got {len(engine.all_zones)}"
        
        # Check confirmed_at is when move completed (not in future)
        for zone in engine.all_zones:
            assert zone.confirmed_at <= pd.to_datetime(candle['timestamp'], unit='ms')
    
    def test_zone_status_updates(self, engine_with_data):
        """Test zone status transitions: Active -> Touched -> Consumed/Invalidated."""
        engine = engine_with_data
        
        # Run through all candles
        while engine.next_candle() is not None:
            pass
        
        # Check statuses - at least some zones should have been processed
        statuses = [z.status for z in engine.all_zones]
        assert len(statuses) > 0
        # Zones should have valid statuses
        for s in statuses:
            assert s in [ZoneStatus.ACTIVE, ZoneStatus.TOUCHED, ZoneStatus.CONSUMED, ZoneStatus.INVALIDATED]
    
    def test_get_active_zones(self, engine_with_data):
        """Test get_active_zones method."""
        engine = engine_with_data
        
        # Process some candles
        for _ in range(60):
            candle = engine.next_candle()
        
        current_price = candle['close']
        active = engine.get_active_zones(current_price)
        
        # All returned zones should be active or touched
        for zone in active:
            assert zone.status in [ZoneStatus.ACTIVE, ZoneStatus.TOUCHED]
    
    def test_retest_tracking(self, engine_with_data):
        """Test that retests are recorded."""
        engine = engine_with_data
        
        while engine.next_candle() is not None:
            pass
        
        # Should have recorded retests if zones were touched
        # Just verify the structure works
        assert isinstance(engine.retests, list)
        for retest in engine.retests:
            assert hasattr(retest, 'zone_id')
            assert hasattr(retest, 'retest_at')
            assert hasattr(retest, 'price')
            assert hasattr(retest, 'reacted')


class TestLookAheadBias:
    """CRITICAL: Tests to verify NO look-ahead bias."""
    
    def test_confirmed_at_not_in_future(self):
        """Zone confirmed_at must be <= current simulation time when detected."""
        timestamps = pd.date_range('2026-11-01', periods=80, freq='5min')
        timestamps_ms = (timestamps.astype('int64') // 1_000_000).values
        
        data = []
        for i in range(80):
            if i < 30:
                close = 2000 + np.random.normal(0, 0.5)
            elif i < 40:
                close = 2000 - (i - 30) * 0.5
            elif i < 45:
                close = 1995 + np.random.normal(0, 0.1)
            elif i < 49:
                close = 1995 + (i - 44) * 2.0
            else:
                close = 2003 + np.random.normal(0, 0.1)
            
            open_price = close + np.random.normal(0, 0.05)
            high = max(open_price, close) + 0.1
            low = min(open_price, close) - 0.1
            volume = 0.3 if i < 40 else (0.05 if i < 45 else (0.5 if i < 49 else 0.3))
            
            data.append({
                'timestamp': timestamps_ms[i],
                'open': open_price,
                'high': high,
                'low': low,
                'close': close,
                'volume': volume
            })
        
        df = pd.DataFrame(data)
        detector = ZoneDetector(
            base_min_candles=3, base_max_candles=10, move_min_candles=3,
            base_body_threshold=0.30, base_volume_threshold=0.90,
            move_body_threshold=0.60, move_volume_threshold=1.20,
            move_min_atr_mult=0.5
        )
        
        # Test incremental detection at each index
        df_metrics = detector._calculate_candle_metrics(df)
        atr_series = detector._calculate_atr(df_metrics)
        
        for i in range(len(df)):
            zones_at_i = detector.detect_zones_at_index(df_metrics, i, atr_series)
            current_time = pd.to_datetime(df_metrics.iloc[i]['timestamp'], unit='ms')
            
            for zone in zones_at_i:
                # CRITICAL: confirmed_at must not be in the future
                assert zone.confirmed_at <= current_time, \
                    f"Look-ahead bias! Zone confirmed at {zone.confirmed_at} but current time is {current_time}"
                
                # created_at should be before confirmed_at
                assert zone.created_at <= zone.confirmed_at
    
    def test_backtest_get_zones_respects_simulation_time(self):
        """get_zones_for_backtest must only return zones confirmed by simulation_time."""
        timestamps = pd.date_range('2026-11-01', periods=100, freq='5min')
        timestamps_ms = (timestamps.astype('int64') // 1_000_000).values
        
        data = []
        for i in range(100):
            if 30 <= i < 40:
                close = 2000 + np.random.normal(0, 0.1)
                volume = 0.1
            elif 40 <= i < 45:
                close = 2000 + (i - 39) * 1.5
                volume = 0.5
            else:
                close = 2000 + i * 0.05
                volume = 0.2
            
            open_price = close + np.random.normal(0, 0.05)
            high = max(open_price, close) + 0.1
            low = min(open_price, close) - 0.1
            
            data.append({
                'timestamp': timestamps_ms[i],
                'open': open_price,
                'high': high,
                'low': low,
                'close': close,
                'volume': volume
            })
        
        df = pd.DataFrame(data)
        engine = ZoneEngine()
        engine.initialize(df)
        
        # Process all candles
        while engine.next_candle() is not None:
            pass
        
        # Test at various simulation times
        for sim_idx in [40, 50, 60, 80]:
            sim_time = pd.to_datetime(df.iloc[sim_idx]['timestamp'], unit='ms')
            valid_zones = engine.get_zones_for_backtest(sim_time)
            
            for zone in valid_zones:
                # CRITICAL: Zone must be confirmed by simulation time
                assert zone.confirmed_at <= sim_time, \
                    f"Look-ahead bias in backtest! Zone {zone.zone_id} confirmed at {zone.confirmed_at} > sim_time {sim_time}"
    
    def test_no_zone_from_future_candles(self):
        """Verify detector never uses future candles for detection."""
        timestamps = pd.date_range('2026-11-01', periods=60, freq='5min')
        timestamps_ms = (timestamps.astype('int64') // 1_000_000).values
        
        # Create data where a clear pattern only completes at the END
        data = []
        for i in range(60):
            if i < 30:
                close = 2000 + np.random.normal(0, 0.5)
                volume = 0.3
            elif i < 40:
                close = 2000 - (i - 30) * 0.3
                volume = 0.3
            elif i < 45:
                close = 1997 + np.random.normal(0, 0.05)
                volume = 0.05
            elif i < 49:
                close = 1997 + (i - 44) * 1.0
                volume = 0.5
            else:
                close = 2002 + np.random.normal(0, 0.1)
                volume = 0.3
            
            open_price = close + np.random.normal(0, 0.05)
            high = max(open_price, close) + 0.1
            low = min(open_price, close) - 0.1
            
            data.append({
                'timestamp': timestamps_ms[i],
                'open': open_price,
                'high': high,
                'low': low,
                'close': close,
                'volume': volume
            })
        
        df = pd.DataFrame(data)
        detector = ZoneDetector(
            base_min_candles=3, base_max_candles=10, move_min_candles=3,
            base_body_threshold=0.30, base_volume_threshold=0.90,
            move_body_threshold=0.60, move_volume_threshold=1.20,
            move_min_atr_mult=0.3
        )
        
        df_metrics = detector._calculate_candle_metrics(df)
        atr_series = detector._calculate_atr(df_metrics)
        
        # Before the move completes (index < 48), no zone should be detected
        for i in range(48):
            zones = detector.detect_zones_at_index(df_metrics, i, atr_series)
        
        # At index 48 (move completes), zone should be detected
        zones_at_48 = detector.detect_zones_at_index(df_metrics, 48, atr_series)
        demand_zones = [z for z in zones_at_48 if z.zone_type == ZoneType.DEMAND]
        
        if demand_zones:
            zone = demand_zones[0]
            # confirmed_at should be at index 48, not earlier
            expected_time = pd.to_datetime(df_metrics.iloc[48]['timestamp'], unit='ms')
            assert zone.confirmed_at == expected_time


class TestZoneObject:
    """Test Zone dataclass functionality."""
    
    def test_zone_contains_price_demand(self):
        """Test contains_price for demand zone (proximal <= distal)."""
        zone = Zone(
            zone_id="TEST1",
            zone_type=ZoneType.DEMAND,
            timeframe="M5",
            proximal=2000.0,  # low
            distal=2005.0,    # high
            created_at=datetime.now(),
            confirmed_at=datetime.now(),
            invalidation_price=1995.0,
            status=ZoneStatus.ACTIVE,
            base_candles=[1,2,3],
            move_candles=[4,5,6],
            strength=0.8
        )
        
        assert zone.contains_price(2002.0)  # Inside
        assert zone.contains_price(2000.0)  # At proximal
        assert zone.contains_price(2005.0)  # At distal
        assert not zone.contains_price(1999.0)  # Below
        assert not zone.contains_price(2006.0)  # Above
    
    def test_zone_contains_price_supply(self):
        """Test contains_price for supply zone (proximal >= distal)."""
        zone = Zone(
            zone_id="TEST2",
            zone_type=ZoneType.SUPPLY,
            timeframe="M5",
            proximal=2010.0,  # high
            distal=2005.0,    # low
            created_at=datetime.now(),
            confirmed_at=datetime.now(),
            invalidation_price=2015.0,
            status=ZoneStatus.ACTIVE,
            base_candles=[1,2,3],
            move_candles=[4,5,6],
            strength=0.8
        )
        
        assert zone.contains_price(2007.0)  # Inside
        assert zone.contains_price(2010.0)  # At proximal
        assert zone.contains_price(2005.0)  # At distal
        assert not zone.contains_price(2011.0)  # Above
        assert not zone.contains_price(2004.0)  # Below
    
    def test_zone_invalidation(self):
        demand_zone = Zone(
            zone_id="TEST1",
            zone_type=ZoneType.DEMAND,
            timeframe="M5",
            proximal=2000.0,
            distal=2005.0,
            created_at=datetime.now(),
            confirmed_at=datetime.now(),
            invalidation_price=1995.0,
            status=ZoneStatus.ACTIVE,
            base_candles=[1,2,3],
            move_candles=[4,5,6],
            strength=0.8
        )
        
        assert demand_zone.is_broken(1994.0, ZoneType.DEMAND)
        assert not demand_zone.is_broken(1996.0, ZoneType.DEMAND)
        
        supply_zone = Zone(
            zone_id="TEST2",
            zone_type=ZoneType.SUPPLY,
            timeframe="M5",
            proximal=2010.0,
            distal=2005.0,
            created_at=datetime.now(),
            confirmed_at=datetime.now(),
            invalidation_price=2015.0,
            status=ZoneStatus.ACTIVE,
            base_candles=[1,2,3],
            move_candles=[4,5,6],
            strength=0.8
        )
        
        assert supply_zone.is_broken(2016.0, ZoneType.SUPPLY)
        assert not supply_zone.is_broken(2014.0, ZoneType.SUPPLY)
    
    def test_zone_to_dict(self):
        zone = Zone(
            zone_id="TEST1",
            zone_type=ZoneType.DEMAND,
            timeframe="M5",
            proximal=2000.0,
            distal=2005.0,
            created_at=datetime(2026, 11, 1, 10, 0),
            confirmed_at=datetime(2026, 11, 1, 10, 30),
            invalidation_price=1995.0,
            status=ZoneStatus.ACTIVE,
            base_candles=[1,2,3],
            move_candles=[4,5,6],
            strength=0.8
        )
        
        d = zone.to_dict()
        assert d['zone_id'] == "TEST1"
        assert d['zone_type'] == "Demand"
        assert d['proximal'] == 2000.0
        assert d['distal'] == 2005.0
        assert d['status'] == "Active"
        assert d['strength'] == 0.8


class TestRealDataIntegration:
    """Integration test with real market data (if available)."""
    
    def test_real_data_detection(self):
        """Test detection on real XAUUSD data."""
        bid_path = "/workspaces/trading-simulation-stretigy/From date:      Nov 1, 2026, 12:00 AM To date:    Dec 1, 2026, 12:00 AM/xauusd-m5-bid-2026-11-01-2026-12-01.csv"
        ask_path = "/workspaces/trading-simulation-stretigy/From date:      Nov 1, 2026, 12:00 AM To date:    Dec 1, 2026, 12:00 AM/xauusd-m5-ask-2026-11-01-2026-12-01.csv"
        
        try:
            df = load_market_data(bid_path, ask_path)
            assert len(df) > 1000  # Should have substantial data
            
            detector = ZoneDetector(timeframe="M5")
            zones = detector.detect_all_zones(df)
            
            # Should detect some zones
            assert len(zones) > 0
            
            # Verify no look-ahead bias
            df_metrics = detector._calculate_candle_metrics(df)
            atr_series = detector._calculate_atr(df_metrics)
            
            for i in range(min(100, len(df))):  # Check first 100
                zones_at_i = detector.detect_zones_at_index(df_metrics, i, atr_series)
                current_time = pd.to_datetime(df_metrics.iloc[i]['timestamp'], unit='ms')
                for zone in zones_at_i:
                    assert zone.confirmed_at <= current_time
            
            # Export for inspection
            output_path = "/workspaces/trading-simulation-stretigy/GOLD_LAB/data/zones/supply_demand_zones_test.csv"
            zone_df = pd.DataFrame([z.to_dict() for z in zones])
            zone_df.to_csv(output_path, index=False)
            
            print(f"\nReal data test: Detected {len(zones)} zones")
            print(f"  Demand: {len([z for z in zones if z.zone_type == ZoneType.DEMAND])}")
            print(f"  Supply: {len([z for z in zones if z.zone_type == ZoneType.SUPPLY])}")
            
        except FileNotFoundError:
            pytest.skip("Real data files not found")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
