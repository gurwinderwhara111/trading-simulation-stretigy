"""
Unit tests for MarketDataEngine and SimulatedClock.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
import sys

# Add GOLD_LAB to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.market_data import MarketDataEngine, Candle, create_engine
from core.clock import SimulatedClock, ClockState, ClockContext


class TestMarketDataEngine:
    """Tests for MarketDataEngine."""
    
    @pytest.fixture
    def engine(self):
        """Create a test engine with sample data."""
        # Create minimal test data
        bid_data = """timestamp,open,high,low,close,volume
1793574000000,3869.055,3896.584,3869.055,3894.745,0.3165
1793574300000,3894.695,3900.735,3890.975,3894.625,0.1875
1793574600000,3894.628,3896.404,3892.604,3894.484,0.0814
1793574900000,3894.484,3895.444,3892.578,3894.414,0.1775
1793575200000,3894.328,3895.566,3892.624,3895.546,0.1747"""
        
        ask_data = """timestamp,open,high,low,close,volume
1793574000000,3884.015,3901.427,3881.005,3896.035,0.349
1793574300000,3895.885,3902.085,3891.735,3895.425,0.2154
1793574600000,3895.625,3897.045,3893.366,3895.095,0.0886
1793574900000,3895.095,3896.068,3893.178,3895.014,0.1749
1793575200000,3894.965,3896.196,3893.218,3896.196,0.1772"""
        
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            bid_file = tmpdir / "bid.csv"
            ask_file = tmpdir / "ask.csv"
            bid_file.write_text(bid_data)
            ask_file.write_text(ask_data)
            
            # Create config
            config = f"""data:
  bid_file: "{bid_file}"
  ask_file: "{ask_file}"
  timezone: "UTC"
simulation:
  initial_balance: 5000
  currency: "USD"
  symbol: "XAUUSD"
  contract_size: 100
  tick_size: 0.01
  tick_value: 1.0
replay:
  default_speed: "max"
"""
            config_file = tmpdir / "config.yaml"
            config_file.write_text(config)
            
            engine = MarketDataEngine(str(config_file))
            engine.load_data(force_reload=True)
            yield engine
    
    def test_load_data(self, engine):
        """Test data loading and merging."""
        assert engine._data is not None
        assert len(engine._data) == 5
        
        # Check columns
        expected_cols = [
            'bid_open', 'bid_high', 'bid_low', 'bid_close',
            'ask_open', 'ask_high', 'ask_low', 'ask_close',
            'spread',
            'mid_open', 'mid_high', 'mid_low', 'mid_close',
            'volume'
        ]
        for col in expected_cols:
            assert col in engine._data.columns
    
    def test_timestamps_converted(self, engine):
        """Test timestamps are converted to UTC datetime."""
        assert isinstance(engine._data.index, pd.DatetimeIndex)
        assert engine._data.index.tz is not None
        assert str(engine._data.index.tz) == 'UTC'
    
    def test_spread_calculation(self, engine):
        """Test spread is calculated correctly."""
        # First row: ask_close=3896.035, bid_close=3894.745, spread=1.29
        spread = engine._data.iloc[0]['spread']
        expected = 3896.035 - 3894.745
        assert abs(spread - expected) < 0.001
    
    def test_mid_price_calculation(self, engine):
        """Test mid prices are calculated correctly."""
        row = engine._data.iloc[0]
        expected_mid = (row['bid_close'] + row['ask_close']) / 2
        assert abs(row['mid_close'] - expected_mid) < 0.001
    
    def test_no_duplicate_timestamps(self, engine):
        """Test validation catches duplicate timestamps."""
        assert not engine._data.index.duplicated().any()
    
    def test_chronological_order(self, engine):
        """Test data is in chronological order."""
        assert engine._data.index.is_monotonic_increasing
    
    def test_positive_spread(self, engine):
        """Test all spreads are positive."""
        assert (engine._data['spread'] > 0).all()
    
    def test_high_ge_low(self, engine):
        """Test high >= low for both bid and ask."""
        assert (engine._data['bid_high'] >= engine._data['bid_low']).all()
        assert (engine._data['ask_high'] >= engine._data['ask_low']).all()
    
    def test_iterator_starts_before_first(self, engine):
        """Test iterator starts at index -1 (before first candle)."""
        assert engine._current_index == -1
        assert engine.current_candle is None
        assert engine.current_spread is None
        assert engine.current_mid_price is None
    
    def test_step_advances(self, engine):
        """Test step() advances to next candle."""
        candle1 = engine.step()
        assert candle1 is not None
        assert engine._current_index == 0
        assert engine.current_candle == candle1
        
        candle2 = engine.step()
        assert candle2 is not None
        assert engine._current_index == 1
        assert engine.current_candle == candle2
        assert candle2.timestamp > candle1.timestamp
    
    def test_iterator_protocol(self, engine):
        """Test engine works as iterator."""
        candles = list(engine)
        assert len(candles) == 5
        assert all(isinstance(c, Candle) for c in candles)
    
    def test_progress_tracking(self, engine):
        """Test progress property."""
        assert engine.progress == 0.0
        engine.step()
        assert engine.progress == 0.2  # 1/5
        engine.step()
        assert engine.progress == 0.4  # 2/5
    
    def test_is_finished(self, engine):
        """Test is_finished property."""
        assert not engine.is_finished
        for _ in range(5):
            engine.step()
        assert engine.is_finished
    
    def test_reset(self, engine):
        """Test reset returns to initial state."""
        engine.step()
        engine.step()
        assert engine._current_index == 1
        
        engine.reset()
        assert engine._current_index == -1
        assert engine.current_candle is None
    
    def test_get_history(self, engine):
        """Test get_history returns past data only."""
        engine.step()  # index 0
        engine.step()  # index 1
        
        history = engine.get_history(2)
        assert len(history) == 2
        # Should include current and previous
        assert history.index[0] == engine._data.index[0]
        assert history.index[-1] == engine._data.index[1]
    
    def test_get_history_lookback_limit(self, engine):
        """Test get_history respects lookback limit."""
        engine.step()
        engine.step()
        engine.step()  # index 2
        
        history = engine.get_history(2)
        assert len(history) == 2  # Only last 2
    
    def test_get_available_data(self, engine):
        """Test get_available_data returns all past data."""
        engine.step()
        engine.step()  # index 1
        
        available = engine.get_available_data()
        assert len(available) == 2
        assert available.index[0] == engine._data.index[0]
        assert available.index[-1] == engine._data.index[1]
    
    def test_no_lookahead_in_properties(self, engine):
        """Test properties only expose current/past data."""
        engine.step()  # At index 0
        
        # Current candle should be index 0
        assert engine.current_candle.timestamp == engine._data.index[0]
        
        # Should NOT have access to index 1
        # (This is enforced by not providing a peek_next in normal use)
    
    def test_peek_next_warning(self, engine):
        """Test peek_next exists but should be used carefully."""
        engine.step()  # At index 0
        next_candle = engine.peek_next()
        assert next_candle is not None
        assert next_candle.timestamp == engine._data.index[1]
        # Current index unchanged
        assert engine._current_index == 0
    
    def test_total_candles(self, engine):
        """Test total_candles property."""
        assert engine.total_candles == 5
    
    def test_candle_dataclass(self, engine):
        """Test Candle dataclass has all fields."""
        candle = engine.step()
        assert hasattr(candle, 'timestamp')
        assert hasattr(candle, 'bid_open')
        assert hasattr(candle, 'bid_high')
        assert hasattr(candle, 'bid_low')
        assert hasattr(candle, 'bid_close')
        assert hasattr(candle, 'ask_open')
        assert hasattr(candle, 'ask_high')
        assert hasattr(candle, 'ask_low')
        assert hasattr(candle, 'ask_close')
        assert hasattr(candle, 'spread')
        assert hasattr(candle, 'mid_open')
        assert hasattr(candle, 'mid_high')
        assert hasattr(candle, 'mid_low')
        assert hasattr(candle, 'mid_close')
        assert hasattr(candle, 'volume')


class TestMarketDataEngineValidation:
    """Tests for data validation."""
    
    def test_negative_spread_raises(self):
        """Test negative spread raises error."""
        bid_data = """timestamp,open,high,low,close,volume
1793574000000,3896.035,3896.584,3869.055,3894.745,0.3165"""
        
        ask_data = """timestamp,open,high,low,close,volume
1793574000000,3894.015,3901.427,3881.005,3893.035,0.349"""  # ask < bid
        
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            bid_file = tmpdir / "bid.csv"
            ask_file = tmpdir / "ask.csv"
            bid_file.write_text(bid_data)
            ask_file.write_text(ask_data)
            
            config = f"""data:
  bid_file: "{bid_file}"
  ask_file: "{ask_file}"
  timezone: "UTC"
simulation:
  initial_balance: 5000
  currency: "USD"
  symbol: "XAUUSD"
  contract_size: 100
  tick_size: 0.01
  tick_value: 1.0
replay:
  default_speed: "max"
"""
            config_file = tmpdir / "config.yaml"
            config_file.write_text(config)
            
            engine = MarketDataEngine(str(config_file))
            with pytest.raises(ValueError, match="negative spread"):
                engine.load_data(force_reload=True)
    
    def test_high_lt_low_raises(self):
        """Test high < low raises error."""
        bid_data = """timestamp,open,high,low,close,volume
1793574000000,3896.035,3890.0,3895.0,3894.745,0.3165"""  # high < low
        
        ask_data = """timestamp,open,high,low,close,volume
1793574000000,3896.015,3901.427,3895.0,3896.035,0.349"""
        
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            bid_file = tmpdir / "bid.csv"
            ask_file = tmpdir / "ask.csv"
            bid_file.write_text(bid_data)
            ask_file.write_text(ask_data)
            
            config = f"""data:
  bid_file: "{bid_file}"
  ask_file: "{ask_file}"
  timezone: "UTC"
simulation:
  initial_balance: 5000
  currency: "USD"
  symbol: "XAUUSD"
  contract_size: 100
  tick_size: 0.01
  tick_value: 1.0
replay:
  default_speed: "max"
"""
            config_file = tmpdir / "config.yaml"
            config_file.write_text(config)
            
            engine = MarketDataEngine(str(config_file))
            with pytest.raises(ValueError, match="bid_high < bid_low"):
                engine.load_data(force_reload=True)


class TestSimulatedClock:
    """Tests for SimulatedClock."""
    
    def test_initial_state(self):
        """Test initial clock state."""
        clock = SimulatedClock()
        assert clock.state == ClockState.STOPPED
        assert clock.current_time is None
        assert clock.step_count == 0
    
    def test_start_sets_state(self):
        """Test start() sets state to RUNNING."""
        clock = SimulatedClock()
        clock.start(pd.Timestamp('2026-11-01', tz='UTC'))
        assert clock.state == ClockState.RUNNING
        assert clock.current_time == pd.Timestamp('2026-11-01', tz='UTC')
    
    def test_step_advances_time(self):
        """Test step() advances time."""
        clock = SimulatedClock()
        t0 = pd.Timestamp('2026-11-01', tz='UTC')
        t1 = pd.Timestamp('2026-11-01 00:05', tz='UTC')
        
        clock.start(t0)
        event = clock.step(t1)
        
        assert clock.current_time == t1
        assert clock.step_count == 1
        assert event.timestamp == t1
        assert event.step_number == 1
    
    def test_step_requires_running(self):
        """Test step() fails if not running."""
        clock = SimulatedClock()
        clock.start(pd.Timestamp('2026-11-01', tz='UTC'))
        clock.pause()
        
        with pytest.raises(RuntimeError):
            clock.step(pd.Timestamp('2026-11-01 00:05', tz='UTC'))
    
    def test_pause_resume(self):
        """Test pause/resume."""
        clock = SimulatedClock()
        t0 = pd.Timestamp('2026-11-01', tz='UTC')
        
        clock.start(t0)
        assert clock.state == ClockState.RUNNING
        
        clock.pause()
        assert clock.state == ClockState.PAUSED
        
        clock.resume()
        assert clock.state == ClockState.RUNNING
    
    def test_reset(self):
        """Test reset."""
        clock = SimulatedClock()
        t0 = pd.Timestamp('2026-11-01', tz='UTC')
        
        clock.start(t0)
        clock.step(pd.Timestamp('2026-11-01 00:05', tz='UTC'))
        assert clock.step_count == 1
        
        clock.reset()
        assert clock.state == ClockState.STOPPED
        assert clock.step_count == 0
        assert clock.current_time == t0  # Time preserved
    
    def test_set_speed(self):
        """Test speed presets."""
        clock = SimulatedClock()
        clock.set_speed('10x')
        assert clock.speed_multiplier == 10
        
        clock.set_speed('max')
        assert clock.speed_multiplier == float('inf')
    
    def test_invalid_speed(self):
        """Test invalid speed raises error."""
        clock = SimulatedClock()
        with pytest.raises(ValueError):
            clock.set_speed('invalid')
    
    def test_custom_speed(self):
        """Test custom speed multiplier."""
        clock = SimulatedClock()
        clock.set_custom_speed(50.0)
        assert clock.speed_multiplier == 50.0
    
    def test_on_step_hook(self):
        """Test on_step hook fires."""
        clock = SimulatedClock()
        events = []
        
        def hook(event):
            events.append(event)
        
        clock.on_step(hook)
        clock.start(pd.Timestamp('2026-11-01', tz='UTC'))
        clock.step(pd.Timestamp('2026-11-01 00:05', tz='UTC'))
        clock.step(pd.Timestamp('2026-11-01 00:10', tz='UTC'))
        
        assert len(events) == 2
        assert events[0].step_number == 1
        assert events[1].step_number == 2
    
    def test_hook_unregister(self):
        """Test hook unregistration."""
        clock = SimulatedClock()
        events = []
        
        def hook(event):
            events.append(event)
        
        unregister = clock.on_step(hook)
        clock.start(pd.Timestamp('2026-11-01', tz='UTC'))
        clock.step(pd.Timestamp('2026-11-01 00:05', tz='UTC'))
        
        unregister()
        clock.step(pd.Timestamp('2026-11-01 00:10', tz='UTC'))
        
        assert len(events) == 1
    
    def test_context_manager(self):
        """Test ClockContext context manager."""
        clock = SimulatedClock()
        times = pd.date_range('2026-11-01', periods=3, freq='5min', tz='UTC')
        
        with ClockContext(clock, times[0]) as clk:
            assert clk.state == ClockState.RUNNING
            clk.step(times[1])
            clk.step(times[2])
        
        assert clock.state == ClockState.FINISHED
    
    def test_elapsed_real_time(self):
        """Test elapsed real time tracking."""
        clock = SimulatedClock()
        clock.start(pd.Timestamp('2026-11-01', tz='UTC'))
        
        import time
        time.sleep(0.01)
        
        elapsed = clock.elapsed_real_time
        assert elapsed > 0
        assert elapsed < 1.0  # Should be ~0.01


class TestIntegration:
    """Integration tests for engine + clock."""
    
    def test_engine_with_clock(self):
        """Test using engine with clock for replay."""
        # Create test data
        bid_data = """timestamp,open,high,low,close,volume
1793574000000,3869.055,3896.584,3869.055,3894.745,0.3165
1793574300000,3894.695,3900.735,3890.975,3894.625,0.1875
1793574600000,3894.628,3896.404,3892.604,3894.484,0.0814"""
        
        ask_data = """timestamp,open,high,low,close,volume
1793574000000,3884.015,3901.427,3881.005,3896.035,0.349
1793574300000,3895.885,3902.085,3891.735,3895.425,0.2154
1793574600000,3895.625,3897.045,3893.366,3895.095,0.0886"""
        
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            bid_file = tmpdir / "bid.csv"
            ask_file = tmpdir / "ask.csv"
            bid_file.write_text(bid_data)
            ask_file.write_text(ask_data)
            
            config = f"""data:
  bid_file: "{bid_file}"
  ask_file: "{ask_file}"
  timezone: "UTC"
simulation:
  initial_balance: 5000
  currency: "USD"
  symbol: "XAUUSD"
  contract_size: 100
  tick_size: 0.01
  tick_value: 1.0
replay:
  default_speed: "max"
"""
            config_file = tmpdir / "config.yaml"
            config_file.write_text(config)
            
            engine = MarketDataEngine(str(config_file))
            engine.load_data(force_reload=True)
            
            clock = SimulatedClock(speed='max')
            
            # Replay
            clock.start(engine._data.index[0])
            step_count = 0
            for i, candle in enumerate(engine):
                clock.step(candle.timestamp)
                # Strategy would run here
                assert clock.current_time == candle.timestamp
                step_count += 1
            
            assert step_count == 3
            assert clock.step_count == 3
            clock.finish()
            assert clock.state == ClockState.FINISHED


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
