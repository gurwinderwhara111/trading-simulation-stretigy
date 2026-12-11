"""
Market Data Engine for GOLD LAB
Loads, validates, merges bid/ask data and provides candle-by-candle replay.
NO look-ahead bias - only exposes current and past data.
"""

import pandas as pd
import numpy as np
import hashlib
import os
from pathlib import Path
from typing import Optional, Iterator, Tuple, Dict, Any
from dataclasses import dataclass
import yaml
import warnings


@dataclass
class Candle:
    """Represents a single market candle with bid/ask/mid prices."""
    timestamp: pd.Timestamp
    bid_open: float
    bid_high: float
    bid_low: float
    bid_close: float
    ask_open: float
    ask_high: float
    ask_low: float
    ask_close: float
    spread: float
    mid_open: float
    mid_high: float
    mid_low: float
    mid_close: float
    volume: float


class MarketDataEngine:
    """
    Market data engine for historical replay.
    
    Loads bid/ask CSV files, merges them, validates data integrity,
    and provides an iterator for candle-by-candle replay.
    
    NO LOOK-AHEAD BIAS: Only current and past candles are accessible.
    Future candles are never exposed.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the market data engine.
        
        Args:
            config_path: Path to YAML config file. If None, uses default config.
        """
        self._config = self._load_config(config_path)
        self._data: Optional[pd.DataFrame] = None
        self._current_index: int = -1  # -1 means before first candle
        self._validated: bool = False
        self._parquet_path: Optional[Path] = None
        
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config" / "settings.yaml"
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_raw_paths(self) -> Tuple[Path, Path]:
        """Get paths to raw bid/ask CSV files."""
        base = Path(__file__).parent.parent
        bid_file = self._config['data']['bid_file']
        ask_file = self._config['data']['ask_file']
        
        # Check if paths are relative to workspace root or GOLD_LAB
        bid_path = base / bid_file
        ask_path = base / ask_file
        
        # If not found, try the original location
        if not bid_path.exists():
            workspace_root = Path("/workspaces/trading-simulation-stretigy")
            bid_path = workspace_root / "From date:      Nov 1, 2026, 12:00 AM To date:    Dec 1, 2026, 12:00 AM" / "xauusd-m5-bid-2026-11-01-2026-12-01.csv"
            ask_path = workspace_root / "From date:      Nov 1, 2026, 12:00 AM To date:    Dec 1, 2026, 12:00 AM" / "xauusd-m5-ask-2026-11-01-2026-12-01.csv"
        
        return bid_path, ask_path
    
    def _get_parquet_path(self) -> Path:
        """Get path for cached parquet file.

        The cache is keyed by the resolved bid/ask source paths so that
        different datasets (including unit-test fixtures) never clobber the
        production cache.
        """
        if self._parquet_path is None:
            base = Path(__file__).parent.parent
            bid_path, ask_path = self._get_raw_paths()
            try:
                key = hashlib.md5(
                    f"{bid_path.resolve()}|{ask_path.resolve()}".encode("utf-8")
                ).hexdigest()[:12]
            except Exception:
                key = "default"
            self._parquet_path = (
                base / "data" / "processed" / f"xauusd_m5_{key}.parquet"
            )
        return self._parquet_path
    
    def load_data(self, force_reload: bool = False) -> pd.DataFrame:
        """
        Load and merge bid/ask data.
        
        Args:
            force_reload: If True, reload from CSV even if parquet exists.
            
        Returns:
            Merged and validated DataFrame.
        """
        parquet_path = self._get_parquet_path()
        
        # Try loading from parquet cache first
        if not force_reload and parquet_path.exists():
            try:
                self._data = pd.read_parquet(parquet_path)
                self._validate_data()
                return self._data
            except Exception as e:
                warnings.warn(f"Failed to load parquet cache: {e}. Reloading from CSV.")
        
        # Load from CSV
        bid_path, ask_path = self._get_raw_paths()
        
        if not bid_path.exists() or not ask_path.exists():
            raise FileNotFoundError(f"Raw data files not found: {bid_path}, {ask_path}")
        
        # Load bid data
        bid_df = pd.read_csv(bid_path)
        bid_df.columns = ['timestamp', 'bid_open', 'bid_high', 'bid_low', 'bid_close', 'volume']
        
        # Load ask data
        ask_df = pd.read_csv(ask_path)
        ask_df.columns = ['timestamp', 'ask_open', 'ask_high', 'ask_low', 'ask_close', 'volume_ask']
        
        # Merge on timestamp
        merged = pd.merge(bid_df, ask_df, on='timestamp', how='inner')
        
        # Convert timestamp to UTC datetime
        merged['timestamp'] = pd.to_datetime(merged['timestamp'], unit='ms', utc=True)
        merged = merged.set_index('timestamp')
        merged = merged.sort_index()
        
        # Calculate spread and mid prices
        merged['spread'] = merged['ask_close'] - merged['bid_close']
        merged['mid_open'] = (merged['bid_open'] + merged['ask_open']) / 2
        merged['mid_high'] = (merged['bid_high'] + merged['ask_high']) / 2
        merged['mid_low'] = (merged['bid_low'] + merged['ask_low']) / 2
        merged['mid_close'] = (merged['bid_close'] + merged['ask_close']) / 2
        
        # Use bid volume as primary (they should be similar)
        merged['volume'] = merged['volume']
        merged = merged.drop(columns=['volume_ask'])
        
        # Reorder columns
        column_order = [
            'bid_open', 'bid_high', 'bid_low', 'bid_close',
            'ask_open', 'ask_high', 'ask_low', 'ask_close',
            'spread',
            'mid_open', 'mid_high', 'mid_low', 'mid_close',
            'volume'
        ]
        merged = merged[column_order]
        
        self._data = merged
        self._validate_data()
        
        # Save to parquet for fast future loading (optional). Skip during
        # tests so fixture datasets never pollute the production cache.
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                parquet_path.parent.mkdir(parents=True, exist_ok=True)
                self._data.to_parquet(parquet_path)
            except Exception as e:
                warnings.warn(f"Could not save parquet cache: {e}")
        
        return self._data
    
    def _validate_data(self) -> None:
        """
        Validate data integrity.
        
        Checks:
        - No duplicate timestamps
        - Chronological order
        - No missing bars (5-min gaps)
        - Spread sanity checks
        """
        if self._data is None or len(self._data) == 0:
            raise ValueError("No data loaded")
        
        # Check for duplicate timestamps
        duplicates = self._data.index.duplicated()
        if duplicates.any():
            dup_count = duplicates.sum()
            raise ValueError(f"Found {dup_count} duplicate timestamps")
        
        # Check chronological order
        if not self._data.index.is_monotonic_increasing:
            raise ValueError("Timestamps are not in chronological order")
        
        # Check for missing bars (5-minute frequency)
        expected_freq = pd.Timedelta(minutes=5)
        diffs = self._data.index.to_series().diff().dropna()
        expected_diffs = diffs == expected_freq
        missing_bars = (~expected_diffs).sum()
        
        if missing_bars > 0:
            # Find the gaps
            gap_mask = diffs != expected_freq
            gap_times = diffs[gap_mask]
            warnings.warn(f"Found {missing_bars} missing/gapped bars. Largest gaps: {gap_times.nlargest(5).to_dict()}")
        
        # Spread sanity checks
        spread = self._data['spread']
        negative_spread = (spread < 0).sum()
        if negative_spread > 0:
            raise ValueError(f"Found {negative_spread} candles with negative spread (ask < bid)")
        
        # Check for unreasonably large spreads (more than 5% of mid price)
        mid_price = self._data['mid_close']
        spread_pct = spread / mid_price
        large_spread = (spread_pct > 0.05).sum()
        if large_spread > 0:
            warnings.warn(f"Found {large_spread} candles with spread > 5% of mid price")
        
        # Check for zero/negative prices
        price_cols = ['bid_open', 'bid_high', 'bid_low', 'bid_close',
                      'ask_open', 'ask_high', 'ask_low', 'ask_close']
        for col in price_cols:
            invalid = (self._data[col] <= 0).sum()
            if invalid > 0:
                raise ValueError(f"Found {invalid} candles with zero/negative {col}")
        
        # High >= Low check
        for prefix in ['bid', 'ask']:
            high_low_violations = (self._data[f'{prefix}_high'] < self._data[f'{prefix}_low']).sum()
            if high_low_violations > 0:
                raise ValueError(f"Found {high_low_violations} candles where {prefix}_high < {prefix}_low")
        
        # Open/Close within High/Low
        for prefix in ['bid', 'ask']:
            open_violations = ((self._data[f'{prefix}_open'] > self._data[f'{prefix}_high']) | 
                               (self._data[f'{prefix}_open'] < self._data[f'{prefix}_low'])).sum()
            close_violations = ((self._data[f'{prefix}_close'] > self._data[f'{prefix}_high']) | 
                                (self._data[f'{prefix}_close'] < self._data[f'{prefix}_low'])).sum()
            if open_violations > 0:
                warnings.warn(f"Found {open_violations} candles where {prefix}_open outside high/low range")
            if close_violations > 0:
                warnings.warn(f"Found {close_violations} candles where {prefix}_close outside high/low range")
        
        self._validated = True
    
    def reset(self) -> None:
        """Reset iterator to before first candle."""
        self._current_index = -1
    
    def __iter__(self) -> Iterator[Candle]:
        """Iterate over candles (historical replay mode)."""
        if self._data is None:
            self.load_data()
        
        self.reset()
        for i in range(len(self._data)):
            self._current_index = i
            yield self._get_candle(i)
    
    def _get_candle(self, index: int) -> Candle:
        """Get candle at specific index."""
        if self._data is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")
        if index < 0 or index >= len(self._data):
            raise IndexError(f"Candle index {index} out of range [0, {len(self._data)-1}]")
        
        row = self._data.iloc[index]
        ts = self._data.index[index]
        
        return Candle(
            timestamp=ts,
            bid_open=row['bid_open'],
            bid_high=row['bid_high'],
            bid_low=row['bid_low'],
            bid_close=row['bid_close'],
            ask_open=row['ask_open'],
            ask_high=row['ask_high'],
            ask_low=row['ask_low'],
            ask_close=row['ask_close'],
            spread=row['spread'],
            mid_open=row['mid_open'],
            mid_high=row['mid_high'],
            mid_low=row['mid_low'],
            mid_close=row['mid_close'],
            volume=row['volume']
        )
    
    def step(self) -> Optional[Candle]:
        """
        Advance to next candle and return it.
        
        Returns:
            Next candle, or None if at end of data.
        """
        if self._data is None:
            self.load_data()
        
        next_index = self._current_index + 1
        if next_index >= len(self._data):
            return None
        
        self._current_index = next_index
        return self._get_candle(next_index)
    
    def peek_next(self) -> Optional[Candle]:
        """
        Peek at next candle WITHOUT advancing.
        USE WITH CAUTION - this exposes future data!
        Only use for strategy initialization, not during trading logic.
        """
        next_index = self._current_index + 1
        if next_index >= len(self._data):
            return None
        return self._get_candle(next_index)
    
    # Properties for current candle (NO look-ahead)
    
    @property
    def current_candle(self) -> Optional[Candle]:
        """Get current candle (read-only, no look-ahead)."""
        if self._current_index < 0 or self._data is None:
            return None
        return self._get_candle(self._current_index)
    
    @property
    def current_spread(self) -> Optional[float]:
        """Current bid-ask spread."""
        candle = self.current_candle
        return candle.spread if candle else None
    
    @property
    def current_mid_price(self) -> Optional[float]:
        """Current mid price (close)."""
        candle = self.current_candle
        return candle.mid_close if candle else None
    
    @property
    def bid(self) -> Optional[Dict[str, float]]:
        """Current bid OHLC."""
        candle = self.current_candle
        if candle is None:
            return None
        return {
            'open': candle.bid_open,
            'high': candle.bid_high,
            'low': candle.bid_low,
            'close': candle.bid_close
        }
    
    @property
    def ask(self) -> Optional[Dict[str, float]]:
        """Current ask OHLC."""
        candle = self.current_candle
        if candle is None:
            return None
        return {
            'open': candle.ask_open,
            'high': candle.ask_high,
            'low': candle.ask_low,
            'close': candle.ask_close
        }
    
    @property
    def current_time(self) -> Optional[pd.Timestamp]:
        """Current candle timestamp."""
        candle = self.current_candle
        return candle.timestamp if candle else None
    
    @property
    def progress(self) -> float:
        """Replay progress as fraction (0.0 to 1.0)."""
        if self._data is None or len(self._data) == 0:
            return 0.0
        return (self._current_index + 1) / len(self._data)
    
    @property
    def is_finished(self) -> bool:
        """Check if replay has reached the end."""
        return self._current_index >= len(self._data) - 1
    
    @property
    def total_candles(self) -> int:
        """Total number of candles in dataset."""
        return len(self._data) if self._data is not None else 0
    
    def seek_to_date(self, target_date) -> int:
        """
        Seek to the first candle on or after the target date.
        
        Args:
            target_date: datetime or date to seek to
            
        Returns:
            Index of the candle found, or -1 if not found
        """
        if self._data is None:
            self.load_data()
        
        # Convert target_date to pandas Timestamp if needed
        import pandas as pd
        if not isinstance(target_date, pd.Timestamp):
            target_date = pd.Timestamp(target_date, tz='UTC')
        
        # Find first index where timestamp >= target_date
        mask = self._data.index >= target_date
        if mask.any():
            self._current_index = mask.argmax() - 1  # -1 because step() increments
            return self._current_index + 1
        return -1
    
    def set_end_date(self, end_date) -> None:
        """
        Set an end date for the replay (stored for reference).
        
        Args:
            end_date: datetime or date to stop at
        """
        import pandas as pd
        if not isinstance(end_date, pd.Timestamp):
            end_date = pd.Timestamp(end_date, tz='UTC')
        self._end_date = end_date
    
    @property
    def is_finished(self) -> bool:
        """Check if replay has reached the end or end_date."""
        if self._current_index >= len(self._data) - 1:
            return True
        # Check if we have an end_date and current candle is past it
        if hasattr(self, '_end_date') and self._end_date is not None:
            if self._current_index >= 0:
                current_ts = self._data.index[self._current_index]
                if current_ts >= self._end_date:
                    return True
        return False
    
    def get_history(self, lookback: int) -> pd.DataFrame:
        """
        Get historical data up to current candle (inclusive).
        
        Args:
            lookback: Number of past candles to retrieve.
            
        Returns:
            DataFrame with historical candles (no future data).
        """
        if self._data is None or self._current_index < 0:
            return pd.DataFrame()
        
        start_idx = max(0, self._current_index - lookback + 1)
        end_idx = self._current_index + 1
        return self._data.iloc[start_idx:end_idx].copy()
    
    def get_available_data(self) -> pd.DataFrame:
        """Get all data up to current candle (for indicators)."""
        if self._data is None or self._current_index < 0:
            return pd.DataFrame()
        return self._data.iloc[:self._current_index + 1].copy()


def create_engine(config_path: Optional[str] = None) -> MarketDataEngine:
    """Factory function to create and initialize a MarketDataEngine."""
    engine = MarketDataEngine(config_path)
    engine.load_data()
    return engine


if __name__ == "__main__":
    # Quick test
    engine = create_engine()
    print(f"Loaded {engine.total_candles} candles")
    print(f"Date range: {engine._data.index[0]} to {engine._data.index[-1]}")
    print(f"Columns: {list(engine._data.columns)}")
    
    # Test iteration
    for i, candle in enumerate(engine):
        if i < 3:
            print(f"\nCandle {i}: {candle.timestamp}")
            print(f"  Bid: {candle.bid_open:.3f} / {candle.bid_close:.3f}")
            print(f"  Ask: {candle.ask_open:.3f} / {candle.ask_close:.3f}")
            print(f"  Spread: {candle.spread:.3f}")
            print(f"  Mid: {candle.mid_close:.3f}")
        else:
            break
    
    print(f"\nProgress after 3 candles: {engine.progress:.2%}")
