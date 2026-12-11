"""
Simulated Clock for Historical Replay
Provides time control for backtesting with variable speed and event hooks.
"""

import time
import threading
from typing import Callable, Optional, List, Any
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ClockState(Enum):
    """Clock state enumeration."""
    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"
    FINISHED = "finished"


@dataclass
class ClockEvent:
    """Event fired on each clock step."""
    timestamp: Any  # pd.Timestamp
    step_number: int
    elapsed_real_seconds: float
    simulated_seconds: float


class SimulatedClock:
    """
    Simulated clock for historical replay.
    
    Controls time progression during backtesting with:
    - Variable speed (1x, 10x, 100x, max)
    - Pause/resume/reset
    - Event hooks for each time step
    - Thread-safe operation
    """
    
    # Speed presets (multipliers)
    SPEED_PRESETS = {
        '1x': 1,
        '10x': 10,
        '100x': 100,
        '1000x': 1000,
        'max': float('inf'),
    }
    
    def __init__(self, 
                 initial_time: Optional[Any] = None,
                 speed: str = 'max',
                 real_time_factor: float = 1.0):
        """
        Initialize the simulated clock.
        
        Args:
            initial_time: Starting timestamp (pd.Timestamp or compatible)
            speed: Speed preset ('1x', '10x', '100x', '1000x', 'max')
            real_time_factor: Real time factor for non-max speeds (seconds per simulated second)
        """
        self._initial_time = initial_time
        self._current_time = initial_time
        self._state = ClockState.STOPPED
        self._speed_multiplier = self.SPEED_PRESETS.get(speed, float('inf'))
        self._real_time_factor = real_time_factor  # seconds of real time per simulated second
        self._step_count = 0
        self._start_real_time: Optional[float] = None
        self._pause_real_time: Optional[float] = None
        self._total_paused_duration = 0.0
        
        # Event hooks
        self._on_step_hooks: List[Callable[[ClockEvent], None]] = []
        self._on_start_hooks: List[Callable[[], None]] = []
        self._on_pause_hooks: List[Callable[[], None]] = []
        self._on_resume_hooks: List[Callable[[], None]] = []
        self._on_reset_hooks: List[Callable[[], None]] = []
        self._on_finish_hooks: List[Callable[[], None]] = []
        
        # Thread safety
        self._lock = threading.RLock()
        
        # For max speed mode
        self._max_speed_mode = (self._speed_multiplier == float('inf'))
    
    @property
    def current_time(self) -> Optional[Any]:
        """Current simulated time (read-only)."""
        with self._lock:
            return self._current_time
    
    @property
    def state(self) -> ClockState:
        """Current clock state."""
        with self._lock:
            return self._state
    
    @property
    def speed_multiplier(self) -> float:
        """Current speed multiplier."""
        with self._lock:
            return self._speed_multiplier
    
    @property
    def step_count(self) -> int:
        """Number of steps taken."""
        with self._lock:
            return self._step_count
    
    @property
    def elapsed_real_time(self) -> float:
        """Real time elapsed since start (seconds)."""
        with self._lock:
            if self._start_real_time is None:
                return 0.0
            if self._state == ClockState.PAUSED and self._pause_real_time is not None:
                return self._pause_real_time - self._start_real_time - self._total_paused_duration
            return time.time() - self._start_real_time - self._total_paused_duration
    
    @property
    def elapsed_simulated_time(self) -> float:
        """Simulated time elapsed (depends on data frequency)."""
        # This is tracked externally based on candle frequency
        return self._step_count * 300.0  # 5 minutes = 300 seconds per step
    
    def set_speed(self, speed: str) -> None:
        """
        Set clock speed.
        
        Args:
            speed: Speed preset ('1x', '10x', '100x', '1000x', 'max')
        """
        with self._lock:
            if speed not in self.SPEED_PRESETS:
                raise ValueError(f"Unknown speed: {speed}. Valid: {list(self.SPEED_PRESETS.keys())}")
            self._speed_multiplier = self.SPEED_PRESETS[speed]
            self._max_speed_mode = (self._speed_multiplier == float('inf'))
            logger.info(f"Clock speed set to {speed}")
    
    def set_custom_speed(self, multiplier: float, real_time_factor: float = 1.0) -> None:
        """
        Set custom speed multiplier.
        
        Args:
            multiplier: Speed multiplier (1.0 = real-time, >1 = faster, inf = max)
            real_time_factor: Real seconds per simulated second (for non-inf speeds)
        """
        with self._lock:
            if multiplier <= 0 and multiplier != float('inf'):
                raise ValueError("Speed multiplier must be positive or infinity")
            self._speed_multiplier = multiplier
            self._real_time_factor = real_time_factor
            self._max_speed_mode = (multiplier == float('inf'))
            logger.info(f"Clock speed set to custom: {multiplier}x")
    
    def start(self, initial_time: Optional[Any] = None) -> None:
        """
        Start or restart the clock.
        
        Args:
            initial_time: Optional new initial time
        """
        with self._lock:
            if initial_time is not None:
                self._initial_time = initial_time
                self._current_time = initial_time
            
            if self._current_time is None:
                raise ValueError("No initial time set")
            
            self._state = ClockState.RUNNING
            self._step_count = 0
            self._start_real_time = time.time()
            self._pause_real_time = None
            self._total_paused_duration = 0.0
            
            # Fire start hooks
            for hook in self._on_start_hooks:
                try:
                    hook()
                except Exception as e:
                    logger.error(f"Error in on_start hook: {e}")
    
    def step(self, next_time: Any) -> ClockEvent:
        """
        Advance clock to next timestamp.
        
        Args:
            next_time: Next timestamp (pd.Timestamp or compatible)
            
        Returns:
            ClockEvent with step information
        """
        with self._lock:
            if self._state != ClockState.RUNNING:
                raise RuntimeError(f"Clock not running (state: {self._state.value})")
            
            # Calculate timing
            real_elapsed = self.elapsed_real_time
            sim_elapsed = self.elapsed_simulated_time
            
            # Handle speed limiting (non-max modes)
            if not self._max_speed_mode:
                self._enforce_speed_limit(sim_elapsed)
            
            # Update time
            prev_time = self._current_time
            self._current_time = next_time
            self._step_count += 1
            
            # Create event
            event = ClockEvent(
                timestamp=next_time,
                step_number=self._step_count,
                elapsed_real_seconds=real_elapsed,
                simulated_seconds=sim_elapsed
            )
            
            # Fire step hooks
            for hook in self._on_step_hooks:
                try:
                    hook(event)
                except Exception as e:
                    logger.error(f"Error in on_step hook: {e}")
            
            return event
    
    def _enforce_speed_limit(self, simulated_elapsed: float) -> None:
        """Enforce speed limit by sleeping if needed."""
        if self._start_real_time is None:
            return
        
        # Target real time based on speed
        target_real_time = simulated_elapsed / self._speed_multiplier * self._real_time_factor
        actual_real_time = self.elapsed_real_time
        
        if actual_real_time < target_real_time:
            sleep_time = target_real_time - actual_real_time
            # Release lock during sleep
            # Note: In practice, we'd need a more sophisticated approach
            # For now, simple sleep
            time.sleep(min(sleep_time, 1.0))  # Cap at 1 second per step
    
    def pause(self) -> None:
        """Pause the clock."""
        with self._lock:
            if self._state != ClockState.RUNNING:
                return
            
            self._state = ClockState.PAUSED
            self._pause_real_time = time.time()
            
            for hook in self._on_pause_hooks:
                try:
                    hook()
                except Exception as e:
                    logger.error(f"Error in on_pause hook: {e}")
    
    def resume(self) -> None:
        """Resume the clock from pause."""
        with self._lock:
            if self._state != ClockState.PAUSED:
                return
            
            if self._pause_real_time is not None:
                self._total_paused_duration += time.time() - self._pause_real_time
                self._pause_real_time = None
            
            self._state = ClockState.RUNNING
            
            for hook in self._on_resume_hooks:
                try:
                    hook()
                except Exception as e:
                    logger.error(f"Error in on_resume hook: {e}")
    
    def reset(self) -> None:
        """Reset clock to initial state."""
        with self._lock:
            self._state = ClockState.STOPPED
            self._step_count = 0
            self._start_real_time = None
            self._pause_real_time = None
            self._total_paused_duration = 0.0
            # Reset current time to initial time
            self._current_time = self._initial_time
            
            for hook in self._on_reset_hooks:
                try:
                    hook()
                except Exception as e:
                    logger.error(f"Error in on_reset hook: {e}")
    
    def finish(self) -> None:
        """Mark clock as finished."""
        with self._lock:
            self._state = ClockState.FINISHED
            
            for hook in self._on_finish_hooks:
                try:
                    hook()
                except Exception as e:
                    logger.error(f"Error in on_finish hook: {e}")
    
    # Event hook registration
    
    def on_step(self, hook: Callable[[ClockEvent], None]) -> Callable[[], None]:
        """
        Register a hook to be called on each step.
        
        Returns:
            Function to unregister the hook
        """
        with self._lock:
            self._on_step_hooks.append(hook)
        
        def unregister():
            with self._lock:
                if hook in self._on_step_hooks:
                    self._on_step_hooks.remove(hook)
        
        return unregister
    
    def on_start(self, hook: Callable[[], None]) -> Callable[[], None]:
        """Register hook for clock start."""
        with self._lock:
            self._on_start_hooks.append(hook)
        
        def unregister():
            with self._lock:
                if hook in self._on_start_hooks:
                    self._on_start_hooks.remove(hook)
        
        return unregister
    
    def on_pause(self, hook: Callable[[], None]) -> Callable[[], None]:
        """Register hook for clock pause."""
        with self._lock:
            self._on_pause_hooks.append(hook)
        
        def unregister():
            with self._lock:
                if hook in self._on_pause_hooks:
                    self._on_pause_hooks.remove(hook)
        
        return unregister
    
    def on_resume(self, hook: Callable[[], None]) -> Callable[[], None]:
        """Register hook for clock resume."""
        with self._lock:
            self._on_resume_hooks.append(hook)
        
        def unregister():
            with self._lock:
                if hook in self._on_resume_hooks:
                    self._on_resume_hooks.remove(hook)
        
        return unregister
    
    def on_reset(self, hook: Callable[[], None]) -> Callable[[], None]:
        """Register hook for clock reset."""
        with self._lock:
            self._on_reset_hooks.append(hook)
        
        def unregister():
            with self._lock:
                if hook in self._on_reset_hooks:
                    self._on_reset_hooks.remove(hook)
        
        return unregister
    
    def on_finish(self, hook: Callable[[], None]) -> Callable[[], None]:
        """Register hook for clock finish."""
        with self._lock:
            self._on_finish_hooks.append(hook)
        
        def unregister():
            with self._lock:
                if hook in self._on_finish_hooks:
                    self._on_finish_hooks.remove(hook)
        
        return unregister
    
    def clear_hooks(self) -> None:
        """Clear all registered hooks."""
        with self._lock:
            self._on_step_hooks.clear()
            self._on_start_hooks.clear()
            self._on_pause_hooks.clear()
            self._on_resume_hooks.clear()
            self._on_reset_hooks.clear()
            self._on_finish_hooks.clear()
    
    def __repr__(self) -> str:
        with self._lock:
            return (f"SimulatedClock(state={self._state.value}, "
                    f"time={self._current_time}, "
                    f"step={self._step_count}, "
                    f"speed={self._speed_multiplier})")


class ClockContext:
    """
    Context manager for clock lifecycle.
    
    Usage:
        with ClockContext(clock, initial_time) as ctx:
            for candle in data_engine:
                clock.step(candle.timestamp)
                # ... strategy logic
    """
    
    def __init__(self, clock: SimulatedClock, initial_time: Any):
        self.clock = clock
        self.initial_time = initial_time
    
    def __enter__(self) -> SimulatedClock:
        self.clock.start(self.initial_time)
        return self.clock
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.clock.finish()


if __name__ == "__main__":
    # Quick test
    import pandas as pd
    
    clock = SimulatedClock(speed='max')
    
    # Register hooks
    @clock.on_step
    def on_step(event):
        print(f"Step {event.step_number}: {event.timestamp}")
    
    @clock.on_start
    def on_start():
        print("Clock started")
    
    @clock.on_finish
    def on_finish():
        print("Clock finished")
    
    # Test
    times = pd.date_range('2026-11-01', periods=5, freq='5min', tz='UTC')
    
    with ClockContext(clock, times[0]) as clk:
        for t in times[1:]:
            clk.step(t)
    
    print(f"Final state: {clock.state}")
    print(f"Steps: {clock.step_count}")
