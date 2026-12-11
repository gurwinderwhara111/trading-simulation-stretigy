"""
Event-driven architecture for trading simulation.
Supports both historical replay (single-threaded) and live mode (thread-safe).
"""

from __future__ import annotations
import threading
import queue
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Any, Optional
from datetime import datetime
from abc import ABC, abstractmethod

from core.debug_logger import get_logger


class EventType(Enum):
    """Core event types in the trading system."""
    MARKET_DATA = "MARKET_DATA"
    ZONE_UPDATE = "ZONE_UPDATE"
    SIGNAL = "SIGNAL"
    ORDER_SUBMITTED = "ORDER_SUBMITTED"
    ORDER_FILLED = "ORDER_FILLED"
    ORDER_CANCELLED = "ORDER_CANCELLED"
    POSITION_OPENED = "POSITION_OPENED"
    POSITION_CLOSED = "POSITION_CLOSED"
    RISK_CHECK = "RISK_CHECK"
    CANDLE_CLOSED = "CANDLE_CLOSED"
    STRATEGY_START = "STRATEGY_START"
    STRATEGY_STOP = "STRATEGY_STOP"
    ERROR = "ERROR"


@dataclass
class Event:
    """Base event class with type, timestamp, and payload."""
    event_type: EventType
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = ""
    
    def __post_init__(self):
        if isinstance(self.event_type, str):
            self.event_type = EventType(self.event_type)


class EventHandler(ABC):
    """Abstract base class for event handlers."""
    
    @abstractmethod
    def handle(self, event: Event) -> None:
        """Process an event."""
        pass


class EventEngine:
    """
    Thread-safe event engine supporting both historical replay and live modes.
    
    In historical replay mode (single-threaded), events are processed synchronously.
    In live mode, events are queued and processed by a dedicated worker thread.
    """
    
    def __init__(self, live_mode: bool = False, max_queue_size: int = 10000):
        """
        Initialize the event engine.
        
        Args:
            live_mode: If True, use thread-safe queue with worker thread.
                      If False, process events synchronously (for backtesting).
            max_queue_size: Maximum size of event queue in live mode.
        """
        self._live_mode = live_mode
        self._handlers: Dict[EventType, List[Callable[[Event], None]]] = {}
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.RLock()
        self._event_history: List[Event] = []
        self._max_history = 1000
        self._logger = get_logger("core.event_engine")
        
    def register_handler(self, event_type: EventType, handler: Callable[[Event], None]) -> None:
        """
        Register a handler for a specific event type.
        
        Args:
            event_type: The event type to handle.
            handler: Callable that accepts an Event object.
        """
        with self._lock:
            if event_type not in self._handlers:
                self._handlers[event_type] = []
            self._handlers[event_type].append(handler)
    
    def unregister_handler(self, event_type: EventType, handler: Callable[[Event], None]) -> None:
        """Unregister a handler for an event type."""
        with self._lock:
            if event_type in self._handlers:
                try:
                    self._handlers[event_type].remove(handler)
                except ValueError:
                    pass
    
    def emit(self, event: Event) -> None:
        """
        Emit an event for processing.
        
        In live mode: adds to queue for async processing.
        In replay mode: processes immediately (synchronously).
        """
        if self._live_mode:
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                # Drop oldest event if queue is full
                try:
                    self._queue.get_nowait()
                    self._queue.put_nowait(event)
                except queue.Empty:
                    pass
        else:
            self._process_event(event)
    
    def emit_sync(self, event: Event) -> None:
        """Emit and process event synchronously regardless of mode."""
        self._process_event(event)
    
    def _process_event(self, event: Event) -> None:
        """Process a single event by calling all registered handlers."""
        # Store in history
        self._event_history.append(event)
        if len(self._event_history) > self._max_history:
            self._event_history.pop(0)
        
        handlers = self._handlers.get(event.event_type, [])
        self._logger.debug(
            "EVENT_DISPATCH type=%s source=%s handlers=%d ts=%s",
            event.event_type.value, event.source, len(handlers), event.timestamp,
        )
        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                # Emit error event but don't crash
                self._logger.exception(
                    "EVENT_HANDLER_ERROR type=%s handler=%s error=%s",
                    event.event_type.value, getattr(handler, "__qualname__", str(handler)), e,
                )
                error_event = Event(
                    event_type=EventType.ERROR,
                    data={"error": str(e), "handler": str(handler), "original_event": event},
                    source="EventEngine"
                )
                self._event_history.append(error_event)
    
    def process_queue(self) -> int:
        """
        Process all events in the queue (for replay mode or manual processing).
        
        Returns:
            Number of events processed.
        """
        count = 0
        while not self._queue.empty():
            try:
                event = self._queue.get_nowait()
                self._process_event(event)
                count += 1
            except queue.Empty:
                break
        return count
    
    def start(self) -> None:
        """Start the event processing worker thread (live mode only)."""
        if not self._live_mode:
            return
            
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker_thread.start()
    
    def stop(self, timeout: float = 5.0) -> None:
        """Stop the event processing worker thread."""
        if not self._live_mode:
            return
            
        with self._lock:
            if not self._running:
                return
            self._running = False
        
        if self._worker_thread:
            self._worker_thread.join(timeout=timeout)
            self._worker_thread = None
    
    def _worker_loop(self) -> None:
        """Worker thread loop for processing events in live mode."""
        while self._running:
            try:
                event = self._queue.get(timeout=0.1)
                self._process_event(event)
            except queue.Empty:
                continue
            except Exception as e:
                error_event = Event(
                    event_type=EventType.ERROR,
                    data={"error": str(e), "context": "worker_loop"},
                    source="EventEngine"
                )
                self._event_history.append(error_event)
    
    def get_history(self, event_type: Optional[EventType] = None, limit: int = 100) -> List[Event]:
        """Get recent event history, optionally filtered by type."""
        with self._lock:
            events = self._event_history
            if event_type:
                events = [e for e in events if e.event_type == event_type]
            return events[-limit:]
    
    def clear_history(self) -> None:
        """Clear event history."""
        with self._lock:
            self._event_history.clear()
    
    @property
    def is_running(self) -> bool:
        """Check if the engine is running (live mode)."""
        return self._running
    
    @property
    def queue_size(self) -> int:
        """Get current queue size."""
        return self._queue.qsize()
    
    def __enter__(self) -> EventEngine:
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


# Convenience function for creating typed events
def create_event(event_type: EventType, **data) -> Event:
    """Factory function to create events with typed data."""
    return Event(event_type=event_type, data=data)
