"""Central logging configuration for GOLD LAB.

The backtest can emit very detailed decision traces without cluttering normal
runs.  Use ``--debug`` for verbose console output and ``--debug-log FILE``
to persist a complete DEBUG trace.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

LOGGER_NAMESPACE = "goldlab"


def configure_logging(
    debug: bool = False,
    log_file: Optional[str | Path] = None,
    console: bool = True,
) -> logging.Logger:
    """Configure and return the root GOLD LAB logger.

    Args:
        debug: Show DEBUG messages on the console.
        log_file: Optional file that always receives the complete DEBUG trace.
        console: Whether to attach a console handler.

    Returns:
        The configured ``goldlab`` logger.
    """
    root = logging.getLogger(LOGGER_NAMESPACE)
    root.setLevel(logging.DEBUG if (debug or log_file) else logging.INFO)
    root.propagate = False

    # Reconfiguration must not duplicate handlers between backtests/tests.
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03dZ | %(levelname)-7s | %(name)-24s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.DEBUG if debug else logging.INFO)
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    return root


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced GOLD LAB logger.

    ``name`` is usually a component name such as ``execution.fill_engine``.
    """
    return logging.getLogger(f"{LOGGER_NAMESPACE}.{name}")
