"""Structured JSONL event logging.

Every retrieval and generation writes a line of JSON. This is intentionally minimal
so it can be tailed, grepped, and loaded with pandas without a logging framework.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import get_settings


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def log_event(event_type: str, **fields: Any) -> None:
    """Append one JSON line to the event log."""
    path = get_settings().log_path
    _ensure_parent(path)
    record = {"ts": time.time(), "event": event_type, **fields}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


@contextmanager
def timed(event_type: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Context manager that logs duration_ms automatically.

    Yields a mutable dict so callers can attach more fields inside the block.
    """
    extra: dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        yield extra
    finally:
        duration_ms = (time.perf_counter() - t0) * 1000
        log_event(event_type, duration_ms=round(duration_ms, 2), **fields, **extra)
