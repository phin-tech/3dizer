"""Thread-safe pub/sub broker for Server-Sent Events (SSE)."""

from __future__ import annotations

import json
import queue
import threading
from typing import Any


EventItem = tuple[str, dict[str, Any]] | None


def format_sse(event: str, data: dict[str, Any]) -> bytes:
    """Format a single SSE frame as UTF-8 bytes."""
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


class EventBroker:
    """Fan-out broker allowing background threads to push events to SSE clients."""

    def __init__(self, max_queue_size: int = 256) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[queue.Queue[EventItem]] = set()
        self._max_queue_size = max_queue_size

    def subscribe(self) -> queue.Queue[EventItem]:
        q: queue.Queue[EventItem] = queue.Queue(maxsize=self._max_queue_size)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[EventItem]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event: str, data: dict[str, Any]) -> None:
        item: EventItem = (event, data)
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(item)
            except queue.Full:
                # Drop oldest unread event so slow clients never stall producers.
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(item)
                except queue.Full:
                    pass

    def close_all(self) -> None:
        """Signal all active SSE subscribers to terminate cleanly."""
        with self._lock:
            subs = list(self._subscribers)
            self._subscribers.clear()
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)
