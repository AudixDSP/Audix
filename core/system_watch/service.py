"""Centralized system watch service managing background monitoring, diffing, and subscriptions."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Generic, Mapping, TypeVar

from core.system_watch.diff import compute_changeset
from core.system_watch.platform.base import PlatformWakeHintProvider
from core.system_watch.types import ChangeSet, Subscription
from core.system_watch.watcher import Watcher
from utils.logger import get_logger

T = TypeVar("T")
_logger = get_logger(__name__)


class SystemWatchService:
    """Application-wide background monitoring and change detection service.

    Invariants:
    - Dedicated scheduler thread with a single wake event and per-watcher monotonic due times.
    - Demand-driven polling: a watcher is polled only while it has active subscribers.
    - Wake hints trigger immediate re-snapshots with debounced burst coalescing.
    - Isolated watcher execution: failing/slow watchers never delay others.
    - Per-watcher exponential backoff with rate-limited warning logs.
    - Isolated subscriber callbacks: one failing subscriber never breaks others.
    - Replay support: subscribers can immediately receive the current snapshot upon connect.
    - Safe deterministic start/stop lifecycle.
    """

    MAX_BACKOFF_S: float = 30.0
    LOG_RATE_LIMIT_S: float = 5.0

    def __init__(self, wake_hints: PlatformWakeHintProvider | None = None) -> None:
        self._wake_hints = wake_hints
        self._watchers: dict[str, Watcher[Any]] = {}
        self._subscribers: dict[str, list[Callable[[ChangeSet[Any]], None]]] = {}
        self._due_times: dict[str, float] = {}
        self._consecutive_failures: dict[str, int] = {}
        self._last_error_log: dict[str, float] = {}
        self._last_snapshot: dict[str, Mapping[str, Any]] = {}

        self._lock = threading.RLock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def register_watcher(self, watcher: Watcher[Any]) -> None:
        """Register a watcher implementation with the service."""
        with self._lock:
            key = watcher.key
            self._watchers[key] = watcher
            if key not in self._subscribers:
                self._subscribers[key] = []
            if key not in self._due_times:
                self._due_times[key] = 0.0
            if key not in self._consecutive_failures:
                self._consecutive_failures[key] = 0

    def start(self) -> None:
        """Start the background scheduler thread and optional platform wake hints."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._wake_event.clear()

            self._thread = threading.Thread(
                target=self._scheduler_loop,
                name="system-watch-scheduler",
                daemon=True,
            )
            self._thread.start()

            if self._wake_hints is not None:
                try:
                    self._wake_hints.start(self)
                except Exception as exc:
                    _logger.debug("Failed starting platform wake hint provider: %s", exc)

    def stop(self, timeout: float = 2.0) -> None:
        """Stop platform wake hints and shut down the scheduler thread."""
        self._stop_event.set()
        self._wake_event.set()

        if self._wake_hints is not None:
            try:
                self._wake_hints.stop()
            except Exception as exc:
                _logger.debug("Error stopping platform wake hint provider: %s", exc)

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            self._thread = None

    def request_refresh(self, key: str, debounce_ms: float = 100.0) -> None:
        """Request an accelerated re-snapshot for a watcher with burst debouncing."""
        with self._lock:
            if key not in self._watchers:
                return

            target_due = time.monotonic() + max(0.0, debounce_ms / 1000.0)
            current_due = self._due_times.get(key, float("inf"))
            if target_due < current_due:
                self._due_times[key] = target_due
            self._wake_event.set()

    def subscribe(
        self,
        key: str,
        callback: Callable[[ChangeSet[T]], None],
        replay: bool = True,
    ) -> Subscription:
        """Subscribe to change events for a watcher key.

        Returns a Subscription handle with context manager and unsubscribe support.
        If replay=True and a snapshot is already available, invokes callback immediately.
        """
        with self._lock:
            if key not in self._watchers:
                raise KeyError(f"Watcher key not registered: {key}")

            subs = self._subscribers.setdefault(key, [])
            was_empty = len(subs) == 0
            subs.append(callback)

            has_cached = key in self._last_snapshot
            cached_snapshot = self._last_snapshot.get(key)

            if was_empty:
                # First subscriber: schedule immediate poll
                self._due_times[key] = time.monotonic()
                self._wake_event.set()

        def _unsubscribe() -> None:
            with self._lock:
                current_subs = self._subscribers.get(key, [])
                if callback in current_subs:
                    current_subs.remove(callback)

        subscription = Subscription(key=key, unsubscribe_fn=_unsubscribe)

        if replay and has_cached and cached_snapshot is not None:
            changeset = ChangeSet(
                added=cached_snapshot,
                removed={},
                updated={},
                current=cached_snapshot,
            )
            try:
                callback(changeset)
            except Exception as exc:
                _logger.error("Error during initial replay to subscriber for '%s': %s", key, exc)

        return subscription

    def get_snapshot(self, key: str) -> Mapping[str, Any]:
        """Return the most recently cached snapshot for a watcher key."""
        with self._lock:
            return dict(self._last_snapshot.get(key, {}))

    def _scheduler_loop(self) -> None:
        """Main scheduler loop tracking monotonic due times across active watchers."""
        while not self._stop_event.is_set():
            now = time.monotonic()
            with self._lock:
                active_keys = [k for k in self._watchers if len(self._subscribers.get(k, [])) > 0]
                if not active_keys:
                    next_timeout = 1.0
                else:
                    min_due = min(self._due_times.get(k, now) for k in active_keys)
                    next_timeout = max(0.0, min_due - now)

            # Wait for next due time or wake event
            if self._wake_event.wait(timeout=next_timeout):
                self._wake_event.clear()

            if self._stop_event.is_set():
                break

            now = time.monotonic()
            due_watchers: list[Watcher[Any]] = []
            with self._lock:
                for k, watcher in self._watchers.items():
                    if len(self._subscribers.get(k, [])) > 0:
                        if self._due_times.get(k, 0.0) <= now:
                            due_watchers.append(watcher)

            for watcher in due_watchers:
                if self._stop_event.is_set():
                    break
                self._poll_watcher(watcher)

    def _poll_watcher(self, watcher: Watcher[Any]) -> None:
        """Execute a single watcher snapshot with error isolation and backoff."""
        key = watcher.key
        try:
            new_snapshot = watcher.snapshot()
        except Exception as exc:
            self._handle_watcher_error(watcher, exc)
            return

        with self._lock:
            subs = list(self._subscribers.get(key, []))
            if not subs:
                return

            had_failures = self._consecutive_failures.get(key, 0) > 0
            self._consecutive_failures[key] = 0
            next_due = time.monotonic() + watcher.base_poll_interval
            current_due = self._due_times.get(key, 0.0)
            if current_due <= time.monotonic() or current_due > next_due:
                self._due_times[key] = next_due

            old_snapshot = self._last_snapshot.get(key, {})
            changeset = compute_changeset(old_snapshot, new_snapshot)
            self._last_snapshot[key] = new_snapshot

        if had_failures:
            _logger.info("Watcher '%s' recovered successfully.", key)

        if changeset.has_changes:
            for sub in subs:
                try:
                    sub(changeset)
                except Exception as exc:
                    _logger.error("Error in subscriber callback for watcher '%s': %s", key, exc)

    def _handle_watcher_error(self, watcher: Watcher[Any], exc: Exception) -> None:
        """Handle watcher snapshot failure with exponential backoff and rate-limited logging."""
        key = watcher.key
        with self._lock:
            failures = self._consecutive_failures.get(key, 0) + 1
            self._consecutive_failures[key] = failures
            backoff = min(self.MAX_BACKOFF_S, watcher.base_poll_interval * (2 ** min(failures, 5)))
            self._due_times[key] = time.monotonic() + backoff

        now = time.monotonic()
        last_log = self._last_error_log.get(key, 0.0)
        if failures == 1 or (now - last_log) >= self.LOG_RATE_LIMIT_S:
            self._last_error_log[key] = now
            _logger.warning(
                "Watcher '%s' failure (%d consecutive, backoff %.1fs): %s",
                key,
                failures,
                backoff,
                exc,
            )
