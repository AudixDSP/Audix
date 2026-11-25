"""Shared background worker pool for DSP filter preparation and runtime retirement."""

from __future__ import annotations

import concurrent.futures
import queue
import threading
import weakref
from typing import TYPE_CHECKING, Any, Optional

from utils.logger import get_logger

if TYPE_CHECKING:
    from dsp.base_filter import BaseFilter

_STOP_SENTINEL = object()


def _is_released(flt: Any) -> bool:
    state = getattr(flt, "state", None)
    return getattr(state, "name", None) == "RELEASED"


class PrepareExecutor:
    """Shared worker pool executor for background preparation, compiling, and asset loading.

    Adheres strictly to the single-writer invariant and real-time audio constraints:
    - Background prepare jobs run on dedicated worker threads, never on Tier-2 audio thread.
    - Coalesces rapid prepare requests using generation tokens and per-filter exclusivity.
    - Captures, logs, and transitions errors to FilterState.FAILED with last_error.
    - Periodically drains and frees retired runtime assets from the graveyard queue off Tier-2.
    """

    _instance: Optional["PrepareExecutor"] = None
    _lock = threading.RLock()
    _configured_workers: int = 1

    @classmethod
    def configure(cls, workers: int) -> None:
        with cls._lock:
            cls._configured_workers = max(1, int(workers))
            if cls._instance is not None:
                cls._instance._set_worker_count(cls._configured_workers)

    @classmethod
    def shared(cls) -> "PrepareExecutor":
        with cls._lock:
            if cls._instance is None:
                cls._instance = PrepareExecutor(workers=cls._configured_workers)
            return cls._instance

    @classmethod
    def unregister(cls, flt: BaseFilter) -> None:
        inst = cls._instance
        if inst is not None:
            with inst._reg_lock:
                inst._registered_filters.discard(flt)

    def __init__(self, workers: int = 1) -> None:
        self._queue: queue.Queue[tuple[Optional[BaseFilter], Any]] = queue.Queue()
        self._registered_filters: weakref.WeakSet[Any] = weakref.WeakSet()
        self._reg_lock = threading.Lock()
        self._drain_lock = threading.Lock()
        self._logger = get_logger("dsp.PrepareExecutor")
        self._running = True
        self._workers_lock = threading.Lock()
        self._workers: list[threading.Thread] = []
        self._worker_stops: list[threading.Event] = []
        self._target_workers = max(1, int(workers))

        self._retire_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="PrepareExecutor-retire",
        )
        self._retire_futures: set[concurrent.futures.Future[Any]] = set()
        self._retire_lock = threading.Lock()

        self._set_worker_count(self._target_workers)

    def submit_retire(self, flt: Any, rt: Any = None) -> concurrent.futures.Future[Any]:
        """Submit a retired runtime destruction task to _retire_pool off the audio thread."""
        filter_id = getattr(flt, "filter_id", flt.__class__.__name__ if hasattr(flt, "__class__") else str(flt))
        with self._reg_lock:
            if hasattr(flt, "_drain_graveyard"):
                self._registered_filters.add(flt)

        def _destroy() -> None:
            if hasattr(flt, "_free_runtime"):
                flt._free_runtime(rt)
            elif callable(flt):
                flt()
            elif hasattr(flt, "close"):
                flt.close()

        future = self._retire_pool.submit(_destroy)
        with self._retire_lock:
            self._retire_futures.add(future)
        future.add_done_callback(lambda f: self._retire_done(f, filter_id))
        return future

    def _retire_done(self, future_or_id: Any, filter_id: str = "") -> None:
        if isinstance(future_or_id, str):
            filter_id = future_or_id
            self._logger.error(
                "Failed to destroy retired DSP runtime for %s",
                filter_id,
                exc_info=True,
            )
            return
        with self._retire_lock:
            self._retire_futures.discard(future_or_id)
        self._on_done(future_or_id, filter_id)

    def _on_done(self, future_or_id: Any, filter_id: str = "") -> None:
        if isinstance(future_or_id, str):
            filter_id = future_or_id
            self._logger.error(
                "Failed to destroy retired DSP runtime for %s",
                filter_id,
                exc_info=True,
            )
            return
        try:
            if hasattr(future_or_id, "result"):
                future_or_id.result()
        except Exception:
            self._logger.error(
                "Failed to destroy retired DSP runtime for %s",
                filter_id,
                exc_info=True,
            )

    def _set_worker_count(self, count: int) -> None:
        with self._workers_lock:
            count = max(1, int(count))
            if len(self._workers) == count:
                return
            if count > len(self._workers):
                for i in range(len(self._workers), count):
                    stop_event = threading.Event()
                    worker = threading.Thread(
                        target=self._run_loop,
                        args=(stop_event,),
                        name=f"PrepareExecutor-worker-{i}",
                        daemon=True,
                    )
                    self._workers.append(worker)
                    self._worker_stops.append(stop_event)
                    worker.start()
            else:
                excess_workers: list[threading.Thread] = []
                while len(self._workers) > count:
                    excess_workers.append(self._workers.pop())
                    self._worker_stops.pop().set()
                for w in excess_workers:
                    if w.is_alive() and w is not threading.current_thread():
                        w.join(timeout=1.0)

    def submit(self, flt: BaseFilter, gen: int) -> None:
        """Submit a background prepare task for a specific filter generation."""
        with self._reg_lock:
            self._registered_filters.add(flt)
        self._queue.put((flt, gen))

    def submit_spare_replenish(self, flt: BaseFilter) -> None:
        """Submit background task to replenish spare runtime without altering lifecycle state."""
        if _is_released(flt):
            return
        with self._reg_lock:
            self._registered_filters.add(flt)
        self._queue.put((flt, "spare"))

    def _drain_all_graveyards(self) -> None:
        if not self._drain_lock.acquire(blocking=False):
            return
        try:
            with self._reg_lock:
                filters = list(self._registered_filters)
            for flt in filters:
                try:
                    flt._drain_graveyard()
                    spare_mgr = getattr(flt, "_spare_mgr", None)
                    if self._running and spare_mgr is not None and getattr(spare_mgr, "_needs_replenish", False):
                        spare_mgr._needs_replenish = False
                        self.submit_spare_replenish(flt)
                except Exception:
                    self._logger.error(
                        "Failed to destroy retired DSP runtime for %s",
                        flt.filter_id,
                        exc_info=True,
                    )
        finally:
            self._drain_lock.release()

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully shut down the executor and deterministically release all native handles.

        1. Signals and stops prepare worker threads.
        2. Drains all filter graveyards across registered filters.
        3. Awaits completion of all pending retirement callbacks in _retire_pool.
        4. Shuts down _retire_pool deterministically.
        """
        self._running = False
        with self._workers_lock:
            for stop_event in self._worker_stops:
                stop_event.set()
            for _ in self._workers:
                self._queue.put((None, _STOP_SENTINEL))
            if wait:
                for worker in self._workers:
                    if worker.is_alive() and worker is not threading.current_thread():
                        worker.join(timeout=2.0)
            self._workers.clear()
            self._worker_stops.clear()

        # Drain graveyards for all registered filters
        with self._drain_lock:
            with self._reg_lock:
                filters = list(self._registered_filters)
                self._registered_filters.clear()
            for flt in filters:
                try:
                    flt._drain_graveyard()
                except Exception:
                    self._logger.error(
                        "Failed to destroy retired DSP runtime for %s",
                        flt.filter_id,
                        exc_info=True,
                    )

        # Drain pending retirement callbacks
        with self._retire_lock:
            pending_futures = list(self._retire_futures)
        for fut in pending_futures:
            if not fut.done():
                try:
                    fut.result(timeout=2.0 if wait else 0.05)
                except Exception as exc:
                    self._logger.debug("Pending retirement future exception during shutdown: %s", exc)

        # Shut down retirement pool
        if self._retire_pool is not None:
            self._retire_pool.shutdown(wait=wait, cancel_futures=False)

        # Clear singleton instance if this is the shared instance
        with PrepareExecutor._lock:
            if PrepareExecutor._instance is self:
                PrepareExecutor._instance = None

    def _run_loop(self, stop_event: Optional[threading.Event] = None) -> None:
        while self._running and (stop_event is None or not stop_event.is_set()):
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                self._drain_all_graveyards()
                continue

            flt, gen = item
            if gen is _STOP_SENTINEL:
                self._queue.task_done()
                break

            try:
                if gen == "spare":
                    if flt is not None and not _is_released(flt):
                        try:
                            flt._replenish_spare()
                        except Exception as e:
                            self._logger.warning("Replenish spare failed for %s: %s", flt.__class__.__name__, e)
                    continue

                if flt is None:
                    continue

                # Discard stale generations or released filters immediately
                if _is_released(flt) or gen != flt._cfg_gen:
                    continue
                flt._run_prepare(gen)
            except Exception as e:
                self._logger.exception("Unexpected error in PrepareExecutor loop: %s", e)
            finally:
                self._queue.task_done()
                self._drain_all_graveyards()


def shutdown_prepare_executor(wait: bool = True) -> None:
    """Deterministically shut down the shared PrepareExecutor during application teardown."""
    with PrepareExecutor._lock:
        inst = PrepareExecutor._instance
        PrepareExecutor._instance = None
    if inst is not None:
        inst.shutdown(wait=wait)


__all__ = ["PrepareExecutor", "shutdown_prepare_executor"]
