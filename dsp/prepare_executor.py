"""Shared background worker pool for DSP filter preparation and runtime retirement."""

from __future__ import annotations

import concurrent.futures
import queue
import threading
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from dsp.types import FilterState
from utils.logger import get_logger

if TYPE_CHECKING:
    from dsp.base_filter import BaseFilter
    from dsp.pipeline import DSPPipeline

_STOP_SENTINEL = object()


class PrepareExecutor:
    """Shared worker pool executor for background preparation, compiling, and asset loading.

    Adheres strictly to the single-writer invariant and real-time audio constraints:
    - Background prepare jobs run on dedicated worker threads, never on Tier-2 audio thread.
    - Coalesces rapid prepare requests using generation tokens and per-filter exclusivity.
    - Captures, logs, and transitions errors to FilterState.FAILED with last_error.
    - Periodically drains and frees retired runtime assets from the graveyard queue off Tier-2.
    """

    _instance: PrepareExecutor | None = None
    _lock = threading.RLock()
    _configured_workers: int = 1

    @classmethod
    def configure(cls, workers: int) -> None:
        with cls._lock:
            cls._configured_workers = max(1, int(workers))
            if cls._instance is not None:
                cls._instance._set_worker_count(cls._configured_workers)

    @classmethod
    def shared(cls) -> PrepareExecutor:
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

    @classmethod
    def unregister_pipeline(cls, pipeline: DSPPipeline) -> None:
        inst = cls._instance
        if inst is not None:
            with inst._reg_lock:
                inst._registered_pipelines.discard(pipeline)

    def __init__(self, workers: int = 1) -> None:
        self._queue: queue.Queue[tuple[Any, Any]] = queue.Queue()
        self._registered_filters: weakref.WeakSet[Any] = weakref.WeakSet()
        self._registered_pipelines: weakref.WeakSet[Any] = weakref.WeakSet()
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

    def submit_retire(self, flt: BaseFilter | Callable[[], Any], rt: Any = None) -> concurrent.futures.Future[Any]:
        """Submit a retired runtime destruction task to _retire_pool off the audio thread."""
        if callable(flt) and rt is None and not hasattr(flt, "_free_runtime"):
            filter_id = getattr(flt, "__name__", "callback")
            future = self._retire_pool.submit(flt)
        else:
            filter_id = flt.filter_id  # type: ignore[union-attr]
            with self._reg_lock:
                self._registered_filters.add(flt)
            future = self._retire_pool.submit(flt._free_runtime, rt)  # type: ignore[union-attr]
        with self._retire_lock:
            self._retire_futures.add(future)
        future.add_done_callback(lambda f: self._retire_done(f, filter_id))
        return future

    def _retire_done(self, future: concurrent.futures.Future[Any], filter_id: str = "") -> None:
        with self._retire_lock:
            self._retire_futures.discard(future)
        try:
            future.result()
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
        if flt.state == FilterState.RELEASED:
            return
        with self._reg_lock:
            self._registered_filters.add(flt)
        self._queue.put((flt, "spare"))

    def register_pipeline(self, pipeline: DSPPipeline) -> None:
        """Register a DSPPipeline weakly for off-thread retired filter pruning."""
        with self._reg_lock:
            self._registered_pipelines.add(pipeline)

    def submit_prune(self, pipeline: DSPPipeline) -> None:
        """Non-blocking prune request queued from Tier-2 when retired filters await teardown."""
        if self._running:
            self._queue.put_nowait((pipeline, "prune"))

    def _drain_all_graveyards(self) -> None:
        if not self._drain_lock.acquire(blocking=False):
            return
        try:
            with self._reg_lock:
                filters = list(self._registered_filters)
                pipelines = list(self._registered_pipelines)
            for pipeline in pipelines:
                try:
                    pipeline.prune_retired_filters()
                except Exception:
                    self._logger.error(
                        "Failed to prune retired DSP filters",
                        exc_info=True,
                    )
            for flt in filters:
                try:
                    flt._drain_graveyard()
                    if self._running and flt.consume_spare_replenish_request():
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

        # Drain graveyards for all registered pipelines and filters
        with self._drain_lock:
            with self._reg_lock:
                filters = list(self._registered_filters)
                pipelines = list(self._registered_pipelines)
                self._registered_filters.clear()
                self._registered_pipelines.clear()
            for pipeline in pipelines:
                try:
                    pipeline.prune_retired_filters()
                except Exception:
                    self._logger.error(
                        "Failed to prune retired DSP filters during shutdown",
                        exc_info=True,
                    )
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

    def _run_loop(self, stop_event: threading.Event | None = None) -> None:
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
                if gen == "prune":
                    if flt is not None:
                        flt.prune_retired_filters()
                    continue

                if gen == "spare":
                    if flt is not None and flt.state != FilterState.RELEASED:
                        try:
                            flt._replenish_spare()
                        except Exception as e:
                            self._logger.warning("Replenish spare failed for %s: %s", flt.__class__.__name__, e)
                    continue

                if flt is None:
                    continue

                # Discard stale generations or released filters immediately
                if flt.state == FilterState.RELEASED or gen != flt._cfg_gen:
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
