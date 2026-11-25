"""Unified interface contract for canonical-frame DSP nodes with standard lifecycle."""

from __future__ import annotations

import concurrent.futures
import queue
import threading
import time
import weakref
from abc import ABC
from enum import Enum
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

from dsp.spare_runtime import SpareRuntimeManager
from utils.logger import get_logger


@runtime_checkable
class FilterRuntime(Protocol):
    """Runtime protocol for DSP filters with explicit teardown."""

    def close(self) -> None:
        """Release underlying native or internal resources."""
        ...


@runtime_checkable
class ResettableRuntime(Protocol):
    """Runtime protocol for DSP filters with state reset."""

    def reset(self) -> None:
        """Reset internal filter history and delay lines."""
        ...


@runtime_checkable
class ReleasableRuntime(Protocol):
    """Runtime protocol for DSP filters with release teardown."""

    def release(self) -> None:
        """Release underlying native resources."""
        ...


class FilterState(Enum):
    """Lifecycle states of a DSP filter node."""

    UNPREPARED = "UNPREPARED"
    PREPARING = "PREPARING"
    READY = "READY"
    FAILED = "FAILED"
    RELEASED = "RELEASED"
    ERROR = "ERROR"


_STOP_SENTINEL = object()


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
        self._registered_filters: weakref.WeakSet[BaseFilter] = weakref.WeakSet()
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
            if isinstance(flt, BaseFilter):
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
        if flt.state == FilterState.RELEASED:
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


class BaseFilter(ABC):
    """Unified interface contract for all canonical-frame DSP nodes.

    Every filter in Audix shares this standardized lifecycle:
    - FilterState machine: UNPREPARED -> PREPARING -> READY, PREPARING -> FAILED, and RELEASED.
    - Generation-token prepare with make-before-break runtime swapping.
    - Single-writer cross-thread ownership:
        * Control thread writes _pending_rt and increments _reset_gen.
        * Tier-2 audio thread exclusively writes _rt and _reset_seen without locks.
        * Retired runtimes are sent to _graveyard and freed by PrepareExecutor.
    - Bit-exact bypass when disabled or runtime absent, with activity metric None.
    - Zero memory allocations, zero locks, and zero file/native operations on Tier-2.
    """

    reports_vad: bool = False
    enabled: bool = False
    filter_key: str = ""
    latency_samples: int = 0
    is_prewarm: bool = False
    reference_device: str | None = None

    def __init__(self, frame_samples: int = 480, channels: int = 1) -> None:
        self._state_lock = threading.Lock()
        self._logger = get_logger(f"dsp.{self.__class__.__name__}")
        self.frame_samples = frame_samples
        self.channels = channels

        # Crossfade pre-allocated resources (zero allocations on Tier-2)
        shape = (frame_samples, channels) if channels > 1 else (frame_samples,)
        self._fade_scratch = np.zeros(shape, dtype=np.float32)
        self._fade_temp = np.zeros(shape, dtype=np.float32)
        ramp_1d = np.linspace(0.0, 1.0, frame_samples, endpoint=False, dtype=np.float32)
        self._fade_in_ramp = ramp_1d[:, np.newaxis] if channels > 1 else ramp_1d
        self._fade_out_ramp = (1.0 - ramp_1d)[:, np.newaxis] if channels > 1 else (1.0 - ramp_1d)
        if channels == 1:
            self._fade_scratch_2d = self._fade_scratch[:, np.newaxis]
            self._fade_temp_2d = self._fade_temp[:, np.newaxis]
            self._fade_in_ramp_2d = ramp_1d[:, np.newaxis]
            self._fade_out_ramp_2d = (1.0 - ramp_1d)[:, np.newaxis]
        else:
            self._fade_scratch_2d = self._fade_scratch
            self._fade_temp_2d = self._fade_temp
            self._fade_in_ramp_2d = self._fade_in_ramp
            self._fade_out_ramp_2d = self._fade_out_ramp
        self._was_active: bool = False
        self._has_processed: bool = False
        self._retiring: bool = False

        # Generation counters (Single-Writer rule)
        self._cfg_gen: int = 0  # Written only by control thread
        self._pending_rt: Any = None  # Written only by control/PrepareExecutor
        self._consumed_pending_rt: Any = None  # Written only by Tier-2 audio thread
        self._rt: Any = None  # Written only by Tier-2 audio thread
        self._reset_gen: int = 0  # Written only by control thread
        self._reset_seen: int = 0  # Written only by Tier-2 audio thread

        self._lifecycle_state: FilterState = FilterState.UNPREPARED
        self._error_code: int = 0
        self._last_error: Optional[str] = None

        # Graveyard queue for non-realtime destruction off audio thread
        self._graveyard: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._graveyard_lock = threading.Lock()

        # In-flight prepare concurrency protection
        self._prepare_in_flight: bool = False
        self._prepare_dirty: bool = False
        self._prepare_thread_id: Optional[int] = None
        self.last_prepare_ms: float = 0.0

    @property
    def filter_id(self) -> str:
        return self.filter_key or self.__class__.__name__

    @filter_id.setter
    def filter_id(self, value: str) -> None:
        self.filter_key = value

    @property
    def _prepare_generation(self) -> int:
        return self._cfg_gen

    def _request_prepare(self, force: bool = False) -> None:
        self.request_prepare(force=force)

    def swap_active_runtime(self, new_rt: Any, old_rt: Any | None = None) -> None:
        """Atomically update active runtime and enqueue retired runtime to graveyard."""
        self._rt = new_rt
        if old_rt is not None and old_rt is not new_rt:
            self._graveyard.put_nowait(old_rt)

    def destroy_runtime(self, rt: Any) -> None:
        """Public hook for destroying a runtime off the audio thread."""
        self._destroy_runtime(rt)

    def _destroy_runtime(self, rt: Any) -> None:
        self._free_runtime(rt)

    def _on_disable(self) -> None:
        """Hook called when filter is disabled."""
        pass

    @property
    def state(self) -> FilterState:
        """Return the current lifecycle state."""
        return self._lifecycle_state

    @state.setter
    def state(self, value: FilterState) -> None:
        self._lifecycle_state = value

    @property
    def _state(self) -> FilterState:
        return self._lifecycle_state

    @_state.setter
    def _state(self, value: FilterState) -> None:
        self._lifecycle_state = value

    @property
    def error_code(self) -> int:
        return self._error_code

    @property
    def prepare_generation(self) -> int:
        return self._prepare_generation

    @property
    def _error_code_val(self) -> int:
        return self._error_code

    def _enter_error_state(self, error_code: int) -> None:
        """Zero-allocation native error reporting method for Tier-2 audio thread."""
        self._error_code = error_code
        self._lifecycle_state = FilterState.ERROR

    @property
    def last_error(self) -> Optional[str]:
        """Return description of the most recent error, or None if healthy."""
        return self._last_error

    @property
    def is_ready(self) -> bool:
        """Return True if the filter has finished preparation and is ready."""
        return self._lifecycle_state == FilterState.READY

    @property
    def is_active(self) -> bool:
        """Return True if the filter is enabled and an active runtime is available on audio thread."""
        return self.enabled and self._rt is not None and not self._retiring

    @property
    def retiring(self) -> bool:
        return self._retiring

    def retire(self) -> None:
        self._retiring = True

    def unretire(self) -> None:
        self._retiring = False

    # --- Control context methods ---

    def request_prepare(self, force: bool = False) -> None:
        """Coalescing, non-blocking request for background preparation.

        Enforces strict single-prepare semantics: if the filter is already READY,
        redundant calls are dropped unless force=True.
        """
        with self._state_lock:
            if self._lifecycle_state == FilterState.RELEASED:
                return
            if not force and self._lifecycle_state == FilterState.READY:
                return
            self._cfg_gen += 1
            gen = self._cfg_gen
            self._lifecycle_state = FilterState.PREPARING
            if self._prepare_in_flight:
                self._prepare_dirty = True
                return
        PrepareExecutor.shared().submit(self, gen)

    def retry(self) -> None:
        """Explicitly retry preparation after a FilterState.FAILED failure."""
        with self._state_lock:
            self._last_error = None
            self._lifecycle_state = FilterState.UNPREPARED
        self.request_prepare()

    def request_reset(self) -> None:
        """Request state/delay-line reset across threads using generation counter."""
        self._reset_gen += 1

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        """Wait for background preparation to reach a terminal or ready state."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._lifecycle_state in (FilterState.READY, FilterState.FAILED, FilterState.ERROR, FilterState.RELEASED):
                break
            time.sleep(0.005)
        return self.is_ready

    def warm_up(self) -> None:
        """Synchronously prepare resources, immediately marking the filter ready."""
        curr_thread = threading.get_ident()
        while True:
            with self._state_lock:
                if self._lifecycle_state == FilterState.RELEASED:
                    return
                if not self._prepare_in_flight or self._prepare_thread_id == curr_thread:
                    self._cfg_gen += 1
                    gen = self._cfg_gen
                    self._prepare_in_flight = True
                    self._prepare_dirty = False
                    self._prepare_thread_id = curr_thread
                    self._lifecycle_state = FilterState.PREPARING
                    break
            time.sleep(0.002)

        resubmit_gen: Optional[int] = None
        try:
            t0 = time.perf_counter()
            rt = self._build_runtime(gen)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._state_lock:
                if gen == self._cfg_gen and self._lifecycle_state != FilterState.RELEASED:
                    old_pending = self._pending_rt
                    self._pending_rt = rt
                    if self._rt is None:
                        # Safe before stream start for synchronous test execution
                        self._rt = rt
                        self._consumed_pending_rt = rt
                    if old_pending is not None and old_pending is not rt and old_pending is not self._rt:
                        self._graveyard.put_nowait(old_pending)
                    self._lifecycle_state = FilterState.READY
                    self._error_code = 0
                    self._last_error = None
                    self.last_prepare_ms = elapsed_ms
                else:
                    if rt is not None:
                        self._graveyard.put_nowait(rt)
                if self._prepare_dirty and self._lifecycle_state != FilterState.RELEASED:
                    resubmit_gen = self._cfg_gen
                self._prepare_in_flight = False
                self._prepare_dirty = False
                self._prepare_thread_id = None
        except Exception as exc:
            with self._state_lock:
                if self._lifecycle_state != FilterState.RELEASED:
                    self._lifecycle_state = FilterState.FAILED
                    self._last_error = str(exc)
                self._prepare_in_flight = False
                self._prepare_dirty = False
                self._prepare_thread_id = None
            raise

        if resubmit_gen is not None:
            PrepareExecutor.shared().submit(self, resubmit_gen)

    def release(self) -> None:
        """Release allocated resources during pipeline teardown."""
        with self._state_lock:
            self._lifecycle_state = FilterState.RELEASED
            self._was_active = False
            self._has_processed = False
            self._prepare_in_flight = False
            self._prepare_dirty = False
            self._prepare_thread_id = None
            old_rt, self._rt = self._rt, None
            pending, self._pending_rt = self._pending_rt, None
            self._consumed_pending_rt = None
            if old_rt is not None:
                self._graveyard.put_nowait(old_rt)
            if pending is not None and pending is not old_rt:
                self._graveyard.put_nowait(pending)
        self._drain_graveyard()
        PrepareExecutor.unregister(self)

    def _drain_graveyard(self) -> None:
        """Drain and release retired runtimes off the audio thread."""
        with self._graveyard_lock:
            while not self._graveyard.empty():
                try:
                    dead_rt = self._graveyard.get_nowait()
                except queue.Empty:
                    break
                if dead_rt is not None:
                    try:
                        self._free_runtime(dead_rt)
                    except Exception:
                        self._logger.error(
                            "Failed to destroy retired DSP runtime for %s",
                            self.filter_id,
                            exc_info=True,
                        )

    def _after_ready(self, gen: int) -> None:
        """Hook called on PrepareExecutor after runtime is published and state is READY."""
        pass

    def _run_prepare(self, gen: int) -> None:
        """Executed exclusively on PrepareExecutor background worker thread."""
        curr_thread = threading.get_ident()
        with self._state_lock:
            if self._lifecycle_state == FilterState.RELEASED:
                return
            if self._prepare_in_flight and self._prepare_thread_id != curr_thread:
                self._prepare_dirty = True
                return
            self._prepare_in_flight = True
            self._prepare_thread_id = curr_thread

        while True:
            with self._state_lock:
                if self._lifecycle_state == FilterState.RELEASED:
                    self._prepare_in_flight = False
                    self._prepare_dirty = False
                    self._prepare_thread_id = None
                    return
                target_gen = self._cfg_gen
                self._prepare_dirty = False
                self._lifecycle_state = FilterState.PREPARING

            try:
                t0 = time.perf_counter()
                rt = self._build_runtime(target_gen)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                with self._state_lock:
                    if self._prepare_dirty and self._lifecycle_state != FilterState.RELEASED:
                        continue
                    self._prepare_in_flight = False
                    self._prepare_dirty = False
                    self._prepare_thread_id = None
                    if target_gen == self._cfg_gen and self._lifecycle_state != FilterState.RELEASED:
                        self._lifecycle_state = FilterState.FAILED
                        self._last_error = str(exc)
                        self._logger.exception("Prepare failed for %s (gen %d): %s", self.__class__.__name__, target_gen, exc)
                return

            with self._state_lock:
                is_released = self._lifecycle_state == FilterState.RELEASED
                if target_gen != self._cfg_gen or is_released:
                    if rt is not None:
                        self._graveyard.put(rt)
                    if is_released:
                        self._prepare_in_flight = False
                        self._prepare_dirty = False
                        self._prepare_thread_id = None
                        should_continue = False
                    elif self._prepare_dirty:
                        should_continue = True
                    else:
                        self._prepare_in_flight = False
                        self._prepare_thread_id = None
                        should_continue = False
                else:
                    old_pending = self._pending_rt
                    if old_pending is not None and old_pending is not self._rt and old_pending is not rt:
                        self._graveyard.put_nowait(old_pending)
                    self._prepare_in_flight = False
                    self._prepare_dirty = False
                    self._prepare_thread_id = None
                    self._pending_rt = rt
                    self._lifecycle_state = FilterState.READY
                    self._error_code = 0
                    self._last_error = None
                    self.last_prepare_ms = elapsed_ms
                    should_continue = False

            if is_released:
                self._drain_graveyard()
                return
            elif should_continue:
                self._drain_graveyard()
                continue
            elif target_gen != self._cfg_gen:
                self._drain_graveyard()
                return

            try:
                self._after_ready(target_gen)
            except Exception as exc:
                self._logger.warning("Error in _after_ready for %s: %s", self.__class__.__name__, exc)
            return

    # --- Declarative Template Configuration ---

    def _set_enabled(self, new_enabled: bool) -> None:
        """Handle enabled state transition, requesting reset and prepare when activating."""
        if new_enabled != self.enabled:
            if new_enabled:
                self.request_reset()
            else:
                self._on_disable()
            self.enabled = new_enabled
            if new_enabled and not self.is_ready:
                if self._lifecycle_state == FilterState.FAILED:
                    self.retry()
                elif self._lifecycle_state not in (FilterState.PREPARING, FilterState.RELEASED):
                    self.request_prepare()

    def apply_settings(self, section: dict[str, Any]) -> None:
        """Apply a complete settings dictionary section for this filter."""
        if not isinstance(section, dict):
            return
        if "enabled" in section:
            self._set_enabled(bool(section["enabled"]))
        params = {k: v for k, v in section.items() if k != "enabled"}
        if params:
            self._apply_parameters(params)

    def apply_config(self, settings: dict[str, Any]) -> None:
        """Apply a complete configuration dictionary section to this filter."""
        self.apply_settings(settings)

    def apply_setting(self, name: str, value: Any) -> None:
        """Apply a single named parameter update."""
        if name == "enabled":
            self._set_enabled(bool(value))
        else:
            self._apply_parameters({name: value})

    def configure(self, path: str, value: Any) -> None:
        """Declarative parameter parsing and enabled-edge handling.

        Delegates to apply_settings and apply_setting based on filter_key matching.
        """
        if not self.filter_key:
            return

        key = self.filter_key
        if path == "":
            if isinstance(value, dict) and "dsp" in value:
                dsp = value["dsp"]
                if isinstance(dsp, dict):
                    if key in dsp and isinstance(dsp[key], dict):
                        self.apply_settings(dsp[key])
                    elif "instances" in dsp and isinstance(dsp["instances"], dict) and key in dsp["instances"]:
                        self.apply_settings(dsp["instances"][key])
        elif path in (f"dsp.{key}", f"dsp.instances.{key}"):
            if isinstance(value, dict):
                self.apply_settings(value)
        elif path in (f"dsp.{key}.enabled", f"dsp.instances.{key}.enabled"):
            self.apply_setting("enabled", value)
        elif path.startswith(f"dsp.{key}."):
            param_name = path[len(f"dsp.{key}.") :]
            self.apply_setting(param_name, value)
        elif path.startswith(f"dsp.instances.{key}."):
            param_name = path[len(f"dsp.instances.{key}.") :]
            self.apply_setting(param_name, value)

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        """Subclasses override to apply parameter mutations."""

    # --- Real-Time Audio Context (Tier-2) ---

    def process(self, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        """Process one canonical frame on Tier-2.

        Strict invariants:
        - No locks, no heap allocations, no native create/destroy, no uncaught exceptions.
        - Steady-state bypass remains bit-exact identity pass-through.
        - 1-frame linear crossfade between bypass and active states.
        - Single-writer swap: _pending_rt read lock-free and retired runtimes put to graveyard.
        """
        if self._lifecycle_state == FilterState.RELEASED:
            if self._rt is not None:
                old_rt = self._rt
                self._rt = None
                self._graveyard.put_nowait(old_rt)
            self._was_active = False
            return self._process_bypass(frame)

        if self._lifecycle_state == FilterState.ERROR:
            pending = self._pending_rt
            if pending is not self._consumed_pending_rt and pending is not None:
                old_rt = self._rt
                self._rt = pending
                self._consumed_pending_rt = pending
                if old_rt is not None and old_rt is not pending:
                    self._graveyard.put_nowait(old_rt)
                self._error_code = 0
                if self._lifecycle_state == FilterState.ERROR:
                    self._lifecycle_state = FilterState.READY
            else:
                return self._process_bypass(frame)

        # 1. Non-blocking runtime swap (make-before-break)
        pending = self._pending_rt
        if pending is not self._consumed_pending_rt:
            old_rt = self._rt
            self._rt = pending
            self._consumed_pending_rt = pending
            if old_rt is not None and old_rt is not pending:
                self._graveyard.put_nowait(old_rt)

        # 2. Reset check using generation counter (no lost updates)
        if self._reset_gen != self._reset_seen:
            self._reset_seen = self._reset_gen
            if self._rt is not None:
                self._handle_active_reset(self._rt)
            if not (self.enabled and self._rt is not None and not self._retiring):
                self._was_active = False

        is_active = self.enabled and self._rt is not None and not self._retiring

        # Initial frame fast-path: if filter was pre-prepared and active on very first frame,
        # skip crossfade directly into steady-state active.
        if not self._has_processed:
            self._has_processed = True
            if is_active:
                self._was_active = True
                try:
                    res = self._process_active(self._rt, frame, far_end_ref)
                except Exception:
                    self._enter_error_state(-1)
                    self._was_active = False
                    return self._process_bypass(frame)
                if self._lifecycle_state == FilterState.ERROR:
                    self._was_active = False
                    return self._process_bypass(frame)
                return res if isinstance(res, tuple) else (res, None)
            else:
                self._was_active = False
                return self._process_bypass(frame)

        # 3. Steady-state bypass verification (bit-exact pass-through)
        if not is_active and not self._was_active:
            return self._process_bypass(frame)

        # 4. Steady-state active processing
        if is_active and self._was_active:
            try:
                res = self._process_active(self._rt, frame, far_end_ref)
            except Exception:
                self._enter_error_state(-1)
                self._was_active = False
                return self._process_bypass(frame)
            if self._lifecycle_state == FilterState.ERROR:
                self._was_active = False
                return self._process_bypass(frame)
            return res if isinstance(res, tuple) else (res, None)

        # 5. Transition: Bypass -> Active (1-frame crossfade dry -> wet)
        if is_active and not self._was_active:
            try:
                res = self._process_active(self._rt, frame, far_end_ref)
            except Exception:
                self._enter_error_state(-1)
                self._was_active = False
                return self._process_bypass(frame)
            if self._lifecycle_state == FilterState.ERROR:
                self._was_active = False
                return self._process_bypass(frame)
            wet, prob = res if isinstance(res, tuple) else (res, None)
            self._was_active = True
            out = self._crossfade_frames(dry=frame, wet=wet, fade_in=True)
            return out, prob

        # 6. Transition: Active -> Bypass (1-frame crossfade wet -> dry)
        # Reached when not is_active and self._was_active
        self._was_active = False
        if self._rt is not None:
            try:
                res = self._process_active(self._rt, frame, far_end_ref)
            except Exception:
                self._enter_error_state(-1)
                return self._process_bypass(frame)
            if self._lifecycle_state == FilterState.ERROR:
                return self._process_bypass(frame)
            wet, _ = res if isinstance(res, tuple) else (res, None)
            out = self._crossfade_frames(dry=frame, wet=wet, fade_in=False)
            return out, None
        return self._process_bypass(frame)

    def _crossfade_frames(self, dry: np.ndarray, wet: np.ndarray, fade_in: bool) -> np.ndarray:
        """Linearly crossfade between dry and wet over one canonical frame.

        Zero allocations when shapes match pre-allocated scratch buffers.
        """
        if dry.shape == self._fade_scratch.shape and wet.shape == self._fade_scratch.shape:
            if fade_in:
                # dry * (1 - ramp) + wet * ramp
                np.multiply(dry, self._fade_out_ramp, out=self._fade_scratch)
                np.multiply(wet, self._fade_in_ramp, out=self._fade_temp)
                np.add(self._fade_scratch, self._fade_temp, out=self._fade_scratch)
            else:
                # wet * (1 - ramp) + dry * ramp
                np.multiply(wet, self._fade_out_ramp, out=self._fade_scratch)
                np.multiply(dry, self._fade_in_ramp, out=self._fade_temp)
                np.add(self._fade_scratch, self._fade_temp, out=self._fade_scratch)
            return self._fade_scratch
        elif self.channels == 1 and dry.shape == self._fade_scratch_2d.shape:
            if wet.shape == self._fade_scratch_2d.shape:
                if fade_in:
                    np.multiply(dry, self._fade_out_ramp_2d, out=self._fade_scratch_2d)
                    np.multiply(wet, self._fade_in_ramp_2d, out=self._fade_temp_2d)
                    np.add(self._fade_scratch_2d, self._fade_temp_2d, out=self._fade_scratch_2d)
                else:
                    np.multiply(wet, self._fade_out_ramp_2d, out=self._fade_scratch_2d)
                    np.multiply(dry, self._fade_in_ramp_2d, out=self._fade_temp_2d)
                    np.add(self._fade_scratch_2d, self._fade_temp_2d, out=self._fade_scratch_2d)
                return self._fade_scratch_2d
            if wet.shape == self._fade_scratch.shape:
                dry_1d = dry[:, 0]
                if fade_in:
                    np.multiply(dry_1d, self._fade_out_ramp, out=self._fade_scratch)
                    np.multiply(wet, self._fade_in_ramp, out=self._fade_temp)
                    np.add(self._fade_scratch, self._fade_temp, out=self._fade_scratch)
                else:
                    np.multiply(wet, self._fade_out_ramp, out=self._fade_scratch)
                    np.multiply(dry_1d, self._fade_in_ramp, out=self._fade_temp)
                    np.add(self._fade_scratch, self._fade_temp, out=self._fade_scratch)
                return self._fade_scratch_2d
        if True:
            n = dry.shape[0]
            ramp = np.linspace(0.0, 1.0, n, endpoint=False, dtype=dry.dtype)
            if dry.ndim > 1:
                ramp = ramp[:, np.newaxis]
            if wet.shape != dry.shape:
                wet = wet.reshape(dry.shape)
            if fade_in:
                return dry * (1.0 - ramp) + wet * ramp
            else:
                return wet * (1.0 - ramp) + dry * ramp

    def _handle_active_reset(self, rt: Any) -> None:
        """Reset the active runtime on Tier-2."""
        reset_fn = getattr(rt, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except (RuntimeError, ValueError, OSError):
                # Real-time audio boundary: do not interrupt audio processing on runtime reset failure
                pass

    def _replenish_spare(self) -> None:
        """Subclasses maintaining spare runtimes override this."""
        pass

    def _process_bypass(self, frame: np.ndarray) -> tuple[np.ndarray, Optional[float]]:
        """Bit-exact pass-through in bypass state (§7.4)."""
        return frame, None

    # --- Subclass Contract ---

    def _build_runtime(self, gen: int) -> Any:
        """Compile kernels or load native assets off the audio thread."""
        return True

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        """Process active frame when runtime is present and filter is enabled."""
        return frame, None

    def _free_runtime(self, rt: Any) -> None:
        """Release native assets off the audio thread."""
        if rt is not None:
            if isinstance(rt, FilterRuntime):
                try:
                    rt.close()
                except Exception as exc:
                    self._logger.debug("Error calling close() on runtime %r: %s", rt, exc)
            elif isinstance(rt, ReleasableRuntime):
                try:
                    rt.release()
                except Exception as exc:
                    self._logger.debug("Error calling release() on runtime %r: %s", rt, exc)

    def reset(self) -> None:
        """Reset state accumulated between frames across threads."""
        self.request_reset()


class PreallocatedFrameFilter(BaseFilter):
    """Common fixed-frame storage for filters that support mono or N channels."""

    def __init__(self, frame_samples: int, channels: int) -> None:
        super().__init__(frame_samples=frame_samples, channels=channels)
        self._output = np.empty((frame_samples, channels), dtype=np.float32)

    def _matrix(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        mono = frame.ndim == 1 or (frame.ndim == 2 and frame.shape[1] == 1)
        matrix = frame[:, None] if frame.ndim == 1 else frame
        if matrix.shape != self._output.shape or matrix.dtype != np.float32:
            raise ValueError("Filters require configured contiguous float32 canonical frames.")
        if not matrix.flags["C_CONTIGUOUS"]:
            raise ValueError("Filters require configured contiguous float32 canonical frames.")
        return matrix, mono

    def _result(self, mono: bool, sanitize: bool = True) -> np.ndarray:
        if sanitize:
            np.nan_to_num(self._output, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self._output[:, 0] if mono else self._output

    def _process_bypass(self, frame: np.ndarray) -> tuple[np.ndarray, Optional[float]]:
        if self.channels == 1 and frame.ndim == 2 and frame.shape[1] == 1:
            return frame[:, 0], None
        return frame, None


class SpareRuntimeFilter(PreallocatedFrameFilter):
    """Base class for native DSP filters managing a pre-allocated spare runtime."""

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int = 1,
        sample_rate: int = 48000,
        settings: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(frame_samples=frame_samples, channels=channels)
        self.sample_rate = sample_rate
        self._spare_mgr = SpareRuntimeManager(self.filter_id)
        if settings is not None and "enabled" in settings:
            self.enabled = bool(settings["enabled"])

    @property
    def _spare_rt(self) -> Any:
        return self._spare_mgr.spare_runtime

    def swap_active_runtime(self, new_rt: Any, old_rt: Any | None = None) -> None:
        """Atomically update active runtime and enqueue retired runtime to graveyard."""
        self._rt = new_rt
        if old_rt is not None and old_rt is not new_rt:
            self._graveyard.put_nowait(old_rt)

    def destroy_runtime(self, rt: Any) -> None:
        """Public hook for destroying a runtime off the audio thread."""
        self._destroy_runtime(rt)

    def _destroy_runtime(self, rt: Any) -> None:
        """Destroy runtime instance off audio thread."""
        self._free_runtime(rt)

    def _retire_runtime(self, rt: Any) -> None:
        """Delegate retirement of runtime to graveyard."""
        if rt is not None:
            self._graveyard.put_nowait(rt)

    def _after_ready(self, gen: int | None = None) -> None:
        """Trigger asynchronous spare replenishment once filter is READY."""
        self._spare_mgr._needs_replenish = False
        target_gen = self._prepare_generation if gen is None else gen
        self._spare_mgr.replenish(
            self,
            lambda: self._build_runtime(target_gen),
            self._logger,
        )

    def _replenish_spare(self) -> None:
        """PrepareExecutor worker callback to replenish spare."""
        if self.state == FilterState.RELEASED or self._spare_mgr.has_spare:
            self._spare_mgr._needs_replenish = False
            return
        self._spare_mgr._needs_replenish = False
        target_gen = self._prepare_generation
        self._spare_mgr.replenish(
            self,
            lambda: self._build_runtime(target_gen),
            self._logger,
        )

    def _on_disable(self) -> None:
        """Invalidate the spare manager when filter is disabled."""
        self._spare_mgr.invalidate(self._destroy_runtime)

    def reset(self) -> None:
        """Request a Tier-2 reset without mutating self._rt from the control thread."""
        super().reset()
        if not self._spare_mgr.has_spare:
            PrepareExecutor.shared().submit_spare_replenish(self)

    def _handle_active_reset(self, rt: Any) -> None:
        """Swap to pre-built spare runtime on Tier-2 without RT allocation."""
        new_rt, swapped = self._spare_mgr.swap_on_reset(self, rt)
        if not swapped:
            self._reset_in_place(rt)

    def _reset_in_place(self, rt: Any) -> None:
        """Fallback in-place state zeroing when spare is not yet available."""
        if rt is not None and hasattr(rt, "reset"):
            try:
                rt.reset()
            except (RuntimeError, ValueError, OSError):
                pass

    def release(self) -> None:
        """Release filter and invalidate stale spares."""
        super().release()
        self._spare_mgr.invalidate(self._destroy_runtime)
