"""Reusable spare runtime manager for zero-allocation Tier-2 resets."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from dsp.base_filter import BaseFilter


@runtime_checkable
class ResettableRuntime(Protocol):
    """Protocol for filter runtime engines supporting state clearing."""

    def reset(self) -> None: ...


class SpareRuntimeManager:
    """Manages pre-allocated spare runtimes for zero-allocation Tier-2 resets.

    Adheres strictly to the Audix real-time architecture:
    - Tier-2 swap (swap_on_reset): Lock-free, zero-allocation, and log-free on the audio thread.
    - Tier-1 replenish (replenish): Runs on background PrepareExecutor; logs WARNING on failure.
    - Teardown (clear / release / invalidate): Safely releases spare assets off the audio thread.
    """

    def __init__(self, filter_id: str = "") -> None:
        self.filter_id = filter_id
        self._lock = threading.Lock()
        self._spare_rt: Any = None
        self._spare_gen: int = 0
        self._spare_consumed_gen: int = -1
        self._needs_replenish: bool = False

    @property
    def spare_runtime(self) -> Any:
        """Read-only access to current spare runtime object."""
        return self._spare_rt

    @property
    def has_spare(self) -> bool:
        """True if a pre-allocated spare runtime is ready for swapping."""
        return self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen

    def take_spare(self, generation: int = 0) -> Any:
        """Attempt to take a valid pre-allocated spare runtime for generation.

        Returns:
            Any | None: The spare runtime if available and valid for generation, else None.
        """
        with self._lock:
            if self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen and (generation == 0 or self._spare_gen == generation):
                spare = self._spare_rt
                self._spare_rt = None
                self._spare_consumed_gen = self._spare_gen
                return spare
        return None

    def invalidate(self, destroy_fn: Optional[Callable[[Any], None]] = None) -> None:
        """Invalidate and release any existing spare runtime safely off Tier-2."""
        with self._lock:
            spare = self._spare_rt
            self._spare_rt = None
            self._spare_consumed_gen = self._spare_gen
        if spare is not None and destroy_fn is not None:
            try:
                destroy_fn(spare)
            except Exception:
                logger = logging.getLogger("dsp.spare_runtime")
                logger.error("Failed to destroy retired DSP runtime for %s", self.filter_id or "SpareRuntimeManager", exc_info=True)

    def clear(self) -> Any:
        """Clear and return the spare runtime for off-thread teardown."""
        with self._lock:
            spare = self._spare_rt
            self._spare_rt = None
            self._spare_consumed_gen = self._spare_gen
        return spare

    def swap_on_reset(self, filter_instance: BaseFilter, active_rt: Any) -> tuple[Any, bool]:
        """Atomically swap the active runtime with the spare runtime on Tier-2.

        Invariants:
        - Must NOT allocate heap memory.
        - Must NOT acquire blocking locks (uses non-blocking try-acquire).
        - Must NOT perform logging or I/O.

        Returns:
            tuple[Any, bool]: (active_runtime, was_swapped)
        """
        spare = None
        if self._lock.acquire(blocking=False):
            try:
                if self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen:
                    spare = self._spare_rt
                    self._spare_consumed_gen = self._spare_gen
                    self._spare_rt = None
            finally:
                self._lock.release()

        if spare is not None:
            filter_instance.swap_active_runtime(spare, active_rt)
            self._needs_replenish = True
            return spare, True

        # Fallback in-place reset if spare runtime is unavailable or contended
        reset_fn = getattr(active_rt, "reset", None)
        if callable(reset_fn):
            reset_fn()
        return active_rt, False

    def replenish(
        self,
        generation_or_filter: Any,
        factory_fn: Optional[Callable[[], Any]] = None,
        destroy_or_logger: Any = None,
    ) -> None:
        """Build the next spare runtime on the PrepareExecutor worker thread.

        Supports both:
        - replenish(generation: int, factory_fn: Callable[[], Any], destroy_fn: Optional[Callable[[Any], None]])
        - replenish(filter_instance: BaseFilter, factory_fn: Callable[[], Any], logger: logging.Logger)
        """
        logger = logging.getLogger("dsp.spare_runtime")
        filter_instance: Optional[BaseFilter] = None
        if isinstance(generation_or_filter, int):
            generation = generation_or_filter
            destroy_fn = destroy_or_logger if callable(destroy_or_logger) else None
        else:
            filter_instance = generation_or_filter
            from dsp.base_filter import FilterState

            with filter_instance._state_lock:
                if filter_instance._lifecycle_state == FilterState.RELEASED:
                    return
                generation = filter_instance._cfg_gen
            destroy_fn = filter_instance.destroy_runtime
            if hasattr(destroy_or_logger, "warning"):
                logger = destroy_or_logger

        if factory_fn is None:
            return

        with self._lock:
            if self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen and self._spare_gen == generation:
                return

        try:
            spare = factory_fn()
        except Exception as exc:
            name = self.filter_id or "SpareRuntimeManager"
            logger.warning(
                "Failed to replenish spare runtime for %s (gen %d): %s",
                name,
                generation,
                exc,
            )
            return

        if filter_instance is not None:
            from dsp.base_filter import FilterState

            with filter_instance._state_lock:
                is_stale = (
                    filter_instance._lifecycle_state == FilterState.RELEASED
                    or filter_instance._cfg_gen != generation
                )
            if is_stale:
                if spare is not None and destroy_fn is not None:
                    try:
                        destroy_fn(spare)
                    except Exception:
                        logger.error("Failed to destroy stale spare DSP runtime for %s", self.filter_id or "SpareRuntimeManager", exc_info=True)
                return

        old_spare = None
        with self._lock:
            old_spare = self._spare_rt
            self._spare_rt = spare
            self._spare_gen = generation if generation > 0 else (self._spare_consumed_gen + 1)

        if old_spare is not None and old_spare is not spare and destroy_fn is not None:
            try:
                destroy_fn(old_spare)
            except Exception:
                logger.error("Failed to destroy retired DSP runtime for %s", self.filter_id or "SpareRuntimeManager", exc_info=True)


def __getattr__(name: str) -> Any:
    if name == "SpareRuntimeFilter":
        from dsp.base_filter import SpareRuntimeFilter

        return SpareRuntimeFilter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["SpareRuntimeManager", "ResettableRuntime"]
