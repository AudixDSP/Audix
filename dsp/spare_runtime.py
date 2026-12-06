"""Reusable spare runtime manager for zero-allocation Tier-2 resets."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from dsp.types import FilterState

if TYPE_CHECKING:
    from dsp.base_filter import BaseFilter


class SpareRuntimeManager:
    """Manages pre-allocated spare runtimes for zero-allocation Tier-2 resets.

    Adheres strictly to the Audix real-time architecture:
    - Tier-2 swap (swap_on_reset): Lock-free, zero-allocation, and log-free on the audio thread.
    - Tier-1 replenish (replenish): Runs on background PrepareExecutor; logs WARNING on failure.
    - Teardown (invalidate): Safely releases spare assets off the audio thread.
    """

    def __init__(self, filter_id: str = "") -> None:
        self.filter_id = filter_id
        self._lock = threading.Lock()
        self._spare_rt: Any = None
        self._spare_gen: int = 0
        self._spare_consumed_gen: int = -1
        self._needs_replenish: bool = False

    @property
    def has_spare(self) -> bool:
        """True if a pre-allocated spare runtime is ready for swapping."""
        return self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen

    def invalidate(self, destroy_fn: Callable[[Any], None] | None = None) -> None:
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

        return active_rt, False

    def replenish(
        self,
        filter_instance: BaseFilter,
        factory_fn: Callable[[], Any],
        logger: logging.Logger,
    ) -> None:
        """Build the next spare runtime on the PrepareExecutor worker thread."""
        with filter_instance._state_lock:
            if filter_instance._lifecycle_state == FilterState.RELEASED:
                return
            generation = filter_instance._cfg_gen
        destroy_fn = filter_instance.destroy_runtime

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

        with filter_instance._state_lock:
            is_stale = (
                filter_instance._lifecycle_state == FilterState.RELEASED
                or filter_instance._cfg_gen != generation
            )
        if is_stale:
            if spare is not None:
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

        if old_spare is not None and old_spare is not spare:
            try:
                destroy_fn(old_spare)
            except Exception:
                logger.error("Failed to destroy retired DSP runtime for %s", self.filter_id or "SpareRuntimeManager", exc_info=True)


__all__ = ["SpareRuntimeManager"]
