"""Reusable spare runtime manager for zero-allocation Tier-2 resets."""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Protocol, runtime_checkable, TYPE_CHECKING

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
        self._spare_rt: Any = None
        self._spare_gen: int = 0
        self._spare_consumed_gen: int = -1

    @property
    def has_spare(self) -> bool:
        """True if a pre-allocated spare runtime is ready for swapping."""
        return self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen

    def take_spare(self, generation: int = 0) -> Any:
        """Attempt to take a valid pre-allocated spare runtime for generation.

        Returns:
            Any | None: The spare runtime if available and valid for generation, else None.
        """
        if self._spare_rt is not None and (self._spare_gen == generation or generation == 0 or self._spare_gen != self._spare_consumed_gen):
            spare = self._spare_rt
            self._spare_rt = None
            self._spare_consumed_gen = self._spare_gen
            return spare
        return None

    def invalidate(self, destroy_fn: Optional[Callable[[Any], None]] = None) -> None:
        """Invalidate and release any existing spare runtime."""
        spare = self._spare_rt
        self._spare_rt = None
        self._spare_consumed_gen = self._spare_gen
        if spare is not None and destroy_fn is not None:
            try:
                destroy_fn(spare)
            except Exception as exc:
                logger = logging.getLogger("dsp.spare_runtime")
                logger.error("Failed to destroy retired DSP runtime for %s", self.filter_id or "SpareRuntimeManager", exc_info=True)

    def clear(self) -> Any:
        """Clear and return the spare runtime for off-thread teardown."""
        spare = self._spare_rt
        self._spare_rt = None
        self._spare_consumed_gen = self._spare_gen
        return spare

    def swap_on_reset(self, filter_instance: BaseFilter, active_rt: Any) -> tuple[Any, bool]:
        """Atomically swap the active runtime with the spare runtime on Tier-2.

        Invariants:
        - Must NOT allocate heap memory.
        - Must NOT acquire blocking locks.
        - Must NOT perform logging or I/O.

        Returns:
            tuple[Any, bool]: (active_runtime, was_swapped)
        """
        if self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen:
            spare = self._spare_rt
            self._spare_consumed_gen = self._spare_gen
            self._spare_rt = None

            filter_instance._rt = spare
            filter_instance._pending_rt = spare

            if active_rt is not None:
                filter_instance._graveyard.put_nowait(active_rt)

            from dsp.base_filter import PrepareExecutor
            PrepareExecutor.shared().submit_spare_replenish(filter_instance)
            return spare, True

        # Fallback in-place reset if spare runtime is not yet available
        if isinstance(active_rt, ResettableRuntime):
            active_rt.reset()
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
        if isinstance(generation_or_filter, int):
            generation = generation_or_filter
            destroy_fn = destroy_or_logger if callable(destroy_or_logger) else None
        else:
            filter_instance = generation_or_filter
            from dsp.base_filter import FilterState
            if filter_instance.state == FilterState.RELEASED or self.has_spare:
                return
            generation = getattr(filter_instance, "_prepare_generation", getattr(filter_instance, "_cfg_gen", 0))
            destroy_fn = getattr(filter_instance, "_destroy_runtime", getattr(filter_instance, "_free_runtime", None))
            if hasattr(destroy_or_logger, "warning"):
                logger = destroy_or_logger

        if factory_fn is None:
            return

        if self.has_spare and self._spare_gen == generation:
            return

        # Destroy old spare if one was allocated
        if self._spare_rt is not None:
            old_spare = self._spare_rt
            self._spare_rt = None
            if destroy_fn is not None:
                try:
                    destroy_fn(old_spare)
                except Exception as exc:
                    logger.error("Failed to destroy retired DSP runtime for %s", self.filter_id or "SpareRuntimeManager", exc_info=True)

        try:
            spare = factory_fn()
            self._spare_rt = spare
            self._spare_gen = generation if generation > 0 else (self._spare_consumed_gen + 1)
        except Exception as exc:
            name = self.filter_id or "SpareRuntimeManager"
            logger.warning(
                "Failed to replenish spare runtime for %s (gen %d): %s",
                name,
                generation,
                exc,
            )


def __getattr__(name: str) -> Any:
    if name == "SpareRuntimeFilter":
        from dsp.base_filter import SpareRuntimeFilter
        return SpareRuntimeFilter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["SpareRuntimeManager", "SpareRuntimeFilter", "ResettableRuntime"]
