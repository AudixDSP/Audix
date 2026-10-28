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
    - Teardown (clear / release): Safely releases spare assets off the audio thread.
    """

    def __init__(self) -> None:
        self._spare_rt: Any = None
        self._spare_gen: int = 0
        self._spare_consumed_gen: int = 0

    @property
    def has_spare(self) -> bool:
        """True if a pre-allocated spare runtime is ready for swapping."""
        return self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen

    def clear(self) -> Any:
        """Clear and return the spare runtime for off-thread teardown."""
        spare = self._spare_rt
        self._spare_rt = None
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
        filter_instance: BaseFilter,
        factory_fn: Callable[[], Any],
        logger: logging.Logger,
    ) -> None:
        """Build the next spare runtime on the PrepareExecutor worker thread.

        Logs a WARNING if instantiation fails outside Tier-2.
        """
        from dsp.base_filter import FilterState
        if filter_instance.state == FilterState.RELEASED or self.has_spare:
            return

        try:
            spare = factory_fn()
            self._spare_rt = spare
            self._spare_gen += 1
        except Exception as exc:
            logger.warning(
                "Failed to replenish spare runtime for %s: %s",
                filter_instance.__class__.__name__,
                exc,
            )
