"""Unified base class for preallocated Numba JIT-accelerated DSP filters."""

from __future__ import annotations

import dataclasses
import threading
from abc import abstractmethod
from typing import Any, Set, Tuple

from dsp.base_filter import PreallocatedFrameFilter


class NumbaFilter(PreallocatedFrameFilter):
    """Unified base class for all canonical Numba DSP filter nodes.

    Provides:
    - Shared JIT kernel compilation registry and warm-up logic.
    - Declarative parameter updates via dataclass reflection without per-key dictionary parsing.
    - Thread-safe state resets: control-thread reset() strictly requests a reset generation,
      while state array clearing occurs exclusively on the Tier-2 audio thread hook.
    """

    is_prewarm: bool = False
    _COMPILED_KERNELS: Set[Tuple[str, int, int]] = set()
    _COMPILE_LOCK = threading.Lock()

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int,
        settings: dict[str, Any],
    ) -> None:
        super().__init__(frame_samples=frame_samples, channels=channels)
        self.sample_rate = sample_rate
        self.enabled = bool(settings["enabled"])
        self._params = self._create_params(settings)
        self._allocate_state()
        self._reset_state()
        if self.enabled:
            self.request_prepare()

    @abstractmethod
    def _create_params(self, settings: dict[str, Any]) -> Any:
        """Create or update immutable dataclass parameters for this filter."""

    @abstractmethod
    def _allocate_state(self) -> None:
        """Allocate private numpy state arrays sized to frame_samples and channels."""

    @abstractmethod
    def _reset_state(self) -> None:
        """Clear/re-initialize state arrays to default values (executed exclusively on Tier-2)."""

    @abstractmethod
    def _compile_kernel(self) -> None:
        """Execute Numba kernel once on temporary scratch arrays to trigger compilation."""

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        """Declaratively apply parameter updates without per-key manual dictionary unpacking."""
        if dataclasses.is_dataclass(self._params) and not isinstance(self._params, type):
            current = dataclasses.asdict(self._params)
            current.update(params)
            current["enabled"] = self.enabled
            self._params = self._create_params(current)

    def _build_runtime(self, gen: int) -> Any:
        """Warm up / compile Numba JIT kernel ahead of time using the shared registry."""
        key = (self.filter_key, self.frame_samples, self.channels)
        with NumbaFilter._COMPILE_LOCK:
            if key not in NumbaFilter._COMPILED_KERNELS:
                self._compile_kernel()
                NumbaFilter._COMPILED_KERNELS.add(key)
        return True

    def _handle_active_reset(self, rt: Any) -> None:
        """Handle state reset strictly on the Tier-2 audio thread."""
        self._reset_state()
