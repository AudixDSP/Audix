"""Unified base class for preallocated Numba JIT-accelerated DSP filters."""

from __future__ import annotations

import dataclasses
import threading
from abc import abstractmethod
from typing import Any

import numpy as np

from dsp.base_filter import PreallocatedFrameFilter


class NumbaFilter(PreallocatedFrameFilter):
    """Unified base class for all canonical Numba DSP filter nodes.

    Provides:
    - Shared JIT kernel compilation registry and warm-up logic.
    - Declarative parameter updates via dataclass reflection without per-key dictionary parsing.
    - Thread-safe state resets: control-thread reset() strictly requests a reset generation,
      while state array clearing occurs exclusively on the Tier-2 audio thread hook.
    """

    _COMPILED_KERNELS: set[tuple[str, int, int]] = set()
    _COMPILE_LOCK = threading.Lock()

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int,
        settings: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(frame_samples=frame_samples, channels=channels)
        self.sample_rate = sample_rate
        cfg = settings or {}
        self.enabled = bool(cfg.get("enabled", False))
        self._params = self._create_params(cfg)
        self._allocate_state()
        self._reset_state()
        if self.enabled:
            self.request_prepare()

    def _alloc_compile_scratch(self, *fills: float | tuple[float, Any]) -> tuple[np.ndarray, ...]:
        """Allocate scratch input/output matrices and per-channel state arrays for JIT compilation."""
        scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        state_arrays = []
        for spec in fills:
            val, dtype = spec if isinstance(spec, tuple) else (spec, np.float32)
            if val == 0.0:
                arr = np.zeros(self.channels, dtype=dtype)
            elif val == 1.0 and dtype is np.float32:
                arr = np.ones(self.channels, dtype=dtype)
            else:
                arr = np.full(self.channels, val, dtype=dtype)
            state_arrays.append(arr)
        return (scratch_in, scratch_out, *state_arrays)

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
