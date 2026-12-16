"""Unified base class for preallocated native C99 DSP kernel filters."""

from __future__ import annotations

import ctypes
import dataclasses
from abc import abstractmethod
from typing import Any

from dsp.audix_dsp_bindings import AudixDspBindings, load_audix_dsp_bindings
from dsp.base_filter import PreallocatedFrameFilter


class NativeKernelFilter(PreallocatedFrameFilter):
    """Unified base class for canonical DSP filters backed by ``audix_dsp.dll``.

    Provides:
    - Off-audio-thread native library loading and ABI verification in ``_build_runtime()``.
    - Declarative parameter updates via dataclass reflection without per-key dictionary parsing.
    - Thread-safe state resets: control-thread ``reset()`` strictly requests a reset
      generation, while state array clearing occurs exclusively on the Tier-2 audio thread.
    """

    _FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
    _INT32_PTR = ctypes.POINTER(ctypes.c_int32)

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int,
        settings: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(frame_samples=frame_samples, channels=channels)
        self.sample_rate = sample_rate
        self._output_ptr = self._output.ctypes.data_as(self._FLOAT_PTR)
        cfg = settings or {}
        self.enabled = bool(cfg.get("enabled", False))
        self._params = self._create_params(cfg)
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

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        """Declaratively apply parameter updates without per-key manual dictionary unpacking."""
        if dataclasses.is_dataclass(self._params) and not isinstance(self._params, type):
            current = dataclasses.asdict(self._params)
            current.update(params)
            self._params = self._create_params(current)

    def _build_runtime(self, gen: int) -> AudixDspBindings:  # noqa: ARG002
        """Load and verify the native C99 kernel bindings off the RT audio thread."""
        return load_audix_dsp_bindings()

    def _handle_active_reset(self, rt: Any) -> None:
        """Handle state reset strictly on the Tier-2 audio thread."""
        self._reset_state()
