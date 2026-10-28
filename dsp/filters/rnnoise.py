"""RNNoise implementation of the DSP filter contract."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
from typing import Any, Optional

import numpy as np

from dsp.base_filter import BaseFilter, PrepareExecutor, FilterState
from utils.config import bundled_root
from utils.logger import get_logger


class RNNoiseRuntime:
    """Encapsulates native RNNoise C handle and pre-allocated conversion buffers."""

    def __init__(
        self,
        state: ctypes.c_void_p,
        frame_samples: int,
        fn_process: Any,
        fn_destroy: Any,
    ) -> None:
        self.state = state
        self.frame_samples = frame_samples
        self.fn_process = fn_process
        self.fn_destroy = fn_destroy
        self.pcm_in = np.zeros(frame_samples, dtype=np.float32)
        self.pcm_out = np.zeros(frame_samples, dtype=np.float32)
        self.ptr_in = self.pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.ptr_out = self.pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._closed = False

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if self._closed or not self.state:
            return frame, 0.0
        np.multiply(frame, 32767.0, out=self.pcm_in)
        try:
            probability = self.fn_process(self.state, self.ptr_out, self.ptr_in)
        except Exception:
            self.pcm_out.fill(0.0)
            probability = 0.0
        if not np.isfinite(probability):
            probability = 0.0
        np.multiply(self.pcm_out, 1.0 / 32767.0, out=self.pcm_out)
        return self.pcm_out, float(probability)

    def close(self) -> None:
        if not self._closed and self.state and self.fn_destroy:
            try:
                self.fn_destroy(self.state)
            except Exception:
                pass
            self.state = None
            self._closed = True


class RNNoiseFilter(BaseFilter):
    """Wrapper for native RNNoise library conforming to unified filter lifecycle."""

    reports_vad: bool = True
    filter_key: str = "rnnoise"
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int,
        settings: dict[str, Any],
        channels: int = 1,
        sample_rate: int = 48000,
    ) -> None:
        super().__init__(frame_samples=frame_samples, channels=1)
        self._frame_samples = frame_samples
        self.sample_rate = sample_rate
        self.enabled = bool(settings["enabled"])

        self._fn_create = None
        self._fn_process = None
        self._fn_destroy = None

        # Spare runtime for zero-allocation RT reset
        self._spare_rt: Optional[RNNoiseRuntime] = None
        self._spare_gen: int = 0
        self._spare_consumed_gen: int = 0

        if self.enabled:
            self.request_prepare()

    @property
    def _state(self) -> Any:
        # Backward compatibility for tests inspecting _state
        rt = self._rt or self._pending_rt
        return rt.state if rt is not None else None

    @_state.setter
    def _state(self, val: Any) -> None:
        # Compatibility hook for mocks in legacy tests
        if val is not None and (self._rt is None or getattr(self._rt, "state", None) != val):
            rt = RNNoiseRuntime(val, self._frame_samples, self._fn_process, self._fn_destroy)
            self._rt = rt
            self._pending_rt = rt
        elif val is None and self._rt is not None:
            self._rt = None
            self._pending_rt = None

    def _load_library(self) -> None:
        if self._fn_create and self._fn_process:
            return

        system, arch = platform.system().lower(), platform.machine().lower()
        if system == "windows":
            relative_path = Path("bin/win_x64/rnnoise.dll")
        elif system == "darwin":
            relative_path = Path("bin/mac/librnnoise.dylib")
        elif system == "linux":
            if arch in ("aarch64", "arm64", "armv8l") or "arm" in arch:
                relative_path = Path("bin/linux/arm64/librnnoise.so")
            else:
                relative_path = Path("bin/linux/x64/librnnoise.so")
        else:
            raise RuntimeError(f"Unsupported OS: {system}")

        library_path = bundled_root() / relative_path
        if not library_path.exists():
            raise FileNotFoundError(f"Library not found: {library_path}")

        library = ctypes.CDLL(os.fspath(library_path))
        self._fn_create = getattr(library, "rnnoise_create", getattr(library, "_rnnoise_create", None))
        self._fn_process = getattr(library, "rnnoise_process_frame", getattr(library, "_rnnoise_process_frame", None))
        self._fn_destroy = getattr(library, "rnnoise_destroy", getattr(library, "_rnnoise_destroy", None))

        if not self._fn_create or not self._fn_process:
            raise RuntimeError("Required RNNoise C-API functions not found.")

        self._fn_create.argtypes, self._fn_create.restype = [ctypes.c_void_p], ctypes.c_void_p
        self._fn_process.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
        self._fn_process.restype = ctypes.c_float
        if self._fn_destroy:
            self._fn_destroy.argtypes, self._fn_destroy.restype = [ctypes.c_void_p], None

    def _create_runtime_instance(self) -> RNNoiseRuntime:
        state = self._fn_create(None)
        if not state:
            raise RuntimeError("RNNoise init failed.")
        return RNNoiseRuntime(state, self._frame_samples, self._fn_process, self._fn_destroy)

    def _build_runtime(self, gen: int) -> RNNoiseRuntime:
        self._load_library()
        return self._create_runtime_instance()

    def _after_ready(self, gen: int) -> None:
        PrepareExecutor.shared().submit_spare_replenish(self)

    def warm_up(self) -> None:
        super().warm_up()
        if self.state != FilterState.RELEASED and self._spare_rt is None:
            if self._fn_create:
                try:
                    spare = self._create_runtime_instance()
                    self._spare_rt = spare
                    self._spare_gen += 1
                    self._spare_consumed_gen = 0
                except Exception:
                    pass

    def _replenish_spare(self) -> None:
        if self.state == FilterState.RELEASED or self._spare_rt is not None:
            return
        if self._fn_create:
            try:
                spare = self._create_runtime_instance()
                self._spare_rt = spare
                self._spare_gen += 1
            except Exception:
                pass

    def _handle_active_reset(self, rt: Any) -> None:
        """Swap to pre-built spare runtime on Tier-2 without RT allocation."""
        if self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen:
            spare = self._spare_rt
            self._spare_consumed_gen = self._spare_gen
            self._spare_rt = None
            old_rt = self._rt
            self._rt = spare
            self._pending_rt = spare
            if old_rt is not None:
                self._graveyard.put_nowait(old_rt)
            PrepareExecutor.shared().submit_spare_replenish(self)
        elif rt is not None and hasattr(rt, "pcm_in"):
            rt.pcm_in.fill(0.0)
            rt.pcm_out.fill(0.0)

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, Optional[float]]:
        if frame.shape[0] != self._frame_samples:
            raise ValueError(f"RNNoise expects {self._frame_samples} samples, got {frame.shape[0]}")
        out, prob = rt.process(frame)
        return out, prob

    def _free_runtime(self, rt: Any) -> None:
        if rt is not None and hasattr(rt, "close"):
            rt.close()

    def release(self) -> None:
        super().release()
        if self._spare_rt is not None:
            spare, self._spare_rt = self._spare_rt, None
            self._free_runtime(spare)
