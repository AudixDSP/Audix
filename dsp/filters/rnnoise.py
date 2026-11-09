"""RNNoise implementation of the DSP filter contract."""
from __future__ import annotations

import ctypes
from typing import Any, Optional

import numpy as np

from dsp.base_filter import SpareRuntimeFilter
from dsp.native_lib import load_native_library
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
            except Exception as exc:
                logger = get_logger("dsp.rnnoise")
                logger.debug("rnnoise destroy error on close: %s", exc)
            self.state = None
            self._closed = True


class RNNoiseFilter(SpareRuntimeFilter):
    """Wrapper for native RNNoise library conforming to unified filter lifecycle."""

    reports_vad: bool = True
    filter_key: str = "rnnoise"
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int | dict[str, Any] = 1,
        sample_rate: int = 48000,
        settings: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(channels, dict):
            settings = channels
            channels = int(kwargs.get("channels", 1))
            sample_rate = int(kwargs.get("sample_rate", 48000))
        elif settings is None and "settings" in kwargs:
            settings = kwargs["settings"]
        settings = settings or {}
        super().__init__(
            frame_samples=frame_samples,
            channels=1,
            sample_rate=sample_rate,
            settings=settings,
        )
        self._frame_samples = frame_samples
        self._fn_create = None
        self._fn_process = None
        self._fn_destroy = None

        if self.enabled:
            self.request_prepare()

    def _load_library(self) -> None:
        if self._fn_create and self._fn_process:
            return

        library = load_native_library("rnnoise")
        try:
            self._fn_create = library.rnnoise_create
            self._fn_process = library.rnnoise_process_frame
            self._fn_destroy = getattr(library, "rnnoise_destroy", None)
        except AttributeError as exc:
            raise RuntimeError(f"Required RNNoise C-API symbol missing: {exc}") from exc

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

    def _build_runtime(self, *args: Any, **kwargs: Any) -> RNNoiseRuntime:
        self._load_library()
        return self._create_runtime_instance()

    def _reset_in_place(self, rt: Any) -> None:
        if isinstance(rt, RNNoiseRuntime):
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
        if isinstance(rt, RNNoiseRuntime):
            rt.close()
