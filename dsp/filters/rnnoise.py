"""RNNoise implementation of the DSP filter contract."""
from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

import numpy as np

from dsp.base_filter import BaseFilter


class RNNoiseFilter(BaseFilter):
    """Wrapper for the native RNNoise library using a single canonical frame."""

    def __init__(self, frame_samples: int, enabled: bool) -> None:
        self._frame_samples = frame_samples
        self.enabled = enabled
        self._state = None
        self._load_library()
        self._state = self._fn_create(None)
        if not self._state:
            raise RuntimeError("RNNoise init failed.")
        self._pcm_in = np.zeros(self._frame_samples, dtype=np.float32)
        self._pcm_out = np.zeros(self._frame_samples, dtype=np.float32)
        self._ptr_in = self._pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._ptr_out = self._pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def _load_library(self) -> None:
        system, arch = platform.system().lower(), platform.machine().lower()
        if system == "windows":
            relative_path = Path("lib/win/x64/rnnoise.dll")
        elif system == "darwin":
            relative_path = Path("lib/mac/librnnoise.dylib")
        elif system == "linux":
            relative_path = Path("lib/linux/arm64/librnnoise.so") if "arm" in arch else Path("lib/linux/x64/librnnoise.so")
        else:
            raise RuntimeError(f"Unsupported OS: {system}")

        library_path = Path(__file__).resolve().parents[2] / relative_path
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

    def process(self, frame: np.ndarray, far_end_ref=None) -> tuple[np.ndarray, float]:
        if frame.shape[0] != self._frame_samples:
            raise ValueError(f"RNNoise expects {self._frame_samples} samples, got {frame.shape[0]}")
        if not self.enabled:
            return frame, 0.0
        np.multiply(frame, 32767.0, out=self._pcm_in)
        probability = self._fn_process(self._state, self._ptr_out, self._ptr_in)
        np.multiply(self._pcm_out, 1.0 / 32767.0, out=self._pcm_out)
        return self._pcm_out, float(probability)

    def on_config_changed(self, path: str, value) -> None:
        if path == "dsp.rnnoise_enabled":
            self.enabled = value

    def reset(self) -> None:
        self.close()
        self._state = self._fn_create(None)
        if not self._state:
            raise RuntimeError("RNNoise reset failed.")

    def close(self) -> None:
        if self._state and self._fn_destroy:
            try:
                self._fn_destroy(self._state)
            finally:
                self._state = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
