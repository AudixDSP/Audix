"""RNNoise implementation of the DSP filter contract."""
from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

import numpy as np

from dsp.base_filter import BaseFilter
from utils.config import bundled_root
from utils.logger import get_logger


class RNNoiseFilter(BaseFilter):
    """Wrapper for the native RNNoise library using a single canonical frame."""

    reports_vad: bool = True

    def __init__(self, frame_samples: int, enabled: bool) -> None:
        super().__init__()
        self._frame_samples = frame_samples
        self.enabled = enabled
        self._loaded = False
        self._state = None
        self._pcm_in = None
        self._pcm_out = None
        self._ptr_in = None
        self._ptr_out = None

        if self.enabled:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._load_library()
        self._state = self._fn_create(None)
        if not self._state:
            raise RuntimeError("RNNoise init failed.")
        self._pcm_in = np.zeros(self._frame_samples, dtype=np.float32)
        self._pcm_out = np.zeros(self._frame_samples, dtype=np.float32)
        self._ptr_in = self._pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._ptr_out = self._pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._loaded = True

    def _load_library(self) -> None:
        system, arch = platform.system().lower(), platform.machine().lower()
        if system == "windows":
            relative_path = Path("lib/win/x64/rnnoise.dll")
        elif system == "darwin":
            relative_path = Path("lib/mac/librnnoise.dylib")
        elif system == "linux":
            if arch in ("aarch64", "arm64", "armv8l") or "arm" in arch:
                relative_path = Path("lib/linux/arm64/librnnoise.so")
            else:
                relative_path = Path("lib/linux/x64/librnnoise.so")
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

    def process(self, frame: np.ndarray, far_end_ref=None) -> tuple[np.ndarray, float]:
        if frame.shape[0] != self._frame_samples:
            raise ValueError(f"RNNoise expects {self._frame_samples} samples, got {frame.shape[0]}")
        if not self.enabled or not self._loaded or not self._state:
            return frame, 0.0

        np.multiply(frame, 32767.0, out=self._pcm_in)
        state = self._state
        if not state:
            return frame, 0.0
        try:
            probability = self._fn_process(state, self._ptr_out, self._ptr_in)
        except Exception:
            # On C-level errors, output silence rather than a frozen buffer
            # from the previous frame (which causes robotic looping artifacts).
            self._pcm_out.fill(0.0)
            probability = 0.0
        # Protect against NaN/inf from native code.
        if not np.isfinite(probability):
            probability = 0.0
        np.multiply(self._pcm_out, 1.0 / 32767.0, out=self._pcm_out)
        return self._pcm_out, float(probability)

    def configure(self, path: str, value) -> None:
        new_enabled = self.enabled
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "rnnoise_enabled" in value["dsp"]:
                new_enabled = bool(value["dsp"]["rnnoise_enabled"])
        elif path == "dsp.rnnoise_enabled":
            new_enabled = bool(value)
        else:
            return

        if new_enabled and not self._loaded:
            try:
                self._ensure_loaded()
            except Exception as e:
                logger = get_logger(__name__)
                logger.exception(f"Lazy loading RNNoise failed: {e}")
                self.enabled = False
                return

        if new_enabled != self.enabled:
            self.reset()
        self.enabled = new_enabled

    def reset(self) -> None:
        if not self._loaded:
            return
        if self._state and self._fn_destroy:
            try:
                self._fn_destroy(self._state)
            except Exception:
                pass
        self._state = self._fn_create(None)
        if not self._state:
            raise RuntimeError("RNNoise reset failed.")

    def release(self) -> None:
        if not self._loaded:
            return
        state, self._state = self._state, None
        if state and self._fn_destroy:
            try:
                self._fn_destroy(state)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass
