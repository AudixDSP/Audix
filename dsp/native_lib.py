"""Unified native library resolution and loader with explicit diagnostic paths."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from utils.paths import bundled_root

# Canonical Windows library mapping: lib_name -> dll_filename
_LIBRARY_TABLE: dict[str, str] = {
    "rnnoise": "rnnoise.dll",
    "df": "df.dll",
    "webrtc_audio_processing": "webrtc_audio_processing.dll",
    "audix_dsp": "audix_dsp.dll",
}


def get_native_library_path(name: str) -> Path:
    """Resolve the Windows x64 filesystem path for a canonical native library.

    Raises:
        ValueError: If the library name is unrecognized.
    """
    key = name.lower()
    if key not in _LIBRARY_TABLE:
        raise ValueError(f"Unknown native library '{name}'. Known libraries: {list(_LIBRARY_TABLE.keys())}")

    win_file = _LIBRARY_TABLE[key]
    rel_path = Path("bin") / "win_x64" / win_file
    return bundled_root() / rel_path


def load_native_library(name: str) -> ctypes.CDLL:
    """Load a native shared library via ctypes with explicit diagnostic validation.

    Raises:
        FileNotFoundError: If the library file is missing at the resolved path.
        OSError: If the operating system fails to load the shared library.
    """
    path = get_native_library_path(name)
    resolved_path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Native library '{name}' not found at: {resolved_path}")

    try:
        return ctypes.CDLL(os.fspath(path))
    except Exception as exc:
        raise OSError(f"Failed to load native library '{name}' from {resolved_path}: {exc}") from exc


class MonoNativePlanarRuntime:
    """Shared pre-allocated planar buffers, reset, and 1D/2D fan-out for mono native C runtimes."""

    def __init__(self, frame_samples: int, channels: int = 1) -> None:
        self.frame_samples = frame_samples
        self.channels = channels
        self.pcm_in = np.zeros(frame_samples, dtype=np.float32)
        self.pcm_out = np.zeros(frame_samples, dtype=np.float32)
        self.ptr_in = self.pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.ptr_out = self.pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._ret_buf_1d = np.zeros(frame_samples, dtype=np.float32)
        self._ret_buf_2d = np.zeros((frame_samples, channels), dtype=np.float32)
        self._closed = False

    def reset(self) -> None:
        """Zero out pre-allocated planar scratch buffers and return arrays."""
        self.pcm_in.fill(0.0)
        self.pcm_out.fill(0.0)
        self._ret_buf_1d.fill(0.0)
        self._ret_buf_2d.fill(0.0)

    def _prepare_mono_input(self, frame: np.ndarray, scale: float = 1.0) -> None:
        src = frame if frame.ndim == 1 else frame[:, 0]
        if scale == 1.0:
            np.copyto(self.pcm_in, src)
        else:
            np.multiply(src, scale, out=self.pcm_in)
        np.nan_to_num(self.pcm_in, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    def _finalize_mono_output(self, frame: np.ndarray, scale: float = 1.0) -> np.ndarray:
        if scale != 1.0:
            np.multiply(self.pcm_out, scale, out=self.pcm_out)
        np.nan_to_num(self.pcm_out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        if frame.ndim == 1:
            np.copyto(self._ret_buf_1d, self.pcm_out)
            return self._ret_buf_1d
        n_copy = min(self.channels, frame.shape[1])
        for ch in range(n_copy):
            np.copyto(self._ret_buf_2d[:, ch], self.pcm_out)
        if n_copy < self.channels:
            self._ret_buf_2d[:, n_copy:].fill(0.0)
        return self._ret_buf_2d
