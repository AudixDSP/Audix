"""Unified interface contract for canonical-frame DSP nodes."""
from __future__ import annotations

from abc import ABC, abstractmethod
import threading
from typing import Optional

import numpy as np


class BaseFilter(ABC):
    """Unified interface contract for all canonical-frame DSP nodes.

    Every filter in Audix shares this exact lifecycle:
    - is_ready indicates if the filter is ready to process audio frames.
      While False, process() passes frames through bit-exactly with zero delay and zero allocations.
    - trigger_prepare() initiates non-blocking background preparation/compilation.
    - wait_until_ready() allows synchronization in tests and pre-warming routines.
    - warm_up() executes synchronous preparation, immediately marking the filter ready.
    """

    reports_vad: bool = False
    enabled: bool = False

    def __init__(self) -> None:
        self._is_ready: bool = False
        self._is_preparing: bool = False
        self._prep_lock = threading.Lock()
        self._prep_thread: threading.Thread | None = None
        self._reset_pending: bool = False

    @property
    def is_ready(self) -> bool:
        """Return True if the filter is initialized and ready to process audio."""
        return self._is_ready

    def trigger_prepare(self) -> None:
        """Trigger background preparation in a dedicated worker thread."""
        with self._prep_lock:
            if self._is_ready or self._is_preparing:
                return
            self._is_preparing = True

        def _worker() -> None:
            try:
                self._prepare()
                with self._prep_lock:
                    self._is_ready = True
            except Exception:
                pass
            finally:
                with self._prep_lock:
                    self._is_preparing = False

        t = threading.Thread(target=_worker, name=f"{self.__class__.__name__}-prep", daemon=True)
        self._prep_thread = t
        t.start()

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        """Wait for background preparation to finish (for tests / synchronization)."""
        t = getattr(self, "_prep_thread", None)
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        return self._is_ready

    def warm_up(self) -> None:
        """Synchronously prepare resources, immediately marking the filter ready."""
        self._prepare()
        with self._prep_lock:
            self._is_ready = True

    def _prepare(self) -> None:
        """Subclasses override this to perform compilation, model loading, etc."""
        self._is_ready = True

    @abstractmethod
    def process(
        self, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, float]:
        """Return the processed canonical frame and an optional activity metric."""

    def reset(self) -> None:
        """Reset state accumulated between frames."""

    def release(self) -> None:
        """Release resources held by the filter."""

    def configure(self, path: str, value) -> None:
        """Apply a non-real-time parameter mutation."""


class PreallocatedFrameFilter(BaseFilter):
    """Common fixed-frame storage for filters that support mono or N channels."""

    def __init__(self, frame_samples: int, channels: int) -> None:
        super().__init__()
        self.frame_samples = frame_samples
        self.channels = channels
        self._output = np.empty((frame_samples, channels), dtype=np.float32)

    def _matrix(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        mono = frame.ndim == 1 or (frame.ndim == 2 and frame.shape[1] == 1)
        matrix = frame[:, None] if frame.ndim == 1 else frame
        if matrix.shape != self._output.shape or matrix.dtype != np.float32:
            raise ValueError("Filters require configured contiguous float32 canonical frames.")
        if not matrix.flags['C_CONTIGUOUS']:
            raise ValueError("Filters require configured contiguous float32 canonical frames.")
        return matrix, mono

    def _result(self, mono: bool, sanitize: bool = True) -> np.ndarray:
        if sanitize:
            np.nan_to_num(self._output, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self._output[:, 0] if mono else self._output
