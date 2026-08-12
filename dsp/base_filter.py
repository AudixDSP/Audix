"""Interface contract for canonical-frame DSP nodes."""
from __future__ import annotations

from abc import ABC, abstractmethod
import threading
from typing import Optional

import numpy as np

class BaseFilter(ABC):
    """Transforms a 480-sample float32 frame, optionally using far-end audio."""

    @abstractmethod
    def process(
        self, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, float]:
        """Return the processed canonical frame and an optional activity metric."""

    def __init__(self) -> None:
        # Per-filter reentrant lock to protect state mutations vs real-time processing.
        self._lock = threading.RLock()

    def reset(self) -> None:
        """Reset state accumulated between frames."""

    def reset_state(self) -> None:
        """Reset all runtime filter state that must be cleared on channel or format changes."""
        self.reset()

    def close(self) -> None:
        """Release resources held by the filter."""

    def on_config_changed(self, path: str, value) -> None:
        """Apply a non-real-time parameter mutation."""


class PreallocatedFrameFilter(BaseFilter):
    """Common fixed-frame storage for filters that support mono or N channels."""

    def __init__(self, frame_samples: int, channels: int, enabled: bool) -> None:
        super().__init__()
        self.frame_samples = frame_samples
        self.channels = channels
        self.enabled = enabled
        self._output = np.empty((frame_samples, channels), dtype=np.float32)

    def _matrix(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        mono = frame.ndim == 1 or (frame.ndim == 2 and frame.shape[1] == 1)
        matrix = frame[:, None] if frame.ndim == 1 else frame
        if matrix.shape != self._output.shape or matrix.dtype != np.float32:
            raise ValueError("Filters require configured contiguous float32 canonical frames.")
        return matrix, mono

    def _result(self, mono: bool) -> np.ndarray:
        # Sanitize invalid numeric results before returning to the caller to
        # protect downstream consumers from NaN/inf values originating from
        # parameter edge cases or native code.
        np.nan_to_num(self._output, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self._output[:, 0] if mono else self._output
