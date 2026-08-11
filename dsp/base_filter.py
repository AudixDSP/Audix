"""Interface contract for canonical-frame DSP nodes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

class BaseFilter(ABC):
    """Transforms a 480-sample float32 frame, optionally using far-end audio."""

    @abstractmethod
    def process(
        self, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, float]:
        """Return the processed canonical frame and an optional activity metric."""

    def reset(self) -> None:
        """Reset state accumulated between frames."""

    def close(self) -> None:
        """Release resources held by the filter."""

    def on_config_changed(self, path: str, value) -> None:
        """Apply a non-real-time parameter mutation."""


class PreallocatedFrameFilter(BaseFilter):
    """Common fixed-frame storage for filters that support mono or N channels."""

    def __init__(self, frame_samples: int, channels: int, enabled: bool) -> None:
        self.frame_samples = frame_samples
        self.channels = channels
        self.enabled = enabled
        self._output = np.empty((frame_samples, channels), dtype=np.float32)

    def _matrix(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        mono = frame.ndim == 1
        matrix = frame[:, None] if mono else frame
        if matrix.shape != self._output.shape or matrix.dtype != np.float32:
            raise ValueError("Filters require configured contiguous float32 canonical frames.")
        return matrix, mono

    def _result(self, mono: bool) -> np.ndarray:
        return self._output[:, 0] if mono else self._output
