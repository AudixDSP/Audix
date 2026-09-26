"""Interface contract for canonical-frame DSP nodes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class BaseFilter(ABC):
    """Transforms a 480-sample float32 frame, optionally using far-end audio."""

    # Subclasses that produce voice-activity-detection probabilities
    # should override this to True so the pipeline can evaluate the
    # VAD gate without tight-coupling to a specific filter class.
    reports_vad: bool = False

    @abstractmethod
    def process(
        self, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, float]:
        """Return the processed canonical frame and an optional activity metric."""

    def __init__(self) -> None:
        pass

    def reset(self) -> None:
        """Reset state accumulated between frames."""

    def release(self) -> None:
        """Release resources held by the filter."""

    def configure(self, path: str, value) -> None:
        """Apply a non-real-time parameter mutation."""

    def warm_up(self) -> None:
        """Warm up execution kernels if needed."""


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
        # Sanitize invalid numeric results before returning to the caller to
        # protect downstream consumers from NaN/inf values originating from
        # parameter edge cases or native code.
        if sanitize:
            np.nan_to_num(self._output, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self._output[:, 0] if mono else self._output
