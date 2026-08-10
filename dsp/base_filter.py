"""Interface contract for canonical-frame DSP nodes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from utils.resampler import FRAME_SAMPLES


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
