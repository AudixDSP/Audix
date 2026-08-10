"""Thread-owned sequential processing of canonical audio frames."""
from __future__ import annotations

import numpy as np

from dsp.base_filter import BaseFilter


class DSPPipeline:
    """Applies an ordered filter chain and evaluates the existing VAD gate."""

    def __init__(self, filters: list[BaseFilter], enabled: bool, vad_gate_enabled: bool, vad_threshold: float) -> None:
        self.filters = filters
        self.enabled = enabled
        self.vad_gate_enabled = vad_gate_enabled
        self.vad_threshold = vad_threshold

    def process(self, frame: np.ndarray, far_end_ref=None, apply_vad_gate: bool = True) -> tuple[np.ndarray, list[float]]:
        if not self.enabled:
            return frame, []
        result, probabilities = frame, []
        for audio_filter in self.filters:
            result, probability = audio_filter.process(result, far_end_ref)
            probabilities.append(probability)
        if apply_vad_gate and self.vad_gate_enabled and probabilities and all(value < self.vad_threshold for value in probabilities):
            result = np.zeros_like(result)
        return result, probabilities

    def reset(self) -> None:
        for audio_filter in self.filters:
            audio_filter.reset()

    def close(self) -> None:
        for audio_filter in self.filters:
            audio_filter.close()
