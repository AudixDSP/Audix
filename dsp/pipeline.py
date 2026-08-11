"""Thread-owned sequential processing of canonical audio frames."""
from __future__ import annotations

import numpy as np

from dsp.base_filter import BaseFilter
from dsp.filters import AutoGainControl, Compressor, DeEsser, HighPassFilter, RNNoiseFilter, SmartNoiseGate, SoftLimiter, TransientRemoval


class DSPPipeline:
    """Applies an ordered filter chain and evaluates the existing VAD gate."""

    def __init__(self, filters: list[BaseFilter], enabled: bool, vad_gate_enabled: bool, vad_threshold: float) -> None:
        self.filters = filters
        self.enabled = enabled
        self.vad_gate_enabled = vad_gate_enabled
        self.vad_threshold = vad_threshold

    @classmethod
    def create_standard(cls, channels: int, sample_rate: int, frame_samples: int, config, rnnoise: BaseFilter) -> "DSPPipeline":
        """Create the fixed post-mixer chain; RNNoise stays in its existing slot."""
        settings = lambda name: config.get("dsp", name)
        filters: list[BaseFilter] = [
            HighPassFilter(frame_samples, channels, sample_rate, settings("highpass")),
            TransientRemoval(frame_samples, channels, sample_rate, settings("transient_removal")),
            SmartNoiseGate(frame_samples, channels, sample_rate, settings("noise_gate")),
            rnnoise,
            DeEsser(frame_samples, channels, sample_rate, settings("deesser")),
            Compressor(frame_samples, channels, sample_rate, settings("compressor")),
            AutoGainControl(frame_samples, channels, sample_rate, settings("agc")),
            SoftLimiter(frame_samples, channels, sample_rate, settings("limiter")),
        ]
        return cls(filters, True, config.get("dsp", "vad_gate_enabled"), config.get("dsp", "vad_threshold"))

    def on_config_changed(self, path: str, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value:
                dsp_val = value["dsp"]
                self.vad_gate_enabled = dsp_val.get("vad_gate_enabled", self.vad_gate_enabled)
                self.vad_threshold = dsp_val.get("vad_threshold", self.vad_threshold)
            for audio_filter in self.filters:
                lock = getattr(audio_filter, "_lock", None)
                if lock:
                    with lock:
                        audio_filter.on_config_changed(path, value)
                else:
                    audio_filter.on_config_changed(path, value)
            return
        if path == "dsp.vad_gate_enabled": self.vad_gate_enabled = value
        elif path == "dsp.vad_threshold": self.vad_threshold = value
        for audio_filter in self.filters:
            lock = getattr(audio_filter, "_lock", None)
            if lock:
                with lock:
                    audio_filter.on_config_changed(path, value)
            else:
                audio_filter.on_config_changed(path, value)

    def process(self, frame: np.ndarray, far_end_ref=None, apply_vad_gate: bool = True) -> tuple[np.ndarray, float | None]:
        result, probability, has_probability = frame, 0.0, False
        for audio_filter in self.filters:
            # Acquire per-filter lock if present to avoid concurrent mutations
            lock = getattr(audio_filter, "_lock", None)
            if lock:
                with lock:
                    result, filter_probability = audio_filter.process(result, far_end_ref)
            else:
                result, filter_probability = audio_filter.process(result, far_end_ref)
            if isinstance(audio_filter, RNNoiseFilter) and audio_filter.enabled:
                probability, has_probability = filter_probability, True
        if apply_vad_gate and self.vad_gate_enabled and has_probability and probability < self.vad_threshold:
            # Always allocate a fresh zero frame; mutating `result` would corrupt the
            # filter's shared pre-allocated output buffer for the next frame, and
            # mutating `frame` would corrupt the caller's input buffer.
            result = np.zeros_like(frame)
        return result, probability if has_probability else None

    def reset(self) -> None:
        for audio_filter in self.filters:
            lock = getattr(audio_filter, "_lock", None)
            if lock:
                with lock:
                    audio_filter.reset()
            else:
                audio_filter.reset()

    def close(self) -> None:
        for audio_filter in self.filters:
            lock = getattr(audio_filter, "_lock", None)
            if lock:
                with lock:
                    audio_filter.close()
            else:
                audio_filter.close()
