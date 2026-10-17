"""Thread-owned sequential processing of canonical audio frames."""
from __future__ import annotations

import numpy as np

from dsp.base_filter import BaseFilter
from dsp.filters import (
    AutoGainControl,
    Compressor,
    DeEsser,
    DeepFilterNet,
    HighPassFilter,
    IRConvolutionFilter,
    SmartNoiseGate,
    SoftLimiter,
    TransientRemoval,
    VST3HostFilter,
    WebRTCAECFilter,
    WebRTCAGCFilter,
    WebRTCNoiseSuppressionFilter,
    WebRTCTransientFilter,
)


class DSPPipeline:
    """Applies an ordered filter chain and evaluates the existing VAD gate."""

    def __init__(self, filters: list[BaseFilter], enabled: bool, vad_gate_enabled: bool, vad_threshold: float) -> None:
        self.filters = filters
        self.enabled = enabled
        self.vad_gate_enabled = vad_gate_enabled
        self.vad_threshold = vad_threshold

    @classmethod
    def create_standard(
        cls,
        channels: int,
        sample_rate: int,
        frame_samples: int,
        config,
        rnnoise: BaseFilter,
        deepfilter: BaseFilter | None = None,
        vst3_filter: BaseFilter | None = None,
        ir_filter: BaseFilter | None = None,
        webrtc_aec_filter: BaseFilter | None = None,
        webrtc_transient_filter: BaseFilter | None = None,
        webrtc_ns_filter: BaseFilter | None = None,
        webrtc_agc_filter: BaseFilter | None = None,
    ) -> "DSPPipeline":
        """Create the fixed post-mixer chain with logically optimized filter ordering."""
        def settings(name: str):
            return config.get("dsp", name) if config else {}

        if ir_filter is None:
            ir_settings = settings("ir_convolution") if config else {}
            ir_filter = IRConvolutionFilter(frame_samples, channels, sample_rate, ir_settings)

        if vst3_filter is None:
            vst3_settings = settings("vst3") if config else {}
            vst3_filter = VST3HostFilter(frame_samples, channels, sample_rate, vst3_settings)

        if deepfilter is None:
            df_cfg = settings("deepfilter") if config else {}
            deepfilter = DeepFilterNet(
                frame_samples,
                enabled=bool(config.get("dsp", "deepfilter_enabled")) if config else False,
                model_name=str(df_cfg.get("model_name", "DeepFilterNet3-LL")),
                atten_lim_db=float(df_cfg.get("atten_lim_db", 100.0)),
                post_filter_beta=float(df_cfg.get("post_filter_beta", 0.0)),
            )

        if webrtc_aec_filter is None:
            webrtc_aec_filter = WebRTCAECFilter(frame_samples, channels, sample_rate, settings("webrtc_aec"))

        if webrtc_transient_filter is None:
            webrtc_transient_filter = WebRTCTransientFilter(
                frame_samples, channels, sample_rate, settings("webrtc_transient")
            )

        if webrtc_ns_filter is None:
            webrtc_ns_filter = WebRTCNoiseSuppressionFilter(
                frame_samples, channels, sample_rate, settings("webrtc_ns")
            )

        if webrtc_agc_filter is None:
            webrtc_agc_filter = WebRTCAGCFilter(
                frame_samples, channels, sample_rate, settings("webrtc_agc")
            )

        filters: list[BaseFilter] = [
            HighPassFilter(frame_samples, channels, sample_rate, settings("highpass")),
            webrtc_aec_filter,
            TransientRemoval(frame_samples, channels, sample_rate, settings("transient_removal")),
            webrtc_transient_filter,
            SmartNoiseGate(frame_samples, channels, sample_rate, settings("noise_gate")),
            webrtc_ns_filter,
            deepfilter,
            rnnoise,
            ir_filter,
            vst3_filter,
            DeEsser(frame_samples, channels, sample_rate, settings("deesser")),
            AutoGainControl(frame_samples, channels, sample_rate, settings("agc")),
            webrtc_agc_filter,
            Compressor(frame_samples, channels, sample_rate, settings("compressor")),
            SoftLimiter(frame_samples, channels, sample_rate, settings("limiter")),
        ]
        # Enabled filters asynchronously compile/load in background threads without blocking startup.
        pipeline = cls(filters, True, config.get("dsp", "vad_gate_enabled"), config.get("dsp", "vad_threshold"))
        pipeline.prepare()
        return pipeline

    def prepare(self) -> None:
        """Prepare filters that are enabled or explicitly marked for is_prewarm."""
        for audio_filter in self.filters:
            should_prepare = getattr(audio_filter, "enabled", False) or getattr(audio_filter, "is_prewarm", False)
            if should_prepare and hasattr(audio_filter, "request_prepare"):
                audio_filter.request_prepare()

    def warm_up(self, wait: bool = False) -> None:
        """Trigger preparation across pipeline filters."""
        for audio_filter in self.filters:
            if hasattr(audio_filter, "warm_up"):
                audio_filter.warm_up()
            elif hasattr(audio_filter, "request_prepare"):
                audio_filter.request_prepare()
                if wait and hasattr(audio_filter, "wait_until_ready"):
                    audio_filter.wait_until_ready()

    def configure(self, path: str, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value:
                dsp_val = value["dsp"]
                self.vad_gate_enabled = dsp_val.get("vad_gate_enabled", self.vad_gate_enabled)
                self.vad_threshold = dsp_val.get("vad_threshold", self.vad_threshold)
        elif path == "dsp.vad_gate_enabled":
            self.vad_gate_enabled = value
        elif path == "dsp.vad_threshold":
            self.vad_threshold = value
        for audio_filter in self.filters:
            audio_filter.configure(path, value)

    def process(self, frame: np.ndarray, far_end_ref=None, apply_vad_gate: bool = True) -> tuple[np.ndarray, float | None]:
        result = frame
        vad_sum, vad_count = 0.0, 0
        for audio_filter in self.filters:
            result, filter_probability = audio_filter.process(result, far_end_ref)
            if (
                getattr(audio_filter, "reports_vad", False)
                and getattr(audio_filter, "is_active", audio_filter.enabled)
                and filter_probability is not None
            ):
                vad_sum += filter_probability
                vad_count += 1
        probability = (vad_sum / vad_count) if vad_count > 0 else None
        if apply_vad_gate and self.vad_gate_enabled and probability is not None and probability < self.vad_threshold:
            # Zero the existing buffer in-place rather than allocating a new
            # array, as the frame is a pre-allocated buffer owned by engine.py.
            # This satisfies the zero-allocation steady-state rule (§7.4).
            result.fill(0.0)
        return result, probability

    def reset(self) -> None:
        for audio_filter in self.filters:
            audio_filter.reset()

    def release(self) -> None:
        for audio_filter in self.filters:
            audio_filter.release()
