"""Thread-owned sequential processing of canonical audio frames."""
from __future__ import annotations

from typing import Any
import numpy as np

from dsp.base_filter import BaseFilter
from dsp.filters import (
    AutoGainControl,
    Compressor,
    DeEsser,
    DeepFilterNet,
    HighPassFilter,
    IRConvolutionFilter,
    RNNoiseFilter,
    SmartNoiseGate,
    SoftLimiter,
    TransientRemoval,
    VST3HostFilter,
    WebRTCAECFilter,
    WebRTCAGCFilter,
    WebRTCNoiseSuppressionFilter,
    WebRTCTransientFilter,
)
from dsp.registry import CANONICAL_ORDER


class DSPPipeline:
    """Applies an ordered filter chain and evaluates the existing VAD gate.

    Maintains pre-allocated filter nodes in ``_filters_by_id`` and executes active filters
    in the strict real-time order defined by ``dsp_prefix.chain`` via lock-free atomic
    tuple swapping (Copy-on-Write).
    """

    def __init__(
        self,
        filters: list[BaseFilter] | dict[str, BaseFilter],
        enabled: bool = True,
        vad_gate_enabled: bool = False,
        vad_threshold: float = 0.3,
        dsp_prefix: str = "dsp",
        active_chain_ids: list[str] | None = None,
    ) -> None:
        self._dsp_prefix = dsp_prefix
        self.enabled = enabled
        self.vad_gate_enabled = vad_gate_enabled
        self.vad_threshold = vad_threshold

        if isinstance(filters, dict):
            self._filters_by_id: dict[str, BaseFilter] = dict(filters)
        else:
            self._filters_by_id = {}
            for i, f in enumerate(filters):
                fid = getattr(f, "filter_id", None) or f"{f.__class__.__name__.lower()}_{i}"
                self._filters_by_id[fid] = f

        if active_chain_ids is not None:
            self._active_chain: tuple[BaseFilter, ...] = tuple(
                self._filters_by_id[fid] for fid in active_chain_ids if fid in self._filters_by_id
            )
        elif isinstance(filters, dict):
            self._active_chain = tuple(filters.values())
        else:
            self._active_chain = tuple(filters)

    @property
    def dsp_prefix(self) -> str:
        return self._dsp_prefix

    @property
    def filters(self) -> list[BaseFilter]:
        """All pre-instantiated filters registered on this pipeline."""
        return list(self._filters_by_id.values())

    @filters.setter
    def filters(self, new_filters: list[BaseFilter]) -> None:
        self._filters_by_id = {}
        for i, f in enumerate(new_filters):
            fid = getattr(f, "filter_id", None) or f"{f.__class__.__name__.lower()}_{i}"
            self._filters_by_id[fid] = f
        self._active_chain = tuple(new_filters)

    @property
    def active_chain(self) -> tuple[BaseFilter, ...]:
        """Active execution chain tuple traversed by the real-time audio thread."""
        return self._active_chain

    @property
    def filters_by_id(self) -> dict[str, BaseFilter]:
        return self._filters_by_id

    def set_chain(self, chain_ids: list[str]) -> None:
        """Atomically swap the active execution tuple to match the given filter IDs."""
        new_chain = tuple(self._filters_by_id[fid] for fid in chain_ids if fid in self._filters_by_id)
        self._active_chain = new_chain

    @classmethod
    def create_standard(
        cls,
        channels: int,
        sample_rate: int,
        frame_samples: int,
        config,
        rnnoise: BaseFilter | None = None,
        deepfilter: BaseFilter | None = None,
        vst3_filter: BaseFilter | None = None,
        ir_filter: BaseFilter | None = None,
        webrtc_aec_filter: BaseFilter | None = None,
        webrtc_transient_filter: BaseFilter | None = None,
        webrtc_ns_filter: BaseFilter | None = None,
        webrtc_agc_filter: BaseFilter | None = None,
        dsp_prefix: str = "dsp",
    ) -> "DSPPipeline":
        """Create the pre-instantiated filter registry and initial active execution chain."""
        def settings(name: str):
            return config.get(dsp_prefix, name) if config else {}

        if rnnoise is None:
            rnnoise_enabled = bool(config.get(dsp_prefix, "rnnoise_enabled")) if config else False
            rnnoise = RNNoiseFilter(frame_samples, rnnoise_enabled)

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
                enabled=bool(config.get(dsp_prefix, "deepfilter_enabled")) if config else False,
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

        # Pre-instantiate all 15 filters in canonical rank order
        filters_by_id: dict[str, BaseFilter] = {
            "highpass": HighPassFilter(frame_samples, channels, sample_rate, settings("highpass")),
            "webrtc_aec": webrtc_aec_filter,
            "transient_removal": TransientRemoval(frame_samples, channels, sample_rate, settings("transient_removal")),
            "webrtc_transient": webrtc_transient_filter,
            "noise_gate": SmartNoiseGate(frame_samples, channels, sample_rate, settings("noise_gate")),
            "webrtc_ns": webrtc_ns_filter,
            "deepfilter": deepfilter,
            "rnnoise": rnnoise,
            "ir_convolution": ir_filter,
            "vst3": vst3_filter,
            "deesser": DeEsser(frame_samples, channels, sample_rate, settings("deesser")),
            "agc": AutoGainControl(frame_samples, channels, sample_rate, settings("agc")),
            "webrtc_agc": webrtc_agc_filter,
            "compressor": Compressor(frame_samples, channels, sample_rate, settings("compressor")),
            "limiter": SoftLimiter(frame_samples, channels, sample_rate, settings("limiter")),
        }

        initial_chain = config.get(dsp_prefix, "chain") if config else None
        if not initial_chain or not isinstance(initial_chain, list):
            initial_chain = list(CANONICAL_ORDER)

        vad_gate_enabled = bool(config.get(dsp_prefix, "vad_gate_enabled")) if config else False
        vad_threshold = float(config.get(dsp_prefix, "vad_threshold", default=0.3)) if config else 0.3

        pipeline = cls(
            filters_by_id,
            enabled=True,
            vad_gate_enabled=vad_gate_enabled,
            vad_threshold=vad_threshold,
            dsp_prefix=dsp_prefix,
            active_chain_ids=initial_chain,
        )
        pipeline.prepare()
        return pipeline

    def prepare(self) -> None:
        """Prepare filters that are enabled or explicitly marked for is_prewarm."""
        for audio_filter in self._filters_by_id.values():
            should_prepare = getattr(audio_filter, "enabled", False) or getattr(audio_filter, "is_prewarm", False)
            if should_prepare and hasattr(audio_filter, "request_prepare"):
                audio_filter.request_prepare()

    def warm_up(self, wait: bool = False) -> None:
        """Trigger preparation across pipeline filters."""
        for audio_filter in self._filters_by_id.values():
            if hasattr(audio_filter, "warm_up"):
                audio_filter.warm_up()
            elif hasattr(audio_filter, "request_prepare"):
                audio_filter.request_prepare()
                if wait and hasattr(audio_filter, "wait_until_ready"):
                    audio_filter.wait_until_ready()

    def configure(self, path: str, value: Any) -> None:
        chain_key = f"{self._dsp_prefix}.chain"
        vad_gate_key = f"{self._dsp_prefix}.vad_gate_enabled"
        vad_threshold_key = f"{self._dsp_prefix}.vad_threshold"

        if path.startswith("buses.") and not path.startswith(f"{self._dsp_prefix}."):
            return

        if path == "":
            if isinstance(value, dict):
                dsp_val = value
                for part in self._dsp_prefix.split("."):
                    if isinstance(dsp_val, dict) and part in dsp_val:
                        dsp_val = dsp_val[part]
                    else:
                        dsp_val = None
                        break
                if dsp_val is None and self._dsp_prefix in value:
                    dsp_val = value[self._dsp_prefix]
                if dsp_val is None and "dsp" in value:
                    dsp_val = value["dsp"]
                if isinstance(dsp_val, dict):
                    self.vad_gate_enabled = dsp_val.get("vad_gate_enabled", self.vad_gate_enabled)
                    self.vad_threshold = dsp_val.get("vad_threshold", self.vad_threshold)
                    if "chain" in dsp_val and isinstance(dsp_val["chain"], list):
                        self.set_chain(dsp_val["chain"])
        elif path in (chain_key, "dsp.chain"):
            if isinstance(value, list):
                self.set_chain(value)
        elif path in (vad_gate_key, "dsp.vad_gate_enabled"):
            self.vad_gate_enabled = value
        elif path in (vad_threshold_key, "dsp.vad_threshold"):
            self.vad_threshold = value

        # Path translation for child filters
        filter_path = path
        filter_val = value
        if path == "":
            dsp_dict = value
            for part in self._dsp_prefix.split("."):
                if isinstance(dsp_dict, dict) and part in dsp_dict:
                    dsp_dict = dsp_dict[part]
                else:
                    dsp_dict = None
                    break
            if isinstance(dsp_dict, dict):
                filter_val = {"dsp": dsp_dict}
            elif isinstance(value, dict) and "dsp" in value:
                filter_val = {"dsp": value["dsp"]}
        elif path.startswith(f"{self._dsp_prefix}."):
            rel = path[len(self._dsp_prefix) + 1:]
            filter_path = f"dsp.{rel}"
        elif path == self._dsp_prefix:
            if isinstance(value, dict):
                filter_path = ""
                filter_val = {"dsp": value}

        for audio_filter in self._filters_by_id.values():
            audio_filter.configure(filter_path, filter_val)

    def process(self, frame: np.ndarray, far_end_ref=None, apply_vad_gate: bool = True) -> tuple[np.ndarray, float | None]:
        result = frame
        vad_sum, vad_count = 0.0, 0
        for audio_filter in self._active_chain:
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
        for audio_filter in self._filters_by_id.values():
            audio_filter.reset()

    def release(self) -> None:
        for audio_filter in self._filters_by_id.values():
            audio_filter.release()
