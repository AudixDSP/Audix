"""Thread-owned sequential processing of canonical audio frames."""
from __future__ import annotations

from typing import Any
import numpy as np

from dsp.base_filter import BaseFilter, FilterState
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
from dsp.registry import CANONICAL_ORDER, sanitize_chain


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
            ids = sanitize_chain(active_chain_ids)
            self._active_chain: tuple[BaseFilter, ...] = tuple(
                self._filters_by_id[fid] for fid in ids if fid in self._filters_by_id
            )
        elif isinstance(filters, dict):
            self._active_chain = tuple(filters.values())
        else:
            self._active_chain = tuple(filters)

        self._target_chain: tuple[BaseFilter, ...] = self._active_chain
        self._planned_chain: tuple[BaseFilter, ...] = self._active_chain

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
        self._target_chain = self._active_chain
        self._planned_chain = self._active_chain

    @property
    def active_chain(self) -> tuple[BaseFilter, ...]:
        """Active execution chain tuple traversed by the real-time audio thread."""
        return self._active_chain

    @property
    def filters_by_id(self) -> dict[str, BaseFilter]:
        return self._filters_by_id

    @property
    def target_chain(self) -> tuple[BaseFilter, ...]:
        """Target execution chain requested by the control/UI thread."""
        return self._target_chain

    @property
    def needs_far_end_reference(self) -> bool:
        """True if any filter in the target execution chain requires far-end AEC reference frames."""
        return any(
            getattr(f, "filter_key", None) == "webrtc_aec" and bool(getattr(f, "enabled", False))
            for f in self._target_chain
        )

    @property
    def loopback_reference_device(self) -> str | None:
        """Device name explicitly selected for far-end AEC loopback reference, or None for system default."""
        for f in self._target_chain:
            if getattr(f, "filter_key", None) == "webrtc_aec" and bool(getattr(f, "enabled", False)):
                dev = getattr(f, "reference_device", "")
                if dev:
                    return dev
        return None

    def commit_chain(self, chain: tuple[BaseFilter, ...]) -> None:
        """Atomically swap the active execution chain tuple on Tier-2."""
        self._active_chain = chain

    def plan_chain(self, chain_ids: list[str]) -> tuple[tuple[BaseFilter, ...], tuple[BaseFilter, ...]]:
        """Compute transitional and final execution chains for a requested chain update."""
        ids = sanitize_chain(chain_ids)
        target = tuple(self._filters_by_id[f] for f in ids if f in self._filters_by_id)
        baseline = self._planned_chain
        baseline_set, target_set = set(baseline), set(target)
        for flt in target:
            if flt not in baseline_set:
                flt.request_reset()
                if flt.enabled:
                    if flt.state == FilterState.FAILED:
                        flt.retry()
                    elif flt.state == FilterState.UNPREPARED:
                        flt.request_prepare()
            flt.unretire()
        departing = [f for f in baseline if f not in target_set]
        for f in departing:
            f.retire()
        transitional = list(target)
        for d in departing:
            d_idx = baseline.index(d)
            insert_idx = 0
            found = False
            for prev in reversed(baseline[:d_idx]):
                if prev in transitional:
                    insert_idx = transitional.index(prev) + 1
                    found = True
                    break
            if not found:
                insert_idx = 0
            transitional.insert(insert_idx, d)
        self._target_chain = target
        self._planned_chain = tuple(transitional)
        return self._planned_chain, target

    def set_chain(self, chain_ids: list[str]) -> None:
        """Immediately swap the active execution tuple to match the given filter IDs."""
        transitional, final = self.plan_chain(chain_ids)
        self.commit_chain(final)
        self._planned_chain = final
        final_set = set(final)
        for flt in transitional:
            if flt not in final_set:
                flt.unretire()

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
        dsp_prefix: str = "buses.bus_1.dsp",
    ) -> "DSPPipeline":
        """Create the pre-instantiated filter registry and initial active execution chain."""
        def settings(name: str):
            return config.get(dsp_prefix, name)

        if rnnoise is None:
            rnnoise_enabled = bool(config.get(dsp_prefix, "rnnoise_enabled", default=False)) if config else False
            rnnoise = RNNoiseFilter(frame_samples, rnnoise_enabled)

        if ir_filter is None:
            ir_settings = settings("ir_convolution")
            ir_filter = IRConvolutionFilter(frame_samples, channels, sample_rate, ir_settings)

        if vst3_filter is None:
            vst3_settings = settings("vst3")
            vst3_filter = VST3HostFilter(frame_samples, channels, sample_rate, vst3_settings)

        if deepfilter is None:
            df_cfg = settings("deepfilter")
            deepfilter = DeepFilterNet(
                frame_samples,
                enabled=bool(config.get(dsp_prefix, "deepfilter_enabled", default=False)) if config else False,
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
        if not isinstance(initial_chain, list):
            initial_chain = list(CANONICAL_ORDER)
        initial_chain = sanitize_chain(initial_chain)

        vad_gate_enabled = bool(config.get(dsp_prefix, "vad_gate_enabled", default=False)) if config else False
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
        """Prepare filters in the active chain that are enabled or explicitly marked for is_prewarm."""
        for audio_filter in self._active_chain:
            should_prepare = getattr(audio_filter, "enabled", False) or getattr(audio_filter, "is_prewarm", False)
            if should_prepare and hasattr(audio_filter, "request_prepare"):
                audio_filter.request_prepare()
        for audio_filter in self._filters_by_id.values():
            if getattr(audio_filter, "is_prewarm", False) and hasattr(audio_filter, "request_prepare"):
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

    def configure(self, path: str, value: Any, apply_chain: bool = True) -> None:
        """Configure pipeline and child filters strictly matching this pipeline's dsp_prefix."""
        if path == self._dsp_prefix and isinstance(value, dict):
            if apply_chain and "chain" in value and isinstance(value["chain"], list):
                self.set_chain(value["chain"])
            if "vad_gate_enabled" in value:
                self.vad_gate_enabled = bool(value["vad_gate_enabled"])
            if "vad_threshold" in value:
                self.vad_threshold = float(value["vad_threshold"])
            for audio_filter in self._filters_by_id.values():
                audio_filter.configure("", {"dsp": value})
        elif path.startswith(f"{self._dsp_prefix}."):
            rel = path[len(self._dsp_prefix) + 1:]
            if rel == "chain":
                if apply_chain and isinstance(value, list):
                    self.set_chain(value)
            elif rel == "vad_gate_enabled":
                self.vad_gate_enabled = bool(value)
            elif rel == "vad_threshold":
                self.vad_threshold = float(value)
            for audio_filter in self._filters_by_id.values():
                audio_filter.configure("dsp." + rel, value)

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
