"""Thread-owned sequential processing of canonical audio frames."""
from __future__ import annotations

import queue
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
    VST3Filter,
    WebRTCAECFilter,
    WebRTCAGCFilter,
    WebRTCNoiseSuppressionFilter,
    WebRTCTransientFilter,
)
from dsp.registry import (
    CANONICAL_ORDER,
    FilterSpec,
    get_filter_spec,
    is_instance_id,
    sanitize_chain,
)


class DSPPipeline:
    """Applies an ordered filter chain and evaluates the existing VAD gate.

    Maintains pre-allocated filter nodes in ``_filters_by_id`` and executes active filters
    in the strict real-time order defined by ``dsp_prefix.chain`` via lock-free atomic
    tuple swapping (Copy-on-Write).
    """

    def __init__(
        self,
        filters: dict[str, BaseFilter] | list[BaseFilter],
        active_chain_ids: list[str] | None = None,
        enabled: bool = True,
        vad_gate_enabled: bool = False,
        vad_threshold: float = 0.3,
        dsp_prefix: str = "dsp",
        config=None,
        sample_rate: int = 48000,
        frame_samples: int = 480,
        channels: int = 1,
        channel_idx: int = 0,
        vst3_manager: Any | None = None,
    ) -> None:
        if isinstance(active_chain_ids, bool):
            enabled = active_chain_ids
            active_chain_ids = None

        self._dsp_prefix = dsp_prefix
        self.enabled = enabled
        self.vad_gate_enabled = vad_gate_enabled
        self.vad_threshold = vad_threshold
        self._config = config
        self._sample_rate = sample_rate
        self._frame_samples = frame_samples
        self._channels = channels
        self._channel_idx = channel_idx
        self._vst3_manager = vst3_manager

        self._graveyard_filters: queue.SimpleQueue[BaseFilter] = queue.SimpleQueue()

        if isinstance(filters, dict):
            self._filters_by_id: dict[str, BaseFilter] = dict(filters)
        else:
            self._filters_by_id = {}
            for i, f in enumerate(filters):
                fid = f.filter_key if f.filter_key else f"{f.__class__.__name__.lower()}_{i}"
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
            fid = f.filter_key if f.filter_key else f"{f.__class__.__name__.lower()}_{i}"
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
            f.filter_key == "webrtc_aec" and f.enabled
            for f in self._target_chain
        )

    @property
    def loopback_reference_device(self) -> str | None:
        """Device name explicitly selected for far-end AEC loopback reference, or None for system default."""
        for f in self._target_chain:
            if isinstance(f, WebRTCAECFilter) and f.enabled:
                dev = f.reference_device
                if dev:
                    return str(dev)
        return None

    def commit_chain(self, chain: tuple[BaseFilter, ...]) -> None:
        """Atomically swap the active execution chain tuple on Tier-2."""
        self._active_chain = chain
        self._planned_chain = chain
        final_set = set(chain)
        for flt in self._filters_by_id.values():
            if flt not in final_set and flt.retiring:
                flt.unretire()
        if chain == self._target_chain:
            # Final chain committed on Tier-2. Enqueue unreferenced dynamic instances for control thread cleanup.
            for fid, flt in self._filters_by_id.items():
                if is_instance_id(fid) and flt not in final_set:
                    self._graveyard_filters.put_nowait(flt)

    def prune_retired_filters(self) -> None:
        """Release and remove unreferenced dynamic filter instances off the audio thread."""
        while not self._graveyard_filters.empty():
            try:
                flt = self._graveyard_filters.get_nowait()
            except queue.Empty:
                break
            try:
                flt.release()
            except Exception:
                pass
            for fid, f in list(self._filters_by_id.items()):
                if f is flt:
                    self._filters_by_id.pop(fid, None)
                    break

    def _create_instance_filter(self, instance_id: str, spec: FilterSpec, inst_cfg: dict[str, Any]) -> BaseFilter:
        if spec.filter_id == "vst3":
            return VST3Filter(
                frame_samples=self._frame_samples,
                channels=self._channels,
                sample_rate=self._sample_rate,
                settings=inst_cfg,
                filter_key=instance_id,
                channel=self._channel_idx,
                vst3_manager=self._vst3_manager,
            )
        elif spec.filter_id == "ir_convolution":
            return IRConvolutionFilter(
                frame_samples=self._frame_samples,
                channels=self._channels,
                sample_rate=self._sample_rate,
                settings=inst_cfg,
                filter_key=instance_id,
            )
        else:
            return spec.filter_cls(
                self._frame_samples,
                self._channels,
                self._sample_rate,
                settings=inst_cfg,
                filter_key=instance_id,
            )

    def plan_chain(self, chain_ids: list[str]) -> tuple[tuple[BaseFilter, ...], tuple[BaseFilter, ...]]:
        """Compute transitional and final execution chains for a requested chain update."""
        self.prune_retired_filters()
        ids = sanitize_chain(chain_ids)

        for fid in ids:
            if fid not in self._filters_by_id:
                spec = get_filter_spec(fid)
                if spec is not None and spec.is_multi_instance:
                    inst_cfg: dict[str, Any] = {}
                    if self._config is not None:
                        instances_dict = self._config.get(self._dsp_prefix, "instances")
                        if isinstance(instances_dict, dict):
                            inst_cfg = instances_dict.get(fid, {})
                    flt = self._create_instance_filter(fid, spec, inst_cfg)
                    self._filters_by_id[fid] = flt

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

    @classmethod
    def create_standard(
        cls,
        channels: int,
        sample_rate: int,
        frame_samples: int,
        config,
        rnnoise: BaseFilter | None = None,
        deepfilter: BaseFilter | None = None,
        webrtc_aec_filter: BaseFilter | None = None,
        webrtc_transient_filter: BaseFilter | None = None,
        webrtc_ns_filter: BaseFilter | None = None,
        webrtc_agc_filter: BaseFilter | None = None,
        dsp_prefix: str = "buses.bus_1.dsp",
        channel_idx: int = 0,
        vst3_manager: Any | None = None,
    ) -> "DSPPipeline":
        """Create the pre-instantiated static filter registry and initial active execution chain."""
        def settings(name: str):
            return config.get(dsp_prefix, name)

        if rnnoise is None:
            rnnoise = RNNoiseFilter(frame_samples, settings("rnnoise"))

        if deepfilter is None:
            deepfilter = DeepFilterNet(frame_samples, settings("deepfilter"))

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

        # Pre-instantiate all 13 static filters in canonical rank order
        filters_by_id: dict[str, BaseFilter] = {
            "highpass": HighPassFilter(frame_samples, channels, sample_rate, settings("highpass")),
            "webrtc_aec": webrtc_aec_filter,
            "transient_removal": TransientRemoval(frame_samples, channels, sample_rate, settings("transient_removal")),
            "webrtc_transient": webrtc_transient_filter,
            "noise_gate": SmartNoiseGate(frame_samples, channels, sample_rate, settings("noise_gate")),
            "webrtc_ns": webrtc_ns_filter,
            "deepfilter": deepfilter,
            "rnnoise": rnnoise,
            "deesser": DeEsser(frame_samples, channels, sample_rate, settings("deesser")),
            "agc": AutoGainControl(frame_samples, channels, sample_rate, settings("agc")),
            "webrtc_agc": webrtc_agc_filter,
            "compressor": Compressor(frame_samples, channels, sample_rate, settings("compressor")),
            "limiter": SoftLimiter(frame_samples, channels, sample_rate, settings("limiter")),
        }

        raw_chain = config.get(dsp_prefix, "chain")
        if not isinstance(raw_chain, list):
            initial_chain = list(CANONICAL_ORDER)
        else:
            initial_chain = sanitize_chain(raw_chain)

        instances = config.get(dsp_prefix, "instances") or {}
        for fid in initial_chain:
            if is_instance_id(fid):
                spec = get_filter_spec(fid)
                if spec is not None and spec.is_multi_instance:
                    inst_cfg = instances.get(fid, {}) if isinstance(instances, dict) else {}
                    if spec.filter_id == "vst3":
                        filters_by_id[fid] = VST3Filter(
                            frame_samples, channels, sample_rate, settings=inst_cfg, filter_key=fid, channel=channel_idx, vst3_manager=vst3_manager
                        )
                    elif spec.filter_id == "ir_convolution":
                        filters_by_id[fid] = IRConvolutionFilter(
                            frame_samples, channels, sample_rate, settings=inst_cfg, filter_key=fid
                        )

        vad_gate_enabled = bool(config.get(dsp_prefix, "vad_gate_enabled"))
        vad_threshold = float(config.get(dsp_prefix, "vad_threshold"))

        pipeline = cls(
            filters_by_id,
            active_chain_ids=initial_chain,
            enabled=True,
            vad_gate_enabled=vad_gate_enabled,
            vad_threshold=vad_threshold,
            dsp_prefix=dsp_prefix,
            config=config,
            sample_rate=sample_rate,
            frame_samples=frame_samples,
            channels=channels,
            channel_idx=channel_idx,
            vst3_manager=vst3_manager,
        )
        pipeline.prepare()
        return pipeline

    def prepare(self) -> None:
        """Prepare filters in the active chain that are enabled or explicitly marked for is_prewarm."""
        for audio_filter in self._active_chain:
            if (audio_filter.enabled or audio_filter.is_prewarm) and audio_filter.state == FilterState.UNPREPARED:
                audio_filter.request_prepare()
        for audio_filter in self._filters_by_id.values():
            if audio_filter.is_prewarm and audio_filter.state == FilterState.UNPREPARED:
                audio_filter.request_prepare()

    def warm_up(self, wait: bool = False) -> None:
        """Trigger preparation across pipeline filters."""
        for audio_filter in self._filters_by_id.values():
            audio_filter.warm_up()
            if wait:
                audio_filter.wait_until_ready()

    def apply_dsp_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Apply a complete DSP configuration dictionary snapshot."""
        if not isinstance(snapshot, dict):
            return
        if "vad_gate_enabled" in snapshot:
            self.vad_gate_enabled = bool(snapshot["vad_gate_enabled"])
        if "vad_threshold" in snapshot:
            self.vad_threshold = float(snapshot["vad_threshold"])
        for fid, flt in list(self._filters_by_id.items()):
            key = flt.filter_key or fid
            if key in snapshot and isinstance(snapshot[key], dict):
                flt.apply_settings(snapshot[key])
        if "instances" in snapshot and isinstance(snapshot["instances"], dict):
            for inst_id, inst_cfg in snapshot["instances"].items():
                flt = self._filters_by_id.get(inst_id)
                if flt is not None and isinstance(inst_cfg, dict):
                    flt.apply_settings(inst_cfg)

    def apply_dsp_path(self, rel_path: str, value: Any) -> None:
        """Apply a configuration change for a path relative to the DSP prefix."""
        if rel_path == "vad_gate_enabled":
            self.vad_gate_enabled = bool(value)
            return
        if rel_path == "vad_threshold":
            self.vad_threshold = float(value)
            return

        if rel_path.startswith("instances."):
            sub = rel_path[len("instances."):]
            target_key, _, param_name = sub.partition(".")
            param_name = param_name if param_name else None
        elif "." in rel_path:
            target_key, _, param_name = rel_path.partition(".")
            param_name = param_name if param_name else None
        else:
            target_key, param_name = rel_path, None

        flt = self._filters_by_id.get(target_key)
        if flt is None:
            for f in self._filters_by_id.values():
                if f.filter_key == target_key:
                    flt = f
                    break

        if flt is not None:
            if param_name is None and isinstance(value, dict):
                flt.apply_settings(value)
            elif param_name is not None:
                flt.apply_setting(param_name, value)

    def configure(self, path: str, value: Any) -> None:
        """Configure pipeline and child filters strictly matching this pipeline's dsp_prefix."""
        if path == self._dsp_prefix and isinstance(value, dict):
            self.apply_dsp_snapshot(value)
        elif path.startswith(f"{self._dsp_prefix}."):
            rel = path[len(self._dsp_prefix) + 1:]
            self.apply_dsp_path(rel, value)
        elif path == "" and isinstance(value, dict) and "dsp" in value:
            self.apply_dsp_snapshot(value["dsp"])

    def process(
        self,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
        apply_vad_gate: bool = True,
    ) -> tuple[np.ndarray, float | None]:
        result = frame
        vad_sum, vad_count = 0.0, 0
        for audio_filter in self._active_chain:
            result, filter_probability = audio_filter.process(result, far_end_ref)
            if (
                audio_filter.reports_vad
                and audio_filter.is_active
                and filter_probability is not None
            ):
                vad_sum += filter_probability
                vad_count += 1
        probability = (vad_sum / vad_count) if vad_count > 0 else None
        if apply_vad_gate and self.vad_gate_enabled and probability is not None and probability < self.vad_threshold:
            # Zero the existing buffer in-place rather than allocating a new
            # array, satisfying zero-allocation steady-state rule (§7.4).
            result.fill(0.0)
        return result, probability

    def reset(self) -> None:
        for audio_filter in self._filters_by_id.values():
            audio_filter.reset()

    def release(self) -> None:
        for audio_filter in list(self._filters_by_id.values()):
            audio_filter.release()
        self._filters_by_id.clear()
        self.prune_retired_filters()
