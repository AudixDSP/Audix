"""Thread-owned sequential processing of canonical audio frames."""

from __future__ import annotations

import queue
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from dsp.base_filter import BaseFilter, FilterState
from dsp.filters.webrtc_apm import WebRTCAPMFilter, WebRTCAPMSession
from dsp.registry import (
    CANONICAL_ORDER,
    FILTER_REGISTRY,
    FilterSpec,
    get_filter_spec,
    is_instance_id,
    sanitize_chain,
)
from utils.logger import get_logger

_logger = get_logger("dsp.pipeline")


class DSPPipeline:
    """Applies an ordered filter chain and evaluates the existing VAD gate.

    Maintains pre-allocated filter nodes in ``_filters_by_id`` and executes active filters
    in the strict real-time order defined by ``dsp_prefix.chain`` via lock-free atomic
    tuple swapping (Copy-on-Write).
    """

    def __init__(
        self,
        filters: Mapping[str, BaseFilter] | Sequence[BaseFilter] | None = None,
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
        filter_overrides: dict[str, BaseFilter] | None = None,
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
        self._webrtc_session: WebRTCAPMSession | None = None

        if filters is None:
            self._filters_by_id: dict[str, BaseFilter] = {}
            overrides = filter_overrides or {}
            for fid in CANONICAL_ORDER:
                if fid in overrides and overrides[fid] is not None:
                    self._filters_by_id[fid] = overrides[fid]
                else:
                    spec = FILTER_REGISTRY.get(fid)
                    if spec is not None:
                        settings = config.get(dsp_prefix, fid) if config is not None else {}
                        self._filters_by_id[fid] = spec.create(
                            frame_samples=frame_samples,
                            channels=channels,
                            sample_rate=sample_rate,
                            settings=settings,
                            channel_idx=channel_idx,
                            vst3_manager=vst3_manager,
                        )

            if active_chain_ids is not None:
                ids = sanitize_chain(active_chain_ids)
            elif config is not None:
                raw_chain = config.get(dsp_prefix, "chain")
                if isinstance(raw_chain, list):
                    ids = sanitize_chain(raw_chain)
                else:
                    ids = list(CANONICAL_ORDER)
            else:
                ids = list(CANONICAL_ORDER)

            instances = dict(config.get(dsp_prefix, "instances")) if config is not None else {}
            for fid in ids:
                if is_instance_id(fid) and fid not in self._filters_by_id:
                    spec = get_filter_spec(fid)
                    if spec is not None and spec.is_multi_instance:
                        inst_cfg = instances.get(fid, {}) if isinstance(instances, dict) else {}
                        self._filters_by_id[fid] = self._create_instance_filter(fid, spec, inst_cfg)

            self._active_chain: tuple[BaseFilter, ...] = tuple(self._filters_by_id[fid] for fid in ids if fid in self._filters_by_id)
        elif isinstance(filters, Mapping):
            self._filters_by_id = dict(filters)
            if active_chain_ids is not None:
                ids = sanitize_chain(active_chain_ids)
                self._active_chain = tuple(self._filters_by_id[fid] for fid in ids if fid in self._filters_by_id)
            else:
                self._active_chain = tuple(self._filters_by_id.values())
        else:
            self._filters_by_id = {}
            for i, f in enumerate(filters):
                fid = f.filter_key if f.filter_key else f"{f.__class__.__name__.lower()}_{i}"
                self._filters_by_id[fid] = f
            if active_chain_ids is not None:
                ids = sanitize_chain(active_chain_ids)
                self._active_chain = tuple(self._filters_by_id[fid] for fid in ids if fid in self._filters_by_id)
            else:
                self._active_chain = tuple(filters)

        self._target_chain: tuple[BaseFilter, ...] = self._active_chain
        self._planned_chain: tuple[BaseFilter, ...] = self._active_chain
        self._pending_unretire: tuple[BaseFilter, ...] = ()
        self._pending_graveyard: tuple[BaseFilter, ...] = ()
        self._pending_transition: tuple[tuple[BaseFilter, ...], tuple[BaseFilter, ...], tuple[BaseFilter, ...]] | None = None
        self._zero_1d = np.zeros((frame_samples,), dtype=np.float32)
        self._zero_2d = np.zeros((frame_samples, channels), dtype=np.float32)

        self._attach_webrtc_session()

    def _attach_webrtc_session(self) -> None:
        """Attach a shared WebRTCAPMSession when 2+ WebRTCAPMFilter nodes belong to this pipeline."""
        webrtc_members = [f for f in self._filters_by_id.values() if isinstance(f, WebRTCAPMFilter)]
        if len(webrtc_members) < 2:
            self._webrtc_session = None
            return
        session = WebRTCAPMSession(
            frame_samples=self._frame_samples,
            channels=self._channels,
            sample_rate=self._sample_rate,
        )
        for member in webrtc_members:
            session.attach(member)
        self._webrtc_session = session
        if session.enabled:
            session.request_prepare()

    @property
    def webrtc_session(self) -> WebRTCAPMSession | None:
        """Shared WebRTC APM session for this pipeline channel, if multiple WebRTC filters exist."""
        return self._webrtc_session

    @property
    def dsp_prefix(self) -> str:
        return self._dsp_prefix

    @property
    def filters(self) -> list[BaseFilter]:
        """All pre-instantiated filters registered on this pipeline."""
        return list(self._filters_by_id.values())

    @filters.setter
    def filters(self, new_filters: list[BaseFilter]) -> None:
        if self._webrtc_session is not None:
            self._webrtc_session.release()
            self._webrtc_session = None
        self._filters_by_id = {}
        for i, f in enumerate(new_filters):
            fid = f.filter_key if f.filter_key else f"{f.__class__.__name__.lower()}_{i}"
            self._filters_by_id[fid] = f
        self._active_chain = tuple(new_filters)
        self._target_chain = self._active_chain
        self._planned_chain = self._active_chain
        self._attach_webrtc_session()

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
        """True if any enabled filter in the target chain consumes far-end reference frames."""
        return any((getattr(f, "consumes_far_end_ref", False) or f.filter_key == "webrtc_aec") and f.enabled for f in self._target_chain)

    @property
    def loopback_reference_device(self) -> str | None:
        """Device name explicitly selected for far-end AEC loopback reference, or None for system default."""
        for f in self._target_chain:
            if (getattr(f, "consumes_far_end_ref", False) or f.filter_key == "webrtc_aec") and f.enabled:
                dev = f.reference_device
                if dev:
                    return str(dev)
        return None

    def commit_chain(self, chain: tuple[BaseFilter, ...]) -> None:
        """Atomically swap the active execution chain tuple on Tier-2 (lock-free, zero-alloc)."""
        self._active_chain = chain
        self._planned_chain = chain
        transition = self._pending_transition
        if transition is not None and chain == transition[0]:
            _, pending_unretire, pending_graveyard = transition
            for flt in pending_unretire:
                if flt.retiring:
                    flt.unretire()
            for flt in pending_graveyard:
                self._graveyard_filters.put_nowait(flt)
            self._pending_transition = None
            self._pending_unretire = ()
            self._pending_graveyard = ()

    def prune_retired_filters(self) -> None:
        """Release and remove unreferenced dynamic filter instances off the audio thread."""
        while not self._graveyard_filters.empty():
            try:
                flt = self._graveyard_filters.get_nowait()
            except queue.Empty:
                break
            try:
                flt.release()
            except Exception as exc:
                _logger.warning("Failed to release retired filter %r: %s", flt, exc)
            for fid, f in list(self._filters_by_id.items()):
                if f is flt:
                    self._filters_by_id.pop(fid, None)
                    break

    _retire_chain = prune_retired_filters

    def _create_instance_filter(self, instance_id: str, spec: FilterSpec, inst_cfg: dict[str, Any]) -> BaseFilter:
        return spec.create(
            frame_samples=self._frame_samples,
            channels=self._channels,
            sample_rate=self._sample_rate,
            settings=inst_cfg,
            filter_key=instance_id,
            channel_idx=self._channel_idx,
            vst3_manager=self._vst3_manager,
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
                    if flt.state in (FilterState.FAILED, FilterState.ERROR):
                        flt.retry()
                    elif flt.state == FilterState.UNPREPARED:
                        flt.request_prepare()
            flt.unretire()
        departing = [f for f in baseline if f not in target_set]
        for f in departing:
            f.retire()
        prev_transition = self._pending_transition
        prev_unretire = prev_transition[1] if prev_transition is not None else ()
        prev_graveyard = prev_transition[2] if prev_transition is not None else ()
        acc_unretire: list[BaseFilter] = []
        for flt in (*prev_unretire, *departing):
            if flt not in target_set and flt not in acc_unretire:
                acc_unretire.append(flt)
        acc_graveyard: list[BaseFilter] = []
        for flt in (
            *prev_graveyard,
            *(flt for fid, flt in self._filters_by_id.items() if is_instance_id(fid) and flt not in target_set),
        ):
            if flt not in target_set and flt not in acc_graveyard:
                acc_graveyard.append(flt)
        pending_unretire = tuple(acc_unretire)
        pending_graveyard = tuple(acc_graveyard)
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
        self._pending_unretire = pending_unretire
        self._pending_graveyard = pending_graveyard
        self._target_chain = target
        self._planned_chain = tuple(transitional)
        self._pending_transition = (target, pending_unretire, pending_graveyard)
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
        webrtc_ns_filter: BaseFilter | None = None,
        webrtc_agc_filter: BaseFilter | None = None,
        dsp_prefix: str = "buses.bus_1.dsp",
        channel_idx: int = 0,
        vst3_manager: Any | None = None,
    ) -> "DSPPipeline":
        """Create the pre-instantiated static filter registry and initial active execution chain."""
        overrides: dict[str, BaseFilter] = {}
        if rnnoise is not None:
            overrides["rnnoise"] = rnnoise
        if deepfilter is not None:
            overrides["deepfilter"] = deepfilter
        if webrtc_aec_filter is not None:
            overrides["webrtc_aec"] = webrtc_aec_filter
        if webrtc_ns_filter is not None:
            overrides["webrtc_ns"] = webrtc_ns_filter
        if webrtc_agc_filter is not None:
            overrides["webrtc_agc"] = webrtc_agc_filter

        vad_gate_enabled = bool(config.get(dsp_prefix, "vad_gate_enabled")) if config is not None else False
        vad_threshold = float(config.get(dsp_prefix, "vad_threshold")) if config is not None else 0.3

        pipeline = cls(
            filters=None,
            active_chain_ids=None,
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
            filter_overrides=overrides,
        )
        pipeline.prepare()
        return pipeline

    def prepare(self) -> None:
        """Prepare filters in the active chain that are enabled or explicitly marked for is_prewarm."""
        if self._webrtc_session is not None and self._webrtc_session.enabled and self._webrtc_session.state == FilterState.UNPREPARED:
            self._webrtc_session.request_prepare()
        for audio_filter in self._active_chain:
            if (audio_filter.enabled or audio_filter.is_prewarm) and audio_filter.state == FilterState.UNPREPARED:
                audio_filter.request_prepare()
        for audio_filter in self._filters_by_id.values():
            if audio_filter.is_prewarm and audio_filter.state == FilterState.UNPREPARED:
                audio_filter.request_prepare()

    def warm_up(self, wait: bool = False) -> None:
        """Trigger preparation across pipeline filters."""
        if self._webrtc_session is not None and self._webrtc_session.enabled:
            try:
                self._webrtc_session.warm_up()
                if wait:
                    self._webrtc_session.wait_until_ready()
            except Exception as exc:
                _logger.warning("Failed to warm up shared WebRTC APM session: %s", exc)
        for audio_filter in self._filters_by_id.values():
            if isinstance(audio_filter, WebRTCAPMFilter) and audio_filter.apm_session is self._webrtc_session and self._webrtc_session is not None:
                continue
            try:
                audio_filter.warm_up()
                if wait:
                    audio_filter.wait_until_ready()
            except Exception as exc:
                _logger.warning("Failed to warm up filter %s: %s", audio_filter.filter_id, exc)

    def get_filter(self, filter_id: str) -> BaseFilter | None:
        """Retrieve a registered filter instance by ID or filter key."""
        flt = self._filters_by_id.get(filter_id)
        if flt is not None:
            return flt
        for f in self._filters_by_id.values():
            if f.filter_key == filter_id:
                return f
        return None

    def apply_vad_gate_config(self, settings: dict[str, Any]) -> None:
        """Apply VAD gate configuration dictionary without real-time allocations."""
        if not isinstance(settings, dict):
            return
        if "vad_gate_enabled" in settings:
            self.vad_gate_enabled = bool(settings["vad_gate_enabled"])
        elif "enabled" in settings:
            self.vad_gate_enabled = bool(settings["enabled"])
        if "vad_threshold" in settings:
            self.vad_threshold = float(settings["vad_threshold"])
        elif "threshold" in settings:
            self.vad_threshold = float(settings["threshold"])

    def apply_dsp_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Apply a complete DSP configuration dictionary snapshot."""
        if not isinstance(snapshot, dict):
            return
        self.apply_vad_gate_config(snapshot)
        for fid, flt in list(self._filters_by_id.items()):
            key = flt.filter_key or fid
            if key in snapshot and isinstance(snapshot[key], dict):
                flt.apply_settings(snapshot[key])
        if "instances" in snapshot and isinstance(snapshot["instances"], dict):
            for inst_id, inst_cfg in snapshot["instances"].items():
                inst_flt: BaseFilter | None = self._filters_by_id.get(inst_id)
                if inst_flt is not None and isinstance(inst_cfg, dict):
                    inst_flt.apply_settings(inst_cfg)

    def apply_dsp_path(self, rel_path: str, value: Any) -> None:
        """Apply a configuration change for a path relative to the DSP prefix."""
        if rel_path == "vad_gate_enabled":
            self.vad_gate_enabled = bool(value)
            return
        if rel_path == "vad_threshold":
            self.vad_threshold = float(value)
            return

        param_name: str | None
        if rel_path.startswith("instances."):
            sub = rel_path[len("instances.") :]
            target_key, _, p_name = sub.partition(".")
            param_name = p_name if p_name else None
        elif "." in rel_path:
            target_key, _, p_name = rel_path.partition(".")
            param_name = p_name if p_name else None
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
            rel = path[len(self._dsp_prefix) + 1 :]
            self.apply_dsp_path(rel, value)
        elif path == "" and isinstance(value, dict) and "dsp" in value:
            self.apply_dsp_snapshot(value["dsp"])

    def process(
        self,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
        apply_vad_gate: bool = True,
    ) -> tuple[np.ndarray, float | None]:
        if not self.enabled:
            return frame, None
        result = frame
        vad_sum, vad_count = 0.0, 0
        webrtc_session = self._webrtc_session
        if webrtc_session is not None:
            webrtc_session.begin_frame()
        try:
            for audio_filter in self._active_chain:
                result, filter_probability = audio_filter.process(result, far_end_ref)
                if audio_filter.reports_vad and audio_filter.is_active and filter_probability is not None:
                    vad_sum += filter_probability
                    vad_count += 1
        finally:
            if webrtc_session is not None:
                webrtc_session.end_frame()
        probability = (vad_sum / vad_count) if vad_count > 0 else None
        if apply_vad_gate and self.vad_gate_enabled and probability is not None and probability < self.vad_threshold:
            if result.shape == self._zero_1d.shape:
                self._zero_1d.fill(0.0)
                return self._zero_1d, probability
            if result.shape == self._zero_2d.shape:
                self._zero_2d.fill(0.0)
                return self._zero_2d, probability
            if result is not frame:
                result.fill(0.0)
                return result, probability
            return np.zeros_like(result), probability
        return result, probability

    def reset(self) -> None:
        for audio_filter in self._filters_by_id.values():
            audio_filter.reset()

    def release(self) -> None:
        for audio_filter in list(self._filters_by_id.values()):
            audio_filter.release()
        if self._webrtc_session is not None:
            self._webrtc_session.release()
            self._webrtc_session = None
        self._filters_by_id.clear()
        self.prune_retired_filters()
