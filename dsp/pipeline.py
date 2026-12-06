"""Thread-owned sequential processing of canonical audio frames."""

from __future__ import annotations

import queue
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from dsp.base_filter import BaseFilter
from dsp.filters.webrtc import WebRTCAPMFilter, WebRTCAPMSession
from dsp.prepare_executor import PrepareExecutor
from dsp.registry import (
    CANONICAL_ORDER,
    FILTER_REGISTRY,
    FilterSpec,
    get_filter_spec,
    is_instance_id,
    sanitize_chain,
)
from dsp.types import FilterState
from utils.constants import CANONICAL_FRAME_SAMPLES, CANONICAL_SAMPLE_RATE
from utils.logger import get_logger

_logger = get_logger("dsp.pipeline")


@dataclass(frozen=True)
class _ChainTransition:
    """Immutable snapshot of a control-thread chain transition for lock-free Tier-2 commit."""

    seq: int
    transitional: tuple[BaseFilter, ...]
    target: tuple[BaseFilter, ...]
    pending_unretire: tuple[BaseFilter, ...]
    pending_graveyard: tuple[BaseFilter, ...]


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
        sample_rate: int = CANONICAL_SAMPLE_RATE,
        frame_samples: int = CANONICAL_FRAME_SAMPLES,
        channels: int = 1,
        channel_idx: int = 0,
        vst3_manager: Any | None = None,
    ) -> None:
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

        self._control_lock = threading.RLock()
        self._graveyard_filters: queue.SimpleQueue[BaseFilter] = queue.SimpleQueue()
        self._webrtc_session: WebRTCAPMSession | None = None

        resolved_ids: list[str] | None = sanitize_chain(active_chain_ids) if active_chain_ids is not None else None
        fallback_chain: tuple[BaseFilter, ...] = ()

        if filters is None:
            self._filters_by_id: dict[str, BaseFilter] = {}
            for fid in CANONICAL_ORDER:
                spec = FILTER_REGISTRY.get(fid)
                if spec is not None:
                    raw_settings = config.get(dsp_prefix, fid) if config is not None else None
                    settings = dict(raw_settings) if isinstance(raw_settings, Mapping) else {}
                    self._filters_by_id[fid] = spec.create(
                        frame_samples=frame_samples,
                        channels=channels,
                        sample_rate=sample_rate,
                        settings=settings,
                        channel_idx=channel_idx,
                        vst3_manager=vst3_manager,
                        auto_prepare=False,
                    )

            if resolved_ids is None:
                raw_chain = config.get(dsp_prefix, "chain") if config is not None else None
                resolved_ids = sanitize_chain(raw_chain) if isinstance(raw_chain, list) else list(CANONICAL_ORDER)

            raw_instances = config.get(dsp_prefix, "instances") if config is not None else None
            instances = dict(raw_instances) if isinstance(raw_instances, Mapping) else {}
            for fid in resolved_ids:
                if is_instance_id(fid) and fid not in self._filters_by_id:
                    spec = get_filter_spec(fid)
                    if spec is not None and spec.is_multi_instance:
                        raw_inst_cfg = instances.get(fid)
                        inst_cfg = dict(raw_inst_cfg) if isinstance(raw_inst_cfg, Mapping) else {}
                        self._filters_by_id[fid] = self._create_instance_filter(fid, spec, inst_cfg)
        elif isinstance(filters, Mapping):
            self._filters_by_id = dict(filters)
            fallback_chain = tuple(self._filters_by_id.values())
        else:
            self._filters_by_id = {
                (f.filter_key if f.filter_key else f"{f.__class__.__name__.lower()}_{i}"): f
                for i, f in enumerate(filters)
            }
            fallback_chain = tuple(filters)

        self._active_chain: tuple[BaseFilter, ...] = (
            tuple(self._filters_by_id[fid] for fid in resolved_ids if fid in self._filters_by_id)
            if resolved_ids is not None
            else fallback_chain
        )
        self._target_chain: tuple[BaseFilter, ...] = self._active_chain
        self._planned_chain: tuple[BaseFilter, ...] = self._active_chain
        self._transition_seq: int = 0
        self._committed_seq: int = 0
        self._seen_transitional_seq: int = 0
        self._pending_transition: _ChainTransition | None = None
        self._zero_1d = np.zeros((frame_samples,), dtype=np.float32)
        self._zero_2d = np.zeros((frame_samples, channels), dtype=np.float32)

        self._attach_webrtc_session()

    def _attach_webrtc_session(self) -> None:
        """Attach a shared WebRTCAPMSession when 2+ WebRTCAPMFilter nodes belong to this pipeline."""
        webrtc_members = [f for f in self._filters_by_id.values() if isinstance(f, WebRTCAPMFilter)]
        if len(webrtc_members) < 2:
            self._webrtc_session = None
            for member in webrtc_members:
                if member.enabled and member.state == FilterState.UNPREPARED:
                    member.request_prepare()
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
        return any(f.consumes_far_end_ref and f.enabled for f in self._target_chain)

    @property
    def loopback_reference_device(self) -> str | None:
        """Device name explicitly selected for far-end AEC loopback reference, or None for system default."""
        for f in self._target_chain:
            if f.consumes_far_end_ref and f.enabled:
                dev = f.reference_device
                if dev:
                    return str(dev)
        return None

    def _finalize_transition(self, transition: _ChainTransition) -> None:
        """Unretire departing static filters, enqueue retired dynamic filters, and mark sequence committed."""
        for flt in transition.pending_unretire:
            if flt.retiring:
                flt.unretire()
        if transition.pending_graveyard:
            for flt in transition.pending_graveyard:
                self._graveyard_filters.put_nowait(flt)
            inst = PrepareExecutor._instance
            if inst is not None:
                inst.submit_prune(self)
        self._committed_seq = transition.seq

    def commit_chain(self, chain: tuple[BaseFilter, ...]) -> None:
        """Atomically swap the active execution chain tuple on Tier-2 (lock-free, zero-alloc)."""
        self._active_chain = chain
        transition = self._pending_transition
        if transition is None or self._committed_seq >= transition.seq:
            return
        single_step = transition.transitional == transition.target
        if chain is transition.transitional or (single_step and chain == transition.transitional):
            if single_step:
                self._finalize_transition(transition)
            else:
                self._seen_transitional_seq = transition.seq
            return
        if (chain is transition.target or chain == transition.target) and (
            len(chain) > 0 or self._seen_transitional_seq == transition.seq
        ):
            self._finalize_transition(transition)

    def prune_retired_filters(self) -> None:
        """Release and remove unreferenced dynamic filter instances off the audio thread."""
        with self._control_lock:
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
        with self._control_lock:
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
            prev_t = self._pending_transition
            prev_pending = prev_t is not None and self._committed_seq < prev_t.seq
            if prev_pending:
                assert prev_t is not None
                baseline = self._planned_chain
                prev_unretire = prev_t.pending_unretire
                prev_graveyard = prev_t.pending_graveyard
            else:
                baseline = prev_t.target if prev_t is not None else self._active_chain
                prev_unretire = ()
                prev_graveyard = ()

            baseline_set, target_set = set(baseline), set(target)
            for flt in target:
                if flt not in baseline_set:
                    flt.reset()
                    if flt.enabled:
                        if flt.state in (FilterState.FAILED, FilterState.ERROR):
                            flt.retry()
                        elif flt.state == FilterState.UNPREPARED:
                            flt.request_prepare()
                flt.unretire()
            departing = [f for f in baseline if f not in target_set]
            for f in departing:
                f.retire()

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
                for prev in reversed(baseline[:d_idx]):
                    if prev in transitional:
                        insert_idx = transitional.index(prev) + 1
                        break
                transitional.insert(insert_idx, d)

            transitional_tuple = tuple(transitional)
            self._transition_seq += 1
            transition = _ChainTransition(
                seq=self._transition_seq,
                transitional=transitional_tuple,
                target=target,
                pending_unretire=pending_unretire,
                pending_graveyard=pending_graveyard,
            )
            if pending_graveyard:
                PrepareExecutor.shared().register_pipeline(self)
            self._target_chain = target
            self._planned_chain = transitional_tuple
            self._pending_transition = transition
            return transitional_tuple, target

    @classmethod
    def create_standard(
        cls,
        channels: int,
        sample_rate: int,
        frame_samples: int,
        config,
        dsp_prefix: str = "buses.bus_1.dsp",
        channel_idx: int = 0,
        vst3_manager: Any | None = None,
    ) -> DSPPipeline:
        """Create the pre-instantiated static filter registry and initial active execution chain."""
        raw_vad_enabled = config.get(dsp_prefix, "rnnoise", "vad_gate_enabled") if config is not None else None
        raw_vad_threshold = config.get(dsp_prefix, "rnnoise", "vad_threshold") if config is not None else None
        vad_gate_enabled = bool(raw_vad_enabled) if raw_vad_enabled is not None else False
        vad_threshold = float(raw_vad_threshold) if raw_vad_threshold is not None else 0.3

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
            if self._webrtc_session is not None and isinstance(audio_filter, WebRTCAPMFilter) and audio_filter.apm_session is self._webrtc_session:
                continue
            try:
                audio_filter.warm_up()
                if wait:
                    audio_filter.wait_until_ready()
            except Exception as exc:
                _logger.warning("Failed to warm up filter %s: %s", audio_filter.filter_id, exc)

    def get_filter(self, filter_id: str) -> BaseFilter | None:
        """Retrieve a registered filter instance by ID or filter key."""
        with self._control_lock:
            flt = self._filters_by_id.get(filter_id)
            if flt is not None:
                return flt
            for f in self._filters_by_id.values():
                if f.filter_key == filter_id:
                    return f
            return None

    def apply_vad_gate_config(self, settings: dict[str, Any]) -> None:
        """Apply VAD gate configuration dictionary without real-time allocations."""
        if "vad_gate_enabled" in settings:
            self.vad_gate_enabled = bool(settings["vad_gate_enabled"])
        if "vad_threshold" in settings:
            self.vad_threshold = float(settings["vad_threshold"])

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
        with self._control_lock:
            if self._webrtc_session is not None:
                self._webrtc_session.release()
                self._webrtc_session = None
            for audio_filter in list(self._filters_by_id.values()):
                audio_filter.release()
            self._filters_by_id.clear()
            self.prune_retired_filters()
            PrepareExecutor.unregister_pipeline(self)
