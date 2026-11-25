"""Core processing thread, hardware callbacks, and output-bus routing."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.background_audio import BackgroundAudioController
from core.buffer import BoundedFrameQueue
from core.config_router import ConfigRouter
from core.device_mgr import AudioDeviceManager
from core.loopback import _LoopbackReference
from core.sidetone import SidetoneMonitor
from dsp.base_filter import PrepareExecutor
from dsp.pipeline import DSPPipeline
from utils.audio_streams import stop_and_close
from utils.frame_accumulator import FrameAccumulator
from utils.gain_ramp import GainRamp
from utils.logger import get_logger
from utils.resampler import StreamingResampler


@dataclass(frozen=True)
class _ChainPlan:
    transitional: tuple
    final: tuple


class AudioEngine:
    """Owns audio transport; DSP remains isolated in :class:`DSPPipeline`."""

    def __init__(
        self,
        stream_config: dict,
        config,
        device_manager: AudioDeviceManager,
        background_audio: BackgroundAudioController | None = None,
        vst3_manager=None,
        sidetone_monitor: SidetoneMonitor | None = None,
        bus_id: str | None = None,
    ) -> None:
        if device_manager is None:
            raise ValueError("AudioEngine requires a valid AudioDeviceManager instance.")
        self._logger = get_logger(__name__)
        self._config = config
        self._vst3_manager = vst3_manager
        self.input_device = stream_config.get("input_device")
        self.output_device = stream_config.get("output_device")
        self.input_channels, self.output_channels = stream_config["in_channels"], stream_config["out_channels"]
        self.channels = min(self.input_channels, self.output_channels)
        self.input_rate, self.output_rate = float(stream_config["input_rate"]), float(stream_config["output_rate"])
        self.input_block, self.output_block = stream_config["input_block"], stream_config["output_block"]
        self._target_rate = config.get("audio", "target_rate")
        self._frame_samples = self._target_rate * config.get("audio", "frame_ms") // 1000
        self._worker_poll_timeout = config.get("audio", "worker_poll_timeout_ms") / 1000
        self._clip_min = config.get("audio", "output_clip_min")
        self._clip_max = config.get("audio", "output_clip_max")
        self._adaptive_buffering = bool(config.get("audio", "adaptive_buffering"))
        self._input_backlog_max_frames = int(config.get("audio", "input_backlog_max_frames"))
        self._output_prefill_min_frames = int(config.get("audio", "output_prefill_min_frames"))
        self._output_prefill_max_frames = int(config.get("audio", "output_prefill_max_frames"))
        self._output_trim_headroom_frames = int(config.get("audio", "output_trim_headroom_frames"))
        self._adapt_down_after_s = int(config.get("audio", "adapt_down_after_s"))

        # Output jitter buffer state (exclusively owned by output_callback thread)
        self._out_primed = False
        self._out_target = self._output_prefill_min_frames
        self._out_quiet_callbacks = 0
        self._out_quiet_threshold = max(1, int(round(self._adapt_down_after_s * (self.output_rate / self.output_block))))

        self._input_overflow_drops = 0
        self._output_trim_drops = 0
        self._output_underruns = 0

        self._bus_id = str(bus_id) if bus_id is not None else str(config.get_active_bus())
        self._sidetone_source_bus: str | None = str(config.get("sidetone", "source_bus"))

        self.raw_input_gain = float(config.get("buses", self._bus_id, "engine", "raw_input_gain"))
        self.input_gain = float(config.get("buses", self._bus_id, "engine", "input_gain"))
        self.output_gain = float(config.get("buses", self._bus_id, "engine", "output_gain"))
        self.mic_muted = bool(config.get("engine", "mic_muted"))
        self.force_mono = bool(config.get("buses", self._bus_id, "engine", "force_mono"))

        # Pre-allocated GainRamp helpers for canonical Tier-2 frames.
        self._raw_input_gain_ramp = GainRamp(self._frame_samples, initial_gain=self.raw_input_gain)
        self._input_gain_ramp = GainRamp(self._frame_samples, initial_gain=0.0 if self.mic_muted else self.input_gain)
        self._output_gain_ramp = GainRamp(self._frame_samples, initial_gain=self.output_gain)

        workers = config.get("performance", "prepare_workers")
        PrepareExecutor.configure(workers)

        self._pipelines = self._build_pipelines()
        self._chain_lock = threading.Lock()
        t = tuple(p.active_chain for p in self._pipelines)
        self._pending_plan = _ChainPlan(t, t)
        self._applied_plan = self._pending_plan
        self._frames_since_commit = 0
        self._final_pending = False

        self._device_manager = device_manager
        self._sidetone_monitor = sidetone_monitor
        self._background_audio = background_audio
        if self._background_audio is not None:
            self._background_audio.attach_monitor(config=config, device_manager=self._device_manager)
            self._background_audio.register_bus(self._bus_id)
        converter = config.get("audio", "resampler_converter")
        self._input_resampler = StreamingResampler(self.channels or 1, converter)
        self._output_resampler = StreamingResampler(self.channels or 1, converter)
        self._mono_input_resampler = StreamingResampler(1, converter)
        self._mono_output_resampler = StreamingResampler(1, converter)
        self._input_to_48k, self._48k_to_output = self._target_rate / self.input_rate, self.output_rate / self._target_rate
        capacity = config.get("audio", "queue_capacity")
        self.input_queue = BoundedFrameQueue(capacity, (self.input_block, self.input_channels), signal_consumer=True)
        self.output_queue = BoundedFrameQueue(capacity, (self.output_block + 16, self.output_channels))
        # Account for upsampling growth in the accumulator. The stored samples are
        # resampled to target rate before accumulation, so raw input block size
        # must be scaled by the input->48k ratio.
        max_resampled_input = int(np.ceil(self.input_block * max(self._input_to_48k, 1.0)))
        self._mono_accum_capacity = self._frame_samples + max_resampled_input + 16
        self._mono_accum = FrameAccumulator(self._mono_accum_capacity, channels=1)
        self._mono_frame = np.empty((self._frame_samples,), dtype=np.float32)
        self._mono_convert = np.empty((self.input_block,), dtype=np.float32)
        max_block = max(self.input_block, self._frame_samples)
        self._max_resampler_capacity = int(np.ceil(max_block * max(self._input_to_48k, self._48k_to_output, 1.0))) + 16
        self._mono_resampler_input = np.empty((self.input_block, 1), dtype=np.float32)
        self._mono_resampler_output = np.empty((self._max_resampler_capacity, 1), dtype=np.float32)
        self._mono_output_resampler_output = np.empty((self._max_resampler_capacity, 1), dtype=np.float32)
        self._multi_resampler_output = np.empty((self._max_resampler_capacity, self.channels), dtype=np.float32)
        self._multi_accum_capacity = self._frame_samples + max_resampled_input + 16
        self._multi_accum = FrameAccumulator(self._multi_accum_capacity, channels=self.channels)
        self._multi_frame = np.empty((self._frame_samples, self.channels), dtype=np.float32)
        self._multi_processed = np.empty((self._frame_samples, self.channels), dtype=np.float32)
        self._multi_channel_scratch = np.empty((self._frame_samples,), dtype=np.float32)
        self._pending_output: np.ndarray | None = None
        self._pending_length = 0
        self._pending_offset = 0
        self._holding_output_slot = False
        self._callback_errors = 0
        self._processing_errors = 0
        self._reset_errors = 0
        self._ref_fetch_errors = 0

        # Speaker Loopback Reference Stream (WASAPI loopback for WebRTC AEC)
        self._zero_ref_frame = np.zeros((self._frame_samples,), dtype=np.float32)
        self._loopback_ref: _LoopbackReference | None = None
        self._loopback_device_index: int | None = config.get("device", "loopback_device_index")
        self._active_loopback_device: str | int | None = None
        self._loopback_failed = False
        self._loopback_opening = False
        self._loopback_token = 0
        self._loopback_lock = threading.Lock()
        self._ref_in_use: bool = False
        self._stopped = False

        # Thread-safe reset coordination flags (per ARCHITECTURE.md "Strict Unidirectional
        # Thread Decoupling" invariant). These allow the UI thread to request state reset
        # without directly mutating fields owned by the processing and callback threads.
        self._reset_requested = threading.Event()
        self._reset_output_requested = threading.Event()
        self._input_stream = None
        self.running = threading.Event()
        self.running.set()
        # Telemetry metrics counters (§7.4, §9)
        self._dropped_frames: int = 0
        self._max_process_ms: float = 0.0
        self._xruns: int = 0
        self._config_router = ConfigRouter(self, bus_id=self._bus_id, config=self._config)
        self.prepare()
        self._sync_loopback()

        self.worker = threading.Thread(target=self._processing_loop, name=f"audio-core-{self._bus_id}", daemon=True)
        config.subscribe(self._apply_config_change)
        self.worker.start()

    def _build_pipelines(self) -> list[DSPPipeline]:
        """Build independent channel pipelines for this engine's bus."""
        prefix = f"buses.{self._bus_id}.dsp"
        return [
            DSPPipeline.create_standard(
                1,
                self._target_rate,
                self._frame_samples,
                self._config,
                dsp_prefix=prefix,
                channel_idx=ch,
                vst3_manager=self._vst3_manager,
            )
            for ch in range(max(1, self.channels))
        ]

    @property
    def bus_id(self) -> str:
        return self._bus_id

    def prepare(self) -> None:
        """Prepare all pipelines prior to stream start."""
        for pipeline in self._pipelines:
            pipeline.prepare()

    def _apply_chain(self, chain_ids: list[str]) -> None:
        with self._chain_lock:
            results = [p.plan_chain(chain_ids) for p in self._pipelines]
            self._pending_plan = _ChainPlan(
                tuple(r[0] for r in results),
                tuple(r[1] for r in results),
            )

    @property
    def pipelines(self) -> tuple[DSPPipeline, ...]:
        """All channel DSP pipelines owned by this engine."""
        return tuple(self._pipelines)

    @property
    def config_router(self) -> ConfigRouter:
        """Configuration router coordinating configuration events for this engine."""
        return self._config_router

    def set_chain_order(self, chain: list[str]) -> None:
        """Atomically stage a new DSP chain order across all pipelines."""
        self._apply_chain(chain)

    def sync_loopback_reference_state(self, force_restart: bool = False) -> None:
        """Synchronize WASAPI loopback reference capture stream lifecycle with AEC requirements."""
        self._sync_loopback(force_restart=force_restart)

    _sync_loopback_reference_state = sync_loopback_reference_state

    def apply_filter_config(self, filter_id: str, settings: dict[str, Any]) -> None:
        """Apply filter configuration across all pipelines and sync reference state if needed."""
        self._config_router.apply_filter_node(filter_id, settings)

    @property
    def loopback_device_index(self) -> int | None:
        return self._loopback_device_index

    @loopback_device_index.setter
    def loopback_device_index(self, value: int | None) -> None:
        self._loopback_device_index = value
        self._loopback_failed = False
        self._loopback_token += 1
        if self._loopback_ref is not None:
            self._stop_loopback_stream()
        self._sync_loopback()

    @property
    def sidetone_source_bus(self) -> str | None:
        return self._sidetone_source_bus

    @sidetone_source_bus.setter
    def sidetone_source_bus(self, value: str | None) -> None:
        self._sidetone_source_bus = str(value) if value is not None else None

    def update_audio_setting(self, path: str, value: Any) -> None:
        """Update adaptive buffering / backlog settings without leaking internal fields."""
        if path == "audio.adaptive_buffering":
            self._adaptive_buffering = bool(value)
            if not self._adaptive_buffering:
                self._out_target = self._output_prefill_min_frames
        elif path == "audio.input_backlog_max_frames":
            self._input_backlog_max_frames = int(value)
        elif path == "audio.output_prefill_min_frames":
            self._output_prefill_min_frames = int(value)
            if self._out_target < self._output_prefill_min_frames:
                self._out_target = self._output_prefill_min_frames
        elif path == "audio.output_prefill_max_frames":
            self._output_prefill_max_frames = int(value)
            if self._out_target > self._output_prefill_max_frames:
                self._out_target = self._output_prefill_max_frames
        elif path == "audio.output_trim_headroom_frames":
            self._output_trim_headroom_frames = int(value)
        elif path == "audio.adapt_down_after_s":
            self._adapt_down_after_s = int(value)
            self._out_quiet_threshold = max(1, int(round(self._adapt_down_after_s * (self.output_rate / self.output_block))))

    def _apply_config_change(self, path: str, value: Any) -> None:
        """Copy UI mutations into callback/DSP-owned scalar state without I/O."""
        self._config_router.route_change(path, value)

    def get_status_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of engine state and metrics."""
        bg_targeted = self.background_audio.is_bus_targeted(self.bus_id) if self.background_audio is not None else False
        return {
            "bus_id": self.bus_id,
            "running": self.running.is_set(),
            "mic_muted": self.mic_muted,
            "force_mono": self.force_mono,
            "raw_input_gain": self.raw_input_gain,
            "input_gain": self.input_gain,
            "output_gain": self.output_gain,
            "dropped_frames": self.dropped_frames,
            "max_process_ms": self.max_process_ms,
            "xruns": self.xruns,
            "background_audio_targeted": bg_targeted,
            "loopback_active": self.loopback_stream is not None,
            "vad_gate_enabled": self.vad_gate_enabled,
            "vad_threshold": self.vad_threshold,
        }

    # The callbacks only transfer audio to/from bounded queues; they never run DSP.
    def input_callback(self, indata, frames, time, status) -> None:
        try:
            if status:
                self._xruns += 1
            reserved = self.input_queue.reserve_write()
            valid_frames = min(frames, reserved.shape[0])
            if valid_frames > 0 and indata.shape[1] == reserved.shape[1]:
                reserved[:valid_frames, :] = indata[:valid_frames, :]
                self.input_queue.commit_write(valid_frames)
            else:
                self._dropped_frames += 1
        except Exception:
            self._callback_errors += 1

    def output_callback(self, outdata, frames, time, status) -> None:
        try:
            if status:
                self._xruns += 1
            if self._reset_output_requested.is_set():
                # Drain all pending frames from the queue to maintain consistency.
                self.output_queue.clear()
                self._pending_output = None
                self._pending_length = 0
                self._pending_offset = 0
                self._holding_output_slot = False
                self._out_primed = False
                self._out_quiet_callbacks = 0
                # Preserves learned self._out_target per task specification
                self._reset_output_requested.clear()

            high_watermark = self._out_target + self._output_trim_headroom_frames
            if self.output_queue.size > high_watermark:
                if self._holding_output_slot:
                    try:  # noqa: SIM105
                        self.output_queue.commit_read()
                    except queue.Empty:
                        pass
                    self._pending_output = None
                    self._pending_length = 0
                    self._pending_offset = 0
                    self._holding_output_slot = False
                trim_target = self._out_target + 1
                while self.output_queue.size > trim_target:
                    try:
                        self.output_queue.get_nowait()
                    except queue.Empty:
                        break
                    except Exception:
                        self._callback_errors += 1
                        break
                    self._dropped_frames += 1
                    self._output_trim_drops += 1

            if not self._out_primed:
                if self.output_queue.size >= self._out_target:
                    self._out_primed = True
                else:
                    outdata.fill(0.0)
                    return

            offset = 0
            underrun_occurred = False
            while offset < frames:
                if self._pending_output is None or self._pending_offset >= self._pending_length:
                    if self._holding_output_slot:
                        self.output_queue.commit_read()
                        self._holding_output_slot = False
                    if self.output_queue.empty():
                        underrun_occurred = True
                        break
                    self._pending_output, self._pending_length = self.output_queue.reserve_read()
                    self._holding_output_slot = True
                    self._pending_offset = 0
                available = self._pending_length - self._pending_offset
                needed = frames - offset
                count = min(available, needed)
                np.copyto(
                    outdata[offset : offset + count],
                    self._pending_output[self._pending_offset : self._pending_offset + count],
                )
                self._pending_offset += count
                offset += count
                if self._holding_output_slot and self._pending_offset >= self._pending_length:
                    self.output_queue.commit_read()
                    self._holding_output_slot = False

            if offset < frames:
                outdata[offset:frames].fill(0.0)

            if underrun_occurred:
                self._output_underruns += 1
                self._out_primed = False
                self._out_quiet_callbacks = 0
                if self._adaptive_buffering:
                    self._out_target = min(self._output_prefill_max_frames, self._out_target + 1)
            else:
                if self._adaptive_buffering:
                    self._out_quiet_callbacks += 1
                    if self._out_quiet_callbacks >= self._out_quiet_threshold:
                        self._out_target = max(self._output_prefill_min_frames, self._out_target - 1)
                        self._out_quiet_callbacks = 0

            np.clip(outdata, self._clip_min, self._clip_max, out=outdata)
        except Exception:
            self._callback_errors += 1
            outdata.fill(0.0)

    def _processing_loop(self) -> None:
        from core import rt_sched

        with rt_sched.register_current_thread(f"audio-core-{self._bus_id}"):
            while self.running.is_set() or not self.input_queue.empty():
                if self._final_pending and self._frames_since_commit >= 1:
                    for pipeline, chain in zip(self._pipelines, self._applied_plan.final):
                        pipeline.commit_chain(chain)
                    self._final_pending = False
                plan = self._pending_plan
                if plan is not self._applied_plan:
                    for pipeline, chain in zip(self._pipelines, plan.transitional):
                        pipeline.commit_chain(chain)
                    self._applied_plan = plan
                    self._frames_since_commit = 0
                    self._final_pending = plan.transitional != plan.final
                # Check if a reset was requested by the UI thread. If so, reset accumulator
                # state that is owned by this processing thread. This must happen here (not in
                # the UI thread) because _mono_accum_* and _multi_accum_* are owned by the
                # processing thread, not by the UI thread (ARCHITECTURE.md thread-ownership
                # invariant).
                if self._reset_requested.is_set():
                    try:
                        self._mono_accum.reset()
                        self._multi_accum.reset()
                        self._input_resampler.reset()
                        self._output_resampler.reset()
                        self._mono_input_resampler.reset()
                        self._mono_output_resampler.reset()
                        self._ref_in_use = True
                        try:
                            ref = self._loopback_ref
                            if ref is not None:
                                ref.reset()
                        finally:
                            self._ref_in_use = False
                        # Reset all pipeline filter state (delay lines, history arrays,
                        # etc.) on the Tier-2 thread that owns them, per §4.1.
                        for pipeline in self._pipelines:
                            pipeline.reset()
                        if self._background_audio is not None:
                            self._background_audio.reset_ducking(self._bus_id)
                    except Exception:
                        self._reset_errors += 1
                    finally:
                        self._reset_requested.clear()
                        # Signal the output callback to perform its part of the reset.
                        self._reset_output_requested.set()
                self._process_input_backlog()
                if not self.input_queue.wait_for_data(timeout=self._worker_poll_timeout):
                    continue
                try:
                    chunk, chunk_rows = self.input_queue.reserve_read()
                except queue.Empty:
                    continue
                mono = self.force_mono or self.input_channels == 1 or self.output_channels == 1
                try:
                    t0 = time.perf_counter()
                    self._process_frame_stream(chunk, chunk_rows, mono=mono)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if elapsed_ms > self._max_process_ms:
                        self._max_process_ms = elapsed_ms
                except Exception:
                    self._processing_errors += 1
                    self._fill_output_silence()
                finally:
                    try:  # noqa: SIM105
                        self.input_queue.commit_read()
                    except queue.Empty:
                        pass

    def _process_input_backlog(self) -> None:
        if self.input_queue.size > self._input_backlog_max_frames:
            target_size = self._input_backlog_max_frames // 2
            while self.input_queue.size > target_size:
                try:
                    self.input_queue.get_nowait()
                    self._dropped_frames += 1
                    self._input_overflow_drops += 1
                except queue.Empty:
                    break

    def _fill_output_silence(self) -> None:
        reserved = self.output_queue.reserve_write()
        if reserved.shape[0] >= 1:
            count = min(self._frame_samples, reserved.shape[0])
            reserved[:count, :] = 0.0
            self.output_queue.commit_write(count)

    @property
    def last_raw_input_gain(self) -> float:
        return self._raw_input_gain_ramp.current_gain

    @last_raw_input_gain.setter
    def last_raw_input_gain(self, val: float) -> None:
        self._raw_input_gain_ramp.current_gain = float(val)

    @property
    def last_input_gain(self) -> float:
        return self._input_gain_ramp.current_gain

    @last_input_gain.setter
    def last_input_gain(self, val: float) -> None:
        self._input_gain_ramp.current_gain = float(val)

    @property
    def last_output_gain(self) -> float:
        return self._output_gain_ramp.current_gain

    @last_output_gain.setter
    def last_output_gain(self, val: float) -> None:
        self._output_gain_ramp.current_gain = float(val)

    @property
    def _mono_accum_head(self) -> int:
        return self._mono_accum.head

    @_mono_accum_head.setter
    def _mono_accum_head(self, val: int) -> None:
        self._mono_accum.head = val

    @property
    def _mono_accum_length(self) -> int:
        return self._mono_accum.length

    @_mono_accum_length.setter
    def _mono_accum_length(self, val: int) -> None:
        self._mono_accum.length = val

    @property
    def _multi_accum_head(self) -> int:
        return self._multi_accum.head

    @_multi_accum_head.setter
    def _multi_accum_head(self, val: int) -> None:
        self._multi_accum.head = val

    @property
    def _multi_accum_length(self) -> int:
        return self._multi_accum.length

    @_multi_accum_length.setter
    def _multi_accum_length(self, val: int) -> None:
        self._multi_accum.length = val

    def _apply_raw_input_gain(self, frame: np.ndarray, mono: bool = True) -> None:
        self._raw_input_gain_ramp.apply(frame, self.raw_input_gain)

    def _apply_input_gain(self, processed: np.ndarray, mono: bool = True) -> None:
        gain = 0.0 if self.mic_muted else self.input_gain
        self._input_gain_ramp.apply(processed, gain)

    def _apply_output_gain(self, frame: np.ndarray, mono: bool = True) -> None:
        self._output_gain_ramp.apply(frame, self.output_gain)

    @property
    def vad_gate_enabled(self) -> bool:
        return self._pipelines[0].vad_gate_enabled

    @property
    def vad_threshold(self) -> float:
        return self._pipelines[0].vad_threshold

    @property
    def loopback_stream(self):
        ref = self._loopback_ref
        return ref.stream if ref is not None else None

    def _resolve_target_loopback_device(self) -> str | int | None:
        """Resolve the target device for far-end AEC reference capture."""
        for p in self._pipelines:
            dev = p.loopback_reference_device
            if dev:
                return dev
        if self._loopback_device_index is not None:
            return self._loopback_device_index
        if self.output_device is not None:
            return self.output_device
        return None

    def _sync_loopback(self, force_restart: bool = False) -> None:
        should_run = any(p.needs_far_end_reference for p in self._pipelines)
        if not should_run:
            self._loopback_failed = False  # allow a fresh attempt the next time AEC is needed
            self._loopback_token += 1  # cancels a pending background open
            if self._loopback_ref is not None:
                self._stop_loopback_stream()
            return

        target_device = self._resolve_target_loopback_device()

        if force_restart or (self._loopback_ref is not None and self._active_loopback_device != target_device):
            self._loopback_failed = False
            self._loopback_token += 1
            if self._loopback_ref is not None:
                self._stop_loopback_stream()

        if self._loopback_ref is not None or self._loopback_opening or self._loopback_failed or self._stopped:
            return
        self._request_loopback_open(target_device)

    def _request_loopback_open(self, device_index=None) -> None:
        self._loopback_opening = True
        self._active_loopback_device = device_index
        token = self._loopback_token
        t = threading.Thread(
            target=self._loopback_open_worker,
            args=(token, device_index),
            name=f"loopback-open-{self._bus_id}",
            daemon=True,
        )
        t.start()

    def _build_loopback_reference(self, device_index=None) -> _LoopbackReference | None:
        capacity = int(self._config.get("audio", "queue_capacity"))
        converter = str(self._config.get("audio", "resampler_converter"))
        ref = _LoopbackReference(
            target_rate=self._target_rate,
            frame_samples=self._frame_samples,
            converter=converter,
            capacity=capacity,
        )
        target_device = device_index
        if target_device is None:
            target_device = self._resolve_target_loopback_device()
        if self._device_manager is None:
            return None
        stream = self._device_manager.create_loopback_stream(
            device_index=target_device,
            callback=ref.on_audio,
        )
        if stream is None:
            return None
        ref.stream = stream
        return ref

    def _loopback_open_worker(self, token: int, device_index=None) -> None:
        from core.system_watch.platform.com import init_mta_com

        init_mta_com()
        ref: _LoopbackReference | None = None
        try:
            ref = self._build_loopback_reference(device_index)
            if ref is None or ref.stream is None:
                self._logger.warning("Could not start WASAPI loopback reference stream: device not available")
                self._loopback_failed = True
                return
            ref.stream.start()
            with self._loopback_lock:
                if token == self._loopback_token and not self._stopped and self._loopback_ref is None:
                    self._loopback_ref = ref
                    self._active_loopback_device = device_index
                    ref = None
        except Exception as exc:
            self._logger.warning("Could not start WASAPI loopback reference stream: %s", exc)
            self._loopback_failed = True
        finally:
            if ref is not None:
                if self._device_manager is not None and ref.stream is not None:
                    self._device_manager.unregister_stream(ref.stream)
                ref.close()
            self._loopback_opening = False

    def _retire_loopback_reference(self, ref: _LoopbackReference) -> None:
        """Asynchronously retire and close a loopback reference off the Tier-2 thread."""

        def _teardown() -> None:
            # Wait for any in-flight Tier-2 frame cycle to finish accessing ref
            while self._ref_in_use and self.running.is_set():
                if not self.worker.is_alive():
                    break
                time.sleep(0.001)
            ref.close()

        try:
            PrepareExecutor.shared().submit_retire(_teardown)
        except Exception as exc:
            self._logger.error("Error submitting loopback reference retirement: %s", exc, exc_info=True)
            try:
                _teardown()
            except Exception as close_exc:
                self._logger.error("Error closing loopback reference during teardown fallback: %s", close_exc, exc_info=True)

    def _stop_loopback_stream(self) -> None:
        with self._loopback_lock:
            ref, self._loopback_ref = self._loopback_ref, None
            self._active_loopback_device = None
        if ref is not None:
            if self._device_manager is not None and ref.stream is not None:
                self._device_manager.unregister_stream(ref.stream)
            if self._ref_in_use and self.running.is_set() and self.worker.is_alive():
                self._retire_loopback_reference(ref)
            else:
                ref.close()

    def _fetch_reference_frame(self) -> np.ndarray:
        self._ref_in_use = True
        try:
            ref = self._loopback_ref
            if ref is None:
                return self._zero_ref_frame
            try:
                frame = ref.fetch_frame()
                return frame if frame is not None else self._zero_ref_frame
            except Exception:
                self._ref_fetch_errors += 1
                try:
                    ref.reset()
                except Exception:
                    self._ref_fetch_errors += 1
                return self._zero_ref_frame
        finally:
            self._ref_in_use = False

    def _process_frame_stream(self, chunk: np.ndarray, chunk_rows: int, mono: bool) -> None:
        if mono:
            if self.input_channels == 1:
                mono_in = chunk[:chunk_rows, 0]
            else:
                self._mono_convert[:chunk_rows] = chunk[:chunk_rows, 0]
                for channel in range(1, self.input_channels):
                    np.add(self._mono_convert[:chunk_rows], chunk[:chunk_rows, channel], out=self._mono_convert[:chunk_rows])
                self._mono_convert[:chunk_rows] /= float(self.input_channels)
                mono_in = self._mono_convert[:chunk_rows]

            if self.input_rate != self._target_rate:
                self._mono_resampler_input[:chunk_rows, 0] = mono_in
                resampled = self._mono_input_resampler.process(
                    self._mono_resampler_input[:chunk_rows, :],
                    self._input_to_48k,
                    out=self._mono_resampler_output,
                )
                samples = self._mono_resampler_output[: resampled.shape[0], 0]
            else:
                samples = mono_in
            self._mono_accum.push(samples)
            accum = self._mono_accum
            frame = self._mono_frame
        else:
            incoming = chunk[:chunk_rows, : self.channels]
            if self.input_rate != self._target_rate:
                resampled = self._input_resampler.process(incoming, self._input_to_48k, out=self._multi_resampler_output)
                samples = self._multi_resampler_output[: resampled.shape[0], :]
            else:
                samples = incoming
            self._multi_accum.push(samples)
            accum = self._multi_accum
            frame = self._multi_frame

        while accum.pop_frame(frame, self._frame_samples):
            np.nan_to_num(frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            self._apply_raw_input_gain(frame, mono=mono)
            ref_frame = self._fetch_reference_frame()

            if mono:
                processed, _ = self._pipelines[0].process(frame, far_end_ref=ref_frame)
            else:
                processed = self._multi_processed
                probability_sum, probability_count = 0.0, 0
                for channel in range(self.channels):
                    np.copyto(self._multi_channel_scratch, frame[:, channel])
                    processed[:, channel], probability = self._pipelines[channel].process(self._multi_channel_scratch, far_end_ref=ref_frame, apply_vad_gate=False)
                    if probability is not None:
                        probability_sum += probability
                        probability_count += 1
                if self.vad_gate_enabled and probability_count:
                    average_probability = probability_sum / probability_count
                    if average_probability < self.vad_threshold:
                        processed.fill(0.0)

            self._frames_since_commit += 1
            self._apply_input_gain(processed, mono=mono)
            if self._background_audio is not None:
                self._background_audio.mix_into(processed, mono=mono, mic_frame=processed, bus_id=self._bus_id)
            if self._sidetone_monitor is not None and getattr(self._sidetone_monitor, "is_active_fast", self._sidetone_monitor.is_enabled) and self._bus_id == self._sidetone_source_bus:
                self._sidetone_monitor.push_frame(processed, mono=mono)
            self._apply_output_gain(processed, mono=mono)

            if mono:
                if self.output_rate != self._target_rate:
                    self._mono_resampler_output[: self._frame_samples, 0] = processed
                    resampled = self._mono_output_resampler.process(
                        self._mono_resampler_output[: self._frame_samples, :],
                        self._48k_to_output,
                        out=self._mono_output_resampler_output,
                    )
                    native = self._mono_output_resampler_output[: resampled.shape[0], 0]
                else:
                    native = processed
            else:
                if self.output_rate != self._target_rate:
                    resampled = self._output_resampler.process(processed, self._48k_to_output, out=self._multi_resampler_output)
                    native = self._multi_resampler_output[: resampled.shape[0], :]
                else:
                    native = processed

            reserved = self.output_queue.reserve_write()
            if reserved.shape[0] >= native.shape[0]:
                out_rows = native.shape[0]
                if mono:
                    reserved[:out_rows, 0] = native
                    if self.output_channels > 1:
                        reserved[:out_rows, 1:] = reserved[:out_rows, :1]
                else:
                    reserved[:out_rows, : self.channels] = native
                    if self.output_channels > self.channels:
                        reserved[:out_rows, self.channels :] = reserved[:out_rows, :1]
                self.output_queue.commit_write(out_rows)
            else:
                # Output queue backpressure: drop the rendered output frame
                self._dropped_frames += 1

    def _process_mono(self, chunk: np.ndarray, chunk_rows: int) -> None:
        t0 = time.perf_counter()
        self._process_frame_stream(chunk, chunk_rows, mono=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > self._max_process_ms:
            self._max_process_ms = elapsed_ms

    def _process_multi(self, chunk: np.ndarray, chunk_rows: int) -> None:
        t0 = time.perf_counter()
        self._process_frame_stream(chunk, chunk_rows, mono=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > self._max_process_ms:
            self._max_process_ms = elapsed_ms

    def reset_state(self) -> None:
        # Signal the processing and output-callback threads to reset their respective
        # owned state. This method is called from the UI/config thread and MUST NOT
        # directly mutate state owned by the processing thread or hardware callback
        # thread, per ARCHITECTURE.md §4.1 "Cross-Thread Reset Coordination".
        # Pipeline resets are deferred to the Tier-2 processing thread's reset block
        # inside _processing_loop(), ensuring filter memory (_z1, _z2, _gain, etc.)
        # is only ever mutated by its owning thread at safe frame boundaries.
        self._reset_requested.set()
        self.input_queue.wake()
        # The processing thread will reset pipelines, accumulators, and resamplers,
        # then set _reset_output_requested. The output callback clears both flags.

    @property
    def sidetone_monitor(self) -> SidetoneMonitor | None:
        return self._sidetone_monitor

    @property
    def input_stream(self):
        return self._input_stream

    def replace_input_stream(self, new_stream) -> None:
        """Replace the active input stream and reset pipeline state.

        Closes the old input stream if present and calls reset_state()
        so pipeline/accumulator state does not carry over stale samples.
        """
        old_stream = self._input_stream
        self._input_stream = new_stream
        if old_stream is not None and old_stream is not new_stream:
            stop_and_close(old_stream, name="previous input stream")
            if self._device_manager is not None:
                self._device_manager.unregister_stream(old_stream)
        self.reset_state()

    def stop(self) -> None:
        self._stopped = True
        self._loopback_token += 1
        self.running.clear()
        self.input_queue.wake()
        try:
            self._config.unsubscribe(self._apply_config_change)
        except Exception as exc:
            self._logger.error("Error unsubscribing from config updates in stop(): %s", exc, exc_info=True)
        if self._input_stream is not None:
            old_in = self._input_stream
            self._input_stream = None
            try:
                stop_and_close(old_in, name="engine input stream")
            except Exception as exc:
                self._logger.error("Error stopping input stream in stop(): %s", exc, exc_info=True)
            if self._device_manager is not None:
                self._device_manager.unregister_stream(old_in)
        try:
            self.worker.join(timeout=2.0)
        except Exception as exc:
            self._logger.error("Error joining worker thread in stop(): %s", exc, exc_info=True)
        try:
            self._stop_loopback_stream()
        except Exception as exc:
            self._logger.error("Error stopping loopback stream in stop(): %s", exc, exc_info=True)
        if self._background_audio is not None:
            try:
                self._background_audio.unregister_bus(self._bus_id)
            except Exception as exc:
                self._logger.error("Error unregistering background audio bus in stop(): %s", exc, exc_info=True)
        for pipeline in self._pipelines:
            try:
                pipeline.release()
            except Exception as exc:
                self._logger.error("Error releasing pipeline in stop(): %s", exc, exc_info=True)

    @property
    def background_audio(self) -> BackgroundAudioController | None:
        return self._background_audio

    @property
    def dropped_frames(self) -> int:
        """Total count of audio frames dropped due to queue backpressure or overflow."""
        return self._dropped_frames

    @property
    def max_process_ms(self) -> float:
        """Peak execution duration in milliseconds for processing a single frame."""
        return self._max_process_ms

    @property
    def xruns(self) -> int:
        """Total count of hardware buffer underflow / overflow events reported by audio driver."""
        return self._xruns

    def reset_telemetry(self) -> None:
        """Reset telemetry metric counters to zero."""
        self._dropped_frames = 0
        self._max_process_ms = 0.0
        self._xruns = 0
        self._output_underruns = 0
        self._input_overflow_drops = 0
        self._output_trim_drops = 0
        self._processing_errors = 0
        self._reset_errors = 0
        self._ref_fetch_errors = 0
