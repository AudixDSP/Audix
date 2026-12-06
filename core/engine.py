"""Core processing thread, hardware callbacks, and output-bus routing."""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.auxiliary.controller import BackgroundAudioController
from core.buffer import BoundedFrameQueue
from core.config_router import ConfigRouter
from core.device_manager import AudioDeviceManager
from core.loopback import LoopbackController
from core.routing import SourceDescriptor, SourceKind
from core.sidetone import SidetoneMonitor
from dsp.pipeline import DSPPipeline
from dsp.prepare_executor import PrepareExecutor
from utils.audio_streams import stop_and_close
from utils.constants import CANONICAL_FRAME_SAMPLES, CANONICAL_SAMPLE_RATE
from utils.frame_accumulator import FrameAccumulator
from utils.gain_ramp import GainRamp
from utils.logger import get_logger
from utils.resampler import StreamingResampler


@dataclass(frozen=True)
class _ChainPlan:
    transitional: tuple[Any, ...]
    final: tuple[Any, ...]


@dataclass(frozen=True)
class _OutputSettings:
    """Immutable snapshot of output buffering/clipping settings for Tier-1 callback."""

    adaptive_buffering: bool
    prefill_min_frames: int
    prefill_max_frames: int
    trim_headroom_frames: int
    quiet_threshold: int
    clip_min: float
    clip_max: float


class AudioEngine:
    """Owns audio transport; DSP remains isolated in :class:`DSPPipeline`."""

    def __init__(
        self,
        stream_config: dict[str, Any],
        config,
        device_manager: AudioDeviceManager,
        background_audio: BackgroundAudioController | None = None,
        vst3_manager=None,
        sidetone_monitor: SidetoneMonitor | None = None,
        bus_id: str | None = None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._config = config
        self._vst3_manager = vst3_manager
        self.input_device = stream_config.get("input_device")
        self.output_device = stream_config.get("output_device")
        self.input_channels, self.output_channels = stream_config["in_channels"], stream_config["out_channels"]
        self.channels = min(self.input_channels, self.output_channels)
        self.input_rate, self.output_rate = float(stream_config["input_rate"]), float(stream_config["output_rate"])
        self.input_block, self.output_block = stream_config["input_block"], stream_config["output_block"]
        cfg_rate = config.get("audio", "target_rate")
        cfg_frame_ms = config.get("audio", "frame_ms")
        self._target_rate = int(cfg_rate) if cfg_rate is not None else CANONICAL_SAMPLE_RATE
        self._frame_samples = (
            self._target_rate * int(cfg_frame_ms) // 1000
            if cfg_frame_ms is not None
            else CANONICAL_FRAME_SAMPLES
        )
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
        self._output_settings = self._build_output_settings()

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
        self._self_mic_ramp = GainRamp(self._frame_samples, initial_gain=1.0)
        self._output_gain_ramp = GainRamp(self._frame_samples, initial_gain=self.output_gain)
        self._mic_source_id = f"mic:{self._bus_id}"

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
            rm = self._background_audio.routing_matrix
            if rm is not None:
                bus_name = self._bus_id
                with contextlib.suppress(KeyError, AttributeError, TypeError):
                    cfg_name = config.get("buses", self._bus_id, "name")
                    if isinstance(cfg_name, str) and cfg_name.strip():
                        bus_name = cfg_name.strip()
                rm.register_source(
                    SourceDescriptor(
                        source_id=self._mic_source_id,
                        kind=SourceKind.MICROPHONE,
                        display_name=f"{bus_name} Mic",
                        bus_id=self._bus_id,
                    )
                )
                rm.start_source_epoch(self._mic_source_id)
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
        self._output_accum_capacity = self.output_block + self._max_resampler_capacity + 16
        self._output_accum = FrameAccumulator(self._output_accum_capacity, channels=self.output_channels)
        self._output_stage = np.empty((self._max_resampler_capacity, self.output_channels), dtype=np.float32)
        self._output_drop_scratch = np.empty(
            (self.output_block, self.output_channels) if self.output_channels > 1 else (self.output_block,),
            dtype=np.float32,
        )
        self._multi_frame = np.empty((self._frame_samples, self.channels), dtype=np.float32)
        self._multi_processed = np.empty((self._frame_samples, self.channels), dtype=np.float32)
        self._multi_channel_scratch = np.empty((self._frame_samples,), dtype=np.float32)
        self._duck_sidechain_mono = np.empty((self._frame_samples,), dtype=np.float32)
        self._duck_sidechain_multi = np.empty((self._frame_samples, self.channels), dtype=np.float32)
        self._pending_output: np.ndarray | None = None
        self._pending_length = 0
        self._pending_offset = 0
        self._holding_output_slot = False
        self._callback_errors = 0
        self._processing_errors = 0
        self._reset_errors = 0
        self._stopped = False

        # Thread-safe reset coordination flags (per ARCHITECTURE.md "Strict Unidirectional
        # Thread Decoupling" invariant). These allow the UI thread to request state reset
        # without directly mutating fields owned by the processing and callback threads.
        self._reset_requested = threading.Event()
        self._reset_output_requested = threading.Event()
        self._calibration_tap: Any = None
        self._input_stream = None
        self.running = threading.Event()
        self.running.set()
        # Telemetry metrics counters (§7.4, §9)
        self._dropped_frames: int = 0
        self._max_process_ms: float = 0.0
        self._xruns: int = 0
        self._config_router = ConfigRouter(self, bus_id=self._bus_id, config=self._config)
        self.worker = threading.Thread(target=self._processing_loop, name=f"audio-core-{self._bus_id}", daemon=True)
        self._loopback = LoopbackController(
            bus_id=self._bus_id,
            config=self._config,
            device_manager=self._device_manager,
            target_rate=self._target_rate,
            frame_samples=self._frame_samples,
            is_worker_alive=lambda: self.running.is_set() and self.worker.is_alive(),
        )
        self.prepare()
        self.sync_loopback_reference_state()

        self._config_router.subscribe()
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

    def attach_calibration_tap(self, tap: Any) -> None:
        """Attach a lock-free calibration audio tap via atomic reference assignment."""
        self._calibration_tap = tap

    def detach_calibration_tap(self) -> None:
        """Detach the active calibration audio tap."""
        self._calibration_tap = None

    def sync_loopback_reference_state(self, force_restart: bool = False) -> None:
        """Synchronize WASAPI loopback reference capture stream lifecycle with AEC requirements."""
        should_run = any(p.needs_far_end_reference for p in self._pipelines)
        target_device = self._resolve_target_loopback_device() if should_run else None
        self._loopback.sync(should_run, target_device=target_device, force_restart=force_restart)

    @property
    def sidetone_source_bus(self) -> str | None:
        return self._sidetone_source_bus

    @sidetone_source_bus.setter
    def sidetone_source_bus(self, value: str | None) -> None:
        self._sidetone_source_bus = str(value) if value is not None else None

    def _build_output_settings(self) -> _OutputSettings:
        quiet_threshold = max(1, int(round(self._adapt_down_after_s * (self.output_rate / self.output_block))))
        return _OutputSettings(
            adaptive_buffering=self._adaptive_buffering,
            prefill_min_frames=self._output_prefill_min_frames,
            prefill_max_frames=self._output_prefill_max_frames,
            trim_headroom_frames=self._output_trim_headroom_frames,
            quiet_threshold=quiet_threshold,
            clip_min=float(self._clip_min),
            clip_max=float(self._clip_max),
        )

    def update_audio_setting(self, path: str, value: Any) -> None:
        """Update adaptive buffering / backlog settings without mutating Tier-1 state."""
        if path == "audio.adaptive_buffering":
            self._adaptive_buffering = bool(value)
        elif path == "audio.input_backlog_max_frames":
            self._input_backlog_max_frames = int(value)
            return
        elif path == "audio.output_prefill_min_frames":
            self._output_prefill_min_frames = int(value)
        elif path == "audio.output_prefill_max_frames":
            self._output_prefill_max_frames = int(value)
        elif path == "audio.output_trim_headroom_frames":
            self._output_trim_headroom_frames = int(value)
        elif path == "audio.adapt_down_after_s":
            self._adapt_down_after_s = int(value)
        else:
            return
        # Atomic single-reference swap consumed lock-free by output_callback
        self._output_settings = self._build_output_settings()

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
            cfg = self._output_settings
            if not cfg.adaptive_buffering:
                self._out_target = cfg.prefill_min_frames
            else:
                self._out_target = max(cfg.prefill_min_frames, min(cfg.prefill_max_frames, self._out_target))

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

            high_watermark = self._out_target + cfg.trim_headroom_frames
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
                if cfg.adaptive_buffering:
                    self._out_target = min(cfg.prefill_max_frames, self._out_target + 1)
            elif cfg.adaptive_buffering:
                self._out_quiet_callbacks += 1
                if self._out_quiet_callbacks >= cfg.quiet_threshold:
                    self._out_target = max(cfg.prefill_min_frames, self._out_target - 1)
                    self._out_quiet_callbacks = 0

            np.clip(outdata, cfg.clip_min, cfg.clip_max, out=outdata)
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
                        self._output_accum.reset()
                        self._input_resampler.reset()
                        self._output_resampler.reset()
                        self._mono_input_resampler.reset()
                        self._mono_output_resampler.reset()
                        self._loopback.reset_reference()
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
            count = min(self.output_block, reserved.shape[0])
            reserved[:count, :] = 0.0
            self.output_queue.commit_write(count)

    @property
    def last_raw_input_gain(self) -> float:
        return self._raw_input_gain_ramp.current_gain

    @property
    def last_input_gain(self) -> float:
        return self._input_gain_ramp.current_gain

    @property
    def last_output_gain(self) -> float:
        return self._output_gain_ramp.current_gain

    def _apply_raw_input_gain(self, frame: np.ndarray) -> None:
        self._raw_input_gain_ramp.apply(frame, self.raw_input_gain)

    def _apply_input_gain(self, processed: np.ndarray) -> None:
        gain = 0.0 if self.mic_muted else self.input_gain
        self._input_gain_ramp.apply(processed, gain)

    def _apply_output_gain(self, frame: np.ndarray) -> None:
        self._output_gain_ramp.apply(frame, self.output_gain)

    @property
    def vad_gate_enabled(self) -> bool:
        return self._pipelines[0].vad_gate_enabled

    @property
    def vad_threshold(self) -> float:
        return self._pipelines[0].vad_threshold

    @property
    def loopback_stream(self):
        return self._loopback.stream

    @property
    def loopback_controller(self) -> LoopbackController:
        return self._loopback

    def _resolve_target_loopback_device(self) -> str | int | None:
        """Resolve the target device for far-end AEC reference capture."""
        for p in self._pipelines:
            dev = p.loopback_reference_device
            if dev:
                return dev
        if self.output_device is not None:
            return self.output_device
        return None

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
            cal_tap = self._calibration_tap
            if cal_tap is not None:
                cal_tap.push_frame(frame)
            self._apply_raw_input_gain(frame)
            ref_frame = self._loopback.fetch_frame()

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
            self._apply_input_gain(processed)
            if self._background_audio is not None:
                rm = self._background_audio.routing_matrix
                if rm.has_external_routes(self._mic_source_id):
                    rm.publish_source_frame(self._mic_source_id, processed)
                cell = rm.get_self_mic_cell(self._bus_id)
                target_g = cell.volume if cell.enabled else 0.0
                self._self_mic_ramp.apply(processed, target_g)
                duck_sidechain = (
                    self._duck_sidechain_mono[: processed.shape[0]]
                    if mono
                    else self._duck_sidechain_multi[: processed.shape[0]]
                )
                np.copyto(duck_sidechain, processed)
                self._background_audio.mix_into(processed, mono=mono, mic_frame=duck_sidechain, bus_id=self._bus_id)
            if self._sidetone_monitor is not None and self._sidetone_monitor.is_active_fast and self._bus_id == self._sidetone_source_bus:
                self._sidetone_monitor.push_frame(processed, mono=mono)
            self._apply_output_gain(processed)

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

            out_rows = native.shape[0]
            if out_rows > 0:
                if self.output_channels == 1:
                    self._output_accum.push(native if mono else native[:, 0])
                elif mono:
                    stage = self._output_stage[:out_rows]
                    stage[:, 0] = native
                    stage[:, 1:] = stage[:, :1]
                    self._output_accum.push(stage)
                elif self.output_channels == self.channels:
                    self._output_accum.push(native)
                else:
                    stage = self._output_stage[:out_rows]
                    stage[:, : self.channels] = native
                    stage[:, self.channels :] = stage[:, :1]
                    self._output_accum.push(stage)

            while self._output_accum.length >= self.output_block:
                reserved = self.output_queue.reserve_write()
                if reserved.shape[0] >= self.output_block:
                    dest = reserved[: self.output_block, 0] if self.output_channels == 1 else reserved[: self.output_block]
                    self._output_accum.pop_frame(dest, self.output_block)
                    self.output_queue.commit_write(self.output_block)
                else:
                    # Output queue backpressure: drop the rendered output block
                    self._output_accum.pop_frame(self._output_drop_scratch, self.output_block)
                    self._dropped_frames += 1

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
        self._calibration_tap = None
        self.running.clear()
        self.input_queue.wake()
        try:
            self._config_router.unsubscribe()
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
            self._loopback.stop()
        except Exception as exc:
            self._logger.error("Error stopping loopback stream in stop(): %s", exc, exc_info=True)
        if self._background_audio is not None:
            try:
                rm = self._background_audio.routing_matrix
                if rm is not None:
                    rm.update_source_state(self._mic_source_id, active=False)
            except Exception as exc:
                self._logger.error("Error updating mic source state in stop(): %s", exc, exc_info=True)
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
        self._loopback.reset_errors()
