"""Core processing thread, hardware callbacks, and output-bus routing."""
from __future__ import annotations

from dataclasses import dataclass
import threading
import queue
import time

import numpy as np

from core.buffer import BoundedFrameQueue
from core.background_audio import BackgroundAudioController
from core.device_mgr import AudioDeviceManager
from core.sidetone import SidetoneMonitor
from dsp.base_filter import PrepareExecutor
from dsp.filters import DeepFilterNet, RNNoiseFilter
from dsp.pipeline import DSPPipeline
from utils.logger import get_logger
from utils.resampler import StreamingResampler


@dataclass(frozen=True)
class _ChainPlan:
    transitional: tuple
    final: tuple


class _LoopbackReference:
    """Encapsulates hardware loopback stream and Tier-2 reference accumulation state."""

    def __init__(
        self,
        target_rate: int,
        frame_samples: int,
        converter: str,
        capacity: int = 8,
        stream=None,
    ) -> None:
        self.target_rate = int(target_rate)
        self.frame_samples = int(frame_samples)
        self.converter = converter or "sinc_fastest"
        self.capacity = int(capacity)
        self.resampler = StreamingResampler(1, self.converter)
        self.frame = np.zeros((self.frame_samples,), dtype=np.float32)
        self._stream = None
        if stream is not None:
            self.stream = stream
        else:
            self.rate: float = float(target_rate)
            self.channels: int = 1
            self.block: int = int(frame_samples)
            self._init_buffers()

    @property
    def stream(self):
        return self._stream

    @stream.setter
    def stream(self, val) -> None:
        self._stream = val
        if val is not None:
            self.rate = float(val.samplerate)
            self.channels = int(val.channels)
            self.block = int(val.blocksize)
            self._init_buffers()

    def _init_buffers(self) -> None:
        self.queue = BoundedFrameQueue(self.capacity, (self.block, self.channels))
        max_resampled_ref = int(np.ceil(self.block * max(self.target_rate / max(self.rate, 1.0), 1.0)))
        self._accum_capacity = self.frame_samples + max_resampled_ref + 32
        self._accum = np.zeros((self._accum_capacity,), dtype=np.float32)
        self._accum_head = 0
        self._accum_length = 0
        max_ref_sz = max(self.block, self.frame_samples, 2048)
        self._mono_convert = np.zeros((max_ref_sz,), dtype=np.float32)
        self._resampler_input = np.zeros((max_ref_sz, 1), dtype=np.float32)
        resampler_output_cap = int(np.ceil(max_ref_sz * max(self.target_rate / max(self.rate, 1.0), 1.0))) + 32
        self._resampler_output = np.zeros((resampler_output_cap, 1), dtype=np.float32)

    def on_audio(self, indata, frames, time, status) -> None:
        """Lock-free, zero-allocation Tier-1 callback for speaker loopback frames."""
        reserved = self.queue.reserve_write()
        valid_frames = min(frames, reserved.shape[0])
        if valid_frames > 0 and indata.shape[1] == reserved.shape[1]:
            reserved[:valid_frames, :] = indata[:valid_frames, :]
            self.queue.commit_write(valid_frames)
        elif valid_frames > 0 and reserved.shape[1] == 1 and indata.shape[1] >= 1:
            reserved[:valid_frames, 0] = indata[:valid_frames, 0]
            self.queue.commit_write(valid_frames)

    def reset(self) -> None:
        """Clear queue, accumulator head/length, and reset resampler.

        Called only from the Tier-2 thread.
        """
        self.queue.clear()
        self._accum_head = 0
        self._accum_length = 0
        self.resampler.reset()

    def fetch_frame(self) -> np.ndarray | None:
        """Fetch next canonical reference frame from loopback queue.

        Non-blocking. Returns canonical frame or None when not enough data.
        Discards older backlog to keep time-alignment fresh.
        """
        while self.queue.size > 2:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

        while not self.queue.empty():
            try:
                chunk, chunk_rows = self.queue.get_nowait()
            except queue.Empty:
                break
            if chunk_rows <= 0:
                continue

            if self.channels == 1 or chunk.shape[1] == 1:
                ref_mono = chunk[:chunk_rows, 0]
            else:
                self._mono_convert[:chunk_rows] = chunk[:chunk_rows, 0]
                for ch in range(1, min(self.channels, chunk.shape[1])):
                    np.add(self._mono_convert[:chunk_rows], chunk[:chunk_rows, ch], out=self._mono_convert[:chunk_rows])
                self._mono_convert[:chunk_rows] /= float(self.channels)
                ref_mono = self._mono_convert[:chunk_rows]

            if self.rate != self.target_rate:
                self._resampler_input[:chunk_rows, 0] = ref_mono
                ratio = self.target_rate / self.rate
                resampled = self.resampler.process(
                    self._resampler_input[:chunk_rows, :],
                    ratio,
                    out=self._resampler_output,
                )
                resampled_rows = resampled.shape[0]
                samples = self._resampler_output[:resampled_rows, 0]
            else:
                samples = ref_mono

            length = samples.shape[0]
            write_idx = (self._accum_head + self._accum_length) % self._accum_capacity
            first_write = min(length, self._accum_capacity - write_idx)
            np.copyto(self._accum[write_idx:write_idx + first_write], samples[:first_write])
            if first_write < length:
                np.copyto(self._accum[:length - first_write], samples[first_write:])
            self._accum_length += length

        if self._accum_length >= self.frame_samples:
            read_idx = self._accum_head
            first_copy = min(self.frame_samples, self._accum_capacity - read_idx)
            np.copyto(self.frame[:first_copy], self._accum[read_idx:read_idx + first_copy])
            if first_copy < self.frame_samples:
                np.copyto(self.frame[first_copy:], self._accum[:self.frame_samples - first_copy])
            self._accum_head = (self._accum_head + self.frame_samples) % self._accum_capacity
            self._accum_length -= self.frame_samples
            np.nan_to_num(self.frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            return self.frame

        return None


class AudioEngine:
    """Owns audio transport; DSP remains isolated in :class:`DSPPipeline`."""

    _OUTPUT_BACKLOG_HIGH = 4
    _OUTPUT_BACKLOG_TARGET = 2

    def __init__(
        self,
        stream_config: dict,
        config,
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
        self._out_quiet_threshold = max(
            1, int(round(self._adapt_down_after_s * (self.output_rate / self.output_block)))
        )
        self._OUTPUT_BACKLOG_TARGET = self._output_prefill_min_frames
        self._OUTPUT_BACKLOG_HIGH = self._output_prefill_min_frames + self._output_trim_headroom_frames

        self._input_overflow_drops = 0
        self._output_trim_drops = 0
        self._output_underruns = 0

        self._bus_id = str(bus_id) if bus_id is not None else str(config.get_active_bus())
        self._sidetone_source_bus: str = str(config.get("sidetone", "source_bus", default="bus_1"))

        self.raw_input_gain = self.last_raw_input_gain = float(
            config.get("buses", self._bus_id, "engine", "raw_input_gain")
        )
        self.input_gain = self.last_input_gain = float(
            config.get("buses", self._bus_id, "engine", "input_gain")
        )
        self.output_gain = self.last_output_gain = float(
            config.get("buses", self._bus_id, "engine", "output_gain")
        )
        self.mic_muted = bool(config.get("engine", "mic_muted"))
        self.force_mono = bool(config.get("buses", self._bus_id, "engine", "force_mono"))

        # Pre-allocated ramp scratch space for canonical Tier-2 frames.
        self._frame_ramp_positions = np.arange(self._frame_samples, dtype=np.float32)
        self._raw_input_gain_ramp = np.empty((self._frame_samples,), dtype=np.float32)
        self._input_gain_ramp = np.empty((self._frame_samples,), dtype=np.float32)
        self._output_gain_ramp = np.empty((self._frame_samples,), dtype=np.float32)

        workers = config.get("performance", "prepare_workers") if config else None
        if workers is not None:
            PrepareExecutor.configure(workers)

        self._pipelines = self._build_pipelines()
        self._chain_lock = threading.Lock()
        t = tuple(p.active_chain for p in self._pipelines)
        self._pending_plan = _ChainPlan(t, t)
        self._applied_plan = self._pending_plan
        self._frames_since_commit = 0
        self._final_pending = False

        self._device_manager = AudioDeviceManager(config)
        self._sidetone_monitor = sidetone_monitor
        self._owns_background_audio = (background_audio is None)
        if background_audio is not None:
            self._background_audio = background_audio
            self._background_audio.attach_monitor(config=config, device_manager=self._device_manager)
        else:
            self._background_audio = BackgroundAudioController(
                self._target_rate,
                max(1, self.channels),
                config=config,
                device_manager=self._device_manager,
            )
            self._background_audio.set_volume(config.get("background_audio", "volume", default=1.0))
            if config.get("background_audio", "monitor_enabled", default=False):
                self._background_audio.set_monitor_enabled(
                    True, config.get("background_audio", "monitor_device_index", default=None)
                )
            self._background_audio.set_monitor_volume(
                config.get("background_audio", "monitor_volume", default=1.0)
            )
        self._background_audio.register_bus(self._bus_id)
        converter = config.get("audio", "resampler_converter")
        self._input_resampler = StreamingResampler(self.channels or 1, converter)
        self._output_resampler = StreamingResampler(self.channels or 1, converter)
        self._mono_input_resampler = StreamingResampler(1, converter)
        self._mono_output_resampler = StreamingResampler(1, converter)
        self._input_to_48k, self._48k_to_output = self._target_rate / self.input_rate, self.output_rate / self._target_rate
        capacity = config.get("audio", "queue_capacity")
        self.input_queue = BoundedFrameQueue(capacity, (self.input_block, self.input_channels), signal_consumer=True)
        self.output_queue = BoundedFrameQueue(capacity, (self.output_block, self.output_channels))
        # Account for upsampling growth in the accumulator. The stored samples are
        # resampled to target rate before accumulation, so raw input block size
        # must be scaled by the input->48k ratio.
        max_resampled_input = int(np.ceil(self.input_block * max(self._input_to_48k, 1.0)))
        self._mono_accum_capacity = self._frame_samples + max_resampled_input + 16
        self._mono_accum = np.empty((self._mono_accum_capacity,), dtype=np.float32)
        self._mono_accum_head = 0
        self._mono_accum_length = 0
        self._mono_frame = np.empty((self._frame_samples,), dtype=np.float32)
        self._mono_convert = np.empty((self.input_block,), dtype=np.float32)
        max_block = max(self.input_block, self._frame_samples)
        self._max_resampler_capacity = int(np.ceil(max_block * max(self._input_to_48k, self._48k_to_output, 1.0))) + 16
        self._mono_resampler_input = np.empty((self.input_block, 1), dtype=np.float32)
        self._mono_resampler_output = np.empty((self._max_resampler_capacity, 1), dtype=np.float32)
        self._mono_output_resampler_output = np.empty((self._max_resampler_capacity, 1), dtype=np.float32)
        self._multi_resampler_output = np.empty((self._max_resampler_capacity, self.channels), dtype=np.float32)
        self._multi_accum_capacity = self._frame_samples + max_resampled_input + 16
        self._multi_accum = np.empty((self._multi_accum_capacity, self.channels), dtype=np.float32)
        self._multi_accum_head = 0
        self._multi_accum_length = 0
        self._multi_frame = np.empty((self._frame_samples, self.channels), dtype=np.float32)
        self._multi_processed = np.empty((self._frame_samples, self.channels), dtype=np.float32)
        self._multi_channel_scratch = np.empty((self._frame_samples,), dtype=np.float32)
        self._pending_output: np.ndarray | None = None
        self._pending_length = 0
        self._pending_offset = 0

        # Speaker Loopback Reference Stream (WASAPI loopback for WebRTC AEC)
        self._zero_ref_frame = np.zeros((self._frame_samples,), dtype=np.float32)
        self._loopback_ref: _LoopbackReference | None = None
        self._loopback_device_index: int | None = (
            config.get("device", "loopback_device_index", default=None) if config else None
        )
        self._loopback_failed = False
        self._loopback_opening = False
        self._loopback_token = 0
        self._loopback_lock = threading.Lock()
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
                vst3_filter=self._vst3_manager.create_filter(
                    channel=ch,
                    frame_samples=self._frame_samples,
                    sample_rate=self._target_rate,
                )
                if self._vst3_manager
                else None,
                dsp_prefix=prefix,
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

    def _apply_config_change(self, path: str, value) -> None:
        """Copy UI mutations into callback/DSP-owned scalar state without I/O."""
        if path == "":
            if not isinstance(value, dict):
                return
            buses = value.get("buses")
            if not isinstance(buses, dict) or self._bus_id not in buses:
                return
            bus_data = buses[self._bus_id]
            if not isinstance(bus_data, dict):
                return

            engine_conf = bus_data.get("engine")
            if isinstance(engine_conf, dict):
                if "raw_input_gain" in engine_conf:
                    self.raw_input_gain = float(engine_conf["raw_input_gain"])
                if "input_gain" in engine_conf:
                    self.input_gain = float(engine_conf["input_gain"])
                if "output_gain" in engine_conf:
                    self.output_gain = float(engine_conf["output_gain"])
                if "force_mono" in engine_conf:
                    self.force_mono = bool(engine_conf["force_mono"])

            global_engine = value.get("engine")
            if isinstance(global_engine, dict) and "mic_muted" in global_engine:
                self.mic_muted = bool(global_engine["mic_muted"])

            dev_conf = value.get("device")
            if isinstance(dev_conf, dict) and "loopback_device_index" in dev_conf:
                self._loopback_device_index = dev_conf["loopback_device_index"]
                self._loopback_failed = False
                self._loopback_token += 1
                if self._loopback_ref is not None:
                    self._stop_loopback_stream()
                self._sync_loopback()

            st_conf = value.get("sidetone")
            if isinstance(st_conf, dict) and "source_bus" in st_conf:
                self._sidetone_source_bus = str(st_conf["source_bus"])

            dsp_dict = bus_data.get("dsp")
            if isinstance(dsp_dict, dict):
                if "chain" in dsp_dict and isinstance(dsp_dict["chain"], list):
                    self._apply_chain(dsp_dict["chain"])
                    for pipeline in self._pipelines:
                        pipeline.configure(f"buses.{self._bus_id}.dsp", dsp_dict, apply_chain=False)
                else:
                    for pipeline in self._pipelines:
                        pipeline.configure(f"buses.{self._bus_id}.dsp", dsp_dict)

            self._sync_loopback()
            self.reset_state()
            return

        bus_prefix = f"buses.{self._bus_id}."
        if path.startswith(bus_prefix):
            sub = path[len(bus_prefix):]
            if sub == "dsp.chain":
                if isinstance(value, list):
                    self._apply_chain(value)
                    for pipeline in self._pipelines:
                        pipeline.configure(path, value, apply_chain=False)
                else:
                    for pipeline in self._pipelines:
                        pipeline.configure(path, value)
                self._sync_loopback()
            elif sub == "dsp":
                if isinstance(value, dict) and "chain" in value and isinstance(value["chain"], list):
                    self._apply_chain(value["chain"])
                    for pipeline in self._pipelines:
                        pipeline.configure(path, value, apply_chain=False)
                else:
                    for pipeline in self._pipelines:
                        pipeline.configure(path, value)
                self._sync_loopback()
            elif sub.startswith("dsp."):
                for pipeline in self._pipelines:
                    pipeline.configure(path, value)
                self._sync_loopback()
            elif sub == "engine":
                if isinstance(value, dict):
                    if "raw_input_gain" in value:
                        self.raw_input_gain = float(value["raw_input_gain"])
                    if "input_gain" in value:
                        self.input_gain = float(value["input_gain"])
                    if "output_gain" in value:
                        self.output_gain = float(value["output_gain"])
                    if "force_mono" in value:
                        prev_force_mono = self.force_mono
                        self.force_mono = bool(value["force_mono"])
                        if self.force_mono != prev_force_mono:
                            self.reset_state()
            elif sub.startswith("engine."):
                eng_key = sub[len("engine."):]
                if eng_key == "raw_input_gain":
                    self.raw_input_gain = float(value)
                elif eng_key == "input_gain":
                    self.input_gain = float(value)
                elif eng_key == "output_gain":
                    self.output_gain = float(value)
                elif eng_key == "force_mono":
                    prev_force_mono = self.force_mono
                    self.force_mono = bool(value)
                    if self.force_mono != prev_force_mono:
                        self.reset_state()
            elif sub == "device.saved_output_name":
                self.output_device = value
                self._sync_loopback(force_restart=True)
            elif sub == "device" and isinstance(value, dict) and "saved_output_name" in value:
                self.output_device = value["saved_output_name"]
                self._sync_loopback(force_restart=True)
            # everything else under the bus (name, device, active_preset) is ignored
            return

        if path.startswith("buses."):
            # any other buses.* path: ignore
            return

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
            self._OUTPUT_BACKLOG_TARGET = self._output_prefill_min_frames
            self._OUTPUT_BACKLOG_HIGH = self._out_target + self._output_trim_headroom_frames
        elif path == "audio.output_prefill_max_frames":
            self._output_prefill_max_frames = int(value)
            if self._out_target > self._output_prefill_max_frames:
                self._out_target = self._output_prefill_max_frames
        elif path == "audio.output_trim_headroom_frames":
            self._output_trim_headroom_frames = int(value)
            self._OUTPUT_BACKLOG_HIGH = self._out_target + self._output_trim_headroom_frames
        elif path == "audio.adapt_down_after_s":
            self._adapt_down_after_s = int(value)
            self._out_quiet_threshold = max(
                1, int(round(self._adapt_down_after_s * (self.output_rate / self.output_block)))
            )
        elif path == "performance.prepare_workers":
            if value is not None:
                PrepareExecutor.configure(int(value))
        elif path == "engine.mic_muted":
            self.mic_muted = bool(value)
        elif path == "device.loopback_device_index":
            self._loopback_device_index = value
            self._loopback_failed = False
            self._loopback_token += 1
            if self._loopback_ref is not None:
                self._stop_loopback_stream()
            self._sync_loopback()
        elif path == "sidetone.source_bus":
            self._sidetone_source_bus = str(value)

    # The callbacks only transfer audio to/from bounded queues; they never run DSP.
    def input_callback(self, indata, frames, time, status) -> None:
        if status:
            self._xruns += 1
        reserved = self.input_queue.reserve_write()
        valid_frames = min(frames, reserved.shape[0])
        if valid_frames > 0 and indata.shape[1] == reserved.shape[1]:
            reserved[:valid_frames, :] = indata[:valid_frames, :]
            self.input_queue.commit_write(valid_frames)
        else:
            self._dropped_frames += 1

    def output_callback(self, outdata, frames, time, status) -> None:
        if status:
            self._xruns += 1
        if self._reset_output_requested.is_set():
            # Drain all pending frames from the queue to maintain consistency.
            self.output_queue.clear()
            self._pending_output = None
            self._pending_length = 0
            self._pending_offset = 0
            self._out_primed = False
            self._out_quiet_callbacks = 0
            # Preserves learned self._out_target per task specification
            self._reset_output_requested.clear()

        high_watermark = self._out_target + self._output_trim_headroom_frames
        if self.output_queue.size > high_watermark:
            trim_target = self._out_target + 1
            while self.output_queue.size > trim_target:
                try:
                    self.output_queue.get_nowait()
                except queue.Empty:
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
                if self.output_queue.empty():
                    underrun_occurred = True
                    break
                self._pending_output, self._pending_length = self.output_queue.reserve_read()
                self.output_queue.commit_read()
                self._pending_offset = 0
            available = self._pending_length - self._pending_offset
            needed = frames - offset
            count = min(available, needed)
            outdata[offset:offset + count] = self._pending_output[self._pending_offset:self._pending_offset + count]
            self._pending_offset += count
            offset += count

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
                        self._mono_accum_head = 0
                        self._mono_accum_length = 0
                        self._multi_accum_head = 0
                        self._multi_accum_length = 0
                        self._input_resampler.reset()
                        self._output_resampler.reset()
                        self._mono_input_resampler.reset()
                        self._mono_output_resampler.reset()
                        ref = self._loopback_ref
                        if ref is not None:
                            ref.reset()
                        # Reset all pipeline filter state (delay lines, history arrays,
                        # etc.) on the Tier-2 thread that owns them, per §4.1.
                        for pipeline in self._pipelines:
                            pipeline.reset()
                        self._background_audio.reset_ducking(self._bus_id)
                    except Exception as exc:
                        self._logger.exception(f"Error resetting engine state: {exc}")
                    finally:
                        self._reset_requested.clear()
                        # Signal the output callback to perform its part of the reset.
                        self._reset_output_requested.set()
                try:
                    self._process_input_backlog()
                    chunk, chunk_rows = self.input_queue.get(timeout=self._worker_poll_timeout)
                except queue.Empty:
                    continue
                mono = self.force_mono or self.input_channels == 1 or self.output_channels == 1
                try:
                    t0 = time.perf_counter()
                    if mono:
                        self._process_mono(chunk, chunk_rows)
                    else:
                        self._process_multi(chunk, chunk_rows)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if elapsed_ms > self._max_process_ms:
                        self._max_process_ms = elapsed_ms
                except Exception as e:
                    self._logger.exception(f"Audio processing error in engine loop: {e}")
                    self._fill_output_silence()
                    continue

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

    def _apply_raw_input_gain(self, frame: np.ndarray, mono: bool) -> None:
        gain = self.raw_input_gain
        if self.last_raw_input_gain != gain:
            if self._frame_samples > 1:
                ramp = self._raw_input_gain_ramp
                np.multiply(self._frame_ramp_positions, (gain - self.last_raw_input_gain) / (self._frame_samples - 1), out=ramp)
                np.add(ramp, self.last_raw_input_gain, out=ramp)
                if mono:
                    frame *= ramp
                else:
                    frame *= ramp[:, np.newaxis]
            else:
                frame *= gain
            self.last_raw_input_gain = gain
        elif gain != 1.0:
            frame *= gain

    def _apply_input_gain(self, processed: np.ndarray, mono: bool) -> None:
        gain = 0.0 if self.mic_muted else self.input_gain
        if self.last_input_gain != gain:
            if self._frame_samples > 1:
                ramp = self._input_gain_ramp
                np.multiply(self._frame_ramp_positions, (gain - self.last_input_gain) / (self._frame_samples - 1), out=ramp)
                np.add(ramp, self.last_input_gain, out=ramp)
                if mono:
                    processed *= ramp
                else:
                    processed *= ramp[:, np.newaxis]
            else:
                processed *= gain
            self.last_input_gain = gain
        elif gain != 1.0:
            processed *= gain

    def _apply_output_gain(self, frame: np.ndarray, mono: bool) -> None:
        gain = self.output_gain
        if self.last_output_gain != gain:
            if self._frame_samples > 1:
                ramp = self._output_gain_ramp
                np.multiply(self._frame_ramp_positions, (gain - self.last_output_gain) / (self._frame_samples - 1), out=ramp)
                np.add(ramp, self.last_output_gain, out=ramp)
                if mono:
                    frame *= ramp
                else:
                    frame *= ramp[:, np.newaxis]
            else:
                frame *= gain
            self.last_output_gain = gain
        elif gain != 1.0:
            frame *= gain

    @property
    def deepfilter_enabled(self) -> bool:
        for audio_filter in self._pipelines[0].filters:
            if isinstance(audio_filter, DeepFilterNet):
                return audio_filter.enabled
        return False

    @property
    def rnnoise_enabled(self) -> bool:
        for audio_filter in self._pipelines[0].filters:
            if isinstance(audio_filter, RNNoiseFilter):
                return audio_filter.enabled
        return False

    @property
    def vad_gate_enabled(self) -> bool:
        return self._pipelines[0].vad_gate_enabled

    @property
    def vad_threshold(self) -> float:
        return self._pipelines[0].vad_threshold

    @property
    def raw_input_gain_step(self) -> float:
        return self._config.get("engine", "raw_input_gain_step", default=0.01)

    @property
    def output_gain_step(self) -> float:
        return self._config.get("engine", "output_gain_step", default=0.01)

    @property
    def input_gain_step(self) -> float:
        return self._config.get("engine", "input_gain_step", default=0.01)

    @property
    def loopback_stream(self):
        ref = self._loopback_ref
        return ref.stream if ref is not None else None

    def _sync_loopback(self, force_restart: bool = False) -> None:
        if force_restart:
            self._loopback_failed = False
            self._loopback_token += 1
            if self._loopback_ref is not None:
                self._stop_loopback_stream()
        should_run = any(p.needs_far_end_reference for p in self._pipelines)
        if not should_run:
            self._loopback_failed = False        # allow a fresh attempt the next time AEC is needed
            self._loopback_token += 1            # cancels a pending background open
            if self._loopback_ref is not None:
                self._stop_loopback_stream()
            return
        if self._loopback_ref is not None or self._loopback_opening or self._loopback_failed or self._stopped:
            return
        self._request_loopback_open()

    def _request_loopback_open(self) -> None:
        self._loopback_opening = True
        token = self._loopback_token
        device_index = self._loopback_device_index
        t = threading.Thread(
            target=self._loopback_open_worker,
            args=(token, device_index),
            name=f"loopback-open-{self._bus_id}",
            daemon=True,
        )
        t.start()

    def _build_loopback_reference(self, device_index=None) -> _LoopbackReference | None:
        capacity = self._config.get("audio", "queue_capacity", default=8)
        converter = self._config.get("audio", "resampler_converter", default="sinc_fastest") or "sinc_fastest"
        ref = _LoopbackReference(
            target_rate=self._target_rate,
            frame_samples=self._frame_samples,
            converter=converter,
            capacity=capacity,
        )
        target_device = device_index
        if target_device is None and hasattr(self, "output_device") and self.output_device is not None:
            target_device = self.output_device
        stream = self._device_manager.create_loopback_stream(
            device_index=target_device,
            callback=ref.on_audio,
        )
        if stream is None:
            return None
        ref.stream = stream
        return ref

    def _loopback_open_worker(self, token: int, device_index=None) -> None:
        ref: _LoopbackReference | None = None
        try:
            ref = self._build_loopback_reference(device_index)
            if ref is None or ref.stream is None:
                self._logger.warning("Could not start WASAPI loopback reference stream: device not available")
                self._loopback_failed = True
                return
            ref.stream.start()
            self._logger.info(
                "WASAPI Loopback reference stream started (rate=%d, ch=%d, block=%d)",
                int(ref.rate), ref.channels, ref.block,
            )
            with self._loopback_lock:
                if token == self._loopback_token and not self._stopped and self._loopback_ref is None:
                    self._loopback_ref = ref
                    ref = None
        except Exception as exc:
            self._logger.warning("Could not start WASAPI loopback reference stream: %s", exc)
            self._loopback_failed = True
        finally:
            if ref is not None and ref.stream is not None:
                try:
                    ref.stream.stop()
                except Exception:
                    pass
                try:
                    ref.stream.close()
                except Exception:
                    pass
            self._loopback_opening = False

    def _start_loopback_stream(self, device_index=None) -> None:
        self._request_loopback_open()

    def _stop_loopback_stream(self) -> None:
        with self._loopback_lock:
            ref, self._loopback_ref = self._loopback_ref, None
        if ref is not None and ref.stream is not None:
            try:
                ref.stream.stop()
            except Exception:
                pass
            try:
                ref.stream.close()
            except Exception:
                pass

    def _fetch_reference_frame(self) -> np.ndarray:
        ref = self._loopback_ref
        if ref is None:
            return self._zero_ref_frame
        frame = ref.fetch_frame()
        return frame if frame is not None else self._zero_ref_frame

    def _process_mono(self, chunk: np.ndarray, chunk_rows: int) -> None:
        t0 = time.perf_counter()
        if self.input_channels == 1:
            mono = chunk[:chunk_rows, 0]
        else:
            self._mono_convert[:chunk_rows] = chunk[:chunk_rows, 0]
            for channel in range(1, self.input_channels):
                np.add(self._mono_convert[:chunk_rows], chunk[:chunk_rows, channel], out=self._mono_convert[:chunk_rows])
            self._mono_convert[:chunk_rows] /= float(self.input_channels)
            mono = self._mono_convert[:chunk_rows]

        if self.input_rate != self._target_rate:
            self._mono_resampler_input[:chunk_rows, 0] = mono
            resampled = self._mono_input_resampler.process(
                self._mono_resampler_input[:chunk_rows, :],
                self._input_to_48k,
                out=self._mono_resampler_output,
            )
            resampled_rows = resampled.shape[0]
            samples = self._mono_resampler_output[:resampled_rows, 0]
        else:
            samples = mono

        length = samples.shape[0]
        write_index = (self._mono_accum_head + self._mono_accum_length) % self._mono_accum_capacity
        first_write = min(length, self._mono_accum_capacity - write_index)
        np.copyto(self._mono_accum[write_index:write_index + first_write], samples[:first_write])
        if first_write < length:
            np.copyto(self._mono_accum[:length - first_write], samples[first_write:])
        self._mono_accum_length += length

        while self._mono_accum_length >= self._frame_samples:
            read_index = self._mono_accum_head
            first_copy = min(self._frame_samples, self._mono_accum_capacity - read_index)
            np.copyto(self._mono_frame[:first_copy], self._mono_accum[read_index:read_index + first_copy])
            if first_copy < self._frame_samples:
                np.copyto(self._mono_frame[first_copy:], self._mono_accum[:self._frame_samples - first_copy])

            np.nan_to_num(self._mono_frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            self._apply_raw_input_gain(self._mono_frame, mono=True)
            ref_frame = self._fetch_reference_frame()
            try:
                processed, _ = self._pipelines[0].process(self._mono_frame, far_end_ref=ref_frame)
            except TypeError:
                processed, _ = self._pipelines[0].process(self._mono_frame)
            self._frames_since_commit += 1
            self._apply_input_gain(processed, mono=True)
            self._background_audio.mix_into(processed, mono=True, mic_frame=processed, bus_id=self._bus_id)
            if (
                self._sidetone_monitor is not None
                and self._sidetone_monitor.is_enabled
                and self._bus_id == self._sidetone_source_bus
            ):
                self._sidetone_monitor.push_frame(processed, mono=True)
            self._apply_output_gain(processed, mono=True)
            if self.output_rate != self._target_rate:
                self._mono_resampler_output[:self._frame_samples, 0] = processed
                resampled = self._mono_output_resampler.process(
                    self._mono_resampler_output[:self._frame_samples, :],
                    self._48k_to_output,
                    out=self._mono_output_resampler_output,
                )
                resampled_rows = resampled.shape[0]
                native = self._mono_output_resampler_output[:resampled_rows, 0]
            else:
                native = processed
            reserved = self.output_queue.reserve_write()
            if reserved.shape[0] >= native.shape[0]:
                reserved[: native.shape[0], 0] = native
                if self.output_channels > 1:
                    reserved[: native.shape[0], 1:] = reserved[: native.shape[0], :1]
                self.output_queue.commit_write(native.shape[0])
            else:
                # Output queue backpressure: drop the rendered output frame
                self._dropped_frames += 1
            self._mono_accum_head = (self._mono_accum_head + self._frame_samples) % self._mono_accum_capacity
            self._mono_accum_length -= self._frame_samples

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > self._max_process_ms:
            self._max_process_ms = elapsed_ms

    def _process_multi(self, chunk: np.ndarray, chunk_rows: int) -> None:
        t0 = time.perf_counter()
        incoming = chunk[:chunk_rows, :self.channels]
        if self.input_rate != self._target_rate:
            resampled = self._input_resampler.process(incoming, self._input_to_48k, out=self._multi_resampler_output)
            resampled_rows = resampled.shape[0]
            samples = self._multi_resampler_output[:resampled_rows, :]
        else:
            samples = incoming

        length = samples.shape[0]
        write_index = (self._multi_accum_head + self._multi_accum_length) % self._multi_accum_capacity
        first_write = min(length, self._multi_accum_capacity - write_index)
        np.copyto(self._multi_accum[write_index:write_index + first_write, :], samples[:first_write, :])
        if first_write < length:
            np.copyto(self._multi_accum[:length - first_write], samples[first_write:])
        self._multi_accum_length += length

        while self._multi_accum_length >= self._frame_samples:
            read_index = self._multi_accum_head
            first_copy = min(self._frame_samples, self._multi_accum_capacity - read_index)
            np.copyto(self._multi_frame[:first_copy, :], self._multi_accum[read_index:read_index + first_copy, :])
            if first_copy < self._frame_samples:
                np.copyto(self._multi_frame[first_copy:], self._multi_accum[:self._frame_samples - first_copy, :])

            np.nan_to_num(self._multi_frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            self._apply_raw_input_gain(self._multi_frame, mono=False)
            ref_frame = self._fetch_reference_frame()
            processed = self._multi_processed
            probability_sum, probability_count = 0.0, 0
            for channel in range(self.channels):
                np.copyto(self._multi_channel_scratch, self._multi_frame[:, channel])
                try:
                    processed[:, channel], probability = self._pipelines[channel].process(
                        self._multi_channel_scratch, far_end_ref=ref_frame, apply_vad_gate=False
                    )
                except TypeError:
                    processed[:, channel], probability = self._pipelines[channel].process(
                        self._multi_channel_scratch, apply_vad_gate=False
                    )
                if probability is not None:
                    probability_sum += probability
                    probability_count += 1
            self._frames_since_commit += 1
            if self.vad_gate_enabled and probability_count:
                average_probability = probability_sum / probability_count
                if average_probability < self.vad_threshold:
                    processed.fill(0.0)
            self._apply_input_gain(processed, mono=False)
            self._background_audio.mix_into(processed, mono=False, mic_frame=processed, bus_id=self._bus_id)
            if (
                self._sidetone_monitor is not None
                and self._sidetone_monitor.is_enabled
                and self._bus_id == self._sidetone_source_bus
            ):
                self._sidetone_monitor.push_frame(processed, mono=False)
            self._apply_output_gain(processed, mono=False)
            if self.output_rate != self._target_rate:
                resampled = self._output_resampler.process(processed, self._48k_to_output, out=self._multi_resampler_output)
                resampled_rows = resampled.shape[0]
                native = self._multi_resampler_output[:resampled_rows, :]
            else:
                native = processed
            reserved = self.output_queue.reserve_write()
            if reserved.shape[0] >= native.shape[0]:
                reserved[: native.shape[0], :self.channels] = native
                if self.output_channels > self.channels:
                    reserved[: native.shape[0], self.channels:] = reserved[: native.shape[0], :1]
                self.output_queue.commit_write(native.shape[0])
            else:
                # Output queue backpressure: drop the rendered output frame
                self._dropped_frames += 1
            self._multi_accum_head = (self._multi_accum_head + self._frame_samples) % self._multi_accum_capacity
            self._multi_accum_length -= self._frame_samples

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

    def toggle_feature(self, path: str) -> None:
        """Toggle a UI-exposed boolean setting and publish it to DSP immediately.
        
        Note: Used by the legacy CLI interface. GUI toggle actions mutate settings
        via ConfigBridge -> ConfigManager.set() -> _apply_config_change().
        """
        if path.startswith("dsp."):
            target_path = f"buses.{self._bus_id}.{path}"
        else:
            target_path = path
        keys = target_path.split(".")
        self._config.set(target_path, not self._config.get(*keys))
        if target_path in (
            f"buses.{self._bus_id}.dsp.rnnoise_enabled",
            f"buses.{self._bus_id}.dsp.deepfilter_enabled",
        ):
            self.reset_state()

    def adjust_raw_input_gain(self, delta: float) -> None:
        min_val = self._config.get("engine", "raw_input_gain_min", default=0.0)
        max_val = self._config.get("engine", "raw_input_gain_max", default=2.0)
        self.raw_input_gain = min(max_val, max(min_val, self.raw_input_gain + delta))
        self._config.set(f"buses.{self._bus_id}.engine.raw_input_gain", self.raw_input_gain)

    def adjust_input_gain(self, delta: float) -> None:
        self.input_gain = min(
            self._config.get("engine", "input_gain_max", default=2.0),
            max(self._config.get("engine", "input_gain_min", default=0.0), self.input_gain + delta),
        )
        self._config.set(f"buses.{self._bus_id}.engine.input_gain", self.input_gain)

    def adjust_output_gain(self, delta: float) -> None:
        self.output_gain = min(
            self._config.get("engine", "output_gain_max", default=2.0),
            max(self._config.get("engine", "output_gain_min", default=0.0), self.output_gain + delta),
        )
        self._config.set(f"buses.{self._bus_id}.engine.output_gain", self.output_gain)

    def load_background_audio(self, path: str) -> None:
        """Queue a background-music file for asynchronous decode and
        playback. Non-blocking; safe to call from the UI thread."""
        self._background_audio.enqueue_file(path)

    def stop_background_audio(self) -> None:
        self._background_audio.stop()

    @property
    def background_audio_status(self) -> str:
        if self._background_audio.is_playing:
            return self._background_audio.current_path or "Playing"
        return "OFF"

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
            try:
                old_stream.stop()
            except Exception:
                pass
            try:
                old_stream.close()
            except Exception:
                pass
        self.reset_state()

    def stop(self) -> None:
        self._stopped = True
        self._loopback_token += 1
        self.running.clear()
        self.input_queue.wake()
        self._config.unsubscribe(self._apply_config_change)
        self.worker.join(timeout=2.0)
        self._stop_loopback_stream()
        self._background_audio.unregister_bus(self._bus_id)
        if self._input_stream is not None:
            try:
                self._input_stream.stop()
            except Exception:
                pass
            try:
                self._input_stream.close()
            except Exception:
                pass
            self._input_stream = None
        for pipeline in self._pipelines:
            pipeline.release()
            if self._vst3_manager is not None:
                flt = pipeline.filters_by_id.get("vst3")
                if flt is not None:
                    self._vst3_manager.unregister_filter(flt)
        if self._owns_background_audio:
            self._background_audio.close()

    @property
    def background_audio(self) -> BackgroundAudioController:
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


# Compatibility for integrations that imported the previous monolithic class.
AudioController = AudioEngine
