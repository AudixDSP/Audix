"""Core processing thread, hardware callbacks, and output-bus routing."""
from __future__ import annotations

import threading
import queue
import time

import numpy as np

from core.buffer import BoundedFrameQueue
from core.background_audio import BackgroundAudioController
from core.device_mgr import AudioDeviceManager
from core.sidetone import SidetoneMonitor
from dsp.filters import DeepFilterNet, RNNoiseFilter
from dsp.pipeline import DSPPipeline
from utils.logger import get_logger
from utils.resampler import StreamingResampler


class AudioEngine:
    """Owns audio transport; DSP remains isolated in :class:`DSPPipeline`."""

    def __init__(
        self,
        stream_config: dict,
        config,
        background_audio: BackgroundAudioController | None = None,
        vst3_manager=None,
        bus_id: str | None = None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._config = config
        self._vst3_manager = vst3_manager
        self.input_channels, self.output_channels = stream_config["in_channels"], stream_config["out_channels"]
        self.channels = min(self.input_channels, self.output_channels)
        self.input_rate, self.output_rate = float(stream_config["input_rate"]), float(stream_config["output_rate"])
        self.input_block, self.output_block = stream_config["input_block"], stream_config["output_block"]
        self._target_rate = config.get("audio", "target_rate")
        self._frame_samples = self._target_rate * config.get("audio", "frame_ms") // 1000
        self._worker_poll_timeout = config.get("audio", "worker_poll_timeout_ms") / 1000
        self._clip_min = config.get("audio", "output_clip_min")
        self._clip_max = config.get("audio", "output_clip_max")
        self.raw_input_gain = self.last_raw_input_gain = float(config.get("engine", "raw_input_gain", default=1.0))
        self.input_gain = self.last_input_gain = float(config.get("engine", "input_gain", default=1.0))
        self.output_gain = float(config.get("engine", "output_gain", default=1.0))
        self.mic_muted = bool(config.get("engine", "mic_muted", default=False))
        self.force_mono = config.get("engine", "force_mono")
        # Pre-allocated ramp scratch space for canonical Tier-2 frames.
        self._frame_ramp_positions = np.arange(self._frame_samples, dtype=np.float32)
        self._raw_input_gain_ramp = np.empty((self._frame_samples,), dtype=np.float32)
        self._input_gain_ramp = np.empty((self._frame_samples,), dtype=np.float32)

        # Multi-bus pipeline registry: each bus maintains independent channel pipelines
        self._bus_pipelines: dict[str, list[DSPPipeline]] = {}
        self._is_dedicated_bus = (bus_id is not None)
        self._bus_id = str(bus_id) if bus_id is not None else str(config.get("active_bus", default="bus_1"))
        self._active_bus_id = self._bus_id

        # Instantiate pipelines for all registered buses to support dynamic inspection and hot-swapping
        buses = config.get("buses", default={})
        if not buses or not isinstance(buses, dict):
            buses = {self._bus_id: {"name": "Primary Bus"}}

        for b_id in buses.keys():
            self._create_bus_pipeline(b_id)

        if self._bus_id not in self._bus_pipelines:
            self._create_bus_pipeline(self._bus_id)

        self._pipelines = self._bus_pipelines[self._bus_id]
        self._device_manager = AudioDeviceManager(config)
        self._sidetone_monitor = SidetoneMonitor(self._device_manager, config)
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
        converter = config.get("audio", "resampler_converter")
        self._input_resampler = StreamingResampler(self.channels or 1, converter)
        self._output_resampler = StreamingResampler(self.channels or 1, converter)
        self._mono_input_resampler = StreamingResampler(1, converter)
        self._mono_output_resampler = StreamingResampler(1, converter)
        self._input_to_48k, self._48k_to_output = self._target_rate / self.input_rate, self.output_rate / self._target_rate
        capacity = config.get("audio", "queue_capacity")
        self.input_queue = BoundedFrameQueue(capacity, (self.input_block, self.input_channels))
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
        self._loopback_stream = None
        self._ref_rate = float(config.get("audio", "target_rate", default=48000))
        self._ref_channels = 1
        self._ref_block = self._frame_samples
        self._ref_resampler = StreamingResampler(1, converter)
        self._ref_queue = BoundedFrameQueue(capacity, (self._ref_block, self._ref_channels))
        max_resampled_ref = int(np.ceil(self._ref_block * 2.0))
        self._ref_accum_capacity = self._frame_samples + max_resampled_ref + 32
        self._ref_accum = np.zeros((self._ref_accum_capacity,), dtype=np.float32)
        self._ref_accum_head = 0
        self._ref_accum_length = 0
        self._ref_frame = np.zeros((self._frame_samples,), dtype=np.float32)
        max_ref_sz = max(self._ref_block, self._frame_samples)
        self._ref_mono_convert = np.zeros((max_ref_sz,), dtype=np.float32)
        self._ref_resampler_input = np.zeros((max_ref_sz, 1), dtype=np.float32)
        self._ref_resampler_output = np.zeros((self._max_resampler_capacity, 1), dtype=np.float32)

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
        self._start_loopback_stream()

        self.worker = threading.Thread(target=self._processing_loop, name=f"audio-core-{self._bus_id}", daemon=True)
        config.subscribe(self._apply_config_change)
        self.worker.start()

    def _create_bus_pipeline(self, bus_id: str) -> list[DSPPipeline]:
        """Instantiate independent channel pipelines for a specific bus."""
        prefix = f"buses.{bus_id}.dsp"
        pipelines = [
            DSPPipeline.create_standard(
                1,
                self._target_rate,
                self._frame_samples,
                self._config,
                vst3_filter=self._vst3_manager.create_filter(channel=ch, frame_samples=self._frame_samples, sample_rate=self._target_rate)
                if self._vst3_manager
                else None,
                dsp_prefix=prefix,
            )
            for ch in range(max(1, self.channels))
        ]
        self._bus_pipelines[bus_id] = pipelines
        return pipelines

    def switch_active_bus(self, bus_id: str) -> None:
        """Switch real-time processing to target bus pipeline."""
        if bus_id not in self._bus_pipelines:
            self._create_bus_pipeline(bus_id)
            for p in self._bus_pipelines[bus_id]:
                p.prepare()
        self._bus_id = bus_id
        self._active_bus_id = bus_id
        self._pipelines = self._bus_pipelines[bus_id]
        self.reset_state()

    @property
    def bus_id(self) -> str:
        return self._bus_id

    @property
    def active_bus_id(self) -> str:
        return self._active_bus_id

    @property
    def bus_pipelines(self) -> dict[str, list[DSPPipeline]]:
        return self._bus_pipelines

    def prepare(self) -> None:
        """Prepare all pipelines prior to stream start."""
        for bus_pipes in self._bus_pipelines.values():
            for pipeline in bus_pipes:
                pipeline.prepare()

    def _apply_config_change(self, path: str, value) -> None:
        """Copy UI mutations into callback/DSP-owned scalar state without I/O."""
        if path == "":
            if isinstance(value, dict) and "buses" in value and isinstance(value["buses"], dict):
                for b_id in value["buses"].keys():
                    if b_id not in self._bus_pipelines:
                        pipes = self._create_bus_pipeline(b_id)
                        for p in pipes:
                            p.prepare()
            if isinstance(value, dict) and "active_bus" in value:
                act = str(value["active_bus"])
                if act != self._active_bus_id and not self._is_dedicated_bus:
                    self.switch_active_bus(act)
            if isinstance(value, dict) and "engine" in value:
                self.raw_input_gain = float(value["engine"].get("raw_input_gain", self.raw_input_gain))
                self.input_gain = float(value["engine"].get("input_gain", self.input_gain))
                self.output_gain = float(value["engine"].get("output_gain", self.output_gain))
                self.mic_muted = bool(value["engine"].get("mic_muted", self.mic_muted))
                previous_force_mono = self.force_mono
                self.force_mono = value["engine"].get("force_mono", self.force_mono)
                if self.force_mono != previous_force_mono:
                    self.reset_state()
            if isinstance(value, dict) and "background_audio" in value:
                bg_val = value["background_audio"]
                if "volume" in bg_val:
                    self._background_audio.set_volume(bg_val["volume"])
                if "monitor_volume" in bg_val:
                    self._background_audio.set_monitor_volume(float(bg_val["monitor_volume"]))
                if "monitor_enabled" in bg_val:
                    if bg_val["monitor_enabled"]:
                        self._background_audio.set_monitor_enabled(
                            True, bg_val.get("monitor_device_index")
                        )
                    else:
                        self._background_audio.set_monitor_enabled(False)
                if "ducking" in bg_val and isinstance(bg_val["ducking"], dict):
                    self._background_audio.configure_ducking(bg_val["ducking"])
                if "target_buses" in bg_val and isinstance(bg_val["target_buses"], list):
                    self._background_audio.set_target_buses(bg_val["target_buses"])
            if isinstance(value, dict) and "sidetone" in value:
                sidetone_conf = value["sidetone"]
                if "volume" in sidetone_conf:
                    self._sidetone_monitor.volume = float(sidetone_conf["volume"])
                if sidetone_conf.get("enabled", False):
                    self._sidetone_monitor.enable(sidetone_conf.get("device_index"))
                else:
                    self._sidetone_monitor.disable()
            if isinstance(value, dict) and "device" in value:
                dev_conf = value["device"]
                if "loopback_device_index" in dev_conf:
                    self._start_loopback_stream(dev_conf["loopback_device_index"])
            for bus_pipes in self._bus_pipelines.values():
                for pipeline in bus_pipes:
                    pipeline.configure(path, value)
            self.reset_state()
            return
        if path == "active_bus":
            if not self._is_dedicated_bus:
                self.switch_active_bus(str(value))
        elif path == "bus.deleted":
            del_id = str(value)
            if del_id in self._bus_pipelines:
                for p in self._bus_pipelines[del_id]:
                    p.release()
                del self._bus_pipelines[del_id]
        elif path.startswith("buses."):
            parts = path.split(".")
            b_id = parts[1]
            if b_id not in self._bus_pipelines:
                pipes = self._create_bus_pipeline(b_id)
                for p in pipes:
                    p.prepare()
            for pipeline in self._bus_pipelines[b_id]:
                pipeline.configure(path, value)
        elif path == "engine.input_gain":
            self.input_gain = float(value)
        elif path == "device.loopback_device_index":
            self._start_loopback_stream(value)
        elif path == "engine.output_gain":
            self.output_gain = float(value)
        elif path == "engine.mic_muted":
            self.mic_muted = bool(value)
        elif path == "engine.raw_input_gain":
            self.raw_input_gain = float(value)
        elif path == "engine.force_mono":
            self.force_mono = value
            self.reset_state()
        elif path == "background_audio.volume":
            self._background_audio.set_volume(value)
        elif path == "background_audio.monitor_enabled":
            if value:
                self._background_audio.set_monitor_enabled(
                    True, self._config.get("background_audio", "monitor_device_index", default=None)
                )
            else:
                self._background_audio.set_monitor_enabled(False)
        elif path == "background_audio.monitor_volume":
            self._background_audio.set_monitor_volume(float(value))
        elif path == "background_audio.ducking.enabled":
            self._background_audio.set_ducking_enabled(bool(value))
        elif path == "background_audio.ducking.threshold_db":
            self._background_audio.set_ducking_threshold(float(value))
        elif path == "background_audio.ducking.attenuation_db":
            self._background_audio.set_ducking_attenuation(float(value))
        elif path.startswith("background_audio.ducking."):
            sub = path.split(".", 2)[-1]
            self._background_audio.configure_ducking({sub: value})
        elif path == "background_audio.monitor_device_index":
            self._background_audio.set_monitor_device(value)
        elif path == "background_audio.target_buses":
            if isinstance(value, list):
                self._background_audio.set_target_buses(value)
        elif path == "sidetone.enabled":
            if value:
                self._sidetone_monitor.enable(self._config.get("sidetone", "device_index"))
            else:
                self._sidetone_monitor.disable()
        elif path == "sidetone.device_index":
            self._sidetone_monitor.set_device(value)
        elif path == "sidetone.volume":
            self._sidetone_monitor.volume = float(value)
        elif path.startswith("dsp.") or any(path.startswith(f"{p.dsp_prefix}.") for p in self._pipelines):
            for pipeline in self._pipelines:
                pipeline.configure(path, value)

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

    def reference_callback(self, indata, frames, time, status) -> None:
        """Lock-free, zero-allocation Tier-1 callback for speaker loopback frames."""
        reserved = self._ref_queue.reserve_write()
        valid_frames = min(frames, reserved.shape[0])
        if valid_frames > 0 and indata.shape[1] == reserved.shape[1]:
            reserved[:valid_frames, :] = indata[:valid_frames, :]
            self._ref_queue.commit_write(valid_frames)
        elif valid_frames > 0 and reserved.shape[1] == 1 and indata.shape[1] >= 1:
            reserved[:valid_frames, 0] = indata[:valid_frames, 0]
            self._ref_queue.commit_write(valid_frames)

    def output_callback(self, outdata, frames, time, status) -> None:
        if status:
            self._xruns += 1
        # Check if a reset was requested by the UI thread. If so, drain the output queue
        # and reset pending state. This must happen here (not in the UI thread) because
        # output_queue and _pending_* are owned by this callback and _processing_loop,
        # not by the UI thread (ARCHITECTURE.md thread-ownership invariant).
        if self._reset_output_requested.is_set():
            # Drain all pending frames from the queue to maintain consistency.
            self.output_queue.clear()
            # Reset pending-output state to empty.
            self._pending_output = None
            self._pending_length = 0
            self._pending_offset = 0
            self._reset_output_requested.clear()
        outdata.fill(0.0)
        offset = 0
        while offset < frames:
            if self._pending_output is None or self._pending_offset >= self._pending_length:
                if self.output_queue.empty():
                    break
                self._pending_output, self._pending_length = self.output_queue.reserve_read()
                self.output_queue.commit_read()
                self._pending_offset = 0
            available = self._pending_length - self._pending_offset
            count = min(frames - offset, available)
            outdata[offset:offset + count] = self._pending_output[self._pending_offset:self._pending_offset + count]
            self._pending_offset += count
            offset += count
        np.clip(outdata, self._clip_min, self._clip_max, out=outdata)

    def _processing_loop(self) -> None:
        while self.running.is_set() or not self.input_queue.empty():
            # Check if a reset was requested by the UI thread. If so, reset accumulator
            # state that is owned by this processing thread. This must happen here (not in
            # the UI thread) because _mono_accum_* and _multi_accum_* are owned by the
            # processing thread, not by the UI thread (ARCHITECTURE.md thread-ownership
            # invariant).
            if self._reset_requested.is_set():
                self._mono_accum_head = 0
                self._mono_accum_length = 0
                self._multi_accum_head = 0
                self._multi_accum_length = 0
                self._input_resampler.reset()
                self._output_resampler.reset()
                self._mono_input_resampler.reset()
                self._mono_output_resampler.reset()
                self._ref_accum_head = 0
                self._ref_accum_length = 0
                self._ref_queue.clear()
                self._ref_resampler.reset()
                # Reset all pipeline filter state (delay lines, history arrays,
                # etc.) on the Tier-2 thread that owns them, per §4.1.
                for bus_pipes in self._bus_pipelines.values():
                    for pipeline in bus_pipes:
                        pipeline.reset()
                self._background_audio.reset_ducking()
                self._reset_requested.clear()
                # Signal the output callback to perform its part of the reset.
                self._reset_output_requested.set()
            try:
                # Live-edge catch-up guarantee (§4.3 / §5):
                # If the input queue has accumulated backlog (e.g. from an OS spike, filter load, or GC pause),
                # drop stale frames so the pipeline remains strictly locked to real-time live input (< 30ms latency).
                while self.input_queue.size > 2:
                    try:
                        self.input_queue.get_nowait()
                        self._dropped_frames += 1
                    except queue.Empty:
                        break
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
        return self._loopback_stream

    def _start_loopback_stream(self, device_index=None) -> None:
        """Start the speaker loopback reference stream if available."""
        self._stop_loopback_stream()
        try:
            stream = self._device_manager.create_loopback_stream(
                device_index=device_index,
                callback=self.reference_callback,
            )
            if stream is not None:
                self._loopback_stream = stream
                self._ref_rate = float(stream.samplerate)
                self._ref_channels = int(stream.channels)
                self._ref_block = int(stream.blocksize)
                capacity = self._config.get("audio", "queue_capacity", default=8)
                self._ref_queue = BoundedFrameQueue(capacity, (self._ref_block, self._ref_channels))
                max_resampled_ref = int(np.ceil(self._ref_block * max(self._target_rate / max(self._ref_rate, 1.0), 1.0)))
                self._ref_accum_capacity = self._frame_samples + max_resampled_ref + 32
                self._ref_accum = np.zeros((self._ref_accum_capacity,), dtype=np.float32)
                self._ref_accum_head = 0
                self._ref_accum_length = 0
                max_ref_sz = max(self._ref_block, self._frame_samples)
                self._ref_mono_convert = np.zeros((max_ref_sz,), dtype=np.float32)
                self._ref_resampler_input = np.zeros((max_ref_sz, 1), dtype=np.float32)
                stream.start()
                self._logger.info(
                    "WASAPI Loopback reference stream started (rate=%d, ch=%d, block=%d)",
                    int(self._ref_rate), self._ref_channels, self._ref_block,
                )
        except Exception as exc:
            self._logger.warning("Could not start WASAPI loopback reference stream: %s", exc)
            self._loopback_stream = None

    def _stop_loopback_stream(self) -> None:
        if self._loopback_stream is not None:
            try:
                self._loopback_stream.stop()
            except Exception:
                pass
            try:
                self._loopback_stream.close()
            except Exception:
                pass
            self._loopback_stream = None
        self._ref_queue.clear()
        self._ref_accum_head = 0
        self._ref_accum_length = 0

    def _fetch_reference_frame(self) -> np.ndarray:
        """Fetch next 48kHz canonical reference frame from loopback queue.

        Non-blocking: if queue is empty (speaker silence or stream inactive),
        returns _zero_ref_frame so DSP processing never stalls.
        Also discards older backlog to keep time-alignment fresh.
        """
        # Clock drift and latency control: discard older excess frames
        while self._ref_queue.size > 2:
            try:
                self._ref_queue.get_nowait()
            except queue.Empty:
                break

        # Drain available chunks into reference accumulator
        while not self._ref_queue.empty():
            try:
                chunk, chunk_rows = self._ref_queue.get_nowait()
            except queue.Empty:
                break
            if chunk_rows <= 0:
                continue

            # Downmix to mono if multi-channel
            if self._ref_channels == 1 or chunk.shape[1] == 1:
                ref_mono = chunk[:chunk_rows, 0]
            else:
                self._ref_mono_convert[:chunk_rows] = chunk[:chunk_rows, 0]
                for ch in range(1, min(self._ref_channels, chunk.shape[1])):
                    np.add(self._ref_mono_convert[:chunk_rows], chunk[:chunk_rows, ch], out=self._ref_mono_convert[:chunk_rows])
                self._ref_mono_convert[:chunk_rows] /= float(self._ref_channels)
                ref_mono = self._ref_mono_convert[:chunk_rows]

            # Resample to 48kHz if loopback rate != target rate
            if self._ref_rate != self._target_rate:
                self._ref_resampler_input[:chunk_rows, 0] = ref_mono
                ratio = self._target_rate / self._ref_rate
                resampled = self._ref_resampler.process(
                    self._ref_resampler_input[:chunk_rows, :],
                    ratio,
                    out=self._ref_resampler_output,
                )
                resampled_rows = resampled.shape[0]
                samples = self._ref_resampler_output[:resampled_rows, 0]
            else:
                samples = ref_mono

            # Write into accumulator ring buffer
            length = samples.shape[0]
            write_idx = (self._ref_accum_head + self._ref_accum_length) % self._ref_accum_capacity
            first_write = min(length, self._ref_accum_capacity - write_idx)
            np.copyto(self._ref_accum[write_idx:write_idx + first_write], samples[:first_write])
            if first_write < length:
                np.copyto(self._ref_accum[:length - first_write], samples[first_write:])
            self._ref_accum_length += length

        # If accumulator has at least 1 canonical frame (480 samples), extract it
        if self._ref_accum_length >= self._frame_samples:
            read_idx = self._ref_accum_head
            first_copy = min(self._frame_samples, self._ref_accum_capacity - read_idx)
            np.copyto(self._ref_frame[:first_copy], self._ref_accum[read_idx:read_idx + first_copy])
            if first_copy < self._frame_samples:
                np.copyto(self._ref_frame[first_copy:], self._ref_accum[:self._frame_samples - first_copy])
            self._ref_accum_head = (self._ref_accum_head + self._frame_samples) % self._ref_accum_capacity
            self._ref_accum_length -= self._frame_samples
            np.nan_to_num(self._ref_frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            return self._ref_frame

        # Fallback to zero reference frame during silence or stream startup
        return self._zero_ref_frame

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
            self._apply_input_gain(processed, mono=True)
            self._background_audio.mix_into(processed, mono=True, mic_frame=processed, bus_id=self._bus_id)
            if self._sidetone_monitor.is_enabled:
                self._sidetone_monitor.push_frame(processed, mono=True)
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
            if self.vad_gate_enabled and probability_count:
                average_probability = probability_sum / probability_count
                if average_probability < self.vad_threshold:
                    processed.fill(0.0)
            self._apply_input_gain(processed, mono=False)
            self._background_audio.mix_into(processed, mono=False, mic_frame=processed, bus_id=self._bus_id)
            if self._sidetone_monitor.is_enabled:
                self._sidetone_monitor.push_frame(processed, mono=False)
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
        # The processing thread will reset pipelines, accumulators, and resamplers,
        # then set _reset_output_requested. The output callback clears both flags.

    def toggle_feature(self, path: str) -> None:
        """Toggle a UI-exposed boolean setting and publish it to DSP immediately.
        
        Note: Used by the legacy CLI interface. GUI toggle actions mutate settings
        via ConfigBridge -> ConfigManager.set() -> _apply_config_change().
        """
        keys = path.split(".")
        self._config.set(path, not self._config.get(*keys))
        if path in ("dsp.rnnoise_enabled", "dsp.deepfilter_enabled"):
            self.reset_state()

    def adjust_raw_input_gain(self, delta: float) -> None:
        min_val = self._config.get("engine", "raw_input_gain_min", default=0.0)
        max_val = self._config.get("engine", "raw_input_gain_max", default=2.0)
        self.raw_input_gain = min(max_val, max(min_val, self.raw_input_gain + delta))
        self._config.set("engine.raw_input_gain", self.raw_input_gain)

    def adjust_input_gain(self, delta: float) -> None:
        self.input_gain = min(
            self._config.get("engine", "input_gain_max", default=2.0),
            max(self._config.get("engine", "input_gain_min", default=0.0), self.input_gain + delta),
        )
        self._config.set("engine.input_gain", self.input_gain)

    def adjust_output_gain(self, delta: float) -> None:
        self.output_gain = min(
            self._config.get("engine", "output_gain_max", default=2.0),
            max(self._config.get("engine", "output_gain_min", default=0.0), self.output_gain + delta),
        )
        self._config.set("engine.output_gain", self.output_gain)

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
    def sidetone_monitor(self) -> SidetoneMonitor:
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
        self.running.clear()
        self.worker.join(timeout=2.0)
        self._config.unsubscribe(self._apply_config_change)
        self._stop_loopback_stream()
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
        for bus_pipes in self._bus_pipelines.values():
            for pipeline in bus_pipes:
                pipeline.release()
        if self._owns_background_audio:
            self._background_audio.close()
        self._sidetone_monitor.close()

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


# Compatibility for integrations that imported the previous monolithic class.
AudioController = AudioEngine
