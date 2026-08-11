"""Core processing thread, hardware callbacks, and output-bus routing."""
from __future__ import annotations

import threading
import queue

import numpy as np

from core.buffer import BoundedFrameQueue
from dsp.filters import RNNoiseFilter
from dsp.pipeline import DSPPipeline
from utils.resampler import StreamingResampler


class AudioEngine:
    """Owns audio transport; DSP remains isolated in :class:`DSPPipeline`."""

    def __init__(self, stream_config: dict, config) -> None:
        self._config = config
        self.input_channels, self.output_channels = stream_config["in_channels"], stream_config["out_channels"]
        self.channels = min(self.input_channels, self.output_channels)
        self.input_rate, self.output_rate = float(stream_config["input_rate"]), float(stream_config["output_rate"])
        self.input_block, self.output_block = stream_config["input_block"], stream_config["output_block"]
        self._target_rate = config.get("audio", "target_rate")
        self._frame_samples = self._target_rate * config.get("audio", "frame_ms") // 1000
        self._worker_poll_timeout = config.get("audio", "worker_poll_timeout_ms") / 1000
        self._clip_min = config.get("audio", "output_clip_min")
        self._clip_max = config.get("audio", "output_clip_max")
        self.volume = self.last_volume = config.get("engine", "volume")
        self.force_mono = config.get("engine", "force_mono")
        # The output stream has a fixed block size, so gain-ramp scratch space is
        # allocated once at boot rather than in the callback.
        self._ramp_positions = np.arange(self.output_block, dtype=np.float32)
        self._volume_ramp = np.empty((self.output_block, 1), dtype=np.float32)
        # Each channel has independent RNNoise state; each pipeline remains an extensible chain.
        self._pipelines = [DSPPipeline.create_standard(
            1, self._target_rate, self._frame_samples, config,
            RNNoiseFilter(self._frame_samples, config.get("dsp", "rnnoise_enabled"))
        ) for _ in range(max(1, self.channels))]
        converter = config.get("audio", "resampler_converter")
        self._input_resampler = StreamingResampler(self.channels or 1, converter)
        self._output_resampler = StreamingResampler(self.channels or 1, converter)
        self._mono_input_resampler = StreamingResampler(1, converter)
        self._mono_output_resampler = StreamingResampler(1, converter)
        self._input_to_48k, self._48k_to_output = self._target_rate / self.input_rate, self.output_rate / self._target_rate
        capacity = config.get("audio", "queue_capacity")
        self.input_queue: BoundedFrameQueue[np.ndarray | None] = BoundedFrameQueue(capacity)
        self.output_queue: BoundedFrameQueue[np.ndarray] = BoundedFrameQueue(capacity)
        self._mono_buffer = np.zeros(0, dtype=np.float32)
        self._multi_buffer = np.zeros((0, self.channels), dtype=np.float32)
        self._pending_output: np.ndarray | None = None
        self._pending_offset = 0
        self.running = threading.Event()
        self.running.set()
        self.worker = threading.Thread(target=self._processing_loop, name="audio-core", daemon=True)
        config.subscribe(self._apply_config_change)
        self.worker.start()

    def _apply_config_change(self, path: str, value) -> None:
        """Copy UI mutations into callback/DSP-owned scalar state without I/O."""
        if path == "":
            if isinstance(value, dict) and "engine" in value:
                self.volume = value["engine"].get("volume", self.volume)
                self.force_mono = value["engine"].get("force_mono", self.force_mono)
            for pipeline in self._pipelines:
                pipeline.on_config_changed(path, value)
            return
        if path == "engine.volume":
            self.volume = value
        elif path == "engine.force_mono":
            self.force_mono = value
        elif path.startswith("dsp."):
            for pipeline in self._pipelines:
                pipeline.on_config_changed(path, value)

    # The callbacks only transfer audio to/from bounded queues; they never run DSP.
    def input_callback(self, indata, frames, time, status) -> None:
        # sounddevice reuses `indata`, so the ownership transfer requires this copy.
        self.input_queue.put_latest(indata.copy())

    def output_callback(self, outdata, frames, time, status) -> None:
        outdata.fill(0.0)
        offset = 0
        while offset < frames:
            if self._pending_output is None or self._pending_offset >= self._pending_output.shape[0]:
                try:
                    self._pending_output = self.output_queue.get_nowait()
                    self._pending_offset = 0
                except queue.Empty:  # Underrun is deliberately non-fatal in a callback.
                    break
            available = self._pending_output.shape[0] - self._pending_offset
            count = min(frames - offset, available)
            outdata[offset:offset + count] = self._pending_output[self._pending_offset:self._pending_offset + count]
            self._pending_offset += count
            offset += count
        # CPython scalar assignment is atomic; do not acquire a UI-shared lock
        # from the hardware callback.
        volume = self.volume
        if self.last_volume != volume:
            if 1 < frames <= self.output_block:
                ramp = self._volume_ramp[:frames, 0]
                np.multiply(self._ramp_positions[:frames], (volume - self.last_volume) / (frames - 1), out=ramp)
                np.add(ramp, self.last_volume, out=ramp)
                outdata *= self._volume_ramp[:frames]
            else:
                # Nonstandard callback sizes are not expected with a fixed block
                # stream. Preserve audio rather than allocating a temporary ramp.
                outdata *= volume
            self.last_volume = volume
        elif volume != 1.0:  # Unity gain is an arithmetic identity, not a setting.
            outdata *= volume
        np.clip(outdata, self._clip_min, self._clip_max, out=outdata)

    def _processing_loop(self) -> None:
        while self.running.is_set() or not self.input_queue.empty():
            try:
                chunk = self.input_queue.get(timeout=self._worker_poll_timeout)
            except queue.Empty:
                continue
            if chunk is None:
                break
            mono = self.force_mono or self.input_channels == 1 or self.output_channels == 1
            if mono:
                self._process_mono(chunk)
            else:
                self._process_multi(chunk)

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
    def volume_step(self) -> float:
        return self._config.get("engine", "volume_step")

    def _process_mono(self, chunk: np.ndarray) -> None:
        if self.input_channels == 1:
            mono = chunk[:, 0]
        else:
            mono = np.mean(chunk, axis=1, dtype=np.float32)

        if self.input_rate != self._target_rate:
            samples = self._mono_input_resampler.process(mono[:, None], self._input_to_48k)[:, 0]
        else:
            samples = mono

        self._mono_buffer = np.concatenate((self._mono_buffer, samples)) if self._mono_buffer.size > 0 else samples
        while self._mono_buffer.shape[0] >= self._frame_samples:
            frame = self._mono_buffer[:self._frame_samples]
            self._mono_buffer = self._mono_buffer[self._frame_samples:]
            processed, _ = self._pipelines[0].process(frame)
            if self.output_rate != self._target_rate:
                native = self._mono_output_resampler.process(processed[:, None], self._48k_to_output)[:, 0]
            else:
                native = processed
            if self.output_channels == 1:
                self.output_queue.put_latest(native[:, None].astype(np.float32, copy=False))
            else:
                out_frame = np.empty((native.shape[0], self.output_channels), dtype=np.float32)
                out_frame[:, :] = native[:, None]
                self.output_queue.put_latest(out_frame)

    def _process_multi(self, chunk: np.ndarray) -> None:
        incoming = chunk[:, :self.channels]
        if self.input_rate != self._target_rate:
            samples = self._input_resampler.process(incoming, self._input_to_48k)
        else:
            samples = incoming

        self._multi_buffer = np.concatenate((self._multi_buffer, samples), axis=0) if self._multi_buffer.size > 0 else samples
        while self._multi_buffer.shape[0] >= self._frame_samples:
            frame = self._multi_buffer[:self._frame_samples]
            self._multi_buffer = self._multi_buffer[self._frame_samples:]
            processed = np.empty_like(frame)
            probability_sum, probability_count = 0.0, 0
            for channel in range(self.channels):
                processed[:, channel], probability = self._pipelines[channel].process(
                    frame[:, channel], apply_vad_gate=False
                )
                if probability is not None:
                    probability_sum += probability
                    probability_count += 1
            if self.vad_gate_enabled and probability_count:
                average_probability = probability_sum / probability_count
                if average_probability < self.vad_threshold:
                    processed.fill(0.0)
            if self.output_rate != self._target_rate:
                native = self._output_resampler.process(processed, self._48k_to_output)
            else:
                native = processed
            final = np.empty((native.shape[0], self.output_channels), dtype=np.float32)
            final[:, :self.channels] = native
            if self.output_channels > self.channels:
                final[:, self.channels:] = final[:, :1]
            self.output_queue.put_latest(final)

    def reset_state(self) -> None:
        for pipeline in self._pipelines:
            pipeline.reset()
        self._mono_buffer = np.zeros(0, dtype=np.float32)
        self._multi_buffer = np.zeros((0, self.channels), dtype=np.float32)
        self._pending_output, self._pending_offset = None, 0
        self.output_queue.clear()

    def toggle_rnnoise(self) -> None:
        enabled = not self.rnnoise_enabled
        self._config.set("dsp.rnnoise_enabled", enabled)
        self.reset_state()

    def toggle_vad_gate(self) -> None:
        self._config.set("dsp.vad_gate_enabled", not self.vad_gate_enabled)

    def toggle_mono(self) -> None:
        self._config.set("engine.force_mono", not self.force_mono)

    def toggle_feature(self, path: str) -> None:
        """Toggle a UI-exposed boolean setting and publish it to DSP immediately."""
        keys = path.split(".")
        self._config.set(path, not self._config.get(*keys))
        if path == "dsp.rnnoise_enabled":
            self.reset_state()

    def adjust_volume(self, delta: float) -> None:
        self._config.set("engine.volume", max(self._config.get("engine", "volume_min"), self.volume + delta))

    def stop(self) -> None:
        self.running.clear()
        self.input_queue.put_latest(None)
        self.worker.join(timeout=2.0)
        for pipeline in self._pipelines:
            pipeline.close()


# Compatibility for integrations that imported the previous monolithic class.
AudioController = AudioEngine
