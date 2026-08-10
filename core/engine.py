"""Core processing thread, hardware callbacks, and output-bus routing."""
from __future__ import annotations

import threading
import queue

import numpy as np

from core.buffer import BoundedFrameQueue
from dsp.filters import RNNoiseFilter
from dsp.pipeline import DSPPipeline
from utils.resampler import FRAME_SAMPLES, TARGET_RATE, StreamingResampler


class AudioEngine:
    """Owns audio transport; DSP remains isolated in :class:`DSPPipeline`."""

    def __init__(self, in_channels: int, out_channels: int, input_rate: float, output_rate: float,
                 input_block: int, output_block: int) -> None:
        self.input_channels, self.output_channels = in_channels, out_channels
        self.channels = min(in_channels, out_channels)
        self.input_rate, self.output_rate = float(input_rate), float(output_rate)
        self.input_block, self.output_block = input_block, output_block
        self._control_lock = threading.Lock()
        self.volume = self.last_volume = 1.0
        self.force_mono = False
        # The output stream has a fixed block size, so gain-ramp scratch space is
        # allocated once at boot rather than in the callback.
        self._ramp_positions = np.arange(output_block, dtype=np.float32)
        self._volume_ramp = np.empty((output_block, 1), dtype=np.float32)
        # Each channel has independent RNNoise state; each pipeline remains an extensible chain.
        self._pipelines = [DSPPipeline([RNNoiseFilter()]) for _ in range(max(1, self.channels))]
        self._input_resampler = StreamingResampler(self.channels or 1)
        self._output_resampler = StreamingResampler(self.channels or 1)
        self._mono_input_resampler = StreamingResampler(1)
        self._mono_output_resampler = StreamingResampler(1)
        self._input_to_48k, self._48k_to_output = TARGET_RATE / self.input_rate, self.output_rate / TARGET_RATE
        self.input_queue: BoundedFrameQueue[np.ndarray | None] = BoundedFrameQueue()
        self.output_queue: BoundedFrameQueue[np.ndarray] = BoundedFrameQueue()
        self._mono_buffer = np.zeros(0, dtype=np.float32)
        self._multi_buffer = np.zeros((0, self.channels), dtype=np.float32)
        self._pending_output: np.ndarray | None = None
        self._pending_offset = 0
        self.running = threading.Event()
        self.running.set()
        self.worker = threading.Thread(target=self._processing_loop, name="audio-core", daemon=True)
        self.worker.start()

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
        elif volume != 1.0:
            outdata *= volume
        np.clip(outdata, -1.0, 1.0, out=outdata)

    def _processing_loop(self) -> None:
        while self.running.is_set() or not self.input_queue.empty():
            try:
                chunk = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if chunk is None:
                break
            with self._control_lock:
                mono = self.force_mono or self.input_channels == 1 or self.output_channels == 1
            if mono:
                self._process_mono(chunk)
            else:
                self._process_multi(chunk)

    def _process_mono(self, chunk: np.ndarray) -> None:
        mono = chunk[:, 0] if self.input_channels == 1 else np.mean(chunk, axis=1, dtype=np.float32)
        samples = self._mono_input_resampler.process(mono[:, None], self._input_to_48k)[:, 0] if self.input_rate != TARGET_RATE else mono
        self._mono_buffer = np.concatenate((self._mono_buffer, samples))
        while self._mono_buffer.shape[0] >= FRAME_SAMPLES:
            frame, self._mono_buffer = self._mono_buffer[:FRAME_SAMPLES], self._mono_buffer[FRAME_SAMPLES:]
            processed, _ = self._pipelines[0].process(frame)
            native = self._mono_output_resampler.process(processed[:, None], self._48k_to_output)[:, 0] if self.output_rate != TARGET_RATE else processed
            self.output_queue.put_latest(np.broadcast_to(native[:, None], (native.shape[0], self.output_channels)).astype(np.float32))

    def _process_multi(self, chunk: np.ndarray) -> None:
        incoming = chunk[:, :self.channels]
        samples = self._input_resampler.process(incoming, self._input_to_48k) if self.input_rate != TARGET_RATE else incoming
        self._multi_buffer = np.concatenate((self._multi_buffer, samples), axis=0)
        while self._multi_buffer.shape[0] >= FRAME_SAMPLES:
            frame, self._multi_buffer = self._multi_buffer[:FRAME_SAMPLES], self._multi_buffer[FRAME_SAMPLES:]
            processed, probabilities = np.empty_like(frame), []
            for channel in range(self.channels):
                processed[:, channel], channel_probabilities = self._pipelines[channel].process(
                    frame[:, channel], apply_vad_gate=False
                )
                probabilities.extend(channel_probabilities)
            if self.vad_gate_enabled and probabilities:
                average_probability = float(np.mean(probabilities))
                if average_probability < self.vad_threshold or all(value < self.vad_threshold for value in probabilities):
                    processed.fill(0.0)
            native = self._output_resampler.process(processed, self._48k_to_output) if self.output_rate != TARGET_RATE else processed
            final = np.zeros((native.shape[0], self.output_channels), dtype=np.float32)
            final[:, :self.channels] = native
            if self.output_channels > self.channels:
                final[:, self.channels:] = final[:, :1]
            self.output_queue.put_latest(final)

    @property
    def rnnoise_enabled(self) -> bool:
        return self._pipelines[0].enabled

    @property
    def vad_gate_enabled(self) -> bool:
        return self._pipelines[0].vad_gate_enabled

    @property
    def vad_threshold(self) -> float:
        return self._pipelines[0].vad_threshold

    def reset_state(self) -> None:
        for pipeline in self._pipelines:
            pipeline.reset()
        self._mono_buffer = np.zeros(0, dtype=np.float32)
        self._multi_buffer = np.zeros((0, self.channels), dtype=np.float32)
        self._pending_output, self._pending_offset = None, 0
        self.output_queue.clear()

    def toggle_rnnoise(self) -> None:
        with self._control_lock:
            enabled = not self._pipelines[0].enabled
            for pipeline in self._pipelines:
                pipeline.enabled = enabled
        self.reset_state()

    def toggle_vad_gate(self) -> None:
        with self._control_lock:
            enabled = not self._pipelines[0].vad_gate_enabled
            for pipeline in self._pipelines:
                pipeline.vad_gate_enabled = enabled

    def toggle_mono(self) -> None:
        with self._control_lock:
            self.force_mono = not self.force_mono

    def adjust_volume(self, delta: float) -> None:
        with self._control_lock:
            self.volume = max(0.0, self.volume + delta)

    def stop(self) -> None:
        self.running.clear()
        self.input_queue.put_latest(None)
        self.worker.join(timeout=2.0)
        for pipeline in self._pipelines:
            pipeline.close()


# Compatibility for integrations that imported the previous monolithic class.
AudioController = AudioEngine
