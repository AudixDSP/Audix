"""WASAPI speaker loopback capture and AEC reference accumulation."""
from __future__ import annotations

import queue
from typing import Any, Callable, Optional
import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:
    pyaudio = None

from core.buffer import BoundedFrameQueue
from utils.audio_streams import stop_and_close
from utils.frame_accumulator import FrameAccumulator
from utils.logger import get_logger
from utils.resampler import StreamingResampler

_logger = get_logger(__name__)


class PyAudioWASAPILoopbackStream:
    """Wrapper around pyaudiowpatch WASAPI loopback input stream conforming to sounddevice Stream interface."""

    def __init__(self, pa: Any, stream: Any, samplerate: float, channels: int, blocksize: int) -> None:
        self._pa = pa
        self._stream = stream
        self.samplerate = float(samplerate)
        self.channels = int(channels)
        self.blocksize = int(blocksize)
        self._closed = False

    @property
    def active(self) -> bool:
        return not self._closed and self._stream is not None and getattr(self._stream, "is_active", lambda: True)()

    @property
    def closed(self) -> bool:
        return self._closed

    def start(self) -> None:
        if not self._closed and self._stream:
            try:
                self._stream.start_stream()
            except Exception as exc:
                _logger.warning("Error starting WASAPI loopback stream: %s", exc)

    def stop(self) -> None:
        if not self._closed and self._stream:
            try:
                self._stream.stop_stream()
            except Exception as exc:
                _logger.warning("Error stopping WASAPI loopback stream: %s", exc)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._stream:
                stop_and_close(self._stream, name="WASAPI loopback stream")
                self._stream = None
            if self._pa:
                try:
                    self._pa.terminate()
                except Exception as exc:
                    _logger.warning("Error terminating PyAudio WASAPI loopback: %s", exc)
                self._pa = None


def open_wasapi_loopback(
    device_index: int | str | None = None,
    callback: Callable[..., Any] | None = None,
    sample_rate: int | None = None,
    channels: int | None = None,
    blocksize: int | None = None,
) -> PyAudioWASAPILoopbackStream:
    """Open a non-blocking WASAPI loopback stream using pyaudiowpatch.

    Raises:
        RuntimeError: If pyaudiowpatch is not installed or available.
    """
    if pyaudio is None:
        raise RuntimeError("pyaudiowpatch is required for WASAPI loopback capture")

    p = pyaudio.PyAudio()
    try:
        wasapi_info = None
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        except Exception as exc:
            _logger.debug("Could not query paWASAPI info: %s", exc)

        loopback_devices = [dev for dev in p.get_loopback_device_info_generator()]
        target_lb = None

        if device_index is not None:
            if isinstance(device_index, int):
                for lb in loopback_devices:
                    if lb["index"] == device_index:
                        target_lb = lb
                        break
            elif isinstance(device_index, str):
                target_name = device_index.strip().lower()
                for lb in loopback_devices:
                    lb_name = lb.get("name", "").strip().lower()
                    if target_name in lb_name or lb_name.startswith(target_name) or lb_name in target_name:
                        target_lb = lb
                        break

        if target_lb is None and wasapi_info is not None:
            def_out_idx = wasapi_info.get("defaultOutputDevice")
            if def_out_idx is not None:
                try:
                    def_out = p.get_device_info_by_index(def_out_idx)
                    def_name = def_out.get("name", "").strip().lower()
                    for lb in loopback_devices:
                        if def_name in lb.get("name", "").strip().lower():
                            target_lb = lb
                            break
                except Exception as exc:
                    _logger.debug("Failed getting device info for def_out_idx %s: %s", def_out_idx, exc)

        if target_lb is None and loopback_devices:
            target_lb = loopback_devices[0]

        if target_lb is None:
            p.terminate()
            raise RuntimeError("No WASAPI loopback device available")

        rate = sample_rate or int(target_lb["defaultSampleRate"])
        chans = channels or max(1, min(2, target_lb["maxInputChannels"]))
        bs = blocksize or int(round(rate * 0.01))

        def _pa_callback(in_data, frame_count, time_info, status):
            if callback is not None and in_data:
                arr = np.frombuffer(in_data, dtype=np.float32)
                if arr.size == frame_count * chans:
                    callback(arr.reshape(frame_count, chans), frame_count, time_info, status)
                else:
                    callback(in_data, frame_count, time_info, status)
            return (None, pyaudio.paContinue)

        pa_stream = p.open(
            format=pyaudio.paFloat32,
            channels=chans,
            rate=rate,
            input=True,
            input_device_index=target_lb["index"],
            frames_per_buffer=bs,
            stream_callback=_pa_callback if callback is not None else None,
        )
        return PyAudioWASAPILoopbackStream(p, pa_stream, rate, chans, bs)
    except Exception:
        p.terminate()
        raise


class LoopbackReference:
    """Encapsulates hardware loopback stream and Tier-2 reference accumulation state."""

    def __init__(
        self,
        target_rate: int,
        frame_samples: int,
        converter: str = "sinc_fastest",
        capacity: int = 8,
        stream: Any = None,
        pa_instance: Any = None,
    ) -> None:
        self.target_rate = int(target_rate)
        self.frame_samples = int(frame_samples)
        self.converter = converter or "sinc_fastest"
        self.capacity = int(capacity)
        self.resampler = StreamingResampler(1, self.converter)
        self.frame = np.zeros((self.frame_samples,), dtype=np.float32)
        self._stream = None
        self._pa_instance = pa_instance
        if stream is not None:
            self.stream = stream
        else:
            self.rate: float = float(target_rate)
            self.channels: int = 1
            self.block: int = int(frame_samples)
            self._init_buffers()

    @property
    def stream(self) -> Any:
        return self._stream

    @stream.setter
    def stream(self, val: Any) -> None:
        self._stream = val
        if val is not None:
            self.rate = float(val.samplerate)
            self.channels = int(val.channels)
            self.block = int(val.blocksize)
            self._init_buffers()

    def _init_buffers(self) -> None:
        self.queue = BoundedFrameQueue(self.capacity, (self.block, self.channels))
        max_resampled_ref = int(np.ceil(self.block * max(self.target_rate / max(self.rate, 1.0), 1.0)))
        self._accum_capacity = max(
            self.frame_samples * (self.capacity + 2),
            (self.capacity + 2) * max_resampled_ref + 128,
        )
        self._accum = FrameAccumulator(self._accum_capacity, channels=1)
        max_ref_sz = max(self.block, self.frame_samples, 2048)
        self._mono_convert = np.zeros((max_ref_sz,), dtype=np.float32)
        self._resampler_input = np.zeros((max_ref_sz, 1), dtype=np.float32)
        resampler_output_cap = int(np.ceil(max_ref_sz * max(self.target_rate / max(self.rate, 1.0), 1.0))) + 32
        self._resampler_output = np.zeros((resampler_output_cap, 1), dtype=np.float32)

    @property
    def _accum_head(self) -> int:
        return self._accum.head

    @_accum_head.setter
    def _accum_head(self, val: int) -> None:
        self._accum.head = val

    @property
    def _accum_length(self) -> int:
        return self._accum.length

    @_accum_length.setter
    def _accum_length(self, val: int) -> None:
        self._accum.length = val

    def on_audio(self, indata: Any, frames: int, time: Any, status: Any) -> None:
        """Lock-free, zero-allocation Tier-1 callback for speaker loopback frames."""
        if isinstance(indata, (bytes, bytearray, memoryview)):
            self.push_raw_bytes(indata, frames)
            return
        reserved = self.queue.reserve_write()
        valid_frames = min(frames, reserved.shape[0])
        if valid_frames > 0 and indata.shape[1] == reserved.shape[1]:
            reserved[:valid_frames, :] = indata[:valid_frames, :]
            self.queue.commit_write(valid_frames)
        elif valid_frames > 0 and reserved.shape[1] == 1 and indata.shape[1] >= 1:
            reserved[:valid_frames, 0] = indata[:valid_frames, 0]
            self.queue.commit_write(valid_frames)

    def push_raw_bytes(self, raw_bytes: bytes | bytearray | memoryview, frames: int = 0) -> None:
        """Tier-1 zero-allocation raw byte ingestion from PyAudio loopback callback."""
        if not raw_bytes:
            return
        reserved = self.queue.reserve_write()
        expected_bytes = reserved.nbytes
        nbytes = min(len(raw_bytes), expected_bytes)
        if nbytes <= 0:
            return
        memoryview(reserved).cast("B")[:nbytes] = memoryview(raw_bytes)[:nbytes]
        frame_count = nbytes // (reserved.shape[1] * reserved.dtype.itemsize)
        if frame_count > 0:
            self.queue.commit_write(frame_count)

    def reset(self) -> None:
        """Clear queue, accumulator head/length, and reset resampler.

        Called only from the Tier-2 thread. Zero allocations.
        """
        self.queue.clear()
        self._accum.reset()
        self.resampler.reset()

    def fetch_frame(self) -> np.ndarray | None:
        """Fetch next canonical reference frame from loopback queue.

        Non-blocking. Returns canonical frame or None when not enough data.
        Discards older backlog to keep time-alignment fresh.
        Zero memory allocations and zero logging on the audio path.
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

            if samples.shape[0] >= self._accum_capacity:
                samples = samples[-self._accum_capacity:]
                self._accum.reset()

            # Discard oldest reference frames if accumulator would overflow
            while self._accum.length + samples.shape[0] > self._accum_capacity:
                if not self._accum.pop_frame(self.frame, self.frame_samples):
                    self._accum.reset()
                    break

            self._accum.push(samples)

        # Keep backlog bounded to maintain fresh time-alignment
        while self._accum.length > 2 * self.frame_samples:
            self._accum.pop_frame(self.frame, self.frame_samples)

        if self._accum.pop_frame(self.frame, self.frame_samples):
            np.nan_to_num(self.frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            return self.frame

        return None

    def close(self) -> None:
        """Safely stops and closes self._stream and terminates PyAudio instance if owned."""
        if self._stream is not None:
            stop_and_close(self._stream, name="WASAPI loopback stream")
            self._stream = None
        if self._pa_instance is not None:
            try:
                self._pa_instance.terminate()
            except (RuntimeError, OSError) as exc:
                _logger.debug("Error terminating PyAudio instance in LoopbackReference: %s", exc)
            self._pa_instance = None


_LoopbackReference = LoopbackReference

__all__ = [
    "PyAudioWASAPILoopbackStream",
    "open_wasapi_loopback",
    "LoopbackReference",
    "_LoopbackReference",
]
