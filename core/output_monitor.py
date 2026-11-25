"""Shared base class for non-blocking audio monitoring output streams."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements/base.txt.") from exc

from core.buffer import BoundedFrameQueue, OutputQueueDrainer
from core.device_mgr import AudioDeviceManager
from utils.audio_streams import stop_and_close
from utils.logger import get_logger
from utils.resampler import StreamingResampler

if TYPE_CHECKING:
    from core.device_mgr import AudioDeviceManager


@dataclass(frozen=True)
class _OutputMonitorState:
    queue: BoundedFrameQueue
    resampler: StreamingResampler
    resampler_input: np.ndarray
    resampler_output: np.ndarray
    stream_rate: float
    stream_channels: int
    ratio_48k_to_output: float
    mono_resampler: StreamingResampler | None = None
    mono_resampler_input: np.ndarray | None = None
    mono_resampler_output: np.ndarray | None = None


class AudioOutputMonitor:
    """Base class for dedicated monitoring output streams with SPSC queue and worker thread.

    Provides:
    - Background worker thread isolating PortAudio stream open/close/hot-swap from
      Tier-1 callbacks and the UI thread.
    - Lock-free Tier-2 frame ingestion via BoundedFrameQueue + StreamingResampler
      published through an immutable state snapshot.
    - Tier-1 non-blocking output draining via OutputQueueDrainer.
    """

    def __init__(
        self,
        device_manager: AudioDeviceManager | None,
        config: Any,
        *,
        target_rate: int,
        frame_samples: int,
        initial_volume: float,
        worker_name: str,
        stream_label: str,
        enable_mono_resampler: bool = False,
        volume_max: float | None = None,
    ) -> None:
        self._logger = get_logger(type(self).__module__)
        self._device_manager = device_manager
        self._config = config
        self._target_rate = target_rate
        self._frame_samples = frame_samples
        self._stream_label = stream_label
        self._enable_mono_resampler = enable_mono_resampler
        self._volume_max = volume_max

        # Public state
        self._enabled = False
        self._active_device_index: int | None = None
        self._active_device_name: str | None = None
        self._volume: float = self._clamp_volume(initial_volume)

        # Stream & processing components
        self._stream: Any = None
        self._stream_rate: float = float(self._target_rate)
        self._stream_channels: int = 2
        self._stream_block: int = self._frame_samples
        self._48k_to_output: float = 1.0

        # Resamplers and queue (atomically published as _state snapshot for Tier-2 push)
        self._state: _OutputMonitorState | None = None
        self._queue: BoundedFrameQueue | None = None
        self._resampler: StreamingResampler | None = None
        self._mono_resampler: StreamingResampler | None = None
        self._resampler_input: np.ndarray | None = None
        self._resampler_output: np.ndarray | None = None
        self._mono_resampler_input: np.ndarray | None = None
        self._mono_resampler_output: np.ndarray | None = None

        # Output callback drainer
        self._drainer = OutputQueueDrainer()

        # Command mailbox for worker thread
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending_command: tuple[str, int | None] | None = None
        self._closing = False
        self._worker = threading.Thread(target=self._worker_loop, name=worker_name, daemon=True)
        self._worker.start()

    def _clamp_volume(self, val: float) -> float:
        vol = max(0.0, float(val))
        if self._volume_max is not None:
            vol = min(self._volume_max, vol)
        return vol

    def _get_sd(self) -> Any:
        """Return the sounddevice module (subclasses may override to bind their module ref)."""
        return sd

    @property
    def _pending_output(self) -> np.ndarray | None:
        return self._drainer.pending_output

    @_pending_output.setter
    def _pending_output(self, val: np.ndarray | None) -> None:
        self._drainer.pending_output = val

    @property
    def _pending_length(self) -> int:
        return self._drainer.pending_length

    @_pending_length.setter
    def _pending_length(self, val: int) -> None:
        self._drainer.pending_length = val

    @property
    def _pending_offset(self) -> int:
        return self._drainer.pending_offset

    @_pending_offset.setter
    def _pending_offset(self, val: int) -> None:
        self._drainer.pending_offset = val

    # ------------------------------------------------------------------
    # UI-Thread Public API (Non-blocking)
    # ------------------------------------------------------------------

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def active_device_index(self) -> int | None:
        return self._active_device_index

    @property
    def active_device_name(self) -> str | None:
        return self._active_device_name

    @property
    def volume(self) -> float:
        return self._volume

    @volume.setter
    def volume(self, val: float) -> None:
        self._volume = self._clamp_volume(val)

    def enable(self, device_index: int | None = None) -> None:
        """Enable monitoring output on the specified or default device."""
        with self._cv:
            self._pending_command = ("enable", device_index)
            self._cv.notify()

    def disable(self) -> None:
        """Disable monitoring output and stop the stream."""
        with self._cv:
            self._pending_command = ("disable", None)
            self._cv.notify()

    def set_device(self, device_index: int | None) -> None:
        """Change the monitoring output device (hot-swap while enabled)."""
        with self._cv:
            self._pending_command = ("set_device", device_index)
            self._cv.notify()

    def close(self) -> None:
        """Shut down the background worker and close streams on exit."""
        with self._cv:
            self._closing = True
            self._cv.notify()
        self._worker.join(timeout=2.0)

    # ------------------------------------------------------------------
    # Worker Thread (Device I/O & Stream Management)
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                while self._pending_command is None and not self._closing:
                    self._cv.wait()
                if self._closing:
                    break
                assert self._pending_command is not None
                command, target_device = self._pending_command
                self._pending_command = None

            if command == "enable":
                self._open_stream(target_device)
            elif command == "disable":
                self._close_stream()
            elif command == "set_device":
                self._handle_set_device(target_device)

        self._close_stream()

    def _handle_set_device(self, target_device: int | None) -> None:
        if self._enabled:
            self._open_stream(target_device)
        else:
            self._active_device_index = target_device

    def _resolve_device_index(self, target_device_index: int | None) -> int | None:
        raise NotImplementedError

    def _open_stream(self, target_device_index: int | None) -> None:
        self._close_stream()

        device_index = self._resolve_device_index(target_device_index)
        if device_index is None:
            self._logger.warning("No valid audio output device available for %s.", self._stream_label)
            self._enabled = False
            return

        sd_mod = self._get_sd()
        try:
            if isinstance(self._device_manager, AudioDeviceManager):
                device_info = self._device_manager.query_devices_safe(device_index)
            else:
                device_info = sd_mod.query_devices(device_index)
            out_channels = int(device_info["max_output_channels"])
            if out_channels <= 0:
                raise ValueError(f"Device {device_index} ({device_info.get('name')}) has no output channels.")

            if self._config is None:
                raise ValueError(f"{type(self).__name__} requires a valid ConfigManager instance.")

            channels = min(2, out_channels)
            rate = float(device_info["default_samplerate"])
            frame_ms = self._config.get("audio", "frame_ms")
            dtype = self._config.get("audio", "stream_dtype")
            latency = self._config.get("audio", "stream_latency")
            capacity = self._config.get("audio", "queue_capacity")
            converter = self._config.get("audio", "resampler_converter")
            blocksize = int(round(rate * frame_ms / 1000))

            ratio_48k_to_output = rate / self._target_rate
            queue_obj = BoundedFrameQueue(capacity, (blocksize + 16, channels))
            resampler = StreamingResampler(channels, converter)

            max_cap = int(np.ceil(max(blocksize, self._frame_samples) * max(ratio_48k_to_output, 1.0))) + 16
            resampler_input = np.empty((self._frame_samples, channels), dtype=np.float32)
            resampler_output = np.empty((max_cap, channels), dtype=np.float32)

            if self._enable_mono_resampler:
                mono_resampler: StreamingResampler | None = StreamingResampler(1, converter)
                mono_resampler_input: np.ndarray | None = np.empty((self._frame_samples, 1), dtype=np.float32)
                mono_resampler_output: np.ndarray | None = np.empty((max_cap, 1), dtype=np.float32)
            else:
                mono_resampler = None
                mono_resampler_input = None
                mono_resampler_output = None

            self._stream_rate = rate
            self._stream_channels = channels
            self._stream_block = blocksize
            self._48k_to_output = ratio_48k_to_output
            self._queue = queue_obj
            self._resampler = resampler
            self._mono_resampler = mono_resampler
            self._resampler_input = resampler_input
            self._resampler_output = resampler_output
            self._mono_resampler_input = mono_resampler_input
            self._mono_resampler_output = mono_resampler_output
            self._state = _OutputMonitorState(
                queue=queue_obj,
                resampler=resampler,
                resampler_input=resampler_input,
                resampler_output=resampler_output,
                stream_rate=rate,
                stream_channels=channels,
                ratio_48k_to_output=ratio_48k_to_output,
                mono_resampler=mono_resampler,
                mono_resampler_input=mono_resampler_input,
                mono_resampler_output=mono_resampler_output,
            )

            self._drainer.reset()

            gate_ctx = (
                self._device_manager.shared_gate()
                if isinstance(self._device_manager, AudioDeviceManager)
                else contextlib.nullcontext()
            )
            with gate_ctx:
                stream = sd_mod.OutputStream(
                    device=device_index,
                    samplerate=rate,
                    blocksize=blocksize,
                    dtype=dtype,
                    channels=channels,
                    callback=self._output_callback,
                    latency=latency,
                )
                self._stream = stream
                if self._device_manager is not None:
                    self._device_manager.register_stream(stream)
                stream.start()

            self._active_device_index = device_index
            self._active_device_name = str(device_info.get("name", f"Device {device_index}"))
            self._enabled = True
        except Exception as exc:
            self._logger.warning("Failed to start %s on device ID %s: %s", self._stream_label, device_index, exc)
            self._close_stream()
            self._enabled = False

    def _close_stream(self) -> None:
        self._enabled = False
        self._state = None
        stream = self._stream
        self._stream = None
        if stream is not None:
            stop_and_close(stream, name=self._stream_label)
            if self._device_manager is not None:
                self._device_manager.unregister_stream(stream)
        self._queue = None
        self._resampler = None
        self._mono_resampler = None
        self._drainer.reset()

    # ------------------------------------------------------------------
    # Tier-2 Audio Frame Tap (Non-blocking)
    # ------------------------------------------------------------------

    def _enqueue_frame(self, frame: np.ndarray, *, mono: bool = False) -> None:
        """Resample (if needed) and push a 48kHz audio frame into the SPSC queue."""
        state = self._state
        if not self._enabled or self._stream is None or state is None:
            return

        try:
            in_rows = frame.shape[0]
            if in_rows == 0:
                return

            if mono and state.mono_resampler is not None:
                mono_frame = frame[:, 0] if frame.ndim > 1 else frame
                if state.stream_rate != self._target_rate:
                    assert state.mono_resampler_input is not None and state.mono_resampler_output is not None
                    state.mono_resampler_input[:in_rows, 0] = mono_frame[:in_rows]
                    resampled = state.mono_resampler.process(
                        state.mono_resampler_input[:in_rows, :],
                        state.ratio_48k_to_output,
                        out=state.mono_resampler_output,
                    )
                    native = state.mono_resampler_output[: resampled.shape[0], 0]
                else:
                    native = mono_frame

                rows = native.shape[0]
                reserved = state.queue.reserve_write()
                if reserved.shape[0] >= rows:
                    reserved[:rows, 0] = native
                    for ch in range(1, state.stream_channels):
                        reserved[:rows, ch] = native
                    state.queue.commit_write(rows)
                return

            target_channels = state.stream_channels
            if frame.ndim == 1:
                mono_slice: np.ndarray | None = frame
                ch_count = 1
            else:
                mono_slice = None
                ch_count = frame.shape[1]

            if state.stream_rate != self._target_rate:
                if mono_slice is not None:
                    for c in range(target_channels):
                        state.resampler_input[:in_rows, c] = mono_slice
                else:
                    take_ch = min(ch_count, target_channels)
                    state.resampler_input[:in_rows, :take_ch] = frame[:, :take_ch]
                    for c in range(take_ch, target_channels):
                        state.resampler_input[:in_rows, c] = frame[:, 0]

                resampled = state.resampler.process(
                    state.resampler_input[:in_rows, :target_channels],
                    state.ratio_48k_to_output,
                    out=state.resampler_output,
                )
                native = state.resampler_output[: resampled.shape[0], :target_channels]
            else:
                if mono_slice is not None:
                    if state.resampler_input.shape[0] < in_rows:
                        return
                    for c in range(target_channels):
                        state.resampler_input[:in_rows, c] = mono_slice
                    native = state.resampler_input[:in_rows, :target_channels]
                elif ch_count == target_channels:
                    native = frame
                else:
                    if state.resampler_input.shape[0] < in_rows:
                        return
                    take_ch = min(ch_count, target_channels)
                    state.resampler_input[:in_rows, :take_ch] = frame[:, :take_ch]
                    for c in range(take_ch, target_channels):
                        state.resampler_input[:in_rows, c] = frame[:, 0]
                    native = state.resampler_input[:in_rows, :target_channels]

            rows = native.shape[0]
            reserved = state.queue.reserve_write()
            if reserved.shape[0] >= rows:
                reserved[:rows, :target_channels] = native[:rows, :target_channels]
                state.queue.commit_write(rows)
        except (ValueError, RuntimeError, IndexError):
            # Real-time audio boundary: drop frame on backpressure/format mismatch without interrupting Tier-2 thread
            pass

    # ------------------------------------------------------------------
    # Tier-1 Audio Callback Context (Non-blocking)
    # ------------------------------------------------------------------

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        self._drainer.drain(self._queue, outdata, frames, volume=self._volume)
