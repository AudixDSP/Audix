"""Local audio monitoring stream for background media playback."""
from __future__ import annotations

import queue
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements.txt.") from exc

from core.buffer import BoundedFrameQueue
from utils.logger import get_logger
from utils.resampler import StreamingResampler

if TYPE_CHECKING:
    from core.background_audio import BackgroundAudioController
    from core.device_mgr import AudioDeviceManager


class MediaMonitor:
    """Dedicated monitoring output stream for listening to background media locally.

    Architecture & Guarantees:
    - Dedicated worker thread: Stream creation, closure, and device query run on
      a background worker thread, ensuring neither Tier-1 callbacks nor the UI thread
      are ever blocked.
    - Tier-2 non-blocking push: When the audio engine is actively mixing audio,
      push_frame() feeds a lock-free BoundedFrameQueue. Drops safely on backpressure.
    - Standalone preview: When the audio engine is stopped, the output callback can
      directly pull frames from the BackgroundAudioController so users can preview
      and listen to music without running the microphone DSP engine.
    - Independent volume: Local playback loudness is independently adjustable from
      the stream/broadcast mix volume.
    """

    def __init__(
        self,
        device_manager: AudioDeviceManager | None = None,
        config=None,
        controller: BackgroundAudioController | None = None,
        target_rate: int = 48000,
        channels: int = 2,
    ) -> None:
        self._logger = get_logger(__name__)
        self._device_manager = device_manager
        self._config = config
        self._controller = controller
        self._target_rate = target_rate
        self._channels = max(1, channels)

        frame_ms = 10
        if config is not None:
            try:
                frame_ms = config.get("audio", "frame_ms", default=10)
            except Exception:
                pass
        self._frame_samples = self._target_rate * frame_ms // 1000

        # Public state
        self._enabled = False
        self._active_device_index: int | None = None
        self._active_device_name: str | None = None

        vol = 1.0
        if config is not None:
            try:
                vol = float(config.get("background_audio", "monitor_volume", default=1.0))
            except Exception:
                pass
        self._volume: float = max(0.0, min(2.0, vol))

        # Stream & processing components
        self._stream: sd.OutputStream | None = None
        self._stream_rate: float = float(self._target_rate)
        self._stream_channels: int = 2
        self._stream_block: int = self._frame_samples
        self._48k_to_output: float = 1.0

        # Resamplers and queue
        self._queue: BoundedFrameQueue | None = None
        self._resampler: StreamingResampler | None = None
        self._resampler_input: np.ndarray | None = None
        self._resampler_output: np.ndarray | None = None

        # Output callback scratch
        self._pending_output: np.ndarray | None = None
        self._pending_length: int = 0
        self._pending_offset: int = 0

        # Command mailbox for worker thread
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending_command: tuple[str, int | None] | None = None
        self._closing = False
        self._worker = threading.Thread(target=self._worker_loop, name="media-monitor-worker", daemon=True)
        self._worker.start()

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
        self._volume = max(0.0, min(2.0, float(val)))

    def set_controller(self, controller: BackgroundAudioController) -> None:
        self._controller = controller

    def set_config(self, config) -> None:
        self._config = config

    def set_device_manager(self, dm: AudioDeviceManager) -> None:
        self._device_manager = dm

    def enable(self, device_index: int | None = None) -> None:
        """Enable local media monitoring on the specified or default device."""
        with self._cv:
            self._pending_command = ("enable", device_index)
            self._cv.notify()

    def disable(self) -> None:
        """Disable local media monitoring and stop output stream."""
        with self._cv:
            self._pending_command = ("disable", None)
            self._cv.notify()

    def set_device(self, device_index: int | None) -> None:
        """Change output device (hot-swap while enabled)."""
        with self._cv:
            self._pending_command = ("set_device", device_index)
            self._cv.notify()

    def close(self) -> None:
        """Shut down the background worker and close stream on application exit."""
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
                if self._pending_command is None and self._closing:
                    self._close_stream()
                    return
                command, target_device = self._pending_command
                self._pending_command = None

            if self._closing:
                self._close_stream()
                return

            if command == "enable":
                self._open_stream(target_device)
            elif command == "disable":
                self._close_stream()
            elif command == "set_device":
                if self._enabled:
                    self._open_stream(target_device)
                else:
                    self._active_device_index = target_device

    def _open_stream(self, target_device_index: int | None) -> None:
        self._close_stream()

        device_index = target_device_index
        if device_index is None and self._config is not None:
            try:
                device_index = self._config.get("background_audio", "monitor_device_index")
            except Exception:
                pass
        if device_index is None and self._config is not None:
            try:
                device_index = self._config.get("sidetone", "device_index")
            except Exception:
                pass
        if device_index is None and self._device_manager is not None:
            try:
                device_index = self._device_manager.default_output_device_index()
            except Exception:
                pass
        if device_index is None:
            try:
                default_dev = sd.default.device
                if (
                    isinstance(default_dev, (list, tuple))
                    and len(default_dev) > 1
                    and default_dev[1] is not None
                    and default_dev[1] >= 0
                ):
                    device_index = int(default_dev[1])
            except Exception:
                pass
        if device_index is None:
            try:
                device_info = sd.query_devices(kind="output")
                if device_info:
                    default_name = device_info.get("name", "")
                    for idx, dev in enumerate(sd.query_devices()):
                        if dev["name"] == default_name and dev["max_output_channels"] > 0:
                            device_index = idx
                            break
            except Exception:
                pass

        if device_index is None:
            self._logger.warning("No valid audio output device available for media monitoring.")
            self._enabled = False
            return

        try:
            device_info = sd.query_devices(device_index)
            out_channels = int(device_info["max_output_channels"])
            if out_channels <= 0:
                raise ValueError(f"Device {device_index} ({device_info.get('name')}) has no output channels.")

            channels = min(2, out_channels)
            rate = float(device_info["default_samplerate"])
            frame_ms = 10
            if self._config is not None:
                try:
                    frame_ms = self._config.get("audio", "frame_ms", default=10)
                except Exception:
                    pass
            blocksize = int(round(rate * frame_ms / 1000))
            dtype = "float32"
            latency = "low"
            if self._config is not None:
                try:
                    dtype = self._config.get("audio", "stream_dtype", default="float32")
                    latency = self._config.get("audio", "stream_latency", default="low")
                except Exception:
                    pass

            self._stream_rate = rate
            self._stream_channels = channels
            self._stream_block = blocksize
            self._48k_to_output = rate / self._target_rate

            capacity = 64
            if self._config is not None:
                try:
                    capacity = self._config.get("audio", "queue_capacity", default=64)
                except Exception:
                    pass
            self._queue = BoundedFrameQueue(capacity, (blocksize, channels))

            converter = "sinc_fastest"
            if self._config is not None:
                try:
                    converter = self._config.get("audio", "resampler_converter", default="sinc_fastest")
                except Exception:
                    pass
            self._resampler = StreamingResampler(channels, converter)

            max_cap = int(np.ceil(max(blocksize, self._frame_samples) * max(self._48k_to_output, 1.0))) + 16
            self._resampler_input = np.empty((self._frame_samples, channels), dtype=np.float32)
            self._resampler_output = np.empty((max_cap, channels), dtype=np.float32)

            self._pending_output = None
            self._pending_length = 0
            self._pending_offset = 0

            stream = sd.OutputStream(
                device=device_index,
                samplerate=rate,
                blocksize=blocksize,
                dtype=dtype,
                channels=channels,
                callback=self._output_callback,
                latency=latency,
            )
            stream.start()
            self._stream = stream
            self._active_device_index = device_index
            self._active_device_name = str(device_info.get("name", f"Device {device_index}"))
            self._enabled = True
            self._logger.info(
                f"Media monitor active on '{self._active_device_name}' (ID {device_index}, {rate:.0f}Hz, {channels}ch)"
            )
        except Exception as exc:
            self._logger.warning(f"Failed to start media monitor on device ID {device_index}: {exc}")
            self._close_stream()
            self._enabled = False

    def _close_stream(self) -> None:
        self._enabled = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if self._queue is not None:
            self._queue.clear()
        self._pending_output = None
        self._pending_length = 0
        self._pending_offset = 0
        if self._resampler is not None:
            self._resampler.reset()

    # ------------------------------------------------------------------
    # Tier-2 Audio Frame Tap (Non-blocking)
    # ------------------------------------------------------------------

    def push_frame(self, frame: np.ndarray) -> None:
        """Push a 48kHz media audio frame to the monitoring queue.

        Called exclusively by Tier-2 audio thread. Must never block.
        """
        if not self._enabled or self._stream is None or self._queue is None:
            return

        try:
            in_rows = frame.shape[0]
            if in_rows == 0:
                return

            if frame.ndim == 1:
                ch_count = 1
                mono_slice = frame
            else:
                ch_count = frame.shape[1]
                mono_slice = None

            target_channels = self._stream_channels

            if self._stream_rate != self._target_rate:
                if self._resampler_input is None or self._resampler_output is None or self._resampler is None:
                    return
                if mono_slice is not None:
                    for c in range(target_channels):
                        self._resampler_input[:in_rows, c] = mono_slice
                else:
                    take_ch = min(ch_count, target_channels)
                    self._resampler_input[:in_rows, :take_ch] = frame[:, :take_ch]
                    if target_channels > take_ch:
                        for c in range(take_ch, target_channels):
                            self._resampler_input[:in_rows, c] = frame[:, 0]

                resampled = self._resampler.process(
                    self._resampler_input[:in_rows, :target_channels],
                    self._48k_to_output,
                    out=self._resampler_output,
                )
                resampled_rows = resampled.shape[0]
                native = self._resampler_output[:resampled_rows, :target_channels]
            else:
                if mono_slice is not None:
                    native = np.empty((in_rows, target_channels), dtype=np.float32)
                    for c in range(target_channels):
                        native[:, c] = mono_slice
                else:
                    if ch_count == target_channels:
                        native = frame
                    else:
                        take_ch = min(ch_count, target_channels)
                        native = np.empty((in_rows, target_channels), dtype=np.float32)
                        native[:, :take_ch] = frame[:, :take_ch]
                        if target_channels > take_ch:
                            for c in range(take_ch, target_channels):
                                native[:, c] = frame[:, 0]

            rows = native.shape[0]
            reserved = self._queue.reserve_write()
            if reserved.shape[0] >= rows:
                reserved[:rows, :target_channels] = native[:rows, :target_channels]
                self._queue.commit_write(rows)
        except Exception:
            # Drop frame on error / backpressure without interrupting audio thread
            pass

    # ------------------------------------------------------------------
    # Tier-1 Audio Callback Context (Non-blocking)
    # ------------------------------------------------------------------

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        outdata.fill(0.0)
        if not self._enabled:
            return

        has_queued_audio = self._queue is not None and not self._queue.empty()

        offset = 0
        if self._queue is not None:
            while offset < frames:
                if self._pending_output is None or self._pending_offset >= self._pending_length:
                    if self._queue.empty():
                        break
                    try:
                        self._pending_output, self._pending_length = self._queue.reserve_read()
                        self._queue.commit_read()
                        self._pending_offset = 0
                    except queue.Empty:
                        break
                available = self._pending_length - self._pending_offset
                count = min(frames - offset, available)
                if self._volume != 1.0:
                    outdata[offset:offset + count] = (
                        self._pending_output[self._pending_offset:self._pending_offset + count] * self._volume
                    )
                else:
                    outdata[offset:offset + count] = (
                        self._pending_output[self._pending_offset:self._pending_offset + count]
                    )
                self._pending_offset += count
                offset += count

        # If audio frames were drained from the engine queue, clip and return
        if offset > 0 or has_queued_audio:
            np.clip(outdata, -1.0, 1.0, out=outdata)
            return

        # Standalone playback mode: engine is stopped, fetch chunk directly from controller
        if self._controller is not None and not self._controller.is_active_in_engine:
            try:
                # Target request size considering sample-rate conversion
                req_samples = int(np.ceil(frames / max(self._48k_to_output, 0.001)))
                chunk = self._controller.get_monitor_chunk(req_samples)
                if chunk is not None and chunk.shape[0] > 0:
                    target_ch = outdata.shape[1]
                    if self._stream_rate != self._target_rate and self._resampler is not None:
                        if chunk.ndim == 1:
                            c_exp = np.repeat(chunk[:, np.newaxis], target_ch, axis=1)
                        else:
                            c_exp = chunk
                        resampled = self._resampler.process(c_exp, self._48k_to_output)
                        chunk = resampled

                    rows = min(frames, chunk.shape[0])
                    vol = self._volume
                    if chunk.ndim == 1:
                        for ch in range(target_ch):
                            outdata[:rows, ch] = chunk[:rows] * vol
                    else:
                        take_ch = min(chunk.shape[1], target_ch)
                        outdata[:rows, :take_ch] = chunk[:rows, :take_ch] * vol
                        if target_ch > take_ch:
                            for ch in range(take_ch, target_ch):
                                outdata[:rows, ch] = chunk[:rows, 0] * vol
            except Exception:
                pass

        np.clip(outdata, -1.0, 1.0, out=outdata)
