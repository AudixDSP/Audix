"""Sidetone (monitoring) audio endpoint management and frame routing."""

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
class _SidetoneState:
    queue: BoundedFrameQueue
    resampler: StreamingResampler
    mono_resampler: StreamingResampler
    resampler_input: np.ndarray
    resampler_output: np.ndarray
    mono_resampler_input: np.ndarray
    mono_resampler_output: np.ndarray
    stream_rate: float
    stream_channels: int
    ratio_48k_to_output: float


class SidetoneMonitor:
    """Dedicated monitoring output stream for real-time sidetone listening.

    Architecture & Threading Guarantees:
    - Lazy resolution (ARCHITECTURE.md §10): Does not open or query audio devices
      until explicitly enabled by the user.
    - Worker thread isolation (ARCHITECTURE.md §4.1): Device query and stream
      construction/destruction run on a dedicated worker thread, never blocking
      Tier-1 callbacks or the Tier-2 processing loop.
    - Tier-2 non-blocking push: push_frame() pushes canonical frames into a
      BoundedFrameQueue without waiting or blocking. Drops on backpressure.
    - Tier-1 non-blocking output: Drains the boundary queue in the output callback,
      outputting silence on underflow.
    """

    def __init__(self, device_manager: AudioDeviceManager, config) -> None:
        self._logger = get_logger(__name__)
        self._device_manager = device_manager
        self._config = config
        self._target_rate = config.get("audio", "target_rate")
        self._frame_samples = self._target_rate * config.get("audio", "frame_ms") // 1000

        # Public state
        self._enabled = False
        self._active_device_index: int | None = None
        self._active_device_name: str | None = None
        self._volume: float = float(config.get("sidetone", "volume"))

        # Stream & processing components
        self._stream: sd.OutputStream | None = None
        self._stream_rate: float = float(self._target_rate)
        self._stream_channels: int = 2
        self._stream_block: int = self._frame_samples
        self._48k_to_output: float = 1.0

        # Resamplers and queue (atomically published as _state snapshot for Tier-2 push_frame)
        self._state: _SidetoneState | None = None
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
        self._worker = threading.Thread(target=self._worker_loop, name="sidetone-worker", daemon=True)
        self._worker.start()

        if self._config is not None:
            self._config.subscribe(self._on_config_changed)
            if bool(self._config.get("sidetone", "enabled")):
                self.enable(self._config.get("sidetone", "device_index"))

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

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "sidetone.enabled":
            if bool(value):
                self.enable(self._config.get("sidetone", "device_index"))
            else:
                self.disable()
        elif path == "sidetone.device_index":
            dev_idx = int(value) if value is not None else None
            self.set_device(dev_idx)
        elif path == "sidetone.volume":
            self.volume = float(value)
        elif path == "":
            if isinstance(value, dict):
                st_conf = value.get("sidetone")
                if isinstance(st_conf, dict):
                    if "volume" in st_conf:
                        self.volume = float(st_conf["volume"])
                    dev_idx = st_conf.get("device_index")
                    dev_idx = int(dev_idx) if dev_idx is not None else None
                    if dev_idx != self._active_device_index:
                        self.set_device(dev_idx)
                    if bool(st_conf.get("enabled")):
                        self.enable(dev_idx)
                    else:
                        self.disable()

    # ------------------------------------------------------------------
    # UI-Thread Public API (Non-blocking)
    # ------------------------------------------------------------------
    def _is_stream_active(self) -> bool:
        """Check if sidetone output stream is alive and actively running."""
        stream = self._stream
        if stream is None:
            return False
        if getattr(stream, "closed", None) is True:
            return False
        try:
            active = getattr(stream, "active", True)
            if active is False:
                return False
            return True
        except Exception as exc:
            self._logger.warning("Sidetone stream health check failed (%s); treating as inactive", exc)
            return False

    @property
    def is_active_fast(self) -> bool:
        """Lock-free, PortAudio-free active check safe for Tier-2 audio thread."""
        return bool(self._enabled and self._stream is not None)

    @property
    def is_enabled(self) -> bool:
        if not self._enabled:
            return False
        return self._is_stream_active()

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
        self._volume = max(0.0, float(val))

    def ensure_active(self) -> None:
        """Ensure sidetone monitoring stream is actively running if enabled in config."""
        if self._config is None or not bool(self._config.get("sidetone", "enabled")):
            return
        with self._cv:
            needs_open = (not self._enabled) or (not self._is_stream_active())
        if needs_open:
            dev_idx = self._config.get("sidetone", "device_index")
            self.enable(dev_idx)

    def enable(self, device_index: int | None = None) -> None:
        """Enable sidetone output on the specified or default device."""
        with self._cv:
            self._pending_command = ("enable", device_index)
            self._cv.notify()

    def disable(self) -> None:
        """Disable sidetone output and stop monitoring stream."""
        with self._cv:
            self._pending_command = ("disable", None)
            self._cv.notify()

    def set_device(self, device_index: int | None) -> None:
        """Change the monitoring output device (hot-swap while enabled)."""
        with self._cv:
            self._pending_command = ("set_device", device_index)
            self._cv.notify()

    def close(self) -> None:
        """Shut down the background worker and close streams on engine exit."""
        if self._config is not None:
            try:
                self._config.unsubscribe(self._on_config_changed)
            except Exception as exc:
                self._logger.debug("Failed unregistering sidetone config listener: %s", exc)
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
                should_be_enabled = bool(self._config.get("sidetone", "enabled"))
                if self._enabled or should_be_enabled:
                    if target_device != self._active_device_index or not self._is_stream_active():
                        self._open_stream(target_device)
                else:
                    self._active_device_index = target_device

        self._close_stream()

    def _open_stream(self, target_device_index: int | None) -> None:
        self._close_stream()

        device_index = target_device_index
        if device_index is None:
            device_index = self._config.get("sidetone", "device_index")

        saved_name = self._config.get("sidetone", "saved_device_name")
        if saved_name and self._device_manager is not None:
            name_matches = False
            if device_index is not None:
                try:
                    info = self._device_manager.query_devices_safe(device_index)
                    if info.get("name") == saved_name and int(info.get("max_output_channels", 0)) > 0:
                        name_matches = True
                except Exception:
                    name_matches = False
            if not name_matches:
                try:
                    host_idx = self._device_manager.default_host_api_index()
                    _, outputs = self._device_manager.get_clean_device_list(host_idx)
                    for dev_id, dev_name in outputs.items():
                        if dev_name == saved_name:
                            device_index = dev_id
                            break
                except Exception as exc:
                    self._logger.debug("Failed resolving sidetone device by saved_name: %s", exc)

        if device_index is None and self._device_manager is not None:
            device_index = self._device_manager.default_output_device_index()

        if device_index is None:
            self._logger.warning("No default output device available for sidetone monitoring.")
            self._enabled = False
            return

        try:
            if isinstance(self._device_manager, AudioDeviceManager):
                device_info = self._device_manager.query_devices_safe(device_index)
            else:
                device_info = sd.query_devices(device_index)
            out_channels = int(device_info["max_output_channels"])
            if out_channels <= 0:
                raise ValueError(f"Device {device_index} ({device_info.get('name')}) has no output channels.")

            channels = min(2, out_channels)
            rate = float(device_info["default_samplerate"])
            frame_ms = self._config.get("audio", "frame_ms")
            blocksize = int(round(rate * frame_ms / 1000))
            dtype = self._config.get("audio", "stream_dtype")
            latency = self._config.get("audio", "stream_latency")

            ratio_48k_to_output = rate / self._target_rate
            capacity = self._config.get("audio", "queue_capacity")
            queue_obj = BoundedFrameQueue(capacity, (blocksize + 16, channels))

            converter = self._config.get("audio", "resampler_converter")
            resampler = StreamingResampler(channels, converter)
            mono_resampler = StreamingResampler(1, converter)

            max_cap = int(np.ceil(max(blocksize, self._frame_samples) * max(ratio_48k_to_output, 1.0))) + 16
            resampler_input = np.empty((self._frame_samples, channels), dtype=np.float32)
            resampler_output = np.empty((max_cap, channels), dtype=np.float32)
            mono_resampler_input = np.empty((self._frame_samples, 1), dtype=np.float32)
            mono_resampler_output = np.empty((max_cap, 1), dtype=np.float32)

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
            self._state = _SidetoneState(
                queue=queue_obj,
                resampler=resampler,
                mono_resampler=mono_resampler,
                resampler_input=resampler_input,
                resampler_output=resampler_output,
                mono_resampler_input=mono_resampler_input,
                mono_resampler_output=mono_resampler_output,
                stream_rate=rate,
                stream_channels=channels,
                ratio_48k_to_output=ratio_48k_to_output,
            )

            self._drainer.reset()

            gate_ctx = self._device_manager.shared_gate() if isinstance(self._device_manager, AudioDeviceManager) else contextlib.nullcontext()
            with gate_ctx:
                stream = sd.OutputStream(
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
            self._logger.warning(f"Failed to start sidetone monitor on device ID {device_index}: {exc}")
            self._close_stream()
            self._enabled = False

    def _close_stream(self) -> None:
        self._enabled = False
        self._state = None
        stream = self._stream
        self._stream = None
        if stream is not None:
            stop_and_close(stream, name="sidetone output stream")
            if self._device_manager is not None:
                self._device_manager.unregister_stream(stream)
        self._queue = None
        self._resampler = None
        self._mono_resampler = None
        self._drainer.reset()

    # ------------------------------------------------------------------
    # Tier-2 Audio Frame Tap (Non-blocking)
    # ------------------------------------------------------------------
    def push_frame(self, processed: np.ndarray, mono: bool) -> None:
        """Push a processed canonical 48kHz audio frame to the sidetone queue.

        Called exclusively by Tier-2 processing loop. Must never block.
        """
        state = self._state
        if not self._enabled or self._stream is None or state is None:
            return

        try:
            if mono:
                mono_frame = processed[:, 0] if processed.ndim > 1 else processed
                if state.stream_rate != self._target_rate:
                    state.mono_resampler_input[: self._frame_samples, 0] = mono_frame
                    resampled = state.mono_resampler.process(
                        state.mono_resampler_input[: self._frame_samples, :],
                        state.ratio_48k_to_output,
                        out=state.mono_resampler_output,
                    )
                    resampled_rows = resampled.shape[0]
                    native = state.mono_resampler_output[:resampled_rows, 0]
                else:
                    native = mono_frame

                rows = native.shape[0]
                reserved = state.queue.reserve_write()
                if reserved.shape[0] >= rows:
                    reserved[:rows, 0] = native
                    if state.stream_channels > 1:
                        for ch in range(1, state.stream_channels):
                            reserved[:rows, ch] = native
                    state.queue.commit_write(rows)
            else:
                in_channels = processed.shape[1] if processed.ndim > 1 else 1
                ch_count = min(in_channels, state.stream_channels)
                proc_2d = processed[:, np.newaxis] if processed.ndim == 1 else processed
                if state.stream_rate != self._target_rate:
                    state.resampler_input[: self._frame_samples, :ch_count] = proc_2d[: self._frame_samples, :ch_count]
                    resampled = state.resampler.process(
                        state.resampler_input[: self._frame_samples, :ch_count],
                        state.ratio_48k_to_output,
                        out=state.resampler_output,
                    )
                    resampled_rows = resampled.shape[0]
                    native = state.resampler_output[:resampled_rows, :ch_count]
                else:
                    native = proc_2d[:, :ch_count]

                rows = native.shape[0]
                reserved = state.queue.reserve_write()
                if reserved.shape[0] >= rows:
                    if native.ndim > 1:
                        reserved[:rows, :ch_count] = native[:, :ch_count]
                    else:
                        reserved[:rows, 0] = native
                    if state.stream_channels > ch_count:
                        for ch in range(ch_count, state.stream_channels):
                            reserved[:rows, ch] = reserved[:rows, 0]
                    state.queue.commit_write(rows)
        except (ValueError, RuntimeError, IndexError):
            # Real-time audio boundary: drop frame on backpressure/format mismatch without interrupting Tier-2 audio thread
            pass

    # ------------------------------------------------------------------
    # Tier-1 Audio Callback Context (Non-blocking)
    # ------------------------------------------------------------------
    def _output_callback(self, outdata: np.ndarray, frames: int, time, status) -> None:
        self._drainer.drain(self._queue, outdata, frames, volume=self._volume)
