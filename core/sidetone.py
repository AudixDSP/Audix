"""Sidetone (monitoring) audio endpoint management and frame routing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements/base.txt.") from exc

from core.output_monitor import AudioOutputMonitor

if TYPE_CHECKING:
    from core.device_mgr import AudioDeviceManager


class SidetoneMonitor(AudioOutputMonitor):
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

    def __init__(self, device_manager: AudioDeviceManager, config: Any) -> None:
        target_rate = config.get("audio", "target_rate")
        frame_samples = target_rate * config.get("audio", "frame_ms") // 1000
        super().__init__(
            device_manager,
            config,
            target_rate=target_rate,
            frame_samples=frame_samples,
            initial_volume=float(config.get("sidetone", "volume")),
            worker_name="sidetone-worker",
            stream_label="sidetone output stream",
            enable_mono_resampler=True,
        )

        if self._config is not None:
            self._config.subscribe(self._on_config_changed)
            if bool(self._config.get("sidetone", "enabled")):
                self.enable(self._config.get("sidetone", "device_index"))

    def _get_sd(self) -> Any:
        return sd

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

    def ensure_active(self) -> None:
        """Ensure sidetone monitoring stream is actively running if enabled in config."""
        if self._config is None or not bool(self._config.get("sidetone", "enabled")):
            return
        with self._cv:
            needs_open = (not self._enabled) or (not self._is_stream_active())
        if needs_open:
            dev_idx = self._config.get("sidetone", "device_index")
            self.enable(dev_idx)

    def close(self) -> None:
        """Shut down the background worker and close streams on engine exit."""
        if self._config is not None:
            try:
                self._config.unsubscribe(self._on_config_changed)
            except Exception as exc:
                self._logger.debug("Failed unregistering sidetone config listener: %s", exc)
        super().close()

    def _handle_set_device(self, target_device: int | None) -> None:
        should_be_enabled = bool(self._config.get("sidetone", "enabled"))
        if self._enabled or should_be_enabled:
            if target_device != self._active_device_index or not self._is_stream_active():
                self._open_stream(target_device)
        else:
            self._active_device_index = target_device

    def _resolve_device_index(self, target_device_index: int | None) -> int | None:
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

        return device_index

    def push_frame(self, processed: np.ndarray, mono: bool) -> None:
        """Push a processed canonical 48kHz audio frame to the sidetone queue.

        Called exclusively by Tier-2 processing loop. Must never block.
        """
        self._enqueue_frame(processed, mono=mono)
