"""Local audio monitoring stream for background media playback."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from core import output_monitor
from core.output_monitor import AudioOutputMonitor
from utils.constants import CANONICAL_SAMPLE_RATE

if TYPE_CHECKING:
    from core.device_manager import AudioDeviceManager


class MediaMonitor(AudioOutputMonitor):
    """Dedicated monitoring output stream for listening to background media locally.

    Architecture & Guarantees:
    - Dedicated worker thread: Stream creation, closure, and device query run on
      a background worker thread, ensuring neither Tier-1 callbacks nor the UI thread
      are ever blocked.
    - Tier-2 non-blocking push: push_frame() feeds a lock-free BoundedFrameQueue
      directly from the mixer thread. Drops safely on backpressure.
    - Independent volume: Local playback loudness is independently adjustable from
      the stream/broadcast mix volume.
    """

    def __init__(
        self,
        device_manager: AudioDeviceManager | None = None,
        config: Any = None,
        target_rate: int = CANONICAL_SAMPLE_RATE,
    ) -> None:
        if config is None:
            raise ValueError("MediaMonitor requires a valid ConfigManager instance.")

        frame_ms = config.get("audio", "frame_ms")
        vol = float(config.get("background_audio", "monitor_volume"))
        frame_samples = target_rate * frame_ms // 1000

        super().__init__(
            device_manager,
            config,
            target_rate=target_rate,
            frame_samples=frame_samples,
            initial_volume=vol,
            worker_name="media-monitor-worker",
            stream_label="media monitor output stream",
            enable_mono_resampler=False,
            volume_max=2.0,
        )

    def _resolve_device_index(self, target_device_index: int | None) -> int | None:
        device_index = target_device_index
        if device_index is None and self._config is not None:
            device_index = self._config.get("background_audio", "monitor_device_index")
        if device_index is None and self._device_manager is not None:
            device_index = self._device_manager.default_output_device_index()
        if device_index is None:
            try:
                default_dev = output_monitor.sd.default.device
                if (
                    isinstance(default_dev, (list, tuple))
                    and len(default_dev) > 1
                    and default_dev[1] is not None
                    and default_dev[1] >= 0
                ):
                    device_index = int(default_dev[1])
            except Exception as exc:
                self._logger.debug("Failed querying default output device: %s", exc)
        return device_index

    def push_frame(self, frame: np.ndarray) -> None:
        """Push a 48kHz media audio frame to the monitoring queue.

        Called exclusively by Tier-2 audio thread. Must never block.
        """
        self._enqueue_frame(frame, mono=False)

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if not self._enabled:
            outdata.fill(0.0)
            return
        super()._output_callback(outdata, frames, time_info, status)
