"""Application context and root dependency container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from utils.logger import get_logger

if TYPE_CHECKING:
    from core.auxiliary.controller import BackgroundAudioController
    from core.device_manager import AudioDeviceManager
    from core.routing import AudioRoutingMatrix
    from core.sidetone import SidetoneMonitor
    from core.system_watch import SystemWatchService
    from utils.config import ConfigManager

_logger = get_logger(__name__)


@dataclass
class AppContext:
    """Holds root domain services and singletons for explicit dependency wiring."""

    config: ConfigManager
    device_manager: AudioDeviceManager
    routing_matrix: AudioRoutingMatrix
    background_audio: BackgroundAudioController
    sidetone_monitor: SidetoneMonitor
    system_watch: SystemWatchService | None = None
    _closed: bool = False

    def close(self) -> None:
        """Tear down all managed root domain services in clean reverse order."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.system_watch is not None:
                self.system_watch.stop()
        except Exception as exc:
            _logger.warning("Error stopping system watch service: %s", exc)
        try:
            self.background_audio.close()
        except Exception as exc:
            _logger.warning("Error closing background audio controller: %s", exc)
        try:
            self.routing_matrix.close()
        except Exception as exc:
            _logger.warning("Error closing routing matrix: %s", exc)
        try:
            self.sidetone_monitor.close()
        except Exception as exc:
            _logger.warning("Error closing sidetone monitor: %s", exc)
        try:
            self.device_manager.close()
        except Exception as exc:
            _logger.warning("Error closing audio device manager: %s", exc)
        try:
            self.config.close()
        except Exception as exc:
            _logger.warning("Error closing configuration manager: %s", exc)
