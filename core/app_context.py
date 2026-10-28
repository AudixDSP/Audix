"""Application context and root dependency container."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.background_audio import BackgroundAudioController
    from core.device_mgr import AudioDeviceManager
    from core.sidetone import SidetoneMonitor
    from utils.config import ConfigManager


@dataclass
class AppContext:
    """Holds root domain services and singletons for explicit dependency wiring."""

    config: ConfigManager
    device_manager: AudioDeviceManager
    background_audio: BackgroundAudioController
    sidetone_monitor: SidetoneMonitor
    _closed: bool = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        """Tear down all managed root domain services in clean reverse order."""
        try:
            self.background_audio.close()
        except Exception:
            pass
        try:
            self.sidetone_monitor.close()
        except Exception:
            pass
        try:
            self.device_manager.close()
        except Exception:
            pass
        try:
            self.config.close()
        except Exception:
            pass
