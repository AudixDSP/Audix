"""Thread-safe Qt signal adapter for SystemWatchService.

SystemWatchService subscribers may fire from the background scheduler thread.
This bridge converts those callbacks into queued Qt signals so that all connected
widget slots execute safely on the main GUI thread, preserving Qt's single-threaded
invariant. Widgets receive the current snapshot immediately on connect via replay.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from PyQt6 import sip
from PyQt6.QtCore import QObject, pyqtSignal

from core.system_watch.models import (
    WATCHER_AUDIO_DEVICES,
    WATCHER_AUDIO_SESSIONS,
    AudioDeviceItem,
    AudioSessionItem,
    ChangeSet,
)
from utils.logger import get_logger

if TYPE_CHECKING:
    from core.system_watch.service import SystemWatchService

_logger = get_logger(__name__)


class SystemWatchBridge(QObject):
    """Translates SystemWatchService notifications into Qt-safe signals."""

    devices_changed = pyqtSignal(object)
    sessions_changed = pyqtSignal(object)

    def __init__(
        self,
        watch_service: SystemWatchService | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._watch_service = watch_service
        self._closed = False
        self._device_sub = None
        self._session_sub = None

        self._current_devices: dict[str, AudioDeviceItem] = {}
        self._current_sessions: dict[str, AudioSessionItem] = {}

        if self._watch_service is not None:
            try:
                self._device_sub = self._watch_service.subscribe(
                    WATCHER_AUDIO_DEVICES,
                    self._on_devices_notification,
                    replay=True,
                )
            except Exception as exc:
                _logger.warning("Failed subscribing to audio devices watcher: %s", exc)

            try:
                self._session_sub = self._watch_service.subscribe(
                    WATCHER_AUDIO_SESSIONS,
                    self._on_sessions_notification,
                    replay=True,
                )
            except Exception as exc:
                _logger.warning("Failed subscribing to audio sessions watcher: %s", exc)

    def _on_devices_notification(self, changeset: ChangeSet[AudioDeviceItem]) -> None:
        """Callback from background watch scheduler thread."""
        if self._closed or sip.isdeleted(self):
            return
        self._current_devices = dict(changeset.current)
        self.devices_changed.emit(changeset)

    def _on_sessions_notification(self, changeset: ChangeSet[AudioSessionItem]) -> None:
        """Callback from background watch scheduler thread."""
        if self._closed or sip.isdeleted(self):
            return
        self._current_sessions = dict(changeset.current)
        self.sessions_changed.emit(changeset)

    @property
    def devices(self) -> Mapping[str, AudioDeviceItem]:
        """Current immutable mapping of endpoint_id -> AudioDeviceItem."""
        return self._current_devices

    @property
    def sessions(self) -> Mapping[str, AudioSessionItem]:
        """Current immutable mapping of process_name -> AudioSessionItem."""
        return self._current_sessions

    @property
    def input_devices(self) -> list[AudioDeviceItem]:
        """List of active input audio endpoints."""
        return [d for d in self._current_devices.values() if d.is_input and d.state == "active"]

    @property
    def output_devices(self) -> list[AudioDeviceItem]:
        """List of active output audio endpoints."""
        return [d for d in self._current_devices.values() if d.is_output and d.state == "active"]

    @property
    def loopback_devices(self) -> list[AudioDeviceItem]:
        """List of active loopback and speaker reference endpoints."""
        return [d for d in self._current_devices.values() if d.is_loopback and d.state == "active"]

    @property
    def default_input_device(self) -> AudioDeviceItem | None:
        """Default system input endpoint, or None."""
        for d in self._current_devices.values():
            if d.is_default_input and d.state == "active":
                return d
        inputs = self.input_devices
        return inputs[0] if inputs else None

    @property
    def default_output_device(self) -> AudioDeviceItem | None:
        """Default system output endpoint, or None."""
        for d in self._current_devices.values():
            if d.is_default_output and d.state == "active":
                return d
        outputs = self.output_devices
        return outputs[0] if outputs else None

    def request_refresh(self, key: str) -> None:
        """Request accelerated refresh for a watcher."""
        if self._watch_service is not None:
            self._watch_service.request_refresh(key)

    def close(self) -> None:
        """Tear down subscriptions."""
        self._closed = True
        if self._device_sub is not None:
            try:
                self._device_sub.unsubscribe()
            except (OSError, RuntimeError) as exc:
                _logger.debug("Error unsubscribing device watch: %s", exc)
            self._device_sub = None
        if self._session_sub is not None:
            try:
                self._session_sub.unsubscribe()
            except (OSError, RuntimeError) as exc:
                _logger.debug("Error unsubscribing session watch: %s", exc)
            self._session_sub = None
