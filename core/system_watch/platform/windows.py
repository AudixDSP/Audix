"""Windows Core Audio and WASAPI platform wake hint provider.

Uses Core Audio IMMNotificationClient for hardware endpoint events and
IAudioSessionNotification for dynamic application session events.
All COM, pycaw, and comtypes imports are strictly contained in this module.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from core.system_watch.models import WATCHER_AUDIO_DEVICES, WATCHER_AUDIO_SESSIONS
from core.system_watch.platform.base import PlatformWakeHintProvider
from utils.logger import get_logger

if TYPE_CHECKING:
    from core.system_watch.service import SystemWatchService

_logger = get_logger(__name__)


class WindowsWakeHintProvider(PlatformWakeHintProvider):
    """Listens for Windows MMDevice and WASAPI AudioSession events on a dedicated MTA thread."""

    def __init__(self) -> None:
        self._service: SystemWatchService | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self, service: SystemWatchService) -> None:
        """Start listening for Windows Core Audio and session notifications."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._service = service
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._com_listener_loop,
            name="system-watch-windows-hints",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop listening and cleanly unregister all COM notification callbacks."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            self._thread = None
        self._service = None

    def _com_listener_loop(self) -> None:
        """Dedicated COM thread executing in Multi-Threaded Apartment (MTA)."""
        import comtypes
        from comtypes import COMObject

        com_initialized = False
        try:
            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            com_initialized = True
        except OSError as exc:
            # 0x80010106: RPC_E_CHANGED_MODE means COM is already initialized on this thread.
            # Proceed with the existing apartment model without calling CoUninitialize.
            if getattr(exc, "winerror", None) not in (-2147417850, 0x80010106):
                _logger.debug("Failed CoInitializeEx in Windows wake hint listener: %s", exc)
                return
        except Exception as exc:
            _logger.debug("Failed CoInitializeEx in Windows wake hint listener: %s", exc)
            return

        service = self._service
        if service is None:
            if com_initialized:
                try:
                    comtypes.CoUninitialize()
                except (OSError, RuntimeError) as exc:
                    _logger.debug("Error during CoUninitialize: %s", exc)
            return

        dev_enum = None
        dev_client = None
        session_mgr = None
        session_client = None

        try:
            from pycaw.api.audiopolicy import IAudioSessionNotification
            from pycaw.api.mmdeviceapi import IMMNotificationClient
            from pycaw.pycaw import AudioUtilities

            # --- 1. Audio Endpoint Notifications (IMMNotificationClient) ---
            class _DeviceNotificationClient(COMObject):
                _com_interfaces_ = [IMMNotificationClient]

                def OnDeviceStateChanged(self, dev_id: str, new_state: int) -> int:
                    if service is not None:
                        service.request_refresh(WATCHER_AUDIO_DEVICES)
                    return 0

                def OnDeviceAdded(self, dev_id: str) -> int:
                    if service is not None:
                        service.request_refresh(WATCHER_AUDIO_DEVICES)
                    return 0

                def OnDeviceRemoved(self, dev_id: str) -> int:
                    if service is not None:
                        service.request_refresh(WATCHER_AUDIO_DEVICES)
                    return 0

                def OnDefaultDeviceChanged(self, flow: int, role: int, dev_id: str) -> int:
                    if service is not None:
                        service.request_refresh(WATCHER_AUDIO_DEVICES)
                    return 0

                def OnPropertyValueChanged(self, dev_id: str, key: Any) -> int:
                    if service is not None:
                        service.request_refresh(WATCHER_AUDIO_DEVICES)
                    return 0

            try:
                dev_enum: Any = AudioUtilities.GetDeviceEnumerator()
                dev_client = _DeviceNotificationClient()
                dev_enum.RegisterEndpointNotificationCallback(dev_client)
            except Exception as exc:
                _logger.debug("Could not register IMMNotificationClient wake hints: %s", exc)
                dev_enum = None
                dev_client = None

            # --- 2. Audio Session Notifications (IAudioSessionNotification) ---
            class _SessionNotificationClient(COMObject):
                _com_interfaces_ = [IAudioSessionNotification]

                def OnSessionCreated(self, _new_session: Any) -> int:
                    if service is not None:
                        service.request_refresh(WATCHER_AUDIO_SESSIONS)
                    return 0

            try:
                session_mgr = AudioUtilities.GetAudioSessionManager()
                if session_mgr is not None:
                    session_client = _SessionNotificationClient()
                    session_mgr.RegisterSessionNotification(session_client)
            except Exception as exc:
                _logger.debug("Could not register IAudioSessionNotification wake hints: %s", exc)
                session_mgr = None
                session_client = None

            # Wait until signaled to stop
            self._stop_event.wait()

        except Exception as exc:
            _logger.debug("Error in Windows wake hint listener loop: %s", exc)
        finally:
            if dev_enum is not None and dev_client is not None:
                try:
                    dev_enum.UnregisterEndpointNotificationCallback(dev_client)
                except Exception as exc:
                    _logger.debug("Error unregistering endpoint notification callback: %s", exc)
            if session_mgr is not None and session_client is not None:
                try:
                    session_mgr.UnregisterSessionNotification(session_client)
                except Exception as exc:
                    _logger.debug("Error unregistering session notification callback: %s", exc)

            dev_enum = None
            dev_client = None
            session_mgr = None
            session_client = None

            if com_initialized:
                try:
                    comtypes.CoUninitialize()
                except Exception as exc:
                    _logger.debug("Error uninitializing COM: %s", exc)
