"""Audio devices watcher providing authoritative endpoint snapshots."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Mapping

from core.system_watch.platform.com import init_mta_com
from core.system_watch.types import AudioDeviceItem, WATCHER_AUDIO_DEVICES
from core.system_watch.watcher import Watcher
from utils.logger import get_logger

if TYPE_CHECKING:
    from core.device_mgr import AudioDeviceManager

_logger = get_logger(__name__)


class AudioDevicesWatcher(Watcher[AudioDeviceItem]):
    """Monitors system audio endpoints (inputs, outputs, loopbacks).

    On Windows, uses Core Audio IMMDeviceEnumerator for authoritative live endpoint enumeration
    that does not depend on PortAudio's cached state and never disrupts active streams.
    On non-Windows or fallback environments, queries sounddevice safely under shared gate.
    """

    def __init__(
        self,
        device_manager: AudioDeviceManager | None = None,
        base_poll_interval: float = 2.0,
    ) -> None:
        self._device_manager = device_manager
        self._base_poll_interval = max(0.5, float(base_poll_interval))

    @property
    def key(self) -> str:
        return WATCHER_AUDIO_DEVICES

    @property
    def base_poll_interval(self) -> float:
        return self._base_poll_interval

    def snapshot(self) -> Mapping[str, AudioDeviceItem]:
        """Produce an immutable mapping of endpoint_id -> AudioDeviceItem."""
        if sys.platform == "win32":
            try:
                return self._snapshot_windows()
            except Exception as exc:
                _logger.debug("Windows Core Audio snapshot failed, using fallback: %s", exc)

        return self._snapshot_fallback()

    def _snapshot_windows(self) -> Mapping[str, AudioDeviceItem]:
        init_mta_com()

        # Refresh device manager's PortAudio cache safely under shared gate in background
        if self._device_manager is not None:
            try:
                self._device_manager.refresh_device_catalog()
            except Exception as exc:
                _logger.debug("Failed refreshing PortAudio device catalog: %s", exc)

        from pycaw.constants import AudioDeviceState, EDataFlow, ERole
        from pycaw.pycaw import AudioUtilities

        dev_enum = AudioUtilities.GetDeviceEnumerator()

        def_render_id: str | None = None
        try:
            def_render = dev_enum.GetDefaultAudioEndpoint(EDataFlow.eRender.value, ERole.eConsole.value)
            if def_render is not None:
                def_render_id = def_render.GetId()
        except Exception as exc:
            _logger.debug("Failed querying default render endpoint: %s", exc)

        def_capture_id: str | None = None
        try:
            def_capture = dev_enum.GetDefaultAudioEndpoint(EDataFlow.eCapture.value, ERole.eConsole.value)
            if def_capture is not None:
                def_capture_id = def_capture.GetId()
        except Exception as exc:
            _logger.debug("Failed querying default capture endpoint: %s", exc)

        # Query all endpoints (Active, Disabled, Unplugged)
        devices = AudioUtilities.GetAllDevices(device_state=0xF)
        snapshot: dict[str, AudioDeviceItem] = {}

        for dev in devices:
            dev_id = getattr(dev, "id", None)
            if not dev_id:
                continue

            friendly_name = getattr(dev, "FriendlyName", dev_id)
            raw_state = getattr(dev, "state", None)

            state_val = getattr(raw_state, "value", raw_state)
            if state_val == AudioDeviceState.Active.value:
                state_str = "active"
            elif state_val == AudioDeviceState.Disabled.value:
                state_str = "disabled"
            elif state_val == AudioDeviceState.Unplugged.value:
                state_str = "unplugged"
            elif state_val == AudioDeviceState.NotPresent.value:
                state_str = "not_present"
            else:
                state_str = "unknown"

            flow = "eAll"
            try:
                flow = AudioUtilities.GetEndpointDataFlow(dev_id)
            except (OSError, RuntimeError) as exc:
                _logger.debug("Failed getting endpoint data flow for %s: %s", dev_id, exc)

            is_in = flow == "eCapture"
            is_out = flow == "eRender"

            norm_name = friendly_name.lower()
            is_loopback = (
                is_out
                or "loopback" in norm_name
                or "stereo mix" in norm_name
                or "what u hear" in norm_name
            )

            is_def_in = bool(def_capture_id and dev_id == def_capture_id)
            is_def_out = bool(def_render_id and dev_id == def_render_id)

            # Invariant: Never resolve PortAudio indices for endpoints that are not active.
            pa_idx = None
            if state_str == "active" and self._device_manager is not None:
                kind = "input" if is_in else "output"
                pa_idx = self._device_manager.resolve_portaudio_index(
                    friendly_name, kind=kind, allow_reinit=False
                )

            item = AudioDeviceItem(
                id=dev_id,
                name=friendly_name,
                is_input=is_in,
                is_output=is_out,
                is_loopback=is_loopback,
                is_default_input=is_def_in,
                is_default_output=is_def_out,
                channels=2,
                state=state_str,
                portaudio_index=pa_idx,
            )
            snapshot[dev_id] = item

        return snapshot

    def _snapshot_fallback(self) -> Mapping[str, AudioDeviceItem]:
        """Safe fallback querying sounddevice without stream disruption."""
        snapshot: dict[str, AudioDeviceItem] = {}
        devices: list[dict[str, Any]] = []

        if self._device_manager is not None:
            try:
                self._device_manager.refresh_device_catalog()
                devices = list(self._device_manager.query_devices_safe())
            except Exception as exc:
                _logger.debug("Failed querying safe device manager devices: %s", exc)
                return snapshot
        else:
            try:
                import sounddevice as sd
                devices = list(sd.query_devices())
            except Exception as exc:
                _logger.debug("Failed querying sounddevice fallback devices: %s", exc)
                return snapshot

        default_in = None
        default_out = None
        if self._device_manager is not None:
            default_in = self._device_manager.default_input_device_index()
            default_out = self._device_manager.default_output_device_index()
        else:
            try:
                import sounddevice as sd
                def_dev = sd.default.device
                if isinstance(def_dev, (list, tuple)) and len(def_dev) >= 2:
                    default_in = def_dev[0]
                    default_out = def_dev[1]
            except (sd.PortAudioError, OSError, ValueError) as exc:
                _logger.debug("Failed querying sounddevice default devices in AudioDevicesWatcher: %s", exc)

        for idx, dev in enumerate(devices):
            name = str(dev.get("name", f"Device {idx}"))
            in_ch = int(dev.get("max_input_channels", 0))
            out_ch = int(dev.get("max_output_channels", 0))
            is_in = in_ch > 0
            is_out = out_ch > 0

            norm_name = name.lower()
            is_lb = (
                is_out
                or bool(dev.get("is_loopback", False))
                or "loopback" in norm_name
                or "stereo mix" in norm_name
                or "what u hear" in norm_name
            )

            dev_id = f"endpoint_{idx}_{name.strip().replace(' ', '_')}"
            item = AudioDeviceItem(
                id=dev_id,
                name=name,
                is_input=is_in,
                is_output=is_out,
                is_loopback=is_lb,
                is_default_input=(idx == default_in),
                is_default_output=(idx == default_out),
                channels=max(in_ch, out_ch, 1),
                state="active",
                portaudio_index=idx,
            )
            snapshot[dev_id] = item

        return snapshot
