"""Runtime audio input device recovery and reconnection monitor."""
from __future__ import annotations

import enum
import threading
from typing import TYPE_CHECKING, Callable

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements.txt.") from exc

from utils.audio_streams import stop_and_close
from utils.logger import get_logger

if TYPE_CHECKING:
    from core.device_mgr import AudioDeviceManager
    from core.engine import AudioEngine
    from core.system_watch import SystemWatchService


class DeviceState(enum.Enum):
    """Runtime device lifecycle state machine per ARCHITECTURE.md §11.1."""
    CONNECTED = "Connected"
    LOST = "Lost"
    RECONNECTING = "Reconnecting"
    FAILED = "Failed"


class InputDeviceMonitor:
    """Dedicated daemon monitor thread for input device recovery and reconnection.
    
    State Machine:
    Connected -> Lost (error/disconnect detected) -> Reconnecting (retry configured device)
    -> Connected (resumed) | Failed (retries exhausted)
    
    Invariants:
    - Thread isolation: runs on a dedicated daemon thread. Never blocks Tier-1 audio
      callbacks or Tier-2 DSP processing loops.
    - Failure detection: Tier-1 finished_callback flips an atomic flag only.
    - Engine reset: invokes engine.replace_input_stream() after any stream swap.
    """

    def __init__(
        self,
        device_manager: AudioDeviceManager,
        original_device_id: int,
        stream_config: dict,
        engine: AudioEngine,
        poll_interval_ms: int = 1000,
        max_retries: int | None = None,
        in_use_provider: Callable[[], set[int]] | None = None,
        watch_service: SystemWatchService | None = None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._device_manager = device_manager
        self._original_device_id = original_device_id
        self._stream_config = stream_config
        self._engine = engine
        self._poll_interval_s = max(0.01, poll_interval_ms / 1000.0)
        self._max_retries = max_retries
        self._in_use_provider = in_use_provider
        self._watch_service = watch_service
        self._watch_subscription: Any = None

        # Query initial original device name
        try:
            device_info = sd.query_devices(original_device_id)
            self._original_device_name = str(device_info["name"])
        except Exception:
            self._original_device_name = f"Device {original_device_id}"

        self._active_device_id = original_device_id
        self._active_device_name = self._original_device_name
        self._state = DeviceState.CONNECTED
        self._retry_count = 0

        self._stream_failed = threading.Event()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def state(self) -> DeviceState:
        return self._state

    @property
    def active_device_name(self) -> str:
        return self._active_device_name

    @property
    def active_device_id(self) -> int:
        return self._active_device_id

    @property
    def original_device_id(self) -> int:
        return self._original_device_id

    @property
    def original_device_name(self) -> str:
        return self._original_device_name

    def on_stream_finished(self) -> None:
        """Invoked by PortAudio/sounddevice when the stream terminates or errors (Tier-1 context).
        
        Strictly lock-free and zero-allocation: sets the failure flag only.
        """
        self._stream_failed.set()
        self._wake_event.set()

    def _on_device_topology_changed(self, changeset: Any = None) -> None:
        """Triggered when SystemWatchService detects audio device hardware changes."""
        self._wake_event.set()

    def start(self) -> None:
        if self._thread is None:
            self._stop_event.clear()
            self._wake_event.clear()
            if self._watch_service is not None:
                try:
                    from core.system_watch.types import WATCHER_AUDIO_DEVICES
                    self._watch_subscription = self._watch_service.subscribe(
                        WATCHER_AUDIO_DEVICES,
                        self._on_device_topology_changed,
                        replay=False,
                    )
                except Exception as exc:
                    self._logger.debug("Failed subscribing to audio_devices watch: %s", exc)
            self._thread = threading.Thread(target=self._monitor_loop, name="device-monitor", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._watch_subscription is not None:
            try:
                self._watch_subscription.unsubscribe()
            except Exception as exc:
                self._logger.debug("Failed unsubscribing from audio_devices watch: %s", exc)
            self._watch_subscription = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            self._thread = None

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            # In CONNECTED state: wait purely on failure/topology events (no unnecessary polling loop).
            # In LOST / RECONNECTING state: retry paced by poll_interval_s.
            timeout = self._poll_interval_s if self._state in (DeviceState.LOST, DeviceState.RECONNECTING) else None
            self._wake_event.wait(timeout=timeout)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break

            is_failed = self._stream_failed.is_set()
            if not is_failed and self._state == DeviceState.CONNECTED:
                stream = self._engine.input_stream
                if stream is not None:
                    try:
                        if stream.closed or not stream.active:
                            is_failed = True
                    except Exception:
                        is_failed = True

            if is_failed or self._state in (DeviceState.LOST, DeviceState.RECONNECTING):
                self._handle_stream_failure()

    def _handle_stream_failure(self) -> None:
        if self._state == DeviceState.CONNECTED:
            self._state = DeviceState.LOST
            self._logger.warning(
                f"Input device failure detected on '{self._active_device_name}' (ID {self._active_device_id}). State: LOST"
            )

        self._state = DeviceState.RECONNECTING
        self._logger.info(
            f"Attempting input device reconnection on '{self._original_device_name}'. State: RECONNECTING"
        )

        if self._max_retries is not None and self._retry_count >= self._max_retries:
            self._state = DeviceState.FAILED
            self._logger.error(
                f"Input device recovery failed: retries exhausted ({self._retry_count}/{self._max_retries}). State: FAILED"
            )
            return

        target_id = self._find_original_device()
        if target_id is not None:
            new_stream = None
            try:
                new_stream = self._device_manager.create_input_stream(
                    target_id,
                    self._stream_config,
                    self._engine.input_callback,
                    finished_callback=self.on_stream_finished,
                )
                new_stream.start()
            except Exception as exc:
                self._logger.warning(f"Failed to start input stream on ID {target_id}: {exc}")
                if new_stream is not None:
                    stop_and_close(new_stream, name=f"failed input stream on ID {target_id}")
                self._retry_count += 1
                if self._max_retries is not None and self._retry_count >= self._max_retries:
                    self._state = DeviceState.FAILED
                    self._logger.error(
                        f"Input device recovery failed: retries exhausted ({self._retry_count}/{self._max_retries}). State: FAILED"
                    )
                return

            self._stream_failed.clear()
            self._engine.replace_input_stream(new_stream)
            self._active_device_id = target_id
            self._original_device_id = target_id
            self._active_device_name = self._original_device_name
            self._state = DeviceState.CONNECTED
            self._retry_count = 0
            self._logger.info(
                f"Input device stream restored on '{self._active_device_name}' (ID {self._active_device_id}). State: CONNECTED"
            )
        else:
            self._retry_count += 1
            if self._max_retries is not None and self._retry_count >= self._max_retries:
                self._state = DeviceState.FAILED
                self._logger.error(
                    f"Input device recovery failed: retries exhausted ({self._retry_count}/{self._max_retries}). State: FAILED"
                )

    def _find_original_device(self) -> int | None:
        """Find the original input device ID if present in the clean device list."""
        host_api_idx = self._device_manager.default_host_api_index()
        clean_inputs, _ = self._device_manager.get_clean_device_list(host_api_idx)
        if not clean_inputs:
            clean_inputs, _ = self._device_manager.get_clean_device_list(None)

        if not clean_inputs:
            return None

        if (
            self._original_device_id in clean_inputs
            and clean_inputs[self._original_device_id] == self._original_device_name
        ):
            return self._original_device_id

        for idx, name in clean_inputs.items():
            if name == self._original_device_name:
                return idx

        if self._original_device_id in clean_inputs:
            return self._original_device_id

        return None
