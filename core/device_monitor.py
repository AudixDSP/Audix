"""Runtime audio input device recovery and failover monitor."""
from __future__ import annotations

import enum
import threading
from typing import TYPE_CHECKING

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements.txt.") from exc

from utils.logger import get_logger

if TYPE_CHECKING:
    from core.device_mgr import AudioDeviceManager
    from core.engine import AudioEngine


class DeviceState(enum.Enum):
    """Runtime device lifecycle state machine per ARCHITECTURE.md §11.1."""
    CONNECTED = "Connected"
    LOST = "Lost"
    RECONNECTING = "Reconnecting"
    FAILED = "Failed"


class InputDeviceMonitor:
    """Dedicated daemon monitor thread for input device failover and recovery.
    
    State Machine:
    Connected -> Lost (error/disconnect detected) -> Reconnecting (retry backup/original)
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
    ) -> None:
        self._logger = get_logger(__name__)
        self._device_manager = device_manager
        self._original_device_id = original_device_id
        self._stream_config = stream_config
        self._engine = engine
        self._poll_interval_s = max(0.01, poll_interval_ms / 1000.0)
        self._max_retries = max_retries

        # Query initial original device name
        try:
            device_info = sd.query_devices(original_device_id)
            self._original_device_name = str(device_info["name"])
        except Exception:
            self._original_device_name = f"Device {original_device_id}"

        self._active_device_id = original_device_id
        self._active_device_name = self._original_device_name
        self._is_using_backup = False
        self._state = DeviceState.CONNECTED
        self._retry_count = 0

        self._stream_failed = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # If engine already has an input stream, attach the finished callback
        if self._engine.input_stream is not None:
            self._attach_finished_callback(self._engine.input_stream)

    @property
    def state(self) -> DeviceState:
        return self._state

    @property
    def is_using_backup_device(self) -> bool:
        return self._is_using_backup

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

    def _attach_finished_callback(self, stream) -> None:
        if hasattr(stream, "_ptr") and stream._ptr:
            try:
                def finished_wrapper(_):
                    self.on_stream_finished()

                stream._finished_callback = sd._ffi.callback("PaStreamFinishedCallback", finished_wrapper)
                sd._check(sd._lib.Pa_SetStreamFinishedCallback(stream._ptr, stream._finished_callback))
            except Exception as exc:
                self._logger.debug(f"Could not attach finished callback to existing stream: {exc}")

    def start(self) -> None:
        if self._thread is None:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._monitor_loop, name="device-monitor", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            self._thread = None

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._stop_event.wait(timeout=self._poll_interval_s):
                break

            stream = self._engine.input_stream
            is_failed = self._stream_failed.is_set()
            if stream is not None and (stream.closed or (not stream.active and not self._stop_event.is_set())):
                is_failed = True

            if is_failed:
                self._handle_stream_failure()
            elif self._is_using_backup:
                self._check_original_device_recovery()

    def _handle_stream_failure(self) -> None:
        if self._state == DeviceState.CONNECTED:
            self._state = DeviceState.LOST
            self._logger.warning(
                f"Input device failure detected on '{self._active_device_name}' (ID {self._active_device_id}). State: LOST"
            )

        self._state = DeviceState.RECONNECTING
        self._logger.info("Attempting input device recovery / failover. State: RECONNECTING")

        if self._max_retries is not None and self._retry_count >= self._max_retries:
            self._state = DeviceState.FAILED
            self._logger.error(
                f"Input device recovery failed: retries exhausted ({self._retry_count}/{self._max_retries}). State: FAILED"
            )
            return

        new_stream, new_device_id, new_device_name = self._find_and_create_replacement_stream()
        if new_stream is not None:
            try:
                new_stream.start()
            except Exception as exc:
                self._logger.warning(f"Failed to start replacement input stream on ID {new_device_id}: {exc}")
                try:
                    new_stream.close()
                except Exception:
                    pass
                self._retry_count += 1
                if self._max_retries is not None and self._retry_count >= self._max_retries:
                    self._state = DeviceState.FAILED
                    self._logger.error(
                        f"Input device recovery failed: retries exhausted ({self._retry_count}/{self._max_retries}). State: FAILED"
                    )
                return

            self._stream_failed.clear()
            self._engine.replace_input_stream(new_stream)
            self._active_device_id = new_device_id
            self._active_device_name = new_device_name
            self._is_using_backup = (
                new_device_id != self._original_device_id
                or new_device_name != self._original_device_name
            )
            self._state = DeviceState.CONNECTED
            self._retry_count = 0
            backup_msg = " (backup device)" if self._is_using_backup else " (original device)"
            self._logger.info(
                f"Input device stream restored on '{self._active_device_name}' (ID {self._active_device_id}){backup_msg}. State: CONNECTED"
            )
        else:
            self._retry_count += 1
            if self._max_retries is not None and self._retry_count >= self._max_retries:
                self._state = DeviceState.FAILED
                self._logger.error(
                    f"Input device recovery failed: retries exhausted ({self._retry_count}/{self._max_retries}). State: FAILED"
                )

    def _find_and_create_replacement_stream(self):
        host_api_idx = self._device_manager.default_host_api_index()
        clean_inputs, _ = self._device_manager.get_clean_device_list(host_api_idx)
        if not clean_inputs:
            clean_inputs, _ = self._device_manager.get_clean_device_list(None)

        if not clean_inputs:
            return None, None, None

        # Determine default input device ID
        default_dev_idx: int | None = None
        if host_api_idx is not None:
            try:
                for api in self._device_manager.list_host_apis():
                    if api["index"] == host_api_idx:
                        default_dev_idx = api.get("default_input_device")
                        break
            except Exception:
                pass

        if default_dev_idx is None or default_dev_idx < 0:
            try:
                default_dev = sd.default.device
                if isinstance(default_dev, (list, tuple)) and len(default_dev) > 0:
                    default_dev_idx = default_dev[0]
            except Exception:
                default_dev_idx = None

        # Build candidate device list prioritizing system default, excluding currently failed device
        candidates: list[int] = []
        if default_dev_idx is not None and default_dev_idx in clean_inputs and default_dev_idx != self._active_device_id:
            candidates.append(default_dev_idx)

        for dev_id in clean_inputs:
            if dev_id != self._active_device_id and dev_id not in candidates:
                candidates.append(dev_id)

        # Try each candidate
        for cand_id in candidates:
            try:
                stream = self._device_manager.create_input_stream(
                    cand_id,
                    self._stream_config,
                    self._engine.input_callback,
                    finished_callback=self.on_stream_finished,
                )
                return stream, cand_id, clean_inputs.get(cand_id, str(cand_id))
            except Exception as exc:
                self._logger.debug(f"Candidate backup device ID {cand_id} creation failed: {exc}")
                continue

        return None, None, None

    def _check_original_device_recovery(self) -> None:
        host_api_idx = self._device_manager.default_host_api_index()
        clean_inputs, _ = self._device_manager.get_clean_device_list(host_api_idx)
        if not clean_inputs:
            clean_inputs, _ = self._device_manager.get_clean_device_list(None)

        if not clean_inputs:
            return

        target_id: int | None = None
        if self._original_device_id in clean_inputs and clean_inputs[self._original_device_id] == self._original_device_name:
            target_id = self._original_device_id
        else:
            for idx, name in clean_inputs.items():
                if name == self._original_device_name:
                    target_id = idx
                    break

        if target_id is None and self._original_device_id in clean_inputs:
            target_id = self._original_device_id

        if target_id is None:
            return

        try:
            new_stream = self._device_manager.create_input_stream(
                target_id,
                self._stream_config,
                self._engine.input_callback,
                finished_callback=self.on_stream_finished,
            )
            new_stream.start()
        except Exception as exc:
            self._logger.debug(f"Original device '{self._original_device_name}' detected but stream start failed: {exc}")
            return

        self._stream_failed.clear()
        self._engine.replace_input_stream(new_stream)
        self._active_device_id = target_id
        self._active_device_name = clean_inputs.get(target_id, self._original_device_name)
        self._original_device_id = target_id
        self._is_using_backup = False
        self._state = DeviceState.CONNECTED
        self._retry_count = 0
        self._logger.info(
            f"Original input device restored: '{self._active_device_name}' (ID {self._active_device_id}). State: CONNECTED"
        )
