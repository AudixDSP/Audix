"""Qt adapter bridge for EngineLifecycle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

from core.engine_lifecycle import EngineLifecycle, default_engine_factory


class EngineController(QObject):
    """Thin QObject wrapper exposing Qt signals emitted from EngineLifecycle callbacks.

    All callbacks run on the background 'engine-lifecycle' worker thread.
    Emitting Qt signals across threads uses Qt QueuedConnection automatically,
    safely delivering signals onto the Qt UI thread without blocking or business logic.
    """

    started = pyqtSignal(str)  # bus_id
    failed = pyqtSignal(str, str)  # bus_id, error_message
    stopped = pyqtSignal(str)  # bus_id

    def __init__(
        self,
        config: Any,
        device_manager: Any,
        background_audio: Any = None,
        sidetone_monitor: Any = None,
        engine_factory: Callable[..., Any] = default_engine_factory,
        watch_service: Any = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._lifecycle = EngineLifecycle(
            config=config,
            device_manager=device_manager,
            background_audio=background_audio,
            sidetone_monitor=sidetone_monitor,
            engine_factory=engine_factory,
            on_started=self.started.emit,
            on_failed=self.failed.emit,
            on_stopped=self.stopped.emit,
            watch_service=watch_service,
        )

    @property
    def lifecycle(self) -> EngineLifecycle:
        return self._lifecycle

    def get_engine(self, bus_id: str) -> Any | None:
        return self._lifecycle.get_engine(bus_id)

    def get_monitor(self, bus_id: str) -> Any | None:
        return self._lifecycle.get_monitor(bus_id)

    def get_in_stream(self, bus_id: str) -> Any | None:
        return self._lifecycle.get_in_stream(bus_id)

    def get_out_stream(self, bus_id: str) -> Any | None:
        return self._lifecycle.get_out_stream(bus_id)

    def running_bus_ids(self) -> list[str]:
        return self._lifecycle.running_bus_ids()

    def is_bus_running(self, bus_id: str) -> bool:
        return self._lifecycle.is_bus_running(bus_id)

    def start(
        self,
        bus_id: str,
        input_dev: int,
        output_dev: int,
        vst3_manager: Any = None,
    ) -> None:
        self._lifecycle.start(bus_id, input_dev, output_dev, vst3_manager=vst3_manager)

    def stop(
        self,
        bus_id: str,
        wait: bool = False,
        timeout: float = 3.0,
    ) -> bool:
        return self._lifecycle.stop(bus_id, wait=wait, timeout=timeout)

    def stop_all(
        self,
        wait: bool = False,
        timeout: float = 5.0,
    ) -> bool:
        return self._lifecycle.stop_all(wait=wait, timeout=timeout)

    def close(self, wait: bool = True, timeout: float = 5.0) -> None:
        self._lifecycle.close(wait=wait, timeout=timeout)
