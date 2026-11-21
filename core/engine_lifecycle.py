"""Audio engine lifecycle management off the UI thread.

Strictly decoupled from UI/Qt frameworks per ARCHITECTURE.md invariants.
Serializes engine start, stop, and stop-all operations on a dedicated
background thread ('engine-lifecycle') with command coalescing.
"""
from __future__ import annotations

import queue
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable

from core.device_monitor import InputDeviceMonitor
from core.engine import AudioEngine
from utils.audio_streams import stop_and_close
from utils.logger import get_logger

import sounddevice as sd


def default_engine_factory(
    bus_id: str,
    stream_config: dict,
    config: Any,
    background_audio: Any = None,
    vst3_manager: Any = None,
    sidetone_monitor: Any = None,
    device_manager: Any = None,
) -> Any:
    """Default AudioEngine factory callable."""
    return AudioEngine(
        stream_config,
        config,
        device_manager=device_manager,
        background_audio=background_audio,
        vst3_manager=vst3_manager,
        sidetone_monitor=sidetone_monitor,
        bus_id=bus_id,
    )


@dataclass
class _Command:
    kind: str  # "start", "stop", "stop_all"
    bus_id: str | None
    input_dev: int | None = None
    output_dev: int | None = None
    vst3_manager: Any = None
    completion_event: threading.Event | None = None


class EngineLifecycle:
    """Dedicated serialized worker thread managing device opening, AudioEngine construction,
    and teardown off the UI thread.
    """

    def __init__(
        self,
        config: Any,
        device_manager: Any,
        background_audio: Any = None,
        sidetone_monitor: Any = None,
        engine_factory: Callable[..., Any] = default_engine_factory,
        on_started: Callable[[str], None] | None = None,
        on_failed: Callable[[str, str], None] | None = None,
        on_stopped: Callable[[str], None] | None = None,
        watch_service: Any = None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._config = config
        self._dm = device_manager
        self._bg_audio = background_audio
        self._sidetone_monitor = sidetone_monitor
        self._engine_factory = engine_factory
        self._on_started = on_started
        self._on_failed = on_failed
        self._on_stopped = on_stopped
        self._watch_service = (
            watch_service
            if watch_service is not None
            else (background_audio.watch_service if background_audio is not None else None)
        )

        # Registries guarded by lock
        self._lock = threading.Lock()
        self._engines: dict[str, Any] = {}
        self._monitors: dict[str, Any] = {}
        self._in_streams: dict[str, Any] = {}
        self._out_streams: dict[str, Any] = {}

        # Command queue & pending coalescing
        self._queue: queue.Queue[_Command | None] = queue.Queue()
        self._pending_commands: list[_Command] = []
        self._queue_lock = threading.Lock()

        # Dedicated worker thread
        self._stopped = False
        self._worker = threading.Thread(
            target=self._run_loop,
            name="engine-lifecycle",
            daemon=True,
        )
        self._worker.start()

    # ── Thread-Safe Registry Accessors ────────────────────────────────

    def get_engine(self, bus_id: str) -> Any | None:
        with self._lock:
            return self._engines.get(bus_id)

    def get_monitor(self, bus_id: str) -> Any | None:
        with self._lock:
            return self._monitors.get(bus_id)

    def get_in_stream(self, bus_id: str) -> Any | None:
        with self._lock:
            return self._in_streams.get(bus_id)

    def get_out_stream(self, bus_id: str) -> Any | None:
        with self._lock:
            return self._out_streams.get(bus_id)

    def running_bus_ids(self) -> list[str]:
        with self._lock:
            return list(self._engines.keys())

    def is_bus_running(self, bus_id: str) -> bool:
        with self._lock:
            return bus_id in self._engines

    # ── Command Dispatchers ───────────────────────────────────────────

    def start(
        self,
        bus_id: str,
        input_dev: int,
        output_dev: int,
        vst3_manager: Any = None,
        wait: bool = False,
        timeout: float = 3.0,
    ) -> bool:
        """Enqueue a start command for the given bus. Supersedes pending commands for bus_id."""
        event = threading.Event() if wait else None
        cmd = _Command(
            kind="start",
            bus_id=str(bus_id),
            input_dev=int(input_dev),
            output_dev=int(output_dev),
            vst3_manager=vst3_manager,
            completion_event=event,
        )
        self._enqueue(cmd)
        if wait and event is not None:
            return event.wait(timeout=timeout)
        return True

    def stop(
        self,
        bus_id: str,
        wait: bool = False,
        timeout: float = 3.0,
    ) -> bool:
        """Enqueue a stop command for the given bus.

        If wait=True, blocks until stop completes or timeout expires.
        Returns True if completed within timeout, False otherwise.
        """
        event = threading.Event() if wait else None
        cmd = _Command(
            kind="stop",
            bus_id=str(bus_id),
            completion_event=event,
        )
        self._enqueue(cmd)
        if wait and event is not None:
            return event.wait(timeout=timeout)
        return True

    def stop_all(
        self,
        wait: bool = False,
        timeout: float = 5.0,
    ) -> bool:
        """Enqueue a stop_all command tearing down all running engines.

        If wait=True, blocks until all running engines are stopped or timeout expires.
        Returns True if completed within timeout, False otherwise.
        """
        event = threading.Event() if wait else None
        cmd = _Command(
            kind="stop_all",
            bus_id=None,
            completion_event=event,
        )
        self._enqueue(cmd)
        if wait and event is not None:
            return event.wait(timeout=timeout)
        return True

    def close(self, wait: bool = True, timeout: float = 5.0) -> None:
        """Shut down the lifecycle worker thread."""
        self._stopped = True
        self.stop_all(wait=wait, timeout=timeout)
        self._queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)

    # ── Queue Management & Coalescing ─────────────────────────────────

    def _enqueue(self, cmd: _Command) -> None:
        if self._stopped and cmd.kind != "stop_all":
            if cmd.completion_event is not None:
                cmd.completion_event.set()
            return
        with self._queue_lock:
            if cmd.kind in ("start", "stop") and cmd.bus_id:
                filtered: list[_Command] = []
                for p in self._pending_commands:
                    if p.bus_id == cmd.bus_id:
                        if p.completion_event is not None and cmd.completion_event is None:
                            cmd.completion_event = p.completion_event
                        elif p.completion_event is not None:
                            p.completion_event.set()
                    else:
                        filtered.append(p)
                self._pending_commands = filtered

            self._pending_commands.append(cmd)
            self._queue.put(cmd)

    # ── Worker Thread Loop ────────────────────────────────────────────

    def _run_loop(self) -> None:
        while True:
            try:
                cmd = self._queue.get()
                if cmd is None:
                    break

                with self._queue_lock:
                    if cmd not in self._pending_commands:
                        if cmd.completion_event is not None:
                            cmd.completion_event.set()
                        continue
                    self._pending_commands.remove(cmd)

                self._process_command(cmd)
            except Exception as exc:
                self._logger.error(f"Unexpected error in EngineLifecycle loop: {exc}", exc_info=True)
            finally:
                try:
                    self._queue.task_done()
                except ValueError as v_exc:
                    self._logger.debug("Queue task_done already called: %s", v_exc)

    def _process_command(self, cmd: _Command) -> None:
        try:
            if cmd.kind == "start":
                self._execute_start(cmd)
            elif cmd.kind == "stop":
                self._execute_stop(cmd.bus_id)
            elif cmd.kind == "stop_all":
                self._execute_stop_all()
        finally:
            if cmd.completion_event is not None:
                cmd.completion_event.set()

    def _execute_stop(self, bus_id: str | None) -> None:
        if not bus_id:
            return

        with self._lock:
            monitor = self._monitors.pop(bus_id, None)
            out_stream = self._out_streams.pop(bus_id, None)
            in_stream = self._in_streams.pop(bus_id, None)
            engine = self._engines.pop(bus_id, None)

        if monitor is not None:
            try:
                monitor.stop()
            except Exception as exc:
                self._logger.error(f"Error stopping monitor for bus '{bus_id}': {exc}", exc_info=True)

        if out_stream is not None:
            stop_and_close(out_stream, name=f"bus '{bus_id}' output stream")
            if self._dm is not None:
                self._dm.unregister_stream(out_stream)

        if in_stream is not None:
            stop_and_close(in_stream, name=f"bus '{bus_id}' input stream")
            if self._dm is not None:
                self._dm.unregister_stream(in_stream)

        if engine is not None:
            try:
                engine.stop()
            except Exception as exc:
                self._logger.error(f"Error stopping engine for bus '{bus_id}': {exc}", exc_info=True)

        if self._on_stopped is not None:
            try:
                self._on_stopped(bus_id)
            except Exception as cb_exc:
                self._logger.error(f"Error in on_stopped callback: {cb_exc}", exc_info=True)

    def _execute_stop_all(self) -> None:
        with self._lock:
            bus_ids = list(self._engines.keys())
        for bid in bus_ids:
            self._execute_stop(bid)

    def _resolve_devices(
        self,
        bus_id: str,
        input_dev: int | str | None,
        output_dev: int | str | None,
    ) -> tuple[int, int]:
        """Delegate input and output device resolution directly to AudioDeviceManager."""
        saved_in = self._config.get("buses", bus_id, "device", "saved_input_name")
        target_in = saved_in if saved_in else input_dev
        resolved_in = self._dm.resolve_input_device(target_in)

        saved_out = self._config.get("buses", bus_id, "device", "saved_output_name")
        target_out = saved_out if saved_out else output_dev
        resolved_out = self._dm.resolve_output_device(target_out)

        return resolved_in, resolved_out

    def _rollback_failed_start(
        self,
        bus_id: str,
        monitor: Any,
        in_stream: Any,
        out_stream: Any,
        engine: Any,
    ) -> None:
        if monitor is not None:
            try:
                monitor.stop()
            except Exception as mon_exc:
                self._logger.error("Error stopping device monitor during rollback for bus '%s': %s", bus_id, mon_exc, exc_info=True)
        if in_stream is not None:
            stop_and_close(in_stream, name=f"bus '{bus_id}' failed input stream")
            if self._dm is not None:
                self._dm.unregister_stream(in_stream)
        if out_stream is not None:
            stop_and_close(out_stream, name=f"bus '{bus_id}' failed output stream")
            if self._dm is not None:
                self._dm.unregister_stream(out_stream)
        if engine is not None:
            try:
                engine.stop()
            except Exception as eng_exc:
                self._logger.error("Error stopping engine during rollback for bus '%s': %s", bus_id, eng_exc, exc_info=True)

    def _execute_start(self, cmd: _Command) -> None:
        bus_id = str(cmd.bus_id)
        input_dev = cmd.input_dev
        output_dev = cmd.output_dev
        vst3_manager = cmd.vst3_manager

        # Start implies stopping the existing engine for that bus first
        if bus_id in self._engines or bus_id in self._in_streams or bus_id in self._out_streams:
            self._execute_stop(bus_id)

        engine = None
        monitor = None
        in_stream = None
        out_stream = None
        started_successfully = False

        try:
            # Delegate device resolution to AudioDeviceManager
            input_dev, output_dev = self._resolve_devices(bus_id, input_dev, output_dev)

            frame_ms = self._config.get("audio", "frame_ms")
            sc = self._dm.get_stream_config(input_dev, output_dev, frame_ms)

            # Persist selected devices if bus has none saved yet
            try:
                if not self._config.get("buses", bus_id, "device", "saved_input_name"):
                    in_info = self._dm.query_devices_safe(input_dev)
                    in_name = in_info.get("name") if in_info else None
                    if in_name:
                        self._config.set(f"buses.{bus_id}.device.saved_input_name", in_name)
            except Exception as exc:
                self._logger.debug("Failed querying/persisting saved_input_name for bus '%s': %s", bus_id, exc)

            try:
                if not self._config.get("buses", bus_id, "device", "saved_output_name"):
                    out_info = self._dm.query_devices_safe(output_dev)
                    out_name = out_info.get("name") if out_info else None
                    if out_name:
                        self._config.set(f"buses.{bus_id}.device.saved_output_name", out_name)
            except Exception as exc:
                self._logger.debug("Failed querying/persisting saved_output_name for bus '%s': %s", bus_id, exc)

            # Construct engine via injectable factory
            import inspect
            sig = inspect.signature(self._engine_factory)
            factory_kwargs: dict[str, Any] = {
                "background_audio": self._bg_audio,
                "vst3_manager": vst3_manager,
                "sidetone_monitor": self._sidetone_monitor,
            }
            if "device_manager" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                factory_kwargs["device_manager"] = self._dm

            engine = self._engine_factory(bus_id, sc, self._config, **factory_kwargs)
            engine.prepare()

            watch_service = self._watch_service
            monitor = InputDeviceMonitor(
                self._dm,
                input_dev,
                sc,
                engine,
                poll_interval_ms=self._config.get("device", "failover_poll_ms"),
                watch_service=watch_service,
            )

            # Hold shared gate from creation through start() completion
            with self._dm.shared_gate():
                in_stream, out_stream = self._dm.create_streams(
                    input_dev,
                    output_dev,
                    sc,
                    engine.input_callback,
                    engine.output_callback,
                    input_finished_callback=monitor.on_stream_finished,
                )
                engine.replace_input_stream(in_stream)
                out_stream.start()
                in_stream.start()

            monitor.start()

            if self._sidetone_monitor is not None:
                self._sidetone_monitor.ensure_active()

            with self._lock:
                self._engines[bus_id] = engine
                self._monitors[bus_id] = monitor
                self._in_streams[bus_id] = in_stream
                self._out_streams[bus_id] = out_stream

            started_successfully = True

            if self._on_started is not None:
                try:
                    self._on_started(bus_id)
                except Exception as cb_exc:
                    self._logger.error(f"Error in on_started callback: {cb_exc}", exc_info=True)

        except (sd.PortAudioError, OSError, RuntimeError) as exc:
            self._logger.error(
                "Audio stream open / engine start failed for bus '%s': %s",
                bus_id,
                exc,
                exc_info=True,
            )
            if not started_successfully:
                self._rollback_failed_start(bus_id, monitor, in_stream, out_stream, engine)
            if self._on_failed is not None:
                try:
                    self._on_failed(bus_id, str(exc))
                except Exception as cb_exc:
                    self._logger.error("Error in on_failed callback: %s", cb_exc, exc_info=True)
        except Exception as exc:
            self._logger.error(
                "Unexpected failure starting engine for bus '%s': %s",
                bus_id,
                exc,
                exc_info=True,
            )
            if not started_successfully:
                self._rollback_failed_start(bus_id, monitor, in_stream, out_stream, engine)
            if self._on_failed is not None:
                try:
                    self._on_failed(bus_id, str(exc))
                except Exception as cb_exc:
                    self._logger.error("Error in on_failed callback: %s", cb_exc, exc_info=True)
