"""Startup-only configuration loading and asynchronous user-setting persistence."""
from __future__ import annotations

import copy
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from utils.logger import get_logger

_PersistCommand = tuple[str, dict[str, Any] | None]


def bundled_root() -> Path:
    """Return the source root, or PyInstaller's unpacked resource directory."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[1]


def user_config_path(application_name: str) -> Path:
    """Resolve the writable platform-specific configuration location."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / application_name / "config.json"


def _merge(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key))
        else:
            items.append((new_key, v))
    return items


class ConfigManager:
    """Owns configuration outside real-time threads.

    ``load`` is called once before hardware initialization. Runtime writes notify
    subscribers synchronously, then enqueue a snapshot for the persistence worker.
    """

    def __init__(self, defaults: dict[str, Any], path: Path) -> None:
        self._logger = get_logger(__name__)
        self._defaults = defaults
        self._settings = copy.deepcopy(defaults)
        self.path = path
        self._listeners: list[Callable[[str, Any], None]] = []
        self._lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._persist_cv = threading.Condition(self._persist_lock)
        self._pending_command: _PersistCommand | None = None
        self._closing = False
        self._worker = threading.Thread(target=self._persist_loop, name="config-persist", daemon=True)
        self._worker.start()

    @classmethod
    def load(cls) -> "ConfigManager":
        default_path = bundled_root() / "config-default.json"
        with default_path.open("r", encoding="utf-8") as source:
            defaults = json.load(source)
        application_name = defaults["application"]["name"]
        path = user_config_path(application_name)
        overrides: dict[str, Any] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as source:
                candidate = json.load(source)
            if not isinstance(candidate, dict):
                raise ValueError(f"User configuration must be an object: {path}")
            overrides = candidate
        settings = _merge(defaults, overrides)
        cls._validate(settings)
        return cls(settings, path)

    @staticmethod
    def _validate(settings: dict[str, Any]) -> None:
        audio = settings["audio"]
        if audio["target_rate"] != 48_000 or audio["frame_ms"] != 10:
            raise ValueError("The canonical audio format must remain 48 kHz with 10 ms frames.")
        if audio["queue_capacity"] < 1:
            raise ValueError("audio.queue_capacity must be positive.")

    def get(self, *path: str) -> Any:
        with self._lock:
            value: Any = self._settings
            for key in path:
                value = value[key]
            return copy.deepcopy(value) if isinstance(value, (dict, list)) else value

    def subscribe(self, listener: Callable[[str, Any], None]) -> None:
        self._listeners.append(listener)

    def set(self, path: str, value: Any) -> None:
        """Apply a runtime setting immediately and schedule a durable write."""
        keys = path.split(".")
        with self._lock:
            target = self._settings
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            snapshot = copy.deepcopy(self._settings)
        for listener in tuple(self._listeners):
            try:
                listener(path, value)
            except Exception as exc:
                self._logger.exception(f"Config listener failed for {path}: {exc}")
        self._enqueue_persist(("write", snapshot))

    def factory_reset(self) -> None:
        """Restore bundled defaults in memory and remove the user override file."""
        with self._lock:
            self._settings = copy.deepcopy(self._defaults)
            snapshot = copy.deepcopy(self._settings)
        listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener("", copy.deepcopy(snapshot))
            except Exception as exc:
                self._logger.exception(f"Config listener failed for full reset: {exc}")
        self._enqueue_persist(("reset", None))

    def _enqueue_persist(self, command: _PersistCommand) -> None:
        """Enqueue a single pending persistence action in a mutable mailbox.

        This worker only cares about the final durable state. Rapid successive
        calls coalesce into the last command, and nothing is ever silently dropped.
        """
        with self._persist_cv:
            self._pending_command = command
            self._persist_cv.notify()

    def _persist_loop(self) -> None:
        """Worker thread for durable config persistence.

        The worker uses a single mutable mailbox slot: the most recent pending
        command always wins, and the loop only exits once shutdown is requested
        and there is no pending work left to flush.
        """
        while True:
            with self._persist_cv:
                while self._pending_command is None and not self._closing:
                    self._persist_cv.wait()

                if self._pending_command is None and self._closing:
                    return

                command = self._pending_command
                self._pending_command = None

            if command is None:
                continue

            action, snapshot = command
            try:
                if action == "reset":
                    self.path.unlink(missing_ok=True)
                    self.path.with_suffix(".tmp").unlink(missing_ok=True)
                elif snapshot is not None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = self.path.with_suffix(".tmp")
                    with temporary.open("w", encoding="utf-8") as destination:
                        json.dump(snapshot, destination, indent=2, sort_keys=True)
                        destination.write("\n")
                    temporary.replace(self.path)
            except Exception as exc:
                self._logger.exception(f"Failed to persist configuration action {action}: {exc}")

    def close(self) -> None:
        """Flush queued persistence work during normal application shutdown."""
        with self._persist_cv:
            self._closing = True
            self._persist_cv.notify()
        self._worker.join(timeout=self.get("persistence", "shutdown_timeout_ms") / 1000)

