"""Startup-only configuration loading and asynchronous user-setting persistence."""
from __future__ import annotations

import copy
import json
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Any, Callable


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


class ConfigManager:
    """Owns configuration outside real-time threads.

    ``load`` is called once before hardware initialization. Runtime writes notify
    subscribers synchronously, then enqueue a snapshot for the persistence worker.
    """

    def __init__(self, defaults: dict[str, Any], path: Path) -> None:
        self._settings = defaults
        self.path = path
        self._listeners: list[Callable[[str, Any], None]] = []
        self._lock = threading.Lock()
        self._writes: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=1)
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
        value: Any = self._settings
        for key in path:
            value = value[key]
        return value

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
            listener(path, value)
        try:
            self._writes.put_nowait(snapshot)
        except queue.Full:
            try:
                self._writes.get_nowait()
            except queue.Empty:
                pass
            self._writes.put_nowait(snapshot)

    def _persist_loop(self) -> None:
        while True:
            snapshot = self._writes.get()
            if snapshot is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as destination:
                json.dump(snapshot, destination, indent=2, sort_keys=True)
                destination.write("\n")
            temporary.replace(self.path)

    def close(self) -> None:
        """Flush queued persistence work during normal application shutdown."""
        self._writes.put(None)
        self._worker.join(timeout=self.get("persistence", "shutdown_timeout_ms") / 1000)
