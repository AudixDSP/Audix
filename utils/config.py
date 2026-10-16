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
from utils.preset_mgr import PresetManager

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


def _diff(defaults: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Recursively compute delta overrides between baseline defaults and current settings.

    Only keys with modified values or new keys not present in defaults are returned.
    """
    delta: dict[str, Any] = {}
    for key, val in current.items():
        if key not in defaults:
            delta[key] = copy.deepcopy(val)
        elif isinstance(val, dict) and isinstance(defaults.get(key), dict):
            sub_diff = _diff(defaults[key], val)
            if sub_diff:
                delta[key] = sub_diff
        elif val != defaults[key]:
            delta[key] = copy.deepcopy(val)
    return delta


class ConfigManager:
    """Owns configuration outside real-time threads.

    ``load`` is called once before hardware initialization. Runtime writes notify
    subscribers synchronously, then enqueue a snapshot for the persistence worker.
    """

    def __init__(
        self,
        defaults: dict[str, Any],
        path: Path,
        preset_mgr: PresetManager | None = None,
        initial_settings: dict[str, Any] | None = None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._defaults = copy.deepcopy(defaults)
        self._settings = copy.deepcopy(initial_settings if initial_settings is not None else defaults)
        self.path = path
        self._preset_mgr = preset_mgr or PresetManager(path.parent / "presets")
        self._listeners: list[Callable[[str, Any], None]] = []
        self._lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._persist_cv = threading.Condition(self._persist_lock)
        self._pending_command: _PersistCommand | None = None
        self._closing = False
        self._worker = threading.Thread(target=self._persist_loop, name="config-persist", daemon=True)
        self._worker.start()

    @classmethod
    def load(cls, path: Path | None = None, preset_mgr: PresetManager | None = None) -> "ConfigManager":
        default_path = bundled_root() / "config-default.json"
        with default_path.open("r", encoding="utf-8") as source:
            defaults = json.load(source)
        if path is None:
            application_name = defaults["application"]["name"]
            path = user_config_path(application_name)
        if preset_mgr is None:
            preset_mgr = PresetManager(path.parent / "presets")
        overrides: dict[str, Any] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as source:
                candidate = json.load(source)
            if not isinstance(candidate, dict):
                raise ValueError(f"User configuration must be an object: {path}")
            overrides = candidate

        settings = copy.deepcopy(defaults)
        active_preset = overrides.get("active_preset", defaults.get("active_preset", "Default"))
        if preset_mgr.has_preset(active_preset):
            try:
                preset_data = preset_mgr.load_preset(active_preset)
                if "dsp" in preset_data:
                    settings["dsp"] = _merge(settings["dsp"], preset_data["dsp"])
                if "engine" in preset_data:
                    for k, v in preset_data["engine"].items():
                        settings["engine"][k] = v
                if "sidetone" in preset_data:
                    for k, v in preset_data["sidetone"].items():
                        settings["sidetone"][k] = v
                settings["active_preset"] = active_preset
            except Exception:
                pass

        # Merge user overrides on top so custom adjustments take precedence and persist
        settings = _merge(settings, overrides)
        cls._migrate_legacy_settings(settings)
        cls._validate(settings)
        instance = cls(defaults, path, preset_mgr=preset_mgr, initial_settings=settings)

        # Ensure initial config file exists on disk if not already present
        if not path.exists():
            instance._enqueue_persist(("write", copy.deepcopy(settings)))

        return instance

    @staticmethod
    def _migrate_legacy_settings(settings: dict[str, Any]) -> None:
        """Perform one-time migrations for legacy configuration formats."""
        try:
            ir_cfg = settings.get("dsp", {}).get("ir_convolution", {})
            if "mix" in ir_cfg and isinstance(ir_cfg["mix"], (int, float)):
                if ir_cfg["mix"] > 1.0:
                    ir_cfg["mix"] = float(min(1.0, max(0.0, ir_cfg["mix"] / 100.0)))
        except Exception:
            pass

    @staticmethod
    def _validate(settings: dict[str, Any]) -> None:

        audio = settings["audio"]
        if audio["target_rate"] != 48_000 or audio["frame_ms"] != 10:
            raise ValueError("The canonical audio format must remain 48 kHz with 10 ms frames.")
        if audio["queue_capacity"] < 1:
            raise ValueError("audio.queue_capacity must be positive.")

    def get(self, *path: str, default: Any = None) -> Any:
        with self._lock:
            keys: list[str] = []
            for part in path:
                if isinstance(part, str) and "." in part:
                    keys.extend(part.split("."))
                else:
                    keys.append(str(part))

            value: Any = self._settings
            try:
                for key in keys:
                    value = value[key]
                return copy.deepcopy(value) if isinstance(value, (dict, list)) else value
            except (KeyError, TypeError, IndexError):
                # Fallback to single-source-of-truth defaults from config-default.json
                def_val: Any = self._defaults
                try:
                    for key in keys:
                        def_val = def_val[key]
                    return copy.deepcopy(def_val) if isinstance(def_val, (dict, list)) else def_val
                except (KeyError, TypeError, IndexError):
                    if default is not None:
                        return default
                    self._logger.warning("Configuration key '%s' not found in settings or defaults.", ".".join(keys))
                    return None

    def subscribe(self, listener: Callable[[str, Any], None]) -> None:
        self._listeners.append(listener)

    def unsubscribe(self, listener: Callable[[str, Any], None]) -> None:
        try:
            self._listeners.remove(listener)
        except ValueError:
            pass

    def set(self, path: str, value: Any) -> None:
        """Apply a runtime setting immediately and schedule a durable write."""
        keys = path.split(".")
        with self._lock:
            target = self._settings
            for key in keys[:-1]:
                if key not in target or not isinstance(target[key], dict):
                    target[key] = {}
                target = target[key]
            target[keys[-1]] = value
            snapshot = copy.deepcopy(self._settings)
        for listener in tuple(self._listeners):
            try:
                listener(path, value)
            except Exception as exc:
                self._logger.exception(f"Config listener failed for {path}: {exc}")
        self._enqueue_persist(("write", snapshot))

    # ── Dynamic Preset Profiles ───────────────────────────────────────

    @property
    def preset_manager(self) -> PresetManager:
        return self._preset_mgr

    def list_presets(self) -> list[str]:
        """Return list of all available preset profile names."""
        return self._preset_mgr.list_presets()

    def get_active_preset(self) -> str:
        """Return the name of the currently active preset profile."""
        with self._lock:
            return str(self._settings.get("active_preset", "Default"))

    def _apply_preset_internal(self, name: str, notify: bool = True) -> None:
        preset_data = self._preset_mgr.load_preset(name)
        with self._lock:
            if "dsp" in preset_data:
                base_dsp = copy.deepcopy(self._defaults.get("dsp", {}))
                self._settings["dsp"] = _merge(base_dsp, preset_data["dsp"])
            if "engine" in preset_data:
                for k, v in preset_data["engine"].items():
                    self._settings["engine"][k] = v
            if "sidetone" in preset_data:
                for k, v in preset_data["sidetone"].items():
                    self._settings["sidetone"][k] = v
            self._settings["active_preset"] = name
            snapshot = copy.deepcopy(self._settings)

        if notify:
            listeners = tuple(self._listeners)
            for listener in listeners:
                try:
                    listener("", copy.deepcopy(snapshot))
                    listener("active_preset", name)
                except Exception as exc:
                    self._logger.exception(f"Config listener failed on preset change: {exc}")
        self._enqueue_persist(("write", snapshot))

    def apply_preset(self, name: str) -> None:
        """Load and apply a preset configuration, broadcasting changes to all listeners."""
        self._apply_preset_internal(name, notify=True)

    def save_current_as_preset(self, name: str | None = None, description: str = "") -> str:
        """Save current active DSP and engine settings into the target preset file."""
        target_name = name or self.get_active_preset()
        with self._lock:
            snapshot = copy.deepcopy(self._settings)
        saved_name = self._preset_mgr.save_preset(target_name, snapshot, description=description)
        with self._lock:
            self._settings["active_preset"] = saved_name
            final_snapshot = copy.deepcopy(self._settings)
        for listener in tuple(self._listeners):
            try:
                listener("preset.saved", saved_name)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on preset.saved: {exc}")
        self._enqueue_persist(("write", final_snapshot))
        return saved_name

    def create_preset(self, name: str, description: str = "") -> str:
        """Create a new preset file from current settings and set it as active."""
        with self._lock:
            snapshot = copy.deepcopy(self._settings)
        created_name = self._preset_mgr.create_preset(name, snapshot, description=description)
        self.apply_preset(created_name)
        for listener in tuple(self._listeners):
            try:
                listener("preset.created", created_name)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on preset.created: {exc}")
        return created_name

    def delete_preset(self, name: str) -> str:
        """Delete a preset file. If active, switches to the next available preset."""
        current_active = self.get_active_preset()
        self._preset_mgr.delete_preset(name)
        all_presets = self.list_presets()
        fallback_name = current_active
        if current_active == name:
            fallback_name = all_presets[0] if all_presets else "Default"
            self.apply_preset(fallback_name)
        for listener in tuple(self._listeners):
            try:
                listener("preset.deleted", name)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on preset.deleted: {exc}")
        return fallback_name

    def rename_preset(self, old_name: str, new_name: str) -> str:
        """Rename a preset file. If active, updates the active preset reference."""
        current_active = self.get_active_preset()
        renamed = self._preset_mgr.rename_preset(old_name, new_name)
        if current_active == old_name:
            with self._lock:
                self._settings["active_preset"] = renamed
                snapshot = copy.deepcopy(self._settings)
            for listener in tuple(self._listeners):
                try:
                    listener("active_preset", renamed)
                    listener("preset.renamed", (old_name, renamed))
                except Exception as exc:
                    self._logger.exception(f"Config listener failed on preset.renamed: {exc}")
            self._enqueue_persist(("write", snapshot))
        else:
            for listener in tuple(self._listeners):
                try:
                    listener("preset.renamed", (old_name, renamed))
                except Exception as exc:
                    self._logger.exception(f"Config listener failed on preset.renamed: {exc}")
        return renamed

    # ── Reset and Persistence ─────────────────────────────────────────

    def factory_reset(self) -> None:
        """Restore bundled defaults in memory and remove the user override file."""
        with self._lock:
            self._settings = copy.deepcopy(self._defaults)
            self._settings["active_preset"] = "Default"
            snapshot = copy.deepcopy(self._settings)
        listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener("", copy.deepcopy(snapshot))
            except Exception as exc:
                self._logger.exception(f"Config listener failed for full reset: {exc}")
        self._enqueue_persist(("reset", None))

    def _enqueue_persist(self, command: _PersistCommand) -> None:
        with self._persist_cv:
            self._pending_command = command
            self._persist_cv.notify()

    def _persist_loop(self) -> None:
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
                    # Persist only user delta overrides compared to baseline defaults
                    delta = _diff(self._defaults, snapshot)
                    temporary = self.path.with_suffix(".tmp")
                    with temporary.open("w", encoding="utf-8") as destination:
                        json.dump(delta, destination, indent=2, sort_keys=True)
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


