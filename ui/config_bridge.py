"""Thread-safe bridge between ConfigManager and Qt GUI widgets.

ConfigManager.subscribe() listeners may fire from ANY thread (the caller of
``config.set()``).  This bridge converts those callbacks into **queued**
Qt signals so that every connected slot executes on the main GUI thread,
preserving Qt's single-threaded widget-update invariant.
"""
from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

from utils.config import ConfigManager


class ConfigBridge(QObject):
    """Translates ConfigManager notifications into Qt-safe signals.

    *Usage in widgets*::

        bridge.config_changed.connect(self._on_config_changed)      # read
        bridge.set("dsp.highpass.cutoff_hz", 120.0)                  # write
    """

    # Emitted on every ``ConfigManager.set()``, ``apply_preset()``, or ``factory_reset()``.
    # ``path`` is the dot-delimited key (empty string ``""`` on full reset / preset load).
    config_changed = pyqtSignal(str, object)
    preset_list_changed = pyqtSignal()
    bus_list_changed = pyqtSignal()
    device_list_updated = pyqtSignal()
    app_audio_processes_updated = pyqtSignal(object)

    def notify_devices_changed(self) -> None:
        """Thread-safe notification for audio device list changes."""
        self.device_list_updated.emit()

    def refresh_app_audio_processes(self) -> None:
        """Enumerate running audio processes on a background worker thread."""
        def _worker() -> None:
            try:
                from core.app_audio import enumerate_audio_processes
                procs = enumerate_audio_processes()
            except Exception as exc:
                from utils.logger import get_logger
                get_logger("ui.config_bridge").warning("Failed enumerating audio processes: %s", exc)
                procs = []
            self.app_audio_processes_updated.emit(procs)

        import threading
        t = threading.Thread(target=_worker, name="app-audio-enum-worker", daemon=True)
        t.start()

    def __init__(self, config: ConfigManager, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._config = config
        config.subscribe(self._on_config_change)

    @property
    def config(self) -> ConfigManager:
        """Return the underlying ConfigManager instance."""
        return self._config

    # -- listener (may fire from ANY thread) --------------------------------

    def _on_config_change(self, path: str, value: Any) -> None:
        """ConfigManager listener → emits a **queued** Qt signal."""
        self.config_changed.emit(path, value)
        if path == "" or path.startswith("preset.") or path == "active_preset" or path.endswith(".active_preset"):
            self.preset_list_changed.emit()
        if path == "" or path in ("bus.added", "bus.deleted", "active_bus"):
            self.bus_list_changed.emit()

    # -- convenience wrappers (call from GUI thread) ------------------------

    def set(self, path: str, value: Any) -> None:
        """Dispatch a configuration mutation via ``ConfigManager.set()``."""
        self._config.set(path, value)

    def get(self, *path: str) -> Any:
        """Read a configuration value via ``ConfigManager.get()``."""
        return self._config.get(*path)

    def get_default(self, *path: str) -> Any:
        """Directly retrieve the default value defined in config-default.json."""
        return self._config.get_default(*path)

    # -- Dynamic Preset Profiles -------------------------------------------

    def list_presets(self) -> list[str]:
        """Return list of available preset profile names."""
        return self._config.list_presets()

    def get_active_preset(self, bus_id: str | None = None) -> str:
        """Return active preset name."""
        return self._config.get_active_preset(bus_id=bus_id)

    def apply_preset(self, name: str, bus_id: str | None = None) -> None:
        """Load and apply a preset configuration."""
        self._config.apply_preset(name, bus_id=bus_id)
        self.preset_list_changed.emit()

    def save_current_as_preset(self, name: str | None = None, description: str = "", bus_id: str | None = None) -> str:
        """Save current adjustments into active or target preset profile."""
        saved = self._config.save_current_as_preset(name, description=description, bus_id=bus_id)
        self.preset_list_changed.emit()
        return saved

    def create_preset(self, name: str, description: str = "", bus_id: str | None = None) -> str:
        """Create a new named preset profile from current settings."""
        created = self._config.create_preset(name, description=description, bus_id=bus_id)
        self.preset_list_changed.emit()
        return created

    def delete_preset(self, name: str) -> str:
        """Delete a preset profile."""
        fallback = self._config.delete_preset(name)
        self.preset_list_changed.emit()
        return fallback

    def rename_preset(self, old_name: str, new_name: str) -> str:
        """Rename a preset profile."""
        renamed = self._config.rename_preset(old_name, new_name)
        self.preset_list_changed.emit()
        return renamed

    # -- Multi-Bus Architecture --------------------------------------------

    def get_active_bus(self) -> str:
        """Return active bus ID."""
        return self._config.get_active_bus()

    def set_active_bus(self, bus_id: str) -> None:
        """Switch active bus context."""
        self._config.set_active_bus(bus_id)

    def get_buses(self) -> dict[str, Any]:
        """Return multi-bus dictionary."""
        return self._config.get_buses()

    def get_bus(self, bus_id: str) -> dict[str, Any] | None:
        """Return configuration dictionary for a specific bus ID."""
        return self._config.get_bus(bus_id)

    def add_bus(self, name: str | None = None, clone_from: str | None = None, max_buses: int | None = None) -> str:
        """Add a new independent audio bus."""
        return self._config.add_bus(name=name, clone_from=clone_from, max_buses=max_buses)

    def delete_bus(self, bus_id: str) -> str:
        """Delete an audio bus."""
        return self._config.delete_bus(bus_id)

    def rename_bus(self, bus_id: str, new_name: str) -> None:
        """Rename an audio bus."""
        self._config.rename_bus(bus_id, new_name)


