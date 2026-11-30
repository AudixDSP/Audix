"""Startup-only configuration loading and asynchronous user-setting persistence."""

from __future__ import annotations

import contextlib
import copy
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from utils.config_schema import validate_setting_value, validate_settings
from utils.dict_ops import diff_dicts as _diff
from utils.dict_ops import merge_dicts as _merge
from utils.logger import get_logger
from utils.paths import atomic_replace, bundled_root, ensure_dir, user_config_path

if TYPE_CHECKING:
    from utils.preset_manager import PresetManager


_PersistCommand = tuple[str, dict[str, Any] | None]
MAX_BUSES: int = 5


def app_id_from_process_name(name: str) -> str:
    """Generate a deterministic dot-free identifier from a normalized executable name."""
    return name.strip().lower().replace(".", "_")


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
        self._default_bus_template: dict[str, Any] = copy.deepcopy(self._defaults.get("buses", {}).get("bus_1", {}))
        if initial_settings is not None:
            base = copy.deepcopy(defaults)
            if "buses" in initial_settings:
                del base["buses"]
                template = self._default_bus_template
                base["buses"] = {bus_id: _merge(template, bus_data) if isinstance(bus_data, dict) else copy.deepcopy(template) for bus_id, bus_data in initial_settings["buses"].items()}
            self._settings = _merge(base, initial_settings)
            if "buses" in initial_settings:
                self._settings["buses"] = base["buses"]
        else:
            self._settings = copy.deepcopy(defaults)
        self.path = path
        if preset_mgr is None:
            from utils.preset_manager import PresetManager

            preset_mgr = PresetManager(path.parent / "presets")
        self._preset_mgr = preset_mgr
        self._listeners: list[Callable[[str, Any], None]] = []
        self._lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._persist_cv = threading.Condition(self._persist_lock)
        self._pending_command: _PersistCommand | None = None
        self._reset_pending: bool = False
        self._closing = False
        self._first_write_time: float | None = None
        self._last_write_time: float | None = None
        self._persist_write_count: int = 0
        self._persist_debounce_s, self._persist_max_delay_s = self._extract_persist_timings(self._settings)
        self._worker = threading.Thread(target=self._persist_loop, name="config-persist", daemon=True)
        self._worker.start()

    @property
    def default_bus_template(self) -> dict[str, Any]:
        """Return a copy of the canonical default bus configuration template."""
        return copy.deepcopy(self._default_bus_template)

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        preset_mgr: PresetManager | None = None,
        *,
        path: Path | None = None,
    ) -> ConfigManager:
        target_path = config_path if config_path is not None else path
        default_path = bundled_root() / "config-default.json"
        with default_path.open("r", encoding="utf-8") as source:
            defaults = json.load(source)
        if target_path is None:
            application_name = defaults["application"]["name"]
            target_path = user_config_path(application_name)
        if preset_mgr is None:
            from utils.preset_manager import PresetManager

            preset_mgr = PresetManager(target_path.parent / "presets")
        overrides: dict[str, Any] = {}
        if target_path.exists():
            with target_path.open("r", encoding="utf-8") as source:
                candidate = json.load(source)
            if not isinstance(candidate, dict):
                raise ValueError(f"User configuration must be an object: {target_path}")
            overrides = candidate

        template = defaults["buses"]["bus_1"]
        settings = copy.deepcopy(defaults)
        del settings["buses"]

        overrides_buses = overrides.get("buses")
        if isinstance(overrides_buses, dict) and overrides_buses:
            settings["buses"] = {bus_id: _merge(template, bus_override) if isinstance(bus_override, dict) else copy.deepcopy(template) for bus_id, bus_override in overrides_buses.items()}
        else:
            settings["buses"] = {"bus_1": copy.deepcopy(template)}

        for section, sec_override in overrides.items():
            if section == "buses":
                continue
            if isinstance(sec_override, dict) and isinstance(settings.get(section), dict):
                settings[section] = _merge(settings[section], sec_override)
            else:
                settings[section] = copy.deepcopy(sec_override)

        if settings.get("active_bus") not in settings["buses"]:
            settings["active_bus"] = next(iter(settings["buses"].keys()))

        validate_settings(settings)
        instance = cls(defaults, target_path, preset_mgr=preset_mgr, initial_settings=settings)

        # Ensure initial config file exists on disk if not already present
        if not target_path.exists():
            instance._enqueue_persist(("write", copy.deepcopy(settings)))

        return instance

    def _extract_persist_timings(self, settings: dict[str, Any]) -> tuple[float, float]:
        default_perf = self._defaults.get("performance", {})
        perf = settings.get("performance", {})
        if not isinstance(perf, dict):
            perf = {}
        default_debounce_s = float(default_perf.get("persist_debounce_ms", 400)) / 1000.0
        default_max_delay_s = float(default_perf.get("persist_max_delay_ms", 2000)) / 1000.0
        try:
            debounce_s = max(0.0, float(perf.get("persist_debounce_ms", default_perf.get("persist_debounce_ms", 400))) / 1000.0)
        except (TypeError, ValueError):
            debounce_s = default_debounce_s
        try:
            max_delay_s = max(debounce_s, float(perf.get("persist_max_delay_ms", default_perf.get("persist_max_delay_ms", 2000))) / 1000.0)
        except (TypeError, ValueError):
            max_delay_s = max(debounce_s, default_max_delay_s)
        return debounce_s, max_delay_s

    def _update_persist_timings(self, debounce_s: float, max_delay_s: float) -> None:
        with self._persist_cv:
            self._persist_debounce_s = debounce_s
            self._persist_max_delay_s = max_delay_s

    def get(self, section: str, key: str | None = None, *extra: str) -> Any:
        with self._lock:
            keys: list[str] = []
            for part in (section, key, *extra):
                if part is None:
                    continue
                if isinstance(part, str) and "." in part:
                    keys.extend(part.split("."))
                else:
                    keys.append(str(part))

            if not keys:
                raise KeyError("Missing configuration key: empty path")

            value: Any = self._settings
            try:
                for k in keys:
                    value = value[k]
                return copy.deepcopy(value) if isinstance(value, (dict, list)) else value
            except (KeyError, TypeError, IndexError) as exc:
                full_path = ".".join(keys)
                raise KeyError(f"Missing configuration key: {full_path}") from exc

    def get_default(self, section: str, key: str | None = None, *extra: str) -> Any:
        with self._lock:
            keys: list[str] = []
            for part in (section, key, *extra):
                if part is None:
                    continue
                if isinstance(part, str) and "." in part:
                    keys.extend(part.split("."))
                else:
                    keys.append(str(part))

            if not keys:
                raise KeyError("Missing default configuration key: empty path")

            value: Any = self._defaults
            try:
                for k in keys:
                    value = value[k]
                return copy.deepcopy(value) if isinstance(value, (dict, list)) else value
            except (KeyError, TypeError, IndexError) as exc:
                full_path = ".".join(keys)
                raise KeyError(f"Missing default configuration key: {full_path}") from exc

    def _notify(self, key: str, value: Any) -> None:
        with self._lock:
            listeners = tuple(self._listeners)
        for callback in listeners:
            try:
                callback(key, value)
            except Exception:
                self._logger.error(
                    "Config subscriber %r failed for key %r",
                    callback,
                    key,
                    exc_info=True,
                )

    def _notify_bus_change(
        self,
        bus_id_or_key: str,
        dsp_or_value: Any = None,
        engine: dict[str, Any] | None = None,
        active_preset: str | None = None,
        **kwargs: Any,
    ) -> None:
        if engine is not None or active_preset is not None or kwargs:
            bus_id = bus_id_or_key
            if dsp_or_value is not None:
                self._notify(f"buses.{bus_id}.dsp", dsp_or_value)
            if engine is not None:
                self._notify(f"buses.{bus_id}.engine", engine)
            if active_preset is not None:
                self._notify(f"buses.{bus_id}.active_preset", active_preset)
            for subkey, val in kwargs.items():
                self._notify(f"buses.{bus_id}.{subkey}", val)
        elif bus_id_or_key.startswith("buses.") or "." in bus_id_or_key:
            self._notify(bus_id_or_key, dsp_or_value)
        else:
            self._notify(f"buses.{bus_id_or_key}.dsp", dsp_or_value)

    def subscribe(self, listener: Callable[[str, Any], None]) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def unsubscribe(self, listener: Callable[[str, Any], None]) -> None:
        with self._lock, contextlib.suppress(ValueError):
            # Boundary: listener already unsubscribed or not present; idempotent no-op
            self._listeners.remove(listener)

    def set(self, path: str, value: Any) -> None:
        """Apply a runtime setting immediately and schedule a durable write."""
        keys = path.split(".")
        key_tuple = tuple(keys)
        updated_timings: tuple[float, float] | None = None
        with self._lock:
            validate_setting_value(key_tuple, value, self._settings)

            target = self._settings
            for key in keys[:-1]:
                if key not in target or not isinstance(target[key], dict):
                    target[key] = {}
                target = target[key]
            target[keys[-1]] = value

            if keys[0] == "performance":
                updated_timings = self._extract_persist_timings(self._settings)

        if updated_timings is not None:
            self._update_persist_timings(*updated_timings)
        self._notify(path, value)
        self._enqueue_persist(("write", None))

    @property
    def persist_write_count(self) -> int:
        """Return the total number of successful config file writes committed to disk."""
        with self._persist_lock:
            return self._persist_write_count

    # ── Dynamic Preset Profiles ───────────────────────────────────────

    @property
    def preset_manager(self) -> PresetManager:
        return self._preset_mgr

    def list_presets(self) -> list[str]:
        """Return list of all available preset profile names."""
        return self._preset_mgr.list_presets()

    def get_active_preset(self, bus_id: str | None = None) -> str:
        """Return the name of the currently active preset profile for the given bus."""
        with self._lock:
            target = bus_id or self._settings.get("active_bus", "bus_1")
            buses = self._settings.get("buses", {})
            if target in buses:
                return str(buses[target].get("active_preset", "Default"))
            return "Default"

    def _apply_preset_internal(self, name: str, notify: bool = True, bus_id: str | None = None) -> None:
        preset_data = self._preset_mgr.load_preset(name)
        target = bus_id or self.get_active_bus()
        with self._lock:
            buses = self._settings.get("buses", {})
            if target not in buses:
                raise KeyError(f"Bus '{target}' does not exist.")

            template_dsp = self._defaults.get("buses", {}).get("bus_1", {}).get("dsp", {})
            buses[target]["dsp"] = _merge(copy.deepcopy(template_dsp), preset_data.get("dsp", {}))

            if "engine" in preset_data and isinstance(preset_data["engine"], dict):
                bus_engine = buses[target].setdefault("engine", {})
                for k in ("raw_input_gain", "input_gain", "output_gain", "force_mono"):
                    if k in preset_data["engine"]:
                        bus_engine[k] = copy.deepcopy(preset_data["engine"][k])

            buses[target]["active_preset"] = name

            target_dsp = copy.deepcopy(buses[target]["dsp"])
            target_engine = copy.deepcopy(buses[target].get("engine", {}))

        if notify:
            self._notify_bus_change(target, target_dsp, target_engine, name)
        self._enqueue_persist(("write", None))

    def apply_preset(self, name: str, bus_id: str | None = None) -> None:
        """Load and apply a preset configuration, broadcasting changes to all listeners."""
        self._apply_preset_internal(name, notify=True, bus_id=bus_id)

    def save_current_as_preset(self, name: str | None = None, description: str = "", bus_id: str | None = None) -> str:
        """Save current active DSP and engine settings into the target preset file."""
        target_bus = bus_id or self.get_active_bus()
        target_name = name or self.get_active_preset(bus_id=target_bus)
        with self._lock:
            buses = self._settings.get("buses", {})
            if target_bus not in buses:
                raise KeyError(f"Bus '{target_bus}' does not exist.")
            bus_cfg = buses[target_bus]
            from utils.preset_manager import extract_bus_preset

            payload = extract_bus_preset(bus_cfg, name=target_name, description=description)

        saved_name = self._preset_mgr.save_preset(target_name, payload, description=description)
        with self._lock:
            self._settings["buses"][target_bus]["active_preset"] = saved_name

        self._notify(f"buses.{target_bus}.active_preset", saved_name)
        self._notify("preset.saved", saved_name)
        self._enqueue_persist(("write", None))
        return saved_name

    def create_preset(self, name: str, description: str = "", bus_id: str | None = None) -> str:
        """Create a new preset file from current settings and set it as active."""
        target_bus = bus_id or self.get_active_bus()
        with self._lock:
            buses = self._settings.get("buses", {})
            if target_bus not in buses:
                raise KeyError(f"Bus '{target_bus}' does not exist.")
            bus_cfg = buses[target_bus]
            from utils.preset_manager import extract_bus_preset

            payload = extract_bus_preset(bus_cfg, name=name, description=description)

        created_name = self._preset_mgr.create_preset(name, payload, description=description)
        with self._lock:
            self._settings["buses"][target_bus]["active_preset"] = created_name

        self._notify(f"buses.{target_bus}.active_preset", created_name)
        self._notify("preset.created", created_name)
        self._enqueue_persist(("write", None))
        return created_name

    def delete_preset(self, name: str) -> str:
        """Delete a preset file. If active on any bus, switches that bus to the fallback preset."""
        with self._lock:
            buses = self._settings.get("buses", {})
            affected_buses = [bid for bid, b_cfg in buses.items() if b_cfg.get("active_preset") == name]

        self._preset_mgr.delete_preset(name)
        all_presets = self.list_presets()
        fallback_name = all_presets[0] if all_presets else "Default"

        for bus_id in affected_buses:
            self._apply_preset_internal(fallback_name, notify=True, bus_id=bus_id)

        self._notify("preset.deleted", name)
        return fallback_name

    def rename_preset(self, old_name: str, new_name: str) -> str:
        """Rename a preset file. If active on any bus, updates the active preset reference."""
        renamed = self._preset_mgr.rename_preset(old_name, new_name)
        affected_buses: list[str] = []
        with self._lock:
            buses = self._settings.get("buses", {})
            for bid, b_cfg in buses.items():
                if b_cfg.get("active_preset") == old_name:
                    b_cfg["active_preset"] = renamed
                    affected_buses.append(bid)
        for bid in affected_buses:
            self._notify(f"buses.{bid}.active_preset", renamed)
        self._notify("preset.renamed", (old_name, renamed))
        if affected_buses:
            self._enqueue_persist(("write", None))
        return renamed

    # ── Multi-Bus Management ──────────────────────────────────────────

    def get_active_bus(self) -> str:
        """Return the ID of the currently active audio bus (e.g. 'bus_1')."""
        with self._lock:
            return str(self._settings.get("active_bus", "bus_1"))

    def set_active_bus(self, bus_id: str) -> None:
        """Switch active bus context."""
        with self._lock:
            buses = self._settings.get("buses", {})
            if bus_id not in buses:
                raise KeyError(f"Bus '{bus_id}' does not exist.")
            self._settings["active_bus"] = bus_id

        self._notify("active_bus", bus_id)
        self._enqueue_persist(("write", None))

    def get_buses(self) -> dict[str, dict[str, Any]]:
        """Return a copy of the multi-bus configuration dictionary."""
        with self._lock:
            return copy.deepcopy(self._settings.get("buses", {}))

    def get_bus(self, bus_id: str) -> dict[str, Any] | None:
        """Return configuration dictionary for a specific bus ID."""
        with self._lock:
            buses = self._settings.get("buses", {})
            if bus_id in buses:
                return copy.deepcopy(buses[bus_id])
            return None

    def add_bus(self, name: str | None = None, clone_from: str | None = None, max_buses: int | None = None) -> str:
        """Add a new independent audio bus. Returns the new bus ID."""
        limit = max_buses if max_buses is not None else MAX_BUSES
        with self._lock:
            buses = self._settings.get("buses", {})
            if len(buses) >= limit:
                raise ValueError(f"Cannot exceed maximum limit of {limit} buses.")

            existing_ids = set(buses.keys())
            idx = 1
            while f"bus_{idx}" in existing_ids:
                idx += 1
            new_id = f"bus_{idx}"

            display_name = name or f"Bus {idx}"

            template = self._default_bus_template
            bus_cfg = copy.deepcopy(template)
            bus_cfg["name"] = display_name

            if clone_from and clone_from in buses:
                source = buses[clone_from]
                if "dsp" in source:
                    bus_cfg["dsp"] = _merge(copy.deepcopy(template["dsp"]), source["dsp"])
                if "engine" in source:
                    bus_cfg["engine"] = _merge(copy.deepcopy(template["engine"]), source["engine"])
                if "active_preset" in source:
                    bus_cfg["active_preset"] = copy.deepcopy(source["active_preset"])

            bus_cfg["device"] = {"saved_input_name": None, "saved_output_name": None}

            self._settings.setdefault("buses", {})[new_id] = bus_cfg

        self._notify("bus.added", new_id)
        self._enqueue_persist(("write", None))
        return new_id

    def delete_bus(self, bus_id: str) -> str:
        """Delete an audio bus. Refuses if only 1 bus remains. Returns fallback active bus ID."""
        with self._lock:
            buses = self._settings.get("buses", {})
            if len(buses) <= 1:
                raise ValueError("Cannot delete the only remaining processing bus.")
            if bus_id not in buses:
                raise KeyError(f"Bus '{bus_id}' not found.")

            del self._settings["buses"][bus_id]

            current_active = self._settings.get("active_bus", "bus_1")
            fallback_active = current_active
            if current_active == bus_id:
                fallback_active = list(self._settings["buses"].keys())[0]
                self._settings["active_bus"] = fallback_active

            bg_target = self._settings.get("background_audio", {}).get("target_buses", [])
            bg_target_modified = False
            new_target_buses: list[str] = []
            if isinstance(bg_target, list) and bus_id in bg_target:
                new_target_buses = [b for b in bg_target if b != bus_id]
                self._settings.setdefault("background_audio", {})["target_buses"] = list(new_target_buses)
                bg_target_modified = True

            st_source = self._settings.get("sidetone", {}).get("source_bus")
            st_source_changed = False
            if st_source == bus_id:
                self._settings.setdefault("sidetone", {})["source_bus"] = fallback_active
                st_source_changed = True

        self._notify("bus.deleted", bus_id)
        if bg_target_modified:
            self._notify("background_audio.target_buses", list(new_target_buses))
        if fallback_active != current_active:
            self._notify("active_bus", fallback_active)
        if st_source_changed:
            self._notify("sidetone.source_bus", fallback_active)
        self._enqueue_persist(("write", None))
        return fallback_active

    def rename_bus(self, bus_id: str, new_name: str) -> None:
        """Rename an audio bus."""
        clean_name = new_name.strip()
        if not clean_name:
            clean_name = "Untitled Bus"
        with self._lock:
            if "buses" not in self._settings or bus_id not in self._settings["buses"]:
                raise KeyError(f"Bus '{bus_id}' not found.")
            self._settings["buses"][bus_id]["name"] = clean_name

        self._notify(f"buses.{bus_id}.name", clean_name)
        self._enqueue_persist(("write", None))

    # ── Reset and Persistence ─────────────────────────────────────────

    def factory_reset(self) -> None:
        """Restore bundled defaults in memory and remove the user override file."""
        with self._lock:
            self._settings = copy.deepcopy(self._defaults)
            self._settings["active_bus"] = "bus_1"
            snapshot = copy.deepcopy(self._settings)
            timings = self._extract_persist_timings(self._settings)
        self._update_persist_timings(*timings)
        self._enqueue_persist(("reset", None))
        self._notify("", copy.deepcopy(snapshot))

    def _enqueue_persist(self, command: _PersistCommand) -> None:
        action, _ = command
        with self._persist_cv:
            if self._closing:
                self._logger.warning("Ignoring persistence action %r after ConfigManager.close().", action)
                return
            if action == "reset":
                self._reset_pending = True
                self._pending_command = None
                self._first_write_time = None
                self._last_write_time = None
            else:
                now = time.monotonic()
                if self._first_write_time is None:
                    self._first_write_time = now
                self._last_write_time = now
                self._pending_command = command
            self._persist_cv.notify()

    def _persist_loop(self) -> None:
        while True:
            with self._persist_cv:
                while True:
                    if self._closing or self._reset_pending:
                        break
                    if self._pending_command is None:
                        self._persist_cv.wait()
                        continue

                    debounce_s = self._persist_debounce_s
                    max_delay_s = self._persist_max_delay_s
                    now = time.monotonic()
                    deadline = min(
                        (self._last_write_time or now) + debounce_s,
                        (self._first_write_time or now) + max_delay_s,
                    )
                    wait_time = deadline - now
                    if wait_time <= 0:
                        break

                    self._persist_cv.wait(timeout=wait_time)

                if self._reset_pending:
                    self._reset_pending = False
                    command: _PersistCommand | None = ("reset", None)
                elif self._pending_command is not None:
                    command = self._pending_command
                    self._pending_command = None
                    self._first_write_time = None
                    self._last_write_time = None
                elif self._closing:
                    return
                else:
                    continue

            if command is None:
                continue

            action, snapshot = command
            try:
                if action == "reset":
                    self.path.unlink(missing_ok=True)
                    self.path.with_suffix(".tmp").unlink(missing_ok=True)
                else:
                    if snapshot is None:
                        with self._lock:
                            snapshot = copy.deepcopy(self._settings)

                    delta = _diff(self._defaults, snapshot)
                    buses_delta: dict[str, Any] = {}
                    for bus_id, bus_cfg in snapshot.get("buses", {}).items():
                        buses_delta[bus_id] = _diff(self._default_bus_template, bus_cfg)
                    delta["buses"] = buses_delta
                    ensure_dir(self.path.parent)
                    temporary = self.path.with_suffix(".tmp")
                    with temporary.open("w", encoding="utf-8") as destination:
                        json.dump(delta, destination, indent=2, sort_keys=True)
                        destination.write("\n")

                    atomic_replace(temporary, self.path)

                    with self._persist_lock:
                        self._persist_write_count += 1
            except Exception as exc:
                self._logger.exception(f"Failed to persist configuration action {action}: {exc}")

    def close(self) -> None:
        """Flush queued persistence work during normal application shutdown."""
        with self._persist_cv:
            self._closing = True
            self._persist_cv.notify()
        try:
            timeout_s = float(self.get("persistence", "shutdown_timeout_ms")) / 1000.0
            if timeout_s <= 0:
                timeout_s = 2.0
        except (KeyError, TypeError, ValueError):
            timeout_s = 2.0
        self._worker.join(timeout=timeout_s)
