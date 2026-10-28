"""Startup-only configuration loading and asynchronous user-setting persistence."""
from __future__ import annotations

import copy
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from utils.logger import get_logger
from utils.preset_mgr import PresetManager

_PersistCommand = tuple[str, dict[str, Any] | None]
MAX_BUSES: int = 5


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
        if initial_settings is not None:
            base = copy.deepcopy(defaults)
            if "buses" in initial_settings:
                del base["buses"]
                template = defaults.get("buses", {}).get("bus_1", {})
                base["buses"] = {
                    bus_id: _merge(template, bus_data) if isinstance(bus_data, dict) else bus_data
                    for bus_id, bus_data in initial_settings["buses"].items()
                }
            self._settings = _merge(base, initial_settings)
        else:
            self._settings = copy.deepcopy(defaults)
        self.path = path
        self._preset_mgr = preset_mgr or PresetManager(path.parent / "presets")
        self._listeners: list[Callable[[str, Any], None]] = []
        self._lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._persist_cv = threading.Condition(self._persist_lock)
        self._pending_command: _PersistCommand | None = None
        self._closing = False
        self._first_write_time: float | None = None
        self._last_write_time: float | None = None
        self._persist_write_count: int = 0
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

        cls._migrate_legacy_overrides(overrides)

        template = defaults["buses"]["bus_1"]
        settings = copy.deepcopy(defaults)
        del settings["buses"]

        overrides_buses = overrides.get("buses")
        if isinstance(overrides_buses, dict) and overrides_buses:
            settings["buses"] = {
                bus_id: _merge(template, bus_override)
                for bus_id, bus_override in overrides_buses.items()
            }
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

        cls._migrate_legacy_settings(settings)
        cls._validate(settings)
        instance = cls(defaults, path, preset_mgr=preset_mgr, initial_settings=settings)

        # Ensure initial config file exists on disk if not already present
        if not path.exists():
            instance._enqueue_persist(("write", copy.deepcopy(settings)))

        return instance

    @staticmethod
    def _migrate_legacy_overrides(overrides: dict[str, Any]) -> None:
        """Migrate legacy top-level overrides into the target bus in place."""
        has_dsp = "dsp" in overrides
        has_preset = "active_preset" in overrides
        dev = overrides.get("device")
        has_dev_in = isinstance(dev, dict) and "saved_input_name" in dev
        has_dev_out = isinstance(dev, dict) and "saved_output_name" in dev
        eng = overrides.get("engine")
        legacy_eng_keys = [
            k for k in ("raw_input_gain", "input_gain", "output_gain", "force_mono")
            if isinstance(eng, dict) and k in eng
        ]

        if not (has_dsp or has_preset or has_dev_in or has_dev_out or legacy_eng_keys):
            return

        buses = overrides.get("buses")
        if not isinstance(buses, dict):
            buses = {}
            overrides["buses"] = buses

        active_bus = overrides.get("active_bus")
        if active_bus and active_bus in buses:
            target_bus = active_bus
        elif buses:
            target_bus = next(iter(buses.keys()))
        else:
            target_bus = "bus_1"

        target_cfg = buses.setdefault(target_bus, {})

        if has_dsp:
            legacy_dsp = overrides.pop("dsp")
            existing_bus_dsp = target_cfg.get("dsp")
            if isinstance(existing_bus_dsp, dict) and isinstance(legacy_dsp, dict):
                target_cfg["dsp"] = _merge(legacy_dsp, existing_bus_dsp)
            elif "dsp" not in target_cfg:
                target_cfg["dsp"] = copy.deepcopy(legacy_dsp)

        if has_preset:
            legacy_preset = overrides.pop("active_preset")
            if "active_preset" not in target_cfg:
                target_cfg["active_preset"] = legacy_preset

        if has_dev_in and isinstance(dev, dict):
            val = dev.pop("saved_input_name")
            target_dev = target_cfg.setdefault("device", {})
            if "saved_input_name" not in target_dev:
                target_dev["saved_input_name"] = val

        if has_dev_out and isinstance(dev, dict):
            val = dev.pop("saved_output_name")
            target_dev = target_cfg.setdefault("device", {})
            if "saved_output_name" not in target_dev:
                target_dev["saved_output_name"] = val

        if isinstance(eng, dict):
            for k in legacy_eng_keys:
                val = eng.pop(k)
                target_eng = target_cfg.setdefault("engine", {})
                if k not in target_eng:
                    target_eng[k] = val

    @staticmethod
    def _migrate_legacy_settings(settings: dict[str, Any]) -> None:
        """Perform one-time migrations for legacy configuration formats."""
        for b_cfg in settings.get("buses", {}).values():
            try:
                ir_cfg = b_cfg.get("dsp", {}).get("ir_convolution", {})
                if "mix" in ir_cfg and isinstance(ir_cfg["mix"], (int, float)):
                    if ir_cfg["mix"] > 1.0:
                        ir_cfg["mix"] = float(min(1.0, max(0.0, ir_cfg["mix"] / 100.0)))
                if "slots" not in ir_cfg:
                    ir_cfg["slots"] = []
                if "gain_db" not in ir_cfg:
                    ir_cfg["gain_db"] = 0.0
            except Exception:
                pass

    @staticmethod
    def _validate(settings: dict[str, Any]) -> None:

        audio = settings["audio"]
        if audio["target_rate"] != 48_000 or audio["frame_ms"] != 10:
            raise ValueError("The canonical audio format must remain 48 kHz with 10 ms frames.")
        if audio["queue_capacity"] < 1:
            raise ValueError("audio.queue_capacity must be positive.")
        if "adaptive_buffering" in audio:
            if not isinstance(audio["adaptive_buffering"], bool):
                raise ValueError("audio.adaptive_buffering must be a boolean.")
        if "input_backlog_max_frames" in audio:
            ib_max = audio["input_backlog_max_frames"]
            if not isinstance(ib_max, int) or isinstance(ib_max, bool) or not (2 <= ib_max <= 32):
                raise ValueError("audio.input_backlog_max_frames must be an integer between 2 and 32.")
        if "output_prefill_min_frames" in audio:
            out_min = audio["output_prefill_min_frames"]
            if not isinstance(out_min, int) or isinstance(out_min, bool) or out_min < 1:
                raise ValueError("audio.output_prefill_min_frames must be an integer >= 1.")
        if "output_prefill_max_frames" in audio:
            out_max = audio["output_prefill_max_frames"]
            out_min = audio.get("output_prefill_min_frames", 1)
            if not isinstance(out_max, int) or isinstance(out_max, bool) or not (out_min <= out_max <= 32):
                raise ValueError("audio.output_prefill_max_frames must be an integer between output_prefill_min_frames and 32.")
        if "output_trim_headroom_frames" in audio:
            trim_hr = audio["output_trim_headroom_frames"]
            if not isinstance(trim_hr, int) or isinstance(trim_hr, bool) or not (1 <= trim_hr <= 16):
                raise ValueError("audio.output_trim_headroom_frames must be an integer between 1 and 16.")
        if "adapt_down_after_s" in audio:
            adapt_down = audio["adapt_down_after_s"]
            if not isinstance(adapt_down, int) or isinstance(adapt_down, bool) or not (5 <= adapt_down <= 600):
                raise ValueError("audio.adapt_down_after_s must be an integer between 5 and 600.")

        if "performance" in settings:
            perf = settings["performance"]
            if "prepare_workers" in perf:
                workers = perf["prepare_workers"]
                if not isinstance(workers, int) or isinstance(workers, bool) or not (1 <= workers <= 4):
                    raise ValueError("performance.prepare_workers must be an integer between 1 and 4.")
            if "timer_resolution_ms" in perf:
                timer_res = perf["timer_resolution_ms"]
                if not isinstance(timer_res, int) or isinstance(timer_res, bool) or not (0 <= timer_res <= 15):
                    raise ValueError("performance.timer_resolution_ms must be an integer between 0 and 15.")
            if "disable_power_throttling" in perf:
                if not isinstance(perf["disable_power_throttling"], bool):
                    raise ValueError("performance.disable_power_throttling must be a boolean.")
            if "process_priority" in perf:
                priority = perf["process_priority"]
                if priority not in {"normal", "above_normal", "high"}:
                    raise ValueError("performance.process_priority must be one of 'normal', 'above_normal', 'high'.")
            if "mmcss_enabled" in perf:
                if not isinstance(perf["mmcss_enabled"], bool):
                    raise ValueError("performance.mmcss_enabled must be a boolean.")
            if "mmcss_task" in perf:
                task = perf["mmcss_task"]
                if not isinstance(task, str) or not task.strip():
                    raise ValueError("performance.mmcss_task must be a non-empty string.")
            if "mmcss_priority" in perf:
                mmcss_pri = perf["mmcss_priority"]
                if mmcss_pri not in {"normal", "high", "critical"}:
                    raise ValueError("performance.mmcss_priority must be one of 'normal', 'high', 'critical'.")
            if "gil_switch_interval_ms" in perf:
                gil_interval = perf["gil_switch_interval_ms"]
                if not isinstance(gil_interval, (int, float)) or isinstance(gil_interval, bool) or not (0.1 <= float(gil_interval) <= 10.0):
                    raise ValueError("performance.gil_switch_interval_ms must be a float between 0.1 and 10.0.")
            if "persist_debounce_ms" in perf:
                debounce = perf["persist_debounce_ms"]
                if not isinstance(debounce, int) or isinstance(debounce, bool) or not (0 <= debounce <= 5000):
                    raise ValueError("performance.persist_debounce_ms must be an integer between 0 and 5000.")
            if "persist_max_delay_ms" in perf:
                max_delay = perf["persist_max_delay_ms"]
                debounce = perf.get("persist_debounce_ms", 400)
                if not isinstance(max_delay, int) or isinstance(max_delay, bool) or not (debounce <= max_delay <= 30000):
                    raise ValueError("performance.persist_max_delay_ms must be an integer between persist_debounce_ms and 30000.")

    def get(self, *path: str) -> Any:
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
                full_path = ".".join(keys)
                raise KeyError(f"Configuration key '{full_path}' not found.")

    def get_default(self, *path: str) -> Any:
        with self._lock:
            keys: list[str] = []
            for part in path:
                if isinstance(part, str) and "." in part:
                    keys.extend(part.split("."))
                else:
                    keys.append(str(part))

            value: Any = self._defaults
            try:
                for key in keys:
                    value = value[key]
                return copy.deepcopy(value) if isinstance(value, (dict, list)) else value
            except (KeyError, TypeError, IndexError):
                full_path = ".".join(keys)
                raise KeyError(f"Default configuration key '{full_path}' not found in config-default.json.")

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

        for listener in tuple(self._listeners):
            try:
                listener(path, value)
            except Exception as exc:
                self._logger.exception(f"Config listener failed for {path}: {exc}")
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
            for listener in tuple(self._listeners):
                try:
                    listener(f"buses.{target}.dsp", target_dsp)
                    listener(f"buses.{target}.engine", target_engine)
                    listener(f"buses.{target}.active_preset", name)
                except Exception as exc:
                    self._logger.exception(f"Config listener failed on preset change: {exc}")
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
            bus_dsp = copy.deepcopy(bus_cfg.get("dsp", {}))
            bus_engine = {
                k: copy.deepcopy(bus_cfg.get("engine", {}).get(k))
                for k in ("raw_input_gain", "input_gain", "output_gain", "force_mono")
                if k in bus_cfg.get("engine", {})
            }
            payload = {
                "name": target_name,
                "description": description,
                "dsp": bus_dsp,
                "engine": bus_engine,
            }

        saved_name = self._preset_mgr.save_preset(target_name, payload, description=description)
        with self._lock:
            self._settings["buses"][target_bus]["active_preset"] = saved_name

        for listener in tuple(self._listeners):
            try:
                listener(f"buses.{target_bus}.active_preset", saved_name)
                listener("preset.saved", saved_name)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on preset.saved: {exc}")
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
            bus_dsp = copy.deepcopy(bus_cfg.get("dsp", {}))
            bus_engine = {
                k: copy.deepcopy(bus_cfg.get("engine", {}).get(k))
                for k in ("raw_input_gain", "input_gain", "output_gain", "force_mono")
                if k in bus_cfg.get("engine", {})
            }
            payload = {
                "name": name,
                "description": description,
                "dsp": bus_dsp,
                "engine": bus_engine,
            }

        created_name = self._preset_mgr.create_preset(name, payload, description=description)
        with self._lock:
            self._settings["buses"][target_bus]["active_preset"] = created_name

        for listener in tuple(self._listeners):
            try:
                listener(f"buses.{target_bus}.active_preset", created_name)
                listener("preset.created", created_name)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on preset.created: {exc}")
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

        for listener in tuple(self._listeners):
            try:
                listener("preset.deleted", name)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on preset.deleted: {exc}")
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
        for listener in tuple(self._listeners):
            try:
                for bid in affected_buses:
                    listener(f"buses.{bid}.active_preset", renamed)
                listener("preset.renamed", (old_name, renamed))
            except Exception as exc:
                self._logger.exception(f"Config listener failed on preset.renamed: {exc}")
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

        for listener in tuple(self._listeners):
            try:
                listener("active_bus", bus_id)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on active_bus change: {exc}")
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

    MAX_BUSES: int = 5

    def add_bus(self, name: str | None = None, clone_from: str | None = None, max_buses: int | None = None) -> str:
        """Add a new independent audio bus. Returns the new bus ID."""
        limit = max_buses if max_buses is not None else self.MAX_BUSES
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

            template = self._defaults["buses"]["bus_1"]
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

        for listener in tuple(self._listeners):
            try:
                listener("bus.added", new_id)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on add_bus: {exc}")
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

        for listener in tuple(self._listeners):
            try:
                listener("bus.deleted", bus_id)
                if bg_target_modified:
                    listener("background_audio.target_buses", list(new_target_buses))
                if fallback_active != current_active:
                    listener("active_bus", fallback_active)
                if st_source_changed:
                    listener("sidetone.source_bus", fallback_active)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on delete_bus: {exc}")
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

        for listener in tuple(self._listeners):
            try:
                listener(f"buses.{bus_id}.name", clean_name)
            except Exception as exc:
                self._logger.exception(f"Config listener failed on rename_bus: {exc}")
        self._enqueue_persist(("write", None))

    # ── Reset and Persistence ─────────────────────────────────────────

    def factory_reset(self) -> None:
        """Restore bundled defaults in memory and remove the user override file."""
        with self._lock:
            self._settings = copy.deepcopy(self._defaults)
            self._settings["active_bus"] = "bus_1"
            snapshot = copy.deepcopy(self._settings)
        listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener("", copy.deepcopy(snapshot))
            except Exception as exc:
                self._logger.exception(f"Config listener failed for full reset: {exc}")
        self._enqueue_persist(("reset", None))

    def _enqueue_persist(self, command: _PersistCommand) -> None:
        action, _ = command
        with self._persist_cv:
            if action == "reset":
                self._pending_command = command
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
                    if self._closing:
                        break
                    if self._pending_command is None:
                        self._persist_cv.wait()
                        continue

                    action, _ = self._pending_command
                    if action == "reset":
                        break

                    debounce_s = float(self.get("performance", "persist_debounce_ms")) / 1000.0
                    max_delay_s = float(self.get("performance", "persist_max_delay_ms")) / 1000.0
                    now = time.monotonic()
                    deadline = min(
                        (self._last_write_time or now) + debounce_s,
                        (self._first_write_time or now) + max_delay_s,
                    )
                    wait_time = deadline - now
                    if wait_time <= 0:
                        break

                    self._persist_cv.wait(timeout=wait_time)

                if self._closing and self._pending_command is None:
                    return

                command = self._pending_command
                self._pending_command = None
                self._first_write_time = None
                self._last_write_time = None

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

                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    delta = _diff(self._defaults, snapshot)
                    delta["buses"] = copy.deepcopy(snapshot["buses"])
                    temporary = self.path.with_suffix(".tmp")
                    with temporary.open("w", encoding="utf-8") as destination:
                        json.dump(delta, destination, indent=2, sort_keys=True)
                        destination.write("\n")

                    # Windows hardening: retry on PermissionError (antivirus/indexer)
                    for attempt in range(4):
                        try:
                            temporary.replace(self.path)
                            break
                        except PermissionError:
                            if attempt < 3:
                                time.sleep(0.02)
                            else:
                                raise

                    with self._persist_lock:
                        self._persist_write_count += 1
            except Exception as exc:
                self._logger.exception(f"Failed to persist configuration action {action}: {exc}")

    def close(self) -> None:
        """Flush queued persistence work during normal application shutdown."""
        with self._persist_cv:
            self._closing = True
            self._persist_cv.notify()
        self._worker.join(timeout=self.get("persistence", "shutdown_timeout_ms") / 1000)


