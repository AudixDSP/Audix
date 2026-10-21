"""VST3 plugin rack manager with asynchronous lazy loading and GUI orchestration."""
from __future__ import annotations

import os
import platform
import queue
import shutil
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from dsp.filters.vst3_host import VST3HostFilter, VST3PluginInstance
from utils.logger import get_logger

_pedalboard = None
_pedalboard_attempted = False


def _get_pedalboard():
    global _pedalboard, _pedalboard_attempted
    if not _pedalboard_attempted:
        _pedalboard_attempted = True
        try:
            import pedalboard
            _pedalboard = pedalboard
        except Exception:
            _pedalboard = None
    return _pedalboard


@dataclass
class VST3Item:
    """Represents a VST3 plugin slot in the rack."""
    item_id: str
    path: str
    name: str
    vendor: str = "Unknown"
    category: str = "Effect"
    enabled: bool = True
    dry_wet: float = 1.0
    latency_samples: int = 0
    plugin: Any = None
    error: str | None = None
    has_editor: bool = False
    channel_plugins: dict[int, Any] = field(default_factory=dict)

    def plugin_for(self, channel: int) -> Any:
        """Return the plugin instance for the given channel."""
        if channel == 0:
            return self.plugin
        return self.channel_plugins.get(channel)


def get_bundled_vst3_dir() -> Path:
    """Return the bundled read-only assets directory containing default VST3 plugins."""
    from utils.config import bundled_root

    return bundled_root() / "assets" / "vst3"


def get_vst3_dir() -> Path:
    """Return the read-only bundled directory containing VST3 plugins (side-effect free)."""
    return get_bundled_vst3_dir()


def get_user_vst3_dir(create: bool = False) -> Path:
    """Return the user-writable application VST3 plugins directory in app data.

    Side-effect free unless create=True.
    """
    from utils.config import user_config_path

    cfg_path = user_config_path("Audix")
    p = cfg_path.parent / "vst3"
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def get_vst3_search_paths() -> list[Path]:
    """Return search paths for VST3 plugins across user storage, bundled assets, and OS locations."""
    search_dirs: list[Path] = [
        get_user_vst3_dir(create=False),
        get_bundled_vst3_dir(),
    ]
    os_name = platform.system().lower()

    if os_name == "windows":
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        prog_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local_appdata = os.environ.get("LOCALAPPDATA", "")

        search_dirs.append(Path(prog_files) / "Common Files" / "VST3")
        if prog_files_x86:
            search_dirs.append(Path(prog_files_x86) / "Common Files" / "VST3")
        if local_appdata:
            search_dirs.append(Path(local_appdata) / "Programs" / "Common" / "VST3")

    elif os_name == "darwin":
        search_dirs.append(Path("/Library/Audio/Plug-Ins/VST3"))
        search_dirs.append(Path.home() / "Library/Audio/Plug-Ins/VST3")

    elif os_name == "linux":
        search_dirs.append(Path.home() / ".vst3")
        search_dirs.append(Path("/usr/lib/vst3"))
        search_dirs.append(Path("/usr/local/lib/vst3"))

    return search_dirs


def resolve_vst3_path(path_or_name: str | Path | None) -> Path | None:
    """Resolve a VST3 plugin path from absolute path, user VST3 dir, standard search paths, or stem match.

    Precedence order:
    1. Direct existing absolute path
    2. User VST3 directory (exact filename or bundle)
    3. Standard search paths (exact filename or bundle)
    4. Stem matching across user VST3 directory, then standard search paths

    Bare filenames are never resolved relative to the process CWD.
    """
    if not path_or_name:
        return None

    raw_path = Path(path_or_name)

    # 1. Existing absolute path
    if raw_path.is_absolute() and raw_path.exists():
        return raw_path

    search_dirs = get_vst3_search_paths()

    # 2. Exact relative path or filename in search paths (user dir checked first)
    for d in search_dirs:
        if d.is_dir():
            if not raw_path.is_absolute():
                cand = d / raw_path
                if cand.exists():
                    return cand
            cand_name = d / raw_path.name
            if cand_name.exists():
                return cand_name

    # 3. Stem matching (case-insensitive) across search directories
    target_stem = raw_path.stem.lower()
    for d in search_dirs:
        if not d.is_dir():
            continue
        try:
            for item in d.glob("**/*.vst3"):
                if item.stem.lower() == target_stem:
                    return item
        except Exception:
            pass

    return None


def validate_vst3_path(path_or_name: str | Path | None) -> tuple[bool, str | None]:
    """Validate a VST3 plugin file or bundle off the audio thread.

    Rejects files that:
    - Are None or empty
    - Cannot be resolved or do not exist
    - Do not have .vst3 extension
    """
    if not path_or_name:
        return False, "No VST3 plugin path specified"

    resolved = resolve_vst3_path(path_or_name)
    if resolved is None or not resolved.exists():
        return False, f"VST3 plugin not found: {path_or_name}"

    if resolved.suffix.lower() != ".vst3":
        return False, f"File does not have .vst3 extension: {resolved.name}"

    return True, None


def sanitize_vst3_name(name: str) -> str:
    """Strip illegal characters and normalize name for filesystem storage."""
    import re

    clean = re.sub(r'[\\/*?:"<>|]', "", name)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean if clean else "Untitled Plugin"


def import_vst3(source_path: str | Path, overwrite: bool = False) -> Path:
    """Import a VST3 plugin file or bundle directory into the user VST3 storage directory."""
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"Source VST3 not found: {src}")

    if src.suffix.lower() != ".vst3":
        raise ValueError(f"Source file must have .vst3 extension: {src.name}")

    clean_stem = sanitize_vst3_name(src.stem)
    dest_name = clean_stem + ".vst3"

    dest_dir = get_user_vst3_dir(create=True)
    dest_path = dest_dir / dest_name

    if src.resolve() == dest_path.resolve():
        return dest_path

    if dest_path.exists():
        if not overwrite:
            raise FileExistsError(f"Plugin already exists in user VST3 directory: {dest_path.name}")
        if dest_path.is_dir():
            shutil.rmtree(dest_path)
        else:
            dest_path.unlink()

    if src.is_dir():
        shutil.copytree(src, dest_path)
    else:
        shutil.copy2(src, dest_path)

    return dest_path


def is_user_vst3(path_or_name: str | Path | None) -> bool:
    """Return True if path_or_name resolves to a plugin in the user-writable VST3 directory."""
    if not path_or_name:
        return False
    resolved = resolve_vst3_path(path_or_name)
    if resolved is None:
        return False
    user_dir = get_user_vst3_dir(create=False).resolve()
    try:
        resolved.resolve().relative_to(user_dir)
        return True
    except ValueError:
        return False


def is_bundled_vst3(path_or_name: str | Path | None) -> bool:
    """Return True if path_or_name resolves to a plugin in the bundled assets directory."""
    if not path_or_name:
        return False
    resolved = resolve_vst3_path(path_or_name)
    if resolved is None:
        return False
    bundled_dir = get_bundled_vst3_dir().resolve()
    try:
        resolved.resolve().relative_to(bundled_dir)
        return True
    except ValueError:
        return False


def delete_user_vst3(path_or_name: str | Path) -> bool:
    """Delete a user-managed VST3 file or bundle from user storage. Built-in/system plugins cannot be deleted."""
    if not is_user_vst3(path_or_name):
        return False
    resolved = resolve_vst3_path(path_or_name)
    if resolved is None or not resolved.exists():
        return False
    if resolved.is_dir():
        shutil.rmtree(resolved)
    else:
        resolved.unlink()
    return True


class VST3Manager:
    """Manages VST3 plugin lifecycle, asynchronous loading, and filter synchronization.

    Adheres strictly to the Audix architectural blueprint:
    - §1.1 / §1.3: Lazy loading happens on dedicated background threads, completely
      isolated from both Tier-1 hardware callbacks and Tier-2 audio processing.
    - §4.2: State is published to Tier-2 filters via immutable snapshots (Copy-On-Write).
    - §10: Dependencies for optional VST3 hosting are resolved lazily on demand.
    """

    get_bundled_vst3_dir = staticmethod(get_bundled_vst3_dir)
    get_vst3_dir = staticmethod(get_vst3_dir)
    get_user_vst3_dir = staticmethod(get_user_vst3_dir)
    get_vst3_search_paths = staticmethod(get_vst3_search_paths)
    resolve_vst3_path = staticmethod(resolve_vst3_path)
    validate_vst3_path = staticmethod(validate_vst3_path)
    import_vst3 = staticmethod(import_vst3)
    is_user_vst3 = staticmethod(is_user_vst3)
    is_bundled_vst3 = staticmethod(is_bundled_vst3)
    sanitize_vst3_name = staticmethod(sanitize_vst3_name)
    delete_user_vst3 = staticmethod(delete_user_vst3)

    def __init__(
        self,
        config=None,
        bus_id: str = "bus_1",
        main_thread_runner: Callable[[Callable[[], Any]], Any] | None = None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._config = config
        self._bus_id = str(bus_id)

        self._master_enabled: bool = False
        self._master_dry_wet: float = 1.0
        if config:
            dsp_vst3 = config.get("buses", self._bus_id, "dsp", "vst3")
            if isinstance(dsp_vst3, dict):
                self._master_enabled = bool(dsp_vst3.get("enabled", False))
                self._master_dry_wet = float(dsp_vst3.get("dry_wet", 1.0))

        self._items: list[VST3Item] = []
        self._attached_filters: list[VST3HostFilter] = []
        self._required_channels: set[int] = set()
        self._lock = threading.Lock()

        # GUI window tracking
        self._active_gui_id: str | None = None
        self._active_gui_event: threading.Event | None = None
        self._gui_lock = threading.Lock()

        # Main thread dispatcher (used by Qt UI to ensure JUCE binds to main thread)
        self._main_thread_runner = main_thread_runner

        # Change callbacks
        self._change_listeners: list[Callable[[], None]] = []

        # Background worker for lazy disk/DLL loading outside audio thread (§10)
        self._load_queue: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._worker_thread = threading.Thread(target=self._load_worker, name=f"vst3-loader-{self._bus_id}", daemon=True)
        self._worker_thread.start()

        # Restore saved rack plugins from config (§10)
        if config:
            dsp_vst3 = config.get("buses", self._bus_id, "dsp", "vst3")
            if isinstance(dsp_vst3, dict):
                saved_plugins = dsp_vst3.get("plugins", [])
                if isinstance(saved_plugins, list):
                    for p_entry in saved_plugins:
                        if isinstance(p_entry, dict) and "path" in p_entry:
                            p_path = p_entry["path"]
                            p_enabled = bool(p_entry.get("enabled", True))
                            p_dw = float(p_entry.get("dry_wet", 1.0))
                            p_params = p_entry.get("parameters") if isinstance(p_entry.get("parameters"), dict) else None
                            self._load_queue.put((str(p_path), None, p_enabled, p_dw, False, p_params))

        if config:
            try:
                config.subscribe(self._on_config_changed)
            except Exception:
                pass

    @property
    def bus_id(self) -> str:
        """Return the ID of the audio bus owning this VST3 rack."""
        return self._bus_id

    def set_main_thread_runner(self, runner: Callable[[Callable[[], Any]], Any] | None) -> None:
        """Register a dispatcher that schedules callable execution on the UI main thread.
        
        Required for GUI mode so JUCE MessageManager binds to the main OS UI thread.
        """
        self._main_thread_runner = runner

    @staticmethod
    def _snapshot_parameters(plugin: Any) -> dict[str, Any]:
        """Extract parameter names and values from a plugin instance."""
        params_map: dict[str, Any] = {}
        if plugin and hasattr(plugin, "parameters"):
            try:
                for _, param in plugin.parameters.items():
                    p_val = getattr(plugin, param.python_name, None)
                    if isinstance(p_val, bool):
                        params_map[param.python_name] = bool(p_val)
                    elif isinstance(p_val, (int, float)):
                        params_map[param.python_name] = float(p_val)
                    elif isinstance(p_val, str):
                        params_map[param.python_name] = str(p_val)
            except Exception:
                pass
        return params_map

    def _save_rack_config(self) -> None:
        """Persist current rack plugins metadata and parameter states into ConfigManager."""
        if not self._config:
            return
        with self._lock:
            data = []
            for it in self._items:
                params_map = self._snapshot_parameters(it.plugin)
                data.append(
                    {
                        "path": it.path,
                        "name": it.name,
                        "enabled": it.enabled,
                        "dry_wet": it.dry_wet,
                        "parameters": params_map,
                    }
                )
        self._config.set(f"buses.{self._bus_id}.dsp.vst3.plugins", data)

    @property
    def master_enabled(self) -> bool:
        return self._master_enabled

    @property
    def master_dry_wet(self) -> float:
        return self._master_dry_wet

    @property
    def items(self) -> list[VST3Item]:
        with self._lock:
            return list(self._items)

    def is_available(self) -> bool:
        """Check whether native VST3 hosting dependencies are available."""
        return _get_pedalboard() is not None

    def subscribe_changes(self, callback: Callable[[], None]) -> None:
        """Subscribe to rack mutation events."""
        if callback not in self._change_listeners:
            self._change_listeners.append(callback)

    def unsubscribe_changes(self, callback: Callable[[], None]) -> None:
        if callback in self._change_listeners:
            self._change_listeners.remove(callback)

    def _notify_changes(self) -> None:
        for cb in list(self._change_listeners):
            try:
                cb()
            except Exception:
                pass

    def create_filter(
        self, channel: int = 0, frame_samples: int = 480, sample_rate: int = 48000
    ) -> VST3HostFilter:
        """Create a VST3HostFilter registered to this manager."""
        settings = {
            "enabled": self._master_enabled,
            "dry_wet": self._master_dry_wet,
        }
        flt = VST3HostFilter(frame_samples, 1, sample_rate, settings)
        flt.channel = channel
        with self._lock:
            self._attached_filters.append(flt)
            if channel > 0:
                self._required_channels.add(channel)
                for it in self._items:
                    self._load_queue.put(("__clone__", it.item_id, channel))
            self._sync_filters_locked()
        return flt

    def unregister_filter(self, flt: VST3HostFilter) -> None:
        with self._lock:
            if flt in self._attached_filters:
                self._attached_filters.remove(flt)
                ch = flt.channel
                if not any(f.channel == ch for f in self._attached_filters):
                    self._required_channels.discard(ch)
                    for it in self._items:
                        it.channel_plugins.pop(ch, None)
                    self._sync_filters_locked()

    def _sync_filters_locked(self) -> None:
        """Create an immutable snapshot of active plugins per filter and swap (COW)."""
        for flt in self._attached_filters:
            flt.enabled = self._master_enabled
            flt.dry_wet = self._master_dry_wet
            snapshot = []
            for it in self._items:
                plugin = it.plugin_for(flt.channel)
                if plugin is None:
                    continue
                snapshot.append(
                    VST3PluginInstance(
                        plugin_id=it.item_id,
                        path=it.path,
                        name=it.name,
                        enabled=it.enabled,
                        dry_wet=it.dry_wet,
                        plugin=plugin,
                        reported_latency=it.latency_samples,
                    )
                )
            flt.set_plugins(tuple(snapshot))

    def set_master_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._master_enabled = bool(enabled)
            self._sync_filters_locked()
        if self._config:
            self._config.set(f"buses.{self._bus_id}.dsp.vst3.enabled", self._master_enabled)
        self._notify_changes()

    def set_master_dry_wet(self, dry_wet: float) -> None:
        clamped = float(max(0.0, min(1.0, dry_wet)))
        with self._lock:
            self._master_dry_wet = clamped
            self._sync_filters_locked()
        if self._config:
            self._config.set(f"buses.{self._bus_id}.dsp.vst3.dry_wet", self._master_dry_wet)
        self._notify_changes()

    def set_plugin_enabled(self, item_id: str, enabled: bool) -> None:
        with self._lock:
            for it in self._items:
                if it.item_id == item_id:
                    it.enabled = bool(enabled)
                    break
            self._sync_filters_locked()
        self._save_rack_config()
        self._notify_changes()

    def set_plugin_dry_wet(self, item_id: str, dry_wet: float) -> None:
        clamped = float(max(0.0, min(1.0, dry_wet)))
        with self._lock:
            for it in self._items:
                if it.item_id == item_id:
                    it.dry_wet = clamped
                    break
            self._sync_filters_locked()
        self._save_rack_config()
        self._notify_changes()

    def reorder_plugin(self, from_index: int, to_index: int) -> None:
        with self._lock:
            if 0 <= from_index < len(self._items) and 0 <= to_index < len(self._items):
                item = self._items.pop(from_index)
                self._items.insert(to_index, item)
                self._sync_filters_locked()
        self._save_rack_config()
        self._notify_changes()

    def remove_plugin(self, item_id: str) -> None:
        self.close_plugin_editor(item_id)
        with self._lock:
            for i, it in enumerate(self._items):
                if it.item_id == item_id:
                    self._items.pop(i)
                    break
            self._sync_filters_locked()
        self._save_rack_config()
        self._notify_changes()

    def clear_rack(self) -> None:
        self.close_plugin_editor()
        with self._lock:
            self._items.clear()
            self._sync_filters_locked()
        self._save_rack_config()
        self._notify_changes()

    def _replace_rack(self, plugins: list[dict[str, Any]] | None) -> None:
        self.close_plugin_editor()
        while True:
            try:
                self._load_queue.get_nowait()
                self._load_queue.task_done()
            except queue.Empty:
                break
        with self._lock:
            for it in self._items:
                if it.plugin is not None and hasattr(it.plugin, "release"):
                    try:
                        it.plugin.release()
                    except Exception:
                        pass
                for ch_plug in it.channel_plugins.values():
                    if ch_plug is not None and hasattr(ch_plug, "release"):
                        try:
                            ch_plug.release()
                        except Exception:
                            pass
            self._items.clear()
            self._sync_filters_locked()

        if isinstance(plugins, list):
            for p_entry in plugins:
                if isinstance(p_entry, dict) and "path" in p_entry:
                    p_path = p_entry["path"]
                    p_enabled = bool(p_entry.get("enabled", True))
                    p_dw = float(p_entry.get("dry_wet", 1.0))
                    p_params = (
                        p_entry.get("parameters")
                        if isinstance(p_entry.get("parameters"), dict)
                        else None
                    )
                    self._load_queue.put((str(p_path), None, p_enabled, p_dw, False, p_params))

        self._notify_changes()

    def _on_config_changed(self, path: str, value: Any) -> None:
        p = f"buses.{self._bus_id}.dsp"

        if path == p + ".vst3.plugins":
            return

        if path == p + ".vst3.enabled":
            new_val = bool(value)
            changed = False
            with self._lock:
                if new_val != self._master_enabled:
                    self._master_enabled = new_val
                    self._sync_filters_locked()
                    changed = True
            if changed:
                self._notify_changes()
            return

        if path == p + ".vst3.dry_wet":
            try:
                clamped = float(max(0.0, min(1.0, float(value))))
            except (TypeError, ValueError):
                return
            changed = False
            with self._lock:
                if clamped != self._master_dry_wet:
                    self._master_dry_wet = clamped
                    self._sync_filters_locked()
                    changed = True
            if changed:
                self._notify_changes()
            return

        vst3_dict = None
        if path == p + ".vst3":
            if isinstance(value, dict):
                vst3_dict = value
        elif path == p:
            if isinstance(value, dict):
                vst3_dict = value.get("vst3")
        elif path == "":
            if isinstance(value, dict):
                try:
                    buses = value.get("buses")
                    if isinstance(buses, dict) and self._bus_id in buses:
                        vst3_dict = buses[self._bus_id]["dsp"]["vst3"]
                except (KeyError, TypeError):
                    vst3_dict = None

        if not isinstance(vst3_dict, dict):
            return

        master_changed = False
        with self._lock:
            if "enabled" in vst3_dict:
                new_enabled = bool(vst3_dict["enabled"])
                if new_enabled != self._master_enabled:
                    self._master_enabled = new_enabled
                    master_changed = True

            if "dry_wet" in vst3_dict:
                try:
                    new_dw = float(max(0.0, min(1.0, float(vst3_dict["dry_wet"]))))
                    if new_dw != self._master_dry_wet:
                        self._master_dry_wet = new_dw
                        master_changed = True
                except (TypeError, ValueError):
                    pass

            if master_changed:
                self._sync_filters_locked()

        plugins = vst3_dict.get("plugins")
        if isinstance(plugins, list):
            target_sig = [
                (str(item.get("path", "")), bool(item.get("enabled", True)), float(item.get("dry_wet", 1.0)))
                for item in plugins
                if isinstance(item, dict) and "path" in item
            ]
            with self._lock:
                current_sig = [
                    (str(it.path), bool(it.enabled), float(it.dry_wet))
                    for it in self._items
                ]
            with self._load_queue.mutex:
                for task in self._load_queue.queue:
                    if isinstance(task, tuple) and len(task) > 0 and task[0] == "__clone__":
                        continue
                    if len(task) >= 4:
                        current_sig.append((str(task[0]), bool(task[2]), float(task[3])))
                    elif len(task) >= 1:
                        current_sig.append((str(task[0]), True, 1.0))

            differ = False
            if len(target_sig) != len(current_sig):
                differ = True
            else:
                for (tp, te, tdw), (cp, ce, cdw) in zip(target_sig, current_sig):
                    if tp != cp or te != ce or abs(tdw - cdw) > 1e-4:
                        differ = True
                        break

            if differ:
                self._replace_rack(plugins)
            elif master_changed:
                self._notify_changes()
        elif master_changed:
            self._notify_changes()

    def close(self) -> None:
        """Close any open plugin editor and release all loaded plugins in this rack."""
        if self._config:
            try:
                self._config.unsubscribe(self._on_config_changed)
            except Exception:
                pass
        self.close_plugin_editor()
        with self._lock:
            for it in self._items:
                if it.plugin is not None and hasattr(it.plugin, "release"):
                    try:
                        it.plugin.release()
                    except Exception:
                        pass
                for ch_plug in it.channel_plugins.values():
                    if ch_plug is not None and hasattr(ch_plug, "release"):
                        try:
                            ch_plug.release()
                        except Exception:
                            pass
            self._items.clear()
            self._sync_filters_locked()

    def load_plugin_async(
        self,
        path: str | Path,
        on_complete: Callable[[bool, str, VST3Item | None], None] | None = None,
        enabled: bool = True,
        dry_wet: float = 1.0,
    ) -> None:
        """Load or enqueue plugin loading on the main thread for JUCE MessageManager GUI compatibility."""
        if threading.current_thread() is threading.main_thread():
            success, msg, item = self._load_plugin_sync(
                str(path), enabled=enabled, dry_wet=dry_wet, save_to_config=True
            )
            if on_complete:
                try:
                    on_complete(success, msg, item)
                except Exception:
                    pass
        else:
            self._load_queue.put((str(path), on_complete, enabled, dry_wet, True))

    def wait_for_loads(self, timeout: float = 2.0) -> bool:
        """Wait for enqueued background plugin loads to complete."""
        start = time.time()
        while not self._load_queue.empty() or self._load_queue.unfinished_tasks > 0:
            if time.time() - start > timeout:
                return False
            time.sleep(0.01)
        return True

    def _run_load_task(
        self,
        path_str: str,
        enabled: bool,
        dry_wet: float,
        save_after: bool,
        callback: Callable[[bool, str, VST3Item | None], None] | None,
        parameter_values: dict[str, Any] | None = None,
    ) -> None:
        success, msg, item = self._load_plugin_sync(
            path_str,
            enabled=enabled,
            dry_wet=dry_wet,
            save_to_config=save_after,
            parameter_values=parameter_values,
        )
        if callback:
            try:
                callback(success, msg, item)
            except Exception:
                pass

    def _clone_item_for_channel(self, item_id: str, channel: int) -> None:
        """Clone an existing canonical plugin for a specific channel on the loader thread."""
        with self._lock:
            if channel not in self._required_channels:
                return
            item = next((it for it in self._items if it.item_id == item_id), None)
            if item is None or item.plugin is None:
                return
            canonical_plugin = item.plugin
            item_path = item.path

        state = None
        try:
            state = getattr(canonical_plugin, "raw_state", None)
        except Exception:
            state = None

        param_values = None if state else self._snapshot_parameters(canonical_plugin)
        try:
            clone = self._instantiate_plugin(
                Path(item_path),
                parameter_values=param_values,
                raw_state=state,
            )
        except Exception as exc:
            self._logger.exception(f"Failed to clone plugin for channel {channel}: {exc}")
            return

        with self._lock:
            if channel not in self._required_channels:
                if hasattr(clone, "release"):
                    try:
                        clone.release()
                    except Exception:
                        pass
                return
            item = next((it for it in self._items if it.item_id == item_id), None)
            if item is None:
                if hasattr(clone, "release"):
                    try:
                        clone.release()
                    except Exception:
                        pass
                return
            item.channel_plugins[channel] = clone
            self._sync_filters_locked()

        self._notify_changes()

    def _load_worker(self) -> None:
        """Background worker thread executing disk I/O and DLL loading (§1.1, §10)."""
        while True:
            try:
                task = self._load_queue.get()
                if isinstance(task, tuple) and len(task) > 0 and task[0] == "__clone__":
                    _, item_id, channel = task
                    if self._main_thread_runner is not None:
                        self._main_thread_runner(
                            lambda i=item_id, c=channel: self._clone_item_for_channel(i, c)
                        )
                    else:
                        self._clone_item_for_channel(item_id, channel)
                    self._load_queue.task_done()
                    continue

                if len(task) == 2:
                    path_str, callback = task
                    enabled, dry_wet, save_after, params = True, 1.0, True, None
                elif len(task) == 5:
                    path_str, callback, enabled, dry_wet, save_after = task
                    params = None
                else:
                    path_str, callback, enabled, dry_wet, save_after, params = task

                if self._main_thread_runner is not None:
                    self._main_thread_runner(
                        lambda p=path_str, e=enabled, dw=dry_wet, s=save_after, cb=callback, pm=params: self._run_load_task(
                            p, e, dw, s, cb, pm
                        )
                    )
                else:
                    self._run_load_task(path_str, enabled, dry_wet, save_after, callback, params)
                self._load_queue.task_done()
            except Exception as e:
                self._logger.exception(f"Unexpected error in VST3 loader worker: {e}")

    def _instantiate_plugin(
        self,
        resolved_path: Path | str,
        parameter_values: dict[str, Any] | None = None,
        raw_state: bytes | None = None,
    ) -> Any:
        pb = _get_pedalboard()
        if pb is None:
            raise RuntimeError("Pedalboard package is not installed.")

        plugin_inst = pb.load_plugin(str(resolved_path))
        if raw_state is not None and hasattr(plugin_inst, "raw_state"):
            try:
                plugin_inst.raw_state = raw_state
            except Exception as e:
                self._logger.warning(f"Failed to restore raw_state on plugin: {e}")
        if parameter_values and hasattr(plugin_inst, "parameters"):
            for p_name, p_val in parameter_values.items():
                try:
                    if hasattr(plugin_inst, p_name):
                        setattr(plugin_inst, p_name, p_val)
                except Exception:
                    pass

        name = getattr(plugin_inst, "name", None) or Path(resolved_path).stem
        try:
            prime_buf = np.zeros((2, 480), dtype=np.float32)
            for _ in range(2):
                plugin_inst.process(prime_buf, 48000, reset=False)
            if hasattr(plugin_inst, "reset"):
                plugin_inst.reset()
        except Exception as e:
            self._logger.warning(f"Plugin priming warning for '{name}': {e}")

        return plugin_inst

    def _load_plugin_sync(
        self,
        path_str: str,
        enabled: bool = True,
        dry_wet: float = 1.0,
        save_to_config: bool = True,
        parameter_values: dict[str, Any] | None = None,
    ) -> tuple[bool, str, VST3Item | None]:
        pb = _get_pedalboard()
        if pb is None:
            err = "Pedalboard package is not installed. Run 'pip install pedalboard' to enable VST3 hosting."
            self._logger.warning(err)
            return False, err, None

        resolved = resolve_vst3_path(path_str)
        if resolved is None or not resolved.exists():
            err = f"Plugin file not found: {path_str}"
            self._logger.warning(err)
            return False, err, None

        try:
            plugin_inst = self._instantiate_plugin(
                resolved,
                parameter_values=parameter_values,
                raw_state=None,
            )

            name = getattr(plugin_inst, "name", None) or resolved.stem
            vendor = getattr(plugin_inst, "manufacturer_name", None) or "Unknown"
            category = getattr(plugin_inst, "category", None) or "Effect"
            latency = getattr(plugin_inst, "reported_latency_samples", 0)
            has_editor = hasattr(plugin_inst, "show_editor")

            item = VST3Item(
                item_id=str(uuid.uuid4()),
                path=str(resolved),
                name=name,
                vendor=vendor,
                category=category,
                enabled=enabled,
                dry_wet=dry_wet,
                latency_samples=latency,
                plugin=plugin_inst,
                has_editor=has_editor,
            )

            with self._lock:
                self._items.append(item)
                for ch in self._required_channels:
                    self._load_queue.put(("__clone__", item.item_id, ch))
                self._sync_filters_locked()

            if save_to_config:
                self._save_rack_config()

            self._notify_changes()
            self._logger.info(f"Loaded VST3 plugin '{name}' from {resolved}")
            return True, f"Successfully loaded {name}", item

        except Exception as exc:
            err = f"Failed to load VST3 plugin '{resolved.name}': {exc}"
            self._logger.exception(err)
            return False, err, None

    def set_plugin_parameter(self, item_id: str, name: str, value: Any) -> None:
        """Set parameter value across canonical plugin and all channel instances."""
        with self._lock:
            item = next((it for it in self._items if it.item_id == item_id), None)
            if not item:
                return
            if item.plugin is not None:
                try:
                    setattr(item.plugin, name, value)
                except Exception:
                    pass
            for clone in list(item.channel_plugins.values()):
                if clone is not None:
                    try:
                        setattr(clone, name, value)
                    except Exception:
                        pass
        self._save_rack_config()

    def refresh_channel_instances(self, item_id: str) -> None:
        """Schedule re-cloning of all channel instances for an item from canonical raw_state."""
        with self._lock:
            item = next((it for it in self._items if it.item_id == item_id), None)
            if item is None or item.plugin is None:
                return
            target_channels = set(item.channel_plugins.keys()) | set(self._required_channels)
            for ch in target_channels:
                self._load_queue.put(("__clone__", item.item_id, ch))

    # ── Native Plugin GUI Management (Requirement 3) ───────────────────

    def open_plugin_editor(
        self,
        item_id: str,
        on_close: Callable[[], None] | None = None,
    ) -> tuple[bool, str]:
        """Safely open native plugin GUI on the current (main Qt) thread.

        Pedalboard releases the GIL during window execution, ensuring the Tier-2
        real-time audio processing thread runs continuously without interruption.
        """
        with self._gui_lock:
            if self._active_gui_id is not None:
                return False, "Another plugin GUI window is already open."

            item = None
            with self._lock:
                for it in self._items:
                    if it.item_id == item_id:
                        item = it
                        break

            if not item:
                return False, "Plugin not found in rack."

            if not item.plugin or not hasattr(item.plugin, "show_editor"):
                return False, f"Plugin '{item.name}' does not provide a native graphical interface."

            close_event = threading.Event()
            self._active_gui_id = item_id
            self._active_gui_event = close_event

        try:
            self._logger.info(f"Opening native GUI for VST3 plugin '{item.name}'")
            # This pumps the native message loop and blocks only the caller thread,
            # while Tier-2 audio processing runs concurrently with zero stalls.
            item.plugin.show_editor(close_event)
            return True, "Window closed normally."
        except Exception as exc:
            err = f"Error displaying plugin GUI: {exc}"
            self._logger.warning(err)
            return False, err
        finally:
            with self._gui_lock:
                self._active_gui_id = None
                self._active_gui_event = None
            self.refresh_channel_instances(item_id)
            if on_close:
                try:
                    on_close()
                except Exception:
                    pass

    def close_plugin_editor(self, item_id: str | None = None) -> None:
        """Programmatically close any currently open plugin GUI window."""
        with self._gui_lock:
            if self._active_gui_id is not None:
                if item_id is None or self._active_gui_id == item_id:
                    if self._active_gui_event is not None:
                        self._active_gui_event.set()

    def is_editor_open(self, item_id: str | None = None) -> bool:
        with self._gui_lock:
            if item_id is None:
                return self._active_gui_id is not None
            return self._active_gui_id == item_id

    # ── Standard System VST3 Scanner ────────────────────────────────────

    @staticmethod
    def scan_standard_paths() -> list[Path]:
        """Scan standard operating system locations and user VST3 directory for installed plugins."""
        search_dirs = get_vst3_search_paths()
        found_plugins: list[Path] = []
        for d in search_dirs:
            if not d.exists() or not d.is_dir():
                continue
            try:
                # On Windows/macOS, .vst3 can be either a directory bundle or a direct file
                for item in d.glob("**/*.vst3"):
                    # Avoid traversing inside an already matched .vst3 bundle
                    if any(item != found and found in item.parents for found in found_plugins):
                        continue
                    found_plugins.append(item)
            except Exception:
                pass

        return sorted(list(set(found_plugins)))
