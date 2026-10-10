"""VST3 plugin rack manager with asynchronous lazy loading and GUI orchestration."""
from __future__ import annotations

import os
import platform
import queue
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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


class VST3Manager:
    """Manages VST3 plugin lifecycle, asynchronous loading, and filter synchronization.

    Adheres strictly to the Audix architectural blueprint:
    - §1.1 / §1.3: Lazy loading happens on dedicated background threads, completely
      isolated from both Tier-1 hardware callbacks and Tier-2 audio processing.
    - §4.2: State is published to Tier-2 filters via immutable snapshots (Copy-On-Write).
    - §10: Dependencies for optional VST3 hosting are resolved lazily on demand.
    """

    def __init__(self, config=None) -> None:
        self._logger = get_logger(__name__)
        self._config = config

        self._master_enabled: bool = False
        self._master_dry_wet: float = 1.0
        if config:
            dsp_vst3 = config.get("dsp", "vst3", default={})
            if isinstance(dsp_vst3, dict):
                self._master_enabled = bool(dsp_vst3.get("enabled", False))
                self._master_dry_wet = float(dsp_vst3.get("dry_wet", 1.0))

        self._items: list[VST3Item] = []
        self._attached_filters: list[VST3HostFilter] = []
        self._lock = threading.Lock()

        # Background worker for lazy disk/DLL loading outside audio thread (§10)
        self._load_queue: queue.Queue[tuple[str, Callable[[bool, str, VST3Item | None], None] | None]] = queue.Queue()
        self._worker_thread = threading.Thread(target=self._load_worker, name="vst3-loader", daemon=True)
        self._worker_thread.start()

        # GUI window tracking
        self._active_gui_id: str | None = None
        self._active_gui_event: threading.Event | None = None
        self._gui_lock = threading.Lock()

        # Change callbacks
        self._change_listeners: list[Callable[[], None]] = []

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
        with self._lock:
            self._attached_filters.append(flt)
            self._sync_filters_locked()
        return flt

    def unregister_filter(self, flt: VST3HostFilter) -> None:
        with self._lock:
            if flt in self._attached_filters:
                self._attached_filters.remove(flt)

    def _sync_filters_locked(self) -> None:
        """Create an immutable snapshot of active plugins and swap it into all filters (COW)."""
        snapshot = []
        for it in self._items:
            if it.plugin is not None:
                snapshot.append(
                    VST3PluginInstance(
                        plugin_id=it.item_id,
                        path=it.path,
                        name=it.name,
                        enabled=it.enabled,
                        dry_wet=it.dry_wet,
                        plugin=it.plugin,
                        reported_latency=it.latency_samples,
                    )
                )

        snapshot_tuple = tuple(snapshot)
        for flt in self._attached_filters:
            flt.enabled = self._master_enabled
            flt.dry_wet = self._master_dry_wet
            flt.set_plugins(snapshot_tuple)

    def set_master_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._master_enabled = bool(enabled)
            self._sync_filters_locked()
        if self._config:
            self._config.set("dsp.vst3.enabled", self._master_enabled)
        self._notify_changes()

    def set_master_dry_wet(self, dry_wet: float) -> None:
        clamped = float(max(0.0, min(1.0, dry_wet)))
        with self._lock:
            self._master_dry_wet = clamped
            self._sync_filters_locked()
        if self._config:
            self._config.set("dsp.vst3.dry_wet", self._master_dry_wet)
        self._notify_changes()

    def set_plugin_enabled(self, item_id: str, enabled: bool) -> None:
        with self._lock:
            for it in self._items:
                if it.item_id == item_id:
                    it.enabled = bool(enabled)
                    break
            self._sync_filters_locked()
        self._notify_changes()

    def set_plugin_dry_wet(self, item_id: str, dry_wet: float) -> None:
        clamped = float(max(0.0, min(1.0, dry_wet)))
        with self._lock:
            for it in self._items:
                if it.item_id == item_id:
                    it.dry_wet = clamped
                    break
            self._sync_filters_locked()
        self._notify_changes()

    def reorder_plugin(self, from_index: int, to_index: int) -> None:
        with self._lock:
            if 0 <= from_index < len(self._items) and 0 <= to_index < len(self._items):
                item = self._items.pop(from_index)
                self._items.insert(to_index, item)
                self._sync_filters_locked()
        self._notify_changes()

    def remove_plugin(self, item_id: str) -> None:
        self.close_plugin_editor(item_id)
        with self._lock:
            removed = None
            for i, it in enumerate(self._items):
                if it.item_id == item_id:
                    removed = self._items.pop(i)
                    break
            if removed and removed.plugin and hasattr(removed.plugin, "release"):
                try:
                    removed.plugin.release()
                except Exception:
                    pass
            self._sync_filters_locked()
        self._notify_changes()

    def clear_rack(self) -> None:
        self.close_plugin_editor()
        with self._lock:
            for it in self._items:
                if it.plugin and hasattr(it.plugin, "release"):
                    try:
                        it.plugin.release()
                    except Exception:
                        pass
            self._items.clear()
            self._sync_filters_locked()
        self._notify_changes()

    def load_plugin_async(
        self,
        path: str | Path,
        on_complete: Callable[[bool, str, VST3Item | None], None] | None = None,
    ) -> None:
        """Enqueue plugin loading to background worker thread (Lazy Loading outside audio thread)."""
        self._load_queue.put((str(path), on_complete))

    def _load_worker(self) -> None:
        """Background worker thread executing disk I/O and DLL loading (§1.1, §10)."""
        while True:
            try:
                path_str, callback = self._load_queue.get()
                success, msg, item = self._load_plugin_sync(path_str)
                if callback:
                    try:
                        callback(success, msg, item)
                    except Exception:
                        pass
                self._load_queue.task_done()
            except Exception as e:
                self._logger.exception(f"Unexpected error in VST3 loader worker: {e}")

    def _load_plugin_sync(self, path_str: str) -> tuple[bool, str, VST3Item | None]:
        pb = _get_pedalboard()
        if pb is None:
            err = "Pedalboard package is not installed. Run 'pip install pedalboard' to enable VST3 hosting."
            self._logger.warning(err)
            return False, err, None

        plugin_path = Path(path_str)
        if not plugin_path.exists():
            err = f"Plugin file not found: {path_str}"
            return False, err, None

        try:
            plugin_inst = pb.load_plugin(str(plugin_path))
            name = getattr(plugin_inst, "name", None) or plugin_path.stem
            vendor = getattr(plugin_inst, "manufacturer_name", None) or "Unknown"
            category = getattr(plugin_inst, "category", None) or "Effect"
            latency = getattr(plugin_inst, "reported_latency_samples", 0)
            has_editor = hasattr(plugin_inst, "show_editor")

            item = VST3Item(
                item_id=str(uuid.uuid4()),
                path=str(plugin_path),
                name=name,
                vendor=vendor,
                category=category,
                enabled=True,
                dry_wet=1.0,
                latency_samples=latency,
                plugin=plugin_inst,
                has_editor=has_editor,
            )

            with self._lock:
                self._items.append(item)
                self._sync_filters_locked()

            self._notify_changes()
            self._logger.info(f"Loaded VST3 plugin '{name}' from {path_str}")
            return True, f"Successfully loaded {name}", item

        except Exception as exc:
            err = f"Failed to load VST3 plugin '{plugin_path.name}': {exc}"
            self._logger.exception(err)
            return False, err, None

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
        """Scan standard operating system locations for installed VST3 plugins."""
        search_dirs: list[Path] = []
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
