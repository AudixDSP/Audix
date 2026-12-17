"""VST3 plugin discovery, filesystem utilities, and multi-channel lifecycle manager."""

from __future__ import annotations

import os
import re
import shutil
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dsp.filters._pedalboard import get_pedalboard
from dsp.types import FilterState
from utils.logger import get_logger
from utils.paths import bundled_vst3_dir, ensure_dir, user_vst3_dir


def release_plugin(plugin: Any) -> None:
    """Safely release an external native audio plugin instance (Pedalboard / VST3)."""
    if plugin is None:
        return
    for method_name in ("release", "close"):
        fn = getattr(plugin, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception as exc:
                logger = get_logger("dsp.vst3")
                logger.debug("Exception while releasing plugin %r: %s", plugin, exc)
            break


# --- VST3 Filesystem & Discovery Helpers ---


def is_bundled_vst3(path_or_name: str | Path | None) -> bool:
    """Return True if path_or_name resolves to a plugin in the bundled VST3 directory."""
    if not path_or_name:
        return False
    resolved = resolve_vst3_path(path_or_name)
    if resolved is None:
        return False
    try:
        resolved.resolve().relative_to(bundled_vst3_dir().resolve())
        return True
    except ValueError:
        return False


def is_user_vst3(path_or_name: str | Path | None) -> bool:
    """Return True if path_or_name resolves to a plugin in the user VST3 directory."""
    if not path_or_name:
        return False
    resolved = resolve_vst3_path(path_or_name)
    if resolved is None:
        return False
    try:
        resolved.resolve().relative_to(user_vst3_dir().resolve())
        return True
    except ValueError:
        return False


def get_vst3_search_paths() -> list[Path]:
    """Return standard search directories for VST3 plugins on Windows."""
    search_dirs: list[Path] = [
        user_vst3_dir(),
        bundled_vst3_dir(),
    ]
    prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    prog_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    local_appdata = os.environ.get("LOCALAPPDATA", "")

    search_dirs.append(Path(prog_files) / "Common Files" / "VST3")
    if prog_files_x86:
        search_dirs.append(Path(prog_files_x86) / "Common Files" / "VST3")
    if local_appdata:
        search_dirs.append(Path(local_appdata) / "Programs" / "Common" / "VST3")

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
        except (OSError, PermissionError) as exc:
            logger = get_logger(__name__)
            logger.debug("Failed scanning directory %s: %s", d, exc)

    return None


def validate_vst3_path(path_or_name: str | Path | None) -> tuple[bool, str | None]:
    """Validate a VST3 plugin file or bundle off the audio thread."""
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

    dest_dir = ensure_dir(user_vst3_dir())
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


@dataclass(frozen=True, slots=True)
class VST3LibraryEntry:
    """Metadata for a VST3 plugin in the user or bundled VST3 library."""

    name: str
    path: Path
    is_bundled: bool


def _iter_vst3_items(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    items: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except (OSError, PermissionError):
            continue
        for entry in entries:
            if entry.suffix.lower() == ".vst3":
                items.append(entry.resolve())
            elif entry.is_dir():
                stack.append(entry)
    return items


def _ensure_user_vst3_path(path: Path) -> Path:
    resolved = path.resolve()
    user_dir = user_vst3_dir().resolve()
    try:
        resolved.relative_to(user_dir)
    except ValueError as exc:
        raise PermissionError(f"Only user-imported VST3 plugins can be modified: {path}") from exc
    if not resolved.exists() or resolved.suffix.lower() != ".vst3":
        raise FileNotFoundError(f"VST3 plugin not found: {path}")
    return resolved


def list_vst3_library() -> list[VST3LibraryEntry]:
    """List VST3 plugins from the user directory first, followed by bundled plugins."""
    entries: list[VST3LibraryEntry] = []
    seen: set[Path] = set()
    for directory, is_bundled in ((user_vst3_dir(), False), (bundled_vst3_dir(), True)):
        found = _iter_vst3_items(directory)
        found.sort(key=lambda p: (p.stem.lower(), p.name.lower()))
        for item in found:
            if item not in seen:
                seen.add(item)
                entries.append(VST3LibraryEntry(name=item.stem, path=item, is_bundled=is_bundled))
    return entries


def rename_user_vst3(path: Path, new_name: str) -> Path:
    """Rename a user VST3 file or bundle while preserving the .vst3 suffix."""
    if not is_user_vst3(path):
        raise PermissionError(f"Only user-imported VST3 plugins can be renamed: {path}")
    resolved = _ensure_user_vst3_path(path)
    raw = new_name.strip()
    if raw.lower().endswith(".vst3"):
        raw = raw[:-5]
    clean = sanitize_vst3_name(raw)
    dest = resolved.with_name(f"{clean}.vst3")
    if dest == resolved:
        return resolved
    if dest.exists():
        raise FileExistsError(f"A VST3 plugin named '{dest.name}' already exists.")
    resolved.rename(dest)
    return dest


def delete_user_vst3(path: Path) -> None:
    """Delete a user-imported VST3 file or bundle directory."""
    if not is_user_vst3(path):
        raise PermissionError(f"Only user-imported VST3 plugins can be deleted: {path}")
    resolved = _ensure_user_vst3_path(path)
    if resolved.is_dir():
        shutil.rmtree(resolved)
    else:
        resolved.unlink()


# --- VST3 Manager Service ---


class VST3Manager:
    """Service for VST3 plugin loading, multi-channel cloning, and native editor lifecycle.

    Owns no rack order, no master bypass, and no dsp.chain mutation.
    """

    def __init__(
        self,
        config=None,
        bus_id: str = "bus_1",
        main_thread_runner: Callable[[Callable[[], Any]], Any] | None = None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._config = config
        self._bus_id = str(bus_id)
        self._main_thread_runner = main_thread_runner

        self._plugins_lock = threading.Lock()
        self._canonical_plugins: dict[str, Any] = {}
        self._channel_plugins: dict[str, dict[int, Any]] = {}
        self._plugin_paths: dict[str, str] = {}
        self._load_locks: dict[tuple[str, int], threading.Lock] = {}
        self._registered_filters: dict[str, dict[int, weakref.ReferenceType[Any]]] = {}

        self._gui_lock = threading.Lock()
        self._active_gui_id: str | None = None
        self._active_gui_event: threading.Event | None = None

    @property
    def bus_id(self) -> str:
        return self._bus_id

    @staticmethod
    def snapshot_parameters(plugin: Any) -> dict[str, Any]:
        """Extract parameter names and values from a plugin instance."""
        params_map: dict[str, Any] = {}
        if plugin is None:
            return params_map
        params = getattr(plugin, "parameters", None)
        if isinstance(params, dict):
            for name, p_obj in params.items():
                val = getattr(plugin, name, None)
                if not isinstance(val, (bool, int, float, str)):
                    val = getattr(p_obj, "raw_value", None)
                if isinstance(val, (bool, str)):
                    params_map[name] = val
                elif isinstance(val, (int, float)):
                    params_map[name] = float(val)
        return params_map

    def instantiate_plugin(
        self,
        resolved_path: Path | str,
        sample_rate: int = 48000,
        frame_samples: int = 480,
        parameter_values: dict[str, Any] | None = None,
        raw_state: bytes | None = None,
    ) -> Any:
        """Instantiate a plugin off the audio thread, respecting JUCE main-thread runner if configured."""
        if self._main_thread_runner is not None and threading.current_thread() is not threading.main_thread():
            evt = threading.Event()
            res: list[Any] = []
            err: list[Exception] = []

            def _runner():
                try:
                    res.append(self._instantiate_direct(resolved_path, sample_rate, frame_samples, parameter_values, raw_state))
                except Exception as e:
                    err.append(e)
                finally:
                    evt.set()

            self._main_thread_runner(_runner)
            if not evt.wait(timeout=15.0):
                raise TimeoutError(f"Timed out instantiating VST3 plugin on main thread: {resolved_path}")
            if err:
                raise err[0]
            return res[0]

        return self._instantiate_direct(resolved_path, sample_rate, frame_samples, parameter_values, raw_state)

    def _instantiate_direct(
        self,
        resolved_path: Path | str,
        sample_rate: int,
        frame_samples: int,
        parameter_values: dict[str, Any] | None = None,
        raw_state: bytes | None = None,
    ) -> Any:
        pb = get_pedalboard()
        if pb is None:
            raise RuntimeError("Pedalboard package is not installed.")

        plugin_inst = pb.load_plugin(str(resolved_path))
        if raw_state is not None and hasattr(plugin_inst, "raw_state"):
            try:
                plugin_inst.raw_state = raw_state
            except Exception as e:
                self._logger.warning("Failed to restore raw_state on plugin: %s", e)
        if parameter_values and hasattr(plugin_inst, "parameters"):
            for p_name, p_val in parameter_values.items():
                try:
                    if hasattr(plugin_inst, p_name):
                        setattr(plugin_inst, p_name, p_val)
                except Exception as exc:
                    self._logger.debug("Failed restoring parameter '%s': %s", p_name, exc)

        try:
            prime_buf = np.zeros((2, frame_samples), dtype=np.float32)
            for _ in range(2):
                plugin_inst.process(prime_buf, float(sample_rate), reset=False)
            if hasattr(plugin_inst, "reset"):
                plugin_inst.reset()
        except Exception as e:
            self._logger.debug("Plugin priming notice: %s", e)

        return plugin_inst

    def clone_plugin(
        self,
        canonical_plugin: Any,
        resolved_path: Path | str,
        sample_rate: int = 48000,
        frame_samples: int = 480,
    ) -> Any:
        """Clone an existing canonical plugin instance for an additional audio channel."""
        raw_state = None
        try:
            raw_state = getattr(canonical_plugin, "raw_state", None)
        except Exception:
            raw_state = None
        param_values = None if raw_state else self.snapshot_parameters(canonical_plugin)
        return self.instantiate_plugin(
            resolved_path=resolved_path,
            sample_rate=sample_rate,
            frame_samples=frame_samples,
            parameter_values=param_values,
            raw_state=raw_state,
        )

    def register_filter(self, instance_id: str, channel: int, flt: Any) -> None:
        """Track a VST3Filter weakly so parameter sync can trigger make-before-break swaps."""
        with self._plugins_lock:
            self._registered_filters.setdefault(instance_id, {})[channel] = weakref.ref(flt)

    def _get_load_lock(self, instance_id: str, channel: int) -> threading.Lock:
        with self._plugins_lock:
            key = (instance_id, channel)
            lock = self._load_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._load_locks[key] = lock
            return lock

    def _collect_live_plugins_locked(self, instance_id: str) -> tuple[set[int], set[int]]:
        """Return (live_plugin_ids, preparing_channels) for non-released registered filters."""
        live_plug_ids: set[int] = set()
        preparing_channels: set[int] = set()
        reg_map = self._registered_filters.get(instance_id, {})
        for ref in reg_map.values():
            flt = ref()
            if flt is None or flt.state == FilterState.RELEASED:
                continue
            if flt.state == FilterState.PREPARING:
                preparing_channels.add(flt.channel)
            for rt_obj in (getattr(flt, "_rt", None), getattr(flt, "_pending_rt", None)):
                plug = getattr(rt_obj, "plugin", None) if rt_obj is not None else None
                if plug is not None:
                    live_plug_ids.add(id(plug))
        return live_plug_ids, preparing_channels

    def get_canonical_plugin(self, instance_id: str) -> Any | None:
        """Fetch canonical (channel 0) plugin instance for metadata and GUI display."""
        with self._plugins_lock:
            return self._canonical_plugins.get(instance_id)

    def get_or_load_plugin(
        self,
        instance_id: str,
        path: str,
        channel: int,
        sample_rate: int = 48000,
        frame_samples: int = 480,
        parameter_values: dict[str, Any] | None = None,
    ) -> Any:
        """Retrieve existing or instantiate new plugin for the specified instance_id and channel."""
        resolved = resolve_vst3_path(path)
        if resolved is None or not resolved.exists():
            raise FileNotFoundError(f"VST3 plugin not found: {path}")

        resolved_str = str(resolved)
        load_lock = self._get_load_lock(instance_id, channel)
        with load_lock:
            stale_to_release: list[Any] = []
            with self._plugins_lock:
                cached_path = self._plugin_paths.get(instance_id)
                if cached_path is not None and cached_path != resolved_str:
                    old_canon = self._canonical_plugins.pop(instance_id, None)
                    old_ch_map = self._channel_plugins.pop(instance_id, None)
                    live_filter_plugs, preparing_channels = self._collect_live_plugins_locked(instance_id)
                    seen_ids: set[int] = set()
                    candidates: list[tuple[int, Any]] = []
                    if old_canon is not None:
                        candidates.append((0, old_canon))
                    if old_ch_map:
                        candidates.extend(old_ch_map.items())
                    for ch, p in candidates:
                        if p is not None and id(p) not in seen_ids and id(p) not in live_filter_plugs and ch not in preparing_channels:
                            seen_ids.add(id(p))
                            stale_to_release.append(p)
                if channel == 0:
                    existing = self._canonical_plugins.get(instance_id)
                    if existing is not None:
                        return existing
                else:
                    existing = self._channel_plugins.get(instance_id, {}).get(channel)
                    if existing is not None:
                        return existing

            for p in stale_to_release:
                release_plugin(p)

            if channel == 0:
                plug = self.instantiate_plugin(
                    resolved_path=resolved,
                    sample_rate=sample_rate,
                    frame_samples=frame_samples,
                    parameter_values=parameter_values,
                )
                duplicate_to_release = None
                with self._plugins_lock:
                    existing = self._canonical_plugins.get(instance_id)
                    if existing is not None and self._plugin_paths.get(instance_id) == resolved_str:
                        duplicate_to_release = plug
                        plug = existing
                    else:
                        self._plugin_paths[instance_id] = resolved_str
                        self._canonical_plugins[instance_id] = plug
                        self._channel_plugins.setdefault(instance_id, {})[0] = plug
                if duplicate_to_release is not None:
                    release_plugin(duplicate_to_release)
                return plug
            else:
                canonical = self.get_canonical_plugin(instance_id)
                if canonical is None:
                    canonical = self.get_or_load_plugin(
                        instance_id=instance_id,
                        path=path,
                        channel=0,
                        sample_rate=sample_rate,
                        frame_samples=frame_samples,
                        parameter_values=parameter_values,
                    )
                clone = self.clone_plugin(
                    canonical_plugin=canonical,
                    resolved_path=resolved,
                    sample_rate=sample_rate,
                    frame_samples=frame_samples,
                )
                duplicate_to_release = None
                with self._plugins_lock:
                    ch_map = self._channel_plugins.setdefault(instance_id, {})
                    existing = ch_map.get(channel)
                    if existing is not None and self._plugin_paths.get(instance_id) == resolved_str:
                        duplicate_to_release = clone
                        clone = existing
                    else:
                        ch_map[channel] = clone
                if duplicate_to_release is not None:
                    release_plugin(duplicate_to_release)
                return clone

    def release_channel_plugin(self, instance_id: str, channel: int, plugin: Any) -> None:
        """Clean up channel plugin from internal registry and release if no live filter holds it."""
        with self._plugins_lock:
            ch_map = self._channel_plugins.get(instance_id)
            if ch_map and ch_map.get(channel) is plugin:
                del ch_map[channel]
                if not ch_map:
                    self._channel_plugins.pop(instance_id, None)
                    self._plugin_paths.pop(instance_id, None)
            if channel == 0 and self._canonical_plugins.get(instance_id) is plugin:
                del self._canonical_plugins[instance_id]
            live_plug_ids, _ = self._collect_live_plugins_locked(instance_id)
        if id(plugin) not in live_plug_ids:
            release_plugin(plugin)

    def release_instance(self, instance_id: str) -> None:
        """Close any open GUI for instance_id and unmap non-live cached state safely.

        Live/retiring VST3Filter instances continue using their active plugins during
        Tier-2 crossfading and release them off-thread via VST3Filter.release().
        """
        with self._gui_lock:
            if self._active_gui_id == instance_id and self._active_gui_event is not None:
                self._active_gui_event.set()

        non_live_plugs: list[Any] = []
        with self._plugins_lock:
            live_plug_ids, preparing_channels = self._collect_live_plugins_locked(instance_id)
            old_canon = self._canonical_plugins.pop(instance_id, None)
            self._plugin_paths.pop(instance_id, None)
            ch_map = self._channel_plugins.pop(instance_id, None)
            if not live_plug_ids and not preparing_channels:
                self._registered_filters.pop(instance_id, None)
            seen_ids: set[int] = set()
            candidates: list[tuple[int, Any]] = []
            if old_canon is not None:
                candidates.append((0, old_canon))
            if ch_map:
                candidates.extend(ch_map.items())
            for ch, plug in candidates:
                if (
                    plug is not None
                    and id(plug) not in seen_ids
                    and id(plug) not in live_plug_ids
                    and ch not in preparing_channels
                ):
                    seen_ids.add(id(plug))
                    non_live_plugs.append(plug)

        for p in non_live_plugs:
            release_plugin(p)

    def update_instance_parameters(self, instance_id: str, updated_params: dict[str, Any]) -> None:
        """Apply scalar parameter updates to canonical plugin and sync channel 1+ clones."""
        if not updated_params:
            return
        canonical = self.get_canonical_plugin(instance_id)
        if canonical is None:
            return
        for p_name, p_val in updated_params.items():
            try:
                if hasattr(canonical, p_name):
                    setattr(canonical, p_name, p_val)
            except Exception as exc:
                self._logger.debug("Failed updating parameter '%s' on %s: %s", p_name, instance_id, exc)
        self.sync_channel_plugins(instance_id)

    def sync_channel_plugins(self, instance_id: str) -> None:
        """Synchronize parameters from canonical plugin (channel 0) to channel 1+ clones via make-before-break."""
        filters_to_reprepare: list[Any] = []
        filters_to_invalidate: list[Any] = []
        unmanaged_channels: list[int] = []
        with self._plugins_lock:
            canonical = self._canonical_plugins.get(instance_id)
            if canonical is None:
                return
            resolved_path = self._plugin_paths.get(instance_id)
            channel_dict = self._channel_plugins.get(instance_id, {})
            reg_map = self._registered_filters.get(instance_id, {})
            for ch in list(channel_dict.keys()):
                if ch == 0:
                    continue
                flt_ref = reg_map.get(ch)
                flt = flt_ref() if flt_ref is not None else None
                if flt is not None:
                    # Drop cached clone so background prepare builds a fresh clone; Tier-2 retires old via graveyard
                    channel_dict.pop(ch, None)
                    if flt.enabled:
                        filters_to_reprepare.append(flt)
                    else:
                        filters_to_invalidate.append(flt)
                else:
                    unmanaged_channels.append(ch)

        for flt in filters_to_reprepare:
            flt.request_prepare(force=True)
        for flt in filters_to_invalidate:
            flt._invalidate_prepared_state()

        # For any unmanaged channel clones (no registered VST3Filter), replace make-before-break if path known
        if unmanaged_channels and resolved_path:
            old_unmanaged: list[Any] = []
            for ch in unmanaged_channels:
                try:
                    new_clone = self.clone_plugin(canonical, resolved_path)
                except Exception as exc:
                    self._logger.debug("Failed cloning ch %d during sync: %s", ch, exc)
                    continue
                with self._plugins_lock:
                    ch_map = self._channel_plugins.setdefault(instance_id, {})
                    old_plug = ch_map.get(ch)
                    ch_map[ch] = new_clone
                if old_plug is not None and old_plug is not new_clone:
                    old_unmanaged.append(old_plug)
            for p in old_unmanaged:
                release_plugin(p)

    def open_plugin_editor(
        self,
        instance_id: str,
        on_close: Callable[[], None] | None = None,
    ) -> tuple[bool, str]:
        """Safely open native plugin GUI on the current (main Qt) thread."""
        with self._gui_lock:
            if self._active_gui_id is not None:
                return False, "Another plugin GUI window is already open."

            canonical = self.get_canonical_plugin(instance_id)
            if canonical is None:
                return False, f"Plugin instance '{instance_id}' is not loaded."

            if not hasattr(canonical, "show_editor"):
                name = getattr(canonical, "name", instance_id)
                return False, f"Plugin '{name}' does not provide a native graphical interface."

            close_event = threading.Event()
            self._active_gui_id = instance_id
            self._active_gui_event = close_event

        if self._config is not None:
            try:
                saved_params = self._config.get(f"buses.{self._bus_id}.dsp.instances.{instance_id}.parameters")
            except (KeyError, TypeError):
                saved_params = None
            if isinstance(saved_params, dict):
                for p_name, p_val in saved_params.items():
                    try:
                        if hasattr(canonical, p_name):
                            setattr(canonical, p_name, p_val)
                    except Exception as exc:
                        self._logger.debug("Failed syncing parameter '%s' before editor on %s: %s", p_name, instance_id, exc)

        try:
            canonical.show_editor(close_event)
            return True, "Window closed normally."
        except Exception as exc:
            err = f"Error displaying plugin GUI: {exc}"
            self._logger.warning(err)
            return False, err
        finally:
            with self._gui_lock:
                self._active_gui_id = None
                self._active_gui_event = None
            self.sync_channel_plugins(instance_id)
            self.persist_instance_parameters(instance_id)
            if on_close:
                try:
                    on_close()
                except Exception as exc:
                    self._logger.warning("Error in plugin editor on_close callback: %s", exc)

    def close_plugin_editor(self) -> None:
        """Programmatically signal close for currently open plugin GUI window."""
        with self._gui_lock:
            if self._active_gui_id is not None and self._active_gui_event is not None:
                self._active_gui_event.set()

    def persist_instance_parameters(self, instance_id: str) -> None:
        if self._config is None:
            return
        canonical = self.get_canonical_plugin(instance_id)
        if canonical is None:
            return
        params = self.snapshot_parameters(canonical)
        if params:
            self._config.set(f"buses.{self._bus_id}.dsp.instances.{instance_id}.parameters", params)

    def close(self) -> None:
        """Teardown manager and release all loaded native plugin instances."""
        self.close_plugin_editor()
        with self._plugins_lock:
            all_plugs = list(self._canonical_plugins.values())
            for ch_map in self._channel_plugins.values():
                all_plugs.extend(ch_map.values())
            self._canonical_plugins.clear()
            self._channel_plugins.clear()
        for p in set(all_plugs):
            release_plugin(p)


__all__ = [
    "VST3LibraryEntry",
    "VST3Manager",
    "delete_user_vst3",
    "get_vst3_search_paths",
    "import_vst3",
    "is_bundled_vst3",
    "is_user_vst3",
    "list_vst3_library",
    "release_plugin",
    "rename_user_vst3",
    "resolve_vst3_path",
    "sanitize_vst3_name",
    "validate_vst3_path",
]
