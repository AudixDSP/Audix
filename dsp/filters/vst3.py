"""VST3 plugin service and DSP filter node with pre-allocated buffers and zero-allocation execution."""

from __future__ import annotations

import os
import shutil
import threading
import weakref
from pathlib import Path
from typing import Any, Callable

import numpy as np

from dsp.base_filter import PreallocatedFrameFilter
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


def blend_dry_wet(
    dry: np.ndarray,
    wet: np.ndarray,
    dry_wet: float,
    out: np.ndarray,
    scratch: np.ndarray,
) -> np.ndarray:
    """In-place dry/wet blend: out = dry * (1 - dry_wet) + wet * dry_wet.

    Performs zero heap allocations on Tier-2.
    """
    if dry_wet <= 0.0:
        np.copyto(out, dry)
    elif dry_wet >= 1.0:
        np.copyto(out, wet)
    else:
        np.multiply(wet, dry_wet, out=scratch)
        np.multiply(dry, 1.0 - dry_wet, out=out)
        np.add(out, scratch, out=out)
    return out


# --- VST3 Filesystem & Discovery Helpers ---


def get_bundled_vst3_dir() -> Path:
    """Return the bundled read-only assets directory containing default VST3 plugins."""
    from utils.paths import bundled_vst3_dir

    return bundled_vst3_dir()


def get_user_vst3_dir(create: bool = False) -> Path:
    """Return the user-writable application VST3 plugins directory in app data.

    Side-effect free unless create=True.
    """
    from utils.paths import ensure_user_vst3_dir, user_vst3_dir

    if create:
        return ensure_user_vst3_dir()
    return user_vst3_dir()


def is_bundled_vst3(path_or_name: str | Path | None) -> bool:
    """Return True if path_or_name resolves to a plugin in the bundled VST3 directory."""
    if not path_or_name:
        return False
    resolved = resolve_vst3_path(path_or_name)
    if resolved is None:
        return False
    try:
        resolved.resolve().relative_to(get_bundled_vst3_dir().resolve())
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
        resolved.resolve().relative_to(get_user_vst3_dir().resolve())
        return True
    except ValueError:
        return False


def get_vst3_search_paths() -> list[Path]:
    """Return standard search directories for VST3 plugins on Windows."""
    search_dirs: list[Path] = [
        get_user_vst3_dir(create=False),
        get_bundled_vst3_dir(),
    ]
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    prog_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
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


def scan_standard_paths() -> list[Path]:
    """Scan standard operating system locations and user VST3 directory for installed plugins."""
    search_dirs = get_vst3_search_paths()
    found_plugins: list[Path] = []
    for d in search_dirs:
        if not d.exists() or not d.is_dir():
            continue
        try:
            for item in d.glob("**/*.vst3"):
                if any(item != found and found in item.parents for found in found_plugins):
                    continue
                found_plugins.append(item)
        except (OSError, PermissionError) as exc:
            logger = get_logger(__name__)
            logger.debug("Failed scanning directory '%s': %s", d, exc)

    return sorted(list(set(found_plugins)))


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

    def set_main_thread_runner(self, runner: Callable[[Callable[[], Any]], Any] | None) -> None:
        """Register a dispatcher that schedules callable execution on the UI main thread."""
        self._main_thread_runner = runner

    @staticmethod
    def snapshot_parameters(plugin: Any) -> dict[str, Any]:
        """Extract parameter names and values from a plugin instance."""
        params_map: dict[str, Any] = {}
        if plugin is None:
            return params_map
        params = getattr(plugin, "parameters", None)
        if isinstance(params, dict):
            for name, p_obj in params.items():
                val = getattr(p_obj, "raw_value", None)
                if not isinstance(val, (int, float, bool, str)):
                    val = getattr(p_obj, "value", None)
                if isinstance(val, (int, float)):
                    params_map[name] = float(val)
                elif isinstance(val, (bool, str)):
                    params_map[name] = val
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
        pb = _get_pedalboard()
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
                    reg_map = self._registered_filters.get(instance_id, {})
                    live_filter_plugs: set[int] = set()
                    for ref in reg_map.values():
                        f = ref()
                        if f is not None:
                            for rt_obj in (getattr(f, "_rt", None), getattr(f, "_pending_rt", None)):
                                if rt_obj is not None and getattr(rt_obj, "plugin", None) is not None:
                                    live_filter_plugs.add(id(rt_obj.plugin))
                    seen_ids: set[int] = set()
                    for p in ([old_canon] if old_canon is not None else []) + (list(old_ch_map.values()) if old_ch_map else []):
                        if p is not None and id(p) not in seen_ids and id(p) not in live_filter_plugs:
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
        """Clean up channel plugin from internal registry."""
        with self._plugins_lock:
            ch_map = self._channel_plugins.get(instance_id)
            if ch_map and ch_map.get(channel) is plugin:
                del ch_map[channel]
                if not ch_map:
                    self._channel_plugins.pop(instance_id, None)
            if channel == 0 and self._canonical_plugins.get(instance_id) is plugin:
                del self._canonical_plugins[instance_id]
        release_plugin(plugin)

    def release_instance(self, instance_id: str) -> None:
        """Release all channel instances for an instance_id."""
        plugs: list[Any] = []
        with self._plugins_lock:
            self._canonical_plugins.pop(instance_id, None)
            self._plugin_paths.pop(instance_id, None)
            self._registered_filters.pop(instance_id, None)
            ch_map = self._channel_plugins.pop(instance_id, None)
            if ch_map:
                plugs.extend(ch_map.values())
        for p in set(plugs):
            release_plugin(p)

    def sync_channel_plugins(self, instance_id: str) -> None:
        """Synchronize parameters from canonical plugin (channel 0) to channel 1+ clones via make-before-break."""
        filters_to_reprepare: list[Any] = []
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
                    filters_to_reprepare.append(flt)
                else:
                    unmanaged_channels.append(ch)

        for flt in filters_to_reprepare:
            flt.request_prepare(force=True)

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

    def close_plugin_editor(self, instance_id: str | None = None) -> None:
        """Programmatically signal close for currently open plugin GUI window."""
        with self._gui_lock:
            if self._active_gui_id is not None:
                if instance_id is None or self._active_gui_id == instance_id:
                    if self._active_gui_event is not None:
                        self._active_gui_event.set()

    def is_editor_open(self, instance_id: str | None = None) -> bool:
        with self._gui_lock:
            if instance_id is None:
                return self._active_gui_id is not None
            return self._active_gui_id == instance_id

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


# --- VST3 DSP Node ---

_AUTO_MUTE_PEAK_LINEAR: float = 10.0


class VST3Runtime:
    """Runtime representation of an active VST3 plugin instance."""

    def __init__(
        self,
        plugin: Any = None,
        latency_samples: int = 0,
        sample_rate: float = 48000.0,
        channels: int = 2,
        frame_samples: int = 480,
    ) -> None:
        self.plugin = plugin
        self.latency_samples = latency_samples
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_samples = frame_samples
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)

    def reset(self) -> None:
        if self.plugin is not None and hasattr(self.plugin, "reset"):
            try:
                self.plugin.reset()
            except (RuntimeError, ValueError, OSError):
                pass

    def close(self) -> None:
        if self.plugin is not None:
            release_plugin(self.plugin)

    def process(self, frame: np.ndarray, out: np.ndarray) -> bool:
        """Process frame via plugin into out buffer with zero real-time heap allocations.

        Returns True on success, False if processing fails or output shape mismatches.
        """
        if self.plugin is None:
            return False

        if frame.ndim == 1:
            frame_in = frame[:, np.newaxis]
        else:
            frame_in = frame

        if frame_in.shape[0] != self.frame_samples:
            return False

        if self._plugin_input.shape != (self.channels, self.frame_samples):
            self._plugin_input = np.empty((self.channels, self.frame_samples), dtype=np.float32)

        if frame_in.shape[1] == self.channels:
            np.copyto(self._plugin_input, frame_in.T)
        elif self.channels == 2 and frame_in.shape[1] == 1:
            np.copyto(self._plugin_input[0], frame_in[:, 0])
            np.copyto(self._plugin_input[1], frame_in[:, 0])
        elif self.channels == 1 and frame_in.shape[1] > 1:
            np.copyto(self._plugin_input[0], frame_in[:, 0])
        else:
            return False

        try:
            wet = self.plugin.process(
                self._plugin_input,
                self.sample_rate,
                reset=False,
            )
        except Exception:
            return False

        if wet is None:
            return False

        if wet.ndim == 1:
            wet = wet[np.newaxis, :]
        wet_out = wet.T

        if wet_out.shape[0] != out.shape[0]:
            return False

        if wet_out.shape == out.shape:
            np.copyto(out, wet_out)
        elif out.shape[1] == 1 and wet_out.shape[1] >= 1:
            np.copyto(out[:, 0], wet_out[:, 0])
        elif out.shape[1] == 2 and wet_out.shape[1] == 1:
            np.copyto(out[:, 0], wet_out[:, 0])
            np.copyto(out[:, 1], wet_out[:, 0])
        else:
            return False

        return True


class VST3Filter(PreallocatedFrameFilter):
    """Hosts an individual VST3 audio plugin on canonical frames.

    Complies strictly with the Tier-2 zero-allocation invariant (§1.1, §7.4):
    - All temporary and processing buffers are pre-allocated at construction.
    - Parameter mutations occur outside the audio thread via atomic single-writer updates.
    - Standard 1-frame crossfade when toggling active/bypass states.
    - When bypassed or without runtime, performs bit-exact identity pass-through.
    """

    filter_key: str = "vst3"
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict | None = None,
        filter_key: str = "vst3",
        channel: int = 0,
        vst3_manager: VST3Manager | None = None,
    ) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self.filter_key = filter_key
        self.channel = channel
        self._vst3_manager = vst3_manager
        self._logger = get_logger(__name__)
        self._last_log_time = 0.0

        settings = settings or {}
        self.path: str = str(settings.get("path", ""))
        self.dry_wet: float = float(np.clip(float(settings.get("dry_wet", 1.0)), 0.0, 1.0))
        params = settings.get("parameters")
        self.parameters: dict[str, Any] = dict(params) if isinstance(params, dict) else {}
        self.enabled: bool = bool(settings.get("enabled", False))

        # Pre-allocated arrays for zero-allocation Tier-2 execution
        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)

        if self._vst3_manager is not None and hasattr(self._vst3_manager, "register_filter"):
            self._vst3_manager.register_filter(self.filter_key, self.channel, self)

        if self.enabled and self.path:
            self.request_prepare()

    @property
    def latency_samples(self) -> int:
        """Reported plugin latency in audio samples."""
        rt = self._rt
        if isinstance(rt, VST3Runtime):
            return rt.latency_samples
        return 0

    @latency_samples.setter
    def latency_samples(self, value: int) -> None:
        pass

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_prep = False
        if "dry_wet" in params:
            self.dry_wet = float(np.clip(float(params["dry_wet"]), 0.0, 1.0))
        if "parameters" in params and isinstance(params["parameters"], dict):
            self.parameters = dict(params["parameters"])
        if "path" in params:
            new_path = str(params["path"]) if params["path"] is not None else ""
            if new_path != self.path:
                self.path = new_path
                needs_prep = True

        if needs_prep and self.enabled:
            self.request_prepare(force=True)

    def _build_runtime(self, gen: int) -> VST3Runtime | None:
        if not self.path:
            return None

        plugin = None
        if self._vst3_manager is not None:
            plugin = self._vst3_manager.get_or_load_plugin(
                instance_id=self.filter_key,
                path=self.path,
                channel=self.channel,
                sample_rate=self.sample_rate,
                frame_samples=self.frame_samples,
                parameter_values=self.parameters,
            )
        else:
            pb = _get_pedalboard()
            if pb is None:
                raise RuntimeError("Pedalboard package is not installed.")
            resolved = resolve_vst3_path(self.path)
            if resolved is None or not resolved.exists():
                raise FileNotFoundError(f"VST3 plugin not found: {self.path}")
            plugin = pb.load_plugin(str(resolved), parameter_values=self.parameters or None)
            prime_buf = np.zeros((2, self.frame_samples), dtype=np.float32)
            try:
                plugin.process(prime_buf, float(self.sample_rate), reset=False)
                if hasattr(plugin, "reset"):
                    plugin.reset()
            except Exception as exc:
                self._logger.debug("Plugin prime warning: %s", exc)

        latency = getattr(plugin, "reported_latency_samples", 0) if plugin else 0
        return VST3Runtime(
            plugin=plugin,
            latency_samples=latency,
            sample_rate=float(self.sample_rate),
            channels=self.channels,
            frame_samples=self.frame_samples,
        )

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, VST3Runtime):
            if self._vst3_manager is not None:
                self._vst3_manager.release_channel_plugin(self.filter_key, self.channel, rt.plugin)
            else:
                rt.close()

    def _handle_active_reset(self, rt: Any) -> None:
        if isinstance(rt, VST3Runtime):
            rt.reset()
        self._dry_buffer.fill(0.0)
        self._plugin_input.fill(0.0)
        self._blend_scratch.fill(0.0)

    def _process_active(
        self,
        rt: Any,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        if not rt.process(frame, self._output):
            self._enter_error_state(-1)
            return frame, None

        max_val = float(np.max(self._output))
        min_val = float(np.min(self._output))
        if max_val > _AUTO_MUTE_PEAK_LINEAR or min_val < -_AUTO_MUTE_PEAK_LINEAR or not (np.isfinite(max_val) and np.isfinite(min_val)):
            # Auto-mute excessive or non-finite plugin output by returning zeroed output buffer
            self._output.fill(0.0)
            self._error_code = -2
            if frame.ndim == 1 and self._output.ndim == 2:
                return self._output[:, 0], 0.0
            return self._output, 0.0

        if self.dry_wet < 1.0:
            frame_in = frame[:, np.newaxis] if frame.ndim == 1 else frame
            blend_dry_wet(
                frame_in,
                self._output,
                self.dry_wet,
                self._output,
                self._blend_scratch,
            )

        activity = max(abs(max_val), abs(min_val))
        if frame.ndim == 1 and self._output.ndim == 2:
            return self._output[:, 0], activity
        return self._output, activity
