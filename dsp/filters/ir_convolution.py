"""Impulse Response (IR) Convolution DSP filter node with pre-allocated buffers and zero-allocation execution."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional
import numpy as np
import pedalboard

from dsp.base_filter import PreallocatedFrameFilter, FilterState, FilterRuntime
from utils.logger import get_logger
from utils.paths import bundled_root, user_ir_dir

MAX_IR_DURATION_SECONDS: float = 10.0

_WET_GAIN_CACHE: dict[tuple[str, float, int, int], float] = {}
_WET_GAIN_LOCK = threading.Lock()


def invalidate_wet_gain_cache(path: str | Path | None = None) -> None:
    """Clear cached wet gain entries, optionally for a specific path."""
    with _WET_GAIN_LOCK:
        if path is None:
            _WET_GAIN_CACHE.clear()
        else:
            resolved = resolve_ir_path(path)
            target = os.fspath(resolved) if resolved else str(path)
            keys_to_remove = [k for k in _WET_GAIN_CACHE if k[0] == target]
            for k in keys_to_remove:
                _WET_GAIN_CACHE.pop(k, None)


@dataclass(frozen=True)
class IRParams:
    """Immutable snapshot of IR convolution runtime configuration parameters."""

    enabled: bool = False
    mix: float = 0.25
    ir_file: str = ""
    gain_db: float = 0.0
    linear_gain: float = 1.0


@dataclass(frozen=True)
class _IRAsset:
    """Immutable snapshot of the underlying convolution engine and calibrated gain."""

    conv: Any = None
    wet_gain: float = 1.0
    loaded_file: str | None = None
    mtime: float | None = None
    error: str | None = None
    requested_file: str = ""

    def close(self) -> None:
        """Release underlying convolution asset."""
        if self.conv is not None and hasattr(self.conv, "close"):
            try:
                self.conv.close()
            except Exception as exc:
                logger = get_logger("dsp.ir_convolution")
                logger.debug("Convolution asset close error: %s", exc)

    def reset(self) -> None:
        """Reset internal convolution delay lines."""
        if self.conv is not None and hasattr(self.conv, "reset"):
            try:
                self.conv.reset()
            except Exception as exc:
                logger = get_logger("dsp.ir_convolution")
                logger.debug("Convolution asset reset error: %s", exc)


@dataclass(frozen=True)
class IRSlotRuntime:
    """Immutable runtime representation of an individual IR convolution slot."""

    slot_id: str
    name: str
    ir_file: str
    enabled: bool = True
    mix: float = 0.5
    gain_db: float = 0.0
    linear_gain: float = 1.0
    asset: _IRAsset = field(default_factory=_IRAsset)

    def close(self) -> None:
        """Release slot runtime resources."""
        self.asset.close()

    def reset(self) -> None:
        """Reset slot convolution runtime state."""
        self.asset.reset()


@dataclass(frozen=True)
class IRRuntimeSnapshot:
    """Immutable multi-slot runtime snapshot representing the prepared DSP convolution chain."""

    slots: tuple[IRSlotRuntime, ...] = ()
    error: str | None = None

    def close(self) -> None:
        """Release all slot runtimes in this snapshot."""
        for s in self.slots:
            s.close()

    def reset(self) -> None:
        """Reset all slot runtimes in this snapshot."""
        for s in self.slots:
            s.reset()


def validate_ir_file(
    path_or_name: str | Path | None,
    max_duration_sec: float = MAX_IR_DURATION_SECONDS,
) -> tuple[bool, str | None]:
    """Validate an IR WAV file off the audio thread.

    Rejects files that:
    - Do not exist or cannot be resolved
    - Are unreadable by soundfile
    - Have zero frames or non-positive sample rate
    - Exceed max_duration_sec (default: 10.0 s)
    - Contain non-finite values (NaN / Inf)
    - Have effectively zero acoustic energy (L2 norm < 1e-8)
    """
    if not path_or_name:
        return False, "No IR file specified"
    p = Path(path_or_name)
    if not p.is_file():
        return False, f"IR file not found: {path_or_name}"

    try:
        import soundfile as sf
        info = sf.info(os.fspath(p))
    except Exception as exc:
        return False, f"Cannot read audio metadata from {p.name}: {exc}"

    if info.frames <= 0:
        return False, f"IR file has zero audio frames: {p.name}"
    if info.samplerate <= 0:
        return False, f"IR file has invalid samplerate ({info.samplerate}): {p.name}"

    duration = info.frames / info.samplerate
    if duration > max_duration_sec:
        return False, (
            f"IR duration ({duration:.2f}s) exceeds maximum allowed ({max_duration_sec:.1f}s): {p.name}"
        )

    try:
        data, _ = sf.read(os.fspath(p), dtype="float32", always_2d=True)
    except Exception as exc:
        return False, f"Cannot decode audio samples from {p.name}: {exc}"

    if not np.all(np.isfinite(data)):
        return False, f"IR file contains NaN or Inf values: {p.name}"

    energy = float(np.sqrt(np.sum(data.astype(np.float64) ** 2)))
    if energy < 1e-8:
        return False, f"IR file has zero or near-zero energy: {p.name}"

    return True, None


def get_bundled_ir_profiles_dir() -> Path:
    """Return the bundled read-only assets directory containing default IR WAV files."""
    return bundled_root() / "assets" / "ir_profiles"


def get_ir_profiles_dir() -> Path:
    """Return the read-only bundled directory containing IR profiles (side-effect free)."""
    return get_bundled_ir_profiles_dir()


def get_user_ir_profiles_dir() -> Path:
    """Return the user-writable application IR profiles directory in app data (side-effect free)."""
    return user_ir_dir()


def is_user_profile(path_or_name: str | Path | None) -> bool:
    """Return True if path_or_name resolves to a profile in the user-writable IR directory."""
    if not path_or_name:
        return False
    resolved = resolve_ir_path(path_or_name)
    if resolved is None:
        return False
    user_dir = get_user_ir_profiles_dir().resolve()
    try:
        resolved.resolve().relative_to(user_dir)
        return True
    except ValueError:
        return False


def sanitize_ir_name(name: str) -> str:
    """Strip illegal characters and normalize name for filesystem storage."""
    import re
    clean = re.sub(r'[\\/*?:"<>|]', "", name)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean if clean else "Untitled IR"


def list_available_ir_profiles() -> list[str]:
    """Return unique sorted filenames for available .wav impulse responses across IR directories.

    When the same filename exists in both user and bundled directories, the user one wins
    consistently with resolve_ir_path precedence.
    """
    profiles: set[str] = set()
    user_dir = get_user_ir_profiles_dir()
    bundled_dir = get_bundled_ir_profiles_dir()
    for d in (user_dir, bundled_dir):
        if d.is_dir():
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() == ".wav":
                    profiles.add(f.name)
    return sorted(list(profiles), key=lambda s: s.lower())


def resolve_ir_path(path_or_name: str | Path | None) -> Path | None:
    """Resolve an IR file path from absolute path, user dir, bundled dir, or stem match.

    Precedence order:
    1. Absolute existing file path
    2. User IR profiles directory (by relative path or filename)
    3. Bundled IR profiles directory (by relative path or filename, or relative to bundled_root)
    4. Stem match (case-insensitive, checking user dir first, then bundled dir)

    Implicit process CWD-relative resolution on bare names is explicitly excluded.
    """
    if not path_or_name:
        return None

    candidate = Path(path_or_name)

    # 1. Absolute existing path
    if candidate.is_absolute() and candidate.is_file():
        return candidate.resolve()

    user_dir = get_user_ir_profiles_dir()
    bundled_dir = get_bundled_ir_profiles_dir()

    # 2. User directory by candidate path or filename
    in_user = user_dir / candidate
    if in_user.is_file():
        return in_user.resolve()

    by_user_filename = user_dir / candidate.name
    if by_user_filename.is_file():
        return by_user_filename.resolve()

    # 3. Bundled directory by candidate path or filename
    in_bundled = bundled_dir / candidate
    if in_bundled.is_file():
        return in_bundled.resolve()

    by_bundled_filename = bundled_dir / candidate.name
    if by_bundled_filename.is_file():
        return by_bundled_filename.resolve()

    # Relative to bundled_root (e.g. 'assets/ir_profiles/<name>')
    relative_bundled = bundled_root() / candidate
    if relative_bundled.is_file():
        return relative_bundled.resolve()

    # 4. Stem match (case-insensitive, checking user dir first, then bundled dir)
    target_stem = candidate.stem.lower()
    for d in (user_dir, bundled_dir):
        if d.is_dir():
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() == ".wav" and f.stem.lower() == target_stem:
                    return f.resolve()

    return None


class IRConvolutionFilter(PreallocatedFrameFilter):
    """Impulse Response Convolution DSP filter node based on pedalboard.Convolution."""

    filter_key: str = "ir_convolution"
    is_prewarm: bool = False
    reports_vad: bool = False

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict | None = None,
    ) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self.filter_key = "ir_convolution"
        self._logger = get_logger(__name__)

        self._config_lock = threading.RLock()
        self._slot_defaults: dict[str, float] = {"mix": 0.25, "gain_db": 0.0}
        self._slots_config: list[dict[str, Any]] = []
        self._asset_cache: dict[str, _IRAsset] = {}
        self._last_logged_warns: set[str] = set()

        self._rt_error: str | None = None
        self._last_log_time: float = 0.0
        self._fallback_asset = _IRAsset()

        # Pre-allocated scratch arrays for zero-allocation Tier-2 execution (§1.1, §7.4)
        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)
        self._conv_output = np.empty((frame_samples, channels), dtype=np.float32)

        if settings is not None:
            self.apply_settings(settings)

        # Synchronize reset seen so initial state does not trigger unexpected reset
        self._reset_seen = self._reset_gen

    # --- Properties (Non-blocking Observability) ---

    @property
    def mix(self) -> float:
        """Return Dry/Wet mix blend factor in range [0.0, 1.0]."""
        with self._config_lock:
            if self._slots_config:
                return float(self._slots_config[0].get("mix", self._slot_defaults.get("mix", 0.25)))
            return float(self._slot_defaults.get("mix", 0.25))

    @mix.setter
    def mix(self, value: float) -> None:
        self.apply_setting("mix", value)

    @property
    def gain_db(self) -> float:
        """Return output gain adjustment in dB in range [-12.0, 12.0]."""
        with self._config_lock:
            if self._slots_config:
                return float(self._slots_config[0].get("gain_db", self._slot_defaults.get("gain_db", 0.0)))
            return float(self._slot_defaults.get("gain_db", 0.0))

    @gain_db.setter
    def gain_db(self, value: float) -> None:
        self.apply_setting("gain_db", value)

    @property
    def ir_file(self) -> str:
        """Return configured impulse response file reference."""
        with self._config_lock:
            if self._slots_config:
                return str(self._slots_config[0].get("file", self._slots_config[0].get("ir_file", "")) or "")
            return ""

    @ir_file.setter
    def ir_file(self, value: str) -> None:
        self.apply_setting("ir_file", value)

    @property
    def slots(self) -> tuple[IRSlotRuntime, ...]:
        """Return the immutable sequence of runtime IR slots."""
        rt = self._pending_rt if self._pending_rt is not None else self._rt
        if isinstance(rt, IRRuntimeSnapshot):
            return rt.slots
        return ()

    @property
    def loaded_file(self) -> str | None:
        """Return path of the currently loaded impulse response file without blocking."""
        rt = self._pending_rt if self._pending_rt is not None else self._rt
        if isinstance(rt, IRRuntimeSnapshot) and rt.slots:
            for s in rt.slots:
                if s.asset.loaded_file:
                    return s.asset.loaded_file
        if self._fallback_asset.loaded_file:
            return self._fallback_asset.loaded_file
        return None

    @property
    def last_error(self) -> str | None:
        """Return description of the most recent error, or None if healthy without blocking."""
        if self._rt_error is not None:
            return self._rt_error
        if self._last_error is not None:
            return self._last_error
        rt = self._pending_rt if self._pending_rt is not None else self._rt
        if isinstance(rt, IRRuntimeSnapshot):
            if rt.error is not None:
                return rt.error
            for s in rt.slots:
                if s.asset.error is not None:
                    return s.asset.error
        return None

    @property
    def status(self) -> str:
        """Return current operational status of the filter node without blocking (§7.3)."""
        if not self.enabled:
            return "disabled"
        if self._rt_error is not None or self._last_error is not None or self._lifecycle_state == FilterState.FAILED:
            return "error"

        with self._config_lock:
            has_file = any(bool(s.get("file", s.get("ir_file", ""))) for s in self._slots_config)
            if not self._slots_config or not has_file:
                return "no_ir"

        rt = self._pending_rt if self._pending_rt is not None else self._rt
        if isinstance(rt, IRRuntimeSnapshot):
            if rt.error is not None or any(s.asset.error is not None for s in rt.slots):
                return "error"
            if any(s.asset.conv is not None for s in rt.slots):
                return "ready"
            return "no_ir"

        return "no_ir"

    @property
    def _asset(self) -> _IRAsset:
        rt = self._pending_rt if self._pending_rt is not None else self._rt
        if isinstance(rt, IRRuntimeSnapshot) and rt.slots:
            return rt.slots[0].asset
        if isinstance(rt, _IRAsset):
            return rt
        return self._fallback_asset

    @_asset.setter
    def _asset(self, val: _IRAsset) -> None:
        self._fallback_asset = val
        slot = IRSlotRuntime(
            slot_id="slot_0",
            name="IR",
            ir_file=val.requested_file or val.loaded_file or "",
            enabled=True,
            mix=self.mix,
            gain_db=self.gain_db,
            linear_gain=float(10.0 ** (self.gain_db / 20.0)),
            asset=val,
        )
        snapshot = IRRuntimeSnapshot(slots=(slot,), error=val.error)
        self._pending_rt = snapshot
        self._rt = snapshot

    @property
    def _conv(self) -> Any:
        return self._asset.conv

    @property
    def _wet_gain(self) -> float:
        return self._asset.wet_gain

    # --- Configuration Methods ---

    def apply_settings(self, section: dict[str, Any]) -> None:
        """Apply a complete settings dictionary section for this filter."""
        if not isinstance(section, dict):
            return
        with self._config_lock:
            if "enabled" in section:
                self._set_enabled(bool(section["enabled"]))
            params = {k: v for k, v in section.items() if k != "enabled"}
            if params:
                self._apply_parameters(params)

    def apply_setting(self, name: str, value: Any) -> None:
        """Apply a single named parameter update."""
        with self._config_lock:
            if name == "enabled":
                self._set_enabled(bool(value))
            else:
                self._apply_parameters({name: value})

    def configure(self, path: str, value: Any) -> None:
        """Apply parameter mutations or snapshot updates off the audio thread."""
        if path == "":
            if isinstance(value, dict):
                if "dsp" in value and "ir_convolution" in value["dsp"]:
                    self.apply_settings(value["dsp"]["ir_convolution"])
                elif "ir_convolution" in value:
                    self.apply_settings(value["ir_convolution"])
            return

        if path in ("dsp.ir_convolution", "ir_convolution") or path.endswith(".ir_convolution"):
            if isinstance(value, dict):
                self.apply_settings(value)
            return

        prefix = "dsp.ir_convolution."
        if path.startswith(prefix):
            self.apply_setting(path[len(prefix):], value)
            return

        if ".ir_convolution." in path:
            self.apply_setting(path.split(".ir_convolution.")[-1], value)
            return

        super().configure(path, value)

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        """Internal parameter mutation handler (called under _config_lock)."""
        needs_prep = False
        needs_reset = False

        if "slot_defaults" in params and isinstance(params["slot_defaults"], dict):
            if "mix" in params["slot_defaults"]:
                self._slot_defaults["mix"] = float(np.clip(float(params["slot_defaults"]["mix"]), 0.0, 1.0))
            if "gain_db" in params["slot_defaults"]:
                self._slot_defaults["gain_db"] = float(np.clip(float(params["slot_defaults"]["gain_db"]), -12.0, 12.0))

        if "slots" in params and isinstance(params["slots"], list):
            self._slots_config = [dict(s) for s in params["slots"] if isinstance(s, dict)]
            has_slots = bool(self._slots_config and any(s.get("file") or s.get("ir_file") for s in self._slots_config))
            if has_slots or self.is_ready:
                needs_prep = True
                needs_reset = True

        if "ir_file" in params:
            new_file = str(params["ir_file"] or "")
            if self._slots_config:
                old_file = str(self._slots_config[0].get("file", self._slots_config[0].get("ir_file", "")) or "")
                self._slots_config[0]["file"] = new_file
                if new_file or self.is_ready:
                    needs_prep = True
                if old_file != new_file:
                    needs_reset = True
            else:
                if new_file:
                    self._slots_config = [{
                        "id": "slot_0",
                        "name": Path(new_file).stem,
                        "file": new_file,
                        "enabled": True,
                        "mix": self._slot_defaults["mix"],
                        "gain_db": self._slot_defaults["gain_db"],
                    }]
                    needs_prep = True
                    needs_reset = True

        if "mix" in params:
            new_mix = float(np.clip(float(params["mix"]), 0.0, 1.0))
            current_mix = float(self._slots_config[0].get("mix", self._slot_defaults.get("mix", 0.25))) if self._slots_config else float(self._slot_defaults.get("mix", 0.25))
            was_zero = (current_mix <= 0.0)
            now_positive = (new_mix > 0.0)
            if was_zero and now_positive:
                needs_reset = True
            if self._slots_config:
                self._slots_config[0]["mix"] = new_mix
            self._slot_defaults["mix"] = new_mix
            if self.is_ready or (self._slots_config and any(s.get("file") for s in self._slots_config)):
                needs_prep = True

        if "gain_db" in params:
            new_gain = float(np.clip(float(params["gain_db"]), -12.0, 12.0))
            if self._slots_config:
                self._slots_config[0]["gain_db"] = new_gain
            self._slot_defaults["gain_db"] = new_gain
            needs_prep = True

        if needs_reset:
            self.request_reset()
        if needs_prep:
            self.request_prepare(force=True)

    # --- Background Prepare (PrepareExecutor) ---

    def _measure_wet_gain(self, path: str, mtime: float | None = None) -> float:
        """Measure wet-path gain by probing impulse response energy through pedalboard."""
        import soundfile as sf

        cache_mtime = mtime if mtime is not None else (os.path.getmtime(path) if os.path.exists(path) else 0.0)
        cache_key = (os.fspath(path), cache_mtime, self.sample_rate, self.channels)
        with _WET_GAIN_LOCK:
            if cache_key in _WET_GAIN_CACHE:
                return _WET_GAIN_CACHE[cache_key]

        probe = pedalboard.Convolution(path, sample_rate=self.sample_rate)
        info = sf.info(path)
        ir_len = int(np.ceil(info.frames * self.sample_rate / info.samplerate))
        n = (ir_len // self.frame_samples + 2) * self.frame_samples
        imp = np.zeros((self.channels, n), dtype=np.float32)
        imp[:, 0] = 1.0
        out = probe.process(np.ascontiguousarray(imp), self.sample_rate, reset=False)
        energy = float(np.sqrt(np.mean(np.sum(out.astype(np.float64) ** 2, axis=1))))
        gain = 1.0 / max(energy, 1e-8)

        with _WET_GAIN_LOCK:
            _WET_GAIN_CACHE[cache_key] = gain
        return gain

    def _create_asset(self, ir_path_or_name: str) -> _IRAsset:
        """Build an immutable _IRAsset off the audio thread with failure deduplication."""
        if not ir_path_or_name:
            return _IRAsset(conv=None, wet_gain=1.0, loaded_file=None, mtime=None, error=None, requested_file="")

        resolved = resolve_ir_path(ir_path_or_name)
        if resolved is None or not resolved.is_file():
            err = f"IR file not found or invalid: {ir_path_or_name}"
            if ir_path_or_name not in self._last_logged_warns:
                self._last_logged_warns.add(ir_path_or_name)
                self._logger.warning(err)
            return _IRAsset(conv=None, wet_gain=1.0, loaded_file=None, mtime=None, error=err, requested_file=ir_path_or_name)

        try:
            mtime = os.path.getmtime(resolved)
        except OSError:
            mtime = 0.0

        cached = self._asset_cache.get(ir_path_or_name)
        if cached is not None and cached.loaded_file == os.fspath(resolved) and cached.mtime == mtime:
            return cached

        valid, err_msg = validate_ir_file(resolved, MAX_IR_DURATION_SECONDS)
        if not valid:
            err = f"IR file validation rejected '{resolved.name}': {err_msg}"
            if ir_path_or_name not in self._last_logged_warns:
                self._last_logged_warns.add(ir_path_or_name)
                self._logger.warning(err)
            asset = _IRAsset(conv=None, wet_gain=1.0, loaded_file=os.fspath(resolved), mtime=mtime, error=err, requested_file=ir_path_or_name)
            self._asset_cache[ir_path_or_name] = asset
            return asset

        try:
            conv = pedalboard.Convolution(os.fspath(resolved), sample_rate=self.sample_rate)
            wet_gain = self._measure_wet_gain(os.fspath(resolved), mtime=mtime)
            self._logger.info(
                "Loaded IR convolution profile: %s (calibrated wet gain: %.4f)",
                resolved,
                wet_gain,
            )
            asset = _IRAsset(
                conv=conv,
                wet_gain=wet_gain,
                loaded_file=os.fspath(resolved),
                mtime=mtime,
                error=None,
                requested_file=ir_path_or_name,
            )
            self._asset_cache[ir_path_or_name] = asset
            return asset
        except Exception as exc:
            err = f"Failed to load IR profile '{resolved.name}': {exc}"
            if ir_path_or_name not in self._last_logged_warns:
                self._last_logged_warns.add(ir_path_or_name)
                self._logger.warning(err)
            asset = _IRAsset(conv=None, wet_gain=1.0, loaded_file=os.fspath(resolved), mtime=mtime, error=err, requested_file=ir_path_or_name)
            self._asset_cache[ir_path_or_name] = asset
            return asset

    def _build_runtime(self, gen: int) -> IRRuntimeSnapshot:
        """Build and prime IR asset snapshot off the audio thread on PrepareExecutor."""
        with self._config_lock:
            slots_data = list(self._slots_config)
            defaults = dict(self._slot_defaults)

        new_slots: list[IRSlotRuntime] = []
        first_error: str | None = None

        for idx, s_dict in enumerate(slots_data):
            slot_id = str(s_dict.get("id", f"slot_{idx}"))
            name = str(s_dict.get("name", ""))
            ir_file = str(s_dict.get("file", s_dict.get("ir_file", "")) or "")
            enabled = bool(s_dict.get("enabled", True))
            mix = float(np.clip(float(s_dict.get("mix", defaults.get("mix", 0.25))), 0.0, 1.0))
            gain_db = float(np.clip(float(s_dict.get("gain_db", defaults.get("gain_db", 0.0))), -12.0, 12.0))
            linear_gain = float(10.0 ** (gain_db / 20.0))

            asset = self._create_asset(ir_file) if ir_file else _IRAsset()
            if asset.error is not None and first_error is None:
                first_error = asset.error

            new_slots.append(
                IRSlotRuntime(
                    slot_id=slot_id,
                    name=name or (Path(ir_file).stem if ir_file else "IR Filter"),
                    ir_file=ir_file,
                    enabled=enabled,
                    mix=mix,
                    gain_db=gain_db,
                    linear_gain=linear_gain,
                    asset=asset,
                )
            )

        return IRRuntimeSnapshot(slots=tuple(new_slots), error=first_error)

    # --- Real-Time Audio Context (Tier-2) ---

    def _process_bypass(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Bit-exact pass-through in bypass state (§7.4)."""
        matrix, mono = self._matrix(frame)
        np.copyto(self._output, matrix)
        return self._result(mono, sanitize=False), 0.0

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        """Process active frame when runtime snapshot is present and filter is enabled."""
        matrix, mono = self._matrix(frame)
        if not isinstance(rt, IRRuntimeSnapshot) or not rt.slots:
            np.copyto(self._output, matrix)
            return self._result(mono, sanitize=False), 0.0

        active_slots = [s for s in rt.slots if s.enabled and s.asset.conv is not None]
        if not active_slots:
            np.copyto(self._output, matrix)
            return self._result(mono, sanitize=False), 0.0

        had_error = False
        np.copyto(self._output, matrix)
        for slot in active_slots:
            np.copyto(self._dry_buffer, self._output)
            if slot.mix <= 0.0:
                if slot.linear_gain != 1.0:
                    np.multiply(self._output, slot.linear_gain, out=self._output)
                continue

            np.copyto(self._plugin_input, self._output.T)
            try:
                proc = slot.asset.conv.process(
                    self._plugin_input,
                    self.sample_rate,
                    reset=False,
                )
            except Exception as exc:
                had_error = True
                self._report_rt_error(f"Convolution process error: {exc}")
                continue

            if proc is None or proc.shape[1] != self.frame_samples:
                continue

            if proc.shape == self._plugin_input.shape:
                np.copyto(self._conv_output, proc.T)
            elif self.channels == 1 and proc.ndim == 2:
                np.copyto(self._conv_output[:, 0], proc[0, :])
            else:
                continue

            if slot.mix >= 1.0:
                np.multiply(self._conv_output, slot.asset.wet_gain, out=self._output)
            else:
                wet_coeff = slot.mix * slot.asset.wet_gain
                np.multiply(self._conv_output, wet_coeff, out=self._blend_scratch)
                np.multiply(self._dry_buffer, 1.0 - slot.mix, out=self._output)
                np.add(self._output, self._blend_scratch, out=self._output)

            if slot.linear_gain != 1.0:
                np.multiply(self._output, slot.linear_gain, out=self._output)

        if not had_error:
            self._rt_error = None
        return self._result(mono, sanitize=True), 0.0

    def _handle_active_reset(self, rt: Any) -> None:
        """Idempotently clear internal convolution delay lines and buffers on Tier-2."""
        self._rt_error = None
        if isinstance(rt, IRRuntimeSnapshot):
            rt.reset()
        elif isinstance(rt, _IRAsset):
            rt.reset()
        self._dry_buffer.fill(0.0)
        self._plugin_input.fill(0.0)
        self._blend_scratch.fill(0.0)
        self._conv_output.fill(0.0)
        self._output.fill(0.0)

    def _report_rt_error(self, message: str) -> None:
        """Rate-limited error reporting for audio-thread exceptions (at most once every 5.0 s)."""
        now = time.monotonic()
        self._rt_error = message
        if now - self._last_log_time >= 5.0:
            self._last_log_time = now
            self._logger.warning(message)

    def release(self) -> None:
        """Release allocated resources during pipeline teardown (§7.3)."""
        super().release()
        self._handle_active_reset(None)
        with self._config_lock:
            self._slots_config = []
            self._slot_defaults = {"mix": 0.25, "gain_db": 0.0}
            self._asset_cache.clear()
