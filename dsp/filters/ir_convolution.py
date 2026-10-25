"""Impulse Response (IR) Convolution DSP filter node with pre-allocated buffers and zero-allocation execution."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any
import numpy as np
import pedalboard

from dsp.base_filter import PreallocatedFrameFilter, FilterState
from utils.config import bundled_root
from utils.logger import get_logger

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
    """Return the user-writable application IR profiles directory in app data."""
    from utils.config import user_config_path
    cfg_path = user_config_path("Audix")
    p = cfg_path.parent / "ir_profiles"
    p.mkdir(parents=True, exist_ok=True)
    return p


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

        cfg = settings or {}
        enabled = bool(cfg.get("enabled", False))
        mix_val = cfg.get("mix", 0.25)
        mix = float(np.clip(float(mix_val), 0.0, 1.0))
        ir_file = str(cfg.get("ir_file", "") or "")
        gain_db = float(np.clip(float(cfg.get("gain_db", 0.0)), -12.0, 12.0))
        linear_gain = float(10.0 ** (gain_db / 20.0))

        self._params = IRParams(
            enabled=enabled,
            mix=mix,
            ir_file=ir_file,
            gain_db=gain_db,
            linear_gain=linear_gain,
        )
        self._asset = _IRAsset(requested_file=ir_file)
        self._slots: tuple[IRSlotRuntime, ...] = ()
        self._pending_slots: tuple[IRSlotRuntime, ...] = ()
        self._rt_error: str | None = None
        self._last_log_time: float = 0.0

        # Pre-allocated arrays for zero-allocation Tier-2 execution (§1.1, §7.4)
        # self._output is shape (frame_samples, channels) allocated in super().__init__
        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)
        self._conv_output = np.empty((frame_samples, channels), dtype=np.float32)

        if "slots" in cfg and isinstance(cfg["slots"], list):
            self._apply_slots_config(cfg["slots"])
        elif ir_file:
            self.request_prepare()

    @property
    def _asset(self) -> _IRAsset:
        rt = self._rt or self._pending_rt
        if isinstance(rt, _IRAsset) and rt.conv is not None:
            return rt
        return self.__dict__.get("_asset_val", _IRAsset())

    @_asset.setter
    def _asset(self, val: _IRAsset) -> None:
        self.__dict__["_asset_val"] = val
        self._rt = val
        self._pending_rt = val

    @property
    def enabled(self) -> bool:
        """Return True if the filter is enabled."""
        return self._params.enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self.configure("dsp.ir_convolution.enabled", value)

    @property
    def mix(self) -> float:
        """Return the Dry/Wet mix blend factor in range [0.0, 1.0]."""
        return self._params.mix

    @property
    def gain_db(self) -> float:
        """Return the output gain adjustment in dB in range [-12.0, 12.0]."""
        return self._params.gain_db

    @property
    def slots(self) -> tuple[IRSlotRuntime, ...]:
        """Return the immutable sequence of runtime IR slots."""
        return self._pending_slots if self._pending_slots else self._slots

    @property
    def ir_file(self) -> str:
        """Return the configured impulse response file reference."""
        return self._params.ir_file

    @property
    def loaded_file(self) -> str | None:
        """Return path of the currently loaded impulse response file."""
        if self._lifecycle_state == FilterState.PREPARING:
            self.wait_until_ready(timeout=1.0)
        rt = self._rt or self._pending_rt
        if rt is not None and getattr(rt, "loaded_file", None):
            return rt.loaded_file
        return self._asset.loaded_file

    @property
    def _conv(self) -> Any:
        if self._asset.conv is not None:
            return self._asset.conv
        rt = self._rt or self._pending_rt
        return getattr(rt, "conv", None) if rt is not None else None

    @property
    def _wet_gain(self) -> float:
        if self._asset.conv is not None:
            return self._asset.wet_gain
        rt = self._rt or self._pending_rt
        return getattr(rt, "wet_gain", 1.0) if rt is not None else 1.0

    @property
    def status(self) -> str:
        """Return the current operational status of the filter node (§7.3)."""
        if self._lifecycle_state == FilterState.PREPARING:
            self.wait_until_ready(timeout=1.0)

        if not self._params.enabled:
            return "disabled"
        if self.last_error is not None or self._lifecycle_state == FilterState.FAILED:
            return "error"
        if not self._params.ir_file:
            return "no_ir"
        conv = self._conv
        if conv is None:
            return "no_ir"
        return "ready"

    @property
    def last_error(self) -> str | None:
        """Return description of the most recent error, or None if healthy."""
        if self._lifecycle_state == FilterState.PREPARING:
            self.wait_until_ready(timeout=1.0)
        return self._rt_error or self._last_error or self._asset.error

    def _measure_wet_gain(self, path: str, mtime: float | None = None) -> float:
        """Measure the wet-path gain by probing impulse response energy through pedalboard."""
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
        # Root-mean-square energy across channels preserves stereo imaging balance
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
            if self._asset.requested_file == ir_path_or_name and self._asset.error is not None:
                return self._asset
            err = f"IR file not found or invalid: {ir_path_or_name}"
            self._logger.warning(err)
            return _IRAsset(conv=None, wet_gain=1.0, loaded_file=None, mtime=None, error=err, requested_file=ir_path_or_name)

        try:
            mtime = os.path.getmtime(resolved)
        except OSError:
            mtime = 0.0

        if (
            self._asset.requested_file == ir_path_or_name
            and self._asset.loaded_file == os.fspath(resolved)
            and self._asset.mtime == mtime
        ):
            return self._asset

        valid, err_msg = validate_ir_file(resolved, MAX_IR_DURATION_SECONDS)
        if not valid:
            if (
                self._asset.requested_file == ir_path_or_name
                and self._asset.mtime == mtime
                and self._asset.error is not None
            ):
                return self._asset
            err = f"IR file validation rejected '{resolved.name}': {err_msg}"
            self._logger.warning(err)
            return _IRAsset(conv=None, wet_gain=1.0, loaded_file=os.fspath(resolved), mtime=mtime, error=err, requested_file=ir_path_or_name)

        try:
            conv = pedalboard.Convolution(os.fspath(resolved), sample_rate=self.sample_rate)
            wet_gain = self._measure_wet_gain(os.fspath(resolved), mtime=mtime)
            self._logger.info(
                "Loaded IR convolution profile: %s (calibrated wet gain: %.4f)",
                resolved,
                wet_gain,
            )
            return _IRAsset(
                conv=conv,
                wet_gain=wet_gain,
                loaded_file=os.fspath(resolved),
                mtime=mtime,
                error=None,
                requested_file=ir_path_or_name,
            )
        except Exception as exc:
            err = f"Failed to load IR profile '{resolved.name}': {exc}"
            self._logger.warning(err)
            return _IRAsset(conv=None, wet_gain=1.0, loaded_file=os.fspath(resolved), mtime=mtime, error=err, requested_file=ir_path_or_name)


    def _build_runtime(self, gen: int) -> _IRAsset:
        """Build and prime IR asset off the UI/ctor thread on PrepareExecutor."""
        ir_file = self._params.ir_file
        if not ir_file:
            asset = _IRAsset(conv=None, wet_gain=1.0, loaded_file=None, mtime=None, error=None, requested_file="")
            self._asset = asset
            return asset

        asset = self._create_asset(ir_file)
        self._asset = asset
        if asset.error is not None:
            raise RuntimeError(asset.error)
        return asset

    def _free_runtime(self, rt: Any) -> None:
        if rt is not None and hasattr(rt, "conv") and rt.conv is not None:
            if hasattr(rt.conv, "reset"):
                try:
                    rt.conv.reset()
                except Exception:
                    pass

    def _load_ir(self, ir_path_or_name: str) -> bool:
        """Backward-compatible loader that creates and publishes a new _IRAsset."""
        asset = self._create_asset(ir_path_or_name)
        self._asset = asset
        return asset.conv is not None

    def _report_rt_error(self, message: str) -> None:
        """Rate-limited error reporting for audio-thread exceptions (at most once every 5.0 s)."""
        now = time.monotonic()
        self._rt_error = message
        if now - self._last_log_time >= 5.0:
            self._last_log_time = now
            self._logger.warning(message)

    def process(
        self, frame: np.ndarray, far_end_ref: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        """Process a 10 ms canonical frame through the impulse response convolution."""
        # Non-blocking runtime swap (make-before-break)
        pending = self._pending_rt
        if pending is not self._rt:
            old_rt = self._rt
            self._rt = pending
            if isinstance(pending, _IRAsset):
                self._asset = pending
            if old_rt is not None:
                self._graveyard.put_nowait(old_rt)

        if self._reset_gen != self._reset_seen:
            self._reset_seen = self._reset_gen
            self._handle_active_reset(self._rt)

        params = self._params
        asset = self._asset

        matrix, mono = self._matrix(frame)

        # Check pending slots swap (make-before-break COW)
        pending_slots = self._pending_slots
        if pending_slots is not self._slots:
            old_slots = self._slots
            self._slots = pending_slots
            if old_slots:
                for s in old_slots:
                    if s.asset.conv is not None and not any(ns.asset.conv is s.asset.conv for ns in pending_slots):
                        self._graveyard.put_nowait(s.asset)

        # Multi-slot processing path
        if self._slots:
            active_slots = [s for s in self._slots if s.enabled and s.asset.conv is not None]
            if not active_slots:
                np.copyto(self._output, matrix)
                return self._result(mono, sanitize=False), 0.0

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

            self._rt_error = None
            return self._result(mono, sanitize=True), 0.0

        # Bit-exact identity pass-through when disabled or no IR loaded (§7.4)
        if not params.enabled or asset.conv is None:
            np.copyto(self._output, matrix)
            return self._result(mono, sanitize=False), 0.0

        # Save dry input buffer for dry/wet blending
        np.copyto(self._dry_buffer, matrix)

        # 0% Mix (100% dry) optimization: bit-exact pass-through without convolution compute
        if params.mix <= 0.0:
            np.copyto(self._output, self._dry_buffer)
            if params.linear_gain != 1.0:
                np.multiply(self._output, params.linear_gain, out=self._output)
            return self._result(mono, sanitize=False), 0.0

        # Transpose input to pedalboard's expected (channels, samples) contiguous layout
        np.copyto(self._plugin_input, matrix.T)

        try:
            # Continuous streaming: reset=False maintains convolution history across frames
            proc = asset.conv.process(
                self._plugin_input,
                self.sample_rate,
                reset=False,
            )
        except Exception as exc:
            self._report_rt_error(f"Convolution process error: {exc}")
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        if proc is None or proc.shape[1] != self.frame_samples:
            self._report_rt_error(
                f"Unexpected convolution output shape: {proc.shape if proc is not None else None}"
            )
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        if proc.shape == self._plugin_input.shape:
            np.copyto(self._conv_output, proc.T)
        elif self.channels == 1 and proc.ndim == 2:
            # Downmix / channel mismatch adapter (e.g. stereo IR on mono pipeline)
            np.copyto(self._conv_output[:, 0], proc[0, :])
        else:
            self._report_rt_error(f"Incompatible channel layout from convolution: {proc.shape}")
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        # Apply Mix parameter (Dry/Wet) with calibrated wet gain compensation
        if params.mix >= 1.0:
            np.multiply(self._conv_output, asset.wet_gain, out=self._output)
        else:
            # Fold wet gain into mix coefficient: wet * (mix * wet_gain)
            wet_coeff = params.mix * asset.wet_gain
            np.multiply(self._conv_output, wet_coeff, out=self._blend_scratch)
            # _output = dry * (1 - mix)
            np.multiply(self._dry_buffer, 1.0 - params.mix, out=self._output)
            # _output = _output + _blend_scratch
            np.add(self._output, self._blend_scratch, out=self._output)

        if params.linear_gain != 1.0:
            np.multiply(self._output, params.linear_gain, out=self._output)

        self._rt_error = None
        return self._result(mono, sanitize=True), 0.0

    def _handle_active_reset(self, rt: Any) -> None:
        """Idempotently clear internal convolution delay lines and buffers on Tier-2."""
        self._rt_error = None
        asset = rt if isinstance(rt, _IRAsset) else self._asset
        if asset is not None and asset.conv is not None and hasattr(asset.conv, "reset"):
            try:
                asset.conv.reset()
            except Exception:
                pass
        for s in self._slots:
            if s.asset is not None and s.asset.conv is not None and hasattr(s.asset.conv, "reset"):
                try:
                    s.asset.conv.reset()
                except Exception:
                    pass
        self._dry_buffer.fill(0.0)
        self._plugin_input.fill(0.0)
        self._blend_scratch.fill(0.0)
        self._conv_output.fill(0.0)
        self._output.fill(0.0)

    def reset(self) -> None:
        """Idempotently clear internal convolution delay lines and buffers (§7.3)."""
        super().reset()
        self._handle_active_reset(self._rt)

    def release(self) -> None:
        """Release allocated resources during pipeline teardown (§7.3)."""
        super().release()
        self._handle_active_reset(None)
        self._asset = _IRAsset()
        self._params = IRParams()
        self._slots = ()
        self._pending_slots = ()

    def _apply_slots_config(self, slots_data: list[dict[str, Any]]) -> None:
        """Parse slot configurations, build assets off audio thread, and atomically swap slots."""
        new_slots: list[IRSlotRuntime] = []
        existing_assets = {s.slot_id: s.asset for s in self._slots}

        for s_dict in slots_data:
            if not isinstance(s_dict, dict):
                continue
            slot_id = str(s_dict.get("id", ""))
            name = str(s_dict.get("name", ""))
            ir_file = str(s_dict.get("file", s_dict.get("ir_file", "")) or "")
            enabled = bool(s_dict.get("enabled", True))
            mix = float(np.clip(float(s_dict.get("mix", 0.5)), 0.0, 1.0))
            gain_db = float(np.clip(float(s_dict.get("gain_db", 0.0)), -12.0, 12.0))
            linear_gain = float(10.0 ** (gain_db / 20.0))

            asset = existing_assets.get(slot_id)
            if asset is None or asset.requested_file != ir_file or asset.conv is None:
                asset = self._create_asset(ir_file) if ir_file else _IRAsset()

            new_slots.append(
                IRSlotRuntime(
                    slot_id=slot_id,
                    name=name,
                    ir_file=ir_file,
                    enabled=enabled,
                    mix=mix,
                    gain_db=gain_db,
                    linear_gain=linear_gain,
                    asset=asset,
                )
            )

        new_tuple = tuple(new_slots)
        self._pending_slots = new_tuple
        if not self._slots:
            self._slots = new_tuple
        self.request_reset()

    def configure(self, path: str, value: Any) -> None:
        """Apply parameter mutations or snapshot updates off the audio thread (§7.3).

        Thread-safety contract:
        - Parameter references are published via atomic reference swaps.
        - The real-time audio thread consumes updates lock-free in O(1) time without blocking.
        - Heavy operations (IR file reading, audio validation, probe calibration) execute
          synchronously off the audio thread before publishing the new asset reference.
        """
        current_params = self._params
        current_asset = self._asset

        if path == "":
            if isinstance(value, dict) and "dsp" in value and "ir_convolution" in value["dsp"]:
                ir_cfg = value["dsp"]["ir_convolution"]
                if isinstance(ir_cfg, dict):
                    self._apply_config_dict(ir_cfg)
            return

        if path == "dsp.ir_convolution":
            if isinstance(value, dict):
                self._apply_config_dict(value)
            return

        if path in ("dsp.ir_convolution.slots", "dsp.ir_convolution.instances") or path.endswith(".ir_convolution.slots"):
            if isinstance(value, list):
                self._apply_slots_config(value)
            return

        if path in ("dsp.ir_convolution.gain_db",) or path.endswith(".ir_convolution.gain_db"):
            gain_val = float(np.clip(float(value), -12.0, 12.0))
            new_params = IRParams(
                enabled=current_params.enabled,
                mix=current_params.mix,
                ir_file=current_params.ir_file,
                gain_db=gain_val,
                linear_gain=float(10.0 ** (gain_val / 20.0)),
            )
            self._publish(new_params, current_asset, needs_reset=False)
            return

        if path == "dsp.ir_convolution.enabled":
            new_enabled = bool(value)
            new_asset = current_asset
            if new_enabled and current_asset.conv is None and current_asset.error is None and current_params.ir_file:
                new_asset = self._create_asset(current_params.ir_file)

            needs_reset = (new_enabled != current_params.enabled)
            new_params = IRParams(
                enabled=new_enabled,
                mix=current_params.mix,
                ir_file=current_params.ir_file,
                gain_db=current_params.gain_db,
                linear_gain=current_params.linear_gain,
            )
            self._publish(new_params, new_asset, needs_reset=needs_reset)
            if new_enabled and current_params.ir_file and not self.is_ready:
                self.request_prepare()

        elif path == "dsp.ir_convolution.mix":
            mix_val = float(value)
            clamped_mix = float(np.clip(mix_val, 0.0, 1.0))
            was_bypassed = (current_params.mix <= 0.0)
            now_active = (clamped_mix > 0.0)
            needs_reset = (was_bypassed and now_active)
            new_params = IRParams(
                enabled=current_params.enabled,
                mix=clamped_mix,
                ir_file=current_params.ir_file,
                gain_db=current_params.gain_db,
                linear_gain=current_params.linear_gain,
            )
            self._publish(new_params, current_asset, needs_reset=needs_reset)

        elif path == "dsp.ir_convolution.ir_file":
            new_file = str(value or "")
            needs_load = (new_file != current_params.ir_file) or (current_asset.conv is None and current_asset.error is None)
            if not needs_load and new_file:
                resolved = resolve_ir_path(new_file)
                if resolved and resolved.is_file():
                    try:
                        if current_asset.mtime != os.path.getmtime(resolved):
                            needs_load = True
                    except OSError:
                        pass

            if needs_load:
                new_asset = self._create_asset(new_file)
                new_params = IRParams(
                    enabled=current_params.enabled,
                    mix=current_params.mix,
                    ir_file=new_file,
                    gain_db=current_params.gain_db,
                    linear_gain=current_params.linear_gain,
                )
                self._publish(new_params, new_asset, needs_reset=True)
                if new_file:
                    self.request_prepare()
            else:
                new_params = IRParams(
                    enabled=current_params.enabled,
                    mix=current_params.mix,
                    ir_file=new_file,
                    gain_db=current_params.gain_db,
                    linear_gain=current_params.linear_gain,
                )
                self._publish(new_params, current_asset, needs_reset=False)

    def _apply_config_dict(self, cfg: dict) -> None:
        if "slots" in cfg and isinstance(cfg["slots"], list):
            self._apply_slots_config(cfg["slots"])

        current_params = self._params
        current_asset = self._asset

        new_mix = current_params.mix
        if "mix" in cfg:
            new_mix = float(np.clip(float(cfg["mix"]), 0.0, 1.0))

        new_gain = current_params.gain_db
        if "gain_db" in cfg:
            new_gain = float(np.clip(float(cfg["gain_db"]), -12.0, 12.0))
        linear_gain = float(10.0 ** (new_gain / 20.0))

        new_enabled = bool(cfg.get("enabled", current_params.enabled))
        new_file = str(cfg.get("ir_file", current_params.ir_file) or "")

        file_changed = (new_file != current_params.ir_file)
        if not file_changed and new_file:
            resolved = resolve_ir_path(new_file)
            if resolved and resolved.is_file():
                try:
                    if current_asset.mtime != os.path.getmtime(resolved):
                        file_changed = True
                except OSError:
                    pass

        new_asset = current_asset
        if file_changed or (new_enabled and current_asset.conv is None and current_asset.error is None and new_file):
            new_asset = self._create_asset(new_file)

        was_bypassed = (current_params.mix <= 0.0)
        now_active = (new_mix > 0.0)
        needs_reset = (new_enabled != current_params.enabled) or file_changed or (was_bypassed and now_active)
        new_params = IRParams(
            enabled=new_enabled,
            mix=new_mix,
            ir_file=new_file,
            gain_db=new_gain,
            linear_gain=linear_gain,
        )
        self._publish(new_params, new_asset, needs_reset=needs_reset)
        if file_changed or (new_enabled and not self.is_ready):
            if new_file:
                self.request_prepare()

    def _publish(self, new_params: IRParams, new_asset: _IRAsset, needs_reset: bool) -> None:
        if new_asset is not self._asset:
            self._asset = new_asset
            self._rt_error = None
        self._params = new_params
        if needs_reset:
            self.request_reset()

