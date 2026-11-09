"""Impulse Response (IR) Convolution DSP filter node with pre-allocated buffers and zero-allocation execution."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Any
import numpy as np

from dsp.base_filter import PreallocatedFrameFilter
from utils.logger import get_logger
from utils.paths import bundled_root, user_ir_dir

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
    """Return unique sorted filenames for available .wav impulse responses across IR directories."""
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
            try:
                for f in d.iterdir():
                    if f.is_file() and f.suffix.lower() == ".wav" and f.stem.lower() == target_stem:
                        return f.resolve()
            except (OSError, PermissionError):
                continue

    return None


@dataclass(frozen=True)
class IRRuntime:
    """Runtime representation of prepared IR convolution."""

    def __init__(
        self,
        conv: Any = None,
        wet_gain: float = 1.0,
        ir_file: str = "",
        sample_rate: float = 48000.0,
        channels: int = 2,
        frame_samples: int = 480,
    ) -> None:
        self.conv = conv
        self.wet_gain = wet_gain
        self.ir_file = ir_file
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_samples = frame_samples
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._conv_output = np.empty((frame_samples, channels), dtype=np.float32)

    def reset(self) -> None:
        if self.conv is not None and hasattr(self.conv, "reset"):
            try:
                self.conv.reset()
            except Exception as exc:
                logger = get_logger("dsp.ir_convolution")
                logger.debug("Convolution reset error: %s", exc)

    def close(self) -> None:
        if self.conv is not None and hasattr(self.conv, "close"):
            try:
                self.conv.close()
            except Exception as exc:
                logger = get_logger("dsp.ir_convolution")
                logger.debug("Convolution close error: %s", exc)

    def process(self, frame: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Convolve frame and write into out buffer (or return internal preallocated buffer)."""
        target = out if out is not None else self._conv_output
        if self.conv is None:
            np.copyto(target, frame)
            return target

        if frame.ndim == 1 or frame.shape[1] == 1:
            val = frame[:, 0] if frame.ndim == 2 else frame
            for ch in range(self.channels):
                self._plugin_input[ch, :] = val
        else:
            np.copyto(self._plugin_input, frame.T)

        proc = self.conv.process(self._plugin_input, self.sample_rate, reset=False)

        if self.channels == 1:
            np.copyto(target[:, 0], proc[0, :])
        else:
            np.copyto(target, proc.T)
        return target


class IRConvolutionFilter(PreallocatedFrameFilter):
    """Impulse Response (IR) Convolution DSP filter node.

    Each instance hosts exactly one IR profile with mix, gain, and enabled state.
    Changing mix or gain_db updates real-time scalar values without rebuilding the runtime.
    Only changing ir_file triggers background runtime compilation via PrepareExecutor.
    """

    filter_key: str = "ir_convolution"
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict | None = None,
        filter_key: str = "ir_convolution",
    ) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self.filter_key = filter_key
        self._logger = get_logger(__name__)
        self._last_log_time = 0.0

        settings = settings or {}
        self.ir_file: str = str(settings.get("ir_file", ""))
        self.mix: float = float(np.clip(float(settings.get("mix", 0.25)), 0.0, 1.0))
        self.gain_db: float = float(np.clip(float(settings.get("gain_db", 0.0)), -12.0, 12.0))
        self._linear_gain: float = float(10.0 ** (self.gain_db / 20.0))
        self.enabled: bool = bool(settings.get("enabled", False))

        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)
        self._conv_output = np.empty((frame_samples, channels), dtype=np.float32)

        if self.enabled:
            self.request_prepare()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_prep = False
        if "ir_file" in params:
            new_file = str(params["ir_file"]) if params["ir_file"] is not None else ""
            if new_file != self.ir_file:
                self.ir_file = new_file
                needs_prep = True

        if "mix" in params:
            new_mix = float(np.clip(float(params["mix"]), 0.0, 1.0))
            was_zero = (self.mix <= 0.0)
            now_positive = (new_mix > 0.0)
            if was_zero and now_positive:
                self.request_reset()
            self.mix = new_mix

        if "gain_db" in params:
            self.gain_db = float(np.clip(float(params["gain_db"]), -12.0, 12.0))
            self._linear_gain = float(10.0 ** (self.gain_db / 20.0))

        if needs_prep:
            self.request_reset()
            if self.enabled:
                self.request_prepare(force=True)

    def _measure_wet_gain(self, path: str) -> float:
        import soundfile as sf

        try:
            cache_mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0
        except OSError:
            cache_mtime = 0.0
        cache_key = (os.fspath(path), cache_mtime, self.sample_rate, self.channels)
        with _WET_GAIN_LOCK:
            if cache_key in _WET_GAIN_CACHE:
                return _WET_GAIN_CACHE[cache_key]

        pb = _get_pedalboard()
        if pb is None:
            raise RuntimeError("pedalboard library is not available")
        probe = pb.Convolution(path, sample_rate=self.sample_rate)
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

    def _build_runtime(self, gen: int) -> IRRuntime:
        if not self.ir_file:
            return IRRuntime(
                conv=None,
                wet_gain=1.0,
                ir_file="",
                sample_rate=float(self.sample_rate),
                channels=self.channels,
                frame_samples=self.frame_samples,
            )

        resolved = resolve_ir_path(self.ir_file)
        if resolved is None or not resolved.is_file():
            raise FileNotFoundError(f"IR file not found or invalid: {self.ir_file}")

        valid, err_msg = validate_ir_file(resolved, MAX_IR_DURATION_SECONDS)
        if not valid:
            raise ValueError(f"IR file validation rejected '{resolved.name}': {err_msg}")

        pb = _get_pedalboard()
        if pb is None:
            raise RuntimeError("pedalboard library is not available")
        conv = pb.Convolution(os.fspath(resolved), sample_rate=self.sample_rate)
        wet_gain = self._measure_wet_gain(os.fspath(resolved))

        # Validate IR and buffer shapes during _build_runtime instead of on Tier-2
        test_buf = np.zeros((self.channels, self.frame_samples), dtype=np.float32)
        test_out = conv.process(test_buf, float(self.sample_rate), reset=False)
        if test_out is None or test_out.shape[1] != self.frame_samples:
            raise ValueError(
                f"Pedalboard convolution output shape mismatch: expected (*, {self.frame_samples}), "
                f"got {getattr(test_out, 'shape', None)}"
            )
        if hasattr(conv, "reset"):
            conv.reset()

        return IRRuntime(
            conv=conv,
            wet_gain=wet_gain,
            ir_file=self.ir_file,
            sample_rate=float(self.sample_rate),
            channels=self.channels,
            frame_samples=self.frame_samples,
        )

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, IRRuntime):
            rt.close()

    def _handle_active_reset(self, rt: Any) -> None:
        if isinstance(rt, IRRuntime):
            rt.reset()
        self._dry_buffer.fill(0.0)
        self._plugin_input.fill(0.0)
        self._blend_scratch.fill(0.0)
        self._conv_output.fill(0.0)
        self._output.fill(0.0)

    def _process_bypass(self, frame: np.ndarray) -> tuple[np.ndarray, None]:
        matrix, mono = self._matrix(frame)
        np.copyto(self._output, matrix)
        return self._result(mono, sanitize=False), None

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None
    ) -> tuple[np.ndarray, None]:
        matrix, mono = self._matrix(frame)
        if not isinstance(rt, IRRuntime) or rt.conv is None or self.mix <= 0.0:
            np.copyto(self._output, matrix)
            if self.gain_db != 0.0:
                np.multiply(self._output, self._linear_gain, out=self._output)
            return self._result(mono, sanitize=False), None

        np.copyto(self._dry_buffer, matrix)
        conv_out = rt.process(matrix, self._conv_output)

        if self.mix >= 1.0:
            np.multiply(conv_out, rt.wet_gain, out=self._output)
        else:
            wet_coeff = self.mix * rt.wet_gain
            np.multiply(conv_out, wet_coeff, out=self._blend_scratch)
            np.multiply(self._dry_buffer, 1.0 - self.mix, out=self._output)
            np.add(self._output, self._blend_scratch, out=self._output)

        if self.gain_db != 0.0:
            np.multiply(self._output, self._linear_gain, out=self._output)

        return self._result(mono, sanitize=True), None
