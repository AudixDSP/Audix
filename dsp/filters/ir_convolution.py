"""Impulse Response (IR) Convolution DSP filter node with pre-allocated buffers and zero-allocation execution."""

from __future__ import annotations

import os
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dsp.base_filter import PreallocatedFrameFilter
from dsp.filters._pedalboard import get_pedalboard
from utils.paths import bundled_ir_dir, bundled_root, ensure_dir, user_ir_dir

MAX_IR_DURATION_SECONDS: float = 10.0
_IR_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".aiff", ".aif", ".mp3"})


@dataclass(frozen=True, slots=True)
class IRLibraryEntry:
    """Metadata for an impulse response file in the user or bundled IR library."""

    name: str
    path: Path
    is_bundled: bool


def sanitize_ir_name(name: str) -> str:
    """Strip illegal characters and normalize name for IR filesystem storage."""
    clean = re.sub(r'[\\/*?:"<>|]', "", name)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean if clean else "Untitled IR"


def _ensure_user_ir_path(path: Path) -> Path:
    resolved = path.resolve()
    user_dir = user_ir_dir().resolve()
    try:
        resolved.relative_to(user_dir)
    except ValueError as exc:
        raise PermissionError(f"Only user IR files can be modified: {path}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"IR file not found: {path}")
    return resolved


def list_ir_library() -> list[IRLibraryEntry]:
    """List IR audio files from the user directory first, followed by bundled profiles."""
    entries: list[IRLibraryEntry] = []
    seen: set[Path] = set()
    for directory, is_bundled in ((user_ir_dir(), False), (bundled_ir_dir(), True)):
        if not directory.is_dir():
            continue
        found: list[Path] = []
        try:
            for item in directory.iterdir():
                if item.is_file() and item.suffix.lower() in _IR_AUDIO_EXTENSIONS:
                    found.append(item.resolve())
        except (OSError, PermissionError):
            continue
        found.sort(key=lambda p: (p.stem.lower(), p.name.lower()))
        for item in found:
            if item not in seen:
                seen.add(item)
                entries.append(IRLibraryEntry(name=item.stem, path=item, is_bundled=is_bundled))
    return entries


def rename_user_ir(path: Path, new_name: str) -> Path:
    """Rename a user IR file while preserving its extension and rejecting collisions."""
    resolved = _ensure_user_ir_path(path)
    raw = new_name.strip()
    if raw.lower().endswith(resolved.suffix.lower()):
        raw = raw[: -len(resolved.suffix)]
    clean = sanitize_ir_name(raw)
    dest = resolved.with_name(f"{clean}{resolved.suffix}")
    if dest == resolved:
        return resolved
    if dest.exists():
        raise FileExistsError(f"An IR file named '{dest.name}' already exists.")
    resolved.rename(dest)
    return dest


def delete_user_ir(path: Path) -> None:
    """Delete a user-imported IR file from the user IR directory."""
    resolved = _ensure_user_ir_path(path)
    resolved.unlink()

_WET_GAIN_CACHE: dict[tuple[str, float, int, int], float] = {}
_WET_GAIN_LOCK = threading.Lock()


def _inspect_ir_file(
    path_or_name: str | Path | None,
    max_duration_sec: float = MAX_IR_DURATION_SECONDS,
) -> tuple[bool, str | None, int, int]:
    """Validate an IR WAV file off the audio thread and return (valid, err_msg, frames, samplerate)."""
    if not path_or_name:
        return False, "No IR file specified", 0, 0
    p = Path(path_or_name)
    if not p.is_file():
        return False, f"IR file not found: {path_or_name}", 0, 0

    try:
        from pedalboard.io import AudioFile

        with AudioFile(os.fspath(p)) as f:
            frames = int(f.frames)
            samplerate = int(f.samplerate)
            duration = f.duration
            data = f.read(frames)
    except Exception as exc:
        return False, f"Cannot read audio metadata from {p.name}: {exc}", 0, 0

    if frames <= 0:
        return False, f"IR file has zero audio frames: {p.name}", 0, 0
    if samplerate <= 0:
        return False, f"IR file has invalid samplerate ({samplerate}): {p.name}", 0, 0

    if duration > max_duration_sec:
        return False, (f"IR duration ({duration:.2f}s) exceeds maximum allowed ({max_duration_sec:.1f}s): {p.name}"), 0, 0

    if not np.all(np.isfinite(data)):
        return False, f"IR file contains NaN or Inf values: {p.name}", 0, 0

    energy = float(np.sqrt(np.sum(data.astype(np.float64) ** 2)))
    if energy < 1e-8:
        return False, f"IR file has zero or near-zero energy: {p.name}", 0, 0

    return True, None, frames, samplerate


def validate_ir_file(
    path_or_name: str | Path | None,
    max_duration_sec: float = MAX_IR_DURATION_SECONDS,
) -> tuple[bool, str | None]:
    """Validate an IR WAV file off the audio thread.

    Rejects files that:
    - Do not exist or cannot be resolved
    - Are unreadable by audio loader
    - Have zero frames or non-positive sample rate
    - Exceed max_duration_sec (default: 10.0 s)
    - Contain non-finite values (NaN / Inf)
    - Have effectively zero acoustic energy (L2 norm < 1e-8)
    """
    valid, err_msg, _, _ = _inspect_ir_file(path_or_name, max_duration_sec=max_duration_sec)
    return valid, err_msg


def import_ir(source_path: str | Path, overwrite: bool = False) -> Path:
    """Validate and import an IR audio file into the user IR profiles directory."""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source IR file not found: {src}")

    valid, err = validate_ir_file(src)
    if not valid:
        raise ValueError(err or f"Invalid IR file: {src.name}")

    dest_dir = ensure_dir(user_ir_dir()).resolve()
    resolved_src = src.resolve()

    try:
        resolved_src.relative_to(dest_dir)
        return resolved_src
    except ValueError:
        pass

    dest_path = dest_dir / src.name
    if dest_path.exists():
        if not overwrite:
            raise FileExistsError(f"IR file already exists in user IR directory: {dest_path.name}")
        dest_path.unlink()

    shutil.copy2(resolved_src, dest_path)
    return dest_path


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

    user_dir = user_ir_dir()
    bundled_dir = bundled_ir_dir()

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


class IRRuntime:
    """Runtime representation of prepared IR convolution."""

    def __init__(
        self,
        conv: Any = None,
        wet_gain: float = 1.0,
        sample_rate: float = 48000.0,
        channels: int = 2,
        frame_samples: int = 480,
    ) -> None:
        self.conv = conv
        self.wet_gain = wet_gain
        self.sample_rate = sample_rate
        self.channels = channels
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._conv_output = np.empty((frame_samples, channels), dtype=np.float32)

    def reset(self) -> None:
        if self.conv is not None:
            try:  # noqa: SIM105
                self.conv.reset()
            except (RuntimeError, ValueError, OSError):
                pass

    def close(self) -> None:
        self.conv = None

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

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict[str, Any] | None = None,
        filter_key: str = "ir_convolution",
    ) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self.filter_key = filter_key

        settings = settings or {}
        raw_ir = settings.get("ir_file")
        self.ir_file: str = str(raw_ir) if raw_ir is not None else ""
        self.mix: float = float(np.clip(float(settings.get("mix", 0.25)), 0.0, 1.0))
        self.gain_db: float = float(np.clip(float(settings.get("gain_db", 0.0)), -12.0, 12.0))
        self._linear_gain: float = float(10.0 ** (self.gain_db / 20.0))
        self.enabled: bool = bool(settings.get("enabled", False))

        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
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
            was_zero = self.mix <= 0.0
            now_positive = new_mix > 0.0
            if was_zero and now_positive:
                self.reset()
            self.mix = new_mix

        if "gain_db" in params:
            self.gain_db = float(np.clip(float(params["gain_db"]), -12.0, 12.0))
            self._linear_gain = float(10.0 ** (self.gain_db / 20.0))

        if needs_prep:
            self.reset()
            self._invalidate_prepared_state()

    def _measure_wet_gain(
        self,
        path: str,
        conv: Any = None,
        frames: int | None = None,
        samplerate: int | None = None,
    ) -> float:
        try:
            cache_mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0
        except OSError:
            cache_mtime = 0.0
        cache_key = (os.fspath(path), cache_mtime, self.sample_rate, self.channels)
        with _WET_GAIN_LOCK:
            if cache_key in _WET_GAIN_CACHE:
                return _WET_GAIN_CACHE[cache_key]

        if conv is None:
            pb = get_pedalboard()
            if pb is None:
                raise RuntimeError("pedalboard library is not available")
            probe = pb.Convolution(path, sample_rate=self.sample_rate)
        else:
            probe = conv

        if frames is None or samplerate is None:
            from pedalboard.io import AudioFile

            with AudioFile(path) as f:
                frames = int(f.frames)
                samplerate = int(f.samplerate)

        ir_len = int(np.ceil(frames * self.sample_rate / samplerate))
        n = (ir_len // self.frame_samples + 2) * self.frame_samples
        imp = np.zeros((self.channels, n), dtype=np.float32)
        imp[:, 0] = 1.0
        out = probe.process(np.ascontiguousarray(imp), self.sample_rate, reset=False)
        probe.reset()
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
                sample_rate=float(self.sample_rate),
                channels=self.channels,
                frame_samples=self.frame_samples,
            )

        resolved = resolve_ir_path(self.ir_file)
        if resolved is None or not resolved.is_file():
            raise FileNotFoundError(f"IR file not found or invalid: {self.ir_file}")

        valid, err_msg, ir_frames, ir_samplerate = _inspect_ir_file(resolved, MAX_IR_DURATION_SECONDS)
        if not valid:
            raise ValueError(f"IR file validation rejected '{resolved.name}': {err_msg}")

        pb = get_pedalboard()
        if pb is None:
            raise RuntimeError("pedalboard library is not available")
        resolved_str = os.fspath(resolved)
        conv = pb.Convolution(resolved_str, sample_rate=self.sample_rate)
        wet_gain = self._measure_wet_gain(resolved_str, conv=conv, frames=ir_frames, samplerate=ir_samplerate)

        # Validate IR and buffer shapes during _build_runtime instead of on Tier-2
        test_buf = np.zeros((self.channels, self.frame_samples), dtype=np.float32)
        test_out = conv.process(test_buf, float(self.sample_rate), reset=False)
        if test_out is None or test_out.shape != (self.channels, self.frame_samples):
            raise ValueError(
                f"Pedalboard convolution output shape mismatch: expected {(self.channels, self.frame_samples)}, got {getattr(test_out, 'shape', None)}"
            )
        conv.reset()

        return IRRuntime(
            conv=conv,
            wet_gain=wet_gain,
            sample_rate=float(self.sample_rate),
            channels=self.channels,
            frame_samples=self.frame_samples,
        )

    def _handle_active_reset(self, rt: Any) -> None:
        if isinstance(rt, IRRuntime):
            rt.reset()
        self._dry_buffer.fill(0.0)
        self._blend_scratch.fill(0.0)
        self._conv_output.fill(0.0)
        self._output.fill(0.0)

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, None]:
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
