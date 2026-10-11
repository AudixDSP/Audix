"""Impulse Response (IR) Convolution DSP filter node with pre-allocated buffers and zero-allocation execution."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import numpy as np
import pedalboard

from dsp.base_filter import PreallocatedFrameFilter
from utils.config import bundled_root
from utils.logger import get_logger


def get_bundled_ir_profiles_dir() -> Path:
    """Return the bundled read-only assets directory containing default IR WAV files."""
    return bundled_root() / "assets" / "ir_profiles"


def get_ir_profiles_dir() -> Path:
    """Return the primary directory containing IR profiles (assets/ir_profiles)."""
    p = get_bundled_ir_profiles_dir()
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_user_ir_profiles_dir() -> Path:
    """Return the user-writable application IR profiles directory in app data."""
    from utils.config import user_config_path
    cfg_path = user_config_path("Audix")
    p = cfg_path.parent / "ir_profiles"
    p.mkdir(parents=True, exist_ok=True)
    return p


def sanitize_ir_name(name: str) -> str:
    """Strip illegal characters and normalize name for filesystem storage."""
    import re
    clean = re.sub(r'[\\/*?:"<>|]', "", name)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean if clean else "Untitled IR"


def list_available_ir_profiles() -> list[str]:
    """Return unique sorted filenames for available .wav impulse responses across IR directories."""
    profiles: set[str] = set()
    for d in (get_ir_profiles_dir(), get_user_ir_profiles_dir()):
        if d.is_dir():
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() == ".wav":
                    profiles.add(f.name)
    return sorted(list(profiles), key=lambda s: s.lower())


def resolve_ir_path(path_or_name: str | Path | None) -> Path | None:
    """Resolve an IR file path from absolute path, relative path, filename, or stem name."""
    if not path_or_name:
        return None
    candidate = Path(path_or_name)
    if candidate.is_file():
        return candidate.resolve()

    # Relative to bundled_root()
    bundled = bundled_root() / candidate
    if bundled.is_file():
        return bundled.resolve()

    # Check assets/ir_profiles/
    in_profiles = get_ir_profiles_dir() / candidate
    if in_profiles.is_file():
        return in_profiles.resolve()

    # Check filename inside assets/ir_profiles/
    by_filename = get_ir_profiles_dir() / candidate.name
    if by_filename.is_file():
        return by_filename.resolve()

    # Check user app data ir_profiles/
    user_dir = get_user_ir_profiles_dir()
    in_user = user_dir / candidate
    if in_user.is_file():
        return in_user.resolve()

    by_user_filename = user_dir / candidate.name
    if by_user_filename.is_file():
        return by_user_filename.resolve()

    # Match by stem without .wav extension across both directories
    target_stem = candidate.stem.lower()
    for d in (get_ir_profiles_dir(), user_dir):
        if d.is_dir():
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() == ".wav" and f.stem.lower() == target_stem:
                    return f.resolve()

    return None


class IRConvolutionFilter(PreallocatedFrameFilter):
    """Zero-allocation Impulse Response Convolution filter based on pedalboard.Convolution.

    Complies strictly with the Tier-2 zero-allocation invariant (§1.1, §7.4):
    - All temporary and processing buffers are pre-allocated at construction.
    - Parameter mutations and IR asset reloads occur via lock-free configure()
      invocations outside real-time processing contention.
    - When bypassed, disabled, or mix is 0%, performs bit-exact identity pass-through.
    """

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict | None = None,
    ) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._logger = get_logger(__name__)

        cfg = settings or {}
        self.enabled = bool(cfg.get("enabled", False))
        mix_val = cfg.get("mix", 0.25)
        if isinstance(mix_val, (int, float)) and mix_val > 1.0:
            mix_val = mix_val / 100.0
        self.mix = float(np.clip(mix_val, 0.0, 1.0))
        self.ir_file = str(cfg.get("ir_file", "") or "")

        # Pre-allocated arrays for zero-allocation Tier-2 execution (§1.1, §7.4)
        # self._output is shape (frame_samples, channels) allocated in super().__init__
        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)
        self._conv_output = np.empty((frame_samples, channels), dtype=np.float32)

        self._conv: pedalboard.Convolution | None = None
        self._loaded_file: str | None = None

        if self.ir_file:
            self._load_ir(self.ir_file)

    @property
    def loaded_file(self) -> str | None:
        """Return path of the currently loaded impulse response file."""
        return self._loaded_file

    def _load_ir(self, ir_path_or_name: str) -> bool:
        """Load the specified IR file into a pedalboard.Convolution instance."""
        if not ir_path_or_name:
            self._conv = None
            self._loaded_file = None
            return False

        resolved = resolve_ir_path(ir_path_or_name)
        if resolved is None or not resolved.is_file():
            self._logger.warning("IR file not found or invalid: %s", ir_path_or_name)
            self._conv = None
            self._loaded_file = None
            return False

        try:
            # We initialize pedalboard.Convolution with mix=1.0 (100% wet) so that
            # we can perform custom bit-exact pre-allocated Dry/Wet blending in Tier-2.
            conv = pedalboard.Convolution(os.fspath(resolved), sample_rate=self.sample_rate)
            self._conv = conv
            self._loaded_file = os.fspath(resolved)
            self._logger.info("Loaded IR convolution profile: %s", resolved)
            return True
        except Exception as exc:
            self._logger.warning("Failed to load IR profile '%s': %s", resolved, exc)
            self._conv = None
            self._loaded_file = None
            return False

    def process(
        self, frame: np.ndarray, far_end_ref: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        """Process a 10 ms canonical frame through the impulse response convolution."""
        matrix, mono = self._matrix(frame)

        # Bit-exact identity pass-through when disabled or no IR loaded (§7.4)
        if not self.enabled or self._conv is None:
            np.copyto(self._output, matrix)
            return self._result(mono, sanitize=False), 0.0

        # Save dry input buffer for dry/wet blending
        np.copyto(self._dry_buffer, matrix)

        # 0% Mix (100% dry) optimization: bit-exact pass-through without convolution compute
        if self.mix <= 0.0:
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        # Transpose input to pedalboard's expected (channels, samples) contiguous layout
        np.copyto(self._plugin_input, matrix.T)

        try:
            # Continuous streaming: reset=False maintains convolution history across frames
            proc = self._conv.process(
                self._plugin_input,
                self.sample_rate,
                reset=False,
            )
        except Exception as exc:
            self._logger.debug("Convolution process exception: %s", exc)
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        if proc is None or proc.shape[1] != self.frame_samples:
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        if proc.shape == self._plugin_input.shape:
            np.copyto(self._conv_output, proc.T)
        elif self.channels == 1 and proc.ndim == 2:
            # Downmix / channel mismatch adapter (e.g. stereo IR on mono pipeline)
            np.copyto(self._conv_output[:, 0], proc[0, :])
        else:
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        # Apply Mix parameter (Dry/Wet) with preallocated zero-allocation arithmetic
        if self.mix >= 1.0:
            np.copyto(self._output, self._conv_output)
        else:
            # _blend_scratch = wet * mix
            np.multiply(self._conv_output, self.mix, out=self._blend_scratch)
            # _output = dry * (1 - mix)
            np.multiply(self._dry_buffer, 1.0 - self.mix, out=self._output)
            # _output = _output + _blend_scratch
            np.add(self._output, self._blend_scratch, out=self._output)

        return self._result(mono, sanitize=True), 0.0

    def reset(self) -> None:
        """Idempotently clear internal convolution delay lines and buffers (§7.3)."""
        if self._conv is not None and hasattr(self._conv, "reset"):
            try:
                self._conv.reset()
            except Exception:
                pass
        self._dry_buffer.fill(0.0)
        self._plugin_input.fill(0.0)
        self._blend_scratch.fill(0.0)
        self._conv_output.fill(0.0)
        self._output.fill(0.0)

    def release(self) -> None:
        """Release allocated resources during pipeline teardown (§7.3)."""
        self.reset()
        self._conv = None
        self._loaded_file = None

    def configure(self, path: str, value: Any) -> None:
        """Apply a non-real-time parameter mutation in O(1) lock-free time (§7.3)."""
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "ir_convolution" in value["dsp"]:
                ir_cfg = value["dsp"]["ir_convolution"]
                if isinstance(ir_cfg, dict):
                    self._apply_config_dict(ir_cfg)
        elif path == "dsp.ir_convolution":
            if isinstance(value, dict):
                self._apply_config_dict(value)
        elif path == "dsp.ir_convolution.enabled":
            new_enabled = bool(value)
            if new_enabled and self._conv is None and self.ir_file:
                self._load_ir(self.ir_file)
            if new_enabled != self.enabled:
                self.reset()
            self.enabled = new_enabled
        elif path == "dsp.ir_convolution.mix":
            mix_val = float(value)
            if mix_val > 1.0:
                mix_val = mix_val / 100.0
            self.mix = float(np.clip(mix_val, 0.0, 1.0))
        elif path == "dsp.ir_convolution.ir_file":
            new_file = str(value or "")
            if new_file != self.ir_file or self._conv is None:
                self.ir_file = new_file
                self._load_ir(new_file)
                self.reset()

    def _apply_config_dict(self, cfg: dict) -> None:
        if "mix" in cfg:
            mix_val = float(cfg["mix"])
            if mix_val > 1.0:
                mix_val = mix_val / 100.0
            self.mix = float(np.clip(mix_val, 0.0, 1.0))
        new_file = str(cfg.get("ir_file", self.ir_file) or "")
        new_enabled = bool(cfg.get("enabled", self.enabled))
        file_changed = (new_file != self.ir_file)
        self.ir_file = new_file
        if file_changed or self._conv is None:
            self._load_ir(new_file)
        if new_enabled != self.enabled or file_changed:
            self.reset()
        self.enabled = new_enabled

    def warm_up(self) -> None:
        """Warm up execution kernels outside the audio thread (§7.4)."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        np.copyto(self._output, dummy)
        np.copyto(self._dry_buffer, dummy)
        np.copyto(self._conv_output, dummy)
        np.copyto(self._plugin_input, dummy.T)
        np.copyto(self._blend_scratch, dummy)
        if self._conv is not None:
            try:
                self._conv.process(self._plugin_input, self.sample_rate, reset=False)
                self._conv.reset()
            except Exception:
                pass
