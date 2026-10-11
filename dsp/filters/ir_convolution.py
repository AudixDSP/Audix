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

MAX_IR_DURATION_SECONDS: float = 10.0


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
    """Impulse Response Convolution DSP filter node based on pedalboard.Convolution.

    Allocation & Concurrency characteristics:
    - Internal state, scratch, and blending buffers are pre-allocated at construction.
    - Note on allocation: pedalboard.Convolution.process() delegates to JUCE and
      allocates a new NumPy array per block. Audix pipeline buffers themselves are
      reused without reallocation on Tier-2 (§1.1, §7.4).
    - Wet path gain calibration: pedalboard normalises loaded IRs to ~0.125 (-18.06 dB)
      gain. On load, Audix probes the impulse response to measure its true L2 gain and
      calibrates the wet path to unit energy gain, ensuring the mix control acts as a
      true linear dry/wet blend without uncompensated attenuation.
    - Peak levels: Calibrating wet gain to unit energy may increase peak amplitudes
      relative to dry signal; peak suppression is handled downstream by SoftLimiter.
    - Parameter updates are published lock-free outside real-time execution.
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
        self._wet_gain: float = 1.0

        if self.ir_file:
            self._load_ir(self.ir_file)

    @property
    def loaded_file(self) -> str | None:
        """Return path of the currently loaded impulse response file."""
        return self._loaded_file

    def _measure_wet_gain(self, path: str) -> float:
        """Measure the wet-path gain by probing impulse response energy through pedalboard."""
        import soundfile as sf
        probe = pedalboard.Convolution(path, sample_rate=self.sample_rate)
        info = sf.info(path)
        ir_len = int(np.ceil(info.frames * self.sample_rate / info.samplerate))
        n = (ir_len // self.frame_samples + 2) * self.frame_samples
        imp = np.zeros((1, n), dtype=np.float32)
        imp[0, 0] = 1.0
        out = np.concatenate([
            probe.process(
                np.ascontiguousarray(imp[:, i : i + self.frame_samples]),
                self.sample_rate,
                reset=False,
            )
            for i in range(0, n, self.frame_samples)
        ], axis=1)
        return 1.0 / max(float(np.sqrt(np.sum(out.astype(np.float64) ** 2))), 1e-8)

    def _load_ir(self, ir_path_or_name: str) -> bool:
        """Load the specified IR file into a pedalboard.Convolution instance."""
        if not ir_path_or_name:
            self._conv = None
            self._loaded_file = None
            self._wet_gain = 1.0
            return False

        resolved = resolve_ir_path(ir_path_or_name)
        if resolved is None or not resolved.is_file():
            self._logger.warning("IR file not found or invalid: %s", ir_path_or_name)
            self._conv = None
            self._loaded_file = None
            self._wet_gain = 1.0
            return False

        valid, err_msg = validate_ir_file(resolved, MAX_IR_DURATION_SECONDS)
        if not valid:
            self._logger.warning("IR file validation rejected '%s': %s", resolved, err_msg)
            self._conv = None
            self._loaded_file = None
            self._wet_gain = 1.0
            return False

        try:
            conv = pedalboard.Convolution(os.fspath(resolved), sample_rate=self.sample_rate)
            wet_gain = self._measure_wet_gain(os.fspath(resolved))
            self._conv = conv
            self._loaded_file = os.fspath(resolved)
            self._wet_gain = wet_gain
            self._logger.info(
                "Loaded IR convolution profile: %s (calibrated wet gain: %.4f)",
                resolved,
                wet_gain,
            )
            return True
        except Exception as exc:
            self._logger.warning("Failed to load IR profile '%s': %s", resolved, exc)
            self._conv = None
            self._loaded_file = None
            self._wet_gain = 1.0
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

        # Apply Mix parameter (Dry/Wet) with calibrated wet gain compensation
        if self.mix >= 1.0:
            np.multiply(self._conv_output, self._wet_gain, out=self._output)
        else:
            # Fold wet gain into mix coefficient: wet * (mix * wet_gain)
            wet_coeff = self.mix * self._wet_gain
            np.multiply(self._conv_output, wet_coeff, out=self._blend_scratch)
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
