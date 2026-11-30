"""Voiceprint enrollment and profile storage."""

from __future__ import annotations

import json
import re
import shutil
import wave
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from utils.constants import CANONICAL_SAMPLE_RATE
from utils.paths import atomic_replace, ensure_dir, user_voiceprints_dir

_PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$")
_TARGET_SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class VoiceprintProfile:
    """Immutable metadata descriptor for a persisted speaker voiceprint."""

    name: str
    reference_wav_path: Path
    sample_rate: int
    duration_s: float
    created_at: str


def _design_lowpass_fir(cutoff_norm: float, num_taps: int = 63) -> np.ndarray:
    """Design a unity-DC-gain Blackman-windowed sinc low-pass FIR filter."""
    n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    h = np.sinc(2.0 * cutoff_norm * n)
    window = np.blackman(num_taps)
    taps = h * window
    taps_sum = float(np.sum(taps))
    if taps_sum > 0.0:
        taps /= taps_sum
    return taps.astype(np.float32)


def _resample_mono_float32(samples: np.ndarray, src_rate: int, dst_rate: int, target_len: int) -> np.ndarray:
    """Resample 1D float32 audio cleanly with anti-aliasing when downsampling."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive integers.")

    if src_rate == dst_rate:
        out = np.ascontiguousarray(samples, dtype=np.float32)
    elif src_rate > dst_rate and src_rate % dst_rate == 0:
        ratio = src_rate // dst_rate
        cutoff = 0.45 / float(ratio)
        taps = _design_lowpass_fir(cutoff_norm=cutoff, num_taps=63)
        filtered = np.convolve(samples, taps, mode="same").astype(np.float32, copy=False)
        out = np.ascontiguousarray(filtered[::ratio], dtype=np.float32)
    else:
        src = samples
        if src_rate > dst_rate:
            cutoff = 0.45 * (float(dst_rate) / float(src_rate))
            taps = _design_lowpass_fir(cutoff_norm=cutoff, num_taps=63)
            src = np.convolve(src, taps, mode="same").astype(np.float32, copy=False)
        if src.size <= 1:
            out = np.zeros(target_len, dtype=np.float32)
        else:
            src_positions = np.linspace(0.0, float(src.size - 1), num=target_len, dtype=np.float64)
            out = np.interp(src_positions, np.arange(src.size, dtype=np.float64), src).astype(np.float32)

    if out.size < target_len:
        padded = np.zeros(target_len, dtype=np.float32)
        padded[: out.size] = out
        return padded
    if out.size > target_len:
        return np.ascontiguousarray(out[:target_len], dtype=np.float32)
    return out


def prepare_reference_audio(
    samples: np.ndarray,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    target_duration_s: float = 3.0,
    target_rate: int = _TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convert recorded audio to mono float32 at ``target_rate`` and ``target_duration_s``."""
    if sample_rate <= 0 or target_rate <= 0:
        raise ValueError("sample_rate and target_rate must be positive integers.")
    if target_duration_s <= 0.0:
        raise ValueError("target_duration_s must be positive.")

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        mono = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim == 1:
        mono = arr.copy()
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}.")

    np.nan_to_num(mono, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    target_src_len = max(1, int(round(target_duration_s * sample_rate)))
    target_dst_len = max(1, int(round(target_duration_s * target_rate)))

    if mono.size == 0:
        return np.zeros(target_dst_len, dtype=np.float32)

    segment = mono[:target_src_len] if mono.size > target_src_len else mono
    return _resample_mono_float32(segment, sample_rate, target_rate, target_dst_len)


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write 1D float32 audio in [-1, 1] as 16-bit mono PCM WAV."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _read_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    """Read 16-bit PCM WAV as 1D float32 mono array and sample rate."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (expected 2).")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(data, dtype=np.float32), int(sample_rate)


class VoiceprintStore:
    """Side-effect-free reader and atomic writer for ``<app_data_dir>/voiceprints/``."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self._root_dir = Path(root_dir) if root_dir is not None else user_voiceprints_dir()

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    def _validate_name(self, name: str) -> str:
        cleaned = name.strip()
        if not cleaned or cleaned in (".", ".."):
            raise ValueError(f"Invalid voiceprint profile name: {name!r}")
        if "/" in cleaned or "\\" in cleaned or "\x00" in cleaned or ".." in cleaned:
            raise ValueError(f"Voiceprint profile name contains forbidden path characters: {name!r}")
        if not _PROFILE_NAME_RE.match(cleaned):
            raise ValueError(
                f"Voiceprint profile name {name!r} must start with an alphanumeric character "
                "and contain only letters, digits, spaces, '.', '_', or '-' (max 64 chars)."
            )
        return cleaned

    def _profile_dir(self, name: str) -> tuple[str, Path]:
        sanitized = self._validate_name(name)
        root_resolved = self._root_dir.resolve()
        candidate = (root_resolved / sanitized).resolve()
        if candidate.parent != root_resolved:
            raise ValueError(f"Path traversal rejected for voiceprint profile: {name!r}")
        return sanitized, self._root_dir / sanitized

    def _load_profile_from_dir(self, profile_dir: Path) -> VoiceprintProfile | None:
        meta_path = profile_dir / "meta.json"
        ref_wav_path = profile_dir / "reference_16k.wav"
        if not meta_path.is_file() or not ref_wav_path.is_file():
            return None
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta: dict[str, Any] = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

        return VoiceprintProfile(
            name=str(meta.get("name", profile_dir.name)),
            reference_wav_path=ref_wav_path,
            sample_rate=int(meta.get("sample_rate", _TARGET_SAMPLE_RATE)),
            duration_s=float(meta.get("duration_s", 0.0)),
            created_at=str(meta.get("created_at", "")),
        )

    def list_profiles(self) -> list[VoiceprintProfile]:
        """List all valid voiceprint profiles without creating any directories."""
        if not self._root_dir.is_dir():
            return []
        profiles: list[VoiceprintProfile] = []
        for entry in sorted(self._root_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir():
                continue
            profile = self._load_profile_from_dir(entry)
            if profile is not None:
                profiles.append(profile)
        return profiles

    def get_profile(self, name: str) -> VoiceprintProfile | None:
        """Retrieve a profile by name without side effects; returns None if absent."""
        _, profile_dir = self._profile_dir(name)
        if not profile_dir.is_dir():
            return None
        return self._load_profile_from_dir(profile_dir)

    def save_profile(
        self,
        name: str,
        reference_16k: np.ndarray,
        sample_rate: int = _TARGET_SAMPLE_RATE,
    ) -> VoiceprintProfile:
        """Atomically persist reference audio and metadata."""
        sanitized, profile_dir = self._profile_dir(name)
        ensure_dir(profile_dir)

        ref_arr = np.ascontiguousarray(reference_16k, dtype=np.float32).reshape(-1)
        duration_s = float(ref_arr.size) / float(sample_rate) if sample_rate > 0 else 0.0
        created_at = datetime.now(UTC).isoformat()

        ref_wav_path = profile_dir / "reference_16k.wav"
        tmp_wav = profile_dir / "reference_16k.wav.tmp"
        _write_wav_pcm16(tmp_wav, ref_arr, sample_rate)
        atomic_replace(tmp_wav, ref_wav_path)

        meta: dict[str, Any] = {
            "name": sanitized,
            "sample_rate": int(sample_rate),
            "duration_s": round(duration_s, 4),
            "created_at": created_at,
        }

        meta_path = profile_dir / "meta.json"
        tmp_meta = profile_dir / "meta.json.tmp"
        with tmp_meta.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        atomic_replace(tmp_meta, meta_path)

        return VoiceprintProfile(
            name=sanitized,
            reference_wav_path=ref_wav_path,
            sample_rate=int(sample_rate),
            duration_s=round(duration_s, 4),
            created_at=created_at,
        )

    def load_reference_audio(self, profile: VoiceprintProfile) -> np.ndarray:
        """Load the profile's 16 kHz float32 reference audio."""
        audio, _ = _read_wav_pcm16(profile.reference_wav_path)
        return audio

    def delete_profile(self, name: str) -> bool:
        """Delete a voiceprint profile directory if it exists."""
        _, profile_dir = self._profile_dir(name)
        if not profile_dir.is_dir():
            return False
        shutil.rmtree(profile_dir)
        return True


def enroll_voiceprint(
    store: VoiceprintStore,
    name: str,
    samples_48k: np.ndarray,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    target_duration_s: float = 3.0,
) -> VoiceprintProfile:
    """Single-pass enrollment saving ``reference_16k.wav`` and ``meta.json``."""
    reference_16k = prepare_reference_audio(
        samples_48k,
        sample_rate=sample_rate,
        target_duration_s=target_duration_s,
        target_rate=_TARGET_SAMPLE_RATE,
    )
    return store.save_profile(
        name=name,
        reference_16k=reference_16k,
        sample_rate=_TARGET_SAMPLE_RATE,
    )
