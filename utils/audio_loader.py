"""Off-real-time-thread audio file decoding for background playback."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import samplerate
import soundfile as sf


def load_audio_file(path: Path, target_rate: int, channels: int, converter: str = "sinc_fastest") -> tuple[np.ndarray, np.ndarray]:
    """Decode `path` fully into memory and resample it to the canonical rate.

    This performs blocking disk I/O and must only be called from a dedicated
    non-real-time worker thread, never from the Tier-1 hardware callback or
    the Tier-2 processing thread (see ARCHITECTURE.md §1.1 and §2.1).

    Returns:
        multi: shape (num_samples, channels), float32, resampled to
            `target_rate` and channel-matched to `channels`.
        mono:  shape (num_samples,), float32, the average of `multi` across
            channels, precomputed here so the real-time mixer never has to
            perform a channel-mixdown itself.
    """
    if not path.exists():
        raise FileNotFoundError(f"Background audio file not found: {path}")

    data, source_rate = sf.read(str(path), dtype="float32", always_2d=True)

    if source_rate != target_rate:
        ratio = target_rate / float(source_rate)
        data = samplerate.resample(data, ratio, converter)
        data = np.ascontiguousarray(data, dtype=np.float32)

    source_channels = data.shape[1]
    if source_channels == channels:
        multi = data
    elif source_channels == 1:
        multi = np.repeat(data, channels, axis=1)
    elif channels == 1:
        multi = data.mean(axis=1, keepdims=True)
    else:
        # Arbitrary channel-count mismatch: downmix to mono first, then
        # broadcast to the target channel count. Keeps behavior well-defined
        # without guessing at a channel mapping.
        mono_mix = data.mean(axis=1, keepdims=True)
        multi = np.repeat(mono_mix, channels, axis=1)

    multi = np.ascontiguousarray(multi, dtype=np.float32)
    mono = np.ascontiguousarray(multi.mean(axis=1), dtype=np.float32)
    return multi, mono


def probe_audio_duration(path: Path) -> float:
    """Read metadata header to retrieve duration in seconds without decoding audio."""
    if not path.exists():
        return 0.0
    try:
        info = sf.info(str(path))
        return float(info.duration)
    except Exception:
        return 0.0
