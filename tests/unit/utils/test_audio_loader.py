"""Unit tests for pedalboard-backed audio_loader module."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from pedalboard.io import AudioFile

from utils.audio_loader import AudioStreamReader, load_audio_file, probe_audio_duration


@pytest.fixture
def sample_wav(tmp_path: Path) -> Path:
    """Create a temporary 1-second stereo 48000Hz WAV file."""
    wav_path = tmp_path / "test_stereo.wav"
    sr = 48000
    n = sr  # 1 second
    t = np.arange(n, dtype=np.float32) / sr
    ch1 = 0.5 * np.sin(2 * np.pi * 440 * t)
    ch2 = 0.25 * np.sin(2 * np.pi * 880 * t)
    stereo = np.vstack([ch1, ch2]).astype(np.float32)  # shape (2, n)
    with AudioFile(str(wav_path), "w", samplerate=sr, num_channels=2) as f:
        f.write(stereo)
    return wav_path


@pytest.fixture
def sample_mono_44k(tmp_path: Path) -> Path:
    """Create a temporary 0.5-second mono 44100Hz WAV file."""
    wav_path = tmp_path / "test_mono_44k.wav"
    sr = 44100
    n = int(sr * 0.5)
    t = np.arange(n, dtype=np.float32) / sr
    mono = (0.4 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32).reshape(1, n)
    with AudioFile(str(wav_path), "w", samplerate=sr, num_channels=1) as f:
        f.write(mono)
    return wav_path


def test_probe_audio_duration(sample_wav: Path, tmp_path: Path) -> None:
    dur = probe_audio_duration(sample_wav)
    assert abs(dur - 1.0) < 0.05

    missing = tmp_path / "missing.wav"
    assert probe_audio_duration(missing) == 0.0


def test_load_audio_file_stereo_to_stereo(sample_wav: Path) -> None:
    data = load_audio_file(sample_wav, target_rate=48000, channels=2)
    assert data.shape == (48000, 2)
    assert data.dtype == np.float32
    assert abs(float(np.max(data[:, 0])) - 0.5) < 0.05


def test_load_audio_file_stereo_to_mono(sample_wav: Path) -> None:
    data = load_audio_file(sample_wav, target_rate=48000, channels=1)
    assert data.shape == (48000, 1)
    assert data.dtype == np.float32


def test_load_audio_file_resampling(sample_mono_44k: Path) -> None:
    data = load_audio_file(sample_mono_44k, target_rate=48000, channels=2)
    expected_samples = int(48000 * 0.5)
    assert abs(data.shape[0] - expected_samples) <= 2
    assert data.shape[1] == 2
    assert data.dtype == np.float32


def test_load_audio_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_audio_file(tmp_path / "nonexistent.wav", 48000, 2)


def test_audio_stream_reader_read_and_seek(sample_wav: Path) -> None:
    reader = AudioStreamReader(sample_wav, target_rate=48000, channels=2, chunk_size=1024)
    try:
        assert abs(reader.duration_seconds - 1.0) < 0.05
        assert abs(reader.num_samples - 48000) < 200

        # Wait briefly for worker thread to buffer some frames
        time.sleep(0.1)

        buf = np.zeros((512, 2), dtype=np.float32)
        n = reader.read_into(buf, 512)
        assert n == 512
        assert reader.position_samples == 512

        # Seek to near end
        reader.seek(47000)
        time.sleep(0.1)
        assert reader.position_samples == 47000

        # Read remainder
        read_total = 0
        while not reader.is_finished() and read_total < 5000:
            got = reader.read_into(buf, 512)
            if got == 0:
                time.sleep(0.02)
                continue
            read_total += got

        assert reader.is_finished() or read_total > 0
    finally:
        reader.close()
