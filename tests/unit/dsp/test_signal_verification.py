"""Signal-level numerical verification tests for DSP filters and pipeline.

Tests verify actual mathematical audio transformations, frequency filtering,
gain limiting, noise gating, spectral transfer functions, and property invariants.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings as hyp_settings, strategies as st
from hypothesis.extra.numpy import arrays

from dsp.filters.compressor import Compressor
from dsp.filters.highpass import HighPassFilter
from dsp.filters.limiter import SoftLimiter
from dsp.filters.noise_gate import SmartNoiseGate
from dsp.pipeline import DSPPipeline


def _generate_sine(
    freq_hz: float, duration_frames: int = 15, sample_rate: int = 48000, amp: float = 0.5
) -> list[np.ndarray]:
    """Generate consecutive 480-sample frames of a continuous sine wave."""
    total_samples = duration_frames * 480
    t = np.arange(total_samples, dtype=np.float32) / sample_rate
    full_signal = amp * np.sin(2.0 * np.pi * freq_hz * t, dtype=np.float32)
    frames = []
    for i in range(duration_frames):
        start = i * 480
        end = start + 480
        frames.append(full_signal[start:end].reshape(480, 1))
    return frames


def _rms(signal: np.ndarray) -> float:
    """Calculate root-mean-square of audio signal."""
    return float(np.sqrt(np.mean(signal**2)))


class TestHighPassSignalResponse:
    """Verify HighPassFilter actually attenuates low frequencies and passes high frequencies."""

    def test_highpass_attenuates_low_and_passes_high(self) -> None:
        cutoff = 200.0
        settings = {"enabled": True, "cutoff_hz": cutoff, "q": 0.707}
        hpf = HighPassFilter(480, 1, 48000, settings)
        hpf.wait_until_ready()

        # 1. Low frequency (50 Hz, 2 octaves below cutoff)
        low_frames = _generate_sine(freq_hz=50.0, duration_frames=20, amp=0.5)
        for frame in low_frames[:-1]:
            hpf.process(frame)
        out_low, _ = hpf.process(low_frames[-1])
        rms_in_low = _rms(low_frames[-1])
        rms_out_low = _rms(out_low)

        # 2nd-order Butterworth at 2 octaves below cutoff should attenuate by > 12 dB
        attenuation_db_low = 20.0 * np.log10(max(rms_out_low, 1e-6) / rms_in_low)
        assert attenuation_db_low < -12.0, (
            f"Expected >12 dB attenuation at 50 Hz, got {attenuation_db_low:.1f} dB"
        )

        # 2. Reset and test high frequency (2000 Hz, well above cutoff)
        hpf.reset()
        high_frames = _generate_sine(freq_hz=2000.0, duration_frames=20, amp=0.5)
        for frame in high_frames[:-1]:
            hpf.process(frame)
        out_high, _ = hpf.process(high_frames[-1])
        rms_in_high = _rms(high_frames[-1])
        rms_out_high = _rms(out_high)

        attenuation_db_high = 20.0 * np.log10(max(rms_out_high, 1e-6) / rms_in_high)
        # Should have virtually zero attenuation (< 1 dB)
        assert abs(attenuation_db_high) < 1.0, (
            f"Expected <1 dB change at 2000 Hz, got {attenuation_db_high:.1f} dB"
        )


class TestLimiterCeiling:
    """Verify SoftLimiter strictly caps peak amplitude at threshold."""

    def test_peaks_never_exceed_ceiling(self) -> None:
        threshold = 0.7  # ~ -3.1 dB
        settings = {"enabled": True, "threshold": threshold, "release_ms": 50.0}
        limiter = SoftLimiter(480, 1, 48000, settings)
        limiter.wait_until_ready()

        # Overdriven sine wave with peak amplitude = 2.5
        frames = _generate_sine(freq_hz=440.0, duration_frames=25, amp=2.5)
        max_seen = 0.0
        for frame in frames:
            out, _ = limiter.process(frame)
            max_seen = max(max_seen, float(np.max(np.abs(out))))

        # Peak must never exceed threshold + small numerical tolerance
        assert max_seen <= threshold + 1e-3, (
            f"Limiter allowed peak {max_seen} exceeding threshold {threshold}"
        )


class TestNoiseGateSignalResponse:
    """Verify SmartNoiseGate mutes low signals and preserves loud signals."""

    def test_gate_suppresses_below_threshold(self) -> None:
        settings = {
            "enabled": True,
            "threshold_db": -30.0,
            "floor_db": -60.0,
            "attack_ms": 5.0,
            "hold_ms": 10.0,
            "release_ms": 20.0,
        }
        gate = SmartNoiseGate(480, 1, 48000, settings)
        gate.wait_until_ready()

        # Quiet signal at -50 dB (amplitude ~ 0.00316)
        quiet_frames = _generate_sine(freq_hz=440.0, duration_frames=25, amp=0.00316)
        for frame in quiet_frames[:-1]:
            gate.process(frame)
        out_quiet, _ = gate.process(quiet_frames[-1])

        # Signal must be attenuated down near floor_db (-60 dB)
        assert np.max(np.abs(out_quiet)) < 0.002, "Gate failed to suppress signal below threshold"

    def test_gate_passes_above_threshold(self) -> None:
        settings = {
            "enabled": True,
            "threshold_db": -30.0,
            "floor_db": -60.0,
            "attack_ms": 5.0,
            "hold_ms": 10.0,
            "release_ms": 20.0,
        }
        gate = SmartNoiseGate(480, 1, 48000, settings)
        gate.wait_until_ready()

        # Loud signal at -10 dB (amplitude ~ 0.316)
        loud_frames = _generate_sine(freq_hz=440.0, duration_frames=25, amp=0.316)
        for frame in loud_frames[:-1]:
            gate.process(frame)
        out_loud, _ = gate.process(loud_frames[-1])

        # Should pass with high fidelity
        rms_in = _rms(loud_frames[-1])
        rms_out = _rms(out_loud)
        ratio = rms_out / max(rms_in, 1e-6)
        assert ratio > 0.9, f"Gate attenuated loud signal above threshold: ratio={ratio:.2f}"


class TestSignalRobustnessAndPassthrough:
    """Verify bit-exact passthrough when bypassed and handling of clean silence."""

    def test_bit_exact_pipeline_passthrough_when_all_disabled(self) -> None:
        settings_hpf = {"enabled": False, "cutoff_hz": 100.0, "q": 0.707}
        hpf = HighPassFilter(480, 1, 48000, settings_hpf)
        pipeline = DSPPipeline([hpf], enabled=True)

        rng = np.random.default_rng(42)
        test_frame = rng.uniform(-0.8, 0.8, size=480).astype(np.float32)
        original = test_frame.copy()

        out, _ = pipeline.process(test_frame)
        np.testing.assert_array_equal(out, original)

    def test_zero_silence_input_produces_zero_silence(self) -> None:
        settings_hpf = {"enabled": True, "cutoff_hz": 120.0, "q": 0.707}
        hpf = HighPassFilter(480, 1, 48000, settings_hpf)
        hpf.wait_until_ready()

        silence = np.zeros((480, 1), dtype=np.float32)
        out, _ = hpf.process(silence)
        np.testing.assert_array_equal(out, 0.0)


class TestSpectralTransferFunction:
    """Numerical Fourier transform (FFT) verification of filter frequency response."""

    def test_highpass_cutoff_and_rolloff_slope(self) -> None:
        """Verify 2nd-order Butterworth biquad achieves ~ -3 dB at cutoff and ~12 dB/oct rolloff."""
        cutoff_hz = 500.0
        sample_rate = 48000
        hpf = HighPassFilter(
            480, 1, sample_rate, {"enabled": True, "cutoff_hz": cutoff_hz, "q": 0.7071}
        )
        hpf.wait_until_ready()

        # Capture impulse response over 4 frames
        impulse = np.zeros(480, dtype=np.float32)
        impulse[0] = 1.0
        outputs = []
        first, _ = hpf.process(impulse)
        outputs.append(first.copy())
        zeros = np.zeros(480, dtype=np.float32)
        for _ in range(3):
            f_out, _ = hpf.process(zeros)
            outputs.append(f_out.copy())
        ir = np.concatenate(outputs)

        h = np.fft.rfft(ir)
        freqs = np.fft.rfftfreq(len(ir), 1.0 / sample_rate)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))

        # 1. At cutoff frequency (500 Hz): theoretical -3.01 dB
        idx_cutoff = np.argmin(np.abs(freqs - cutoff_hz))
        cutoff_gain = mag_db[idx_cutoff]
        assert -3.8 <= cutoff_gain <= -2.4, (
            f"Expected ~ -3 dB at {freqs[idx_cutoff]:.1f} Hz, got {cutoff_gain:.2f} dB"
        )

        # 2. Stopband attenuation at 125 Hz (2 octaves below): ~ -24 dB
        idx_stop = np.argmin(np.abs(freqs - 125.0))
        stop_gain = mag_db[idx_stop]
        assert stop_gain < -20.0, f"Expected < -20 dB at 125 Hz, got {stop_gain:.2f} dB"


class TestPropertyInvariants:
    """Hypothesis property-based tests verifying safety across arbitrary inputs."""

    @hyp_settings(max_examples=25, deadline=None)
    @given(
        frame=arrays(
            dtype=np.float32,
            shape=(480,),
            elements=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
        ),
        threshold=st.floats(min_value=0.2, max_value=0.8),
    )
    def test_limiter_never_exceeds_ceiling(self, frame: np.ndarray, threshold: float) -> None:
        limiter = SoftLimiter(480, 1, 48000, {"enabled": True, "threshold": threshold, "release_ms": 20.0})
        limiter.wait_until_ready()
        out, _ = limiter.process(frame)
        assert np.all(np.isfinite(out))
        assert np.max(np.abs(out)) <= threshold + 1e-3

