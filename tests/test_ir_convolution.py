"""Tests for IRConvolutionFilter and IRConvolutionCard integration (§1.1, §7.3, §7.4, §12)."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from dsp.base_filter import FilterState, PreallocatedFrameFilter
from dsp.filters import IRConvolutionFilter, VST3HostFilter
from dsp.filters.ir_convolution import (
    get_ir_profiles_dir,
    list_available_ir_profiles,
    resolve_ir_path,
)
from dsp.pipeline import DSPPipeline
from tests.helpers import get_default_config_data
from utils.config import ConfigManager


class TestIRConvolutionFilter(unittest.TestCase):
    """Verify DSP math, zero-allocation invariants, bypass behavior, and lifecycles."""

    @classmethod
    def setUpClass(cls):
        import soundfile as sf
        from unittest.mock import patch

        cls._temp_bundled = tempfile.TemporaryDirectory()
        cls._temp_user = tempfile.TemporaryDirectory()
        cls.profiles_dir = Path(cls._temp_bundled.name)
        cls.user_dir = Path(cls._temp_user.name)

        cls._patches = [
            patch("dsp.filters.ir_convolution.get_bundled_ir_profiles_dir", return_value=cls.profiles_dir),
            patch("dsp.filters.ir_convolution.get_ir_profiles_dir", return_value=cls.profiles_dir),
            patch("dsp.filters.ir_convolution.get_user_ir_profiles_dir", return_value=cls.user_dir),
        ]
        for p in cls._patches:
            p.start()

        cls.test_wav_name = "test_impulse.wav"
        cls.test_ir_path = cls.profiles_dir / cls.test_wav_name
        cls.alt_wav_name = "alt_impulse.wav"
        cls.alt_ir_path = cls.profiles_dir / cls.alt_wav_name

        # Create standard synthetic Dirac delta impulse response
        impulse = np.zeros((480, 2), dtype=np.float32)
        impulse[0, :] = 1.0
        sf.write(str(cls.test_ir_path), impulse, 48000, subtype="FLOAT")
        sf.write(str(cls.alt_ir_path), impulse, 48000, subtype="FLOAT")

    @classmethod
    def tearDownClass(cls):
        for p in getattr(cls, "_patches", []):
            try:
                p.stop()
            except Exception:
                pass
        if hasattr(cls, "_temp_bundled"):
            cls._temp_bundled.cleanup()
        if hasattr(cls, "_temp_user"):
            cls._temp_user.cleanup()

    def setUp(self):
        default_ir_settings = get_default_config_data()["buses"]["bus_1"]["dsp"]["ir_convolution"]
        orig_init = IRConvolutionFilter.__init__
        def auto_wait_init(slf, frame_samples, channels, sample_rate=48000, settings=None, *args, **kwargs):
            merged_settings = dict(default_ir_settings)
            if settings is not None:
                merged_settings.update(settings)
            orig_init(slf, frame_samples, channels, sample_rate, merged_settings, *args, **kwargs)
            slf.wait_until_ready(timeout=2.0)
        self._init_patch = patch.object(IRConvolutionFilter, "__init__", auto_wait_init)
        self._init_patch.start()

        orig_conf = IRConvolutionFilter.configure
        def auto_wait_conf(slf, path, val):
            orig_conf(slf, path, val)
            slf.wait_until_ready(timeout=2.0)
        self._conf_patch = patch.object(IRConvolutionFilter, "configure", auto_wait_conf)
        self._conf_patch.start()

    def tearDown(self):
        self._init_patch.stop()
        self._conf_patch.stop()

    def test_preallocated_frame_filter_inheritance(self):
        flt = IRConvolutionFilter(480, 1, 48000)
        self.assertIsInstance(flt, PreallocatedFrameFilter)
        self.assertEqual(flt.frame_samples, 480)
        self.assertEqual(flt.channels, 1)
        self.assertEqual(flt._output.shape, (480, 1))

    def test_zero_allocation_buffers_initialized(self):
        flt = IRConvolutionFilter(480, 2, 48000)
        self.assertEqual(flt._dry_buffer.shape, (480, 2))
        self.assertEqual(flt._plugin_input.shape, (2, 480))
        self.assertEqual(flt._blend_scratch.shape, (480, 2))
        self.assertEqual(flt._conv_output.shape, (480, 2))
        self.assertEqual(flt._output.shape, (480, 2))

    def test_bit_exact_passthrough_when_disabled(self):
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": False, "mix": 1.0, "ir_file": self.test_wav_name}
        )
        rng = np.random.RandomState(42)
        frame = rng.randn(480).astype(np.float32)
        frame_copy = frame.copy()

        out, vad = flt.process(frame)
        np.testing.assert_array_equal(out, frame_copy)
        self.assertEqual(vad, 0.0)

    def test_bit_exact_passthrough_when_mix_is_zero(self):
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 0.0, "ir_file": self.test_wav_name}
        )
        rng = np.random.RandomState(42)
        frame = rng.randn(480).astype(np.float32)
        frame_copy = frame.copy()

        out, vad = flt.process(frame)
        np.testing.assert_array_equal(out, frame_copy)
        self.assertEqual(vad, 0.0)

    def test_bit_exact_passthrough_when_ir_file_missing(self):
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": "non_existent_profile.wav"}
        )
        rng = np.random.RandomState(42)
        frame = rng.randn(480).astype(np.float32)
        frame_copy = frame.copy()

        out, vad = flt.process(frame)
        np.testing.assert_array_equal(out, frame_copy)
        self.assertEqual(vad, 0.0)

    def test_processing_wet_convolution(self):
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": self.test_wav_name}
        )
        self.assertIsNotNone(flt._conv)

        rng = np.random.RandomState(123)
        frame = rng.randn(480).astype(np.float32)
        out, vad = flt.process(frame)

        self.assertEqual(out.shape, (480,))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(vad, 0.0)
        # Unit Dirac IR at mix=1.0 reproduces the input with unit gain (§7.3)
        np.testing.assert_allclose(out, frame, atol=1e-5)

    def test_dry_wet_blending(self):
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 0.5, "ir_file": self.test_wav_name}
        )
        rng = np.random.RandomState(456)
        frame = rng.randn(480).astype(np.float32)
        out, _ = flt.process(frame)
        self.assertEqual(out.shape, (480,))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_stereo_processing(self):
        flt = IRConvolutionFilter(
            480, 2, 48000,
            settings={"enabled": True, "mix": 0.8, "ir_file": self.test_wav_name}
        )
        frame = np.ones((480, 2), dtype=np.float32) * 0.5
        out, _ = flt.process(frame)
        self.assertEqual(out.shape, (480, 2))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_reset_and_warm_up(self):
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": self.test_wav_name}
        )
        flt.warm_up()
        flt.process(np.ones(480, dtype=np.float32))
        flt.reset()
        flt.process(np.zeros(480, dtype=np.float32))
        self.assertTrue(np.all(flt._dry_buffer == 0.0))
        self.assertTrue(np.all(flt._conv_output == 0.0))
        self.assertTrue(np.all(flt._blend_scratch == 0.0))

    def test_configure_mutations(self):
        flt = IRConvolutionFilter(480, 1, 48000)
        self.assertFalse(flt.enabled)

        # Mutate enabled
        flt.configure("dsp.ir_convolution.enabled", True)
        self.assertTrue(flt.enabled)

        # Mutate mix
        flt.configure("dsp.ir_convolution.mix", 0.75)
        self.assertAlmostEqual(flt.mix, 0.75)

        # Mutate value > 1.0 (heuristic removed per §7.3; clipped to 1.0)
        flt.configure("dsp.ir_convolution.mix", 50.0)
        self.assertAlmostEqual(flt.mix, 1.0)

        # Mutate ir_file
        flt.configure("dsp.ir_convolution.ir_file", self.alt_wav_name)
        self.assertEqual(flt.ir_file, self.alt_wav_name)
        self.assertIsNotNone(flt._conv)

        # Mutate via dict
        flt.configure("dsp.ir_convolution", {"enabled": False, "mix": 0.25, "ir_file": self.test_wav_name})
        self.assertFalse(flt.enabled)
        self.assertAlmostEqual(flt.mix, 0.25)
        self.assertEqual(flt.ir_file, self.test_wav_name)

    def test_concurrent_configure_and_process_stress(self):
        """Audio thread calling process() while multiple background threads rapidly call configure()."""
        import threading
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 0.5, "ir_file": self.test_wav_name}
        )

        stop_event = threading.Event()
        errors: list[Exception] = []

        def audio_thread_worker():
            rng = np.random.RandomState(999)
            try:
                for _ in range(1000):
                    # non-zero broadband input
                    frame = (rng.randn(480).astype(np.float32) + 0.5).astype(np.float32)
                    out, _ = flt.process(frame)
                    if not np.all(np.isfinite(out)):
                        raise AssertionError("Non-finite output detected during concurrent processing")
                    if np.all(out == 0.0):
                        raise AssertionError("All-zero output frame detected when input was non-zero")
                    if out.shape != (480,):
                        raise AssertionError(f"Unexpected output shape: {out.shape}")
                    # Torn state check: output must always be either bit-exact dry OR finite wet
                    is_exact_dry = np.array_equal(out, frame)
                    is_finite_wet = np.all(np.isfinite(out))
                    if not (is_exact_dry or is_finite_wet):
                        raise AssertionError("Torn state detected: output neither exact dry nor valid finite wet")
            except Exception as exc:
                errors.append(exc)
            finally:
                stop_event.set()

        def config_thread_worker(seed: int):
            rng = np.random.RandomState(seed)
            files = [self.test_wav_name, self.alt_wav_name, ""]
            mixes = [0.0, 0.25, 0.5, 0.75, 1.0]
            try:
                while not stop_event.is_set():
                    choice = rng.randint(0, 4)
                    if choice == 0:
                        flt.configure("dsp.ir_convolution.enabled", bool(rng.choice([True, False])))
                    elif choice == 1:
                        flt.configure("dsp.ir_convolution.mix", float(rng.choice(mixes)))
                    elif choice == 2:
                        flt.configure("dsp.ir_convolution.ir_file", str(rng.choice(files)))
                    else:
                        flt.configure("dsp.ir_convolution", {
                            "enabled": bool(rng.choice([True, False])),
                            "mix": float(rng.choice(mixes)),
                            "ir_file": str(rng.choice(files)),
                        })
            except Exception as exc:
                errors.append(exc)

        t_audio = threading.Thread(target=audio_thread_worker)
        t_config1 = threading.Thread(target=lambda: config_thread_worker(888))
        t_config2 = threading.Thread(target=lambda: config_thread_worker(777))

        t_audio.start()
        t_config1.start()
        t_config2.start()

        t_audio.join(timeout=10.0)
        stop_event.set()
        t_config1.join(timeout=5.0)
        t_config2.join(timeout=5.0)

        self.assertFalse(t_audio.is_alive(), "Audio thread timed out")
        self.assertFalse(t_config1.is_alive(), "Config thread 1 timed out")
        self.assertFalse(t_config2.is_alive(), "Config thread 2 timed out")
        if errors:
            raise errors[0]

    def test_configure_does_not_mutate_buffers_or_call_reset(self):
        """configure() must not call reset() or mutate audio processing buffers (§4.1, §7.3)."""
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 0.5, "ir_file": self.test_wav_name}
        )

        canary_dry = np.full_like(flt._dry_buffer, 42.0)
        canary_conv = np.full_like(flt._conv_output, 43.0)
        canary_blend = np.full_like(flt._blend_scratch, 44.0)
        canary_plugin = np.full_like(flt._plugin_input, 45.0)
        canary_out = np.full_like(flt._output, 46.0)

        np.copyto(flt._dry_buffer, canary_dry)
        np.copyto(flt._conv_output, canary_conv)
        np.copyto(flt._blend_scratch, canary_blend)
        np.copyto(flt._plugin_input, canary_plugin)
        np.copyto(flt._output, canary_out)

        mock_reset = MagicMock()
        flt.reset = mock_reset

        # Perform mutations across paths
        flt.configure("dsp.ir_convolution.enabled", False)
        flt.configure("dsp.ir_convolution.mix", 0.8)
        flt.configure("dsp.ir_convolution.ir_file", self.alt_wav_name)
        flt.configure("dsp.ir_convolution", {"enabled": True, "mix": 0.3, "ir_file": self.test_wav_name})
        flt.configure("", {"dsp": {"ir_convolution": {"enabled": True, "mix": 0.5, "ir_file": self.test_wav_name}}})

        # reset() was NOT called
        self.assertEqual(mock_reset.call_count, 0)

        # Buffers were not touched
        np.testing.assert_array_equal(flt._dry_buffer, canary_dry)
        np.testing.assert_array_equal(flt._conv_output, canary_conv)
        np.testing.assert_array_equal(flt._blend_scratch, canary_blend)
        np.testing.assert_array_equal(flt._plugin_input, canary_plugin)
        np.testing.assert_array_equal(flt._output, canary_out)

    def test_wet_path_unit_gain_dirac(self):
        """Dirac IR at mix=1.0 must reproduce input with unit gain (atol=1e-5)."""
        import soundfile as sf
        dirac_path = self.profiles_dir / "unit_dirac.wav"
        impulse = np.zeros((480, 1), dtype=np.float32)
        impulse[0, 0] = 1.0
        sf.write(str(dirac_path), impulse, 48000, subtype="FLOAT")
        self.addCleanup(lambda: dirac_path.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(dirac_path)}
        )
        rng = np.random.RandomState(42)
        for _ in range(5):
            frame = rng.randn(480).astype(np.float32)
            out, _ = flt.process(frame)
            np.testing.assert_allclose(out, frame, atol=1e-5)

    def test_delayed_dirac_is_delayed_copy(self):
        """IR with Dirac at sample k must yield delayed copy matching np.convolve."""
        import soundfile as sf
        k = 100
        delay_path = self.profiles_dir / "delayed_dirac.wav"
        ir = np.zeros(480, dtype=np.float32)
        ir[k] = 1.0
        sf.write(str(delay_path), ir, 48000, subtype="FLOAT")
        self.addCleanup(lambda: delay_path.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(delay_path)}
        )
        rng = np.random.RandomState(42)
        n_frames = 5
        full_input = rng.randn(480 * n_frames).astype(np.float32)
        outs = []
        for i in range(n_frames):
            frame = full_input[i * 480 : (i + 1) * 480]
            out, _ = flt.process(frame)
            outs.append(out.copy())
        full_out = np.concatenate(outs)
        expected = np.convolve(full_input, ir)[: len(full_input)]
        np.testing.assert_allclose(full_out, expected, atol=1e-5)

    def test_wet_level_matches_dry_for_reverb_like_ir(self):
        """Exponentially decaying noise IR at mix=1.0 must have wet RMS within ±0.5 dB of input."""
        import soundfile as sf
        reverb_path = self.profiles_dir / "reverb_ir.wav"
        rng = np.random.RandomState(42)
        sr = 48000
        ir_len = int(sr * 0.5)
        t = np.arange(ir_len) / sr
        noise = rng.randn(ir_len).astype(np.float32)
        envelope = np.exp(-t * 10.0).astype(np.float32)
        ir = noise * envelope
        sf.write(str(reverb_path), ir, sr, subtype="FLOAT")
        self.addCleanup(lambda: reverb_path.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, sr,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(reverb_path)}
        )
        n_frames = 100
        warmup_frames = (ir_len // 480) + 2

        in_chunks, out_chunks = [], []
        for i in range(n_frames):
            frame = rng.randn(480).astype(np.float32)
            out, _ = flt.process(frame)
            if i >= warmup_frames:
                in_chunks.append(frame.copy())
                out_chunks.append(out.copy())

        in_steady = np.concatenate(in_chunks)
        out_steady = np.concatenate(out_chunks)
        rms_in = np.sqrt(np.mean(in_steady.astype(np.float64) ** 2))
        rms_out = np.sqrt(np.mean(out_steady.astype(np.float64) ** 2))
        diff_db = 20.0 * np.log10(rms_out / rms_in)
        self.assertAlmostEqual(diff_db, 0.0, delta=0.5)

    def test_mix_is_linear_blend(self):
        """For mix in 0.25/0.5/0.75, output equals (1-mix)*dry + mix*wet_ref."""
        import soundfile as sf
        dirac_path = self.profiles_dir / "blend_dirac.wav"
        ir = np.zeros(480, dtype=np.float32)
        ir[0] = 1.0
        sf.write(str(dirac_path), ir, 48000, subtype="FLOAT")
        self.addCleanup(lambda: dirac_path.unlink(missing_ok=True))

        rng = np.random.RandomState(42)
        frames = [rng.randn(480).astype(np.float32) for _ in range(3)]

        flt_wet = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(dirac_path)}
        )
        wet_refs = [flt_wet.process(f.copy())[0].copy() for f in frames]

        for mix in (0.25, 0.5, 0.75):
            flt_mix = IRConvolutionFilter(
                480, 1, 48000,
                settings={"enabled": True, "mix": mix, "ir_file": str(dirac_path)}
            )
            for dry, wet_ref in zip(frames, wet_refs):
                out, _ = flt_mix.process(dry.copy())
                expected = (1.0 - mix) * dry + mix * wet_ref
                np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_streaming_equals_offline(self):
        """Streaming convolution of N frames matches offline np.convolve with unit-energy IR."""
        import soundfile as sf
        rng = np.random.RandomState(42)
        sr = 48000
        ir_len = 600
        t = np.arange(ir_len) / sr
        ir = (rng.randn(ir_len) * np.exp(-t * 20.0)).astype(np.float32)
        ir_norm = ir / np.sqrt(np.sum(ir.astype(np.float64) ** 2))

        ir_path = self.profiles_dir / "streaming_offline_ir.wav"
        sf.write(str(ir_path), ir_norm, sr, subtype="FLOAT")
        self.addCleanup(lambda: ir_path.unlink(missing_ok=True))

        n_frames = 6
        full_signal = rng.randn(480 * n_frames).astype(np.float32)

        flt = IRConvolutionFilter(
            480, 1, sr,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(ir_path)}
        )
        outs = []
        for i in range(n_frames):
            frame = full_signal[i * 480 : (i + 1) * 480]
            out, _ = flt.process(frame)
            outs.append(out.copy())
        streaming_out = np.concatenate(outs)

        expected_offline = np.convolve(full_signal, ir_norm)[: len(full_signal)]
        np.testing.assert_allclose(streaming_out, expected_offline, atol=1e-4)

    def test_status_and_last_error_lifecycle(self):
        """Verify status property states (disabled, no_ir, ready, error) and last_error."""
        # 1. Disabled
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": False, "mix": 1.0, "ir_file": self.test_wav_name}
        )
        self.assertEqual(flt.status, "disabled")
        self.assertIsNone(flt.last_error)

        # 2. Enabled but no IR file
        flt.configure("dsp.ir_convolution.enabled", True)
        flt.configure("dsp.ir_convolution.ir_file", "")
        self.assertEqual(flt.status, "no_ir")
        self.assertIsNone(flt.last_error)

        # 3. Ready
        flt.configure("dsp.ir_convolution.ir_file", self.test_wav_name)
        self.assertEqual(flt.status, "ready")
        self.assertIsNone(flt.last_error)

        # 4. Missing file -> error
        flt.configure("dsp.ir_convolution.ir_file", "totally_missing_ir.wav")
        self.assertEqual(flt.status, "error")
        self.assertIsNotNone(flt.last_error)
        self.assertIn("not found or invalid", flt.last_error)

    def test_audio_thread_runtime_error_fallback(self):
        """Verify audio thread falls back to dry copy on process exception without throwing."""
        from unittest.mock import MagicMock
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": self.test_wav_name}
        )
        self.assertEqual(flt.status, "ready")

        # Mock pedalboard convolution process to raise RuntimeError
        mock_conv = MagicMock()
        mock_conv.process.side_effect = RuntimeError("JUCE internal crash")
        from dsp.filters.ir_convolution import _IRAsset
        flt._asset = _IRAsset(conv=mock_conv, wet_gain=1.0, loaded_file="mock.wav", error=None)

        rng = np.random.RandomState(42)
        frame = rng.randn(480).astype(np.float32)
        frame_copy = frame.copy()

        # Should fall back safely to dry frame
        out, vad = flt.process(frame)
        np.testing.assert_array_equal(out, frame_copy)
        self.assertEqual(flt.status, "error")
        self.assertIn("JUCE internal crash", flt.last_error or "")

    def test_invalid_ir_empty_frames(self):
        """Reject IR files containing zero audio frames."""
        import soundfile as sf
        empty_path = self.profiles_dir / "empty_frames.wav"
        sf.write(str(empty_path), np.zeros((0, 1), dtype=np.float32), 48000)
        self.addCleanup(lambda: empty_path.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(empty_path)}
        )
        self.assertEqual(flt.status, "error")
        self.assertIsNotNone(flt.last_error)
        self.assertIn("zero audio frames", flt.last_error)
        self.assertIsNone(flt._conv)

        # Bit-exact bypass on invalid IR
        frame = np.random.RandomState(1).randn(480).astype(np.float32)
        out, _ = flt.process(frame)
        np.testing.assert_array_equal(out, frame)

    def test_invalid_ir_nan_values(self):
        """Reject IR files containing NaN / Inf floating-point values."""
        import soundfile as sf
        nan_path = self.profiles_dir / "nan_values.wav"
        nan_data = np.zeros((480, 1), dtype=np.float32)
        nan_data[10, 0] = np.nan
        sf.write(str(nan_path), nan_data, 48000, subtype="FLOAT")
        self.addCleanup(lambda: nan_path.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(nan_path)}
        )
        self.assertEqual(flt.status, "error")
        self.assertIsNotNone(flt.last_error)
        self.assertIn("NaN or Inf", flt.last_error)
        self.assertIsNone(flt._conv)

        frame = np.random.RandomState(2).randn(480).astype(np.float32)
        out, _ = flt.process(frame)
        np.testing.assert_array_equal(out, frame)

    def test_invalid_ir_zero_energy(self):
        """Reject IR files with zero or near-zero energy."""
        import soundfile as sf
        zero_path = self.profiles_dir / "zero_energy.wav"
        sf.write(str(zero_path), np.zeros((480, 1), dtype=np.float32), 48000)
        self.addCleanup(lambda: zero_path.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(zero_path)}
        )
        self.assertEqual(flt.status, "error")
        self.assertIsNotNone(flt.last_error)
        self.assertIn("zero or near-zero energy", flt.last_error)
        self.assertIsNone(flt._conv)

        frame = np.random.RandomState(3).randn(480).astype(np.float32)
        out, _ = flt.process(frame)
        np.testing.assert_array_equal(out, frame)

    def test_invalid_ir_too_long(self):
        """Reject IR files exceeding the maximum length budget (10.0 s)."""
        import soundfile as sf
        long_path = self.profiles_dir / "too_long.wav"
        long_data = np.ones((int(48000 * 10.5), 1), dtype=np.float32)
        sf.write(str(long_path), long_data, 48000)
        self.addCleanup(lambda: long_path.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(long_path)}
        )
        self.assertEqual(flt.status, "error")
        self.assertIsNotNone(flt.last_error)
        self.assertIn("exceeds maximum allowed", flt.last_error)
        self.assertIsNone(flt._conv)

    def test_multi_slot_partial_and_total_failure_with_recovery(self):
        """Verify graceful partial failure in multi-slot IR convolution, total failure bypass, and recovery."""
        import soundfile as sf
        dirac20_path = self.profiles_dir / "delayed_20_dirac.wav"
        ir = np.zeros(480, dtype=np.float32)
        ir[20] = 1.0
        sf.write(str(dirac20_path), ir, 48000, subtype="FLOAT")
        self.addCleanup(lambda: dirac20_path.unlink(missing_ok=True))

        slots_partial = [
            {"id": "slot_1", "file": str(dirac20_path), "enabled": True, "mix": 1.0},
            {"id": "slot_2", "file": "missing_slot.wav", "enabled": True, "mix": 1.0},
        ]

        # 1. Multi-slot partial failure
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "slots": slots_partial}
        )
        self.assertEqual(flt.state, FilterState.READY)
        self.assertEqual(flt.status, "error")
        self.assertIsNotNone(flt.last_error)
        self.assertIn("not found or invalid", flt.last_error)

        # Signal processing through Slot 1 must actively convolve (not bit-exact dry)
        rng = np.random.RandomState(42)
        frame = rng.randn(480).astype(np.float32)
        out, _ = flt.process(frame)
        expected_2d = frame[:, np.newaxis] if out.ndim == 2 else frame
        self.assertFalse(np.array_equal(out, expected_2d))

        # 2. Multi-slot total failure
        slots_total_fail = [
            {"id": "slot_1", "file": "missing_slot_1.wav", "enabled": True, "mix": 1.0},
            {"id": "slot_2", "file": "missing_slot_2.wav", "enabled": True, "mix": 1.0},
        ]
        flt_fail = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "slots": slots_total_fail}
        )
        self.assertEqual(flt_fail.status, "error")
        out_fail, _ = flt_fail.process(frame)
        np.testing.assert_array_equal(out_fail, expected_2d)

        # 3. Recovery: Update Slot 2 to a valid WAV
        valid_slots = [
            {"id": "slot_1", "file": str(dirac20_path), "enabled": True, "mix": 1.0},
            {"id": "slot_2", "file": str(self.test_ir_path), "enabled": True, "mix": 1.0},
        ]
        flt.configure("dsp.ir_convolution.slots", valid_slots)
        self.assertEqual(flt.status, "ready")
        self.assertIsNone(flt.last_error)

    def test_missing_ir_file_bypass_and_error(self):
        """Missing IR file causes error status and bit-exact bypass."""
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": "missing_ir_file.wav"}
        )
        self.assertEqual(flt.status, "error")
        self.assertIsNotNone(flt.last_error)
        self.assertIn("not found or invalid", flt.last_error)

        frame = np.random.RandomState(4).randn(480).astype(np.float32)
        out, vad = flt.process(frame)
        np.testing.assert_array_equal(out, frame)
        self.assertEqual(vad, 0.0)

    def test_stereo_ir_on_mono_pipeline(self):
        """Stereo IR profile processes cleanly on mono pipeline with unit gain."""
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": self.test_wav_name}
        )
        frame = np.random.RandomState(5).randn(480).astype(np.float32)
        out, _ = flt.process(frame)
        self.assertEqual(out.shape, (480,))
        np.testing.assert_allclose(out, frame, atol=1e-5)

    def test_stereo_asymmetric_ir_calibration(self):
        """Asymmetric stereo IR on 2-channel pipeline preserves channel ratio without boosting quiet channel."""
        import soundfile as sf
        p_asym = self.profiles_dir / "asym_stereo_ir.wav"
        # Left channel Dirac 1.0, Right channel Dirac 0.1 (ratio 10:1)
        asym_ir = np.zeros((480, 2), dtype=np.float32)
        asym_ir[0, 0] = 1.0
        asym_ir[0, 1] = 0.1
        sf.write(str(p_asym), asym_ir, 48000, subtype="FLOAT")
        self.addCleanup(lambda: p_asym.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 2, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(p_asym)}
        )
        # Feed equal impulse on both channels
        imp = np.zeros((480, 2), dtype=np.float32)
        imp[0, :] = 1.0
        out, _ = flt.process(imp)

        # Ratio of L to R channel peak should remain ~10:1
        ratio = float(out[0, 0] / out[0, 1])
        self.assertAlmostEqual(ratio, 10.0, places=2)
        # Total multi-channel RMS energy across channels equals unit gain
        total_rms = float(np.sqrt(np.mean(np.sum(out.astype(np.float64) ** 2, axis=0))))
        self.assertAlmostEqual(total_rms, 1.0, places=2)

    def test_invalid_ir_logs_once(self):
        """Re-configuring parameters or applying presets does not spam warning logs for invalid IR."""
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": False, "mix": 0.25, "ir_file": ""}
        )
        with patch.object(flt._logger, "warning") as mock_warn:
            flt.configure("dsp.ir_convolution.ir_file", "non_existent_file.wav")
            self.assertEqual(mock_warn.call_count, 1)

            # Re-configuring enabled or mix or snapshot must NOT re-log warning
            flt.configure("dsp.ir_convolution.enabled", True)
            flt.configure("dsp.ir_convolution.mix", 0.5)
            flt.configure("", {"dsp": {"ir_convolution": {"enabled": True, "mix": 0.75}}})
            self.assertEqual(mock_warn.call_count, 1)

    def test_active_ir_file_overwritten_reloads(self):
        """Overwriting an active IR file on disk and re-applying causes the filter to reload new audio."""
        import soundfile as sf
        p_dynamic = self.profiles_dir / "dynamic_ir.wav"
        # Version 1: peak at sample 10
        ir1 = np.zeros((480, 1), dtype=np.float32)
        ir1[10, 0] = 1.0
        sf.write(str(p_dynamic), ir1, 48000, subtype="FLOAT")
        self.addCleanup(lambda: p_dynamic.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(p_dynamic)}
        )
        imp = np.zeros(480, dtype=np.float32)
        imp[0] = 1.0
        out1, _ = flt.process(imp.copy())
        self.assertEqual(int(np.argmax(np.abs(out1))), 10)

        # Version 2: overwrite file with peak at sample 50
        import time
        time.sleep(0.05)  # ensure filesystem mtime advances
        ir2 = np.zeros((480, 1), dtype=np.float32)
        ir2[50, 0] = 1.0
        sf.write(str(p_dynamic), ir2, 48000, subtype="FLOAT")

        # Configure with same path/filename
        flt.configure("dsp.ir_convolution.ir_file", str(p_dynamic))
        out2, _ = flt.process(imp.copy())
        self.assertEqual(int(np.argmax(np.abs(out2))), 50)

    def test_mix_transition_from_zero_sets_reset(self):
        """Transitioning from mix=0.0 (bypassed) to mix > 0.0 requests plugin reset to prevent tail leak."""
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 0.0, "ir_file": self.test_wav_name}
        )
        self.assertEqual(flt._reset_gen, flt._reset_seen)
        flt.configure("dsp.ir_convolution.mix", 0.5)
        self.assertNotEqual(flt._reset_gen, flt._reset_seen)


    def test_resampled_44k_ir_position(self):
        """44.1 kHz IR resampled to 48 kHz produces peak at the correct sample index."""
        import soundfile as sf
        p_44k = self.profiles_dir / "dirac_44k.wav"
        ir_44k = np.zeros((882, 1), dtype=np.float32)
        ir_44k[441, 0] = 1.0
        sf.write(str(p_44k), ir_44k, 44100, subtype="FLOAT")
        self.addCleanup(lambda: p_44k.unlink(missing_ok=True))

        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": str(p_44k)}
        )
        f1 = np.zeros(480, dtype=np.float32)
        f1[0] = 1.0
        f2 = np.zeros(480, dtype=np.float32)
        out1 = flt.process(f1)[0].copy()
        out2 = flt.process(f2)[0].copy()
        full = np.concatenate([out1, out2])
        peak_idx = int(np.argmax(np.abs(full)))
        self.assertEqual(peak_idx, 480)

    def test_reset_idempotency(self):
        """Repeated reset() calls are idempotent and maintain clean buffer state (§7.3)."""
        flt = IRConvolutionFilter(
            480, 1, 48000,
            settings={"enabled": True, "mix": 1.0, "ir_file": self.test_wav_name}
        )
        frame = np.ones(480, dtype=np.float32)
        flt.process(frame)

        # Call reset multiple times
        flt.reset()
        flt.reset()
        flt.reset()
        flt.process(np.zeros(480, dtype=np.float32))

        self.assertTrue(np.all(flt._dry_buffer == 0.0))
        self.assertTrue(np.all(flt._conv_output == 0.0))
        self.assertTrue(np.all(flt._blend_scratch == 0.0))
        self.assertTrue(np.all(flt._plugin_input == 0.0))
        self.assertTrue(np.all(flt._output == 0.0))

        out, _ = flt.process(frame)
        np.testing.assert_allclose(out, frame, atol=1e-5)

    def test_enabling_profile_selection_order(self):
        """Enabling before selecting profile vs selecting before enabling produces identical state."""
        # Order A: enable -> select
        flt_a = IRConvolutionFilter(480, 1, 48000, settings={"enabled": False, "ir_file": ""})
        self.assertEqual(flt_a.status, "disabled")
        flt_a.configure("dsp.ir_convolution.enabled", True)
        self.assertEqual(flt_a.status, "no_ir")
        flt_a.configure("dsp.ir_convolution.ir_file", self.test_wav_name)
        self.assertEqual(flt_a.status, "ready")

        # Order B: select -> enable
        flt_b = IRConvolutionFilter(480, 1, 48000, settings={"enabled": False, "ir_file": ""})
        self.assertEqual(flt_b.status, "disabled")
        flt_b.configure("dsp.ir_convolution.ir_file", self.test_wav_name)
        self.assertEqual(flt_b.status, "disabled")
        flt_b.configure("dsp.ir_convolution.enabled", True)
        self.assertEqual(flt_b.status, "ready")

        test_frame = np.random.RandomState(42).randn(480).astype(np.float32)
        out_a, _ = flt_a.process(test_frame.copy())
        out_b, _ = flt_b.process(test_frame.copy())
        np.testing.assert_allclose(out_a, out_b, atol=1e-5)

    def test_preset_empty_path_full_snapshot(self):
        """Full snapshot configure with path='' applies entire ir_convolution block."""
        flt = IRConvolutionFilter(480, 1, 48000)
        self.assertFalse(flt.enabled)
        self.assertEqual(flt.mix, 0.25)

        full_snapshot = {
            "dsp": {
                "ir_convolution": {
                    "enabled": True,
                    "mix": 0.65,
                    "ir_file": self.test_wav_name,
                }
            }
        }
        flt.configure("", full_snapshot)
        self.assertTrue(flt.enabled)
        self.assertAlmostEqual(flt.mix, 0.65)
        self.assertEqual(flt.ir_file, self.test_wav_name)
        self.assertEqual(flt.status, "ready")



class TestIRAssetDiscoveryAndResolution(unittest.TestCase):
    """Verify profile discovery and path resolution logic."""

    @classmethod
    def setUpClass(cls):
        import soundfile as sf

        cls._temp_bundled = tempfile.TemporaryDirectory()
        cls._temp_user = tempfile.TemporaryDirectory()
        cls.profiles_dir = Path(cls._temp_bundled.name)
        cls.user_dir = Path(cls._temp_user.name)

        cls._patches = [
            patch("dsp.filters.ir_convolution.get_bundled_ir_profiles_dir", return_value=cls.profiles_dir),
            patch("dsp.filters.ir_convolution.get_ir_profiles_dir", return_value=cls.profiles_dir),
            patch("dsp.filters.ir_convolution.get_user_ir_profiles_dir", return_value=cls.user_dir),
        ]
        for p in cls._patches:
            p.start()

        cls.dummy_files = ["Test_Profile_A.wav", "Test_Profile_B.wav"]
        impulse = np.zeros((480, 2), dtype=np.float32)
        impulse[0, :] = 1.0
        for name in cls.dummy_files:
            sf.write(str(cls.profiles_dir / name), impulse, 48000, subtype="FLOAT")

    @classmethod
    def tearDownClass(cls):
        for p in getattr(cls, "_patches", []):
            try:
                p.stop()
            except Exception:
                pass
        if hasattr(cls, "_temp_bundled"):
            cls._temp_bundled.cleanup()
        if hasattr(cls, "_temp_user"):
            cls._temp_user.cleanup()

    def test_sanitize_ir_name(self):
        from dsp.filters.ir_convolution import sanitize_ir_name
        self.assertEqual(sanitize_ir_name("My: Cool / Profile*?"), "My Cool Profile")
        self.assertEqual(sanitize_ir_name("   "), "Untitled IR")

    def test_available_profiles_found(self):
        profiles = list_available_ir_profiles()
        for name in self.dummy_files:
            self.assertIn(name, profiles)

    def test_resolve_ir_path(self):
        target_name = self.dummy_files[0]
        # Resolve by bare filename
        res1 = resolve_ir_path(target_name)
        self.assertIsNotNone(res1)
        self.assertTrue(res1.is_file())

        # Resolve by relative path
        res2 = resolve_ir_path(f"assets/ir_profiles/{target_name}")
        self.assertIsNotNone(res2)
        self.assertTrue(res2.is_file())

        # Resolve by absolute path
        res3 = resolve_ir_path(os.fspath(res1))
        self.assertEqual(res1, res3)

        # Nonexistent path returns None
        self.assertIsNone(resolve_ir_path("totally_fake_ir_file.wav"))
        self.assertIsNone(resolve_ir_path(""))
        self.assertIsNone(resolve_ir_path(None))



    def test_resolve_ir_path_precedence(self):
        """Verify resolution precedence: absolute -> user dir -> bundled dir -> stem match."""
        import soundfile as sf
        import tempfile
        from dsp.filters.ir_convolution import get_user_ir_profiles_dir

        user_dir = get_user_ir_profiles_dir()
        bundled_dir = get_ir_profiles_dir()

        # Create colliding file in both user and bundled directories
        fname = "collision_test.wav"
        user_file = user_dir / fname
        bundled_file = bundled_dir / fname

        imp_user = np.ones((480, 1), dtype=np.float32) * 0.5
        imp_bundled = np.ones((480, 1), dtype=np.float32) * 0.25

        sf.write(str(user_file), imp_user, 48000, subtype="FLOAT")
        sf.write(str(bundled_file), imp_bundled, 48000, subtype="FLOAT")
        self.addCleanup(lambda: user_file.unlink(missing_ok=True))
        self.addCleanup(lambda: bundled_file.unlink(missing_ok=True))

        # 1. Bare filename collision -> user dir wins over bundled dir
        resolved = resolve_ir_path(fname)
        self.assertEqual(resolved, user_file.resolve())

        # 2. Case-insensitive stem match -> user dir wins over bundled dir
        resolved_stem = resolve_ir_path("COLLISION_TEST")
        self.assertEqual(resolved_stem, user_file.resolve())

        # 3. Absolute path wins over user/bundled
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name).resolve()
        sf.write(str(tmp_path), imp_user, 48000, subtype="FLOAT")
        self.addCleanup(lambda: tmp_path.unlink(missing_ok=True))

        resolved_abs = resolve_ir_path(os.fspath(tmp_path))
        self.assertEqual(resolved_abs, tmp_path)

        # 4. Backward compatibility: assets/ir_profiles/<name>
        res_compat = resolve_ir_path(f"assets/ir_profiles/{fname}")
        self.assertIsNotNone(res_compat)
        self.assertTrue(res_compat.is_file())

    def test_is_user_profile(self):
        """Verify is_user_profile identifies user vs bundled/external profiles."""
        import tempfile
        import soundfile as sf
        from dsp.filters.ir_convolution import get_user_ir_profiles_dir, is_user_profile

        user_dir = get_user_ir_profiles_dir()
        bundled_dir = get_ir_profiles_dir()

        user_file = user_dir / "user_only.wav"
        bundled_file = bundled_dir / "bundled_only.wav"
        imp = np.zeros((480, 1), dtype=np.float32)
        imp[0, 0] = 1.0

        sf.write(str(user_file), imp, 48000, subtype="FLOAT")
        sf.write(str(bundled_file), imp, 48000, subtype="FLOAT")
        self.addCleanup(lambda: user_file.unlink(missing_ok=True))
        self.addCleanup(lambda: bundled_file.unlink(missing_ok=True))

        self.assertTrue(is_user_profile("user_only.wav"))
        self.assertTrue(is_user_profile(os.fspath(user_file)))
        self.assertFalse(is_user_profile("bundled_only.wav"))
        self.assertFalse(is_user_profile(os.fspath(bundled_file)))

        # External file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            ext_path = Path(tmp.name).resolve()
        sf.write(str(ext_path), imp, 48000, subtype="FLOAT")
        self.addCleanup(lambda: ext_path.unlink(missing_ok=True))
        self.assertFalse(is_user_profile(os.fspath(ext_path)))


class TestIRLayoutAndPackaging(unittest.TestCase):
    """Verify read-only bundled assets, simulated frozen layout, and configuration migrations."""

    def test_get_ir_profiles_dir_side_effect_free(self):
        """Bundled profiles dir helper must be read-only without mkdir side-effect."""
        from dsp.filters.ir_convolution import get_bundled_ir_profiles_dir
        with tempfile.TemporaryDirectory() as empty_root:
            mock_root = Path(empty_root) / "non_existent_sub"
            with patch("dsp.filters.ir_convolution.bundled_root", return_value=mock_root):
                p = get_bundled_ir_profiles_dir()
                self.assertEqual(p, mock_root / "assets" / "ir_profiles")
                self.assertFalse(p.exists(), "get_bundled_ir_profiles_dir must not create the directory")

    def test_simulated_frozen_layout(self):
        """Simulate frozen layout where bundled dir is read-only and user profiles persist."""
        import sys
        import stat
        import soundfile as sf
        with tempfile.TemporaryDirectory() as frozen_dir, tempfile.TemporaryDirectory() as user_dir_tmp:
            frozen_path = Path(frozen_dir)
            user_path = Path(user_dir_tmp)

            bundled_profiles = frozen_path / "assets" / "ir_profiles"
            bundled_profiles.mkdir(parents=True)
            b_file = bundled_profiles / "bundled_mic.wav"
            sf.write(str(b_file), np.zeros((480, 1), dtype=np.float32), 48000)

            # Mark bundled directory read-only
            os.chmod(str(bundled_profiles), stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
            try:
                with patch.object(sys, "frozen", True, create=True), \
                     patch.object(sys, "_MEIPASS", str(frozen_path), create=True), \
                     patch("dsp.filters.ir_convolution.get_user_ir_profiles_dir", return_value=user_path):

                    # Read-only bundled directory is resolved without error or write attempt
                    resolved = resolve_ir_path("bundled_mic.wav")
                    self.assertIsNotNone(resolved)
                    self.assertEqual(resolved, b_file.resolve())

                    # User importing into user_path works and persists
                    u_file = user_path / "imported_custom.wav"
                    sf.write(str(u_file), np.zeros((480, 1), dtype=np.float32), 48000)
                    self.assertTrue(u_file.exists())
                    resolved_user = resolve_ir_path("imported_custom.wav")
                    self.assertEqual(resolved_user, u_file.resolve())
            finally:
                os.chmod(str(bundled_profiles), stat.S_IWRITE | stat.S_IREAD)


class TestPipelineIRSlot(unittest.TestCase):

    """Verify IRConvolutionFilter placement in DSPPipeline (§7.1, Requirement 1)."""

    def test_ir_slot_after_rnnoise_before_vst3(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_cfg = Path(tmp_dir) / "config.json"
            config = ConfigManager.load(tmp_cfg)
            try:
                mock_rnnoise = MagicMock()
                pipeline = DSPPipeline.create_standard(1, 48000, 480, config, mock_rnnoise)

                ir_filters = [f for f in pipeline.filters if isinstance(f, IRConvolutionFilter)]
                vst_filters = [f for f in pipeline.filters if isinstance(f, VST3HostFilter)]

                self.assertEqual(len(ir_filters), 1)
                self.assertEqual(len(vst_filters), 1)

                ir_idx = pipeline.filters.index(ir_filters[0])
                vst_idx = pipeline.filters.index(vst_filters[0])

                self.assertEqual(ir_idx, 8)
                self.assertEqual(vst_idx, 9)
                self.assertEqual(pipeline.filters[6].__class__.__name__, "DeepFilterNet")
                self.assertEqual(pipeline.filters[7], mock_rnnoise)
                self.assertEqual(pipeline.filters[8], ir_filters[0])
                self.assertEqual(pipeline.filters[9], vst_filters[0])
            finally:
                config.close()


if __name__ == "__main__":
    unittest.main()
