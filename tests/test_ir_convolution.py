"""Tests for IRConvolutionFilter and IRConvolutionCard integration (§1.1, §7.3, §7.4, §12)."""
from __future__ import annotations

import os
from pathlib import Path
import unittest
from unittest.mock import MagicMock

import numpy as np

from dsp.base_filter import PreallocatedFrameFilter
from dsp.filters import IRConvolutionFilter, VST3HostFilter
from dsp.filters.ir_convolution import (
    get_ir_profiles_dir,
    list_available_ir_profiles,
    resolve_ir_path,
)
from dsp.pipeline import DSPPipeline
from utils.config import ConfigManager


class TestIRConvolutionFilter(unittest.TestCase):
    """Verify DSP math, zero-allocation invariants, bypass behavior, and lifecycles."""

    @classmethod
    def setUpClass(cls):
        import soundfile as sf
        cls.profiles_dir = get_ir_profiles_dir()
        cls.profiles_dir.mkdir(parents=True, exist_ok=True)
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
        for path in (getattr(cls, "test_ir_path", None), getattr(cls, "alt_ir_path", None)):
            if path and path.is_file():
                try:
                    path.unlink()
                except Exception:
                    pass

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
        """Audio thread calling process() while background thread rapidly calls configure()."""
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
                for _ in range(250):
                    # non-zero broadband input
                    frame = (rng.randn(480).astype(np.float32) + 0.5).astype(np.float32)
                    out, _ = flt.process(frame)
                    if not np.all(np.isfinite(out)):
                        raise AssertionError("Non-finite output detected during concurrent processing")
                    if np.all(out == 0.0):
                        raise AssertionError("All-zero output frame detected when input was non-zero")
                    if out.shape != (480,):
                        raise AssertionError(f"Unexpected output shape: {out.shape}")
            except Exception as exc:
                errors.append(exc)
            finally:
                stop_event.set()

        def config_thread_worker():
            rng = np.random.RandomState(888)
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
        t_config = threading.Thread(target=config_thread_worker)

        t_audio.start()
        t_config.start()

        t_audio.join(timeout=10.0)
        stop_event.set()
        t_config.join(timeout=5.0)

        self.assertFalse(t_audio.is_alive(), "Audio thread timed out")
        self.assertFalse(t_config.is_alive(), "Config thread timed out")
        if errors:
            raise errors[0]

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



class TestIRAssetDiscoveryAndResolution(unittest.TestCase):
    """Verify profile discovery and path resolution logic."""

    @classmethod
    def setUpClass(cls):
        import soundfile as sf
        cls.profiles_dir = get_ir_profiles_dir()
        cls.profiles_dir.mkdir(parents=True, exist_ok=True)
        cls.dummy_files = ["Test_Profile_A.wav", "Test_Profile_B.wav"]
        impulse = np.zeros((480, 2), dtype=np.float32)
        impulse[0, :] = 1.0
        for name in cls.dummy_files:
            sf.write(str(cls.profiles_dir / name), impulse, 48000, subtype="FLOAT")

    @classmethod
    def tearDownClass(cls):
        for name in getattr(cls, "dummy_files", []):
            p = cls.profiles_dir / name
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass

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

    def test_get_ir_profiles_dir_side_effect_free(self):
        """Bundled profiles dir helper must be read-only without mkdir side-effect."""
        from dsp.filters.ir_convolution import get_bundled_ir_profiles_dir
        self.assertEqual(get_ir_profiles_dir(), get_bundled_ir_profiles_dir())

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

        self.assertFalse(is_user_profile(None))
        self.assertFalse(is_user_profile(""))


class TestPipelineIRSlot(unittest.TestCase):
    """Verify IRConvolutionFilter placement in DSPPipeline (§7.1, Requirement 1)."""

    def test_ir_slot_after_rnnoise_before_vst3(self):
        config = ConfigManager.load()
        mock_rnnoise = MagicMock()
        pipeline = DSPPipeline.create_standard(1, 48000, 480, config, mock_rnnoise)

        ir_filters = [f for f in pipeline.filters if isinstance(f, IRConvolutionFilter)]
        vst_filters = [f for f in pipeline.filters if isinstance(f, VST3HostFilter)]

        self.assertEqual(len(ir_filters), 1)
        self.assertEqual(len(vst_filters), 1)

        ir_idx = pipeline.filters.index(ir_filters[0])
        vst_idx = pipeline.filters.index(vst_filters[0])

        self.assertEqual(ir_idx, 4)
        self.assertEqual(vst_idx, 5)
        self.assertEqual(pipeline.filters[3], mock_rnnoise)
        self.assertEqual(pipeline.filters[4], ir_filters[0])
        self.assertEqual(pipeline.filters[5], vst_filters[0])
        config.close()


if __name__ == "__main__":
    unittest.main()
