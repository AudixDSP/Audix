"""Unified unit tests for all Audix DSP filters.

Validates core filter contracts across all canonical nodes:
- RBJ Biquads (HighPass)
- Dynamics & Leveling (Limiter, Compressor, NoiseGate, DeEsser, AGC)
- Transient & Denoising (TransientRemoval, RNNoise, WebRTC APM)
- Effects & Host (IR Convolution, VST3 Host)

Invariants tested:
- State reset generation increment on enable/disable toggling
- Mathematical audio transformation & peak capping
- Bit-exact bypass identity when disabled or mix is 0
- Fault isolation on plugin/runtime error
"""

from __future__ import annotations

import ctypes
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dsp.base_filter import FilterState
from dsp.filters import (
    AutoGainControl,
    Compressor,
    DeEsser,
    HighPassFilter,
    IRConvolutionFilter,
    RNNoiseFilter,
    SmartNoiseGate,
    SoftLimiter,
    TransientRemoval,
    VST3Filter,
    VST3Manager,
    WebRTCAECFilter,
    WebRTCAGCFilter,
    WebRTCNoiseSuppressionFilter,
)
from dsp.filters.vst3 import (
    get_vst3_search_paths,
    sanitize_vst3_name,
)
from utils.config import ConfigManager
from utils.paths import bundled_vst3_dir, user_vst3_dir


class TestDSPFilterStateLifecycle:
    """Verify that all filters reset internal state upon enable/disable configuration toggles."""

    def test_all_filters_reset_generation_on_toggle(self) -> None:
        """Every filter must increment reset_gen on enable toggle and clear it upon process()."""
        filters = [
            AutoGainControl(480, 1, 48000, {"enabled": True, "target_db": -16.0, "max_gain_db": 12.0, "attack_ms": 10.0, "release_ms": 200.0, "freeze_floor_db": -80.0}),
            Compressor(480, 1, 48000, {"enabled": True, "threshold_db": -20.0, "ratio": 4.0, "knee_width_db": 6.0, "makeup_gain_db": 0.0, "attack_ms": 5.0, "release_ms": 50.0, "rms_window_ms": 10.0}),
            SoftLimiter(480, 1, 48000, {"enabled": True, "threshold": 0.5, "release_ms": 20.0}),
            SmartNoiseGate(480, 1, 48000, {"enabled": True, "threshold_db": -40.0, "floor_db": -60.0, "attack_ms": 5.0, "hold_ms": 50.0, "release_ms": 100.0}),
            DeEsser(480, 1, 48000, {"enabled": True, "low_hz": 4000.0, "high_hz": 9000.0, "threshold_db": -30.0, "ratio": 3.0, "attack_ms": 2.0, "release_ms": 50.0}),
            HighPassFilter(480, 1, 48000, {"enabled": True, "cutoff_hz": 80.0, "q": 0.707}),
            TransientRemoval(480, 1, 48000, {"enabled": True, "attack_ms": 1.0, "release_ms": 20.0, "threshold_ratio": 2.5, "rms_window_ms": 10.0, "max_attenuation_db": 18.0}),
            IRConvolutionFilter(480, 1, 48000, {"enabled": True, "mix": 1.0, "ir_file": ""}),
            VST3Filter(480, 1, 48000, {"enabled": True, "dry_wet": 1.0}),
        ]
        silent = np.zeros((480, 1), dtype=np.float32)

        for flt in filters:
            flt.wait_until_ready()
            flt.apply_settings({"enabled": False})
            assert flt._reset_gen == flt._reset_seen

            flt.apply_settings({"enabled": True})
            assert flt._reset_gen != flt._reset_seen

            flt.process(silent)
            assert flt._reset_gen == flt._reset_seen

        # Standalone check for RNNoise (1D and 2D)
        rnnoise = RNNoiseFilter(480, 1, 48000, {"enabled": False})
        rnnoise._lifecycle_state = FilterState.READY
        rnnoise.apply_settings({"enabled": True})
        assert rnnoise._reset_gen != rnnoise._reset_seen
        rnnoise.process(np.zeros((480,), dtype=np.float32))
        assert rnnoise._reset_gen == rnnoise._reset_seen
        rnnoise.process(np.zeros((480, 1), dtype=np.float32))


class TestDSPFilterProcessing:
    """Core audio transformation logic for filters."""

    def test_limiter_caps_peaks_below_threshold(self) -> None:
        lim = SoftLimiter(480, 1, 48000, {"enabled": True, "threshold": 0.5, "release_ms": 20.0})
        lim.wait_until_ready()
        loud = np.ones((480, 1), dtype=np.float32) * 2.0
        out, _ = lim.process(loud)
        assert np.max(np.abs(out)) <= 0.5001

    def test_noise_gate_attenuates_silence_passes_signal(self) -> None:
        gate = SmartNoiseGate(480, 1, 48000, {"enabled": True, "threshold_db": -30.0, "floor_db": -60.0, "attack_ms": 2.0, "hold_ms": 5.0, "release_ms": 20.0})
        gate.wait_until_ready()

        quiet = np.ones((480, 1), dtype=np.float32) * 0.001
        out_quiet, _ = gate.process(quiet)
        assert np.mean(np.abs(out_quiet)) < np.mean(np.abs(quiet))

        loud = np.ones((480, 1), dtype=np.float32) * 0.5
        out_loud = np.empty(0, dtype=np.float32)
        for _ in range(5):
            out_loud, _ = gate.process(loud)
        assert np.mean(np.abs(out_loud)) > 0.4

    def test_highpass_blocks_dc(self) -> None:
        hpf = HighPassFilter(480, 1, 48000, {"enabled": True, "cutoff_hz": 100.0, "q": 0.707})
        hpf.wait_until_ready()
        dc = np.ones((480, 1), dtype=np.float32) * 0.5
        out = np.empty(0, dtype=np.float32)
        for _ in range(10):
            out, _ = hpf.process(dc)
        assert abs(float(np.mean(out))) < 0.05

    def test_ir_convolution_dirac_reproduces_signal(self, tmp_path: Path) -> None:
        from pedalboard.io import AudioFile

        ir_file = tmp_path / "dirac.wav"
        dirac = np.zeros((1, 480), dtype=np.float32)
        dirac[0, 0] = 1.0
        with AudioFile(str(ir_file), "w", samplerate=48000, num_channels=1) as f:
            f.write(dirac)

        flt = IRConvolutionFilter(480, 1, 48000, settings={"enabled": True, "mix": 1.0, "ir_file": str(ir_file)})
        flt.wait_until_ready()

        frame = np.random.RandomState(42).randn(480).astype(np.float32) * 0.5
        out, _ = flt.process(frame)
        np.testing.assert_allclose(out, frame, atol=1e-4)

    def test_ir_convolution_invalid_file_fallback(self) -> None:
        flt = IRConvolutionFilter(480, 1, 48000, settings={"enabled": True, "mix": 1.0, "ir_file": "missing.wav"})
        flt.wait_until_ready(timeout=2.0)
        frame = np.ones(480, dtype=np.float32) * 0.3
        out, _ = flt.process(frame)
        np.testing.assert_array_equal(out, frame)
        assert flt.state == FilterState.FAILED or flt.last_error is not None

    def test_vst3_dry_wet_and_fault_isolation(self) -> None:
        flt = VST3Filter(480, 1, 48000, settings={"enabled": True, "dry_wet": 0.5})
        flt.wait_until_ready()

        # Without plugins loaded, filter passes audio untouched
        frame = np.ones((480, 1), dtype=np.float32) * 0.4
        out, _ = flt.process(frame)
        np.testing.assert_array_equal(out, frame[:, 0])

        # Fault isolation: plugin raising exception does not crash process()
        from dsp.filters.vst3 import VST3Runtime

        broken_plugin = MagicMock()
        broken_plugin.process.side_effect = RuntimeError("Plugin crashed")
        flt._rt = VST3Runtime(plugin=broken_plugin)

        out_safe, _ = flt.process(frame)
        np.testing.assert_array_equal(out_safe, frame[:, 0])

    def test_webrtc_filters_instantiation_and_process(self) -> None:
        from dsp.filters.webrtc import get_webrtc_binding

        binding = get_webrtc_binding()
        if binding is None:
            pytest.skip("WebRTC APM native library not available on platform")

        frame = np.zeros((480, 1), dtype=np.float32)
        aec = WebRTCAECFilter(480, 1, 48000, {"enabled": True, "enforce_high_pass": True, "stream_delay_ms": 0, "reference_device": ""})
        ns = WebRTCNoiseSuppressionFilter(480, 1, 48000, {"enabled": True, "level": "high", "analyze_linear_aec": False})
        agc = WebRTCAGCFilter(
            480,
            1,
            48000,
            {
                "enabled": True,
                "fixed_gain_db": 0.0,
                "adaptive_digital": True,
                "headroom_db": 5.0,
                "max_gain_db": 30.0,
                "initial_gain_db": 15.0,
                "max_gain_change_db_per_sec": 6.0,
                "max_output_noise_dbfs": -50.0,
            },
        )

        for f in (aec, ns, agc):
            f.warm_up()
            out, _ = f.process(frame)
            assert out.shape in ((480,), (480, 1))
            assert np.all(np.isfinite(out))
            f.release()


class TestDSPFilterBypassIdentity:
    """Disabled filters must guarantee bit-exact passthrough."""

    @pytest.mark.parametrize(
        "filter_cls,settings",
        [
            (HighPassFilter, {"enabled": False, "cutoff_hz": 100.0, "q": 0.707}),
            (SoftLimiter, {"enabled": False, "threshold": 0.5, "release_ms": 20.0}),
            (SmartNoiseGate, {"enabled": False, "threshold_db": -40.0, "floor_db": -60.0, "attack_ms": 5.0, "hold_ms": 50.0, "release_ms": 100.0}),
            (Compressor, {"enabled": False, "threshold_db": -20.0, "ratio": 4.0, "knee_width_db": 6.0, "makeup_gain_db": 0.0, "attack_ms": 5.0, "release_ms": 50.0, "rms_window_ms": 10.0}),
            (IRConvolutionFilter, {"enabled": False, "mix": 1.0, "ir_file": ""}),
            (VST3Filter, {"enabled": False, "dry_wet": 1.0}),
        ],
    )
    def test_filter_bypass_is_bit_exact(self, filter_cls: type, settings: dict[str, object]) -> None:
        flt = filter_cls(480, 1, 48000, settings=settings)
        frame = np.random.RandomState(42).randn(480).astype(np.float32)
        out, _ = flt.process(frame)
        np.testing.assert_array_equal(out, frame)


class TestNativeLibResolution(unittest.TestCase):
    """Verify bundled C/C++ native shared libraries resolve correctly."""

    def test_native_library_path_resolution(self) -> None:
        from dsp.native_lib import get_native_library_path

        for name in ("rnnoise", "df", "webrtc_audio_processing"):
            path = get_native_library_path(name)
            self.assertTrue(path.name.endswith((".dll", ".dylib", ".so")))


class TestVST3PathsAndSanitization(unittest.TestCase):
    """File path resolution and naming helpers."""

    def test_search_paths_include_bundled_and_user(self) -> None:
        paths = get_vst3_search_paths()
        self.assertIn(bundled_vst3_dir(), paths)
        self.assertIn(user_vst3_dir(), paths)

    def test_sanitize_vst3_name(self) -> None:
        self.assertEqual(sanitize_vst3_name("FabFilter Pro-Q 3.vst3"), "FabFilter Pro-Q 3.vst3")
        self.assertEqual(sanitize_vst3_name("Plugin:Special?*Name.vst3"), "PluginSpecialName.vst3")


class TestVST3ManagerCore(unittest.TestCase):
    """VST3Manager plugin lifecycle, cloning, and parameter snapshots."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(config_path=cfg_path)
        self.manager = VST3Manager(self.config, bus_id="default")

    def tearDown(self) -> None:
        self.manager.close()
        self.config.close()
        self.tmp_dir.cleanup()

    def test_parameter_snapshot_and_persistence(self) -> None:
        mock_param = MagicMock()
        mock_param.raw_value = 0.5
        mock_plugin = MagicMock()
        mock_plugin.gain = 0.75
        mock_plugin.parameters = {"gain": mock_param}

        inst_id = "vst3:item-1"
        with self.manager._plugins_lock:
            self.manager._canonical_plugins[inst_id] = mock_plugin

        params = self.manager.snapshot_parameters(mock_plugin)
        self.assertEqual(params, {"gain": 0.75})

        self.manager.persist_instance_parameters(inst_id)
        saved = self.config.get("buses", self.manager.bus_id, "dsp", "instances", inst_id, "parameters")
        self.assertEqual(saved, {"gain": 0.75})

    def test_channel_cloning_and_sync(self) -> None:
        canonical = MagicMock()
        canonical.raw_state = b"canonical_state_123"

        clone = MagicMock()
        clone.raw_state = b""

        mock_ch1_filter = MagicMock()

        inst_id = "vst3:test-clone"
        with self.manager._plugins_lock:
            self.manager._canonical_plugins[inst_id] = canonical
            self.manager._channel_plugins[inst_id] = {0: canonical, 1: clone}
            self.manager._registered_filters[inst_id] = {1: weakref.ref(mock_ch1_filter)}

        self.manager.sync_channel_plugins(inst_id)
        mock_ch1_filter.request_prepare.assert_called_once_with(force=True)
        self.assertEqual(clone.raw_state, b"")

    def test_release_instance_skips_live_filter_plugins_until_filter_release(self) -> None:
        live_plug = MagicMock()
        non_live_plug = MagicMock()
        inst_id = "vst3:live-inst"

        flt = VST3Filter(480, 1, 48000, settings={"enabled": False}, filter_key=inst_id, channel=0, vst3_manager=self.manager)
        from dsp.filters.vst3 import VST3Runtime

        flt._rt = VST3Runtime(plugin=live_plug, channels=1, frame_samples=480)
        with self.manager._plugins_lock:
            self.manager._canonical_plugins[inst_id] = live_plug
            self.manager._channel_plugins[inst_id] = {0: live_plug, 2: non_live_plug}
            self.manager._plugin_paths[inst_id] = "fake.vst3"

        self.manager.release_instance(inst_id)
        # Non-live cached clone released; live/retiring filter plugin NOT released yet
        non_live_plug.release.assert_called_once()
        live_plug.release.assert_not_called()

        # Off-thread filter release performs the single final plugin release
        flt.release()
        live_plug.release.assert_called_once()

    def test_vst3_dynamic_parameter_update_and_disabled_path_change(self) -> None:
        inst_id = "vst3:dyn-param"
        canon_plug = MagicMock()
        canon_plug.gain = 0.5
        clone_plug = MagicMock()
        mock_ch1 = MagicMock()
        mock_ch1.enabled = True

        flt = VST3Filter(
            480,
            1,
            48000,
            settings={"enabled": False, "path": "a.vst3"},
            filter_key=inst_id,
            channel=0,
            vst3_manager=self.manager,
        )
        flt._lifecycle_state = FilterState.READY
        with self.manager._plugins_lock:
            self.manager._canonical_plugins[inst_id] = canon_plug
            self.manager._channel_plugins[inst_id] = {0: canon_plug, 1: clone_plug}
            self.manager._registered_filters[inst_id][1] = weakref.ref(mock_ch1)

        flt.apply_settings({"parameters.gain": 0.9})
        self.assertEqual(flt.parameters["gain"], 0.9)
        self.assertEqual(canon_plug.gain, 0.9)
        mock_ch1.request_prepare.assert_called_once_with(force=True)

        # Changing path while disabled resets READY state to UNPREPARED
        flt.apply_settings({"path": "b.vst3"})
        self.assertEqual(flt.state, FilterState.UNPREPARED)
        flt.release()


class TestMultiBusVST3Isolation(unittest.TestCase):
    """Verify distinct audio buses maintain isolated plugin managers."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(config_path=cfg_path)
        self.mgr_a = VST3Manager(self.config, bus_id="default")
        self.mgr_b = VST3Manager(self.config, bus_id="chat")

    def tearDown(self) -> None:
        self.mgr_a.close()
        self.mgr_b.close()
        self.config.close()
        self.tmp_dir.cleanup()

    def test_buses_have_independent_manager_states(self) -> None:
        self.assertEqual(self.mgr_a.bus_id, "default")
        self.assertEqual(self.mgr_b.bus_id, "chat")

        plug_a = MagicMock()
        plug_b = MagicMock()

        inst_id = "vst3:shared-id"
        with self.mgr_a._plugins_lock:
            self.mgr_a._canonical_plugins[inst_id] = plug_a

        with self.mgr_b._plugins_lock:
            self.mgr_b._canonical_plugins[inst_id] = plug_b

        self.assertIs(self.mgr_a.get_canonical_plugin(inst_id), plug_a)
        self.assertIs(self.mgr_b.get_canonical_plugin(inst_id), plug_b)
        self.assertIsNot(self.mgr_a.get_canonical_plugin(inst_id), self.mgr_b.get_canonical_plugin(inst_id))


class TestNativeFilterBindings(unittest.TestCase):
    """Verify C-API contracts and runtime implementations for RNNoise, DeepFilter, and WebRTC APM."""

    def test_rnnoise_runtime_1d_and_2d_and_vad(self) -> None:
        from dsp.filters.rnnoise import RNNoiseRuntime, discover_models, resolve_model_path

        def mock_process(st, out_ptr, in_ptr):
            out_arr = np.ctypeslib.as_array(out_ptr, shape=(480,))
            in_arr = np.ctypeslib.as_array(in_ptr, shape=(480,))
            np.copyto(out_arr, in_arr * 0.9)
            return 0.85

        destroyed = []
        model_freed = []

        def mock_destroy(st):
            destroyed.append(st)

        def mock_model_free(m):
            model_freed.append(m)

        rt = RNNoiseRuntime(
            state=ctypes.c_void_p(0x1234),
            frame_samples=480,
            fn_process=mock_process,
            fn_destroy=mock_destroy,
            model=ctypes.c_void_p(0x5678),
            fn_model_free=mock_model_free,
            channels=1,
        )

        # 1D input
        frame_1d = np.ones(480, dtype=np.float32) * 0.5
        out_1d, prob = rt.process(frame_1d)
        self.assertEqual(out_1d.ndim, 1)
        self.assertEqual(out_1d.shape, (480,))
        self.assertAlmostEqual(prob, 0.85, places=4)
        self.assertAlmostEqual(float(out_1d[0]), 0.5 * 0.9, places=3)

        # 2D input (must not raise ValueError)
        frame_2d = np.ones((480, 1), dtype=np.float32) * 0.4
        out_2d, prob2 = rt.process(frame_2d)
        self.assertEqual(out_2d.ndim, 2)
        self.assertEqual(out_2d.shape, (480, 1))
        self.assertAlmostEqual(prob2, 0.85, places=4)

        # Reset zeroes internal buffers
        rt.reset()
        self.assertTrue(np.all(rt.pcm_in == 0.0))
        self.assertTrue(np.all(rt.pcm_out == 0.0))

        # Close frees both state and model in correct order
        rt.close()
        self.assertEqual(len(destroyed), 1)
        self.assertEqual(len(model_freed), 1)
        self.assertTrue(rt._closed)

        # Models discovery helpers
        models = discover_models()
        self.assertIsInstance(models, list)
        non_existent = resolve_model_path("non_existent_model_xyz")
        self.assertIsNone(non_existent)

    def test_deepfilter_runtime_1d_and_2d(self) -> None:
        from dsp.filters.deepfilter import DeepFilterParams, DeepFilterRuntime, discover_models, resolve_model_path

        mock_lib = MagicMock()
        mock_lib.df_process_frame.return_value = 12.5

        h = ctypes.c_void_p(0x9999)
        rt = DeepFilterRuntime(
            handle=h,
            frame_samples=480,
            lib=mock_lib,
            params=DeepFilterParams(atten_lim_db=80.0, post_filter_beta=0.02),
            channels=1,
        )

        # 1D input
        frame_1d = np.ones(480, dtype=np.float32) * 0.3
        out_1d, snr = rt.process(frame_1d)
        self.assertEqual(out_1d.ndim, 1)
        self.assertEqual(snr, 12.5)

        # 2D input (must not raise ValueError)
        frame_2d = np.ones((480, 1), dtype=np.float32) * 0.3
        out_2d, snr2 = rt.process(frame_2d)
        self.assertEqual(out_2d.ndim, 2)
        self.assertEqual(out_2d.shape, (480, 1))

        # Reset
        rt.reset()
        self.assertTrue(np.all(rt.pcm_in == 0.0))

        # Close
        rt.close()
        mock_lib.df_free.assert_called_once_with(h)

        # Models discovery helpers
        models = discover_models()
        self.assertIsInstance(models, list)
        non_existent = resolve_model_path("non_existent_model_xyz")
        self.assertIsNone(non_existent)

    def test_user_models_dir_under_app_data_dir(self) -> None:
        from utils.paths import app_data_dir, user_models_dir

        self.assertEqual(user_models_dir(), app_data_dir() / "models")

    def test_deepfilter_model_discovery_and_resolution(self) -> None:
        from dsp.filters.deepfilter import discover_models, resolve_model_path

        with tempfile.TemporaryDirectory() as tmp:
            user_models = Path(tmp) / "user_models"
            bundled_models = Path(tmp) / "bundled_models"
            user_df = user_models / "deepfilter"
            bundled_df = bundled_models / "deepfilter"
            user_df.mkdir(parents=True)
            bundled_df.mkdir(parents=True)

            (bundled_df / "DeepFilterNet3.tar.gz").write_bytes(b"bundled")
            (bundled_df / "DeepFilterNet3-LL.tar.gz").write_bytes(b"bundled-ll")
            (user_df / "DeepFilterNet3.tar.gz").write_bytes(b"user-override")
            (user_df / "DeepFilterNet4-Custom.tar.gz").write_bytes(b"user-custom")

            with (
                patch("dsp.filters.deepfilter.user_models_dir", return_value=user_models),
                patch("dsp.filters.deepfilter.bundled_models_dir", return_value=bundled_models),
            ):
                self.assertEqual(
                    discover_models(),
                    ["DeepFilterNet3", "DeepFilterNet3-LL", "DeepFilterNet4-Custom"],
                )
                self.assertEqual(
                    resolve_model_path("DeepFilterNet3"),
                    user_df / "DeepFilterNet3.tar.gz",
                )
                self.assertEqual(
                    resolve_model_path("DeepFilterNet3-LL"),
                    bundled_df / "DeepFilterNet3-LL.tar.gz",
                )
                self.assertIsNone(resolve_model_path("DeepFilterNet-Missing"))

    def test_import_ir_validates_copies_and_skips_in_place(self) -> None:
        from pedalboard.io import AudioFile

        from dsp.filters.ir_convolution import import_ir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            user_ir = root / "user_ir"
            external_dir = root / "external"
            external_dir.mkdir(parents=True)

            ir_src = external_dir / "room.wav"
            dirac = np.zeros((1, 480), dtype=np.float32)
            dirac[0, 0] = 1.0
            with AudioFile(str(ir_src), "w", samplerate=48000, num_channels=1) as f:
                f.write(dirac)

            bad_ir = external_dir / "silent.wav"
            with AudioFile(str(bad_ir), "w", samplerate=48000, num_channels=1) as f:
                f.write(np.zeros((1, 480), dtype=np.float32))

            with patch("dsp.filters.ir_convolution.user_ir_dir", return_value=user_ir):
                imported = import_ir(ir_src)
                self.assertEqual(imported, (user_ir / "room.wav").resolve())
                self.assertTrue(imported.is_file())

                # Importing a file already inside user_ir_dir() returns it in-place
                self.assertEqual(import_ir(imported), imported)

                # Duplicate external import without overwrite raises FileExistsError
                with self.assertRaises(FileExistsError):
                    import_ir(ir_src, overwrite=False)

                # Overwrite succeeds
                overwritten = import_ir(ir_src, overwrite=True)
                self.assertEqual(overwritten, imported)

                with self.assertRaises(FileNotFoundError):
                    import_ir(external_dir / "missing.wav")

                with self.assertRaises(ValueError):
                    import_ir(bad_ir)

    def test_webrtc_apm_structures_and_runtime(self) -> None:
        from dsp.filters.webrtc import (
            WapConfig,
            WapNoiseSuppressionLevel,
            WapStreamConfig,
            WebRTCAPMRuntime,
        )

        cfg = WapConfig()
        cfg.pipeline_maximum_internal_processing_rate = 48000
        cfg.pipeline_multi_channel_render = True
        cfg.pipeline_multi_channel_capture = False
        cfg.echo_canceller_enabled = True
        cfg.noise_suppression_enabled = True
        cfg.noise_suppression_level = WapNoiseSuppressionLevel.High

        self.assertEqual(cfg.pipeline_maximum_internal_processing_rate, 48000)
        self.assertTrue(cfg.echo_canceller_enabled)
        self.assertEqual(cfg.noise_suppression_level, WapNoiseSuppressionLevel.High)

        scfg = WapStreamConfig(48000, 1)
        self.assertEqual(scfg.sample_rate_hz, 48000)
        self.assertEqual(scfg.num_channels, 1)

        mock_binding = MagicMock()
        mock_binding.wap_process_stream_f32.return_value = 0
        mock_binding.wap_process_reverse_stream_f32.return_value = 0
        mock_binding.wap_set_stream_delay_ms.return_value = 0
        mock_binding.wap_set_capture_fixed_post_gain.return_value = 0

        h = ctypes.c_void_p(0x4321)
        rt = WebRTCAPMRuntime(
            binding=mock_binding,
            handle=h,
            frame_samples=480,
            channels=1,
            sample_rate=48000,
        )

        # 1D and 2D processing
        f1d = np.zeros(480, dtype=np.float32)
        out1, err1 = rt.process_stream(f1d)
        self.assertEqual(err1, 0)
        self.assertEqual(out1.ndim, 1)

        f2d = np.zeros((480, 1), dtype=np.float32)
        out2, err2 = rt.process_stream(f2d)
        self.assertEqual(err2, 0)
        self.assertEqual(out2.ndim, 2)

        # Helpers
        rt.set_delay_ms(25)
        mock_binding.wap_set_stream_delay_ms.assert_called_with(h, 25)

        rt.set_capture_fixed_post_gain(6.0)
        mock_binding.wap_set_capture_fixed_post_gain.assert_called_with(h, 6.0)

        rt.close()
        mock_binding.wap_destroy.assert_called_once_with(h)

    def test_spare_runtime_reenable_keeps_spare_and_triggers_reset(self) -> None:
        rnnoise = RNNoiseFilter(480, 1, 48000, {"enabled": True})
        try:
            spare_sentinel = MagicMock()
            active_sentinel = MagicMock()
            rnnoise._rt = active_sentinel
            rnnoise._pending_rt = active_sentinel
            rnnoise._consumed_pending_rt = active_sentinel
            rnnoise._lifecycle_state = FilterState.READY
            rnnoise._spare_mgr._spare_rt = spare_sentinel
            rnnoise._spare_mgr._spare_gen = 1
            rnnoise._spare_mgr._spare_consumed_gen = -1

            rnnoise.apply_settings({"enabled": False})
            # Disabling must preserve valid spare rather than destroying it
            self.assertTrue(rnnoise._spare_mgr.has_spare)

            rnnoise.apply_settings({"enabled": True})
            self.assertNotEqual(rnnoise._reset_gen, rnnoise._reset_seen)
        finally:
            rnnoise.release()


def test_ir_library_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dsp.filters.ir_convolution as ir_mod

    user_dir = tmp_path / "user_ir"
    bundled_dir = tmp_path / "bundled_ir"
    user_dir.mkdir()
    bundled_dir.mkdir()

    (user_dir / "Room.wav").write_bytes(b"RIFF")
    (user_dir / "notes.txt").write_text("ignore")
    (bundled_dir / "Studio.wav").write_bytes(b"RIFF")

    monkeypatch.setattr(ir_mod, "user_ir_dir", lambda: user_dir)
    monkeypatch.setattr(ir_mod, "bundled_ir_dir", lambda: bundled_dir)

    entries = ir_mod.list_ir_library()
    assert [(e.name, e.is_bundled) for e in entries] == [("Room", False), ("Studio", True)]

    renamed = ir_mod.rename_user_ir(user_dir / "Room.wav", "Warm Room")
    assert renamed.name == "Warm Room.wav"
    assert renamed.is_file()

    (user_dir / "Existing.wav").write_bytes(b"RIFF")
    with pytest.raises(FileExistsError):
        ir_mod.rename_user_ir(renamed, "Existing")

    with pytest.raises(PermissionError):
        ir_mod.rename_user_ir(bundled_dir / "Studio.wav", "Hacked")
    with pytest.raises(PermissionError):
        ir_mod.delete_user_ir(bundled_dir / "Studio.wav")

    ir_mod.delete_user_ir(renamed)
    assert not renamed.exists()


def test_vst3_library_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dsp.filters.vst3.manager as vst_mod

    user_dir = tmp_path / "user_vst3"
    bundled_dir = tmp_path / "bundled_vst3"
    user_dir.mkdir()
    bundled_dir.mkdir()

    user_file = user_dir / "Gate.vst3"
    user_file.write_bytes(b"vst3")
    user_bundle = user_dir / "Comp.vst3"
    (user_bundle / "Contents" / "x86_64-win").mkdir(parents=True)
    (user_bundle / "Contents" / "x86_64-win" / "Comp.vst3").write_bytes(b"bin")
    bundled_file = bundled_dir / "StockEQ.vst3"
    bundled_file.write_bytes(b"vst3")

    monkeypatch.setattr(vst_mod, "user_vst3_dir", lambda: user_dir)
    monkeypatch.setattr(vst_mod, "bundled_vst3_dir", lambda: bundled_dir)

    entries = vst_mod.list_vst3_library()
    assert [(e.name, e.is_bundled) for e in entries] == [
        ("Comp", False),
        ("Gate", False),
        ("StockEQ", True),
    ]

    renamed = vst_mod.rename_user_vst3(user_file, "Noise Gate")
    assert renamed.name == "Noise Gate.vst3"
    assert renamed.is_file()

    with pytest.raises(FileExistsError):
        vst_mod.rename_user_vst3(renamed, "Comp")

    with pytest.raises(PermissionError):
        vst_mod.rename_user_vst3(bundled_file, "Renamed")
    with pytest.raises(PermissionError):
        vst_mod.delete_user_vst3(bundled_file)

    vst_mod.delete_user_vst3(renamed)
    vst_mod.delete_user_vst3(user_bundle)
    assert not renamed.exists()
    assert not user_bundle.exists()
