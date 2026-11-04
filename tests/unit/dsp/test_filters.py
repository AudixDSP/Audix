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

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest

from dsp.base_filter import FilterState, PreallocatedFrameFilter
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
    WebRTCTransientFilter,
)
from dsp.filters.vst3 import (
    get_bundled_vst3_dir,
    get_user_vst3_dir,
    get_vst3_search_paths,
    sanitize_vst3_name,
)
from utils.config import ConfigManager


class TestDSPFilterStateLifecycle:
    """Verify that all filters reset internal state upon enable/disable configuration toggles."""

    def test_all_filters_reset_generation_on_toggle(self) -> None:
        """Every filter must increment reset_gen on enable toggle and clear it upon process()."""
        filters = [
            AutoGainControl(480, 1, 48000, {"enabled": True, "target_db": -16.0, "max_gain_db": 12.0, "attack_ms": 10.0, "release_ms": 200.0, "noise_gate_floor_db": -80.0}),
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
            flt.configure(f"dsp.{flt.filter_key}.enabled", False)
            assert flt._reset_gen == flt._reset_seen

            flt.configure(f"dsp.{flt.filter_key}.enabled", True)
            assert flt._reset_gen != flt._reset_seen

            flt.process(silent)
            assert flt._reset_gen == flt._reset_seen

        # Standalone check for RNNoise
        rnnoise = RNNoiseFilter(480, {"enabled": False})
        rnnoise.state = FilterState.READY
        rnnoise.configure("dsp.rnnoise.enabled", True)
        assert rnnoise._reset_gen != rnnoise._reset_seen
        rnnoise.process(np.zeros((480,), dtype=np.float32))
        assert rnnoise._reset_gen == rnnoise._reset_seen


class TestDSPFilterProcessing:
    """Core audio transformation logic for filters."""

    def test_limiter_caps_peaks_below_threshold(self) -> None:
        lim = SoftLimiter(480, 1, 48000, {"enabled": True, "threshold": 0.5, "release_ms": 20.0})
        lim.wait_until_ready()
        loud = np.ones((480, 1), dtype=np.float32) * 2.0
        out, _ = lim.process(loud)
        assert np.max(np.abs(out)) <= 0.5001

    def test_noise_gate_attenuates_silence_passes_signal(self) -> None:
        gate = SmartNoiseGate(
            480, 1, 48000,
            {"enabled": True, "threshold_db": -30.0, "floor_db": -60.0, "attack_ms": 2.0, "hold_ms": 5.0, "release_ms": 20.0}
        )
        gate.wait_until_ready()

        quiet = np.ones((480, 1), dtype=np.float32) * 0.001
        out_quiet, _ = gate.process(quiet)
        assert np.mean(np.abs(out_quiet)) < np.mean(np.abs(quiet))

        loud = np.ones((480, 1), dtype=np.float32) * 0.5
        for _ in range(5):
            out_loud, _ = gate.process(loud)
        assert np.mean(np.abs(out_loud)) > 0.4

    def test_highpass_blocks_dc(self) -> None:
        hpf = HighPassFilter(480, 1, 48000, {"enabled": True, "cutoff_hz": 100.0, "q": 0.707})
        hpf.wait_until_ready()
        dc = np.ones((480, 1), dtype=np.float32) * 0.5
        for _ in range(10):
            out, _ = hpf.process(dc)
        assert abs(float(np.mean(out))) < 0.05

    def test_ir_convolution_dirac_reproduces_signal(self, tmp_path: Path) -> None:
        import soundfile as sf
        ir_file = tmp_path / "dirac.wav"
        dirac = np.zeros((480, 1), dtype=np.float32)
        dirac[0, 0] = 1.0
        sf.write(str(ir_file), dirac, 48000)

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
        aec = WebRTCAECFilter(480, 1, 48000, {"enabled": True, "enforce_high_pass": True, "stream_delay_ms": 0, "reference_device": ""})
        ns = WebRTCNoiseSuppressionFilter(480, 1, 48000, {"enabled": True, "level": "high", "analyze_linear_aec": False})
        agc = WebRTCAGCFilter(480, 1, 48000, {
            "enabled": True, "fixed_gain_db": 0.0, "adaptive_digital": True,
            "headroom_db": 5.0, "max_gain_db": 30.0, "initial_gain_db": 15.0,
            "max_gain_change_db_per_sec": 6.0, "max_output_noise_dbfs": -50.0
        })
        trans = WebRTCTransientFilter(480, 1, 48000, {
            "enabled": True, "sensitivity": 0.8, "max_attenuation_db": 18.0,
            "attack_ms": 1.0, "release_ms": 40.0
        })

        frame = np.zeros((480, 1), dtype=np.float32)
        for f in (aec, ns, agc, trans):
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
    def test_filter_bypass_is_bit_exact(self, filter_cls: type, settings: dict) -> None:
        flt = filter_cls(480, 1, 48000, settings=settings)
        frame = np.random.RandomState(42).randn(480).astype(np.float32)
        out, _ = flt.process(frame)
        np.testing.assert_array_equal(out, frame)


class TestNativeLibResolution(unittest.TestCase):
    """Verify bundled C/C++ native shared libraries resolve correctly."""

    def test_native_library_path_resolution(self) -> None:
        from dsp.native_lib import get_native_library_path
        for name in ("rnnoise", "df", "deepfilter", "webrtc_audio_processing"):
            path = get_native_library_path(name)
            self.assertTrue(path.name.endswith((".dll", ".dylib", ".so")))


class TestVST3PathsAndSanitization(unittest.TestCase):
    """File path resolution and naming helpers."""

    def test_search_paths_include_bundled_and_user(self) -> None:
        paths = get_vst3_search_paths()
        self.assertIn(get_bundled_vst3_dir(), paths)
        self.assertIn(get_user_vst3_dir(), paths)

    def test_sanitize_vst3_name(self) -> None:
        self.assertEqual(sanitize_vst3_name("FabFilter Pro-Q 3.vst3"), "FabFilter Pro-Q 3.vst3")
        self.assertEqual(sanitize_vst3_name("Plugin:Special?*Name.vst3"), "PluginSpecialName.vst3")


class TestVST3ManagerCore(unittest.TestCase):
    """VST3Manager plugin lifecycle, cloning, and parameter snapshots."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(path=cfg_path)
        self.manager = VST3Manager(self.config, bus_id="default")

    def tearDown(self) -> None:
        self.manager.close()
        self.config.close()
        self.tmp_dir.cleanup()

    def test_parameter_snapshot_and_persistence(self) -> None:
        mock_param = MagicMock()
        mock_param.value = 0.75
        mock_plugin = MagicMock()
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

        inst_id = "vst3:test-clone"
        with self.manager._plugins_lock:
            self.manager._canonical_plugins[inst_id] = canonical
            self.manager._channel_plugins[inst_id] = {0: canonical, 1: clone}

        self.manager.sync_channel_plugins(inst_id)
        self.assertEqual(clone.raw_state, b"canonical_state_123")


class TestMultiBusVST3Isolation(unittest.TestCase):
    """Verify distinct audio buses maintain isolated plugin managers."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(path=cfg_path)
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

