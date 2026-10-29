"""Unit tests for DSP filters state lifecycles, configuration toggles, and JIT warm-up."""
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from dsp.base_filter import FilterState
from dsp.filters import (
    AutoGainControl,
    Compressor,
    DeEsser,
    HighPassFilter,
    SmartNoiseGate,
    SoftLimiter,
    TransientRemoval,
)
from dsp.filters.rnnoise import RNNoiseFilter
from dsp.pipeline import DSPPipeline
from utils.config import ConfigManager


class TestDSPFilterStateLifecycle(unittest.TestCase):
    """Verify that filters reset internal state upon enable/disable configuration toggles."""

    def test_agc_reset_on_toggle(self) -> None:
        settings = {
            "enabled": True,
            "target_db": -16.0,
            "max_gain_db": 12.0,
            "attack_ms": 10.0,
            "release_ms": 200.0,
            "noise_gate_floor_db": -80.0,
        }
        agc = AutoGainControl(480, 1, 48000, settings)
        agc.wait_until_ready()
        loud = np.ones((480, 1), dtype=np.float32) * 0.9
        for _ in range(5):
            agc.process(loud)
        self.assertNotEqual(agc._gain[0], 1.0)
        self.assertGreater(agc._rms_squared[0], 0.0)

        agc.configure("dsp.agc.enabled", False)
        self.assertEqual(agc._reset_gen, agc._reset_seen)

        agc._gain.fill(0.2)
        agc._rms_squared.fill(0.5)
        agc.configure("dsp.agc.enabled", True)
        self.assertNotEqual(agc._reset_gen, agc._reset_seen)

        silent = np.zeros((480, 1), dtype=np.float32)
        agc.process(silent)
        self.assertEqual(agc._reset_gen, agc._reset_seen)
        self.assertEqual(agc._gain[0], 1.0)
        self.assertEqual(agc._rms_squared[0], 0.0)

    def test_compressor_reset_on_toggle(self) -> None:
        settings = {
            "enabled": True,
            "threshold_db": -20.0,
            "ratio": 4.0,
            "knee_width_db": 6.0,
            "makeup_gain_db": 0.0,
            "attack_ms": 5.0,
            "release_ms": 50.0,
            "rms_window_ms": 10.0,
        }
        comp = Compressor(480, 1, 48000, settings)
        comp.wait_until_ready()
        loud = np.ones((480, 1), dtype=np.float32) * 0.9
        for _ in range(5):
            comp.process(loud)
        self.assertNotEqual(comp._gain[0], 1.0)

        comp.configure("dsp.compressor.enabled", False)
        self.assertEqual(comp._reset_gen, comp._reset_seen)

        comp._gain.fill(0.2)
        comp._rms_squared.fill(0.5)
        comp.configure("dsp.compressor.enabled", True)
        self.assertNotEqual(comp._reset_gen, comp._reset_seen)

        silent = np.zeros((480, 1), dtype=np.float32)
        comp.process(silent)
        self.assertEqual(comp._reset_gen, comp._reset_seen)
        self.assertEqual(comp._gain[0], 1.0)
        self.assertEqual(comp._rms_squared[0], 0.0)

    def test_limiter_reset_on_toggle(self) -> None:
        settings = {"enabled": True, "threshold": 0.5, "release_ms": 20.0}
        lim = SoftLimiter(480, 1, 48000, settings)
        lim.wait_until_ready()
        loud = np.ones((480, 1), dtype=np.float32) * 0.9
        lim.process(loud)
        self.assertLess(lim._gain[0], 1.0)

        lim.configure("dsp.limiter.enabled", False)
        self.assertEqual(lim._reset_gen, lim._reset_seen)

        lim._gain.fill(0.5)
        lim.configure("dsp.limiter.enabled", True)
        self.assertNotEqual(lim._reset_gen, lim._reset_seen)

        silent = np.zeros((480, 1), dtype=np.float32)
        lim.process(silent)
        self.assertEqual(lim._reset_gen, lim._reset_seen)
        self.assertEqual(lim._gain[0], 1.0)

    def test_noise_gate_reset_on_toggle(self) -> None:
        settings = {
            "enabled": True,
            "threshold_db": -40.0,
            "floor_db": -60.0,
            "attack_ms": 5.0,
            "hold_ms": 50.0,
            "release_ms": 100.0,
        }
        gate = SmartNoiseGate(480, 1, 48000, settings)
        gate.wait_until_ready()
        loud = np.ones((480, 1), dtype=np.float32) * 0.8
        gate.process(loud)
        self.assertGreater(gate._hold[0], 0)

        gate.configure("dsp.noise_gate.enabled", False)
        self.assertEqual(gate._reset_gen, gate._reset_seen)

        gate._hold.fill(100)
        gate._rms_squared.fill(0.5)
        gate.configure("dsp.noise_gate.enabled", True)
        self.assertNotEqual(gate._reset_gen, gate._reset_seen)

        silent = np.zeros((480, 1), dtype=np.float32)
        gate.process(silent)
        self.assertEqual(gate._reset_gen, gate._reset_seen)
        self.assertEqual(gate._hold[0], 0)
        self.assertEqual(gate._rms_squared[0], 0.0)
        self.assertEqual(gate._gain[0], gate._params.floor_gain)

    def test_deesser_reset_on_toggle(self) -> None:
        settings = {
            "enabled": True,
            "low_hz": 4000.0,
            "high_hz": 9000.0,
            "threshold_db": -30.0,
            "ratio": 3.0,
            "attack_ms": 2.0,
            "release_ms": 50.0,
        }
        de = DeEsser(480, 1, 48000, settings)
        de.wait_until_ready()
        de._z1.fill(0.5)
        de._z2.fill(0.3)
        de._band_power.fill(0.7)
        de._gain.fill(0.2)

        de.configure("dsp.deesser.enabled", False)
        self.assertEqual(de._reset_gen, de._reset_seen)

        de.configure("dsp.deesser.enabled", True)
        self.assertNotEqual(de._reset_gen, de._reset_seen)

        silent = np.zeros((480, 1), dtype=np.float32)
        de.process(silent)
        self.assertEqual(de._reset_gen, de._reset_seen)
        self.assertEqual(de._z1[0], 0.0)
        self.assertEqual(de._z2[0], 0.0)
        self.assertEqual(de._band_power[0], 0.0)
        self.assertEqual(de._gain[0], 1.0)

    def test_highpass_reset_on_toggle(self) -> None:
        settings = {"enabled": True, "cutoff_hz": 80.0, "q": 0.707}
        hp = HighPassFilter(480, 1, 48000, settings)
        hp.wait_until_ready()
        hp._z1.fill(0.5)
        hp._z2.fill(0.5)

        hp.configure("dsp.highpass.enabled", False)
        self.assertEqual(hp._reset_gen, hp._reset_seen)

        hp.configure("dsp.highpass.enabled", True)
        self.assertNotEqual(hp._reset_gen, hp._reset_seen)

        silent = np.zeros((480, 1), dtype=np.float32)
        hp.process(silent)
        self.assertEqual(hp._reset_gen, hp._reset_seen)
        self.assertEqual(hp._z1[0], 0.0)
        self.assertEqual(hp._z2[0], 0.0)

    def test_transient_removal_reset_on_toggle(self) -> None:
        settings = {
            "enabled": True,
            "attack_ms": 1.0,
            "release_ms": 20.0,
            "threshold_ratio": 2.5,
            "rms_window_ms": 10.0,
            "max_attenuation_db": 18.0,
        }
        tr = TransientRemoval(480, 1, 48000, settings)
        tr.wait_until_ready()
        tr._gain.fill(0.3)
        tr._rms_squared.fill(0.8)

        tr.configure("dsp.transient_removal.enabled", False)
        self.assertEqual(tr._reset_gen, tr._reset_seen)

        tr.configure("dsp.transient_removal.enabled", True)
        self.assertNotEqual(tr._reset_gen, tr._reset_seen)

        silent = np.zeros((480, 1), dtype=np.float32)
        tr.process(silent)
        self.assertEqual(tr._reset_gen, tr._reset_seen)
        self.assertEqual(tr._gain[0], 1.0)
        self.assertEqual(tr._rms_squared[0], 0.0)

    def test_vst3_host_reset_on_toggle(self) -> None:
        from dsp.filters.vst3_host import VST3HostFilter
        host = VST3HostFilter(480, 1, 48000, {"enabled": False, "dry_wet": 1.0})
        self.assertEqual(host._reset_gen, host._reset_seen)
        host.configure("dsp.vst3.enabled", True)
        self.assertNotEqual(host._reset_gen, host._reset_seen)
        silent = np.zeros((480, 1), dtype=np.float32)
        host.process(silent)
        self.assertEqual(host._reset_gen, host._reset_seen)

    def test_rnnoise_reset_on_toggle(self) -> None:
        rnnoise = RNNoiseFilter(480, {"enabled": False})
        rnnoise.state = FilterState.READY
        self.assertEqual(rnnoise._reset_gen, rnnoise._reset_seen)

        rnnoise.configure("dsp.rnnoise.enabled", True)
        self.assertNotEqual(rnnoise._reset_gen, rnnoise._reset_seen)
        rnnoise.process(np.zeros((480,), dtype=np.float32))
        self.assertEqual(rnnoise._reset_gen, rnnoise._reset_seen)


class TestDSPJITWarmUp(unittest.TestCase):
    """Verify pre-compilation (warm-up) of Numba JIT kernels."""

    def test_filters_warm_up_leaves_clean_state(self) -> None:
        settings_map = {
            HighPassFilter: {"enabled": False, "cutoff_hz": 80.0, "q": 0.707},
            TransientRemoval: {
                "enabled": False, "attack_ms": 1.0, "release_ms": 20.0,
                "threshold_ratio": 2.5, "rms_window_ms": 10.0, "max_attenuation_db": 18.0
            },
            SmartNoiseGate: {
                "enabled": False, "threshold_db": -40.0, "floor_db": -60.0,
                "attack_ms": 5.0, "hold_ms": 50.0, "release_ms": 100.0
            },
            DeEsser: {
                "enabled": False, "low_hz": 4000.0, "high_hz": 9000.0,
                "threshold_db": -30.0, "ratio": 3.0, "attack_ms": 2.0, "release_ms": 50.0
            },
            AutoGainControl: {
                "enabled": False, "target_db": -16.0, "max_gain_db": 12.0,
                "attack_ms": 10.0, "release_ms": 200.0, "noise_gate_floor_db": -80.0
            },
            Compressor: {
                "enabled": False, "threshold_db": -20.0, "ratio": 4.0, "knee_width_db": 6.0,
                "makeup_gain_db": 0.0, "attack_ms": 5.0, "release_ms": 50.0, "rms_window_ms": 10.0
            },
            SoftLimiter: {"enabled": False, "threshold": 0.9, "release_ms": 20.0},
        }

        for filter_cls, settings in settings_map.items():
            flt = filter_cls(480, 1, 48000, settings)
            self.assertTrue(hasattr(flt, "warm_up"), f"{filter_cls.__name__} missing warm_up")
            flt.warm_up()
            if hasattr(flt, "_gain"):
                if filter_cls is SmartNoiseGate:
                    self.assertEqual(flt._gain[0], flt._params.floor_gain)
                else:
                    self.assertEqual(flt._gain[0], 1.0)
            if hasattr(flt, "_rms_squared"):
                self.assertEqual(flt._rms_squared[0], 0.0)
            if hasattr(flt, "_z1"):
                self.assertEqual(flt._z1[0], 0.0)

    def test_pipeline_create_standard_initialization(self) -> None:
        config = ConfigManager.load()
        config.factory_reset()
        mock_rnnoise = MagicMock(spec=RNNoiseFilter)
        mock_rnnoise.reports_vad = True
        mock_rnnoise.enabled = False

        pipeline = DSPPipeline.create_standard(1, 48000, 480, config, mock_rnnoise)
        self.assertIsNotNone(pipeline)
        self.assertEqual(len(pipeline.filters), 15)

        config.close()


class TestDSPPipelineExecution(unittest.TestCase):
    """Verify DSPPipeline frame execution, VAD gate muting, and reconfiguration."""

    def test_pipeline_vad_gate_zeros_frame_in_place(self) -> None:
        """When speech probability falls below vad_threshold, pipeline zeros buffer in-place."""
        mock_filter = MagicMock()
        mock_filter.enabled = True
        mock_filter.reports_vad = True
        # Return processed audio + speech probability 0.2 (below threshold 0.5)
        audio = np.ones((480, 1), dtype=np.float32) * 0.8
        mock_filter.process.return_value = (audio, 0.2)

        pipeline = DSPPipeline([mock_filter], enabled=True, vad_gate_enabled=True, vad_threshold=0.5)
        frame = np.ones((480, 1), dtype=np.float32) * 0.8
        result, prob = pipeline.process(frame, apply_vad_gate=True)

        self.assertEqual(prob, 0.2)
        # Should be muted in-place to 0.0
        np.testing.assert_allclose(result, 0.0)

    def test_pipeline_vad_gate_passes_when_probability_above_threshold(self) -> None:
        """When speech probability is above vad_threshold, audio passes unmuted."""
        mock_filter = MagicMock()
        mock_filter.enabled = True
        mock_filter.reports_vad = True
        audio = np.ones((480, 1), dtype=np.float32) * 0.8
        mock_filter.process.return_value = (audio, 0.9)

        pipeline = DSPPipeline([mock_filter], enabled=True, vad_gate_enabled=True, vad_threshold=0.5)
        frame = np.ones((480, 1), dtype=np.float32) * 0.8
        result, prob = pipeline.process(frame, apply_vad_gate=True)

        self.assertEqual(prob, 0.9)
        np.testing.assert_allclose(result, 0.8)

    def test_pipeline_reconfigure_and_reset(self) -> None:
        """Verify dynamic parameter updating and state reset across child filters."""
        mock_filter = MagicMock()
        pipeline = DSPPipeline([mock_filter], enabled=True, vad_gate_enabled=False, vad_threshold=0.5)

        pipeline.configure("dsp.vad_gate_enabled", True)
        self.assertTrue(pipeline.vad_gate_enabled)

        pipeline.configure("dsp.vad_threshold", 0.75)
        self.assertEqual(pipeline.vad_threshold, 0.75)

        pipeline.reset()
        mock_filter.reset.assert_called_once()




class TestDSPMathVerification(unittest.TestCase):
    """Verify textbook DSP mathematical accuracy and stability for Numba filters."""

    def test_transient_removal_math(self) -> None:
        sr = 48000
        frame_len = 480
        settings = {
            "enabled": True,
            "attack_ms": 1.0,
            "release_ms": 20.0,
            "threshold_ratio": 3.0,
            "rms_window_ms": 20.0,
            "max_attenuation_db": 18.0,
        }
        flt = TransientRemoval(frame_len, 1, sr, settings)
        flt.wait_until_ready()

        # 1. Steady sine wave at -20 dBFS (amplitude = 0.1)
        amp = 10.0 ** (-20.0 / 20.0)
        t = np.arange(frame_len) / sr
        sine_frame = (amp * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32).reshape(-1, 1)

        # Feed steady sine frames to settle RMS
        for _ in range(15):
            out, _ = flt.process(sine_frame)

        # Gain should be at unity (1.0) without false triggering (no false attenuation)
        self.assertGreater(float(flt._gain[0]), 0.99)

        # 2. Impulsive click 8x above steady RMS (1 ms burst)
        click_frame = sine_frame.copy()
        click_frame[200:250, 0] = amp * 8.0
        out_click, _ = flt.process(click_frame)

        # Click burst must be attenuated
        self.assertLess(out_click.flat[240], click_frame.flat[240] * 0.7)

        # 3. Subsequent steady frames must quickly return to unity gain
        for _ in range(15):
            out_post, _ = flt.process(sine_frame)
        self.assertGreater(float(flt._gain[0]), 0.99)

    def test_deesser_math(self) -> None:
        sr = 48000
        frame_len = 480
        settings = {
            "enabled": True,
            "low_hz": 4000.0,
            "high_hz": 9000.0,
            "threshold_db": -24.0,
            "ratio": 4.0,
            "attack_ms": 1.0,
            "release_ms": 50.0,
        }
        flt = DeEsser(frame_len, 1, sr, settings)
        flt.wait_until_ready()

        t = np.arange(frame_len) / sr
        # Sibilant tone: 6.5 kHz above threshold (-12 dBFS)
        sibilant_amp = 10.0 ** (-12.0 / 20.0)
        sibilant = (sibilant_amp * np.sin(2.0 * np.pi * 6500.0 * t)).astype(np.float32).reshape(-1, 1)

        for _ in range(15):
            out_sib, _ = flt.process(sibilant)

        # Sibilant tone must be attenuated (gain < 1.0)
        self.assertLess(float(flt._gain[0]), 0.8)

        # Low voice tone: 300 Hz (-12 dBFS) should pass unattenuated (gain settles back to 1.0)
        low_tone = (sibilant_amp * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32).reshape(-1, 1)
        for _ in range(25):
            out_low, _ = flt.process(low_tone)

        self.assertGreater(float(flt._gain[0]), 0.99)

    def test_auto_gain_control_math(self) -> None:
        sr = 48000
        frame_len = 480
        settings = {
            "enabled": True,
            "target_db": -12.0,
            "max_gain_db": 18.0,
            "attack_ms": 5.0,
            "release_ms": 50.0,
            "freeze_floor_db": -65.0,
        }
        flt = AutoGainControl(frame_len, 1, sr, settings)
        flt.wait_until_ready()

        t = np.arange(frame_len) / sr
        # 1. -25 dBFS tone boosted toward -12 dBFS
        amp_25 = 10.0 ** (-25.0 / 20.0)
        tone_25 = (amp_25 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32).reshape(-1, 1)
        for _ in range(30):
            flt.process(tone_25)
        self.assertGreater(float(flt._gain[0]), 1.5)

        # 2. Silence at -75 dBFS (below -65 dBFS freeze_floor): gain freezes and does NOT boost silence toward max_gain
        flt_silent = AutoGainControl(frame_len, 1, sr, settings)
        flt_silent.wait_until_ready()
        amp_75 = 10.0 ** (-75.0 / 20.0)
        silence_frame = (amp_75 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32).reshape(-1, 1)
        for _ in range(30):
            flt_silent.process(silence_frame)
        self.assertAlmostEqual(float(flt_silent._gain[0]), 1.0, places=2)

        # 3. If gain was < 1.0 after a loud signal, during silence it recovers back to 1.0
        flt_silent._gain.fill(0.35)
        for _ in range(50):
            flt_silent.process(silence_frame)
        self.assertAlmostEqual(float(flt_silent._gain[0]), 1.0, places=2)

    def test_smart_noise_gate_math(self) -> None:
        sr = 48000
        frame_len = 480
        settings = {
            "enabled": True,
            "threshold_db": -35.0,
            "floor_db": -40.0,
            "attack_ms": 2.0,
            "hold_ms": 10.0,
            "release_ms": 50.0,
        }
        flt = SmartNoiseGate(frame_len, 1, sr, settings)
        flt.wait_until_ready()

        t = np.arange(frame_len) / sr
        # 100 Hz tone above threshold at -20 dBFS
        amp = 10.0 ** (-20.0 / 20.0)
        tone_100hz = (amp * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32).reshape(-1, 1)

        # Process multiple continuous frames
        gains = []
        for _ in range(20):
            out, _ = flt.process(tone_100hz)
            gains.append(float(flt._gain[0]))

        # Gate must stay open smoothly without chattering across zero crossings
        self.assertAlmostEqual(gains[-1], 1.0, places=2)
        for g in gains[5:]:
            self.assertGreater(g, 0.95)


if __name__ == "__main__":
    unittest.main()
