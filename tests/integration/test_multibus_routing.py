"""Integration test suite for Audix multi-bus architecture without audio hardware.

Verifies two AudioEngines (bus_1 mono input, bus_2 stereo input) sharing one
BackgroundAudioController and one ConfigManager across:
(a) DSP chain differentiation between buses;
(b) Dynamic runtime chain reordering on bus_2 without affecting bus_1;
(c) Global mic_muted master mute vs. independent bus_1 input_gain;
(d) Background audio targeted routing and real-time advance rate;
(e) Bus deletion and engine stop isolating surviving bus workers;
(f) Global factory_reset preserving Tier-2 worker thread liveliness.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from core.auxiliary.controller import BackgroundAudioController
from core.engine import AudioEngine
from utils.config import ConfigManager
from utils.paths import bundled_root
from utils.preset_manager import PresetManager


class TestMultiBusIntegration(unittest.TestCase):
    """Integration tests for multi-bus routing, isolation, and lifecycle."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)
        self.config.factory_reset()

        self.bus_2_id = self.config.add_bus("Aux Bus")

        # Shared BackgroundAudioController across both engines
        self.device_mgr = MagicMock()
        self.bg_controller = BackgroundAudioController(target_rate=48000, channels=2, config=self.config)

        # Bus 1: mono input (1 channel), stereo output (2 channels)
        self.stream_cfg_bus1 = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }

        # Bus 2: stereo input (2 channels), stereo output (2 channels)
        self.stream_cfg_bus2 = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 2,
            "out_channels": 2,
        }

        self.engine_1 = AudioEngine(
            self.stream_cfg_bus1,
            self.config,
            device_manager=self.device_mgr,
            background_audio=self.bg_controller,
            bus_id="bus_1",
        )
        self.engine_2 = AudioEngine(
            self.stream_cfg_bus2,
            self.config,
            device_manager=self.device_mgr,
            background_audio=self.bg_controller,
            bus_id=self.bus_2_id,
        )

        # Attach fake hardware stream objects
        self.fake_stream_1 = MagicMock()
        self.fake_stream_2 = MagicMock()
        self.engine_1.replace_input_stream(self.fake_stream_1)
        self.engine_2.replace_input_stream(self.fake_stream_2)

    def tearDown(self) -> None:
        if hasattr(self, "engine_2") and self.engine_2.running.is_set():
            self.engine_2.stop()
        if hasattr(self, "engine_1") and self.engine_1.running.is_set():
            self.engine_1.stop()
        if hasattr(self, "bg_controller"):
            self.bg_controller.close()
        if hasattr(self, "config"):
            self.config.close()
        if hasattr(self, "temp_dir") and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _process_frame(self, engine: AudioEngine, block: np.ndarray, timeout: float = 1.0) -> np.ndarray:
        """Feed a block into engine.input_callback and read output from output_queue."""
        engine.input_callback(block, 480, None, 0)
        slot, valid = engine.output_queue.get(timeout=timeout)
        return slot[:valid, :].copy()

    def _warm_up_engine(self, engine: AudioEngine, block: np.ndarray, count: int = 3) -> np.ndarray:
        """Feed several frames to settle any filter crossfades or ramps."""
        out: np.ndarray = block
        for _ in range(count):
            res = self._process_frame(engine, block)
            if res is not None:
                out = res
        return out

    def test_a_different_chains_different_outputs(self) -> None:
        """(a) different chains on the two buses give different outputs for the same input."""
        for p in self.engine_1._pipelines:
            p.warm_up(wait=True)
        for p in self.engine_2._pipelines:
            p.warm_up(wait=True)

        # Enable HighPassFilter on Bus 1 with cutoff 1000 Hz
        self.config.set("buses.bus_1.dsp.chain", ["highpass"])
        self.config.set("buses.bus_1.dsp.highpass.cutoff_hz", 1000.0)
        self.config.set("buses.bus_1.dsp.highpass.enabled", True)
        for p in self.engine_1._pipelines:
            p.filters_by_id["highpass"].warm_up()

        # Bus 2 keeps HighPassFilter disabled (pass-through)
        self.config.set(f"buses.{self.bus_2_id}.dsp.highpass.enabled", False)

        # Identical 100 Hz sinusoidal test tone
        t = np.arange(480, dtype=np.float32) / 48000.0
        sig = np.sin(2.0 * np.pi * 100.0 * t, dtype=np.float32)
        block_mono = sig[:, np.newaxis]
        block_stereo = np.column_stack([sig, sig])

        # Settle filters
        self._warm_up_engine(self.engine_1, block_mono, count=3)
        self._warm_up_engine(self.engine_2, block_stereo, count=3)

        out_1 = self._process_frame(self.engine_1, block_mono)
        out_2 = self._process_frame(self.engine_2, block_stereo)

        # Bus 1's highpass heavily attenuates 100 Hz (< 0.1), while Bus 2 passes it (~1.0)
        self.assertLess(float(np.max(np.abs(out_1))), 0.1)
        self.assertAlmostEqual(float(np.max(np.abs(out_2))), 1.0, places=2)
        self.assertGreater(float(np.max(np.abs(out_1 - out_2))), 0.8)

    def test_b_runtime_chain_reordering_changes_only_bus_2(self) -> None:
        """(b) reordering bus_2's chain at runtime (set buses.bus_2.dsp.chain) changes only bus_2's output and never raises."""
        for p in self.engine_1._pipelines:
            p.warm_up(wait=True)
        for p in self.engine_2._pipelines:
            p.warm_up(wait=True)

        # Configure Bus 2 with both HighPassFilter and SoftLimiter active
        self.config.set(f"buses.{self.bus_2_id}.dsp.highpass.cutoff_hz", 2000.0)
        self.config.set(f"buses.{self.bus_2_id}.dsp.highpass.enabled", True)
        self.config.set(f"buses.{self.bus_2_id}.dsp.limiter.threshold", 0.2)
        self.config.set(f"buses.{self.bus_2_id}.dsp.limiter.enabled", True)
        for p in self.engine_2._pipelines:
            p.filters_by_id["highpass"].warm_up()
            p.filters_by_id["limiter"].warm_up()

        # Initial chain order on Bus 2: [highpass, limiter]
        self.config.set(f"buses.{self.bus_2_id}.dsp.chain", ["highpass", "limiter"])

        t = np.arange(480, dtype=np.float32) / 48000.0
        sig = (0.9 * np.sin(2.0 * np.pi * 100.0 * t) + 0.1 * np.sin(2.0 * np.pi * 3000.0 * t)).astype(np.float32)
        block_mono = sig[:, np.newaxis]
        block_stereo = np.column_stack([sig, sig])

        self._warm_up_engine(self.engine_1, block_mono, count=3)
        self._warm_up_engine(self.engine_2, block_stereo, count=3)

        out_1_before = self._process_frame(self.engine_1, block_mono)
        out_2_before = self._process_frame(self.engine_2, block_stereo)

        # Reorder Bus 2 chain at runtime: [limiter, highpass]. Must never raise.
        try:
            self.config.set(f"buses.{self.bus_2_id}.dsp.chain", ["limiter", "highpass"])
        except Exception as exc:
            self.fail(f"Reordering bus_2 chain raised an exception: {exc}")

        # Settle
        self._warm_up_engine(self.engine_2, block_stereo, count=2)

        out_1_after = self._process_frame(self.engine_1, block_mono)
        out_2_after = self._process_frame(self.engine_2, block_stereo)

        # Bus 2 output changed due to the non-linear limiter / highpass reordering
        diff_bus_2 = float(np.max(np.abs(out_2_before - out_2_after)))
        self.assertGreater(diff_bus_2, 0.05)

        # Bus 1 output is completely unchanged
        np.testing.assert_allclose(out_1_before, out_1_after, rtol=1e-5, atol=1e-5)

    def test_c_master_mute_silences_both_and_input_gain_affects_only_bus_1(self) -> None:
        """(c) engine.mic_muted silences both buses while input_gain on bus_1 changes only bus_1."""
        t = np.arange(480, dtype=np.float32) / 48000.0
        sig = np.sin(2.0 * np.pi * 440.0 * t, dtype=np.float32) * 0.8
        block_mono = sig[:, np.newaxis]
        block_stereo = np.column_stack([sig, sig])

        self._warm_up_engine(self.engine_1, block_mono, count=2)
        self._warm_up_engine(self.engine_2, block_stereo, count=2)

        baseline_1 = self._process_frame(self.engine_1, block_mono)
        baseline_2 = self._process_frame(self.engine_2, block_stereo)
        self.assertGreater(float(np.max(np.abs(baseline_1))), 0.5)
        self.assertGreater(float(np.max(np.abs(baseline_2))), 0.5)

        # Master mute: affects both buses
        self.config.set("engine.mic_muted", True)
        self._warm_up_engine(self.engine_1, block_mono, count=2)
        self._warm_up_engine(self.engine_2, block_stereo, count=2)

        muted_1 = self._process_frame(self.engine_1, block_mono)
        muted_2 = self._process_frame(self.engine_2, block_stereo)

        np.testing.assert_allclose(muted_1, 0.0, atol=1e-5)
        np.testing.assert_allclose(muted_2, 0.0, atol=1e-5)

        # Unmute
        self.config.set("engine.mic_muted", False)
        self._warm_up_engine(self.engine_1, block_mono, count=2)
        self._warm_up_engine(self.engine_2, block_stereo, count=2)

        # Modify input_gain on Bus 1 only (set to 0.5)
        self.config.set("buses.bus_1.engine.input_gain", 0.5)
        self._warm_up_engine(self.engine_1, block_mono, count=2)

        gained_1 = self._process_frame(self.engine_1, block_mono)
        gained_2 = self._process_frame(self.engine_2, block_stereo)

        # Bus 1 is attenuated by 0.5
        np.testing.assert_allclose(gained_1, 0.5 * baseline_1, rtol=1e-4, atol=1e-4)

        # Bus 2 is unaffected
        np.testing.assert_allclose(gained_2, baseline_2, rtol=1e-4, atol=1e-4)

    def test_d_music_targeted_to_bus_2_audible_only_on_bus_2_and_advances_realtime(self) -> None:
        """(d) music targeted to bus_2 only is audible only on bus_2 and its position advances at exactly real-time rate."""
        num_samples = 48000 * 5  # 5 seconds
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test_music.wav"
            pcm = (np.ones((num_samples, 2), dtype=np.float32) * 0.4 * 32767.0).astype(np.int16)
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(pcm.tobytes())

            # Route media_player ONLY to bus_2 via AudioRoutingMatrix
            self.bg_controller.routing_matrix.set_cell("media_player", self.bus_2_id, enabled=True, volume=1.0, ducking=False)
            self.assertTrue(self.bg_controller.is_bus_targeted(self.bus_2_id))
            self.assertFalse(self.bg_controller.is_bus_targeted("bus_1"))

            # Enqueue and start playback via public API
            self.bg_controller.enqueue_file(wav_path, play_when_ready=True)
            deadline = time.monotonic() + 3.0
            while (not self.bg_controller.file_source.is_playing or self.bg_controller.file_source.active_audio is None) and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(self.bg_controller.file_source.is_playing)
            self.assertIsNotNone(self.bg_controller.file_source.active_audio)

            # Measure real-time advance of playback position
            time.sleep(0.05)
            p0 = self.bg_controller.file_source.position
            t0 = time.monotonic()
            time.sleep(0.15)
            p1 = self.bg_controller.file_source.position
            t1 = time.monotonic()

            dt = t1 - t0
            dp = p1 - p0
            rate = dp / dt
            # Real-time advance rate is ~48000 samples/sec
            self.assertAlmostEqual(rate, 48000.0, delta=6000.0)

            # Feed silent microphone blocks to both engines
            silent_mono = np.zeros((480, 1), dtype=np.float32)
            silent_stereo = np.zeros((480, 2), dtype=np.float32)

            out_1 = self._process_frame(self.engine_1, silent_mono)
            out_2 = self._process_frame(self.engine_2, silent_stereo)

            # Music is inaudible on Bus 1 (silence remains 0.0)
            np.testing.assert_allclose(out_1, 0.0, atol=1e-5)

            # Music is audible on Bus 2
            self.assertGreater(float(np.max(np.abs(out_2))), 0.2)
            self.bg_controller.file_source.stop()
            self.bg_controller.file_source.clear_playlist()

    def test_e_deleting_bus_2_leaves_bus_1_running_with_worker_alive(self) -> None:
        """(e) deleting bus_2 (config.delete_bus then engine.stop) leaves bus_1 running with its worker alive."""
        self.assertTrue(self.engine_1.worker.is_alive())
        self.assertTrue(self.engine_2.worker.is_alive())

        # Delete bus_2 and stop engine_2
        self.config.delete_bus(self.bus_2_id)
        self.engine_2.stop()

        self.assertFalse(self.engine_2.worker.is_alive())

        # Bus 1 worker remains alive and responsive
        self.assertTrue(self.engine_1.worker.is_alive())
        self.assertTrue(self.engine_1.running.is_set())

        block_mono = np.ones((480, 1), dtype=np.float32) * 0.3
        out_1 = self._process_frame(self.engine_1, block_mono)
        self.assertEqual(out_1.shape, (480, 2))
        np.testing.assert_allclose(out_1, 0.3, rtol=1e-4, atol=1e-4)

    def test_f_factory_reset_keeps_both_workers_alive(self) -> None:
        """(f) factory_reset keeps both workers alive."""
        self.assertTrue(self.engine_1.worker.is_alive())
        self.assertTrue(self.engine_2.worker.is_alive())

        self.config.factory_reset()
        time.sleep(0.05)

        self.assertTrue(self.engine_1.worker.is_alive())
        self.assertTrue(self.engine_2.worker.is_alive())

        block_mono = np.ones((480, 1), dtype=np.float32) * 0.2
        block_stereo = np.ones((480, 2), dtype=np.float32) * 0.2

        out_1 = self._process_frame(self.engine_1, block_mono)
        out_2 = self._process_frame(self.engine_2, block_stereo)

        self.assertEqual(out_1.shape, (480, 2))
        self.assertEqual(out_2.shape, (480, 2))


class TestAppContextIntegration(unittest.TestCase):
    """Test AppContext composition root, dependency wiring, and shutdown ordering."""

    def test_app_context_wiring_and_shutdown(self) -> None:
        from core.app_context import AppContext

        mock_cfg = MagicMock()
        mock_dm = MagicMock()
        mock_rm = MagicMock()
        mock_bg = MagicMock()
        mock_st = MagicMock()

        close_calls = []
        mock_bg.close.side_effect = lambda: close_calls.append("bg")
        mock_rm.close.side_effect = lambda: close_calls.append("rm")
        mock_st.close.side_effect = lambda: (_ for _ in ()).throw(RuntimeError("sidetone err"))
        mock_dm.close.side_effect = lambda: close_calls.append("dm")
        mock_cfg.close.side_effect = lambda: close_calls.append("cfg")

        ctx = AppContext(
            config=mock_cfg,
            device_manager=mock_dm,
            routing_matrix=mock_rm,
            background_audio=mock_bg,
            sidetone_monitor=mock_st,
        )

        self.assertIs(ctx.config, mock_cfg)
        self.assertIs(ctx.device_manager, mock_dm)
        self.assertIs(ctx.routing_matrix, mock_rm)
        self.assertIs(ctx.background_audio, mock_bg)
        self.assertIs(ctx.sidetone_monitor, mock_st)

        # Must not raise despite sidetone throwing
        ctx.close()
        self.assertIn("bg", close_calls)
        self.assertIn("rm", close_calls)
        self.assertIn("dm", close_calls)
        self.assertIn("cfg", close_calls)
        mock_st.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
