"""Unit tests for microphone input gain isolation from background audio."""
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from core.engine import AudioEngine
from utils.config import ConfigManager


class TestInputGain(unittest.TestCase):
    def setUp(self):
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 1,
        }
        self.engine = AudioEngine(self.stream_config, self.config)

    def tearDown(self):
        self.engine.stop()
        self.config.factory_reset()
        self.config.close()

    def test_input_gain_initial_value_and_step(self):
        self.assertEqual(self.engine.input_gain, 1.0)
        self.assertEqual(self.engine.input_gain_step, 0.01)

    def test_adjust_input_gain(self):
        self.engine.adjust_input_gain(1.0)
        self.assertEqual(self.engine.input_gain, 2.0)
        self.assertEqual(self.config.get("buses", self.engine.bus_id, "engine", "input_gain"), 2.0)

        # Test clamping at max
        self.engine.adjust_input_gain(20.0)
        self.assertEqual(self.engine.input_gain, 2.0)

        # Test clamping at min
        self.engine.adjust_input_gain(-50.0)
        self.assertEqual(self.engine.input_gain, 0.0)

    def test_input_gain_config_subscription(self):
        self.config.set(f"buses.{self.engine.bus_id}.engine.input_gain", 3.5)
        self.assertEqual(self.engine.input_gain, 3.5)

    def test_input_gain_applied_before_background_audio_mono(self):
        # Set mic input gain to 2.0
        self.engine.input_gain = 2.0
        self.engine.last_input_gain = 2.0

        # Mock pipeline and background audio
        processed_frame = np.ones(480, dtype=np.float32) * 0.1
        self.engine._pipelines[0].process = MagicMock(return_value=(processed_frame, None))

        mix_into_called_with = []

        def mock_mix_into(output, mono, *args, **kwargs):
            # Capture the audio frame received by background audio
            mix_into_called_with.append(output.copy())
            # Add background audio sample (0.5)
            output += 0.5

        self.engine._background_audio.mix_into = MagicMock(side_effect=mock_mix_into)

        chunk = np.ones((480, 1), dtype=np.float32)
        self.engine._process_mono(chunk, 480)

        self.assertEqual(len(mix_into_called_with), 1)
        # Processed mic signal was 0.1, with input_gain 2.0 it should be 0.2 before background mix
        np.testing.assert_allclose(mix_into_called_with[0], 0.2, rtol=1e-5)

    def test_input_gain_applied_before_background_audio_multi(self):
        stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 2,
            "out_channels": 2,
        }
        engine_multi = AudioEngine(stream_config, self.config)
        try:
            engine_multi.input_gain = 3.0
            engine_multi.last_input_gain = 3.0

            for p in engine_multi._pipelines:
                p.process = MagicMock(return_value=(np.ones(480, dtype=np.float32) * 0.1, None))

            mix_into_called_with = []

            def mock_mix_into(output, mono, *args, **kwargs):
                mix_into_called_with.append(output.copy())

            engine_multi._background_audio.mix_into = MagicMock(side_effect=mock_mix_into)

            chunk = np.ones((480, 2), dtype=np.float32)
            engine_multi._process_multi(chunk, 480)

            self.assertEqual(len(mix_into_called_with), 1)
            # 0.1 * 3.0 = 0.3 across all channels
            np.testing.assert_allclose(mix_into_called_with[0], 0.3, rtol=1e-5)
        finally:
            engine_multi.stop()

    def test_force_mono_with_multichannel_input(self):
        stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 2,
            "out_channels": 2,
        }
        engine_multi = AudioEngine(stream_config, self.config)
        try:
            engine_multi.force_mono = True
            chunk = np.ones((480, 2), dtype=np.float32)
            chunk[:, 0] = 0.4
            chunk[:, 1] = 0.8
            # Should average channels (0.4 + 0.8)/2 = 0.6 using _mono_convert without raising AttributeError
            engine_multi._process_mono(chunk, 480)
            self.assertEqual(engine_multi._mono_accum_length, 0)
        finally:
            engine_multi.stop()

    def test_input_gain_ramp_on_gain_change(self):
        self.engine.last_input_gain = 1.0
        self.engine.input_gain = 3.0

        buffer = np.ones(480, dtype=np.float32)
        self.engine._apply_input_gain(buffer, mono=True)

        # First sample should be close to old gain 1.0, last sample should be new gain 3.0
        self.assertAlmostEqual(buffer[0], 1.0, places=4)
        self.assertAlmostEqual(buffer[-1], 3.0, places=4)
        self.assertEqual(self.engine.last_input_gain, 3.0)

        # Next call with unchanged gain should apply flat multiply
        buffer2 = np.ones(480, dtype=np.float32)
        self.engine._apply_input_gain(buffer2, mono=True)
        np.testing.assert_allclose(buffer2, 3.0, rtol=1e-5)

    def test_output_callback_only_clips(self):
        # Primed engine plays queued data through output_callback (jitter buffer)
        self.engine._out_primed = True
        # Put non-zero data into output_queue
        out_frame = np.ones((480, 1), dtype=np.float32) * 1.5
        reserved = self.engine.output_queue.reserve_write()
        reserved[:480, :] = out_frame
        self.engine.output_queue.commit_write(480)

        outdata = np.zeros((480, 1), dtype=np.float32)
        self.engine.output_callback(outdata, 480, None, None)

        # Should be clipped to 1.0 (output_clip_max) without applying gain scaling in Tier-1
        np.testing.assert_allclose(outdata, 1.0, rtol=1e-5)

    def test_raw_input_gain_applied_before_dsp_pipeline(self):
        self.engine.raw_input_gain = 2.5
        self.engine.last_raw_input_gain = 2.5

        pipeline_input_frames = []

        def mock_process(frame, apply_vad_gate=True):
            pipeline_input_frames.append(frame.copy())
            return frame.copy(), None

        self.engine._pipelines[0].process = MagicMock(side_effect=mock_process)

        # Feed 0.2 amplitude raw mono chunk
        chunk = np.ones((480, 1), dtype=np.float32) * 0.2
        self.engine._process_mono(chunk, 480)

        self.assertEqual(len(pipeline_input_frames), 1)
        # Raw input 0.2 scaled by raw_input_gain 2.5 should arrive at pipeline as 0.5
        np.testing.assert_allclose(pipeline_input_frames[0], 0.5, rtol=1e-5)

    def test_adjust_raw_input_gain(self):
        self.engine.adjust_raw_input_gain(0.5)
        self.assertEqual(self.engine.raw_input_gain, 1.5)
        self.assertEqual(self.config.get("buses", self.engine.bus_id, "engine", "raw_input_gain"), 1.5)

        # Clamping at max
        self.engine.adjust_raw_input_gain(20.0)
        self.assertEqual(self.engine.raw_input_gain, 2.0)

        # Clamping at min
        self.engine.adjust_raw_input_gain(-50.0)
        self.assertEqual(self.engine.raw_input_gain, 0.0)

    def test_raw_input_gain_ramp_on_change(self):
        self.engine.last_raw_input_gain = 1.0
        self.engine.raw_input_gain = 3.0

        buffer = np.ones(480, dtype=np.float32)
        self.engine._apply_raw_input_gain(buffer, mono=True)

        self.assertAlmostEqual(buffer[0], 1.0, places=4)
        self.assertAlmostEqual(buffer[-1], 3.0, places=4)
        self.assertEqual(self.engine.last_raw_input_gain, 3.0)

    def test_adjust_output_gain(self):
        self.engine.adjust_output_gain(0.5)
        self.assertEqual(self.engine.output_gain, 1.5)
        self.assertEqual(self.config.get("buses", self.engine.bus_id, "engine", "output_gain"), 1.5)
        # input_gain must remain unchanged
        self.assertEqual(self.engine.input_gain, 1.0)

    def test_output_gain_ramp_on_gain_change(self):
        self.engine.last_output_gain = 1.0
        self.engine.output_gain = 3.0

        buffer = np.ones(480, dtype=np.float32)
        self.engine._apply_output_gain(buffer, mono=True)

        self.assertAlmostEqual(buffer[0], 1.0, places=4)
        self.assertAlmostEqual(buffer[-1], 3.0, places=4)
        self.assertEqual(self.engine.last_output_gain, 3.0)

        buffer2 = np.ones(480, dtype=np.float32)
        self.engine._apply_output_gain(buffer2, mono=True)
        np.testing.assert_allclose(buffer2, 3.0, rtol=1e-5)

    def test_output_gain_applied_after_background_audio_mono(self):
        self.engine.output_gain = 2.0
        self.engine.last_output_gain = 2.0

        processed_frame = np.ones(480, dtype=np.float32) * 0.1
        self.engine._pipelines[0].process = MagicMock(return_value=(processed_frame, None))

        def mock_mix_into(output, mono, *args, **kwargs):
            output += 0.4

        self.engine._background_audio.mix_into = MagicMock(side_effect=mock_mix_into)

        chunk = np.ones((480, 1), dtype=np.float32)
        self.engine._process_mono(chunk, 480)

        # In _process_mono, (0.1 mic + 0.4 bg) * 2.0 output_gain = 1.0
        out_frame, rows = self.engine.output_queue.get_nowait()
        self.assertEqual(rows, 480)
        np.testing.assert_allclose(out_frame[:rows, 0], 1.0, rtol=1e-5)

    def test_mic_muted_silences_input_without_modifying_gain_values(self):
        self.engine.input_gain = 1.5
        self.engine.last_input_gain = 1.5
        self.config.set("engine.mic_muted", True)
        self.assertTrue(self.engine.mic_muted)
        self.assertEqual(self.engine.input_gain, 1.5)

        buffer = np.ones(480, dtype=np.float32)
        self.engine._apply_input_gain(buffer, mono=True)
        # Muted state should ramp to 0.0
        self.assertEqual(self.engine.last_input_gain, 0.0)

        buffer2 = np.ones(480, dtype=np.float32)
        self.engine._apply_input_gain(buffer2, mono=True)
        np.testing.assert_allclose(buffer2, 0.0, rtol=1e-5)
        # input_gain setting is preserved
        self.assertEqual(self.engine.input_gain, 1.5)


if __name__ == "__main__":
    unittest.main()
