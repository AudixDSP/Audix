"""Unit tests for VST3HostFilter DSP core, zero-allocation invariants, and VST3Manager."""
from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from dsp.filters.vst3_host import VST3HostFilter, VST3PluginInstance
from dsp.pipeline import DSPPipeline
from core.vst3_manager import VST3Manager, VST3Item
from utils.config import ConfigManager


class DummyPlugin:
    """Mock plugin for testing DSP mathematical processing and lifecycle."""

    def __init__(self, multiplier: float = 2.0) -> None:
        self.multiplier = multiplier
        self.reset_called = False
        self.release_called = False
        self.last_reset_arg = None

    def process(self, input_array: np.ndarray, sample_rate: float, reset: bool = False) -> np.ndarray:
        self.last_reset_arg = reset
        return input_array * self.multiplier

    def reset(self) -> None:
        self.reset_called = True

    def release(self) -> None:
        self.release_called = True


class FailingPlugin:
    """Plugin that simulates an internal native crash or exception."""

    def process(self, input_array: np.ndarray, sample_rate: float, reset: bool = False) -> np.ndarray:
        raise RuntimeError("Native C++ DSP processing failure")


class TestVST3HostFilterProcessing(unittest.TestCase):
    """Verify DSP processing, mathematical dry/wet blending, and zero allocations (§1.1, §7.4)."""

    def setUp(self) -> None:
        self.frame_samples = 480
        self.channels = 1
        self.sample_rate = 48000
        self.filter = VST3HostFilter(self.frame_samples, self.channels, self.sample_rate, {"enabled": True})

    def test_bit_exact_passthrough_when_empty_or_disabled(self) -> None:
        frame = np.linspace(-0.5, 0.5, self.frame_samples, dtype=np.float32)

        # 1. Default disabled filter (no settings passed -> enabled=False)
        default_filter = VST3HostFilter(self.frame_samples, self.channels, self.sample_rate)
        self.assertFalse(default_filter.enabled)
        out, vad = default_filter.process(frame)
        np.testing.assert_array_equal(out, frame)
        self.assertEqual(vad, 0.0)

        # 2. Disabled filter with active plugin
        dummy = DummyPlugin(multiplier=3.0)
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=1.0, plugin=dummy)
        self.filter.set_plugins([inst])
        self.filter.enabled = False

        out, _ = self.filter.process(frame)
        np.testing.assert_array_equal(out, frame)

    def test_zero_allocation_in_process_loop(self) -> None:
        """Verify that steady-state processing operates on pre-allocated buffers (§7.4)."""
        frame = np.ones((self.frame_samples,), dtype=np.float32) * 0.1
        dummy = DummyPlugin(multiplier=1.5)
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=1.0, plugin=dummy)
        self.filter.set_plugins([inst])

        # Buffer identity before processing
        pre_output_ptr = self.filter._output.__array_interface__["data"][0]
        pre_dry_ptr = self.filter._dry_buffer.__array_interface__["data"][0]
        pre_plugin_in_ptr = self.filter._plugin_input.__array_interface__["data"][0]

        # Execute multiple iterations (simulating 100ms of real-time audio)
        for _ in range(10):
            out, _ = self.filter.process(frame)

        post_output_ptr = self.filter._output.__array_interface__["data"][0]
        post_dry_ptr = self.filter._dry_buffer.__array_interface__["data"][0]
        post_plugin_in_ptr = self.filter._plugin_input.__array_interface__["data"][0]

        self.assertEqual(pre_output_ptr, post_output_ptr, "Output buffer was reallocated!")
        self.assertEqual(pre_dry_ptr, post_dry_ptr, "Dry buffer was reallocated!")
        self.assertEqual(pre_plugin_in_ptr, post_plugin_in_ptr, "Plugin input buffer was reallocated!")

    def test_mathematical_dry_wet_blending(self) -> None:
        frame = np.ones((self.frame_samples,), dtype=np.float32) * 0.4
        dummy = DummyPlugin(multiplier=2.0)  # Wet would be 0.8
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=1.0, plugin=dummy)
        self.filter.set_plugins([inst])

        # 100% Wet
        self.filter.dry_wet = 1.0
        out_wet, _ = self.filter.process(frame)
        np.testing.assert_allclose(out_wet, 0.8, atol=1e-6)

        # 100% Dry
        self.filter.dry_wet = 0.0
        out_dry, _ = self.filter.process(frame)
        np.testing.assert_allclose(out_dry, 0.4, atol=1e-6)

        # 50% Mix: 0.5 * 0.8 + 0.5 * 0.4 = 0.4 + 0.2 = 0.6
        self.filter.dry_wet = 0.5
        out_half, _ = self.filter.process(frame)
        np.testing.assert_allclose(out_half, 0.6, atol=1e-6)

    def test_per_plugin_dry_wet(self) -> None:
        frame = np.ones((self.frame_samples,), dtype=np.float32) * 0.5
        dummy = DummyPlugin(multiplier=3.0)  # Fully wet: 1.5
        # Per-plugin mix 50%: 0.5 * 1.5 + 0.5 * 0.5 = 0.75 + 0.25 = 1.0
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=0.5, plugin=dummy)
        self.filter.set_plugins([inst])
        self.filter.dry_wet = 1.0  # Master wet 100%

        out, _ = self.filter.process(frame)
        np.testing.assert_allclose(out, 1.0, atol=1e-6)

    def test_stereo_multichannel_processing(self) -> None:
        stereo_filter = VST3HostFilter(self.frame_samples, 2, self.sample_rate, {"enabled": True})
        frame = np.ones((self.frame_samples, 2), dtype=np.float32)
        frame[:, 0] = 0.2
        frame[:, 1] = 0.4

        dummy = DummyPlugin(multiplier=2.0)
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=1.0, plugin=dummy)
        stereo_filter.set_plugins([inst])

        out, _ = stereo_filter.process(frame)
        self.assertEqual(out.shape, (self.frame_samples, 2))
        np.testing.assert_allclose(out[:, 0], 0.4, atol=1e-6)
        np.testing.assert_allclose(out[:, 1], 0.8, atol=1e-6)

    def test_fault_isolation_on_plugin_exception(self) -> None:
        """Verify that misbehaving external plugins do not break the audio thread (§7.4)."""
        frame = np.ones((self.frame_samples,), dtype=np.float32) * 0.3
        failing = FailingPlugin()
        inst = VST3PluginInstance("1", "fail.vst3", "Failing", enabled=True, dry_wet=1.0, plugin=failing)
        self.filter.set_plugins([inst])

        # Should safely catch exception and return uncorrupted dry frame
        out, _ = self.filter.process(frame)
        np.testing.assert_array_equal(out, frame)

    def test_lifecycle_reset_release_warm_up_and_configure(self) -> None:
        dummy = DummyPlugin(multiplier=2.0)
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=1.0, plugin=dummy)
        self.filter.set_plugins([inst])

        self.filter.warm_up()
        self.filter.reset()
        self.assertTrue(dummy.reset_called)

        self.filter.configure("dsp.vst3.enabled", False)
        self.assertFalse(self.filter.enabled)
        self.filter.configure("dsp.vst3.dry_wet", 0.75)
        self.assertAlmostEqual(self.filter.dry_wet, 0.75)

        self.filter.release()
        self.assertTrue(dummy.release_called)
        self.assertEqual(len(self.filter.plugins), 0)


class TestVST3Manager(unittest.TestCase):
    """Verify asynchronous lazy loading, rack mutations, and GUI management."""

    def setUp(self) -> None:
        self.config = ConfigManager.load()
        self.manager = VST3Manager(self.config)

    def test_manager_filter_synchronization_cow(self) -> None:
        flt = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        self.assertEqual(len(flt.plugins), 0)

        # Manually add an item to test atomic sync
        dummy = DummyPlugin()
        item = VST3Item(
            item_id="test-1",
            path="test.vst3",
            name="TestPlugin",
            enabled=True,
            dry_wet=0.8,
            plugin=dummy,
        )
        with self.manager._lock:
            self.manager._items.append(item)
            self.manager._sync_filters_locked()

        self.assertEqual(len(flt.plugins), 1)
        self.assertEqual(flt.plugins[0].name, "TestPlugin")
        self.assertAlmostEqual(flt.plugins[0].dry_wet, 0.8)

        # Test toggle enable
        self.manager.set_plugin_enabled("test-1", False)
        self.assertFalse(flt.plugins[0].enabled)

        # Test remove plugin
        self.manager.remove_plugin("test-1")
        self.assertEqual(len(flt.plugins), 0)

    def test_open_and_close_gui_coordination(self) -> None:
        dummy_editor_plugin = MagicMock()
        dummy_editor_plugin.show_editor = MagicMock()

        item = VST3Item(
            item_id="gui-plugin",
            path="gui.vst3",
            name="GUIPlugin",
            plugin=dummy_editor_plugin,
            has_editor=True,
        )
        with self.manager._lock:
            self.manager._items.append(item)
            self.manager._sync_filters_locked()

        # Mock show_editor to verify it's called
        def mock_show(event):
            self.assertTrue(self.manager.is_editor_open("gui-plugin"))
            # Simulating user or background closing the window
            event.set()

        dummy_editor_plugin.show_editor.side_effect = mock_show

        closed_callback = MagicMock()
        success, msg = self.manager.open_plugin_editor("gui-plugin", on_close=closed_callback)
        self.assertTrue(success)
        closed_callback.assert_called_once()
        self.assertFalse(self.manager.is_editor_open())

    def test_scan_standard_paths_callable(self) -> None:
        paths = self.manager.scan_standard_paths()
        self.assertIsInstance(paths, list)


class TestPipelineIntegration(unittest.TestCase):
    """Verify VST3HostFilter placement in DSPPipeline (§7.1, §7.3)."""

    def test_vst3_filter_slot_in_pipeline(self) -> None:
        config = ConfigManager.load()
        mock_rnnoise = MagicMock()
        pipeline = DSPPipeline.create_standard(1, 48000, 480, config, mock_rnnoise)

        # Find VST3HostFilter in pipeline filters
        vst_filters = [f for f in pipeline.filters if isinstance(f, VST3HostFilter)]
        self.assertEqual(len(vst_filters), 1, "VST3HostFilter must be present in the pipeline!")

        # Verify placement: right after IRConvolution (which is after RNNoise) and before DeEsser
        vst_idx = pipeline.filters.index(vst_filters[0])
        self.assertEqual(vst_idx, 5)
        self.assertEqual(pipeline.filters[3], mock_rnnoise)
        self.assertEqual(pipeline.filters[4].__class__.__name__, "IRConvolutionFilter")
        self.assertEqual(pipeline.filters[6].__class__.__name__, "DeEsser")
        config.close()

    def test_pipeline_process_with_vst3_node(self) -> None:
        config = ConfigManager.load()
        mock_rnnoise = MagicMock()
        mock_rnnoise.process.return_value = (np.ones((480, 1), dtype=np.float32) * 0.2, 0.0)
        mock_rnnoise.reports_vad = False

        dummy = DummyPlugin(multiplier=1.0)
        custom_vst = VST3HostFilter(480, 1, 48000, {"enabled": True})
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=1.0, plugin=dummy)
        custom_vst.set_plugins([inst])

        pipeline = DSPPipeline.create_standard(1, 48000, 480, config, mock_rnnoise, vst3_filter=custom_vst)

        frame = np.ones((480, 1), dtype=np.float32) * 0.2
        out, _ = pipeline.process(frame)
        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 480)
        config.close()


class TestDSPCoreCardIntegration(unittest.TestCase):
    """Verify DSP Core card ordering and dual entry point integration (§12)."""

    def test_dsp_core_card_order(self) -> None:
        from ui.widgets.dsp_rack import DSPCore
        from ui.widgets.filter_cards import IRConvolutionCard, RNNoiseCard, VST3HostCard, DeEsserCard

        card_classes = DSPCore._CARD_CLASSES
        self.assertIn(VST3HostCard, card_classes)
        self.assertIn(IRConvolutionCard, card_classes)

        vst_idx = card_classes.index(VST3HostCard)
        self.assertEqual(vst_idx, 5)
        self.assertEqual(card_classes[3], RNNoiseCard)
        self.assertEqual(card_classes[4], IRConvolutionCard)
        self.assertEqual(card_classes[6], DeEsserCard)

    def test_vst3_manager_master_bypass_and_sync(self) -> None:
        config = ConfigManager.load()
        manager = VST3Manager(config)
        flt = manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)

        # Default state must be bypassed (§7.1)
        self.assertFalse(flt.enabled)
        self.assertFalse(manager.master_enabled)

        # Master bypass sync
        manager.set_master_enabled(True)
        self.assertTrue(flt.enabled)
        self.assertTrue(manager.master_enabled)

        manager.set_master_enabled(False)
        self.assertFalse(flt.enabled)
        self.assertFalse(manager.master_enabled)

        # Master dry/wet sync
        manager.set_master_dry_wet(0.42)
        self.assertAlmostEqual(flt.dry_wet, 0.42)
        self.assertAlmostEqual(manager.master_dry_wet, 0.42)


if __name__ == "__main__":
    unittest.main()
