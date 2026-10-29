"""Unit tests for VST3HostFilter DSP core, zero-allocation invariants, and VST3Manager."""
from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

from dsp.filters.vst3_host import VST3HostFilter, VST3PluginInstance, release_plugin
from dsp.pipeline import DSPPipeline
from core.vst3_manager import (
    CloneRequest,
    LoadRequest,
    VST3Item,
    VST3Manager,
    delete_user_vst3,
    get_bundled_vst3_dir,
    get_user_vst3_dir,
    get_vst3_search_paths,
    import_vst3,
    is_bundled_vst3,
    is_user_vst3,
    resolve_vst3_path,
    sanitize_vst3_name,
    validate_vst3_path,
)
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
        self.filter = VST3HostFilter(self.frame_samples, self.channels, self.sample_rate, {"enabled": True, "dry_wet": 1.0})

    def test_bit_exact_passthrough_when_empty_or_disabled(self) -> None:
        frame = np.linspace(-0.5, 0.5, self.frame_samples, dtype=np.float32)

        # 1. Default disabled filter (enabled=False)
        default_filter = VST3HostFilter(self.frame_samples, self.channels, self.sample_rate, {"enabled": False, "dry_wet": 1.0})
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
        stereo_filter = VST3HostFilter(self.frame_samples, 2, self.sample_rate, {"enabled": True, "dry_wet": 1.0})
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
        self.filter.process(np.zeros(480, dtype=np.float32))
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

    def tearDown(self) -> None:
        if hasattr(self, "config") and self.config:
            self.config.close()

    def test_get_user_vst3_dir_and_search_paths(self) -> None:
        user_dir = get_user_vst3_dir(create=False)
        self.assertIsInstance(user_dir, Path)
        self.assertEqual(user_dir.name, "vst3")

        search_paths = get_vst3_search_paths()
        self.assertIn(user_dir, search_paths)

    def test_resolve_vst3_path_and_stem_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            test_vst = tmp_path / "MyReverb.vst3"
            test_vst.touch()

            # Absolute resolution
            resolved = resolve_vst3_path(test_vst)
            self.assertEqual(resolved, test_vst)

            # Non-existent
            self.assertIsNone(resolve_vst3_path("NonExistentPlugin_XYZ.vst3"))

            # Patch get_vst3_search_paths to test search path resolution
            with patch("core.vst3_manager.get_vst3_search_paths", return_value=[tmp_path]):
                resolved_rel = resolve_vst3_path("MyReverb.vst3")
                self.assertEqual(resolved_rel, test_vst)

                resolved_stem = resolve_vst3_path("myreverb")
                self.assertEqual(resolved_stem, test_vst)

    def test_validate_vst3_path(self) -> None:
        self.assertFalse(validate_vst3_path(None)[0])
        self.assertFalse(validate_vst3_path("")[0])
        self.assertFalse(validate_vst3_path("fake_non_existent.vst3")[0])

        with tempfile.NamedTemporaryFile(suffix=".txt") as tmp_txt:
            ok, err = validate_vst3_path(tmp_txt.name)
            self.assertFalse(ok)
            self.assertIn(".vst3 extension", err or "")

        with tempfile.NamedTemporaryFile(suffix=".vst3") as tmp_vst:
            ok, err = validate_vst3_path(tmp_vst.name)
            self.assertTrue(ok)
            self.assertIsNone(err)

    def test_import_and_delete_user_vst3(self) -> None:
        with tempfile.TemporaryDirectory() as user_tmp:
            user_dir = Path(user_tmp)
            with patch("core.vst3_manager.get_user_vst3_dir", return_value=user_dir), \
                 patch("core.vst3_manager.get_vst3_search_paths", return_value=[user_dir]):

                # 1. Import single file
                with tempfile.TemporaryDirectory() as src_dir:
                    src_file = Path(src_dir) / "TestDelay.vst3"
                    src_file.write_text("dummy")

                    dest = import_vst3(src_file)
                    self.assertTrue(dest.exists())
                    self.assertTrue(is_user_vst3(dest))
                    self.assertTrue(is_user_vst3("TestDelay.vst3"))

                    # Cannot re-import without overwrite
                    with self.assertRaises(FileExistsError):
                        import_vst3(src_file, overwrite=False)

                    # Delete user vst3
                    self.assertTrue(delete_user_vst3("TestDelay.vst3"))
                    self.assertFalse(dest.exists())

                # 2. Import bundle directory
                with tempfile.TemporaryDirectory() as src_bundle_dir:
                    bundle_src = Path(src_bundle_dir) / "BundlePlugin.vst3"
                    bundle_src.mkdir()
                    (bundle_src / "plugin.bin").write_text("bin")

                    dest_bundle = import_vst3(bundle_src)
                    self.assertTrue(dest_bundle.is_dir())
                    self.assertTrue((dest_bundle / "plugin.bin").exists())
                    self.assertTrue(is_user_vst3(dest_bundle))

                    self.assertTrue(delete_user_vst3("BundlePlugin.vst3"))
                    self.assertFalse(dest_bundle.exists())

    def test_get_bundled_vst3_dir_and_is_bundled(self) -> None:
        bundled = get_bundled_vst3_dir()
        self.assertIsInstance(bundled, Path)
        self.assertTrue(bundled.name.endswith("vst3"))

        with tempfile.TemporaryDirectory() as bundled_tmp:
            bundled_dir = Path(bundled_tmp)
            with patch("core.vst3_manager.get_bundled_vst3_dir", return_value=bundled_dir), \
                 patch("core.vst3_manager.get_vst3_search_paths", return_value=[bundled_dir]):
                test_file = bundled_dir / "FactoryChorus.vst3"
                test_file.touch()
                self.assertTrue(is_bundled_vst3(test_file))
                self.assertTrue(is_bundled_vst3("FactoryChorus.vst3"))
                self.assertFalse(is_user_vst3(test_file))

    def test_sanitize_vst3_name(self) -> None:
        self.assertEqual(sanitize_vst3_name('My:Cool/Plugin*Name?'), "MyCoolPluginName")
        self.assertEqual(sanitize_vst3_name('   Extra   Spaces   '), "Extra Spaces")
        self.assertEqual(sanitize_vst3_name(''), "Untitled Plugin")
        self.assertEqual(sanitize_vst3_name(':::***???'), "Untitled Plugin")

    def test_rack_persistence_in_config(self) -> None:
        dummy = DummyPlugin()
        item = VST3Item(
            item_id="persist-1",
            path="persist.vst3",
            name="PersistPlugin",
            enabled=True,
            dry_wet=0.75,
            plugin=dummy,
        )
        with self.manager._lock:
            self.manager._items.append(item)
            self.manager._sync_filters_locked()

        self.manager.set_plugin_enabled("persist-1", False)
        saved = self.config.get("buses", self.manager.bus_id, "dsp", "vst3", "plugins")
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["path"], "persist.vst3")
        self.assertFalse(saved[0]["enabled"])
        self.assertAlmostEqual(saved[0]["dry_wet"], 0.75)

        self.manager.set_plugin_dry_wet("persist-1", 0.4)
        saved = self.config.get("buses", self.manager.bus_id, "dsp", "vst3", "plugins")
        self.assertAlmostEqual(saved[0]["dry_wet"], 0.4)

        self.manager.remove_plugin("persist-1")
        saved = self.config.get("buses", self.manager.bus_id, "dsp", "vst3", "plugins")
        self.assertEqual(len(saved), 0)

    def test_snapshot_parameters_exception_handling_in_save_rack_config(self) -> None:
        """Verify _save_rack_config completes safely when plugin parameters raise RuntimeError."""
        mock_plugin = MagicMock()
        mock_params = MagicMock()
        mock_params.items.side_effect = RuntimeError("corrupt param")
        mock_plugin.parameters = mock_params
        mock_plugin.name = "CorruptPlugin"

        item = VST3Item(
            item_id="corrupt-1",
            path="corrupt.vst3",
            name="CorruptPlugin",
            enabled=True,
            dry_wet=1.0,
            plugin=mock_plugin,
        )
        with self.manager._lock:
            self.manager._items.append(item)

        # Calling _save_rack_config must not raise NameError or abort
        self.manager._save_rack_config()

        saved = self.config.get("buses", self.manager.bus_id, "dsp", "vst3", "plugins")
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["path"], "corrupt.vst3")
        self.assertEqual(saved[0]["parameters"], {})

    def test_manager_restores_saved_plugins_from_config(self) -> None:
        mock_config = MagicMock()
        mock_config.get.return_value = {
            "enabled": True,
            "dry_wet": 0.9,
            "plugins": [
                {"path": "SavedEffect.vst3", "name": "SavedEffect", "enabled": False, "dry_wet": 0.5}
            ],
        }
        mgr = VST3Manager(mock_config)
        self.assertTrue(mgr.master_enabled)
        self.assertAlmostEqual(mgr.master_dry_wet, 0.9)
        # Should have enqueued the item in load queue
        self.assertFalse(mgr._load_queue.empty())
        task = mgr._load_queue.get()
        self.assertEqual(task[0], "SavedEffect.vst3")
        self.assertFalse(task[2])  # saved enabled
        self.assertAlmostEqual(task[3], 0.5)  # saved dry_wet

    def test_vst3_manager_master_bypass_and_sync(self) -> None:
        flt = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)

        # Default state must be bypassed (§7.1)
        self.assertFalse(flt.enabled)
        self.assertFalse(self.manager.master_enabled)

        # Master bypass sync
        self.manager.set_master_enabled(True)
        self.assertTrue(flt.enabled)
        self.assertTrue(self.manager.master_enabled)

        self.manager.set_master_enabled(False)
        self.assertFalse(flt.enabled)
        self.assertFalse(self.manager.master_enabled)

        # Master dry/wet sync
        self.manager.set_master_dry_wet(0.42)
        self.assertAlmostEqual(flt.dry_wet, 0.42)
        self.assertAlmostEqual(self.manager.master_dry_wet, 0.42)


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
        self.assertEqual(vst_idx, 9)
        self.assertEqual(pipeline.filters[6].__class__.__name__, "DeepFilterNet")
        self.assertEqual(pipeline.filters[7], mock_rnnoise)
        self.assertEqual(pipeline.filters[8].__class__.__name__, "IRConvolutionFilter")
        self.assertEqual(pipeline.filters[10].__class__.__name__, "DeEsser")
        config.close()

    def test_pipeline_process_with_vst3_node(self) -> None:
        config = ConfigManager.load()
        mock_rnnoise = MagicMock()
        mock_rnnoise.process.return_value = (np.ones((480, 1), dtype=np.float32) * 0.2, 0.0)
        mock_rnnoise.reports_vad = False

        dummy = DummyPlugin(multiplier=1.0)
        custom_vst = VST3HostFilter(480, 1, 48000, {"enabled": True, "dry_wet": 1.0})
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=1.0, plugin=dummy)
        custom_vst.set_plugins([inst])

        pipeline = DSPPipeline.create_standard(1, 48000, 480, config, mock_rnnoise, vst3_filter=custom_vst)

        frame = np.ones((480, 1), dtype=np.float32) * 0.2
        out, _ = pipeline.process(frame)
        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 480)
        config.close()


class TestMultiBusVST3Manager(unittest.TestCase):
    """Verify multi-bus isolation of VST3 managers, filter racks, and config paths (Task 7)."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(path=cfg_path)
        if "bus_2" not in self.config.get_buses():
            self.config.add_bus("Bus 2")
        self.mgr_1 = VST3Manager(self.config, bus_id="bus_1")
        self.mgr_2 = VST3Manager(self.config, bus_id="bus_2")

    def tearDown(self) -> None:
        self.mgr_1.close()
        self.mgr_2.close()
        if hasattr(self, "config") and self.config:
            self.config.close()
        if hasattr(self, "tmp_dir"):
            self.tmp_dir.cleanup()

    def test_bus_id_property_is_read_only(self) -> None:
        self.assertEqual(self.mgr_1.bus_id, "bus_1")
        self.assertEqual(self.mgr_2.bus_id, "bus_2")
        with self.assertRaises(AttributeError):
            self.mgr_1.bus_id = "bus_other"  # type: ignore

    def test_rack_changes_in_bus_2_never_change_bus_1_items_or_config_paths(self) -> None:
        # Master enable/disable and dry_wet
        self.mgr_1.set_master_enabled(False)
        self.mgr_1.set_master_dry_wet(0.2)
        self.mgr_2.set_master_enabled(True)
        self.mgr_2.set_master_dry_wet(0.8)

        # Manager properties
        self.assertFalse(self.mgr_1.master_enabled)
        self.assertAlmostEqual(self.mgr_1.master_dry_wet, 0.2)
        self.assertTrue(self.mgr_2.master_enabled)
        self.assertAlmostEqual(self.mgr_2.master_dry_wet, 0.8)

        # Config paths
        self.assertFalse(self.config.get("buses", "bus_1", "dsp", "vst3", "enabled"))
        self.assertAlmostEqual(self.config.get("buses", "bus_1", "dsp", "vst3", "dry_wet"), 0.2)
        self.assertTrue(self.config.get("buses", "bus_2", "dsp", "vst3", "enabled"))
        self.assertAlmostEqual(self.config.get("buses", "bus_2", "dsp", "vst3", "dry_wet"), 0.8)

        # Add plugin to bus_2
        dummy_plugin_b = DummyPlugin(multiplier=3.0)
        item_b = VST3Item(
            item_id="plugin-b",
            path="plugin_b.vst3",
            name="PluginB",
            enabled=True,
            dry_wet=0.6,
            plugin=dummy_plugin_b,
        )
        with self.mgr_2._lock:
            self.mgr_2._items.append(item_b)
            self.mgr_2._sync_filters_locked()
        self.mgr_2._save_rack_config()

        # mgr_1 items are still empty
        self.assertEqual(len(self.mgr_1.items), 0)
        self.assertEqual(len(self.mgr_2.items), 1)

        # bus_1 config plugins is empty; bus_2 config plugins has 1 entry
        plugins_1 = self.config.get("buses", "bus_1", "dsp", "vst3", "plugins")
        plugins_2 = self.config.get("buses", "bus_2", "dsp", "vst3", "plugins")
        self.assertEqual(len(plugins_1), 0)
        self.assertEqual(len(plugins_2), 1)
        self.assertEqual(plugins_2[0]["name"], "PluginB")

    def test_filters_created_by_manager_a_never_receive_plugins_of_manager_b(self) -> None:
        flt_a = self.mgr_1.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        flt_b = self.mgr_2.create_filter(channel=0, frame_samples=480, sample_rate=48000)

        dummy_a = DummyPlugin(multiplier=1.5)
        item_a = VST3Item(item_id="item-a", path="a.vst3", name="PluginA", plugin=dummy_a)
        with self.mgr_1._lock:
            self.mgr_1._items.append(item_a)
            self.mgr_1._sync_filters_locked()

        dummy_b = DummyPlugin(multiplier=2.5)
        item_b = VST3Item(item_id="item-b", path="b.vst3", name="PluginB", plugin=dummy_b)
        with self.mgr_2._lock:
            self.mgr_2._items.append(item_b)
            self.mgr_2._sync_filters_locked()

        # flt_a has only PluginA
        self.assertEqual(len(flt_a.plugins), 1)
        self.assertEqual(flt_a.plugins[0].name, "PluginA")
        self.assertIs(flt_a.plugins[0].plugin, dummy_a)

        # flt_b has only PluginB
        self.assertEqual(len(flt_b.plugins), 1)
        self.assertEqual(flt_b.plugins[0].name, "PluginB")
        self.assertIs(flt_b.plugins[0].plugin, dummy_b)

    def test_fake_plugin_loader_separate_instances_and_no_sharing(self) -> None:
        """Verify fake plugin loader creates separate instances per manager and never shares."""
        instances_created = []

        def fake_load_plugin(path):
            inst = DummyPlugin(multiplier=1.0)
            inst.path = path
            instances_created.append(inst)
            return inst

        fake_pb = MagicMock()
        fake_pb.load_plugin.side_effect = fake_load_plugin

        with tempfile.NamedTemporaryFile(suffix=".vst3") as tmp_vst:
            dummy_path = Path(tmp_vst.name)
            with patch("core.vst3_manager._get_pedalboard", return_value=fake_pb):
                # Load plugin in mgr_1 synchronously
                ok1, _, item1 = self.mgr_1._load_plugin_sync(str(dummy_path))
                self.assertTrue(ok1)
                self.assertIsNotNone(item1)

                # Load plugin in mgr_2 synchronously
                ok2, _, item2 = self.mgr_2._load_plugin_sync(str(dummy_path))
                self.assertTrue(ok2)
                self.assertIsNotNone(item2)

                self.assertIsNot(item1.plugin, item2.plugin)
                self.assertEqual(len(instances_created), 2)
                self.assertIs(item1.plugin, instances_created[0])
                self.assertIs(item2.plugin, instances_created[1])

    def test_after_engine_stop_attached_filters_is_empty(self) -> None:
        from core.engine import AudioEngine

        stream_config = {
            "in_channels": 1,
            "out_channels": 2,
            "input_rate": 48000,
            "output_rate": 48000,
            "input_block": 480,
            "output_block": 480,
        }

        engine = AudioEngine(
            stream_config,
            self.config,
            vst3_manager=self.mgr_1,
            bus_id="bus_1",
        )
        try:
            # During running, attached filters must be registered
            self.assertGreater(len(self.mgr_1._attached_filters), 0)
        finally:
            engine.stop()

        # After stop, all filters registered for this engine's pipelines must be unregistered
        self.assertEqual(len(self.mgr_1._attached_filters), 0)


class TestVST3ManagerConfigSync(unittest.TestCase):
    """Verify live synchronization between ConfigManager and VST3Manager."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(path=cfg_path)
        self.manager = VST3Manager(self.config, bus_id="bus_1")
        self.filter = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)

    def tearDown(self) -> None:
        self.manager.close()
        if hasattr(self, "config") and self.config:
            self.config.close()
        if hasattr(self, "tmp_dir"):
            self.tmp_dir.cleanup()

    def test_config_set_master_enabled_syncs_manager_and_filter(self) -> None:
        # 1. config.set("buses.bus_1.dsp.vst3.enabled", True) -> manager.master_enabled is True
        # and an attached filter created via create_filter() has enabled is True; setting False reverses it.
        self.config.set("buses.bus_1.dsp.vst3.enabled", True)
        self.assertTrue(self.manager.master_enabled)
        self.assertTrue(self.filter.enabled)

        self.config.set("buses.bus_1.dsp.vst3.enabled", False)
        self.assertFalse(self.manager.master_enabled)
        self.assertFalse(self.filter.enabled)

    def test_apply_preset_updates_master_flags_and_filter(self) -> None:
        # 2. config.apply_preset(<preset with vst3.enabled=False, dry_wet=0.5>)
        # updates master_enabled / master_dry_wet and the attached filter.
        self.manager.set_master_enabled(True)
        self.manager.set_master_dry_wet(1.0)
        self.assertTrue(self.manager.master_enabled)
        self.assertTrue(self.filter.enabled)
        self.assertAlmostEqual(self.manager.master_dry_wet, 1.0)
        self.assertAlmostEqual(self.filter.dry_wet, 1.0)

        preset_payload = {
            "name": "CustomVST3Preset",
            "dsp": {
                "vst3": {
                    "enabled": False,
                    "dry_wet": 0.5,
                    "plugins": [],
                }
            },
        }
        self.config.preset_manager.save_preset("CustomVST3Preset", preset_payload)
        self.config.apply_preset("CustomVST3Preset", bus_id="bus_1")

        self.assertFalse(self.manager.master_enabled)
        self.assertAlmostEqual(self.manager.master_dry_wet, 0.5)
        self.assertFalse(self.filter.enabled)
        self.assertAlmostEqual(self.filter.dry_wet, 0.5)

    def test_factory_reset_clears_rack_and_restores_defaults(self) -> None:
        # 3. Emit "" via config.factory_reset() -> rack is empty (manager.items == [])
        # and master flags equal defaults.
        fake_plugin = MagicMock()
        fake_plugin.release = MagicMock()
        fake_item = VST3Item(
            item_id="mock-1",
            path="mock_plugin.vst3",
            name="MockPlugin",
            enabled=True,
            dry_wet=0.7,
            plugin=fake_plugin,
        )
        with self.manager._lock:
            self.manager._items.append(fake_item)
            self.manager._master_enabled = True
            self.manager._master_dry_wet = 0.7
            self.manager._sync_filters_locked()

        self.assertEqual(len(self.manager.items), 1)
        self.assertTrue(self.manager.master_enabled)
        self.assertEqual(len(self.filter.plugins), 1)

        self.config.factory_reset()

        self.assertEqual(self.manager.items, [])
        self.assertFalse(self.manager.master_enabled)
        self.assertAlmostEqual(self.manager.master_dry_wet, 1.0)
        self.assertEqual(len(self.filter.plugins), 0)
        self.assertFalse(self.filter.enabled)
        self.assertAlmostEqual(self.filter.dry_wet, 1.0)
        fake_plugin.release.assert_called_once()

    def test_set_master_enabled_writes_config_without_recursion(self) -> None:
        # 4. manager.set_master_enabled(True) still writes config and does not recurse infinitely
        # (listener sees equal value).
        self.manager.set_master_enabled(True)
        self.assertTrue(self.config.get("buses", "bus_1", "dsp", "vst3", "enabled"))
        self.assertTrue(self.manager.master_enabled)
        self.assertTrue(self.filter.enabled)

        self.manager.set_master_enabled(False)
        self.assertFalse(self.config.get("buses", "bus_1", "dsp", "vst3", "enabled"))
        self.assertFalse(self.manager.master_enabled)
        self.assertFalse(self.filter.enabled)

    def test_bus_2_manager_ignores_bus_1_enabled_changes(self) -> None:
        # 5. A manager of bus_2 ignores buses.bus_1.dsp.vst3.enabled.
        if "bus_2" not in self.config.get_buses():
            self.config.add_bus("Bus 2")
        mgr_2 = VST3Manager(self.config, bus_id="bus_2")
        flt_2 = mgr_2.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        try:
            self.assertFalse(mgr_2.master_enabled)
            self.assertFalse(flt_2.enabled)

            self.config.set("buses.bus_1.dsp.vst3.enabled", True)

            self.assertTrue(self.manager.master_enabled)
            self.assertTrue(self.filter.enabled)
            self.assertFalse(mgr_2.master_enabled)
            self.assertFalse(flt_2.enabled)
        finally:
            mgr_2.close()




class FakePlugin:
    """Mock plugin instance for multichannel dual-mono testing."""

    def __init__(self, raw_state: bytes = b"initial_state", gain: float = 1.0) -> None:
        self.raw_state = raw_state
        self.gain = gain
        self.process_call_count = 0
        self.name = "FakePlugin"
        self.manufacturer_name = "FakeVendor"
        self.category = "Effect"
        self.reported_latency_samples = 0

    def process(self, input_array: np.ndarray, sample_rate: float, reset: bool = False) -> np.ndarray:
        self.process_call_count += 1
        return input_array * self.gain

    def reset(self) -> None:
        pass

    def release(self) -> None:
        pass


class TestMultiChannelVST3Hosting(unittest.TestCase):
    """Verify per-channel plugin instances (dual-mono) hosting."""

    def setUp(self) -> None:
        self.tmp_vst = tempfile.NamedTemporaryFile(suffix=".vst3", delete=False)
        self.tmp_vst.close()
        self.vst_path = Path(self.tmp_vst.name)

        self.mock_pb = MagicMock()
        self.pb_patcher = patch("core.vst3_manager._get_pedalboard", return_value=self.mock_pb)
        self.resolve_patcher = patch("core.vst3_manager.resolve_vst3_path", return_value=self.vst_path)

        def fake_instantiate(resolved_path, parameter_values=None, raw_state=None):
            plugin = FakePlugin(raw_state=raw_state if raw_state is not None else b"initial_state")
            if parameter_values:
                for k, v in parameter_values.items():
                    setattr(plugin, k, v)
            return plugin

        self.instantiate_patcher = patch.object(
            VST3Manager, "_instantiate_plugin", side_effect=fake_instantiate
        )

        self.pb_patcher.start()
        self.resolve_patcher.start()
        self.instantiate_patcher.start()

        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(path=cfg_path)
        self.manager = VST3Manager(self.config, bus_id="bus_1")

    def tearDown(self) -> None:
        self.manager.close()
        if hasattr(self, "config") and self.config:
            self.config.close()
        if hasattr(self, "tmp_dir"):
            self.tmp_dir.cleanup()
        self.instantiate_patcher.stop()
        self.resolve_patcher.stop()
        self.pb_patcher.stop()
        try:
            self.vst_path.unlink(missing_ok=True)
        except Exception:
            pass

    def test_stereo_filters_have_different_instances_same_raw_state(self) -> None:
        flt0 = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        flt1 = self.manager.create_filter(channel=1, frame_samples=480, sample_rate=48000)

        self.manager.load_plugin_async(str(self.vst_path))
        self.assertTrue(self.manager.wait_for_loads())

        self.assertEqual(len(flt0.plugins), 1)
        self.assertEqual(len(flt1.plugins), 1)

        p0 = flt0.plugins[0].plugin
        p1 = flt1.plugins[0].plugin

        self.assertIsNot(p0, p1)
        self.assertEqual(p0.raw_state, b"initial_state")
        self.assertEqual(p1.raw_state, b"initial_state")

    def test_processing_frame_calls_each_instance_once(self) -> None:
        flt0 = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        flt1 = self.manager.create_filter(channel=1, frame_samples=480, sample_rate=48000)
        self.manager.set_master_enabled(True)

        self.manager.load_plugin_async(str(self.vst_path))
        self.assertTrue(self.manager.wait_for_loads())

        p0 = flt0.plugins[0].plugin
        p1 = flt1.plugins[0].plugin
        self.assertIsNot(p0, p1)

        p0.process_call_count = 0
        p1.process_call_count = 0

        frame = np.ones((480,), dtype=np.float32) * 0.1
        flt0.process(frame)
        flt1.process(frame)

        self.assertEqual(p0.process_call_count, 1)
        self.assertEqual(p1.process_call_count, 1)

    def test_mono_bus_single_instance_and_no_clone_task(self) -> None:
        flt0 = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)

        self.manager.load_plugin_async(str(self.vst_path))
        self.assertTrue(self.manager.wait_for_loads())

        item = self.manager.items[0]
        self.assertIsNotNone(item.plugin)
        self.assertEqual(len(item.channel_plugins), 0)
        self.assertEqual(len(self.manager._required_channels), 0)
        self.assertEqual(len(flt0.plugins), 1)
        self.assertIs(flt0.plugins[0].plugin, item.plugin)

    def test_filter_1_passthrough_before_clone_ready(self) -> None:
        flt0 = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        flt1 = self.manager.create_filter(channel=1, frame_samples=480, sample_rate=48000)
        self.manager.set_master_enabled(True)

        # Manually add an item where clone is not in channel_plugins yet
        p0 = FakePlugin(raw_state=b"initial_state", gain=2.0)
        item = VST3Item(
            item_id="item-test-4",
            path=str(self.vst_path),
            name="TestPlugin",
            plugin=p0,
            channel_plugins={},  # channel 1 clone not ready
        )
        with self.manager._lock:
            self.manager._items.append(item)
            self.manager._sync_filters_locked()

        self.assertEqual(len(flt0.plugins), 1)
        self.assertEqual(len(flt1.plugins), 0)

        frame = np.linspace(-0.5, 0.5, 480, dtype=np.float32)
        out, vad = flt1.process(frame)
        np.testing.assert_array_equal(out, frame)
        self.assertEqual(vad, 0.0)

    def test_set_plugin_parameter_updates_canonical_and_clone(self) -> None:
        flt0 = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        flt1 = self.manager.create_filter(channel=1, frame_samples=480, sample_rate=48000)

        self.manager.load_plugin_async(str(self.vst_path))
        self.assertTrue(self.manager.wait_for_loads())

        item = self.manager.items[0]
        self.manager.set_plugin_parameter(item.item_id, "gain", 0.75)

        self.assertEqual(item.plugin.gain, 0.75)
        self.assertEqual(item.channel_plugins[1].gain, 0.75)

    def test_refresh_channel_instances_updates_clone_and_retires_old_via_graveyard(self) -> None:
        flt0 = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        flt1 = self.manager.create_filter(channel=1, frame_samples=480, sample_rate=48000)
        self.manager.set_master_enabled(True)

        self.manager.load_plugin_async(str(self.vst_path))
        self.assertTrue(self.manager.wait_for_loads())

        frame = np.zeros(480, dtype=np.float32)
        flt1.process(frame)  # swap initial pending into active

        item = self.manager.items[0]
        old_clone = item.channel_plugins[1]
        self.assertIs(flt1.plugins[0].plugin, old_clone)

        # Canonical instance receives state change (e.g. from editor)
        item.plugin.raw_state = b"updated_state_from_gui"

        self.manager.refresh_channel_instances(item.item_id)
        self.assertTrue(self.manager.wait_for_loads())

        new_clone = item.channel_plugins[1]
        self.assertIsNot(new_clone, old_clone)
        self.assertEqual(new_clone.raw_state, b"updated_state_from_gui")

        # Process a frame to execute the make-before-break swap on Tier-2
        flt1.process(frame)
        self.assertIs(flt1.plugins[0].plugin, new_clone)

        # Old clone must be in the filter's graveyard (either directly or via runtime snapshot)
        self.assertFalse(flt1._graveyard.empty())
        retired = flt1._graveyard.get_nowait()
        retired_plug = retired.plugins[0].plugin if hasattr(retired, "plugins") else retired
        self.assertIs(retired_plug, old_clone)

    def test_unregister_filter_channel_1_drops_clone(self) -> None:
        flt0 = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        flt1 = self.manager.create_filter(channel=1, frame_samples=480, sample_rate=48000)

        self.manager.load_plugin_async(str(self.vst_path))
        self.assertTrue(self.manager.wait_for_loads())

        item = self.manager.items[0]
        self.assertIn(1, self.manager._required_channels)
        self.assertIn(1, item.channel_plugins)

        self.manager.unregister_filter(flt1)

        self.assertNotIn(1, self.manager._required_channels)
        self.assertNotIn(1, item.channel_plugins)

        # flt0 snapshot is still valid
        self.assertEqual(len(flt0.plugins), 1)
        self.assertIs(flt0.plugins[0].plugin, item.plugin)

        frame = np.zeros(480, dtype=np.float32)
        out, _ = flt0.process(frame)
        self.assertEqual(out.shape, (480,))

    def test_removed_plugin_disappears_from_all_channel_snapshots(self) -> None:
        flt0 = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)
        flt1 = self.manager.create_filter(channel=1, frame_samples=480, sample_rate=48000)

        self.manager.load_plugin_async(str(self.vst_path))
        self.assertTrue(self.manager.wait_for_loads())

        self.assertEqual(len(flt0.plugins), 1)
        self.assertEqual(len(flt1.plugins), 1)

        item = self.manager.items[0]
        self.manager.remove_plugin(item.item_id)

        self.assertEqual(len(flt0.plugins), 0)
        self.assertEqual(len(flt1.plugins), 0)
        self.assertEqual(len(self.manager.items), 0)


class TestTask10VST3Stabilization(unittest.TestCase):
    """Test suite verifying Task 10 requirements: frozen task dataclasses, BaseFilter crossfading,
    re-entrancy prevention, canonical buffer settings, and centralized plugin release."""

    def test_load_and_clone_request_dataclasses(self) -> None:
        load_req = LoadRequest(path="effect.vst3", enabled=True, dry_wet=0.8, save_after=False)
        self.assertEqual(load_req.path, "effect.vst3")
        self.assertTrue(load_req.enabled)
        self.assertEqual(load_req.dry_wet, 0.8)
        self.assertFalse(load_req.save_after)
        self.assertEqual(load_req[0], "effect.vst3")
        self.assertTrue(load_req[2])
        self.assertEqual(load_req[3], 0.8)

        clone_req = CloneRequest(item_id="item-abc", channel=2)
        self.assertEqual(clone_req.item_id, "item-abc")
        self.assertEqual(clone_req.channel, 2)
        self.assertEqual(clone_req[0], "__clone__")
        self.assertEqual(clone_req[1], "item-abc")
        self.assertEqual(clone_req[2], 2)

    def test_vst3_host_crossfades_on_active_bypass_transition(self) -> None:
        frame_samples = 480
        flt = VST3HostFilter(frame_samples, 1, 48000, {"enabled": True, "dry_wet": 1.0})
        dummy = DummyPlugin(multiplier=2.0)
        inst = VST3PluginInstance("1", "dummy.vst3", "Dummy", enabled=True, dry_wet=1.0, plugin=dummy)
        flt.set_plugins([inst])

        # Step 1: Active steady state
        frame = np.ones(frame_samples, dtype=np.float32)
        out1, _ = flt.process(frame)
        np.testing.assert_allclose(out1, 2.0, atol=1e-5)

        # Step 2: Toggle to disabled -> Transition frame crossfades from wet (2.0) to dry (1.0)
        flt.configure("dsp.vst3.enabled", False)
        out_transition, _ = flt.process(frame)
        self.assertAlmostEqual(out_transition[0], 2.0, delta=0.05)
        self.assertAlmostEqual(out_transition[-1], 1.0, delta=0.05)

        # Step 3: Steady-state bypass -> Bit-exact identity
        out_bypass, _ = flt.process(frame)
        np.testing.assert_array_equal(out_bypass, frame)

        # Step 4: Toggle back to enabled -> Transition frame crossfades from dry (1.0) to wet (2.0)
        flt.configure("dsp.vst3.enabled", True)
        out_fade_in, _ = flt.process(frame)
        self.assertAlmostEqual(out_fade_in[0], 1.0, delta=0.05)
        self.assertAlmostEqual(out_fade_in[-1], 2.0, delta=0.05)

        # Step 5: Active steady state
        out_active, _ = flt.process(frame)
        np.testing.assert_allclose(out_active, 2.0, atol=1e-5)

    def test_canonical_audio_settings_from_config(self) -> None:
        mock_cfg = MagicMock()
        mock_cfg.get.side_effect = lambda *path: {
            ("audio", "target_rate"): 48000,
            ("audio", "frame_ms"): 10.0,
            ("buses", "bus_1", "dsp", "vst3"): {"enabled": False, "dry_wet": 1.0, "plugins": []},
        }.get(path, None)

        mgr = VST3Manager(mock_cfg, bus_id="bus_1")
        self.assertEqual(mgr._sample_rate, 48000)
        self.assertEqual(mgr._frame_samples, 480)

        flt = mgr.create_filter()
        self.assertEqual(flt.frame_samples, 480)
        self.assertEqual(flt.sample_rate, 48000)
        mgr.close()

    def test_release_plugin_centralization(self) -> None:
        released = []

        class PluginWithRelease:
            def release(self):
                released.append("release")

        class PluginWithClose:
            def close(self):
                released.append("close")

        class BrokenPlugin:
            def release(self):
                raise RuntimeError("Hardware crash on unload")

        p1 = PluginWithRelease()
        p2 = PluginWithClose()
        p3 = BrokenPlugin()

        # Should invoke methods and not raise on exception
        release_plugin(p1)
        release_plugin(p2)
        release_plugin(p3)
        release_plugin(None)

        self.assertIn("release", released)
        self.assertIn("close", released)

    def test_restore_from_config_reentrancy_prevention(self) -> None:
        config = ConfigManager.load()
        mgr = VST3Manager(config, bus_id="bus_1")
        initial_enabled = mgr.master_enabled
        initial_dw = mgr.master_dry_wet

        mgr._saving_to_config = True
        # When _saving_to_config is True, restore_from_config should return immediately without mutating
        mgr.restore_from_config({"enabled": not initial_enabled, "dry_wet": 0.123})
        self.assertEqual(mgr.master_enabled, initial_enabled)
        self.assertAlmostEqual(mgr.master_dry_wet, initial_dw)

        mgr._saving_to_config = False
        mgr.restore_from_config({"enabled": not initial_enabled, "dry_wet": 0.123})
        self.assertEqual(mgr.master_enabled, not initial_enabled)
        self.assertAlmostEqual(mgr.master_dry_wet, 0.123)
        mgr.close()
        config.close()


if __name__ == "__main__":
    unittest.main()
