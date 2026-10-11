"""Unit tests for VST3HostFilter DSP core, zero-allocation invariants, and VST3Manager."""
from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

from dsp.filters.vst3_host import VST3HostFilter, VST3PluginInstance
from dsp.pipeline import DSPPipeline
from core.vst3_manager import (
    VST3Item,
    VST3Manager,
    delete_user_vst3,
    get_bundled_vst3_dir,
    get_user_vst3_dir,
    get_vst3_search_paths,
    import_vst3,
    is_bundled_vst3,
    is_user_vst3,
    list_available_vst3_plugins,
    rename_user_vst3,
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

    def test_rename_user_vst3(self) -> None:
        with tempfile.TemporaryDirectory() as user_tmp:
            user_dir = Path(user_tmp)
            with patch("core.vst3_manager.get_user_vst3_dir", return_value=user_dir), \
                 patch("core.vst3_manager.get_vst3_search_paths", return_value=[user_dir]):
                plugin_file = user_dir / "OldName.vst3"
                plugin_file.write_text("vst3_data")

                renamed = rename_user_vst3(plugin_file, "NewName")
                self.assertEqual(renamed.name, "NewName.vst3")
                self.assertTrue(renamed.exists())
                self.assertFalse(plugin_file.exists())

                # Cannot rename to existing name
                collision = user_dir / "Another.vst3"
                collision.write_text("data")
                with self.assertRaises(FileExistsError):
                    rename_user_vst3(renamed, "Another")

                # Cannot rename non-user plugin
                with tempfile.TemporaryDirectory() as ext_tmp:
                    ext_file = Path(ext_tmp) / "External.vst3"
                    ext_file.write_text("ext")
                    with self.assertRaises(PermissionError):
                        rename_user_vst3(ext_file, "RenamedExternal")

    def test_list_available_vst3_plugins(self) -> None:
        with tempfile.TemporaryDirectory() as user_tmp, \
             tempfile.TemporaryDirectory() as bundled_tmp, \
             tempfile.TemporaryDirectory() as sys_tmp:
            u_dir = Path(user_tmp)
            b_dir = Path(bundled_tmp)
            s_dir = Path(sys_tmp)

            (u_dir / "UserPlugin.vst3").touch()
            (b_dir / "FactoryPlugin.vst3").touch()
            (s_dir / "SystemPlugin.vst3").touch()

            with patch("core.vst3_manager.get_user_vst3_dir", return_value=u_dir), \
                 patch("core.vst3_manager.get_bundled_vst3_dir", return_value=b_dir), \
                 patch("core.vst3_manager.get_vst3_search_paths", return_value=[u_dir, b_dir, s_dir]):

                plugins = list_available_vst3_plugins()
                names = [p["stem"] for p in plugins]
                self.assertIn("UserPlugin", names)
                self.assertIn("FactoryPlugin", names)
                self.assertIn("SystemPlugin", names)

                for p in plugins:
                    if p["stem"] == "UserPlugin":
                        self.assertTrue(p["is_user"])
                        self.assertFalse(p["is_bundled"])
                        self.assertFalse(p["is_system"])
                    elif p["stem"] == "FactoryPlugin":
                        self.assertFalse(p["is_user"])
                        self.assertTrue(p["is_bundled"])
                        self.assertFalse(p["is_system"])
                    elif p["stem"] == "SystemPlugin":
                        self.assertFalse(p["is_user"])
                        self.assertFalse(p["is_bundled"])
                        self.assertTrue(p["is_system"])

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
        saved = self.config.get("dsp", "vst3", default={}).get("plugins", [])
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["path"], "persist.vst3")
        self.assertFalse(saved[0]["enabled"])
        self.assertAlmostEqual(saved[0]["dry_wet"], 0.75)

        self.manager.set_plugin_dry_wet("persist-1", 0.4)
        saved = self.config.get("dsp", "vst3", default={}).get("plugins", [])
        self.assertAlmostEqual(saved[0]["dry_wet"], 0.4)

        self.manager.remove_plugin("persist-1")
        saved = self.config.get("dsp", "vst3", default={}).get("plugins", [])
        self.assertEqual(len(saved), 0)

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
        try:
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
        finally:
            config.close()


if __name__ == "__main__":
    unittest.main()
