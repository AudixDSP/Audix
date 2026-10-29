"""Tests for centralized path resolution, side-effect freedom, and atomic persistence."""
import os
from pathlib import Path
import tempfile
import unittest

from utils.paths import (
    app_data_dir,
    atomic_replace,
    bundled_ir_dir,
    bundled_root,
    bundled_vst3_dir,
    ensure_dir,
    ensure_numba_cache_dir,
    ensure_user_ir_dir,
    ensure_user_presets_dir,
    ensure_user_vst3_dir,
    get_application_name,
    numba_cache_dir,
    user_config_path,
    user_ir_dir,
    user_presets_dir,
    user_vst3_dir,
)


class TestPathsManagement(unittest.TestCase):
    """Verify application paths, side-effect freedom, and atomic replacement."""

    def test_application_name_from_config_default(self) -> None:
        name = get_application_name()
        self.assertEqual(name, "Audix")

    def test_bundled_root_exists(self) -> None:
        root = bundled_root()
        self.assertTrue(root.is_dir())
        self.assertTrue((root / "config-default.json").is_file())

    def test_bundled_subdirs(self) -> None:
        self.assertEqual(bundled_ir_dir(), bundled_root() / "assets" / "ir_profiles")
        self.assertEqual(bundled_vst3_dir(), bundled_root() / "assets" / "vst3")

    def test_path_getters_are_side_effect_free(self) -> None:
        """Query getters must not create directories on disk."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            orig_appdata = os.environ.get("APPDATA")
            orig_xdg = os.environ.get("XDG_CONFIG_HOME")
            orig_home = os.environ.get("HOME")
            try:
                fake_root = str(Path(tmp_dir) / "appdata")
                os.environ["APPDATA"] = fake_root
                os.environ["XDG_CONFIG_HOME"] = fake_root
                os.environ["HOME"] = str(Path(tmp_dir) / "home")
                target_app_dir = app_data_dir()
                self.assertFalse(target_app_dir.exists())

                cfg_p = user_config_path()
                self.assertFalse(cfg_p.exists())
                self.assertFalse(target_app_dir.exists())

                ir_p = user_ir_dir()
                self.assertFalse(ir_p.exists())

                vst3_p = user_vst3_dir()
                self.assertFalse(vst3_p.exists())

                cache_p = numba_cache_dir()
                self.assertFalse(cache_p.exists())

                presets_p = user_presets_dir()
                self.assertFalse(presets_p.exists())

                # Explicit ensure functions DO create directories
                ensure_user_ir_dir()
                self.assertTrue(ir_p.is_dir())

                ensure_user_vst3_dir()
                self.assertTrue(vst3_p.is_dir())

                ensure_numba_cache_dir()
                self.assertTrue(cache_p.is_dir())

                ensure_user_presets_dir()
                self.assertTrue(presets_p.is_dir())
            finally:
                if orig_appdata is not None:
                    os.environ["APPDATA"] = orig_appdata
                else:
                    os.environ.pop("APPDATA", None)
                if orig_xdg is not None:
                    os.environ["XDG_CONFIG_HOME"] = orig_xdg
                else:
                    os.environ.pop("XDG_CONFIG_HOME", None)
                if orig_home is not None:
                    os.environ["HOME"] = orig_home
                else:
                    os.environ.pop("HOME", None)

    def test_atomic_replace(self) -> None:
        """Verify atomic_replace writes atomically without leaving temporary artifacts."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            dest = Path(tmp_dir) / "sub" / "target.txt"
            temp = Path(tmp_dir) / "temp.txt"
            temp.write_text("Hello Atomic World", encoding="utf-8")

            atomic_replace(temp, dest)
            self.assertTrue(dest.is_file())
            self.assertFalse(temp.exists())
            self.assertEqual(dest.read_text(encoding="utf-8"), "Hello Atomic World")


if __name__ == "__main__":
    unittest.main()
