"""Unit tests for dsp.native_lib resolution and loading."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from dsp.native_lib import get_native_library_path, load_native_library


class TestNativeLib(unittest.TestCase):
    def test_get_native_library_path_known_libraries(self) -> None:
        for name in ("rnnoise", "df", "deepfilter", "webrtc_audio_processing"):
            path = get_native_library_path(name)
            self.assertIsInstance(path, Path)
            self.assertTrue(path.name.endswith((".dll", ".dylib", ".so")))

    def test_get_native_library_path_unknown_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            get_native_library_path("unknown_lib_xyz")

    def test_load_native_library_success(self) -> None:
        lib = load_native_library("rnnoise")
        self.assertIsNotNone(lib)

    def test_load_native_library_missing_file_raises_file_not_found(self) -> None:
        with patch("dsp.native_lib.bundled_root", return_value=Path("non_existent_folder_abc")):
            with self.assertRaises(FileNotFoundError) as ctx:
                load_native_library("rnnoise")
            self.assertIn("non_existent_folder_abc", str(ctx.exception))
