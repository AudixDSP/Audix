"""Unit tests for the canonical DSP filter registry, ordering, and preset chains."""
from __future__ import annotations

import subprocess
import sys
import unittest

from dsp.registry import (
    CANONICAL_FILTER_SPECS,
    CANONICAL_ORDER,
    CANONICAL_RANKS,
    FILTER_REGISTRY,
    get_filter_spec,
    get_specs_by_category,
    is_canonical_order,
    sanitize_chain,
    sort_chain_canonical,
)
from utils.preset_mgr import DEFAULT_PRESETS


class TestDSPRegistry(unittest.TestCase):
    """Test suite for canonical filter registry integrity and ordering logic."""

    def test_canonical_specs_count(self) -> None:
        self.assertEqual(len(CANONICAL_FILTER_SPECS), 15)
        self.assertEqual(len(FILTER_REGISTRY), 15)
        self.assertEqual(len(CANONICAL_RANKS), 15)

    def test_ranks_sequential(self) -> None:
        for idx, spec in enumerate(CANONICAL_FILTER_SPECS):
            self.assertEqual(spec.canonical_rank, idx)
            self.assertEqual(CANONICAL_RANKS[spec.filter_id], idx)

    def test_expected_filter_order(self) -> None:
        expected = [
            "highpass",
            "webrtc_aec",
            "transient_removal",
            "webrtc_transient",
            "noise_gate",
            "webrtc_ns",
            "deepfilter",
            "rnnoise",
            "ir_convolution",
            "vst3",
            "deesser",
            "agc",
            "webrtc_agc",
            "compressor",
            "limiter",
        ]
        self.assertEqual(CANONICAL_ORDER, expected)

    def test_categories(self) -> None:
        grouped = get_specs_by_category()
        self.assertIn("Cleanup & EQ", grouped)
        self.assertIn("Clicks & Transients", grouped)
        self.assertIn("Noise Suppression", grouped)
        self.assertIn("Effects & Plugins", grouped)
        self.assertIn("Dynamics & Leveling", grouped)

        cleanup_ids = [s.filter_id for s in grouped["Cleanup & EQ"]]
        self.assertEqual(cleanup_ids, ["highpass", "webrtc_aec"])

        noise_ids = [s.filter_id for s in grouped["Noise Suppression"]]
        self.assertEqual(noise_ids, ["noise_gate", "webrtc_ns", "deepfilter", "rnnoise"])

    def test_sort_chain_canonical(self) -> None:
        scrambled = ["limiter", "highpass", "compressor", "rnnoise"]
        sorted_chain = sort_chain_canonical(scrambled)
        self.assertEqual(sorted_chain, ["highpass", "rnnoise", "compressor", "limiter"])
        self.assertTrue(is_canonical_order(sorted_chain))
        self.assertFalse(is_canonical_order(scrambled))

    def test_sort_preserves_unknown_filters_at_end(self) -> None:
        chain = ["custom_filter", "limiter", "highpass", "unknown_fx"]
        sorted_chain = sort_chain_canonical(chain)
        self.assertEqual(sorted_chain, ["highpass", "limiter", "custom_filter", "unknown_fx"])

    def test_get_filter_spec(self) -> None:
        spec = get_filter_spec("highpass")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.filter_id, "highpass")
        self.assertEqual(spec.enable_key_rel, "highpass.enabled")
        self.assertEqual(spec.category, "Cleanup & EQ")

        self.assertIsNone(get_filter_spec("nonexistent"))

    def test_sanitize_chain(self) -> None:
        chain = ["highpass", "unknown_filter", "noise_gate", "highpass", "compressor", "fake_id"]
        sanitized = sanitize_chain(chain)
        self.assertEqual(sanitized, ["highpass", "noise_gate", "compressor"])

        # Preserves empty list
        self.assertEqual(sanitize_chain([]), [])

        # Preserves already valid canonical chain
        canonical = ["highpass", "webrtc_aec", "noise_gate"]
        self.assertEqual(sanitize_chain(canonical), canonical)

    def test_import_dsp_pipeline_without_pyqt6_or_sounddevice(self) -> None:
        code = (
            "import sys; "
            "sys.modules['PyQt6'] = None; "
            "sys.modules['sounddevice'] = None; "
            "import dsp.pipeline; "
            "print('IMPORT_SUCCESS')"
        )
        cmd = [sys.executable, "-c", code]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(
            proc.returncode,
            0,
            f"Importing dsp.pipeline with PyQt6 and sounddevice blocked failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("IMPORT_SUCCESS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
