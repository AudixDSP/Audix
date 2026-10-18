"""Unit tests for the canonical DSP filter registry, ordering, and preset chains."""
from __future__ import annotations

import unittest

from dsp.registry import (
    CANONICAL_FILTER_SPECS,
    CANONICAL_ORDER,
    CANONICAL_RANKS,
    FILTER_REGISTRY,
    get_filter_spec,
    get_specs_by_category,
    is_canonical_order,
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

    def test_default_presets_have_canonical_chains(self) -> None:
        for name, preset in DEFAULT_PRESETS.items():
            chain = preset.get("dsp", {}).get("chain")
            self.assertIsNotNone(chain, f"Preset '{name}' missing 'chain' in 'dsp'")
            self.assertIsInstance(chain, list, f"Preset '{name}' chain is not a list")
            self.assertTrue(
                is_canonical_order(chain),
                f"Preset '{name}' chain is not in canonical order: {chain} vs {sort_chain_canonical(chain)}",
            )


if __name__ == "__main__":
    unittest.main()
