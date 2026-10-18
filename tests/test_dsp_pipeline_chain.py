"""Unit tests for DSPPipeline dynamic signal chain execution order and COW reordering."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock
import numpy as np

from dsp.base_filter import BaseFilter
from dsp.pipeline import DSPPipeline
from utils.config import ConfigManager


class OrderTrackerFilter(BaseFilter):
    """Mock filter recording execution order for pipeline verification."""

    def __init__(self, filter_id: str, tracker: list[str]) -> None:
        super().__init__(480, 1)
        self.filter_id = filter_id
        self.tracker = tracker
        self.reset_called = False

    def process(self, frame: np.ndarray, far_end_ref=None) -> tuple[np.ndarray, float | None]:
        self.tracker.append(self.filter_id)
        return frame, None

    def reset(self) -> None:
        self.reset_called = True


class TestDSPPipelineDynamicChain(unittest.TestCase):
    """Verify lock-free dynamic ordering and atomic swap in DSPPipeline."""

    def setUp(self) -> None:
        self.tracker: list[str] = []
        self.filter_a = OrderTrackerFilter("filter_a", self.tracker)
        self.filter_b = OrderTrackerFilter("filter_b", self.tracker)
        self.filter_c = OrderTrackerFilter("filter_c", self.tracker)
        self.filters_by_id = {
            "filter_a": self.filter_a,
            "filter_b": self.filter_b,
            "filter_c": self.filter_c,
        }

    def test_initial_active_chain_from_chain_ids(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["filter_b", "filter_a"],
        )
        self.assertEqual(len(pipeline.active_chain), 2)
        self.assertIs(pipeline.active_chain[0], self.filter_b)
        self.assertIs(pipeline.active_chain[1], self.filter_a)

        frame = np.zeros((480, 1), dtype=np.float32)
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["filter_b", "filter_a"])

    def test_reorder_via_configure_chain_key(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["filter_a", "filter_b", "filter_c"],
            dsp_prefix="dsp",
        )

        # Dynamic reorder via config key
        pipeline.configure("dsp.chain", ["filter_c", "filter_a"])
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["filter_c", "filter_a"])

        self.tracker.clear()
        frame = np.zeros((480, 1), dtype=np.float32)
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["filter_c", "filter_a"])

    def test_reorder_via_full_reset_snapshot(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["filter_a", "filter_b"],
            dsp_prefix="dsp",
        )

        # Full reset e.g. on preset load (path == "")
        pipeline.configure("", {"dsp": {"chain": ["filter_b", "filter_c", "filter_a"]}})
        self.assertEqual(
            [f.filter_id for f in pipeline.active_chain],
            ["filter_b", "filter_c", "filter_a"],
        )

        self.tracker.clear()
        frame = np.zeros((480, 1), dtype=np.float32)
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["filter_b", "filter_c", "filter_a"])

    def test_empty_chain_passes_audio_unmodified(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=[],
        )
        self.assertEqual(len(pipeline.active_chain), 0)

        frame = np.ones((480, 1), dtype=np.float32) * 0.42
        out, prob = pipeline.process(frame)
        self.assertEqual(prob, None)
        np.testing.assert_allclose(out, 0.42)
        self.assertEqual(self.tracker, [])

    def test_reset_and_release_all_preallocated_filters(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["filter_a"],
        )
        pipeline.reset()
        self.assertTrue(self.filter_a.reset_called)
        self.assertTrue(self.filter_b.reset_called)
        self.assertTrue(self.filter_c.reset_called)

    def test_create_standard_uses_config_chain(self) -> None:
        config = ConfigManager.load()
        try:
            mock_rnnoise = MagicMock(spec=BaseFilter)
            mock_rnnoise.reports_vad = False
            mock_rnnoise.enabled = False
            pipeline = DSPPipeline.create_standard(1, 48000, 480, config, mock_rnnoise)

            # dsp.chain in config-default.json is ["highpass", "noise_gate", "rnnoise", "compressor", "limiter"]
            expected_active_ids = ["highpass", "noise_gate", "rnnoise", "compressor", "limiter"]
            actual_active_ids = [
                fid for fid, f in pipeline.filters_by_id.items() if f in pipeline.active_chain
            ]
            self.assertEqual(actual_active_ids, expected_active_ids)
            self.assertEqual(len(pipeline.active_chain), 5)
            # All 15 filters are still registered in pipeline.filters
            self.assertEqual(len(pipeline.filters), 15)
        finally:
            config.close()


if __name__ == "__main__":
    unittest.main()
