"""Unit tests for DSPPipeline dynamic signal chain execution order and COW reordering."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock
import numpy as np

from dsp.base_filter import BaseFilter, FilterState
from dsp.pipeline import DSPPipeline
from dsp.registry import CANONICAL_ORDER
from utils.config import ConfigManager
from utils.preset_mgr import PresetManager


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
        self.filter_a = OrderTrackerFilter("highpass", self.tracker)
        self.filter_b = OrderTrackerFilter("noise_gate", self.tracker)
        self.filter_c = OrderTrackerFilter("compressor", self.tracker)
        self.filters_by_id = {
            "highpass": self.filter_a,
            "noise_gate": self.filter_b,
            "compressor": self.filter_c,
        }
        self.dsp_prefix = "buses.bus_1.dsp"

    def test_initial_active_chain_from_chain_ids(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["noise_gate", "highpass"],
            dsp_prefix=self.dsp_prefix,
        )
        self.assertEqual(len(pipeline.active_chain), 2)
        self.assertIs(pipeline.active_chain[0], self.filter_b)
        self.assertIs(pipeline.active_chain[1], self.filter_a)

        frame = np.zeros((480, 1), dtype=np.float32)
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["noise_gate", "highpass"])

    def test_reorder_via_configure_chain_key(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass", "noise_gate", "compressor"],
            dsp_prefix=self.dsp_prefix,
        )

        # Dynamic reorder via bus-scoped config key
        pipeline.configure(f"{self.dsp_prefix}.chain", ["compressor", "highpass"])
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["compressor", "highpass"])

        self.tracker.clear()
        frame = np.zeros((480, 1), dtype=np.float32)
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["compressor", "highpass"])

    def test_duplicate_ids_run_each_filter_once(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass"],
            dsp_prefix=self.dsp_prefix,
        )
        pipeline.configure(
            f"{self.dsp_prefix}.chain",
            ["highpass", "noise_gate", "highpass", "noise_gate"],
        )
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["highpass", "noise_gate"])

        self.tracker.clear()
        frame = np.zeros((480, 1), dtype=np.float32)
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["highpass", "noise_gate"])

    def test_unknown_ids_dropped(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass"],
            dsp_prefix=self.dsp_prefix,
        )
        pipeline.configure(
            f"{self.dsp_prefix}.chain",
            ["highpass", "unknown_filter_id", "compressor", "another_unknown"],
        )
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["highpass", "compressor"])

        self.tracker.clear()
        frame = np.zeros((480, 1), dtype=np.float32)
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["highpass", "compressor"])

    def test_path_of_another_bus_ignored(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass", "noise_gate"],
            dsp_prefix=self.dsp_prefix,
        )
        pipeline.configure("buses.bus_2.dsp.chain", ["compressor"])
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["highpass", "noise_gate"])

        pipeline.configure("buses.bus_2.dsp", {"chain": ["compressor"]})
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["highpass", "noise_gate"])

    def test_legacy_path_dsp_chain_ignored(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass", "noise_gate"],
            dsp_prefix=self.dsp_prefix,
        )
        pipeline.configure("dsp.chain", ["compressor"])
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["highpass", "noise_gate"])

        pipeline.configure("", {"dsp": {"chain": ["compressor"]}})
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["highpass", "noise_gate"])

    def test_preset_style_dict_path_updates_chain_and_vad(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass"],
            vad_gate_enabled=False,
            vad_threshold=0.3,
            dsp_prefix=self.dsp_prefix,
        )
        pipeline.configure(
            self.dsp_prefix,
            {
                "chain": ["noise_gate", "compressor"],
                "vad_gate_enabled": True,
                "vad_threshold": 0.75,
            },
        )
        self.assertEqual([f.filter_id for f in pipeline.active_chain], ["noise_gate", "compressor"])
        self.assertTrue(pipeline.vad_gate_enabled)
        self.assertAlmostEqual(pipeline.vad_threshold, 0.75)

        self.tracker.clear()
        frame = np.zeros((480, 1), dtype=np.float32)
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["noise_gate", "compressor"])

    def test_filter_enabled_outside_chain_prepared_when_added(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass"],
            dsp_prefix=self.dsp_prefix,
        )
        # filter_c is not in initial active chain
        self.assertNotIn(self.filter_c, pipeline.active_chain)
        self.filter_c.enabled = True
        self.assertEqual(self.filter_c.state, FilterState.UNPREPARED)

        prepare_called: list[bool] = []
        reset_called: list[bool] = []
        self.filter_c.request_prepare = lambda: prepare_called.append(True)
        self.filter_c.request_reset = lambda: reset_called.append(True)

        pipeline.set_chain(["highpass", "compressor"])
        self.assertIn(self.filter_c, pipeline.active_chain)
        self.assertTrue(len(prepare_called) > 0, "request_prepare must be called for newly added enabled filter")
        self.assertTrue(len(reset_called) > 0, "request_reset must be called for newly added filter")

    def test_failed_enabled_filter_retried_when_readded(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass", "compressor"],
            dsp_prefix=self.dsp_prefix,
        )
        self.assertIn(self.filter_c, pipeline.active_chain)

        # Mark filter as enabled and FAILED
        self.filter_c.enabled = True
        self.filter_c.state = FilterState.FAILED

        # Remove compressor from chain
        pipeline.set_chain(["highpass"])
        self.assertNotIn(self.filter_c, pipeline.active_chain)

        retry_called: list[bool] = []
        self.filter_c.retry = lambda: retry_called.append(True)

        # Re-add compressor to chain
        pipeline.set_chain(["highpass", "compressor"])
        self.assertIn(self.filter_c, pipeline.active_chain)
        self.assertTrue(len(retry_called) > 0, "retry must be called for re-added enabled FAILED filter")

    def test_empty_chain_passes_audio_unmodified(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=[],
            dsp_prefix=self.dsp_prefix,
        )
        self.assertEqual(len(pipeline.active_chain), 0)

        frame = np.ones((480, 1), dtype=np.float32) * 0.42
        out, prob = pipeline.process(frame)
        self.assertIsNone(prob)
        np.testing.assert_allclose(out, 0.42)
        self.assertEqual(self.tracker, [])

    def test_reset_and_release_all_preallocated_filters(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass"],
            dsp_prefix=self.dsp_prefix,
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
            pipeline = DSPPipeline.create_standard(
                1, 48000, 480, config, mock_rnnoise, dsp_prefix="buses.bus_1.dsp"
            )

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


class TestDSPPipelineConfiguredChain(unittest.TestCase):
    """Verify DSPPipeline.create_standard dynamic chain initialization from ConfigManager."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = Path(__file__).resolve().parents[1] / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_empty_chain_preserved_and_process_passthrough(self) -> None:
        self.config.set("buses.bus_1.dsp.chain", [])
        pipeline = DSPPipeline.create_standard(1, 48000, 480, self.config, dsp_prefix="buses.bus_1.dsp")
        self.assertEqual(len(pipeline.active_chain), 0)

        frame = np.zeros((480, 1), dtype=np.float32)
        out, prob = pipeline.process(frame)
        self.assertIs(out, frame)
        self.assertIsNone(prob)

    def test_duplicate_and_unknown_ids_sanitized(self) -> None:
        self.config.set("buses.bus_1.dsp.chain", ["limiter", "limiter", "does_not_exist", "highpass"])
        pipeline = DSPPipeline.create_standard(1, 48000, 480, self.config, dsp_prefix="buses.bus_1.dsp")
        expected_types = [
            type(pipeline.filters_by_id["limiter"]).__name__,
            type(pipeline.filters_by_id["highpass"]).__name__,
        ]
        self.assertEqual([type(f).__name__ for f in pipeline.active_chain], expected_types)
        self.assertEqual([type(f).__name__ for f in pipeline.active_chain], ["SoftLimiter", "HighPassFilter"])
        self.assertEqual(len(pipeline.active_chain), 2)
        self.assertIs(pipeline.active_chain[0], pipeline.filters_by_id["limiter"])
        self.assertIs(pipeline.active_chain[1], pipeline.filters_by_id["highpass"])

    def test_missing_or_invalid_chain_falls_back_to_canonical_order(self) -> None:
        # A missing/invalid chain value (set it to a string) must still fall back to the full canonical order (length 15)
        self.config.set("buses.bus_1.dsp.chain", "invalid_chain_string")
        pipeline = DSPPipeline.create_standard(1, 48000, 480, self.config, dsp_prefix="buses.bus_1.dsp")
        self.assertEqual(len(pipeline.active_chain), 15)
        self.assertEqual(
            list(pipeline.active_chain),
            [pipeline.filters_by_id[fid] for fid in CANONICAL_ORDER],
        )


if __name__ == "__main__":
    unittest.main()
