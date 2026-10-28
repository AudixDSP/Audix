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

        # Dynamic reorder via plan_chain and commit_chain
        _, final = pipeline.plan_chain(["compressor", "highpass"])
        pipeline.commit_chain(final)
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
        _, final = pipeline.plan_chain(
            ["highpass", "noise_gate", "highpass", "noise_gate"],
        )
        pipeline.commit_chain(final)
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
        _, final = pipeline.plan_chain(
            ["highpass", "unknown_filter_id", "compressor", "another_unknown"],
        )
        pipeline.commit_chain(final)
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
        preset_dict = {
            "chain": ["noise_gate", "compressor"],
            "vad_gate_enabled": True,
            "vad_threshold": 0.75,
        }
        pipeline.configure(self.dsp_prefix, preset_dict)
        _, final = pipeline.plan_chain(preset_dict["chain"])
        pipeline.commit_chain(final)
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

        _, final = pipeline.plan_chain(["highpass", "compressor"])
        pipeline.commit_chain(final)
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
        _, final = pipeline.plan_chain(["highpass"])
        pipeline.commit_chain(final)
        self.assertNotIn(self.filter_c, pipeline.active_chain)

        retry_called: list[bool] = []
        self.filter_c.retry = lambda: retry_called.append(True)

        # Re-add compressor to chain
        _, final = pipeline.plan_chain(["highpass", "compressor"])
        pipeline.commit_chain(final)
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

            expected_active_ids = list(config.get("buses.bus_1.dsp.chain"))
            actual_active_ids = [
                fid for fid, f in pipeline.filters_by_id.items() if f in pipeline.active_chain
            ]
            self.assertEqual(actual_active_ids, expected_active_ids)
            self.assertEqual(len(pipeline.active_chain), len(expected_active_ids))
            # All 15 filters are still registered in pipeline.filters
            self.assertEqual(len(pipeline.filters), 15)
        finally:
            config.close()

    def test_plan_chain_transition_ordering_and_retiring(self) -> None:
        """1. plan_chain removing middle filter -> transitional has departing immediately after old predecessor;
        removing first filter puts it at index 0; final equals target_chain and never contains retiring filters."""
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass", "noise_gate", "compressor"],
            dsp_prefix=self.dsp_prefix,
        )
        # Baseline is [highpass, noise_gate, compressor]
        # Remove middle filter (noise_gate)
        transitional, final = pipeline.plan_chain(["highpass", "compressor"])
        self.assertEqual([f.filter_id for f in transitional], ["highpass", "noise_gate", "compressor"])
        self.assertEqual([f.filter_id for f in final], ["highpass", "compressor"])
        self.assertEqual(final, pipeline.target_chain)
        self.assertTrue(self.filter_b.retiring)
        self.assertFalse(self.filter_a.retiring)
        self.assertFalse(self.filter_c.retiring)
        self.assertTrue(all(not f.retiring for f in final))

        # Reset planned chain to [highpass, noise_gate, compressor]
        _, final_reset = pipeline.plan_chain(["highpass", "noise_gate", "compressor"])
        pipeline.commit_chain(final_reset)
        for f in self.filters_by_id.values():
            f.unretire()
        # Remove first filter (highpass)
        transitional_first, final_first = pipeline.plan_chain(["noise_gate", "compressor"])
        self.assertEqual([f.filter_id for f in transitional_first], ["highpass", "noise_gate", "compressor"])
        self.assertEqual([f.filter_id for f in final_first], ["noise_gate", "compressor"])
        self.assertEqual(final_first, pipeline.target_chain)
        self.assertTrue(self.filter_a.retiring)
        self.assertFalse(self.filter_b.retiring)
        self.assertFalse(self.filter_c.retiring)
        self.assertTrue(all(not f.retiring for f in final_first))

    def test_plan_chain_readding_retiring_filter_unretires(self) -> None:
        """2. Re-adding a retiring filter calls unretire() and keeps it in the chain."""
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass", "noise_gate", "compressor"],
            dsp_prefix=self.dsp_prefix,
        )
        # Remove noise_gate
        pipeline.plan_chain(["highpass", "compressor"])
        self.assertTrue(self.filter_b.retiring)

        # Re-add noise_gate
        transitional, final = pipeline.plan_chain(["highpass", "noise_gate", "compressor"])
        self.assertFalse(self.filter_b.retiring)
        self.assertIn(self.filter_b, final)
        self.assertIn(self.filter_b, transitional)
        self.assertEqual([f.filter_id for f in final], ["highpass", "noise_gate", "compressor"])

    def test_plan_chain_back_to_back_keeps_first_departing(self) -> None:
        """3. Two plan_chain calls back to back (second removes another filter) keep first departing filter in 2nd transitional tuple."""
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["highpass", "noise_gate", "compressor"],
            dsp_prefix=self.dsp_prefix,
        )
        # Call 1: remove noise_gate
        trans_1, final_1 = pipeline.plan_chain(["highpass", "compressor"])
        self.assertIn(self.filter_b, trans_1)
        self.assertTrue(self.filter_b.retiring)

        # Call 2: remove compressor as well
        trans_2, final_2 = pipeline.plan_chain(["highpass"])
        self.assertIn(self.filter_b, trans_2)
        self.assertIn(self.filter_c, trans_2)
        self.assertTrue(self.filter_b.retiring)
        self.assertTrue(self.filter_c.retiring)
        self.assertEqual([f.filter_id for f in final_2], ["highpass"])

    def test_needs_far_end_reference_follows_target_chain(self) -> None:
        """5. needs_far_end_reference follows target_chain."""
        mock_aec = OrderTrackerFilter("webrtc_aec", self.tracker)
        mock_aec.filter_key = "webrtc_aec"
        mock_aec.enabled = True
        filters = dict(self.filters_by_id)
        filters["webrtc_aec"] = mock_aec

        pipeline = DSPPipeline(
            filters,
            active_chain_ids=["highpass"],
            dsp_prefix=self.dsp_prefix,
        )
        self.assertFalse(pipeline.needs_far_end_reference)

        # Plan chain containing AEC (target_chain changes, active_chain does not change yet)
        pipeline.plan_chain(["highpass", "webrtc_aec"])
        self.assertNotIn(mock_aec, pipeline.active_chain)
        self.assertIn(mock_aec, pipeline.target_chain)
        self.assertTrue(pipeline.needs_far_end_reference)

        # Plan chain without AEC
        pipeline.plan_chain(["highpass"])
        self.assertNotIn(mock_aec, pipeline.target_chain)
        self.assertFalse(pipeline.needs_far_end_reference)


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

    def test_apply_dsp_snapshot_and_path(self) -> None:
        """Verify apply_dsp_snapshot and apply_dsp_path route cleanly to pipeline and child filters."""
        pipeline = DSPPipeline.create_standard(1, 48000, 480, self.config, dsp_prefix="buses.bus_1.dsp")
        hp = pipeline.filters_by_id["highpass"]

        # Apply snapshot
        pipeline.apply_dsp_snapshot({
            "vad_gate_enabled": True,
            "vad_threshold": 0.85,
            "highpass": {"enabled": True, "cutoff_hz": 120.0},
        })
        self.assertTrue(pipeline.vad_gate_enabled)
        self.assertEqual(pipeline.vad_threshold, 0.85)
        self.assertTrue(hp.enabled)
        self.assertEqual(hp._params.cutoff_hz, 120.0)

        # Apply path
        pipeline.apply_dsp_path("vad_threshold", 0.45)
        self.assertEqual(pipeline.vad_threshold, 0.45)
        pipeline.apply_dsp_path("highpass.cutoff_hz", 200.0)
        self.assertEqual(hp._params.cutoff_hz, 200.0)
        pipeline.apply_dsp_path("highpass.enabled", False)
        self.assertFalse(hp.enabled)


if __name__ == "__main__":
    unittest.main()
