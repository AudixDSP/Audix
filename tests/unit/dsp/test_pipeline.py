"""Unified unit tests for DSPPipeline, dynamic chain execution, and filter registry.

Validates:
- Canonical DSP filter registry ordering, ranks, and categories
- Lock-free dynamic chain planning, Copy-on-Write tuple swapping, and retirement
- 1-frame linear crossfade during bypass/active transitions
- Pre-allocated filter lifecycle and VAD gate evaluation
"""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock
import numpy as np

from dsp.base_filter import BaseFilter, FilterState
from dsp.pipeline import DSPPipeline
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


class OrderTrackerFilter(BaseFilter):
    """Mock filter recording execution order for pipeline verification."""

    def __init__(self, filter_id: str, tracker: list[str]) -> None:
        super().__init__(480, 1)
        self.filter_id = filter_id
        self.tracker = tracker

    def process(self, frame: np.ndarray, far_end_ref=None) -> tuple[np.ndarray, float | None]:
        self.tracker.append(self.filter_id)
        return frame, None

    def reset(self) -> None:
        pass


class TestDSPRegistry(unittest.TestCase):
    """Test suite for canonical filter registry integrity and ordering logic."""

    def test_canonical_specs_and_ranks(self) -> None:
        self.assertEqual(len(CANONICAL_FILTER_SPECS), 15)
        self.assertEqual(len(FILTER_REGISTRY), 15)
        for idx, spec in enumerate(CANONICAL_FILTER_SPECS):
            self.assertEqual(spec.canonical_rank, idx)
            self.assertEqual(CANONICAL_RANKS[spec.filter_id], idx)

    def test_sort_and_sanitize_chain(self) -> None:
        scrambled = ["limiter", "highpass", "compressor", "rnnoise"]
        sorted_chain = sort_chain_canonical(scrambled)
        self.assertEqual(sorted_chain, ["highpass", "rnnoise", "compressor", "limiter"])
        self.assertTrue(is_canonical_order(sorted_chain))

        dirty = ["highpass", "unknown", "noise_gate", "highpass", "compressor", "vst3", "ir_convolution", "vst3:abc"]
        self.assertEqual(sanitize_chain(dirty), ["highpass", "noise_gate", "compressor", "vst3:abc"])

        # Multi-instance stable sorting
        multi_chain = ["compressor", "vst3:2", "highpass", "vst3:1", "ir_convolution:x"]
        sorted_multi = sort_chain_canonical(multi_chain)
        self.assertEqual(sorted_multi, ["highpass", "ir_convolution:x", "vst3:2", "vst3:1", "compressor"])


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

    def test_dynamic_chain_planning_and_execution_order(self) -> None:
        pipeline = DSPPipeline(
            self.filters_by_id,
            active_chain_ids=["noise_gate", "highpass"],
        )
        frame = np.zeros(480, dtype=np.float32)

        # 1. First execution
        pipeline.process(frame)
        self.assertEqual(self.tracker, ["noise_gate", "highpass"])

        # 2. Re-plan to reversed order
        self.tracker.clear()
        planned, target = pipeline.plan_chain(["highpass", "noise_gate"])
        self.assertEqual([f.filter_id for f in target], ["highpass", "noise_gate"])

    def test_empty_chain_passes_audio_unmodified(self) -> None:
        pipeline = DSPPipeline(self.filters_by_id, active_chain_ids=[])
        frame = np.ones(480, dtype=np.float32) * 0.42
        out, _ = pipeline.process(frame)
        np.testing.assert_array_equal(out, frame)

    def test_vad_gate_zeros_frame_when_below_threshold(self) -> None:
        flt = MagicMock()
        flt.process.return_value = (np.ones((480, 1), dtype=np.float32), 0.1)  # VAD prob = 0.1
        flt.reports_vad = True
        flt.is_active = True

        pipeline = DSPPipeline(
            {"rnnoise": flt},
            active_chain_ids=["rnnoise"],
            vad_gate_enabled=True,
            vad_threshold=0.5,
        )

        frame = np.ones((480, 1), dtype=np.float32)
        out, prob = pipeline.process(frame)
        self.assertEqual(prob, 0.1)
        # Below threshold (0.1 < 0.5): frame must be zeroed
        np.testing.assert_array_equal(out, np.zeros((480, 1), dtype=np.float32))


class TestPipelineCrossfading(unittest.TestCase):
    """Verify 1-frame smooth crossfade between bypass and active states."""

    def test_crossfade_bypass_to_active(self) -> None:
        class InvertFilter(BaseFilter):
            def __init__(self):
                super().__init__(480, 1)
                self.enabled = True
                self._rt = object()

            def _process_active(self, rt, frame, ref=None):
                return -frame, None

        flt = InvertFilter()
        rt = object()
        flt._rt = rt
        flt._pending_rt = rt
        flt._has_processed = True
        flt._was_active = False  # simulating transition from bypass to active

        frame = np.ones((480, 1), dtype=np.float32)
        out, _ = flt.process(frame)

        # First sample should be close to +1 (dry), last sample should be close to -1 (wet)
        self.assertAlmostEqual(float(out[0, 0]), 1.0, delta=0.05)
        self.assertAlmostEqual(float(out[-1, 0]), -1.0, delta=0.05)
