"""Unit tests for dsp.spare_runtime.SpareRuntimeManager."""
from __future__ import annotations

import logging
import unittest
from unittest.mock import MagicMock

from dsp.base_filter import BaseFilter, FilterState
from dsp.spare_runtime import SpareRuntimeManager


class DummyRuntime:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.reset_called = False
        self.closed = False

    def reset(self) -> None:
        self.reset_called = True

    def close(self) -> None:
        self.closed = True


class DummyFilter(BaseFilter):
    def __init__(self) -> None:
        super().__init__(frame_samples=480, channels=1)


class TestSpareRuntimeManager(unittest.TestCase):
    def setUp(self) -> None:
        self.mgr = SpareRuntimeManager()
        self.flt = DummyFilter()
        self.logger = logging.getLogger("test.spare")

    def test_initial_state(self) -> None:
        self.assertFalse(self.mgr.has_spare)

    def test_replenish_and_swap(self) -> None:
        rt1 = DummyRuntime("active")
        self.flt._rt = rt1

        # Replenish spare
        self.mgr.replenish(self.flt, lambda: DummyRuntime("spare"), self.logger)
        self.assertTrue(self.mgr.has_spare)

        # Swap on reset
        new_rt, swapped = self.mgr.swap_on_reset(self.flt, rt1)
        self.assertTrue(swapped)
        self.assertEqual(new_rt.tag, "spare")
        self.assertEqual(self.flt._rt.tag, "spare")
        self.assertFalse(self.mgr.has_spare)

        # Old rt should be in filter graveyard
        dead = self.flt._graveyard.get_nowait()
        self.assertEqual(dead.tag, "active")

    def test_swap_fallback_when_no_spare(self) -> None:
        rt1 = DummyRuntime("active")
        self.flt._rt = rt1

        new_rt, swapped = self.mgr.swap_on_reset(self.flt, rt1)
        self.assertFalse(swapped)
        self.assertEqual(new_rt.tag, "active")
        self.assertTrue(rt1.reset_called)

    def test_replenish_failure_logs_warning_and_does_not_raise(self) -> None:
        with self.assertLogs("test.spare", level="WARNING") as cm:
            def bad_factory():
                raise RuntimeError("Factory boom")

            self.mgr.replenish(self.flt, bad_factory, self.logger)
        self.assertIn("Factory boom", cm.output[0])
        self.assertFalse(self.mgr.has_spare)

    def test_clear_releases_spare(self) -> None:
        self.mgr.replenish(self.flt, lambda: DummyRuntime("spare"), self.logger)
        spare = self.mgr.clear()
        self.assertIsNotNone(spare)
        self.assertEqual(spare.tag, "spare")
        self.assertFalse(self.mgr.has_spare)
