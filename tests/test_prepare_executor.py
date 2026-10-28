"""Tests for faster filter preparation: worker pool, primary-first loading, and per-filter exclusivity."""
from __future__ import annotations

import threading
import time
import unittest
from typing import Any
from unittest.mock import patch
import numpy as np

from dsp.base_filter import BaseFilter, FilterState, PrepareExecutor
from dsp.filters import DeepFilterNet, RNNoiseFilter
from utils.config import ConfigManager


class TestPrepareExecutorWorkerPool(unittest.TestCase):
    """Test suite for PrepareExecutor worker pool, primary-first loading, and concurrency invariants."""

    def tearDown(self) -> None:
        # Restore default pool size
        PrepareExecutor.configure(1)

    def test_config_prepare_workers_validation(self) -> None:
        """Validate performance.prepare_workers bounds [1, 4] and reject invalid values."""
        base_cfg: dict[str, Any] = {
            "audio": {"target_rate": 48000, "frame_ms": 10, "queue_capacity": 64},
            "performance": {"prepare_workers": 2},
        }
        ConfigManager._validate(base_cfg)

        for valid_w in (1, 2, 3, 4):
            cfg = {"audio": base_cfg["audio"], "performance": {"prepare_workers": valid_w}}
            ConfigManager._validate(cfg)

        for bad_w in (0, 5, -1, "2", True, False, 1.5):
            cfg = {"audio": base_cfg["audio"], "performance": {"prepare_workers": bad_w}}
            with self.assertRaises(ValueError, msg=f"Should reject prepare_workers={bad_w}"):
                ConfigManager._validate(cfg)

    def test_pool_parallelism_4_filters(self) -> None:
        """4 filters with _build_runtime sleeping 0.2 s and 2 workers finish in < 0.55 s total (vs ~0.8 s on 1 worker)."""
        PrepareExecutor.configure(2)
        executor = PrepareExecutor.shared()
        self.assertEqual(len(executor._workers), 2)

        class SleepFilter(BaseFilter):
            def __init__(self) -> None:
                super().__init__(480, 1)

            def _build_runtime(self, gen: int) -> Any:
                time.sleep(0.2)
                return object()

        filters = [SleepFilter() for _ in range(4)]
        t0 = time.perf_counter()
        for f in filters:
            f.request_prepare()

        for f in filters:
            self.assertTrue(f.wait_until_ready(timeout=2.0))
            self.assertEqual(f.state, FilterState.READY)
            self.assertGreaterEqual(f.last_prepare_ms, 180.0)
        elapsed = time.perf_counter() - t0

        for f in filters:
            f.release()

        self.assertLess(
            elapsed, 0.55,
            f"4 filters with 0.2s build should finish in < 0.55s on 2 workers, took {elapsed:.3f}s"
        )

    def test_per_filter_exclusivity_rapid_requests(self) -> None:
        """The same filter requested 3 times quickly never has overlapping _build_runtime calls
        (counter under a lock) and ends READY with the newest generation's runtime; stale results go to graveyard and are freed.
        """
        PrepareExecutor.configure(2)

        lock = threading.Lock()
        active_calls = 0
        max_active = 0
        created_gens: list[int] = []
        freed_gens: list[int] = []

        class MockRuntime:
            def __init__(self, gen: int) -> None:
                self.gen = gen
                self.closed = False

            def close(self) -> None:
                with lock:
                    self.closed = True
                    freed_gens.append(self.gen)

        class ExclusiveFilter(BaseFilter):
            def __init__(self) -> None:
                super().__init__(480, 1)

            def _build_runtime(self, gen: int) -> Any:
                nonlocal active_calls, max_active
                with lock:
                    active_calls += 1
                    if active_calls > max_active:
                        max_active = active_calls
                    created_gens.append(gen)
                try:
                    time.sleep(0.06)
                    return MockRuntime(gen)
                finally:
                    with lock:
                        active_calls -= 1

            def _free_runtime(self, rt: Any) -> None:
                if rt is not None and hasattr(rt, "close"):
                    rt.close()

        flt = ExclusiveFilter()
        # Rapid 3 requests
        flt.request_prepare()
        time.sleep(0.005)
        flt.request_prepare()
        flt.request_prepare()

        self.assertTrue(flt.wait_until_ready(timeout=3.0))
        self.assertEqual(flt.state, FilterState.READY)
        self.assertEqual(max_active, 1, "Two workers executed _build_runtime concurrently for the same filter!")

        # Process a frame to commit pending runtime to Tier-2
        flt.enabled = True
        frame = np.zeros(480, dtype=np.float32)
        flt.process(frame)
        self.assertIsNotNone(flt._rt)
        self.assertEqual(flt._rt.gen, flt._cfg_gen, "Active runtime must belong to the latest generation")

        # Stale runtime from generation 1 must have been freed
        with lock:
            self.assertIn(1, freed_gens, "Stale runtime from gen 1 must be freed via graveyard")
            self.assertNotIn(flt._cfg_gen, freed_runtimes := freed_gens, "Active latest runtime must not be freed")

        flt.release()

    def test_release_during_inflight_prepare(self) -> None:
        """release() during an in-flight prepare frees the runtime exactly once; state RELEASED."""
        PrepareExecutor.configure(2)

        lock = threading.Lock()
        freed_runtimes: list[int] = []

        class MockRuntime:
            def __init__(self, gen: int) -> None:
                self.gen = gen

            def close(self) -> None:
                with lock:
                    freed_runtimes.append(self.gen)

        class InFlightReleaseFilter(BaseFilter):
            def __init__(self) -> None:
                super().__init__(480, 1)

            def _build_runtime(self, gen: int) -> Any:
                time.sleep(0.1)
                return MockRuntime(gen)

            def _free_runtime(self, rt: Any) -> None:
                if rt is not None and hasattr(rt, "close"):
                    rt.close()

        flt = InFlightReleaseFilter()
        flt.request_prepare()
        time.sleep(0.02)
        flt.release()

        # Wait past completion of prepare
        time.sleep(0.2)
        self.assertEqual(flt.state, FilterState.RELEASED)
        self.assertFalse(flt.is_ready)
        with lock:
            self.assertEqual(len(freed_runtimes), 1, "Runtime built during release must be freed exactly once")

    def test_raising_build_runtime_and_retry(self) -> None:
        """A raising _build_runtime leads to FAILED with last_error set; a later retry succeeds; workers survive exceptions."""
        PrepareExecutor.configure(2)

        class FlakyFilter(BaseFilter):
            def __init__(self) -> None:
                super().__init__(480, 1)
                self.attempt = 0

            def _build_runtime(self, gen: int) -> Any:
                self.attempt += 1
                if self.attempt == 1:
                    raise RuntimeError("Native initialization failed")
                return object()

        flt = FlakyFilter()
        flt.request_prepare()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and flt.state != FilterState.FAILED:
            time.sleep(0.01)
        self.assertEqual(flt.state, FilterState.FAILED)
        self.assertIsNotNone(flt.last_error)
        self.assertIn("Native initialization failed", flt.last_error)

        # Retry succeeds
        flt.retry()
        self.assertTrue(flt.wait_until_ready(timeout=2.0))
        self.assertEqual(flt.state, FilterState.READY)
        self.assertIsNone(flt.last_error)

        # Ensure workers survived exception: submit another filter and verify it prepares
        class HealthyFilter(BaseFilter):
            def _build_runtime(self, gen: int) -> Any:
                return object()

        healthy = HealthyFilter()
        healthy.request_prepare()
        self.assertTrue(healthy.wait_until_ready(timeout=2.0))
        self.assertEqual(healthy.state, FilterState.READY)

        flt.release()
        healthy.release()

    def test_deepfilter_primary_first_and_replenish(self) -> None:
        """DeepFilter with mocked native lib: READY after ONE native create call;
        spare appears afterwards; _handle_active_reset consumes spare and requests replenish."""
        PrepareExecutor.configure(2)

        lock = threading.Lock()
        create_calls = 0
        creations_before_ready = 0
        df: Any = None

        class FakeNativeDF:
            def df_create(self, path, atten_lim, log_level):
                nonlocal create_calls, creations_before_ready
                with lock:
                    create_calls += 1
                    if df is None or df.state != FilterState.READY:
                        creations_before_ready += 1
                    return create_calls

            def df_free(self, handle):
                pass

            def df_process_frame(self, handle, p_in, p_out):
                return 1.0

            def df_set_atten_lim(self, handle, lim):
                pass

            def df_set_post_filter_beta(self, handle, beta):
                pass

        fake_lib = FakeNativeDF()

        with patch("dsp.filters.deepfilter.resolve_model_path", return_value="mock.tar.gz"), \
             patch.object(DeepFilterNet, "_load_library", lambda self: setattr(self, "_lib", fake_lib)):
            df = DeepFilterNet(480, {"enabled": False, "model_name": "DeepFilterNet3-LL", "atten_lim_db": 100.0, "post_filter_beta": 0.0})
            df._lib = fake_lib

            # Request prepare
            df.request_prepare()
            self.assertTrue(df.wait_until_ready(timeout=2.0))
            self.assertEqual(df.state, FilterState.READY)

            # Assert READY after ONE native create call!
            with lock:
                self.assertEqual(creations_before_ready, 1, "Primary-first: filter must be READY after 1 native create call")

            # Spare appears afterwards via background replenish
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and df._spare_rt is None:
                time.sleep(0.01)
            self.assertIsNotNone(df._spare_rt, "Spare runtime must appear asynchronously after READY")
            with lock:
                self.assertEqual(create_calls, 2, "Second create call must be for the spare runtime")

            # Reset: audio thread consumes spare and requests replenish
            initial_spare = df._spare_rt
            df._handle_active_reset(df._rt)
            self.assertIsNone(df._spare_rt, "Spare runtime must be consumed by reset")
            self.assertIs(df._rt, initial_spare, "Audio thread must adopt the spare runtime")

            # Verify spare is replenished asynchronously
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and df._spare_rt is None:
                time.sleep(0.01)
            self.assertIsNotNone(df._spare_rt, "Spare must be replenished after consumption")
            with lock:
                self.assertEqual(create_calls, 3, "Third create call must replenish the consumed spare")

            df.release()

    def test_rnnoise_primary_first_and_replenish(self) -> None:
        """RNNoise with mocked native lib: READY after ONE native create call;
        spare appears afterwards; _handle_active_reset consumes spare and requests replenish."""
        PrepareExecutor.configure(2)

        lock = threading.Lock()
        create_calls = 0
        creations_before_ready = 0
        rn: Any = None

        def fake_create(cfg):
            nonlocal create_calls, creations_before_ready
            with lock:
                create_calls += 1
                if rn is None or rn.state != FilterState.READY:
                    creations_before_ready += 1
                return create_calls

        def fake_destroy(state):
            pass

        def fake_process(state, p_out, p_in):
            return 0.8

        def mock_load(self):
            self._fn_create = fake_create
            self._fn_destroy = fake_destroy
            self._fn_process = fake_process

        with patch.object(RNNoiseFilter, "_load_library", mock_load):
            rn = RNNoiseFilter(480, {"enabled": False})

            rn.request_prepare()
            self.assertTrue(rn.wait_until_ready(timeout=2.0))
            self.assertEqual(rn.state, FilterState.READY)

            # Assert READY after ONE native create call!
            with lock:
                self.assertEqual(creations_before_ready, 1, "Primary-first: filter must be READY after 1 native create call")

            # Spare appears afterwards via background replenish
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and rn._spare_rt is None:
                time.sleep(0.01)
            self.assertIsNotNone(rn._spare_rt, "Spare runtime must appear asynchronously after READY")
            with lock:
                self.assertEqual(create_calls, 2, "Second create call must be for the spare runtime")

            # Reset: audio thread consumes spare and requests replenish
            initial_spare = rn._spare_rt
            rn._handle_active_reset(rn._rt)
            self.assertIsNone(rn._spare_rt, "Spare runtime must be consumed by reset")
            self.assertIs(rn._rt, initial_spare, "Audio thread must adopt the spare runtime")

            # Verify spare is replenished asynchronously
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and rn._spare_rt is None:
                time.sleep(0.01)
            self.assertIsNotNone(rn._spare_rt, "Spare must be replenished after consumption")
            with lock:
                self.assertEqual(create_calls, 3, "Third create call must replenish the consumed spare")

            rn.release()

    def test_concurrent_drain_all_graveyards_no_double_free(self) -> None:
        """Concurrent _drain_all_graveyards does not double-free."""
        PrepareExecutor.configure(2)
        executor = PrepareExecutor.shared()

        lock = threading.Lock()
        double_free_detected = False

        class CountedRuntime:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.freed = False

            def close(self) -> None:
                nonlocal double_free_detected
                with lock:
                    if self.freed:
                        double_free_detected = True
                    self.freed = True

        class GraveyardFilter(BaseFilter):
            def __init__(self) -> None:
                super().__init__(480, 1)

            def _free_runtime(self, rt: Any) -> None:
                if rt is not None and hasattr(rt, "close"):
                    rt.close()

        flt = GraveyardFilter()
        runtimes = [CountedRuntime(i) for i in range(100)]
        for r in runtimes:
            flt._graveyard.put(r)

        with executor._reg_lock:
            executor._registered_filters.add(flt)

        errors: list[Exception] = []

        def drain_worker() -> None:
            try:
                for _ in range(50):
                    executor._drain_all_graveyards()
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=drain_worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        flt.release()
        self.assertEqual(errors, [])
        self.assertFalse(double_free_detected, "Double-free detected during concurrent _drain_all_graveyards!")
        for r in runtimes:
            self.assertTrue(r.freed, f"Runtime {r.idx} was not freed")

    def test_enable_to_ready_latency_benchmark(self) -> None:
        """Benchmark: measure enable->READY time with a simulated 100 ms model load."""
        PrepareExecutor.configure(2)

        class SimulatedModelFilter(BaseFilter):
            def _build_runtime(self, gen: int) -> Any:
                time.sleep(0.1)  # 100 ms load
                return object()

        flt = SimulatedModelFilter(480, 1)
        t0 = time.perf_counter()
        flt.request_prepare()
        self.assertTrue(flt.wait_until_ready(timeout=2.0))
        ready_ms = (time.perf_counter() - t0) * 1000.0

        flt.release()
        # With primary-first, only 1 load (100 ms) occurs before READY, not 2 (200 ms).
        self.assertLess(ready_ms, 160.0, f"Primary-first prepare should be ready in ~100 ms, took {ready_ms:.1f} ms")
        print(f"\n[BENCHMARK] Simulated 100ms model load -> READY in {ready_ms:.1f} ms (expected ~100 ms vs previous ~200 ms)")


if __name__ == "__main__":
    unittest.main()
