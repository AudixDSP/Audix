"""Phase 0 tests for unified filter lifecycle.

These tests specify the required lifecycle semantics and concurrency guarantees
defined in Audix-BugFix.md and ARCHITECTURE.md:
1. RNNoise enabled + not ready + vad_gate on -> output bit-equal to input, activity None, no mute.
2. prepare failure -> state FAILED, last_error set, logged; 100 configure() calls => 1 attempt.
3. model change during in-flight prepare -> final active model == latest; stale runtime disposed.
4. stress: audio loop of 5k frames while control thread randomly flips enabled/model;
   fake native lib records handle lifetimes; assert no process() on a freed handle.
5. prepare isolation: live _output/state buffers unchanged while prepare runs.
6. release() during prepare -> thread joined, created == freed, no late READY.
7. DeepFilter/RNNoise reset() yields a fresh native state (fake lib counts creations),
   with no allocation or native create on the audio thread.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

try:
    from dsp.base_filter import FilterState
except (ImportError, AttributeError):
    # Fallback placeholder so test can run and fail on current codebase
    class FilterState:  # type: ignore
        UNPREPARED = "UNPREPARED"
        PREPARING = "PREPARING"
        READY = "READY"
        FAILED = "FAILED"
        RELEASED = "RELEASED"

from dsp.base_filter import BaseFilter, PrepareExecutor
from dsp.filters import HighPassFilter, DeepFilterNet, RNNoiseFilter
from dsp.pipeline import DSPPipeline
from core.engine import AudioEngine
from utils.config import ConfigManager


class TestFilterLifecyclePhase0(unittest.TestCase):
    """Phase 0 tests - validating bug manifestations before refactor."""

    def test_1_rnnoise_not_ready_vad_gate_no_mute(self) -> None:
        """1. RNNoise enabled+not ready+vad_gate on -> output bit-equal to input, activity None, no mute."""
        rnnoise = RNNoiseFilter(480, {"enabled": False})
        # Manually enable without being ready
        rnnoise.enabled = True
        # Ensure it is not ready
        if hasattr(rnnoise, "_is_ready"):
            rnnoise._is_ready = False
        if hasattr(rnnoise, "_state"):
            rnnoise._state = None
        if hasattr(rnnoise, "_rt"):
            rnnoise._rt = None

        pipeline = DSPPipeline([rnnoise], enabled=True, vad_gate_enabled=True, vad_threshold=0.5)

        # Non-zero audio frame
        input_frame = np.ones((480, 1), dtype=np.float32) * 0.75
        processed, activity = pipeline.process(input_frame.copy(), apply_vad_gate=True)

        # Under the new contract:
        # If filter is enabled but not ready, activity must be None (not valid speech prob 0.0),
        # output must be bit-exact to input, and VAD gate must NOT mute it to zeros.
        self.assertIsNone(activity, "Activity metric must be None when VAD reporting filter is not ready")
        np.testing.assert_array_equal(processed, input_frame, "Bypass must be bit-exact to input")
        self.assertFalse(np.allclose(processed, 0.0), "VAD gate must not mute frames when filter is not ready")

    def test_2_prepare_failure_state_and_retry_coalescing(self) -> None:
        """2. prepare failure -> state FAILED, last_error set, logged; 100 configure() calls => 1 attempt."""
        attempt_counter = 0

        class FailingFilter(BaseFilter):
            def _build_runtime(self, gen: int):
                nonlocal attempt_counter
                attempt_counter += 1
                raise RuntimeError("Simulated DLL or model load failure")

            def _prepare(self):
                # Legacy method for current codebase
                nonlocal attempt_counter
                attempt_counter += 1
                raise RuntimeError("Simulated DLL or model load failure")

            def process(self, frame: np.ndarray, far_end_ref=None):
                return frame, None

        flt = FailingFilter()
        if hasattr(flt, "request_prepare"):
            flt.request_prepare()
        elif hasattr(flt, "trigger_prepare"):
            flt.trigger_prepare()

        time.sleep(0.1)
        if hasattr(flt, "wait_until_ready"):
            flt.wait_until_ready(timeout=0.5)

        # Check state FAILED and last_error set
        state = getattr(flt, "state", None)
        self.assertEqual(state, FilterState.FAILED, "Filter state must transition to FAILED on prepare error")
        last_error = getattr(flt, "last_error", None)
        self.assertIsNotNone(last_error, "last_error must be set on prepare failure")
        self.assertIn("Simulated DLL or model load failure", str(last_error))

        initial_attempts = attempt_counter

        # Now call configure() 100 times in rapid succession
        for i in range(100):
            flt.configure(f"dsp.failing.param_{i}", i)

        time.sleep(0.1)
        # Should NOT spam attempts without explicit retry / should coalesce or backoff
        self.assertEqual(
            attempt_counter,
            initial_attempts,
            "100 configure() calls on FAILED filter must not re-trigger prepare attempts without backoff/retry",
        )

    def test_3_model_change_during_inflight_prepare(self) -> None:
        """3. model change during in-flight prepare -> final active model == latest; stale runtime disposed."""
        disposed_runtimes = []
        created_runtimes = []

        class SlowRuntime:
            def __init__(self, model: str):
                self.model = model

            def reset(self):
                pass

            def close(self):
                disposed_runtimes.append(self.model)

        class ModelTestFilter(BaseFilter):
            def __init__(self):
                super().__init__()
                self.model_name = "Model_A"
                self.enabled = True

            def _build_runtime(self, gen: int):
                target = self.model_name
                time.sleep(0.08)  # simulate slow prepare
                rt = SlowRuntime(target)
                created_runtimes.append(target)
                return rt

            def _free_runtime(self, rt):
                if hasattr(rt, "close"):
                    rt.close()

            def _process_active(self, rt, frame, ref=None):
                return frame, getattr(rt, "model", None)

        flt = ModelTestFilter()
        # Start initial prepare for Model_A
        if hasattr(flt, "request_prepare"):
            flt.request_prepare()
        elif hasattr(flt, "trigger_prepare"):
            flt.trigger_prepare()

        # While prepare for Model_A is in-flight, change model to Model_B
        time.sleep(0.02)
        flt.model_name = "Model_B"
        if hasattr(flt, "request_prepare"):
            flt.request_prepare()
        elif hasattr(flt, "trigger_prepare"):
            flt.trigger_prepare()

        # Wait for all preparation to complete
        time.sleep(0.25)
        if hasattr(flt, "wait_until_ready"):
            flt.wait_until_ready(timeout=1.0)

        # Audio thread processes a frame to observe published runtime
        frame = np.zeros(480, dtype=np.float32)
        _, active_model = flt.process(frame)

        self.assertEqual(active_model, "Model_B", "Active model after in-flight update must be the latest (Model_B)")
        self.assertIn("Model_A", disposed_runtimes, "Stale runtime for Model_A must be disposed to graveyard")

    def test_4_stress_no_process_on_freed_handle(self) -> None:
        """4. stress: audio loop of 5k frames while control thread randomly flips enabled/model;
        fake native lib records handle lifetimes; assert no process() on a freed handle.
        """
        active_handles: set[int] = set()
        freed_handles: set[int] = set()
        use_after_free_violations: list[str] = []
        handle_seq = 0
        lock = threading.Lock()

        class FakeNativeLib:
            def __init__(self):
                self.in_process = set()

            def df_create(self, path, atten_lim, log_level):
                nonlocal handle_seq
                with lock:
                    handle_seq += 1
                    h = handle_seq
                    active_handles.add(h)
                    return h

            def df_free(self, h):
                with lock:
                    if h in self.in_process:
                        use_after_free_violations.append(f"Handle {h} freed while in df_process_frame!")
                    if h in active_handles:
                        active_handles.remove(h)
                    freed_handles.add(h)

            def df_process_frame(self, h, p_in, p_out):
                with lock:
                    if h in freed_handles:
                        use_after_free_violations.append(f"df_process_frame called on freed handle {h}!")
                    self.in_process.add(h)
                try:
                    time.sleep(0.0005)
                finally:
                    with lock:
                        self.in_process.discard(h)
                return 0.5

        fake_lib = FakeNativeLib()
        process_calls = 0

        # Hook df_process_frame to count calls
        orig_proc = fake_lib.df_process_frame
        def counting_proc(h, p_in, p_out):
            nonlocal process_calls
            with lock:
                process_calls += 1
            return orig_proc(h, p_in, p_out)
        fake_lib.df_process_frame = counting_proc

        with patch("dsp.filters.deepfilter.resolve_model_path", return_value="fake_model.tar.gz"), \
             patch.object(DeepFilterNet, "_load_library", lambda self: None):
            df = DeepFilterNet(480, {"enabled": False, "model_name": "DeepFilterNet3-LL", "atten_lim_db": 100.0, "post_filter_beta": 0.0})
            df._lib = fake_lib
            # Prime initial state
            if hasattr(df, "warm_up"):
                df.warm_up()
            elif hasattr(df, "_prepare"):
                df._prepare()
            df.enabled = True

            old_switch = sys.getswitchinterval()
            sys.setswitchinterval(0.0001)
            stop_stress = threading.Event()

            def control_worker():
                models = ["DeepFilterNet3-LL", "DeepFilterNet2"]
                idx = 0
                while not stop_stress.is_set():
                    idx = 1 - idx
                    df.configure("dsp.deepfilter.enabled", True)
                    df.configure("dsp.deepfilter.model_name", models[idx])
                    time.sleep(0.005)

            t_ctrl = threading.Thread(target=control_worker, daemon=True)
            t_ctrl.start()

            frame = np.zeros(480, dtype=np.float32)
            try:
                for _ in range(2000):
                    df.process(frame)
            finally:
                stop_stress.set()
                sys.setswitchinterval(old_switch)
                t_ctrl.join(timeout=1.0)

            self.assertEqual(
                use_after_free_violations,
                [],
                f"Detected use-after-free during audio processing: {use_after_free_violations[:5]}",
            )
            self.assertGreater(
                process_calls,
                100,
                f"Audio frames must actively process during model transitions (make-before-break), got only {process_calls}",
            )

            self.assertEqual(
                use_after_free_violations,
                [],
                f"Detected use-after-free during audio processing: {use_after_free_violations[:5]}",
            )

    def test_5_prepare_isolation_buffers_unchanged(self) -> None:
        """5. prepare isolation: live _output/state buffers unchanged while prepare runs."""
        hp = HighPassFilter(480, 1, 48000, {"enabled": False, "cutoff_hz": 100.0, "q": 0.707})
        # Poison live buffers with canary patterns
        canary_val = 987.654
        hp._output.fill(canary_val)
        hp._z1.fill(111.222)
        hp._z2.fill(333.444)

        # Run prepare
        if hasattr(hp, "_run_prepare"):
            hp._run_prepare(1)
        else:
            hp._prepare()

        # Verify live buffers were not modified during prepare
        self.assertTrue(
            np.allclose(hp._output, canary_val),
            "Live _output buffer was overwritten by prepare routine! Prepare must use private scratch.",
        )
        self.assertTrue(
            np.allclose(hp._z1, 111.222),
            "Live _z1 state buffer was modified by prepare routine!",
        )
        self.assertTrue(
            np.allclose(hp._z2, 333.444),
            "Live _z2 state buffer was modified by prepare routine!",
        )

    def test_6_release_during_prepare(self) -> None:
        """6. release() during prepare -> thread joined, created == freed, no late READY."""
        created_handles = []
        freed_handles = []
        lock = threading.Lock()

        class Handle:
            def __init__(self, hid: int):
                self.hid = hid

        class SlowAllocFilter(BaseFilter):
            def __init__(self):
                super().__init__()
                self.enabled = True
                self._hid = 0

            def _build_runtime(self, gen: int):
                time.sleep(0.1)  # slow create
                with lock:
                    self._hid += 1
                    h = Handle(self._hid)
                    created_handles.append(h)
                    return h

            def _free_runtime(self, rt):
                with lock:
                    freed_handles.append(rt)

            def process(self, frame, ref=None):
                return frame, None

        flt = SlowAllocFilter()
        if hasattr(flt, "request_prepare"):
            flt.request_prepare()
        elif hasattr(flt, "trigger_prepare"):
            flt.trigger_prepare()

        # Call release while prepare is in progress
        time.sleep(0.02)
        flt.release()

        # Wait past completion of prepare
        time.sleep(0.2)

        state = getattr(flt, "state", None)
        self.assertEqual(
            state, FilterState.RELEASED, "Filter state after release() must be RELEASED (no late transition to READY)"
        )
        self.assertFalse(flt.is_ready, "is_ready must be False after release()")
        self.assertEqual(
            len(created_handles),
            len(freed_handles),
            f"All created handles during aborted prepare must be freed ({len(created_handles)} vs {len(freed_handles)})",
        )

    def test_7_reset_fresh_native_state_no_audio_thread_alloc(self) -> None:
        """7. DeepFilter/RNNoise reset() yields a fresh native state (fake lib counts creations),
        with no allocation or native create on the audio thread.
        """
        creations_by_thread: list[str] = []
        destructions_by_thread: list[str] = []
        handle_counter = 0
        lock = threading.Lock()

        class FakeNativeLib:
            def df_create(self, path, atten_lim, log_level):
                nonlocal handle_counter
                with lock:
                    handle_counter += 1
                    creations_by_thread.append(threading.current_thread().name)
                    return handle_counter

            def df_free(self, h):
                with lock:
                    destructions_by_thread.append(threading.current_thread().name)

            def df_process_frame(self, h, p_in, p_out):
                return 0.5

            def df_set_atten_lim(self, h, lim):
                pass

            def df_set_post_filter_beta(self, h, beta):
                pass

        fake_lib = FakeNativeLib()
        df = DeepFilterNet(480, {"enabled": True, "model_name": "DeepFilterNet3-LL", "atten_lim_db": 100.0, "post_filter_beta": 0.0})
        df._lib = fake_lib

        with patch("dsp.filters.deepfilter.resolve_model_path", return_value="fake_model.tar.gz"), \
             patch.object(df, "_load_library", lambda: None):
            # Initial prepare
            if hasattr(df, "warm_up"):
                df.warm_up()
            elif hasattr(df, "_prepare"):
                df._prepare()

            initial_creations = len(creations_by_thread)
            self.assertGreaterEqual(initial_creations, 1)
            initial_handle = getattr(df, "_state", None)
            if initial_handle is None:
                rt = getattr(df, "_rt", None)
                initial_handle = getattr(rt, "handle", None) or getattr(rt, "state", None)

            audio_thread_name = "tier2-audio-thread"

            def audio_process():
                frame = np.zeros(480, dtype=np.float32)
                # Request a reset
                df.reset()
                df.process(frame)

            t_audio = threading.Thread(target=audio_process, name=audio_thread_name)
            t_audio.start()
            t_audio.join()

            # 1. Reset must yield a fresh native state
            new_handle = getattr(df, "_state", None)
            if new_handle is None:
                rt = getattr(df, "_rt", None)
                new_handle = getattr(rt, "handle", None) or getattr(rt, "state", None)

            self.assertNotEqual(
                new_handle,
                initial_handle,
                "reset() must yield a fresh native state, but handle remained identical!",
            )

            # 2. Assert that NO native create or destroy occurred on the audio thread!
            self.assertNotIn(
                audio_thread_name,
                creations_by_thread,
                "Native creation occurred on the audio thread! Violates Tier-2 real-time invariant.",
            )
            self.assertNotIn(
                audio_thread_name,
                destructions_by_thread,
                "Native destruction occurred on the audio thread! Violates Tier-2 real-time invariant.",
            )


class TestPhase4PipelineEngine(unittest.TestCase):
    """Phase 4 tests: Pipeline eager prepare, crossfading, engine telemetry, and multi-channel VAD."""

    def test_pipeline_is_prewarm(self) -> None:
        """Disabled filters with is_prewarm=False remain UNPREPARED; only enabled/is_prewarm filters prepare."""
        config = ConfigManager.load()
        config.factory_reset()
        rnnoise = RNNoiseFilter(480, {"enabled": False})
        pipeline = DSPPipeline.create_standard(1, 48000, 480, config, rnnoise)

        # All disabled filters with is_prewarm=False must remain UNPREPARED at startup
        for flt in pipeline.filters:
            if flt.filter_key != "vst3" and not getattr(flt, "enabled", False) and not getattr(flt, "is_prewarm", False):
                self.assertEqual(flt.state, FilterState.UNPREPARED)

        # Filters with is_prewarm=True or enabled=True prepare when requested
        flt_sample = pipeline.filters[0]
        flt_sample.is_prewarm = True
        pipeline.prepare()
        self.assertIn(flt_sample.state, (FilterState.PREPARING, FilterState.READY))

        config.close()

    def test_crossfade_bypass_to_active_and_active_to_bypass(self) -> None:
        """1-frame linear crossfade between bypass and active states with bit-exact steady states."""
        class RampFilter(BaseFilter):
            def __init__(self):
                super().__init__(frame_samples=480, channels=1)

            def _process_active(self, rt, frame, far_end_ref=None):
                out = np.ones_like(frame) * 1.0
                return out, None

        flt = RampFilter()
        dry_frame = np.zeros(480, dtype=np.float32)

        # 1. Steady-state bypass before prepare: bit-exact identity
        out, _ = flt.process(dry_frame.copy())
        np.testing.assert_array_equal(out, dry_frame)

        # Prepare filter and enable it
        flt.warm_up()
        # Mark as transitioning from prior bypass state
        flt._was_active = False
        flt.enabled = True

        # 2. Transition frame: Bypass -> Active
        out_trans, _ = flt.process(dry_frame.copy())
        # Sample 0 is dry (0.0), subsequent samples linearly ramp to ~1.0
        self.assertAlmostEqual(out_trans[0], 0.0, places=5)
        self.assertGreater(out_trans[-1], 0.99)
        self.assertTrue(np.all(out_trans >= 0.0) and np.all(out_trans <= 1.0))

        # 3. Steady-state active
        out_active, _ = flt.process(dry_frame.copy())
        np.testing.assert_allclose(out_active, 1.0)

        # 4. Disable: Active -> Bypass transition frame
        flt.enabled = False
        out_down, _ = flt.process(dry_frame.copy())
        self.assertAlmostEqual(out_down[0], 1.0, places=5)
        self.assertLess(out_down[-1], 0.01)

        # 5. Steady-state bypass after disable: bit-exact identity
        out_bypass, _ = flt.process(dry_frame.copy())
        np.testing.assert_array_equal(out_bypass, dry_frame)

    def test_engine_telemetry(self) -> None:
        """Engine telemetry counters: dropped_frames, max_process_ms, xruns."""
        config = ConfigManager.load()
        config.factory_reset()
        sc = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 1,
        }
        engine = AudioEngine(sc, config)
        try:
            self.assertEqual(engine.dropped_frames, 0)
            self.assertEqual(engine.max_process_ms, 0.0)
            self.assertEqual(engine.xruns, 0)

            # Driver callback reports xruns
            engine.input_callback(np.zeros((480, 1), dtype=np.float32), 480, None, status=1)
            self.assertEqual(engine.xruns, 1)
            engine.output_callback(np.zeros((480, 1), dtype=np.float32), 480, None, status=1)
            self.assertEqual(engine.xruns, 2)

            # Driver drops frames on channel mismatch / capacity
            engine.input_callback(np.zeros((480, 99), dtype=np.float32), 480, None, status=0)
            self.assertGreater(engine.dropped_frames, 0)

            # Process a frame to record max_process_ms
            chunk = np.zeros((480, 1), dtype=np.float32)
            engine._process_mono(chunk, 480)
            self.assertGreater(engine.max_process_ms, 0.0)

            # Reset telemetry
            engine.reset_telemetry()
            self.assertEqual(engine.dropped_frames, 0)
            self.assertEqual(engine.max_process_ms, 0.0)
            self.assertEqual(engine.xruns, 0)
        finally:
            engine.stop()
            config.close()

    def test_process_multi_vad_averaging(self) -> None:
        """Multi-channel VAD averaging: inactive channels returning None do not dilute speech probability."""
        config = ConfigManager.load()
        config.factory_reset()
        config.set("dsp.vad_gate_enabled", True)
        config.set("dsp.vad_threshold", 0.5)

        sc = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 2,
            "out_channels": 2,
        }
        engine = AudioEngine(sc, config)
        try:
            # Channel 0 active speech (prob 0.8), Channel 1 inactive (prob None)
            engine._pipelines[0].process = MagicMock(return_value=(np.ones(480, dtype=np.float32) * 0.7, 0.8))
            engine._pipelines[1].process = MagicMock(return_value=(np.ones(480, dtype=np.float32) * 0.7, None))

            chunk = np.ones((480, 2), dtype=np.float32)
            engine._process_multi(chunk, 480)

            # Should NOT be muted because average probability is 0.8 / 1 = 0.8 >= 0.5
            # If channel 1 incorrectly returned 0.0, average would be 0.4 < 0.5 and mute to 0.0
            self.assertFalse(np.allclose(engine._multi_processed, 0.0))
        finally:
            engine.stop()
            config.close()


class TestFilterLifecycleBugFixes(unittest.TestCase):
    """Tests for PrepareExecutor leak, FAILED retry on configure, and stale _was_active reset fix."""

    def test_prepare_executor_unregister_on_release(self) -> None:
        """1. Light filter request_prepare + wait_until_ready is in registered_filters; release() removes it."""
        flt = HighPassFilter(480, 1, 48000, {"enabled": True, "cutoff_hz": 100.0, "q": 0.707})
        flt.request_prepare()
        self.assertTrue(flt.wait_until_ready(timeout=2.0))
        executor = PrepareExecutor.shared()
        with executor._reg_lock:
            self.assertIn(flt, executor._registered_filters)
        flt.release()
        with executor._reg_lock:
            self.assertNotIn(flt, executor._registered_filters)

    def test_failed_filter_recovers_on_reenable(self) -> None:
        """2. Subclass BaseFilter with _build_runtime raising on 1st call and succeeding after; configure off then on reaches READY."""
        class FlakyFilter(BaseFilter):
            filter_key = "flaky"

            def __init__(self) -> None:
                super().__init__(480, 1)
                self.calls = 0

            def _build_runtime(self, gen: int):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("First call fails")
                return object()

            def _free_runtime(self, rt):
                pass

            def _process_active(self, rt, frame, far_end_ref=None):
                return frame, None

        flt = FlakyFilter()
        flt.enabled = True
        flt.request_prepare()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and flt.state != FilterState.FAILED:
            time.sleep(0.005)
        self.assertEqual(flt.state, FilterState.FAILED)

        flt.configure("dsp.flaky.enabled", False)
        self.assertFalse(flt.enabled)
        self.assertEqual(flt.state, FilterState.FAILED)

        flt.configure("dsp.flaky.enabled", True)
        self.assertTrue(flt.enabled)
        self.assertTrue(flt.wait_until_ready(timeout=2.0))
        self.assertEqual(flt.state, FilterState.READY)

    def test_disabled_active_filter_reset_no_blip(self) -> None:
        """3. Ready active filter, process a few frames, disable, request_reset, output equals input bit-exactly."""
        class InvertFilter(BaseFilter):
            filter_key = "invert"

            def __init__(self) -> None:
                super().__init__(480, 1)

            def _build_runtime(self, gen: int):
                return object()

            def _process_active(self, rt, frame, far_end_ref=None):
                return -frame, None

        flt = InvertFilter()
        flt.warm_up()
        flt.enabled = True

        frame = np.ones((480, 1), dtype=np.float32) * 0.5
        for _ in range(5):
            out, _ = flt.process(frame.copy())
            np.testing.assert_allclose(out, -0.5)

        flt.enabled = False
        flt.request_reset()

        out, _ = flt.process(frame.copy())
        np.testing.assert_array_equal(out, frame)

    def test_retire_and_unretire_crossfade_lifecycle(self) -> None:
        """A BaseFilter subclass whose _process_active returns zeros (mute) and an input frame of 0.5:
        after retire() the next processed frame is a non-identity crossfade (first sample 0.0, last sample close to 0.5),
        the frame after that is bit-identical to the input; after unretire() it fades back in."""
        class MuteFilter(BaseFilter):
            filter_key = "mute"

            def __init__(self) -> None:
                super().__init__(480, 1)

            def _build_runtime(self, gen: int):
                return object()

            def _process_active(self, rt, frame, far_end_ref=None):
                return np.zeros_like(frame), None

        flt = MuteFilter()
        flt.warm_up()
        flt.enabled = True

        input_frame = np.ones((480, 1), dtype=np.float32) * 0.5

        # Settle in active state (mute filter returns zeros)
        for _ in range(3):
            out, _ = flt.process(input_frame.copy())
            np.testing.assert_allclose(out, 0.0)

        # 1. After retire(): next processed frame is a non-identity crossfade (Active -> Bypass)
        flt.retire()
        out_fade_out, _ = flt.process(input_frame.copy())
        self.assertAlmostEqual(float(out_fade_out[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(out_fade_out[-1, 0]), 0.5 * 479 / 480, places=4)
        self.assertFalse(np.allclose(out_fade_out, 0.0))
        self.assertFalse(np.allclose(out_fade_out, 0.5))

        # 2. Frame after that: bit-identical to the input (steady-state bypass)
        out_bypass, _ = flt.process(input_frame.copy())
        np.testing.assert_array_equal(out_bypass, input_frame)

        # 3. After unretire(): fades back in (Bypass -> Active)
        flt.unretire()
        out_fade_in, _ = flt.process(input_frame.copy())
        self.assertAlmostEqual(float(out_fade_in[0, 0]), 0.5, places=5)
        self.assertAlmostEqual(float(out_fade_in[-1, 0]), 0.5 * (1.0 - 479 / 480), places=4)
        self.assertFalse(np.allclose(out_fade_in, 0.0))
        self.assertFalse(np.allclose(out_fade_in, 0.5))

        # Next frame is steady-state active (zeros)
        out_active_again, _ = flt.process(input_frame.copy())
        np.testing.assert_allclose(out_active_again, 0.0)


if __name__ == "__main__":
    unittest.main()
