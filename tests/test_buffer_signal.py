"""Tests for event-driven signaling in BoundedFrameQueue."""
from __future__ import annotations

import queue
import random
import threading
import time
from time import perf_counter_ns
import unittest

import numpy as np

from core.buffer import BoundedFrameQueue
from core.engine import AudioEngine
from utils.config import ConfigManager


class CountingLock:
    """Wrapper around threading.Lock to count acquire calls."""

    def __init__(self, target_lock: threading.Lock) -> None:
        self._target = target_lock
        self.acquire_count = 0

    def acquire(self, *args, **kwargs):
        self.acquire_count += 1
        return self._target.acquire(*args, **kwargs)

    def release(self, *args, **kwargs):
        return self._target.release(*args, **kwargs)

    def locked(self):
        return self._target.locked()


class TestBufferSignal(unittest.TestCase):
    """Verify event-driven signaling behavior in BoundedFrameQueue."""

    def test_no_lost_wakeups(self) -> None:
        """1. No lost wake-ups: producer commits 5,000 sequence-numbered frames

        with randomized 0-3 ms gaps; consumer receives all 5,000 in order via get(timeout=1).
        """
        total_frames = 5000
        q = BoundedFrameQueue(capacity=64, frame_shape=(480, 1), signal_consumer=True)
        received = []
        errors = []

        def consumer() -> None:
            try:
                for _ in range(total_frames):
                    slot, rows = q.get(timeout=1.0)
                    seq = int(slot[0, 0])
                    received.append(seq)
            except Exception as e:
                errors.append(e)

        consumer_thread = threading.Thread(target=consumer)
        consumer_thread.start()

        for seq in range(total_frames):
            while True:
                slot = q.reserve_write()
                if slot.shape[0] > 0:
                    slot[0, 0] = seq
                    q.commit_write(480)
                    break
                time.sleep(0.0005)
            # Randomized gap: 0 to 3 ms every few frames to simulate irregular audio/bursts
            if seq % 20 == 0:
                time.sleep(random.uniform(0.0, 0.003))

        consumer_thread.join(timeout=10.0)
        self.assertFalse(consumer_thread.is_alive(), "Consumer thread timed out")
        self.assertEqual(len(errors), 0, f"Consumer caught errors: {errors}")
        self.assertEqual(len(received), total_frames)
        self.assertEqual(received, list(range(total_frames)))

    def test_wake_latency(self) -> None:
        """2. Wake latency: 500 iterations of commit->get return with perf_counter_ns;

        assert p99 < 5 ms and median < 1 ms (generous thresholds; print measured values).
        """
        iterations = 500
        q = BoundedFrameQueue(capacity=16, frame_shape=(480, 1), signal_consumer=True)
        latencies_ns = []

        # Consumer waits in get(timeout=1.0), producer sends timestamp inside frame or shared var
        t_commit_ns = 0

        for _ in range(iterations):
            consumed = threading.Event()
            latency_holder = [0]

            def consumer() -> None:
                slot, rows = q.get(timeout=1.0)
                t_recv = perf_counter_ns()
                latency_holder[0] = t_recv - t_commit_ns
                consumed.set()

            ct = threading.Thread(target=consumer)
            ct.start()
            # Brief pause so consumer is blocked in self._wake.acquire()
            time.sleep(0.001)

            slot = q.reserve_write()
            slot[0, 0] = 1.0
            t_commit_ns = perf_counter_ns()
            q.commit_write(480)

            consumed.wait(timeout=1.0)
            ct.join(timeout=1.0)
            latencies_ns.append(latency_holder[0])

        latencies_ms = np.array(latencies_ns) / 1e6
        median_ms = float(np.median(latencies_ms))
        p99_ms = float(np.percentile(latencies_ms, 99))
        print(f"\n[test_wake_latency] median: {median_ms:.4f} ms, p99: {p99_ms:.4f} ms")

        self.assertLess(median_ms, 1.0, f"Median latency {median_ms:.3f} ms exceeds 1.0 ms")
        self.assertLess(p99_ms, 5.0, f"p99 latency {p99_ms:.3f} ms exceeds 5.0 ms")

    def test_timeout_semantics(self) -> None:
        """3. Timeout semantics: get(timeout=0.05) on an empty signaled queue

        raises queue.Empty after >= 0.045 s and < 0.2 s.
        """
        q = BoundedFrameQueue(capacity=16, frame_shape=(480, 1), signal_consumer=True)
        t0 = time.monotonic()
        with self.assertRaises(queue.Empty):
            q.get(timeout=0.05)
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, 0.045, f"Elapsed {elapsed} s was less than 0.045 s")
        self.assertLess(elapsed, 0.2, f"Elapsed {elapsed} s was >= 0.2 s")

    def test_stale_signal(self) -> None:
        """4. Stale signal: commit one frame, consume it with get_nowait() (no acquire),

        then get(timeout=0.05) must raise Empty (no garbage, no hang).
        """
        q = BoundedFrameQueue(capacity=16, frame_shape=(480, 1), signal_consumer=True)
        slot = q.reserve_write()
        slot[0, 0] = 42.0
        q.commit_write(480)

        # Consume via get_nowait() - queue is now empty, but lock was unlocked by commit_write
        read_slot, rows = q.get_nowait()
        self.assertEqual(read_slot[0, 0], 42.0)
        self.assertTrue(q.empty())

        # Calling get(timeout=0.05): it should observe lock was unlocked, attempt acquire,
        # notice queue is still empty, and on next iteration wait until deadline and raise Empty
        t0 = time.monotonic()
        with self.assertRaises(queue.Empty):
            q.get(timeout=0.05)
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, 0.045)
        self.assertLess(elapsed, 0.2)

    def test_wake_interrupts_wait_for_data(self) -> None:
        """5. wake() interrupts a blocked wait_for_data(5.0): returns False within 100 ms

        when the queue is empty.
        """
        q = BoundedFrameQueue(capacity=16, frame_shape=(480, 1), signal_consumer=True)
        result = [None]
        t_finish = [0.0]

        def waiter() -> None:
            t0 = time.monotonic()
            res = q.wait_for_data(timeout=5.0)
            t_finish[0] = time.monotonic() - t0
            result[0] = res

        t = threading.Thread(target=waiter)
        t.start()

        # Allow waiter to block in wait_for_data
        time.sleep(0.02)
        q.wake()

        t.join(timeout=1.0)
        self.assertFalse(t.is_alive())
        self.assertFalse(result[0])
        self.assertLess(t_finish[0], 0.1, f"wait_for_data took {t_finish[0]} s to interrupt; expected < 0.1 s")

    def test_legacy_mode_unchanged(self) -> None:
        """6. Legacy mode (signal_consumer=False): behavior and existing tests unchanged."""
        q = BoundedFrameQueue(capacity=4, frame_shape=(480, 1), signal_consumer=False)
        self.assertIsNone(q._wake)

        slot = q.reserve_write()
        slot.fill(1.5)
        self.assertTrue(q.commit_write(480))

        read_slot, rows = q.get(timeout=0.1)
        self.assertEqual(rows, 480)
        self.assertEqual(read_slot[0, 0], 1.5)

        with self.assertRaises(queue.Empty):
            q.get(timeout=0.02)

    def test_idle_wake_count(self) -> None:
        """7. Idle wake count: with a counting wrapper on the lock, 1 s of idleness

        with timeout=0.1 yields at most 12 acquire calls.
        """
        q = BoundedFrameQueue(capacity=16, frame_shape=(480, 1), signal_consumer=True)
        wrapped_lock = CountingLock(q._wake)
        q._wake = wrapped_lock

        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:
            try:
                q.get(timeout=0.1)
            except queue.Empty:
                pass

        print(f"\n[test_idle_wake_count] acquire calls in 1s: {wrapped_lock.acquire_count}")
        self.assertLessEqual(wrapped_lock.acquire_count, 12)
        self.assertGreaterEqual(wrapped_lock.acquire_count, 8)

    def test_engine_stop_and_reset_speed_idle(self) -> None:
        """8. Engine: AudioEngine.stop() with no input traffic returns in under 0.5 s;

        reset_state() with no input traffic is consumed within 0.5 s.
        """
        config = ConfigManager.load()
        config.factory_reset()
        stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }
        engine = AudioEngine(stream_config, config)
        try:
            # Test reset_state() with no input traffic
            engine.reset_state()
            t0 = time.monotonic()
            while engine._reset_requested.is_set():
                if time.monotonic() - t0 > 0.5:
                    self.fail("reset_state() took longer than 0.5 s to be consumed by processing loop")
                time.sleep(0.01)

            # Test stop() with no input traffic
            t_stop0 = time.monotonic()
            engine.stop()
            stop_elapsed = time.monotonic() - t_stop0
            print(f"\n[test_engine_stop] elapsed: {stop_elapsed:.4f} s")
            self.assertLess(stop_elapsed, 0.5, f"engine.stop() took {stop_elapsed:.4f} s; expected < 0.5 s")
        finally:
            if engine.running.is_set():
                engine.stop()
            config.factory_reset()
            config.close()

    def test_concurrency_soak(self) -> None:
        """9. Concurrency soak: several queues with dummy consumers and a hammering producer

        for 3 s: no exceptions, no deadlock.
        """
        stop_event = threading.Event()
        errors = []
        queues = [
            BoundedFrameQueue(capacity=32, frame_shape=(480, 1), signal_consumer=True)
            for _ in range(4)
        ]

        def consumer(q: BoundedFrameQueue) -> None:
            while not stop_event.is_set():
                try:
                    slot, rows = q.get(timeout=0.02)
                except queue.Empty:
                    pass
                except Exception as exc:
                    errors.append(exc)
                    break

        def producer(q: BoundedFrameQueue) -> None:
            while not stop_event.is_set():
                try:
                    slot = q.reserve_write()
                    if slot.shape[0] > 0:
                        slot.fill(1.0)
                        q.commit_write(480)
                    else:
                        time.sleep(0.0001)
                except Exception as exc:
                    errors.append(exc)
                    break

        threads = []
        for q in queues:
            tc = threading.Thread(target=consumer, args=(q,))
            tp = threading.Thread(target=producer, args=(q,))
            threads.extend([tc, tp])

        for t in threads:
            t.start()

        time.sleep(3.0)
        stop_event.set()

        for q in queues:
            q.wake()

        for t in threads:
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive(), "Thread deadlocked or timed out during soak")

        self.assertEqual(len(errors), 0, f"Errors occurred during concurrency soak: {errors}")


if __name__ == "__main__":
    unittest.main()
