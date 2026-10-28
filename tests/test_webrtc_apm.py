"""Unit tests for WebRTC Audio Processing Module (APM) suite, filters, and loopback reference."""
from __future__ import annotations

import ctypes
import gc
import os
from pathlib import Path
import queue
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core.buffer import BoundedFrameQueue
from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine
from dsp.base_filter import FilterState
from dsp.filters import (
    WebRTCAECFilter,
    WebRTCAGCFilter,
    WebRTCNoiseSuppressionFilter,
    WebRTCTransientFilter,
)
from dsp.filters.webrtc_apm import (
    WapConfig,
    WapNoiseSuppressionLevel,
    WapStats,
    WapStreamConfig,
    WebRTCAPMBinding,
    get_webrtc_binding,
)
from utils.config import ConfigManager


class TestWebRTCBinding(unittest.TestCase):
    """Test C-ABI ctypes bindings and platform library resolution."""

    def test_binding_initialization(self) -> None:
        binding = get_webrtc_binding()
        if os.name == "nt" and sys.maxsize > 2**32:
            self.assertIsNotNone(binding, "Native WebRTC APM DLL should load on Windows x64")
            self.assertTrue(len(binding.get_version()) > 0)
            self.assertEqual(ctypes.sizeof(WapConfig), 88)
            self.assertEqual(ctypes.sizeof(WapStreamConfig), 8)
            self.assertEqual(ctypes.sizeof(WapStats), 104)

    def test_binding_missing_library_fallback(self) -> None:
        """When DLL path does not exist, get_instance safely returns None."""
        with patch.object(WebRTCAPMBinding, "_instance", None):
            with patch("dsp.filters.webrtc_apm.bundled_root", return_value=Path("non_existent_dir_12345")):
                binding = WebRTCAPMBinding.get_instance()
                self.assertIsNone(binding)


class TestWebRTCAECFilter(unittest.TestCase):
    """Test WebRTCAECFilter lifecycle, loopback processing, and zero-allocation contract."""

    def setUp(self) -> None:
        self.settings = {"enabled": True, "enforce_high_pass": True, "stream_delay_ms": 10, "reference_device": ""}
        self.filter = WebRTCAECFilter(480, 1, 48000, self.settings)

    def tearDown(self) -> None:
        self.filter.release()

    def test_lifecycle_and_warm_up(self) -> None:
        self.filter.prepare()
        if get_webrtc_binding() is not None:
            self.assertEqual(self.filter.state, FilterState.READY)
            self.assertTrue(self.filter.is_ready)

    def test_reference_device_configuration(self) -> None:
        self.assertEqual(self.filter.reference_device, "")
        self.filter.configure("dsp.webrtc_aec.reference_device", "Speakers (Realtek)")
        self.assertEqual(self.filter.reference_device, "Speakers (Realtek)")

    def test_process_with_and_without_reference(self) -> None:
        self.filter.prepare()

        in_frame = np.ones((480, 1), dtype=np.float32) * 0.1
        ref_frame = np.ones((480, 1), dtype=np.float32) * 0.05

        # Process with speaker loopback reference
        out_frame, _ = self.filter.process(in_frame, far_end_ref=ref_frame)
        self.assertEqual(out_frame.shape, (480, 1))
        self.assertEqual(out_frame.dtype, np.float32)

        # Process without speaker reference (fallback to internal zero ref)
        out_frame_no_ref, _ = self.filter.process(in_frame, far_end_ref=None)
        self.assertEqual(out_frame_no_ref.shape, (480, 1))

    def test_zero_allocation_contract(self) -> None:
        """Steady-state process() must perform 0 heap allocations on the audio thread."""
        self.filter.prepare()
        in_frame = np.ones((480, 1), dtype=np.float32) * 0.1
        ref_frame = np.ones((480, 1), dtype=np.float32) * 0.05

        # Warm-up pass
        for _ in range(10):
            self.filter.process(in_frame, far_end_ref=ref_frame)

        gc.collect()
        tracemalloc.start()
        snapshot_before = tracemalloc.take_snapshot()
        for _ in range(100):
            self.filter.process(in_frame, far_end_ref=ref_frame)
        gc.collect()
        snapshot_after = tracemalloc.take_snapshot()
        tracemalloc.stop()

        diff = snapshot_after.compare_to(snapshot_before, "lineno")
        filter_allocated = sum(
            stat.size_diff
            for stat in diff
            if stat.size_diff > 0
            and any(k in stat.traceback[0].filename for k in ("webrtc", "aec"))
            and "test" not in stat.traceback[0].filename
        )
        self.assertEqual(filter_allocated, 0, f"Expected 0 bytes allocated in steady state, got {filter_allocated}")

    def test_configuration_updates(self) -> None:
        self.filter.configure("dsp.webrtc_aec.stream_delay_ms", 25)
        self.assertEqual(self.filter.stream_delay_ms, 25)

        self.filter.configure("dsp.webrtc_aec.enforce_high_pass", False)
        self.assertFalse(self.filter.enforce_high_pass)

        # Full reset snapshot
        snapshot = {"dsp": {"webrtc_aec": {"enabled": False, "enforce_high_pass": True, "stream_delay_ms": 15}}}
        self.filter.configure("", snapshot)
        self.assertFalse(self.filter.enabled)
        self.assertTrue(self.filter.enforce_high_pass)
        self.assertEqual(self.filter.stream_delay_ms, 15)


class TestWebRTCNoiseSuppressionFilter(unittest.TestCase):
    """Test WebRTC spectral noise suppression filter."""

    def setUp(self) -> None:
        self.settings = {"enabled": True, "level": "high", "analyze_linear_aec": False}
        self.filter = WebRTCNoiseSuppressionFilter(480, 1, 48000, self.settings)

    def tearDown(self) -> None:
        self.filter.release()

    def test_lifecycle_and_suppression(self) -> None:
        self.filter.prepare()

        # Synthetic white noise
        np.random.seed(42)
        noisy_frame = np.random.uniform(-0.3, 0.3, (480, 1)).astype(np.float32)
        out_frame, _ = self.filter.process(noisy_frame)
        self.assertEqual(out_frame.shape, (480, 1))

    def test_level_configuration(self) -> None:
        for lvl_str, exp_enum in [
            ("low", WapNoiseSuppressionLevel.Low),
            ("moderate", WapNoiseSuppressionLevel.Moderate),
            ("high", WapNoiseSuppressionLevel.High),
            ("very_high", WapNoiseSuppressionLevel.VeryHigh),
        ]:
            self.filter.configure("dsp.webrtc_ns.level", lvl_str)
            self.assertEqual(self.filter.level, exp_enum)

    def test_zero_allocation_contract(self) -> None:
        self.filter.prepare()
        frame = np.zeros((480, 1), dtype=np.float32)

        for _ in range(10):
            self.filter.process(frame)

        gc.collect()
        tracemalloc.start()
        snapshot_before = tracemalloc.take_snapshot()
        for _ in range(100):
            self.filter.process(frame)
        gc.collect()
        snapshot_after = tracemalloc.take_snapshot()
        tracemalloc.stop()

        diff = snapshot_after.compare_to(snapshot_before, "lineno")
        filter_allocated = sum(
            stat.size_diff
            for stat in diff
            if stat.size_diff > 0
            and any(k in stat.traceback[0].filename for k in ("webrtc", "aec"))
            and "test" not in stat.traceback[0].filename
        )
        self.assertEqual(filter_allocated, 0)


class TestWebRTCAGCFilter(unittest.TestCase):
    """Test WebRTC AGC2 filter."""

    def setUp(self) -> None:
        self.settings = {
            "enabled": True,
            "fixed_gain_db": 6.0,
            "adaptive_digital": True,
            "headroom_db": 5.0,
            "max_gain_db": 30.0,
            "initial_gain_db": 15.0,
            "max_gain_change_db_per_sec": 6.0,
            "max_output_noise_dbfs": -50.0,
        }
        self.filter = WebRTCAGCFilter(480, 1, 48000, self.settings)

    def tearDown(self) -> None:
        self.filter.release()

    def test_process_and_gain_configuration(self) -> None:
        self.filter.prepare()
        frame = np.ones((480, 1), dtype=np.float32) * 0.01
        out, _ = self.filter.process(frame)
        self.assertEqual(out.shape, (480, 1))

        self.filter.configure("dsp.webrtc_agc.fixed_gain_db", 12.0)
        self.assertEqual(self.filter.fixed_gain_db, 12.0)
        self.filter.configure("dsp.webrtc_agc.adaptive_digital", False)
        self.assertFalse(self.filter.adaptive_digital)

    def test_zero_allocation_contract(self) -> None:
        self.filter.prepare()
        frame = np.zeros((480, 1), dtype=np.float32)

        for _ in range(10):
            self.filter.process(frame)

        gc.collect()
        tracemalloc.start()
        snapshot_before = tracemalloc.take_snapshot()
        for _ in range(100):
            self.filter.process(frame)
        gc.collect()
        snapshot_after = tracemalloc.take_snapshot()
        tracemalloc.stop()

        diff = snapshot_after.compare_to(snapshot_before, "lineno")
        filter_allocated = sum(
            stat.size_diff
            for stat in diff
            if stat.size_diff > 0
            and any(k in stat.traceback[0].filename for k in ("webrtc", "aec"))
            and "test" not in stat.traceback[0].filename
        )
        self.assertEqual(filter_allocated, 0)


class TestWebRTCTransientFilter(unittest.TestCase):
    """Test WebRTC Transient Suppressor filter."""

    def setUp(self) -> None:
        self.settings = {
            "enabled": True,
            "sensitivity": 0.8,
            "max_attenuation_db": 18.0,
            "attack_ms": 1.0,
            "release_ms": 40.0,
        }
        self.filter = WebRTCTransientFilter(480, 1, 48000, self.settings)

    def tearDown(self) -> None:
        self.filter.release()

    def test_process_impulse(self) -> None:
        self.filter.prepare()

        # Frame containing a transient click
        frame = np.zeros((480, 1), dtype=np.float32)
        frame[100, 0] = 0.9
        out, _ = self.filter.process(frame)
        self.assertEqual(out.shape, (480, 1))

    def test_zero_allocation_contract(self) -> None:
        self.filter.prepare()
        frame = np.zeros((480, 1), dtype=np.float32)

        for _ in range(10):
            self.filter.process(frame)

        gc.collect()
        tracemalloc.start()
        snapshot_before = tracemalloc.take_snapshot()
        for _ in range(100):
            self.filter.process(frame)
        gc.collect()
        snapshot_after = tracemalloc.take_snapshot()
        tracemalloc.stop()

        diff = snapshot_after.compare_to(snapshot_before, "lineno")
        filter_allocated = sum(
            stat.size_diff
            for stat in diff
            if stat.size_diff > 0
            and any(k in stat.traceback[0].filename for k in ("webrtc", "aec"))
            and "test" not in stat.traceback[0].filename
        )
        self.assertEqual(filter_allocated, 0)


class TestSpeakerReferenceLoopback(unittest.TestCase):
    """Test WASAPI loopback device discovery and queueing mechanisms."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(self.tmp_cfg_path)

    def tearDown(self) -> None:
        self.config.close()
        self.tmp_dir.cleanup()

    def test_loopback_discovery(self) -> None:
        dev_mgr = AudioDeviceManager(self.config)
        loopbacks = dev_mgr.get_loopback_devices()
        self.assertIsInstance(loopbacks, dict)
        def_idx = dev_mgr.default_loopback_device_index()
        if loopbacks:
            self.assertIsNotNone(def_idx)

    def test_reference_queue_fallback_and_discard(self) -> None:
        """Verify lock-free reference queue behavior under silence and drift."""
        ref_queue = BoundedFrameQueue(capacity=8, frame_shape=(480, 1))
        zero_ref = np.zeros((480, 1), dtype=np.float32)

        # 1. Non-blocking read from empty queue falls back to zero buffer
        self.assertTrue(ref_queue.empty())
        pulled = None
        try:
            pulled, _ = ref_queue.get_nowait()
        except queue.Empty:
            pass
        self.assertIsNone(pulled)
        active_ref = pulled if pulled is not None else zero_ref
        self.assertEqual(np.count_nonzero(active_ref), 0)

        # 2. Push reference frames
        test_frame = np.ones((480, 1), dtype=np.float32) * 0.5
        for _ in range(5):
            res = ref_queue.reserve_write()
            res[:] = test_frame[:]
            ref_queue.commit_write(480)
        self.assertEqual(ref_queue.size, 5)

        # 3. Discard older frames if queue is over-buffered to keep fresh latency
        max_freshness_depth = 2
        while ref_queue.size > max_freshness_depth:
            ref_queue.get_nowait()
        self.assertEqual(ref_queue.size, 2)

    def test_loopback_stream_creation(self) -> None:
        dev_mgr = AudioDeviceManager(self.config)
        def_idx = dev_mgr.default_loopback_device_index()
        if def_idx is not None:
            received = []
            def cb(data, frames, time, status):
                received.append(frames)

            stream = dev_mgr.create_loopback_stream(def_idx, cb)
            self.assertIsNotNone(stream, "Loopback stream should be successfully created")
            self.assertGreater(stream.samplerate, 0)
            self.assertGreaterEqual(stream.channels, 1)
            self.assertGreater(stream.blocksize, 0)
            stream.start()
            stream.stop()
            stream.close()


if __name__ == "__main__":
    unittest.main()
