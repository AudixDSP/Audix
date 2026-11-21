"""Unit tests for Windows real-time scheduling (core/rt_sched.py)."""

from __future__ import annotations

import copy
import ctypes
import sys
import threading
import time
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from core import rt_sched
from core.engine import AudioEngine
from utils.config import ConfigManager


def _extract(ptr: Any) -> Any:
    """Extract underlying ctypes structure from byref/pointer/raw instance."""
    if hasattr(ptr, "_obj"):
        return ptr._obj
    if hasattr(ptr, "contents"):
        return ptr.contents
    return ptr


class FakeWinApi:
    """Mock Windows API isolating all ctypes kernel32/winmm/avrt calls."""

    def __init__(
        self,
        time_begin_period_ret: int = 0,
        time_end_period_ret: int = 0,
        set_proc_info_ret: int = 1,
        set_pri_class_ret: int = 1,
        set_thread_info_ret: int = 1,
        av_set_char_ret: int = 42,
        av_set_pri_ret: int = 1,
        av_revert_ret: int = 1,
        set_thread_pri_ret: int = 1,
    ) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.time_begin_period_ret = time_begin_period_ret
        self.time_end_period_ret = time_end_period_ret
        self.set_proc_info_ret = set_proc_info_ret
        self.set_pri_class_ret = set_pri_class_ret
        self.set_thread_info_ret = set_thread_info_ret
        self.av_set_char_ret = av_set_char_ret
        self.av_set_pri_ret = av_set_pri_ret
        self.av_revert_ret = av_revert_ret
        self.set_thread_pri_ret = set_thread_pri_ret

    def GetCurrentProcess(self) -> int:
        self.calls.append(("GetCurrentProcess",))
        return -1

    def GetCurrentThread(self) -> int:
        self.calls.append(("GetCurrentThread",))
        return -2

    def timeGetDevCaps(self, ptc: Any, cbtc: int) -> int:
        self.calls.append(("timeGetDevCaps", cbtc))
        obj = _extract(ptc)
        if obj is not None:
            obj.wPeriodMin = 1
            obj.wPeriodMax = 1000
        return 0

    def timeBeginPeriod(self, uPeriod: int) -> int:
        self.calls.append(("timeBeginPeriod", uPeriod))
        return self.time_begin_period_ret

    def timeEndPeriod(self, uPeriod: int) -> int:
        self.calls.append(("timeEndPeriod", uPeriod))
        return self.time_end_period_ret

    def SetProcessInformation(self, hProcess: int, info_class: int, ptr: Any, size: int) -> int:
        obj = _extract(ptr)
        v = getattr(obj, "Version", None)
        cm = getattr(obj, "ControlMask", None)
        sm = getattr(obj, "StateMask", None)
        self.calls.append(("SetProcessInformation", hProcess, info_class, v, cm, sm, size))
        return self.set_proc_info_ret

    def SetThreadInformation(self, hThread: int, info_class: int, ptr: Any, size: int) -> int:
        obj = _extract(ptr)
        v = getattr(obj, "Version", None)
        cm = getattr(obj, "ControlMask", None)
        sm = getattr(obj, "StateMask", None)
        self.calls.append(("SetThreadInformation", hThread, info_class, v, cm, sm, size))
        return self.set_thread_info_ret

    def SetPriorityClass(self, hProcess: int, pri_class: int) -> int:
        self.calls.append(("SetPriorityClass", hProcess, pri_class))
        return self.set_pri_class_ret

    def SetThreadPriority(self, hThread: int, priority: int) -> int:
        self.calls.append(("SetThreadPriority", hThread, priority))
        return self.set_thread_pri_ret

    def AvSetMmThreadCharacteristicsW(self, task: str, task_idx_ptr: Any) -> int:
        obj = _extract(task_idx_ptr)
        val = getattr(obj, "value", None)
        self.calls.append(("AvSetMmThreadCharacteristicsW", task, val))
        return self.av_set_char_ret

    def AvSetMmThreadPriority(self, handle: int, priority: int) -> int:
        self.calls.append(("AvSetMmThreadPriority", handle, priority))
        return self.av_set_pri_ret

    def AvRevertMmThreadCharacteristics(self, handle: int) -> int:
        self.calls.append(("AvRevertMmThreadCharacteristics", handle))
        return self.av_revert_ret


class TestRealTimeScheduling(unittest.TestCase):
    """Verify Windows real-time scheduling optimizations and fallbacks."""

    def setUp(self) -> None:
        rt_sched.shutdown()
        # Reset warned set and config state
        rt_sched._warned_failures.clear()
        rt_sched._current_perf_cfg = dict(rt_sched._DEFAULT_PERF_CFG)

    def tearDown(self) -> None:
        rt_sched.shutdown()

    @patch("core.rt_sched._win_api")
    @patch("sys.platform", "win32")
    def test_apply_process_settings_and_shutdown_lifecycle(self, mock_win_api: MagicMock) -> None:
        fake_api = FakeWinApi()
        mock_win_api.return_value = fake_api

        original_gil = sys.getswitchinterval()
        perf_cfg = {
            "timer_resolution_ms": 1,
            "disable_power_throttling": True,
            "process_priority": "above_normal",
            "mmcss_enabled": True,
            "mmcss_task": "Pro Audio",
            "mmcss_priority": "high",
            "gil_switch_interval_ms": 1.0,
        }

        report = rt_sched.apply_process_settings(perf_cfg)

        self.assertIn("applied (1 ms)", report.timer_resolution)
        self.assertEqual(report.power_throttling, "applied")
        self.assertEqual(report.process_priority, "applied (above_normal)")
        self.assertEqual(report.gil_switch_interval, "applied (1.0 ms)")

        # Verify CPython switch interval was modified
        self.assertAlmostEqual(sys.getswitchinterval(), 0.001, places=5)

        # Check call order and arguments
        # 1. timeGetDevCaps & timeBeginPeriod
        self.assertEqual(fake_api.calls[0], ("timeGetDevCaps", ctypes.sizeof(rt_sched.TIMECAPS)))
        self.assertEqual(fake_api.calls[1], ("timeBeginPeriod", 1))

        # 2. SetProcessInformation for power throttling opt-out (Version 1, ControlMask 0x5, StateMask 0)
        proc_info_call = [c for c in fake_api.calls if c[0] == "SetProcessInformation"][0]
        self.assertEqual(proc_info_call[1], -1)  # hProcess
        self.assertEqual(proc_info_call[2], rt_sched.PROCESS_POWER_THROTTLING)  # 4
        self.assertEqual(proc_info_call[3], 1)  # Version = 1
        self.assertEqual(proc_info_call[4], 0x5)  # EXECUTION_SPEED (1) | IGNORE_TIMER_RESOLUTION (4)
        self.assertEqual(proc_info_call[5], 0)  # StateMask = 0
        self.assertEqual(proc_info_call[6], ctypes.sizeof(rt_sched.PROCESS_POWER_THROTTLING_STATE))

        # 3. SetPriorityClass
        pri_call = [c for c in fake_api.calls if c[0] == "SetPriorityClass"][0]
        self.assertEqual(pri_call[1], -1)  # hProcess
        self.assertEqual(pri_call[2], rt_sched.ABOVE_NORMAL_PRIORITY_CLASS)  # 0x00008000

        # Shutdown reverses everything symmetrically
        fake_api.calls.clear()
        rt_sched.shutdown()

        self.assertIn(("timeEndPeriod", 1), fake_api.calls)
        self.assertIn(("SetPriorityClass", -1, rt_sched.NORMAL_PRIORITY_CLASS), fake_api.calls)
        self.assertAlmostEqual(sys.getswitchinterval(), original_gil, places=5)

    @patch("core.rt_sched._win_api")
    @patch("sys.platform", "win32")
    def test_register_current_thread_mmcss(self, mock_win_api: MagicMock) -> None:
        fake_api = FakeWinApi(av_set_char_ret=777)
        mock_win_api.return_value = fake_api

        rt_sched.configure(
            {
                "mmcss_enabled": True,
                "mmcss_task": "Pro Audio",
                "mmcss_priority": "high",
            }
        )

        with rt_sched.register_current_thread("audio-core-bus_1") as reg:
            self.assertEqual(reg.handle, 777)
            self.assertIn("applied: mmcss (Pro Audio/high)", reg.status)

            # Check thread power throttling opt-out was called
            thread_info_calls = [c for c in fake_api.calls if c[0] == "SetThreadInformation"]
            self.assertEqual(len(thread_info_calls), 1)
            self.assertEqual(thread_info_calls[0][1], -2)  # hThread
            self.assertEqual(thread_info_calls[0][2], rt_sched.THREAD_POWER_THROTTLING)  # 3
            self.assertEqual(thread_info_calls[0][3], 1)  # Version = 1
            self.assertEqual(thread_info_calls[0][4], 1)  # ControlMask = EXECUTION_SPEED (1)
            self.assertEqual(thread_info_calls[0][5], 0)  # StateMask = 0

            # Check MMCSS calls
            self.assertIn(("AvSetMmThreadCharacteristicsW", "Pro Audio", 0), fake_api.calls)
            self.assertIn(("AvSetMmThreadPriority", 777, rt_sched.AVRT_PRIORITY_HIGH), fake_api.calls)

        # After exiting context, AvRevertMmThreadCharacteristics must be called exactly once
        revert_calls = [c for c in fake_api.calls if c[0] == "AvRevertMmThreadCharacteristics"]
        self.assertEqual(len(revert_calls), 1)
        self.assertEqual(revert_calls[0], ("AvRevertMmThreadCharacteristics", 777))

    @patch("core.rt_sched._win_api")
    @patch("sys.platform", "win32")
    def test_mmcss_failure_falls_back_to_thread_priority(self, mock_win_api: MagicMock) -> None:
        # AvSetMmThreadCharacteristicsW returns 0 (failure)
        fake_api = FakeWinApi(av_set_char_ret=0, set_thread_pri_ret=1)
        mock_win_api.return_value = fake_api

        with rt_sched.register_current_thread("audio-core-bus_1") as reg:
            self.assertIsNone(reg.handle)
            self.assertTrue(reg.fallback_used)
            self.assertIn("applied: fallback (THREAD_PRIORITY_HIGHEST)", reg.status)
            self.assertIn(("SetThreadPriority", -2, rt_sched.THREAD_PRIORITY_HIGHEST), fake_api.calls)

        # Reverts to normal priority on exit
        self.assertIn(("SetThreadPriority", -2, rt_sched.THREAD_PRIORITY_NORMAL), fake_api.calls)

    @patch("core.rt_sched._win_api")
    @patch("sys.platform", "win32")
    def test_thread_registration_reverts_even_on_exception(self, mock_win_api: MagicMock) -> None:
        fake_api = FakeWinApi(av_set_char_ret=999)
        mock_win_api.return_value = fake_api

        with self.assertRaises(RuntimeError):
            with rt_sched.register_current_thread("audio-core-bus_1"):
                raise RuntimeError("Worker exploded")

        revert_calls = [c for c in fake_api.calls if c[0] == "AvRevertMmThreadCharacteristics"]
        self.assertEqual(len(revert_calls), 1)
        self.assertEqual(revert_calls[0], ("AvRevertMmThreadCharacteristics", 999))

    @patch("core.rt_sched._win_api")
    @patch("sys.platform", "linux")
    def test_non_windows_platform_safe_and_skips_os_calls(self, mock_win_api: MagicMock) -> None:
        fake_api = FakeWinApi()
        mock_win_api.return_value = fake_api

        original_gil = sys.getswitchinterval()
        perf_cfg = {
            "timer_resolution_ms": 1,
            "disable_power_throttling": True,
            "process_priority": "above_normal",
            "mmcss_enabled": True,
            "gil_switch_interval_ms": 2.0,
        }

        report = rt_sched.apply_process_settings(perf_cfg)

        self.assertEqual(report.timer_resolution, "skipped: non-windows")
        self.assertEqual(report.power_throttling, "skipped: non-windows")
        self.assertEqual(report.process_priority, "skipped: non-windows")
        self.assertEqual(report.gil_switch_interval, "applied (2.0 ms)")
        self.assertAlmostEqual(sys.getswitchinterval(), 0.002, places=5)

        # Thread registration is a clean no-op on non-Windows
        with rt_sched.register_current_thread("audio-core-bus_1") as reg:
            self.assertEqual(reg.status, "skipped: non-windows")

        # No Windows API calls made
        self.assertEqual(len(fake_api.calls), 0)

        rt_sched.shutdown()
        self.assertAlmostEqual(sys.getswitchinterval(), original_gil, places=5)

    @patch("core.rt_sched._win_api")
    @patch("sys.platform", "win32")
    def test_failure_injection_does_not_raise(self, mock_win_api: MagicMock) -> None:
        # All calls return failure codes
        fake_api = FakeWinApi(
            time_begin_period_ret=97,  # error code
            set_proc_info_ret=0,  # failure
            set_pri_class_ret=0,  # failure
        )
        mock_win_api.return_value = fake_api

        perf_cfg = {
            "timer_resolution_ms": 1,
            "disable_power_throttling": True,
            "process_priority": "above_normal",
            "gil_switch_interval_ms": 1.0,
        }

        report = rt_sched.apply_process_settings(perf_cfg)

        self.assertIn("failed: error 97", report.timer_resolution)
        self.assertIn("failed: error", report.power_throttling)
        self.assertIn("failed: error", report.process_priority)
        self.assertEqual(report.gil_switch_interval, "applied (1.0 ms)")

    def test_config_validation_rejects_out_of_range(self) -> None:
        valid_settings: dict[str, Any] = {
            "audio": {"target_rate": 48000, "frame_ms": 10, "queue_capacity": 64},
            "performance": {
                "timer_resolution_ms": 1,
                "disable_power_throttling": True,
                "process_priority": "above_normal",
                "mmcss_enabled": True,
                "mmcss_task": "Pro Audio",
                "mmcss_priority": "high",
                "gil_switch_interval_ms": 1.0,
            },
        }

        # Valid should pass without raising
        ConfigManager._validate(valid_settings)

        # timer_resolution_ms out of range
        bad = copy.deepcopy(valid_settings)
        bad["performance"]["timer_resolution_ms"] = 99
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        bad = copy.deepcopy(valid_settings)
        bad["performance"]["timer_resolution_ms"] = -1
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        # process_priority invalid class (never implement realtime)
        bad = copy.deepcopy(valid_settings)
        bad["performance"]["process_priority"] = "realtime"
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        # mmcss_priority invalid
        bad = copy.deepcopy(valid_settings)
        bad["performance"]["mmcss_priority"] = "ultra"
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        # gil_switch_interval_ms out of range [0.1, 10.0]
        bad = copy.deepcopy(valid_settings)
        bad["performance"]["gil_switch_interval_ms"] = 0.0
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        bad = copy.deepcopy(valid_settings)
        bad["performance"]["gil_switch_interval_ms"] = 15.0
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

    @patch("core.rt_sched._win_api")
    @patch("sys.platform", "win32")
    def test_engine_smoke_registers_and_reverts_thread(self, mock_win_api: MagicMock) -> None:
        fake_api = FakeWinApi(av_set_char_ret=555)
        mock_win_api.return_value = fake_api

        config = ConfigManager.load()
        stream_cfg = {
            "input_device": 0,
            "output_device": 1,
            "in_channels": 1,
            "out_channels": 1,
            "input_rate": 48000,
            "output_rate": 48000,
            "input_block": 480,
            "output_block": 480,
        }

        mock_dm = MagicMock()
        engine = AudioEngine(stream_config=stream_cfg, config=config, device_manager=mock_dm, bus_id="bus_1")
        # Run processing loop on a background thread and then stop
        engine.running.set()
        t = threading.Thread(target=engine._processing_loop, name="audio-core-bus_1")
        t.start()

        # Allow loop to enter context and register
        time.sleep(0.05)
        engine.running.clear()
        t.join(timeout=1.0)

        # Verify registration and reversion occurred for engine thread
        av_set_calls = [c for c in fake_api.calls if c[0] == "AvSetMmThreadCharacteristicsW"]
        av_rev_calls = [c for c in fake_api.calls if c[0] == "AvRevertMmThreadCharacteristics"]

        self.assertGreaterEqual(len(av_set_calls), 1)
        self.assertGreaterEqual(len(av_rev_calls), 1)
        self.assertEqual(av_set_calls[0][1], "Pro Audio")
        self.assertEqual(av_rev_calls[0][1], 555)


if __name__ == "__main__":
    unittest.main()
