"""Unit tests for core/calibration_session.py (CalibrationTap, CalibrationSession, apply_plan, rollback)."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from core.calibration_session import (
    PHASE_SILENCE,
    PHASE_SPEECH,
    CalibrationSession,
    CalibrationTap,
)
from dsp.calibration import (
    AcousticMetrics,
    CalibrationPlan,
    CalibrationRecommendation,
    SilenceMetrics,
    SpeechMetrics,
)
from utils.config import ConfigManager

_SAMPLE_RATE: int = 48_000
_FRAME_SAMPLES: int = 480


def _make_temp_config_manager(tmp_dir: Path) -> ConfigManager:
    repo_root = Path(__file__).resolve().parents[3]
    with (repo_root / "config-default.json").open("r", encoding="utf-8") as fh:
        defaults = json.load(fh)
    return ConfigManager(defaults=defaults, path=tmp_dir / "config.json")


class TestCalibrationTap(unittest.TestCase):
    """Verify lock-free SPSC push_frame and drain_into semantics."""

    def test_push_and_drain_mono_exact(self) -> None:
        tap = CalibrationTap(capacity=8, frame_samples=_FRAME_SAMPLES, channels=1)
        frame_a = np.full((_FRAME_SAMPLES, 1), 0.25, dtype=np.float32)
        frame_b = np.full((_FRAME_SAMPLES, 1), -0.5, dtype=np.float32)

        self.assertTrue(tap.push_frame(frame_a))
        self.assertTrue(tap.push_frame(frame_b))
        self.assertEqual(tap.queued_frames, 2)

        target = np.zeros(_FRAME_SAMPLES * 2, dtype=np.float32)
        written = tap.drain_into(target, write_offset=0)
        self.assertEqual(written, _FRAME_SAMPLES * 2)
        self.assertTrue(np.allclose(target[:_FRAME_SAMPLES], 0.25))
        self.assertTrue(np.allclose(target[_FRAME_SAMPLES:], -0.5))
        self.assertEqual(tap.queued_frames, 0)

    def test_push_and_drain_stereo_downmix(self) -> None:
        tap = CalibrationTap(capacity=4, frame_samples=_FRAME_SAMPLES, channels=2)
        stereo = np.column_stack(
            [
                np.full(_FRAME_SAMPLES, 0.2, dtype=np.float32),
                np.full(_FRAME_SAMPLES, 0.6, dtype=np.float32),
            ]
        )
        self.assertTrue(tap.push_frame(stereo))

        target = np.zeros(_FRAME_SAMPLES, dtype=np.float32)
        written = tap.drain_into(target)
        self.assertEqual(written, _FRAME_SAMPLES)
        self.assertTrue(np.allclose(target, 0.4, atol=1e-6))

    def test_overflow_drops_non_blocking(self) -> None:
        tap = CalibrationTap(capacity=4, frame_samples=_FRAME_SAMPLES, channels=1)
        frame = np.ones((_FRAME_SAMPLES, 1), dtype=np.float32)

        for _ in range(4):
            self.assertTrue(tap.push_frame(frame))
        self.assertFalse(tap.push_frame(frame))
        self.assertEqual(tap.dropped_frames, 1)

    def test_push_frame_chunks_oversized_frames(self) -> None:
        tap = CalibrationTap(capacity=8, frame_samples=_FRAME_SAMPLES, channels=1)
        total = _FRAME_SAMPLES * 2 + 120
        oversized = np.linspace(-0.8, 0.8, num=total, dtype=np.float32).reshape(total, 1)

        self.assertTrue(tap.push_frame(oversized))
        self.assertEqual(tap.queued_frames, 3)

        target = np.zeros(total, dtype=np.float32)
        written = tap.drain_into(target)
        self.assertEqual(written, total)
        self.assertTrue(np.allclose(target, oversized[:, 0], atol=1e-6))

    def test_push_frame_normalizes_integer_pcm_dtypes(self) -> None:
        tap = CalibrationTap(capacity=8, frame_samples=4, channels=1)

        int16_frame = np.array([[-32768], [0], [16384], [32767]], dtype=np.int16)
        self.assertTrue(tap.push_frame(int16_frame))
        out16 = np.zeros(4, dtype=np.float32)
        self.assertEqual(tap.drain_into(out16), 4)
        self.assertTrue(np.allclose(out16, np.array([-1.0, 0.0, 0.5, 32767.0 / 32768.0], dtype=np.float32), atol=1e-5))

        int32_frame = np.array([[-2147483648], [0], [1073741824], [2147483647]], dtype=np.int32)
        self.assertTrue(tap.push_frame(int32_frame))
        out32 = np.zeros(4, dtype=np.float32)
        self.assertEqual(tap.drain_into(out32), 4)
        self.assertTrue(np.allclose(out32, np.array([-1.0, 0.0, 0.5, 1.0], dtype=np.float32), atol=1e-5))

        uint8_frame = np.array([[0], [128], [192], [255]], dtype=np.uint8)
        self.assertTrue(tap.push_frame(uint8_frame))
        out8 = np.zeros(4, dtype=np.float32)
        self.assertEqual(tap.drain_into(out8), 4)
        self.assertTrue(np.allclose(out8, np.array([-1.0, 0.0, 0.5, 127.0 / 128.0], dtype=np.float32), atol=1e-5))


class TestCalibrationSession(unittest.TestCase):
    """Verify full CalibrationSession run, apply_plan, rollback, and standalone stream lifecycle."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_temp_config_manager(Path(self._tmp.name))
        self.cal_cfg: dict[str, Any] = {
            "silence_duration_s": 0.15,
            "speech_duration_s": 0.20,
        }

    def tearDown(self) -> None:
        self.config.close()
        self._tmp.cleanup()

    def test_full_mock_tap_session_run(self) -> None:
        tap = CalibrationTap(capacity=64, frame_samples=_FRAME_SAMPLES, channels=1)
        levels: list[float] = []
        progress_events: list[tuple[str, float]] = []

        # Track phase transitions so producer feeds distinct synthetic audio per phase
        active_phase = {"name": PHASE_SILENCE}
        stop_producer = threading.Event()

        def _phase_gate(phase: str) -> bool:
            active_phase["name"] = phase
            return True

        def _producer() -> None:
            rng = np.random.default_rng(100)
            frame_idx = 0
            while not stop_producer.is_set():
                t = (np.arange(_FRAME_SAMPLES, dtype=np.float64) + frame_idx * _FRAME_SAMPLES) / float(_SAMPLE_RATE)
                phase = active_phase["name"]
                if phase == PHASE_SILENCE:
                    samples = (0.025 * np.sin(2.0 * np.pi * 60.0 * t) + rng.normal(0.0, 0.005, size=_FRAME_SAMPLES)).astype(np.float32)
                else:
                    samples = (0.25 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32)
                tap.push_frame(samples.reshape(_FRAME_SAMPLES, 1))
                frame_idx += 1
                time.sleep(0.002)

        producer_thread = threading.Thread(target=_producer, daemon=True)
        producer_thread.start()
        try:
            session = CalibrationSession(
                config_manager=self.config,
                bus_id="bus_1",
                calibration_cfg=self.cal_cfg,
                tap=tap,
                sample_rate=_SAMPLE_RATE,
                frame_samples=_FRAME_SAMPLES,
                on_level=levels.append,
                on_progress=lambda p, frac: progress_events.append((p, frac)),
            )
            plan = session.run(phase_gate=_phase_gate)
        finally:
            stop_producer.set()
            producer_thread.join(timeout=1.0)

        self.assertIsNotNone(session.last_plan)
        self.assertGreater(len(levels), 0)
        phases_seen = {p for p, _ in progress_events}
        self.assertEqual(phases_seen, {PHASE_SILENCE, PHASE_SPEECH})
        self.assertIn("limiter", plan.recommended_chain)

    def test_apply_plan_save_preset_and_rollback(self) -> None:
        tap = CalibrationTap(capacity=64, frame_samples=_FRAME_SAMPLES, channels=1)
        session = CalibrationSession(
            config_manager=self.config,
            bus_id="bus_1",
            calibration_cfg=self.cal_cfg,
            tap=tap,
            sample_rate=_SAMPLE_RATE,
            frame_samples=_FRAME_SAMPLES,
        )

        original_bus = copy.deepcopy(self.config.get("buses", "bus_1"))

        # Feed loud clipping speech so multiple recommendations (raw_input_gain, limiter, chain) are produced
        stop_producer = threading.Event()
        active_phase = {"name": PHASE_SILENCE}

        def _producer() -> None:
            t = np.arange(_FRAME_SAMPLES, dtype=np.float64) / float(_SAMPLE_RATE)
            while not stop_producer.is_set():
                if active_phase["name"] == PHASE_SILENCE:
                    frame = np.full((_FRAME_SAMPLES, 1), 0.0002, dtype=np.float32)
                else:
                    frame = np.clip(1.5 * np.sin(2.0 * np.pi * 500.0 * t), -1.0, 1.0).astype(np.float32).reshape(_FRAME_SAMPLES, 1)
                tap.push_frame(frame)
                time.sleep(0.002)

        t_prod = threading.Thread(target=_producer, daemon=True)
        t_prod.start()
        try:
            plan = session.run(phase_gate=lambda p: (active_phase.__setitem__("name", p) or True))
        finally:
            stop_producer.set()
            t_prod.join(timeout=1.0)

        all_paths = [rec.config_rel_path for rec in plan.recommendations]
        self.assertGreater(len(all_paths), 0)

        applied = session.apply_plan("bus_1", plan, selected_paths=all_paths, preset_name="Calibrated Test")
        self.assertEqual(len(applied), len(all_paths))
        self.assertTrue(session.can_rollback)
        self.assertTrue(self.config.get("buses", "bus_1", "dsp", "limiter", "enabled"))
        self.assertIn("Calibrated Test", self.config.list_presets())

        # Rollback must restore exact original active_preset, DSP, and engine values
        self.assertTrue(session.rollback())
        self.assertFalse(session.can_rollback)
        restored_bus = self.config.get("buses", "bus_1")
        self.assertEqual(restored_bus["active_preset"], original_bus["active_preset"])
        self.assertEqual(restored_bus["engine"], original_bus["engine"])
        self.assertEqual(restored_bus["dsp"], original_bus["dsp"])

    def test_partial_review_selection_reconciles_chain_and_preserves_rollback(self) -> None:
        """Unchecking a filter's enabled rec excludes it from dsp.chain, and repeated Apply preserves original rollback."""
        session = CalibrationSession(
            config_manager=self.config,
            bus_id="bus_1",
            calibration_cfg=self.cal_cfg,
            sample_rate=_SAMPLE_RATE,
            frame_samples=_FRAME_SAMPLES,
        )
        original_bus = copy.deepcopy(self.config.get("buses", "bus_1"))

        dummy_metrics = AcousticMetrics(
            silence=SilenceMetrics(-50.0, -45.0, True, 60.0, 18.0, 0.3, 0.0),
            speech=SpeechMetrics(0.6, -18.0, -6.0, 0.0, 32.0, 0.1, 12.0),
        )
        plan = CalibrationPlan(
            metrics=dummy_metrics,
            recommendations=(
                CalibrationRecommendation("dsp.highpass.enabled", "High-Pass Filter", False, True, "Hum"),
                CalibrationRecommendation("dsp.limiter.enabled", "Peak Limiter", False, True, "Peak"),
                CalibrationRecommendation("dsp.chain", "DSP Filter Chain", [], ["highpass", "limiter"], "Order"),
            ),
            recommended_chain=("highpass", "limiter"),
            summary="Test plan",
        )

        # User unchecks highpass.enabled but leaves limiter.enabled and dsp.chain checked
        session.apply_plan("bus_1", plan, selected_paths=["dsp.limiter.enabled", "dsp.chain"])
        self.assertFalse(self.config.get("buses", "bus_1", "dsp", "highpass", "enabled"))
        self.assertTrue(self.config.get("buses", "bus_1", "dsp", "limiter", "enabled"))
        self.assertEqual(self.config.get("buses", "bus_1", "dsp", "chain"), ["limiter"])

        # Second Apply adds highpass.enabled — original pre-calibration snapshot must still be preserved!
        session.apply_plan("bus_1", plan, selected_paths=["dsp.highpass.enabled"])
        self.assertTrue(self.config.get("buses", "bus_1", "dsp", "highpass", "enabled"))
        self.assertEqual(self.config.get("buses", "bus_1", "dsp", "chain"), ["highpass", "limiter"])

        # Single rollback restores all the way back to original_bus (before first Apply)
        self.assertTrue(session.rollback())
        restored_bus = self.config.get("buses", "bus_1")
        self.assertEqual(restored_bus["dsp"]["chain"], original_bus["dsp"]["chain"])
        self.assertFalse(restored_bus["dsp"]["highpass"]["enabled"])
        self.assertFalse(restored_bus["dsp"]["limiter"]["enabled"])

    def test_standalone_stream_registers_and_closes_cleanly(self) -> None:
        """Verify standalone InputStream opens at native rate, resamples to target rate, and unregisters cleanly."""
        events: list[str] = []
        opened_kwargs: dict[str, Any] = {}

        class _FakeStream:
            def __init__(self, *, callback: Any, **kwargs: Any) -> None:
                opened_kwargs.update(kwargs)
                self._callback = callback
                self._blocksize = int(kwargs.get("blocksize", _FRAME_SAMPLES))
                self._channels = int(kwargs.get("channels", 1))
                self._stop = threading.Event()
                self._thread: threading.Thread | None = None

            def start(self) -> None:
                events.append("start")

                def _feed() -> None:
                    frame = np.full((self._blocksize, self._channels), 0.01, dtype=np.float32)
                    while not self._stop.is_set():
                        self._callback(frame, self._blocksize, None, None)
                        time.sleep(0.002)

                self._thread = threading.Thread(target=_feed, daemon=True)
                self._thread.start()

            def stop(self) -> None:
                events.append("stop")
                self._stop.set()
                if self._thread is not None:
                    self._thread.join(timeout=1.0)

            def close(self) -> None:
                events.append("close")

        fake_sd = types.ModuleType("sounddevice")
        fake_sd.PortAudioError = RuntimeError  # type: ignore[attr-defined]
        fake_sd.InputStream = _FakeStream  # type: ignore[attr-defined]
        fake_sd.query_devices = lambda _dev, kind=None: {  # type: ignore[attr-defined]
            "default_samplerate": 44100.0,
            "max_input_channels": 2,
        }

        dev_mgr = MagicMock()
        dev_mgr.default_input_device_index.return_value = 0
        dev_mgr.register_stream.side_effect = lambda _s: events.append("register")
        dev_mgr.unregister_stream.side_effect = lambda _s: events.append("unregister")

        with patch.dict(sys.modules, {"sounddevice": fake_sd}):
            session = CalibrationSession(
                config_manager=self.config,
                bus_id="bus_1",
                calibration_cfg=self.cal_cfg,
                tap=None,
                device_manager=dev_mgr,
                sample_rate=_SAMPLE_RATE,
                frame_samples=_FRAME_SAMPLES,
            )
            captured = session.record_phase(PHASE_SILENCE, duration_s=0.05)

        self.assertEqual(opened_kwargs.get("samplerate"), 44100)
        self.assertEqual(opened_kwargs.get("channels"), 2)
        # 0.05s resampled from 44.1 kHz to 48 kHz => ~2400 samples
        self.assertAlmostEqual(captured.size, int(round(0.05 * _SAMPLE_RATE)), delta=2)
        self.assertEqual(events, ["register", "start", "stop", "close", "unregister"])

    def test_empty_timed_out_capture_raises_runtime_error(self) -> None:
        tap = CalibrationTap(capacity=8, frame_samples=_FRAME_SAMPLES, channels=1)
        session = CalibrationSession(
            config_manager=self.config,
            bus_id="bus_1",
            calibration_cfg=self.cal_cfg,
            tap=tap,
            sample_rate=_SAMPLE_RATE,
            frame_samples=_FRAME_SAMPLES,
        )

        with patch("core.calibration_session.time.monotonic", side_effect=[0.0, 10.0]), self.assertRaises(RuntimeError):
            session.record_phase(PHASE_SILENCE, duration_s=0.1)

    def test_per_phase_cancel_token_isolates_restarted_capture(self) -> None:
        tap = CalibrationTap(capacity=32, frame_samples=_FRAME_SAMPLES, channels=1)
        session = CalibrationSession(
            config_manager=self.config,
            bus_id="bus_1",
            calibration_cfg=self.cal_cfg,
            tap=tap,
            sample_rate=_SAMPLE_RATE,
            frame_samples=_FRAME_SAMPLES,
        )

        old_cancel = threading.Event()
        new_cancel = threading.Event()
        old_cancel.set()

        stop_producer = threading.Event()
        frame = np.full((_FRAME_SAMPLES, 1), 0.05, dtype=np.float32)

        def _producer() -> None:
            while not stop_producer.is_set():
                tap.push_frame(frame)
                time.sleep(0.002)

        t_prod = threading.Thread(target=_producer, daemon=True)
        t_prod.start()
        try:
            # Starting a new capture with a fresh token must not clear old_cancel
            captured = session.record_phase(PHASE_SILENCE, duration_s=0.05, cancel_event=new_cancel)
        finally:
            stop_producer.set()
            t_prod.join(timeout=1.0)

        self.assertTrue(old_cancel.is_set())
        self.assertFalse(new_cancel.is_set())
        self.assertEqual(captured.size, int(round(0.05 * _SAMPLE_RATE)))

    def test_apply_plan_preserves_pre_enabled_filter_in_chain_and_rollback_removes_added_keys(self) -> None:
        # Limiter is already enabled in config, but missing from dsp.chain
        self.config.set("buses.bus_1.dsp.limiter.enabled", True)
        self.config.set("buses.bus_1.dsp.chain", [])
        original_bus = copy.deepcopy(self.config.get("buses", "bus_1"))

        session = CalibrationSession(
            config_manager=self.config,
            bus_id="bus_1",
            calibration_cfg=self.cal_cfg,
            sample_rate=_SAMPLE_RATE,
            frame_samples=_FRAME_SAMPLES,
        )
        dummy_metrics = AcousticMetrics(
            silence=SilenceMetrics(-70.0, -66.0, False, None, 0.0, 0.05, 0.0),
            speech=SpeechMetrics(0.6, -18.0, -6.0, 0.0, 48.0, 0.05, 10.0),
        )
        # Note: dsp.limiter.enabled is NOT in recommendations because it is already True
        plan = CalibrationPlan(
            metrics=dummy_metrics,
            recommendations=(
                CalibrationRecommendation("dsp.highpass.enabled", "High-Pass Filter", False, True, "Hum"),
                CalibrationRecommendation("dsp.chain", "DSP Filter Chain", [], ["highpass", "limiter"], "Order"),
            ),
            recommended_chain=("highpass", "limiter"),
            summary="Test plan",
        )

        # User deselects highpass.enabled but keeps dsp.chain selected -> pre-enabled limiter must remain!
        session.apply_plan("bus_1", plan, selected_paths=["dsp.chain"])
        self.assertEqual(self.config.get("buses", "bus_1", "dsp", "chain"), ["limiter"])

        # Simulate a key added during calibration that was not in original_bus
        self.config.set("buses.bus_1.dsp.custom_extra_key", 123)
        self.assertTrue(session.rollback())
        restored_bus = self.config.get("buses", "bus_1")
        self.assertEqual(restored_bus["dsp"], original_bus["dsp"])
        self.assertNotIn("custom_extra_key", restored_bus["dsp"])


if __name__ == "__main__":
    unittest.main()
