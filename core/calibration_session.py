"""Core calibration session coordinator and lock-free audio capture tap.

Provides:
- CalibrationTap: lock-free SPSC frame tap backed by core.buffer.BoundedFrameQueue
  for zero-allocation, non-blocking Tier-2 audio frame capture.
- CalibrationSession: coordinates Silence and Normal Speech capture phases from
  either a live engine CalibrationTap or a temporary sounddevice.InputStream
  registered with AudioDeviceManager (ARCHITECTURE.md §14.2), then builds,
  applies, and rolls back CalibrationPlan recommendations.
"""

from __future__ import annotations

import copy
import math
import queue
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from core.buffer import BoundedFrameQueue
from dsp.calibration import (
    AcousticMetrics,
    CalibrationPlan,
    _sort_chain_canonical,
    analyze_silence,
    analyze_speech,
    build_calibration_plan,
)
from utils.constants import CANONICAL_FRAME_SAMPLES, CANONICAL_SAMPLE_RATE, DB_EPSILON
from utils.logger import get_logger

_logger = get_logger(__name__)

PHASE_SILENCE: str = "silence"
PHASE_SPEECH: str = "speech"


def _resample_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample a 1D float32 mono buffer from src_rate to dst_rate."""
    if src_rate == dst_rate or samples.size <= 1 or src_rate <= 0 or dst_rate <= 0:
        return samples
    out_len = max(1, int(round(samples.size * (float(dst_rate) / float(src_rate)))))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, num=out_len, endpoint=False, dtype=np.float64)
    return np.interp(dst_x, src_x, samples.astype(np.float64)).astype(np.float32)


class CalibrationTap:
    """Lock-free SPSC audio tap for Tier-2 capture without heap allocation."""

    def __init__(
        self,
        capacity: int = 256,
        frame_samples: int = CANONICAL_FRAME_SAMPLES,
        channels: int = 1,
    ) -> None:
        self._frame_samples = max(1, int(frame_samples))
        self._channels = max(1, int(channels))
        self._queue = BoundedFrameQueue(
            capacity=max(4, int(capacity)),
            frame_shape=(self._frame_samples, self._channels),
            dtype=np.float32,
            signal_consumer=False,
        )
        self._dropped_frames: int = 0

    @property
    def frame_samples(self) -> int:
        return self._frame_samples

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    @property
    def queued_frames(self) -> int:
        return self._queue.size

    def clear(self) -> None:
        """Discard any buffered frames without allocating."""
        self._queue.clear()

    def push_frame(self, frame: np.ndarray) -> bool:
        """Push an audio frame into the SPSC queue without blocking or allocating.

        Safe to call from Tier-1 audio callbacks or the Tier-2 processing loop.
        Returns False when the queue is full (frame dropped).
        """
        slot = self._queue.reserve_write()
        if slot.shape[0] == 0:
            self._dropped_frames += 1
            return False

        n_rows = min(int(frame.shape[0]), self._frame_samples)
        if n_rows <= 0:
            return False

        if frame.ndim == 1:
            np.copyto(slot[:n_rows, 0], frame[:n_rows], casting="unsafe")
            if self._channels > 1:
                slot[:n_rows, 1:].fill(0.0)
        else:
            n_ch = min(int(frame.shape[1]), self._channels)
            np.copyto(slot[:n_rows, :n_ch], frame[:n_rows, :n_ch], casting="unsafe")
            if n_ch < self._channels:
                slot[:n_rows, n_ch:].fill(0.0)

        committed = self._queue.commit_write(n_rows)
        if not committed:
            self._dropped_frames += 1
        return committed

    def drain_into(self, target_buffer: np.ndarray, write_offset: int = 0) -> int:
        """Drain queued frames into a pre-allocated 1D mono target buffer.

        Returns the number of mono samples written starting at ``write_offset``.
        """
        capacity = int(target_buffer.shape[0])
        written = 0

        while write_offset + written < capacity:
            try:
                slot, valid_rows = self._queue.reserve_read()
            except queue.Empty:
                break

            remaining = capacity - (write_offset + written)
            count = min(valid_rows, remaining)
            if count > 0:
                dst = target_buffer[write_offset + written : write_offset + written + count]
                if slot.ndim > 1 and slot.shape[1] > 1:
                    np.mean(slot[:count, :], axis=1, out=dst)
                elif slot.ndim > 1:
                    np.copyto(dst, slot[:count, 0], casting="unsafe")
                else:
                    np.copyto(dst, slot[:count], casting="unsafe")
                written += count

            self._queue.commit_read()

        return written

    def wait_for_data(self, timeout: float = 0.02) -> bool:
        """Wait briefly for at least one frame to arrive."""
        return self._queue.wait_for_data(timeout)


class CalibrationSession:
    """Coordinates multi-phase acoustic calibration, plan application, and rollback."""

    def __init__(
        self,
        config_manager: Any,
        bus_id: str,
        calibration_cfg: dict[str, Any],
        *,
        tap: CalibrationTap | None = None,
        device_manager: Any | None = None,
        input_device: int | str | None = None,
        sample_rate: int = CANONICAL_SAMPLE_RATE,
        frame_samples: int = CANONICAL_FRAME_SAMPLES,
        on_level: Callable[[float], None] | None = None,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> None:
        self._config = config_manager
        self._bus_id = bus_id
        self._calibration_cfg = dict(calibration_cfg)
        self._external_tap = tap
        self._device_manager = device_manager
        self._input_device = input_device
        self._sample_rate = int(sample_rate)
        self._frame_samples = int(frame_samples)
        self._on_level = on_level
        self._on_progress = on_progress

        self._cancel_event = threading.Event()
        self._last_plan: CalibrationPlan | None = None
        self._rollback_bus_id: str | None = None
        self._rollback_snapshot: dict[str, Any] | None = None

        self._standalone_stream: Any | None = None
        self._standalone_tap: CalibrationTap | None = None
        self._standalone_rate: int = self._sample_rate

    @property
    def bus_id(self) -> str:
        return self._bus_id

    @property
    def last_plan(self) -> CalibrationPlan | None:
        return self._last_plan

    @property
    def can_rollback(self) -> bool:
        return self._rollback_snapshot is not None and self._rollback_bus_id is not None

    def phase_duration_s(self, phase: str) -> float:
        """Resolve the configured recording duration for a calibration phase."""
        key_map = {
            PHASE_SILENCE: "silence_duration_s",
            PHASE_SPEECH: "speech_duration_s",
        }
        key = key_map.get(phase)
        if key is None or key not in self._calibration_cfg:
            raise KeyError(f"Missing calibration duration key for phase '{phase}' in calibration config.")
        duration = float(self._calibration_cfg[key])
        if duration <= 0.0:
            raise ValueError(f"Calibration duration for '{phase}' must be positive, got {duration}.")
        return duration

    def cancel(self) -> None:
        """Signal any active recording phase to stop promptly."""
        self._cancel_event.set()

    def _open_standalone_stream(self) -> CalibrationTap:
        """Open and register a temporary sounddevice.InputStream when engine is stopped."""
        import sounddevice as sd

        resolved_device = self._input_device
        if resolved_device is None and self._device_manager is not None:
            saved_name = self._config.get("buses", self._bus_id, "device", "saved_input_name")
            if saved_name:
                resolved_device = self._device_manager.resolve_portaudio_index(saved_name, kind="input", allow_reinit=False)
            if resolved_device is None:
                resolved_device = self._device_manager.default_input_device_index()

        native_rate = self._sample_rate
        native_channels = 1
        try:
            dev_info = sd.query_devices(resolved_device, kind="input")
            if isinstance(dev_info, dict):
                raw_rate = dev_info.get("default_samplerate")
                if raw_rate is not None and float(raw_rate) > 0.0:
                    native_rate = int(round(float(raw_rate)))
                raw_ch = dev_info.get("max_input_channels")
                if raw_ch is not None and int(raw_ch) >= 1:
                    native_channels = min(2, int(raw_ch))
        except Exception as exc:
            _logger.debug(
                "Could not query native input format for device %r; falling back to %d Hz, 1 ch: %s",
                resolved_device,
                self._sample_rate,
                exc,
            )

        native_blocksize = max(1, int(round(self._frame_samples * (float(native_rate) / float(self._sample_rate)))))
        tap = CalibrationTap(capacity=256, frame_samples=native_blocksize, channels=native_channels)

        def _input_callback(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
            tap.push_frame(indata)

        dtype = str(self._config.get("audio", "stream_dtype"))
        latency = self._config.get("audio", "stream_latency")

        stream = sd.InputStream(
            device=resolved_device,
            samplerate=native_rate,
            blocksize=native_blocksize,
            dtype=dtype,
            channels=native_channels,
            callback=_input_callback,
            latency=latency,
        )
        if self._device_manager is not None:
            self._device_manager.register_stream(stream)
        try:
            stream.start()
        except Exception:
            self._close_standalone_stream(stream)
            raise

        self._standalone_stream = stream
        self._standalone_tap = tap
        self._standalone_rate = native_rate
        return tap

    def _close_standalone_stream(self, stream: Any | None = None) -> None:
        """Stop, close, and unregister the temporary standalone input stream."""
        target = stream if stream is not None else self._standalone_stream
        if target is None:
            return
        try:
            from utils.audio_streams import stop_and_close

            stop_and_close(target, name="calibration input stream")
        finally:
            if self._device_manager is not None:
                self._device_manager.unregister_stream(target)
            if target is self._standalone_stream:
                self._standalone_stream = None
                self._standalone_tap = None
                self._standalone_rate = self._sample_rate

    def _acquire_tap(self) -> tuple[CalibrationTap, bool]:
        """Return (active_tap, owns_stream)."""
        if self._external_tap is not None:
            return self._external_tap, False
        if self._standalone_tap is not None:
            return self._standalone_tap, False
        return self._open_standalone_stream(), True

    def record_phase(self, phase: str, duration_s: float | None = None) -> np.ndarray:
        """Capture mono float32 audio for a single calibration phase."""
        self._cancel_event.clear()
        target_duration = self.phase_duration_s(phase) if duration_s is None else float(duration_s)

        tap, owns_stream = self._acquire_tap()
        capture_rate = self._standalone_rate if self._external_tap is None else self._sample_rate
        total_samples = max(1, int(round(target_duration * capture_rate)))
        buffer = np.zeros(total_samples, dtype=np.float32)
        tap.clear()

        written = 0
        # Allow a generous wall-clock guard so stalled mock/hardware streams never hang forever
        deadline = time.monotonic() + max(target_duration * 2.5, target_duration + 2.0)

        try:
            while written < total_samples and not self._cancel_event.is_set():
                if time.monotonic() >= deadline:
                    _logger.warning("Calibration phase '%s' timed out at %d/%d samples.", phase, written, total_samples)
                    break

                got = tap.drain_into(buffer, write_offset=written)
                if got > 0:
                    chunk = buffer[written : written + got]
                    written += got
                    if self._on_level is not None:
                        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                        rms_db = max(-120.0, 20.0 * math.log10(max(rms, DB_EPSILON)))
                        self._on_level(rms_db)
                    if self._on_progress is not None:
                        self._on_progress(phase, min(1.0, written / float(total_samples)))
                else:
                    tap.wait_for_data(timeout=0.02)
        finally:
            if owns_stream:
                self._close_standalone_stream()

        captured = buffer[:written]
        if capture_rate != self._sample_rate and captured.size > 1:
            return _resample_mono(captured, capture_rate, self._sample_rate)
        return captured

    def run(
        self,
        *,
        phase_gate: Callable[[str], bool] | None = None,
    ) -> CalibrationPlan:
        """Execute all calibration phases and return a complete CalibrationPlan."""
        self._cancel_event.clear()
        _, owns_stream = self._acquire_tap()

        try:
            if phase_gate is not None and not phase_gate(PHASE_SILENCE):
                raise RuntimeError("Calibration cancelled before silence phase.")
            silence_audio = self.record_phase(PHASE_SILENCE)
            if self._cancel_event.is_set():
                raise RuntimeError("Calibration cancelled during silence phase.")
            silence_metrics = analyze_silence(silence_audio, sample_rate=self._sample_rate)

            if phase_gate is not None and not phase_gate(PHASE_SPEECH):
                raise RuntimeError("Calibration cancelled before speech phase.")
            speech_audio = self.record_phase(PHASE_SPEECH)
            if self._cancel_event.is_set():
                raise RuntimeError("Calibration cancelled during speech phase.")
            speech_metrics = analyze_speech(speech_audio, sample_rate=self._sample_rate, silence=silence_metrics)
        finally:
            if owns_stream:
                self._close_standalone_stream()

        metrics = AcousticMetrics(silence=silence_metrics, speech=speech_metrics)
        bus_cfg = self._config.get("buses", self._bus_id)
        engine_bounds = self._config.get("engine")
        plan = build_calibration_plan(metrics, bus_cfg, engine_bounds)
        self._last_plan = plan
        return plan

    def apply_plan(
        self,
        bus_id: str,
        plan: CalibrationPlan,
        selected_paths: Sequence[str] | set[str],
        preset_name: str | None = None,
    ) -> list[str]:
        """Snapshot current bus config, apply selected recommendations, and optionally save a preset."""
        selected = set(selected_paths)
        current_bus_cfg = self._config.get("buses", bus_id)

        # Preserve original pre-calibration snapshot across repeated Apply clicks in this session
        if self._rollback_snapshot is None or self._rollback_bus_id != bus_id:
            self._rollback_bus_id = bus_id
            self._rollback_snapshot = copy.deepcopy(current_bus_cfg)

        reconciled_chain = list((current_bus_cfg.get("dsp") or {}).get("chain") or [])
        enabled_toggled = False
        applied_paths: list[str] = []

        for rec in plan.recommendations:
            if rec.config_rel_path not in selected:
                continue
            if rec.config_rel_path == "dsp.chain":
                continue

            full_path = f"buses.{bus_id}.{rec.config_rel_path}"
            self._config.set(full_path, copy.deepcopy(rec.recommended_value))
            applied_paths.append(full_path)

            parts = rec.config_rel_path.split(".")
            if len(parts) == 3 and parts[0] == "dsp" and parts[2] == "enabled":
                fid = parts[1]
                enabled_toggled = True
                if rec.recommended_value is True:
                    if fid not in reconciled_chain:
                        reconciled_chain.append(fid)
                elif rec.recommended_value is False:
                    reconciled_chain = [item for item in reconciled_chain if item != fid]

        if "dsp.chain" in selected or enabled_toggled:
            sorted_chain = _sort_chain_canonical(list(dict.fromkeys(reconciled_chain)))
            chain_path = f"buses.{bus_id}.dsp.chain"
            self._config.set(chain_path, sorted_chain)
            applied_paths.append(chain_path)

        if preset_name is not None and preset_name.strip():
            clean_name = preset_name.strip()
            if hasattr(self._config, "save_preset"):
                self._config.save_preset(clean_name, bus_id=bus_id)
            else:
                self._config.save_current_as_preset(name=clean_name, bus_id=bus_id)

        return applied_paths

    def rollback(self) -> bool:
        """Restore the bus configuration captured immediately before the first apply_plan()."""
        if self._rollback_snapshot is None or self._rollback_bus_id is None:
            return False

        bus_id = self._rollback_bus_id
        snapshot = self._rollback_snapshot

        if "active_preset" in snapshot:
            self._config.set(f"buses.{bus_id}.active_preset", copy.deepcopy(snapshot["active_preset"]))

        engine_cfg = snapshot.get("engine")
        if isinstance(engine_cfg, dict):
            for key, value in engine_cfg.items():
                self._config.set(f"buses.{bus_id}.engine.{key}", copy.deepcopy(value))

        dsp_cfg = snapshot.get("dsp")
        if isinstance(dsp_cfg, dict):
            for key, value in dsp_cfg.items():
                if isinstance(value, dict) and key != "instances":
                    for sub_key, sub_val in value.items():
                        self._config.set(f"buses.{bus_id}.dsp.{key}.{sub_key}", copy.deepcopy(sub_val))
                else:
                    self._config.set(f"buses.{bus_id}.dsp.{key}", copy.deepcopy(value))

        self._rollback_snapshot = None
        self._rollback_bus_id = None
        return True
