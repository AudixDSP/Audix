"""Unit tests for Target Speaker Extraction (TSE) / Voiceprint DSP filter."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Allow running this pure unittest + numpy suite in environments without numba
# (dsp/filters/__init__.py eagerly imports numba-backed sibling filters).
if importlib.util.find_spec("numba") is None and "dsp.filters" not in sys.modules:
    _filters_pkg = types.ModuleType("dsp.filters")
    _filters_pkg.__path__ = [str(Path(__file__).resolve().parents[3] / "dsp" / "filters")]
    sys.modules["dsp.filters"] = _filters_pkg

from dsp.filters.voice_isolation import (  # noqa: E402
    VoiceIsolationTSEFilter,
    VoiceprintStore,
    discover_voice_isolation_models,
    enroll_voiceprint,
    prepare_reference_audio,
    resolve_voice_isolation_model_path,
)
from dsp.filters.voice_isolation.backends import TSEIsolationBackend  # noqa: E402
from dsp.types import FilterState  # noqa: E402
from utils.constants import CANONICAL_FRAME_SAMPLES, CANONICAL_SAMPLE_RATE  # noqa: E402


class _FakeOrtInput:
    def __init__(self, name: str, shape: list[int | str]) -> None:
        self.name = name
        self.shape = shape


class _FakeStatefulEnrollSession:
    def get_inputs(self) -> list[_FakeOrtInput]:
        return [_FakeOrtInput("enroll_wav", [1, 48_000])]

    def run(self, _outputs: object, _feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [
            np.ones((1, 16), dtype=np.float32),
            np.ones((1, 8, 16), dtype=np.float32),
            np.ones((1, 8, 16), dtype=np.float32),
        ]


class _FakeStatefulChunkSession:
    def __init__(self, gain: float = 0.5) -> None:
        self.gain = gain
        self.call_count = 0

    def get_inputs(self) -> list[_FakeOrtInput]:
        return [
            _FakeOrtInput("wav", [1, "T"]),
            _FakeOrtInput("enroll_n", [1, 16]),
            _FakeOrtInput("k", [1, 8, 16]),
            _FakeOrtInput("v", [1, 8, 16]),
            _FakeOrtInput("h", [2, 4, 8]),
            _FakeOrtInput("c", [2, 4, 8]),
        ]

    def run(self, _outputs: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.call_count += 1
        wav = feeds["wav"][0]
        win = 512
        hop = 128
        num_hops = max(1, (wav.size - (win - hop)) // hop)
        frames = np.zeros((1, num_hops, win), dtype=np.float32)
        # Synthesize Hann-windowed scaled frames so 4x COLA * 0.5 recovers `gain * signal`
        hann = np.hanning(win).astype(np.float32)
        for i in range(num_hops):
            seg = wav[i * hop : i * hop + win]
            frames[0, i, : seg.size] = seg * hann[: seg.size] * self.gain
        h_out = np.asarray(feeds["h"], dtype=np.float32) + 1.0
        c_out = np.asarray(feeds["c"], dtype=np.float32) + 1.0
        return [frames, h_out, c_out]


class TestEnrollmentAndFeatures(unittest.TestCase):
    """Tests for reference audio preparation and VoiceprintStore."""

    def test_prepare_reference_audio_resamples_stereo_and_pads_or_trims(self) -> None:
        sr = CANONICAL_SAMPLE_RATE
        t = np.arange(4 * sr, dtype=np.float32) / float(sr)
        mono = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        seg = prepare_reference_audio(mono, sample_rate=sr, target_duration_s=3.0, target_rate=16_000)

        self.assertEqual(seg.dtype, np.float32)
        self.assertEqual(seg.shape, (48_000,))
        self.assertTrue(np.all(np.isfinite(seg)))

        short_stereo = np.full((1000, 2), 0.25, dtype=np.float32)
        seg_short = prepare_reference_audio(short_stereo, sample_rate=48_000, target_duration_s=1.0, target_rate=16_000)
        self.assertEqual(seg_short.shape, (16_000,))
        self.assertEqual(seg_short.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(seg_short)))

    def test_voiceprint_store_atomic_lifecycle_and_path_traversal_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "voiceprints"
            store = VoiceprintStore(root_dir=root)

            # Side-effect free when directory does not exist yet
            self.assertEqual(store.list_profiles(), [])
            self.assertIsNone(store.get_profile("Alice"))
            self.assertFalse(root.exists())

            # Path traversal and invalid names rejected
            for bad_name in ("", " ", ".", "..", "../evil", "a/b", "a\\b", "foo..bar", "bad\x00name"):
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_name!r}"):
                    store.get_profile(bad_name)
                with self.assertRaises(ValueError, msg=f"Expected ValueError on save for {bad_name!r}"):
                    store.save_profile(bad_name, np.zeros(1600, dtype=np.float32))

            # Single-pass enrollment
            sr = CANONICAL_SAMPLE_RATE
            t = np.arange(4 * sr, dtype=np.float32) / float(sr)
            speech = (0.3 * np.sin(2.0 * np.pi * 250.0 * t)).astype(np.float32)

            profile = enroll_voiceprint(
                store,
                name="Alice",
                samples_48k=speech,
                sample_rate=sr,
                target_duration_s=3.0,
            )
            self.assertEqual(profile.name, "Alice")
            self.assertTrue(profile.reference_wav_path.is_file())

            loaded = store.get_profile("Alice")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.name, "Alice")
            self.assertEqual(len(store.list_profiles()), 1)

            ref_audio = store.load_reference_audio(loaded)
            self.assertEqual(ref_audio.shape, (48_000,))
            self.assertEqual(ref_audio.dtype, np.float32)

            self.assertTrue(store.delete_profile("Alice"))
            self.assertFalse(store.delete_profile("Alice"))
            self.assertEqual(store.list_profiles(), [])


class TestVoiceprintBackends(unittest.TestCase):
    """Tests for TSEIsolationBackend."""

    def test_tse_isolation_backend_canonical_framing_and_latency(self) -> None:
        ref = np.zeros(48_000, dtype=np.float32)
        calls: list[tuple[int, int]] = []

        def _passthrough_runner(chunk_16k: np.ndarray, ref_16k: np.ndarray) -> np.ndarray:
            calls.append((chunk_16k.size, ref_16k.size))
            return (0.5 * chunk_16k).astype(np.float32)

        backend = TSEIsolationBackend(
            reference_16k=ref,
            model_runner=_passthrough_runner,
            chunk_samples_16k=320,
        )
        try:
            self.assertGreater(backend.latency_samples, 0)
            self.assertEqual(backend.latency_samples, 320 * 3 + 10 + 10)

            out = np.zeros(CANONICAL_FRAME_SAMPLES, dtype=np.float32)
            frame = np.full(CANONICAL_FRAME_SAMPLES, 0.4, dtype=np.float32)

            outputs: list[np.ndarray] = []
            for _ in range(10):
                backend.process_frame(frame, out)
                self.assertEqual(out.shape, (CANONICAL_FRAME_SAMPLES,))
                self.assertEqual(out.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(out)))
                outputs.append(out.copy())

            # 10 canonical frames (1600 samples @ 16k) -> 5 calls of 320 samples
            self.assertEqual(len(calls), 5)
            self.assertEqual(calls[0], (320, 48_000))
            # After lookahead priming (~2 frames), steady-state output converges near 0.5 * 0.4 = 0.2
            steady_mean = float(np.mean(outputs[-1]))
            self.assertAlmostEqual(steady_mean, 0.2, delta=0.05)

            backend.reset()
            backend.process_frame(np.zeros(CANONICAL_FRAME_SAMPLES, dtype=np.float32), out)
            self.assertTrue(np.allclose(out, 0.0, atol=1e-6))
        finally:
            backend.release()

    def test_stateful_tse_async_worker_ola_reset_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vi = Path(tmp) / "voice_isolation"
            enr_dir = vi / "enroll"
            vi.mkdir(parents=True)
            enr_dir.mkdir(parents=True)
            chunk_model = vi / "chunk_fp16.onnx"
            enroll_model = enr_dir / "enroll_fp16.onnx"
            chunk_model.write_bytes(b"stub")
            enroll_model.write_bytes(b"stub")

            fake_chunk = _FakeStatefulChunkSession(gain=0.5)
            fake_enroll = _FakeStatefulEnrollSession()
            session_calls: list[tuple[str, int, bool]] = []

            def _mock_create_session(
                model_path: Path,
                *,
                intra_op_threads: int = 1,
                prefer_dml: bool = False,
            ) -> object:
                session_calls.append((model_path.name, intra_op_threads, prefer_dml))
                return fake_enroll if "enroll" in model_path.stem else fake_chunk

            ref = np.full(48_000, 0.1, dtype=np.float32)
            with patch("dsp.filters.voice_isolation.backends._create_onnx_session", side_effect=_mock_create_session):
                backend = TSEIsolationBackend(reference_16k=ref, model_path=chunk_model)

            try:
                # fp16 model should request prefer_dml=True and intra_op_threads >= 2
                self.assertEqual(session_calls[0][0], "chunk_fp16.onnx")
                self.assertGreaterEqual(session_calls[0][1], 2)
                self.assertTrue(session_calls[0][2])
                self.assertEqual(backend.latency_samples, 1024 * 3 + 10 + 10)
                self.assertIsNotNone(backend._worker_thread)
                assert backend._worker_thread is not None
                self.assertTrue(backend._worker_thread.is_alive())

                frame = np.full(CANONICAL_FRAME_SAMPLES, 0.4, dtype=np.float32)
                out = np.zeros(CANONICAL_FRAME_SAMPLES, dtype=np.float32)

                # Feed frames at a paced rate so background worker processes and fills _out_ring
                outputs: list[np.ndarray] = []
                for _ in range(25):
                    backend.process_frame(frame, out)
                    self.assertEqual(out.shape, (CANONICAL_FRAME_SAMPLES,))
                    self.assertTrue(np.all(np.isfinite(out)))
                    outputs.append(out.copy())
                    time.sleep(0.004)

                self.assertGreater(fake_chunk.call_count, 0)
                # Steady-state output after 64 ms priming + OLA ramp should be near 0.5 * 0.4 = 0.2
                self.assertAlmostEqual(float(np.mean(outputs[-1])), 0.2, delta=0.05)

                # Reset clears rings and signals worker to reset LSTM/OLA state
                backend.reset()
                backend.process_frame(np.zeros(CANONICAL_FRAME_SAMPLES, dtype=np.float32), out)
                self.assertTrue(np.allclose(out, 0.0, atol=1e-6))
            finally:
                backend.release()

            self.assertFalse(backend._worker_thread.is_alive())


class TestVoiceprintFilter(unittest.TestCase):
    """Tests for VoiceprintFilter lifecycle, bypass, crossfade, and error handling."""

    def _enroll_test_profile(self, store: VoiceprintStore, name: str = "SpeakerA") -> None:
        sr = CANONICAL_SAMPLE_RATE
        t = np.arange(3 * sr, dtype=np.float32) / float(sr)
        speech = (0.3 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
        enroll_voiceprint(
            store,
            name=name,
            samples_48k=speech,
            sample_rate=sr,
            target_duration_s=3.0,
        )

    def test_bit_exact_bypass_and_one_frame_crossfade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = VoiceprintStore(root_dir=Path(tmp) / "voiceprints")
            self._enroll_test_profile(store)

            flt = VoiceIsolationTSEFilter(
                frame_samples=CANONICAL_FRAME_SAMPLES,
                channels=1,
                settings={
                    "enabled": False,
                    "profile_name": "SpeakerA",
                },
                store=store,
                tse_runner=lambda chunk, _ref: np.zeros_like(chunk),
            )
            try:
                self.assertFalse(flt.is_prewarm)
                self.assertEqual(flt.state, FilterState.UNPREPARED)

                rng = np.random.default_rng(7)
                frame = rng.uniform(-0.5, 0.5, size=CANONICAL_FRAME_SAMPLES).astype(np.float32)

                # Steady-state bypass is bit-exact identity
                out_bypass, metric = flt.process(frame)
                self.assertIsNone(metric)
                self.assertTrue(np.array_equal(out_bypass, frame))

                # Prepare synchronously and enable -> next frame executes 1-frame crossfade
                flt.warm_up()
                self.assertEqual(flt.state, FilterState.READY)
                flt.apply_settings({"enabled": True})

                const_frame = np.full(CANONICAL_FRAME_SAMPLES, 0.8, dtype=np.float32)
                fade_in_out, _ = flt.process(const_frame)
                # At sample 0 ramp=0 -> output equals dry (0.8); at end ramp->1 -> zeroed wet
                self.assertAlmostEqual(float(fade_in_out[0]), 0.8, places=5)
                self.assertLess(float(fade_in_out[-1]), 0.05)

                # Disable -> 1-frame crossfade back to dry, then bit-exact bypass
                flt.apply_settings({"enabled": False})
                fade_out, _ = flt.process(const_frame)
                self.assertLess(float(fade_out[0]), 0.05)
                self.assertAlmostEqual(float(fade_out[-1]), 0.8, delta=0.02)

                after_bypass, after_metric = flt.process(frame)
                self.assertIsNone(after_metric)
                self.assertTrue(np.array_equal(after_bypass, frame))
            finally:
                flt.release()

    def test_fail_fast_on_missing_profile_or_missing_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = VoiceprintStore(root_dir=Path(tmp) / "voiceprints")

            # 1. Missing profile -> FAILED with descriptive last_error
            flt_missing_profile = VoiceIsolationTSEFilter(
                settings={"enabled": False, "profile_name": "DoesNotExist"},
                store=store,
                tse_runner=lambda chunk, _ref: chunk,
            )
            try:
                with self.assertRaises(FileNotFoundError):
                    flt_missing_profile.warm_up()
                self.assertEqual(flt_missing_profile.state, FilterState.FAILED)
                self.assertIsNotNone(flt_missing_profile.last_error)
                assert flt_missing_profile.last_error is not None
                self.assertIn("DoesNotExist", flt_missing_profile.last_error)
            finally:
                flt_missing_profile.release()

            # 2. Missing ONNX model (no injected runner) -> FAILED with descriptive last_error
            self._enroll_test_profile(store, name="ValidSpeaker")
            flt_missing_model = VoiceIsolationTSEFilter(
                settings={
                    "enabled": False,
                    "profile_name": "ValidSpeaker",
                    "model_path": str(Path(tmp) / "nonexistent_voxlock.onnx"),
                },
                store=store,
            )
            try:
                with self.assertRaises((FileNotFoundError, ImportError)):
                    flt_missing_model.warm_up()
                self.assertEqual(flt_missing_model.state, FilterState.FAILED)
                self.assertIsNotNone(flt_missing_model.last_error)
            finally:
                flt_missing_model.release()

    def test_model_discovery_resolution_and_rebuild_on_model_name_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_root = Path(tmp) / "models"
            user_models_root = Path(tmp) / "user_models"
            vi_dir = models_root / "voice_isolation"
            user_vi_dir = user_models_root / "voice_isolation"
            enroll_dir = vi_dir / "enroll"
            vi_dir.mkdir(parents=True)
            user_vi_dir.mkdir(parents=True)
            enroll_dir.mkdir(parents=True)

            # Empty directories -> resolve raises FileNotFoundError cleanly
            with (
                patch("dsp.filters.voice_isolation.filter.user_models_dir", return_value=user_models_root),
                patch("dsp.filters.voice_isolation.filter.bundled_models_dir", return_value=models_root),
                self.assertRaises(FileNotFoundError),
            ):
                resolve_voice_isolation_model_path()

            (vi_dir / "chunk_int8.onnx").write_bytes(b"stub")
            (vi_dir / "chunk_fp16.onnx").write_bytes(b"stub")
            (user_vi_dir / "chunk_fp16.onnx").write_bytes(b"user-override")
            (user_vi_dir / "chunk_custom.onnx").write_bytes(b"user-custom")
            (enroll_dir / "enroll.onnx").write_bytes(b"stub")

            with (
                patch("dsp.filters.voice_isolation.filter.user_models_dir", return_value=user_models_root),
                patch("dsp.filters.voice_isolation.filter.bundled_models_dir", return_value=models_root),
            ):
                self.assertEqual(
                    discover_voice_isolation_models(),
                    ["chunk_custom", "chunk_fp16", "chunk_int8"],
                )
                self.assertEqual(
                    resolve_voice_isolation_model_path("chunk_fp16"),
                    user_vi_dir / "chunk_fp16.onnx",
                )
                self.assertEqual(
                    resolve_voice_isolation_model_path(),
                    vi_dir / "chunk_int8.onnx",
                )
                override = str(Path(tmp) / "custom.onnx")
                self.assertEqual(
                    resolve_voice_isolation_model_path("chunk_int8", override),
                    Path(override),
                )
                with self.assertRaises(FileNotFoundError):
                    resolve_voice_isolation_model_path("nonexistent_model")

            store = VoiceprintStore(root_dir=Path(tmp) / "voiceprints")
            self._enroll_test_profile(store, name="SpeakerA")
            tse_flt = VoiceIsolationTSEFilter(
                settings={"enabled": True, "profile_name": "SpeakerA", "model_name": "chunk_int8"},
                store=store,
                tse_runner=lambda chunk, _ref: chunk,
            )
            try:
                tse_flt.warm_up()
                self.assertEqual(tse_flt.state, FilterState.READY)
                self.assertGreater(tse_flt.latency_samples, 0)
                gen_before = tse_flt.prepare_generation
                tse_flt.apply_settings({"model_name": "chunk_fp16"})
                self.assertEqual(tse_flt.model_name, "chunk_fp16")
                self.assertGreater(tse_flt.prepare_generation, gen_before)
            finally:
                tse_flt.release()

    def test_resolve_enroll_model_path_prefers_matching_precision(self) -> None:
        from dsp.filters.voice_isolation.backends import _pad_or_trim_1d, _resolve_enroll_model_path

        with tempfile.TemporaryDirectory() as tmp:
            vi = Path(tmp) / "voice_isolation"
            enr = vi / "enroll"
            vi.mkdir(parents=True)
            enr.mkdir(parents=True)
            (enr / "enroll.onnx").write_bytes(b"stub")
            (enr / "enroll_fp16.onnx").write_bytes(b"stub")

            self.assertEqual(_resolve_enroll_model_path(vi / "chunk_int8.onnx"), enr / "enroll.onnx")
            self.assertEqual(_resolve_enroll_model_path(vi / "chunk_fp16.onnx"), enr / "enroll_fp16.onnx")

        trimmed = _pad_or_trim_1d(np.ones(10, dtype=np.float32), 4)
        self.assertEqual(trimmed.shape, (4,))
        padded = _pad_or_trim_1d(np.ones(2, dtype=np.float32), 5)
        self.assertEqual(padded.shape, (5,))
        self.assertEqual(float(padded[4]), 0.0)


if __name__ == "__main__":
    unittest.main()
