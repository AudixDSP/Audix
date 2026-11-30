"""Unit tests for pure NumPy acoustic analysis and calibration planning (dsp/calibration.py)."""

from __future__ import annotations

import copy
import json
import math
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from dsp.calibration import (
    AcousticMetrics,
    SilenceMetrics,
    SpeechMetrics,
    analyze_silence,
    analyze_speech,
    build_calibration_plan,
)

_SAMPLE_RATE: int = 48_000
_CANONICAL_ORDER: tuple[str, ...] = (
    "highpass",
    "webrtc_aec",
    "transient_removal",
    "noise_gate",
    "webrtc_ns",
    "deepfilter",
    "rnnoise",
    "voice_isolation_gate",
    "voice_isolation_tse",
    "ir_convolution",
    "vst3",
    "deesser",
    "agc",
    "webrtc_agc",
    "compressor",
    "limiter",
)


def _canonical_ranks(chain: tuple[str, ...] | list[str]) -> list[int]:
    rank_map = {fid: idx for idx, fid in enumerate(_CANONICAL_ORDER)}
    return [rank_map.get(fid.partition(":")[0], 9999) for fid in chain]


def _load_default_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    repo_root = Path(__file__).resolve().parents[3]
    with (repo_root / "config-default.json").open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return copy.deepcopy(raw["buses"]["bus_1"]), copy.deepcopy(raw["engine"])


def _make_speech_signal(
    duration_s: float = 2.0,
    amp: float = 0.18,
    sibilance_amp: float = 0.01,
    noise_amp: float = 0.0005,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a voiced speech-like signal with syllables, pauses, and optional sibilance."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * _SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / float(_SAMPLE_RATE)

    envelope = np.where(np.sin(2.0 * np.pi * 2.5 * t) > -0.1, 1.0, 0.0)
    speech_body = (
        0.55 * np.sin(2.0 * np.pi * 420.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 1100.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 2200.0 * t)
    )
    sibilance = sibilance_amp * np.sin(2.0 * np.pi * 6500.0 * t)
    noise = rng.normal(0.0, noise_amp, size=n)
    sig = envelope * (amp * speech_body + sibilance) + noise
    return sig.astype(np.float32)


class TestDSPCalibration(unittest.TestCase):
    """Verify silence, speech, and calibration plan logic."""

    def setUp(self) -> None:
        self.bus_cfg, self.engine_bounds = _load_default_configs()

    def test_clean_room_minimal_processing(self) -> None:
        rng = np.random.default_rng(1)
        silence_audio = rng.normal(0.0, 0.0003, size=_SAMPLE_RATE * 2).astype(np.float32)
        speech_audio = _make_speech_signal(duration_s=2.0, amp=0.18, sibilance_amp=0.005, noise_amp=0.0003)

        silence = analyze_silence(silence_audio, _SAMPLE_RATE)
        speech = analyze_speech(speech_audio, _SAMPLE_RATE, silence=silence)

        self.assertLess(silence.noise_floor_p90_dbfs, -55.0)
        self.assertFalse(silence.hum_detected)
        self.assertIsNone(silence.hum_frequency_hz)
        self.assertGreater(speech.snr_db, 25.0)
        self.assertLess(speech.clipping_ratio, 0.001)

        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=speech), self.bus_cfg, self.engine_bounds)
        self.assertIn("limiter", plan.recommended_chain)
        self.assertNotIn("deepfilter", plan.recommended_chain)
        self.assertNotIn("rnnoise", plan.recommended_chain)
        self.assertNotIn("highpass", plan.recommended_chain)
        ranks = _canonical_ranks(plan.recommended_chain)
        self.assertEqual(ranks, sorted(ranks))

    def test_60hz_hum_and_fan_noise(self) -> None:
        rng = np.random.default_rng(7)
        n = _SAMPLE_RATE * 2
        t = np.arange(n, dtype=np.float64) / float(_SAMPLE_RATE)
        hum = 0.025 * np.sin(2.0 * np.pi * 60.0 * t) + 0.012 * np.sin(2.0 * np.pi * 120.0 * t) + 0.006 * np.sin(2.0 * np.pi * 180.0 * t)
        fan_noise = rng.normal(0.0, 0.015, size=n)
        silence_audio = (hum + fan_noise).astype(np.float32)
        speech_audio = (_make_speech_signal(duration_s=2.0, amp=0.15, noise_amp=0.015, seed=8) + hum).astype(np.float32)

        silence = analyze_silence(silence_audio, _SAMPLE_RATE)
        speech = analyze_speech(speech_audio, _SAMPLE_RATE, silence=silence)

        self.assertTrue(silence.hum_detected)
        self.assertEqual(silence.hum_frequency_hz, 60.0)
        self.assertGreater(silence.hum_prominence_db, 12.0)

        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=speech), self.bus_cfg, self.engine_bounds)
        rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}

        self.assertTrue(rec_map.get("dsp.highpass.enabled"))
        self.assertGreaterEqual(float(rec_map.get("dsp.highpass.cutoff_hz", 0.0)), 80.0)
        self.assertTrue(rec_map.get("dsp.deepfilter.enabled") or rec_map.get("dsp.rnnoise.enabled"))
        self.assertIn("highpass", plan.recommended_chain)
        ranks = _canonical_ranks(plan.recommended_chain)
        self.assertEqual(ranks, sorted(ranks))

    def test_50hz_hum_detection(self) -> None:
        rng = np.random.default_rng(11)
        n = _SAMPLE_RATE * 2
        t = np.arange(n, dtype=np.float64) / float(_SAMPLE_RATE)
        hum50 = 0.02 * np.sin(2.0 * np.pi * 50.0 * t) + 0.01 * np.sin(2.0 * np.pi * 100.0 * t) + rng.normal(0.0, 0.002, size=n)
        silence = analyze_silence(hum50.astype(np.float32), _SAMPLE_RATE)

        self.assertTrue(silence.hum_detected)
        self.assertEqual(silence.hum_frequency_hz, 50.0)

    def test_transient_clicks_enable_transient_removal(self) -> None:
        rng = np.random.default_rng(15)
        n = _SAMPLE_RATE * 2
        silence_audio = rng.normal(0.0, 0.0005, size=n).astype(np.float32)
        for sec in (0.2, 0.6, 1.0, 1.4, 1.8):
            idx = int(sec * _SAMPLE_RATE)
            silence_audio[idx : idx + 20] = 0.35

        silence = analyze_silence(silence_audio, _SAMPLE_RATE)
        speech = analyze_speech(_make_speech_signal(duration_s=2.0), _SAMPLE_RATE, silence=silence)
        self.assertGreaterEqual(silence.transient_click_density, 2.0)

        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=speech), self.bus_cfg, self.engine_bounds)
        rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}
        self.assertTrue(rec_map.get("dsp.transient_removal.enabled"))
        self.assertIn("transient_removal", plan.recommended_chain)

    def test_clipping_voice_reduces_gain_and_enables_limiter(self) -> None:
        rng = np.random.default_rng(21)
        silence_audio = rng.normal(0.0, 0.0004, size=_SAMPLE_RATE).astype(np.float32)
        hot_speech = np.clip(_make_speech_signal(duration_s=2.0, amp=1.8), -1.0, 1.0).astype(np.float32)

        silence = analyze_silence(silence_audio, _SAMPLE_RATE)
        speech = analyze_speech(hot_speech, _SAMPLE_RATE, silence=silence)
        self.assertGreater(speech.clipping_ratio, 0.001)

        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=speech), self.bus_cfg, self.engine_bounds)
        rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}

        self.assertIn("engine.raw_input_gain", rec_map)
        self.assertLess(float(rec_map["engine.raw_input_gain"]), 1.0)
        self.assertGreaterEqual(float(rec_map["engine.raw_input_gain"]), float(self.engine_bounds["raw_input_gain_min"]))
        self.assertTrue(rec_map.get("dsp.limiter.enabled"))

    def test_sibilant_voice_enables_deesser(self) -> None:
        rng = np.random.default_rng(31)
        silence_audio = rng.normal(0.0, 0.0003, size=_SAMPLE_RATE).astype(np.float32)
        sibilant_speech = _make_speech_signal(duration_s=2.0, amp=0.14, sibilance_amp=0.16, noise_amp=0.0003)

        silence = analyze_silence(silence_audio, _SAMPLE_RATE)
        speech = analyze_speech(sibilant_speech, _SAMPLE_RATE, silence=silence)
        self.assertGreaterEqual(speech.sibilance_ratio, 0.25)

        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=speech), self.bus_cfg, self.engine_bounds)
        rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}
        self.assertTrue(rec_map.get("dsp.deesser.enabled"))
        self.assertIn("deesser", plan.recommended_chain)

    def test_pre_gain_calculation_from_unity_not_current_gain(self) -> None:
        """raw_input_gain is computed from unity 1.0 regardless of prior current_gain."""
        silence = SilenceMetrics(
            rms_dbfs=-70.0,
            noise_floor_p90_dbfs=-66.0,
            hum_detected=False,
            hum_frequency_hz=None,
            hum_prominence_db=0.0,
            low_end_rumble_ratio=0.05,
            transient_click_density=0.0,
        )
        # Speech already at target -18.0 dBFS with clean headroom (-6.0 dBFS peak)
        on_target_speech = SpeechMetrics(
            active_speech_ratio=0.6,
            speech_rms_dbfs=-18.0,
            peak_dbfs=-6.0,
            clipping_ratio=0.0,
            snr_db=52.0,
            sibilance_ratio=0.05,
            crest_factor_db=12.0,
        )

        # Even if current_gain was previously 0.5 or 1.8, calibration resets it to 1.0
        for stale_gain in (0.5, 1.8):
            cfg = copy.deepcopy(self.bus_cfg)
            cfg["engine"]["raw_input_gain"] = stale_gain
            plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=on_target_speech), cfg, self.engine_bounds)
            rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}
            self.assertEqual(rec_map.get("engine.raw_input_gain"), 1.0)

        # Clipping with stale current_gain=0.5 must compute from unity (0.71), not 0.5 * 0.71 (0.35)
        clipping_speech = SpeechMetrics(
            active_speech_ratio=0.6,
            speech_rms_dbfs=-10.0,
            peak_dbfs=0.0,
            clipping_ratio=0.02,
            snr_db=60.0,
            sibilance_ratio=0.05,
            crest_factor_db=10.0,
        )
        cfg = copy.deepcopy(self.bus_cfg)
        cfg["engine"]["raw_input_gain"] = 0.5
        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=clipping_speech), cfg, self.engine_bounds)
        rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}
        expected_gain = round(10.0 ** (-3.0 / 20.0), 2)
        self.assertAlmostEqual(float(rec_map["engine.raw_input_gain"]), expected_gain, places=2)

    def test_post_gain_offset_propagates_to_downstream_thresholds(self) -> None:
        """Boosting raw_input_gain shifts noise floor and speech RMS used by downstream filters."""
        # Pre-gain: noise p90 = -58 dBFS (quiet pre-gain), speech RMS = -25 dBFS, peak = -11 dBFS
        # Calibration boosts gain to 2.0 (+6.02 dB) => post_noise_p90 ~ -51.98 dBFS (> -55), post_speech_rms ~ -18.98 dBFS
        silence = SilenceMetrics(
            rms_dbfs=-60.0,
            noise_floor_p90_dbfs=-58.0,
            hum_detected=False,
            hum_frequency_hz=None,
            hum_prominence_db=0.0,
            low_end_rumble_ratio=0.05,
            transient_click_density=0.0,
        )
        speech = SpeechMetrics(
            active_speech_ratio=0.6,
            speech_rms_dbfs=-25.0,
            peak_dbfs=-11.0,
            clipping_ratio=0.0,
            snr_db=35.0,
            sibilance_ratio=0.05,
            crest_factor_db=14.0,
        )
        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=speech), self.bus_cfg, self.engine_bounds)
        rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}

        self.assertEqual(rec_map.get("engine.raw_input_gain"), 2.0)
        gain_offset_db = 20.0 * math.log10(2.0)
        expected_gate = round(-58.0 + gain_offset_db + 6.0, 1)
        expected_comp = round(-25.0 + gain_offset_db - 2.0, 1)

        # Noise gate enabled because post-gain noise (-52 dBFS) > -55 dBFS
        self.assertTrue(rec_map.get("dsp.noise_gate.enabled"))
        self.assertEqual(rec_map.get("dsp.noise_gate.threshold_db"), expected_gate)
        # Compressor threshold uses post-gain speech RMS (~ -21.0 dB), not pre-gain (-27.0 dB)
        self.assertTrue(rec_map.get("dsp.compressor.enabled"))
        self.assertEqual(rec_map.get("dsp.compressor.threshold_db"), expected_comp)

    def test_explicit_disable_recommendations_for_active_unneeded_filters(self) -> None:
        """Previously enabled static filters that are no longer needed emit explicit enabled=False recs."""
        silence = SilenceMetrics(
            rms_dbfs=-72.0,
            noise_floor_p90_dbfs=-68.0,
            hum_detected=False,
            hum_frequency_hz=None,
            hum_prominence_db=0.0,
            low_end_rumble_ratio=0.02,
            transient_click_density=0.0,
        )
        speech = SpeechMetrics(
            active_speech_ratio=0.65,
            speech_rms_dbfs=-18.0,
            peak_dbfs=-8.0,
            clipping_ratio=0.0,
            snr_db=54.0,
            sibilance_ratio=0.05,
            crest_factor_db=10.0,
        )
        static_filters = ("highpass", "transient_removal", "noise_gate", "deepfilter", "rnnoise", "deesser", "compressor", "agc")
        for fid in static_filters:
            self.bus_cfg["dsp"][fid]["enabled"] = True
        self.bus_cfg["dsp"]["chain"] = list(static_filters)

        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=speech), self.bus_cfg, self.engine_bounds)
        rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}

        for fid in static_filters:
            self.assertIn(f"dsp.{fid}.enabled", rec_map)
            self.assertFalse(rec_map[f"dsp.{fid}.enabled"])

    def test_plan_clamping_and_canonical_chain_with_existing_multi_instance(self) -> None:
        rng = np.random.default_rng(51)
        self.bus_cfg["dsp"]["chain"] = ["limiter", "vst3:custom01", "highpass"]
        very_quiet_speech = _make_speech_signal(duration_s=2.0, amp=0.005, noise_amp=0.0001)
        silence = analyze_silence(rng.normal(0.0, 0.0001, size=_SAMPLE_RATE).astype(np.float32), _SAMPLE_RATE)
        speech = analyze_speech(very_quiet_speech, _SAMPLE_RATE, silence=silence)

        plan = build_calibration_plan(AcousticMetrics(silence=silence, speech=speech), self.bus_cfg, self.engine_bounds)
        rec_map = {r.config_rel_path: r.recommended_value for r in plan.recommendations}

        if "engine.raw_input_gain" in rec_map:
            gain = float(rec_map["engine.raw_input_gain"])
            self.assertGreaterEqual(gain, float(self.engine_bounds["raw_input_gain_min"]))
            self.assertLessEqual(gain, float(self.engine_bounds["raw_input_gain_max"]))

        self.assertIn("vst3:custom01", plan.recommended_chain)
        ranks = _canonical_ranks(plan.recommended_chain)
        self.assertEqual(ranks, sorted(ranks))


if __name__ == "__main__":
    unittest.main()
