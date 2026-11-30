"""Pure NumPy acoustic analysis and DSP calibration plan builder.

Implements offline microphone and room acoustic profiling (silence noise floor,
mains hum, low-end rumble, transient clicks, active speech RMS/peak/clipping,
SNR, sibilance, and crest factor) and produces schema-valid, clamped
recommendations for an Audix bus pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from utils.constants import CANONICAL_SAMPLE_RATE, DB_EPSILON

_CANONICAL_FALLBACK_RANKS: dict[str, int] = {
    fid: idx
    for idx, fid in enumerate(
        (
            "highpass",
            "webrtc_aec",
            "transient_removal",
            "noise_gate",
            "webrtc_ns",
            "deepfilter",
            "rnnoise",
            "voice_isolation_tse",
            "ir_convolution",
            "vst3",
            "deesser",
            "agc",
            "webrtc_agc",
            "compressor",
            "limiter",
        )
    )
}


def _sort_chain_canonical(chain: list[str]) -> list[str]:
    """Delegate canonical sorting to dsp.registry when JIT filter deps are available."""
    try:
        from dsp.registry import sort_chain_canonical

        return sort_chain_canonical(chain)
    except ImportError:
        return sorted(chain, key=lambda fid: _CANONICAL_FALLBACK_RANKS.get(fid.partition(":")[0], 9999))


_MIN_DBFS: float = -120.0


@dataclass(frozen=True)
class SilenceMetrics:
    """Acoustic profile extracted from a room-silence capture."""

    rms_dbfs: float
    noise_floor_p90_dbfs: float
    hum_detected: bool
    hum_frequency_hz: float | None
    hum_prominence_db: float
    low_end_rumble_ratio: float
    transient_click_density: float


@dataclass(frozen=True)
class SpeechMetrics:
    """Acoustic profile extracted from a normal-speech capture."""

    active_speech_ratio: float
    speech_rms_dbfs: float
    peak_dbfs: float
    clipping_ratio: float
    snr_db: float
    sibilance_ratio: float
    crest_factor_db: float


@dataclass(frozen=True)
class AcousticMetrics:
    """Combined acoustic measurements across all calibration phases."""

    silence: SilenceMetrics
    speech: SpeechMetrics


@dataclass(frozen=True)
class CalibrationRecommendation:
    """Single recommended configuration adjustment relative to a target bus."""

    config_rel_path: str
    label: str
    current_value: Any
    recommended_value: Any
    reason: str


@dataclass(frozen=True)
class CalibrationPlan:
    """Complete calibration output containing metrics, changes, and canonical chain."""

    metrics: AcousticMetrics
    recommendations: tuple[CalibrationRecommendation, ...]
    recommended_chain: tuple[str, ...]
    summary: str


def _to_mono_float64(samples: np.ndarray) -> np.ndarray:
    """Convert 1D or multi-channel 2D PCM samples into a clean 1D float64 array."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    arr = np.mean(arr, axis=1) if arr.ndim > 1 else arr.reshape(-1)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return arr


def _linear_to_dbfs(amplitude: float) -> float:
    """Convert linear amplitude to dBFS with a safe numeric floor."""
    if amplitude <= DB_EPSILON:
        return _MIN_DBFS
    return max(_MIN_DBFS, 20.0 * math.log10(amplitude))


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp value inclusively to [low, high]."""
    return max(low, min(high, value))


def _quantize(value: float, step: float) -> float:
    """Quantize a float value to the nearest step increment."""
    if step <= 0.0:
        return value
    return round(round(value / step) * step, 6)


def _frame_rms_db(mono: np.ndarray, frame_len: int) -> np.ndarray:
    """Compute per-frame RMS in dBFS over non-overlapping frames."""
    n_frames = mono.size // frame_len
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(mono * mono))) if mono.size > 0 else 0.0
        return np.array([_linear_to_dbfs(rms)], dtype=np.float64)
    framed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed * framed, axis=1))
    return np.maximum(_MIN_DBFS, 20.0 * np.log10(np.maximum(rms, DB_EPSILON)))


def _detect_mains_hum(
    freqs: np.ndarray,
    power: np.ndarray,
    rms_dbfs: float,
) -> tuple[bool, float | None, float]:
    """Detect 50 Hz or 60 Hz mains hum and harmonics from a Hann-windowed power spectrum."""
    if freqs.size == 0 or rms_dbfs <= -95.0:
        return False, None, 0.0

    best_freq: float | None = None
    best_prominence: float = 0.0

    for fundamental in (50.0, 60.0):
        harmonic_scores: list[float] = []
        for mult in (1, 2, 3):
            target = fundamental * mult
            peak_mask = (freqs >= target - 2.5) & (freqs <= target + 2.5)
            side_mask = ((freqs >= target - 15.0) & (freqs < target - 5.0)) | (
                (freqs > target + 5.0) & (freqs <= target + 15.0)
            )
            if not np.any(peak_mask) or not np.any(side_mask):
                continue
            peak_power = float(np.max(power[peak_mask]))
            side_median = float(np.median(power[side_mask]))
            ratio = peak_power / max(side_median, DB_EPSILON * DB_EPSILON)
            prominence_db = 10.0 * math.log10(max(ratio, DB_EPSILON))
            harmonic_scores.append(prominence_db)

        if not harmonic_scores:
            continue

        # Weight fundamental strongly; harmonics confirm tonal hum vs broad rumble.
        fundamental_prom = harmonic_scores[0]
        combined_prom = fundamental_prom
        if len(harmonic_scores) > 1:
            combined_prom = max(fundamental_prom, 0.65 * fundamental_prom + 0.35 * max(harmonic_scores[1:]))

        if fundamental_prom >= 12.0 and combined_prom > best_prominence:
            best_prominence = combined_prom
            best_freq = fundamental

    return best_freq is not None, best_freq, round(best_prominence, 2)


def analyze_silence(samples: np.ndarray, sample_rate: int = CANONICAL_SAMPLE_RATE) -> SilenceMetrics:
    """Analyze a room-silence capture for noise floor, mains hum, rumble, and clicks."""
    mono = _to_mono_float64(samples)
    if mono.size == 0 or sample_rate <= 0:
        return SilenceMetrics(
            rms_dbfs=_MIN_DBFS,
            noise_floor_p90_dbfs=_MIN_DBFS,
            hum_detected=False,
            hum_frequency_hz=None,
            hum_prominence_db=0.0,
            low_end_rumble_ratio=0.0,
            transient_click_density=0.0,
        )

    # Remove DC offset before spectral & RMS analysis
    centered = mono - float(np.mean(mono))
    rms = float(np.sqrt(np.mean(centered * centered)))
    rms_dbfs = _linear_to_dbfs(rms)

    frame_len = max(1, int(round(sample_rate * 0.02)))
    frame_db = _frame_rms_db(centered, frame_len)
    noise_floor_p90_dbfs = float(np.percentile(frame_db, 90))

    # Hann-windowed FFT for mains hum & low-end rumble (< 100 Hz)
    window = np.hanning(centered.size)
    spectrum = np.fft.rfft(centered * window)
    power = (spectrum.real * spectrum.real) + (spectrum.imag * spectrum.imag)
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / float(sample_rate))

    non_dc_mask = freqs > 0.0
    total_power = float(np.sum(power[non_dc_mask]))
    rumble_mask = (freqs > 0.0) & (freqs < 100.0)
    rumble_power = float(np.sum(power[rumble_mask]))
    low_end_rumble_ratio = float(_clamp(rumble_power / total_power, 0.0, 1.0)) if total_power > DB_EPSILON * DB_EPSILON else 0.0

    hum_detected, hum_freq, hum_prominence_db = _detect_mains_hum(freqs, power, rms_dbfs)

    # Transient click density: count sharp 5 ms peaks standing > 15.5 dB above median peak
    click_frame_len = max(1, int(round(sample_rate * 0.005)))
    n_click_frames = centered.size // click_frame_len
    click_density = 0.0
    if n_click_frames >= 4:
        peaks = np.max(np.abs(centered[: n_click_frames * click_frame_len].reshape(n_click_frames, click_frame_len)), axis=1)
        median_peak = float(np.median(peaks))
        threshold = max(median_peak * 6.0, 0.01)
        click_count = 0
        min_gap_frames = 4  # 20 ms refractory period
        last_click_idx = -min_gap_frames
        for idx in range(n_click_frames):
            if peaks[idx] >= threshold and (idx - last_click_idx) >= min_gap_frames:
                click_count += 1
                last_click_idx = idx
        duration_s = centered.size / float(sample_rate)
        click_density = click_count / max(duration_s, DB_EPSILON)

    return SilenceMetrics(
        rms_dbfs=round(rms_dbfs, 2),
        noise_floor_p90_dbfs=round(noise_floor_p90_dbfs, 2),
        hum_detected=hum_detected,
        hum_frequency_hz=hum_freq,
        hum_prominence_db=hum_prominence_db,
        low_end_rumble_ratio=round(low_end_rumble_ratio, 4),
        transient_click_density=round(click_density, 2),
    )


def analyze_speech(
    samples: np.ndarray,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    silence: SilenceMetrics | None = None,
) -> SpeechMetrics:
    """Analyze a normal-speech capture for active level, peak, clipping, SNR, sibilance, and crest factor."""
    mono = _to_mono_float64(samples)
    if mono.size == 0 or sample_rate <= 0:
        return SpeechMetrics(
            active_speech_ratio=0.0,
            speech_rms_dbfs=_MIN_DBFS,
            peak_dbfs=_MIN_DBFS,
            clipping_ratio=0.0,
            snr_db=0.0,
            sibilance_ratio=0.0,
            crest_factor_db=0.0,
        )

    peak_abs = float(np.max(np.abs(mono)))
    peak_dbfs = _linear_to_dbfs(peak_abs)
    clipping_ratio = float(np.mean(np.abs(mono) >= 0.99))

    centered = mono - float(np.mean(mono))
    frame_len = max(1, int(round(sample_rate * 0.02)))
    n_frames = centered.size // frame_len

    if n_frames > 0:
        framed = centered[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
        frame_db = np.maximum(_MIN_DBFS, 20.0 * np.log10(np.maximum(frame_rms, DB_EPSILON)))
        noise_ref = silence.noise_floor_p90_dbfs if silence is not None else float(np.percentile(frame_db, 20))
        p95_db = float(np.percentile(frame_db, 95))
        activity_threshold = max(noise_ref + 6.0, p95_db - 20.0, -60.0)
        active_mask = frame_db >= activity_threshold

        if np.any(active_mask):
            active_samples = framed[active_mask].reshape(-1)
            active_speech_ratio = float(np.mean(active_mask))
        elif peak_dbfs > -80.0:
            cutoff = float(np.percentile(frame_db, 80))
            fallback_mask = frame_db >= cutoff
            active_samples = framed[fallback_mask].reshape(-1)
            active_speech_ratio = float(np.mean(fallback_mask))
        else:
            active_samples = centered
            active_speech_ratio = 0.0
    else:
        noise_ref = silence.noise_floor_p90_dbfs if silence is not None else _MIN_DBFS
        active_samples = centered
        active_speech_ratio = 1.0 if peak_dbfs > -60.0 else 0.0

    speech_rms = float(np.sqrt(np.mean(active_samples * active_samples))) if active_samples.size > 0 else 0.0
    speech_rms_dbfs = _linear_to_dbfs(speech_rms)

    snr_ref = silence.rms_dbfs if silence is not None else noise_ref
    snr_db = max(0.0, speech_rms_dbfs - snr_ref)
    crest_factor_db = max(0.0, peak_dbfs - speech_rms_dbfs)

    # Sibilance ratio: 5-8 kHz energy divided by 300-3500 Hz speech body energy
    sibilance_ratio = 0.0
    if active_samples.size >= 64:
        window = np.hanning(active_samples.size)
        spec = np.fft.rfft(active_samples * window)
        power = (spec.real * spec.real) + (spec.imag * spec.imag)
        freqs = np.fft.rfftfreq(active_samples.size, d=1.0 / float(sample_rate))
        sib_mask = (freqs >= 5000.0) & (freqs <= 8000.0)
        body_mask = (freqs >= 300.0) & (freqs <= 3500.0)
        sib_energy = float(np.sum(power[sib_mask]))
        body_energy = float(np.sum(power[body_mask]))
        if body_energy > DB_EPSILON * DB_EPSILON:
            sibilance_ratio = sib_energy / body_energy

    return SpeechMetrics(
        active_speech_ratio=round(active_speech_ratio, 4),
        speech_rms_dbfs=round(speech_rms_dbfs, 2),
        peak_dbfs=round(peak_dbfs, 2),
        clipping_ratio=round(clipping_ratio, 6),
        snr_db=round(snr_db, 2),
        sibilance_ratio=round(sibilance_ratio, 4),
        crest_factor_db=round(crest_factor_db, 2),
    )


def _nested_get(cfg: dict[str, Any], rel_path: str, default: Any = None) -> Any:
    """Safely traverse a dotted relative path inside a bus configuration dict."""
    curr: Any = cfg
    for part in rel_path.split("."):
        if isinstance(curr, dict) and part in curr:
            curr = curr[part]
        else:
            return default
    return curr


def build_calibration_plan(
    metrics: AcousticMetrics,
    current_bus_cfg: dict[str, Any],
    engine_bounds: dict[str, Any],
) -> CalibrationPlan:
    """Build clamped, schema-valid DSP & gain recommendations from acoustic metrics."""
    silence = metrics.silence
    speech = metrics.speech

    recommendations: list[CalibrationRecommendation] = []
    enabled_static: set[str] = set()
    disabled_static: set[str] = set()

    def _add_rec(rel_path: str, label: str, recommended: Any, reason: str) -> None:
        current = _nested_get(current_bus_cfg, rel_path)
        if current != recommended:
            recommendations.append(
                CalibrationRecommendation(
                    config_rel_path=rel_path,
                    label=label,
                    current_value=current,
                    recommended_value=recommended,
                    reason=reason,
                )
            )

    # 1. Pre-gain raw input gain (captured at unity 1.0 before raw_input_gain)
    gain_min = float(engine_bounds.get("raw_input_gain_min", 0.0))
    gain_max = float(engine_bounds.get("raw_input_gain_max", 2.0))
    gain_step = float(engine_bounds.get("raw_input_gain_step", 0.01))
    current_gain = float(_nested_get(current_bus_cfg, "engine.raw_input_gain", 1.0))

    target_speech_rms_db = -18.0
    max_target_peak_db = -3.0
    desired_gain = current_gain
    gain_reason = ""

    if speech.clipping_ratio >= 0.001 or speech.peak_dbfs >= -1.0:
        peak_over_db = max(speech.peak_dbfs - max_target_peak_db, 3.0)
        desired_gain = 1.0 * (10.0 ** (-peak_over_db / 20.0))
        gain_reason = f"Clipping/hot peaks detected ({speech.peak_dbfs:.1f} dBFS); reducing raw input gain for headroom."
    elif speech.speech_rms_dbfs > _MIN_DBFS + 1.0:
        delta_db = target_speech_rms_db - speech.speech_rms_dbfs
        headroom_db = max_target_peak_db - speech.peak_dbfs
        applied_delta_db = min(delta_db, headroom_db)
        if abs(applied_delta_db) >= 1.5:
            desired_gain = 1.0 * (10.0 ** (applied_delta_db / 20.0))
            direction = "Boosting" if applied_delta_db > 0 else "Trimming"
            gain_reason = (
                f"{direction} raw input gain to bring speech RMS ({speech.speech_rms_dbfs:.1f} dBFS) "
                f"closer to {target_speech_rms_db:.0f} dBFS."
            )
        else:
            desired_gain = 1.0
            gain_reason = (
                f"Pre-gain speech RMS ({speech.speech_rms_dbfs:.1f} dBFS) is already on target; "
                "setting raw input gain to unity."
            )

    clamped_gain = _quantize(_clamp(desired_gain, gain_min, gain_max), gain_step)
    if gain_reason and abs(clamped_gain - current_gain) >= gain_step:
        _add_rec("engine.raw_input_gain", "Raw Input Gain", clamped_gain, gain_reason)

    # Propagate post-gain offset to all downstream DSP level thresholds
    effective_gain = max(clamped_gain, 1e-4)
    gain_offset_db = 20.0 * math.log10(effective_gain)
    post_noise_p90_db = silence.noise_floor_p90_dbfs + gain_offset_db
    post_speech_rms_db = speech.speech_rms_dbfs + gain_offset_db
    post_peak_db = speech.peak_dbfs + gain_offset_db

    # 2. High-Pass Filter (hum or low-end rumble; gain-invariant)
    if silence.hum_detected or silence.low_end_rumble_ratio >= 0.15:
        enabled_static.add("highpass")
        cutoff_hz = 100.0 if (silence.hum_detected or silence.low_end_rumble_ratio >= 0.30) else 80.0
        cutoff_hz = _clamp(cutoff_hz, 20.0, 300.0)
        reason = (
            f"Mains hum detected near {silence.hum_frequency_hz:.0f} Hz ({silence.hum_prominence_db:.1f} dB prominence)."
            if silence.hum_detected and silence.hum_frequency_hz is not None
            else f"Low-end rumble accounts for {silence.low_end_rumble_ratio * 100.0:.0f}% of room noise energy."
        )
        _add_rec("dsp.highpass.enabled", "High-Pass Filter", True, reason)
        _add_rec("dsp.highpass.cutoff_hz", "High-Pass Cutoff (Hz)", cutoff_hz, "Remove sub-vocal hum and desk rumble.")
    else:
        disabled_static.add("highpass")
        if bool(_nested_get(current_bus_cfg, "dsp.highpass.enabled", False)):
            _add_rec("dsp.highpass.enabled", "High-Pass Filter", False, "No mains hum or significant low-end rumble detected.")

    # 3. Transient Removal (keyboard/mouse clicks; gain-invariant)
    if silence.transient_click_density >= 0.5:
        enabled_static.add("transient_removal")
        thresh_ratio = _clamp(2.5 if silence.transient_click_density >= 2.0 else 3.0, 1.5, 10.0)
        _add_rec(
            "dsp.transient_removal.enabled",
            "Transient Removal",
            True,
            f"Detected {silence.transient_click_density:.1f} impulsive clicks/s during room silence.",
        )
        _add_rec("dsp.transient_removal.threshold_ratio", "Transient Threshold Ratio", thresh_ratio, "Tune click sensitivity to background impulse rate.")
    else:
        disabled_static.add("transient_removal")
        if bool(_nested_get(current_bus_cfg, "dsp.transient_removal.enabled", False)):
            _add_rec("dsp.transient_removal.enabled", "Transient Removal", False, "No significant impulsive background clicks detected.")

    # 4. Smart Noise Gate (post-gain levels)
    if post_noise_p90_db > -55.0 and speech.snr_db >= 8.0:
        enabled_static.add("noise_gate")
        gate_thresh = round(_clamp(min(post_noise_p90_db + 6.0, post_speech_rms_db - 6.0), -70.0, -20.0), 1)
        _add_rec(
            "dsp.noise_gate.enabled",
            "Smart Noise Gate",
            True,
            f"Post-gain room noise floor sits at {post_noise_p90_db:.1f} dBFS (90th pct).",
        )
        _add_rec("dsp.noise_gate.threshold_db", "Noise Gate Threshold (dB)", gate_thresh, "Gate floor noise cleanly below active speech level.")
    else:
        disabled_static.add("noise_gate")
        if bool(_nested_get(current_bus_cfg, "dsp.noise_gate.enabled", False)):
            _add_rec("dsp.noise_gate.enabled", "Smart Noise Gate", False, "Low post-gain noise floor or insufficient SNR for gating.")

    # 5. Neural Noise Suppression: DeepFilterNet vs RNNoise (post-gain noise floor)
    heavy_noise = post_noise_p90_db > -38.0 or (speech.snr_db < 15.0 and post_noise_p90_db > -55.0)
    moderate_noise = (post_noise_p90_db > -50.0 or speech.snr_db < 22.0 or silence.hum_detected) and not heavy_noise

    if heavy_noise:
        enabled_static.add("deepfilter")
        disabled_static.add("rnnoise")
        atten_lim = _clamp(60.0 if speech.snr_db < 10.0 else 35.0, 6.0, 100.0)
        _add_rec(
            "dsp.deepfilter.enabled",
            "DeepFilterNet",
            True,
            f"Substantial background noise ({post_noise_p90_db:.1f} dBFS post-gain, SNR {speech.snr_db:.1f} dB) benefits from deep spectral suppression.",
        )
        _add_rec("dsp.deepfilter.atten_lim_db", "DeepFilter Attenuation Limit (dB)", atten_lim, "Match suppression depth to measured SNR.")
        if bool(_nested_get(current_bus_cfg, "dsp.rnnoise.enabled", False)):
            _add_rec("dsp.rnnoise.enabled", "RNNoise", False, "Avoid stacking RNNoise when DeepFilterNet is active.")
    elif moderate_noise:
        enabled_static.add("rnnoise")
        disabled_static.add("deepfilter")
        _add_rec(
            "dsp.rnnoise.enabled",
            "RNNoise",
            True,
            f"Moderate background noise ({post_noise_p90_db:.1f} dBFS post-gain, SNR {speech.snr_db:.1f} dB); lightweight RNNoise is sufficient.",
        )
        if bool(_nested_get(current_bus_cfg, "dsp.deepfilter.enabled", False)):
            _add_rec("dsp.deepfilter.enabled", "DeepFilterNet", False, "Use lightweight RNNoise instead of DeepFilterNet for moderate noise.")
    else:
        disabled_static.update({"deepfilter", "rnnoise"})
        if bool(_nested_get(current_bus_cfg, "dsp.deepfilter.enabled", False)):
            _add_rec("dsp.deepfilter.enabled", "DeepFilterNet", False, "Quiet room detected; disable unnecessary noise suppression.")
        if bool(_nested_get(current_bus_cfg, "dsp.rnnoise.enabled", False)):
            _add_rec("dsp.rnnoise.enabled", "RNNoise", False, "Quiet room detected; disable unnecessary noise suppression.")

    # 6. De-Esser (sibilance 5-8 kHz vs 300-3500 Hz; gain-invariant)
    if speech.sibilance_ratio >= 0.25:
        enabled_static.add("deesser")
        deess_thresh = _clamp(-18.0 if speech.sibilance_ratio >= 0.40 else -15.0, -35.0, -5.0)
        _add_rec(
            "dsp.deesser.enabled",
            "De-Esser",
            True,
            f"Elevated 5-8 kHz sibilance ratio ({speech.sibilance_ratio:.2f}) detected during speech.",
        )
        _add_rec("dsp.deesser.threshold_db", "De-Esser Threshold (dB)", deess_thresh, "Tame harsh sibilant consonants without dulling vocal clarity.")
    else:
        disabled_static.add("deesser")
        if bool(_nested_get(current_bus_cfg, "dsp.deesser.enabled", False)):
            _add_rec("dsp.deesser.enabled", "De-Esser", False, "Speech sibilance is within normal bounds.")

    # 7. Compressor (dynamic range / crest factor; post-gain threshold)
    if speech.crest_factor_db >= 14.0:
        enabled_static.add("compressor")
        comp_thresh = round(_clamp(post_speech_rms_db - 2.0, -35.0, -6.0), 1)
        comp_ratio = _clamp(4.0 if speech.crest_factor_db >= 20.0 else 3.0, 1.5, 8.0)
        _add_rec(
            "dsp.compressor.enabled",
            "Compressor",
            True,
            f"High vocal crest factor ({speech.crest_factor_db:.1f} dB) indicates wide peak-to-average swings.",
        )
        _add_rec("dsp.compressor.threshold_db", "Compressor Threshold (dB)", comp_thresh, "Engage compression smoothly around average vocal level.")
        _add_rec("dsp.compressor.ratio", "Compressor Ratio", comp_ratio, "Even out dynamic vocal peaks.")
    else:
        disabled_static.add("compressor")
        if bool(_nested_get(current_bus_cfg, "dsp.compressor.enabled", False)):
            _add_rec("dsp.compressor.enabled", "Compressor", False, "Vocal dynamic range is already well controlled.")

    # 8. Automatic Gain Control (AGC; post-gain speech RMS)
    if (post_speech_rms_db < -26.0 and speech.speech_rms_dbfs > _MIN_DBFS + 1.0) or speech.crest_factor_db >= 18.0:
        enabled_static.add("agc")
        agc_target = _clamp(-16.0, -24.0, -6.0)
        _add_rec(
            "dsp.agc.enabled",
            "Auto Gain Control (AGC)",
            True,
            "Stabilize low or highly variable speech loudness automatically.",
        )
        _add_rec("dsp.agc.target_db", "AGC Target Level (dB)", agc_target, "Maintain consistent broadcast speech loudness.")
    else:
        disabled_static.add("agc")
        if bool(_nested_get(current_bus_cfg, "dsp.agc.enabled", False)):
            _add_rec("dsp.agc.enabled", "Auto Gain Control (AGC)", False, "Post-gain speech loudness and dynamics do not require AGC.")

    # 9. Soft Limiter (always recommended as terminal peak safeguard; post-gain peak)
    enabled_static.add("limiter")
    limiter_thresh = _clamp(0.92 if (speech.clipping_ratio >= 0.001 or post_peak_db >= -1.0) else 0.95, 0.5, 0.99)
    _add_rec("dsp.limiter.enabled", "Peak Limiter", True, "Protect output bus against unexpected vocal peaks and digital clipping.")
    _add_rec("dsp.limiter.threshold", "Limiter Ceiling", limiter_thresh, "Set clean output headroom ceiling.")

    # 10. Build canonically sorted dsp.chain
    existing_chain = list(_nested_get(current_bus_cfg, "dsp.chain", []) or [])
    preserved_multi = [fid for fid in existing_chain if ":" in fid]
    preserved_other_static = [
        fid for fid in existing_chain if ":" not in fid and fid not in disabled_static and fid not in enabled_static
    ]
    combined_chain = list(dict.fromkeys([*preserved_other_static, *preserved_multi, *enabled_static]))
    sorted_chain = _sort_chain_canonical(combined_chain)
    _add_rec("dsp.chain", "DSP Filter Chain", sorted_chain, "Order active filters canonically per Audix signal flow.")

    # Human-readable summary
    parts: list[str] = [
        f"Noise floor {silence.noise_floor_p90_dbfs:.1f} dBFS",
        f"Speech RMS {speech.speech_rms_dbfs:.1f} dBFS (SNR {speech.snr_db:.1f} dB)",
    ]
    if silence.hum_detected and silence.hum_frequency_hz is not None:
        parts.append(f"{silence.hum_frequency_hz:.0f} Hz hum detected")
    if speech.clipping_ratio >= 0.001:
        parts.append(f"clipping ({speech.clipping_ratio * 100.0:.2f}%)")

    summary = f"{'; '.join(parts)}. {len(recommendations)} adjustment(s) recommended."
    return CalibrationPlan(
        metrics=metrics,
        recommendations=tuple(recommendations),
        recommended_chain=tuple(sorted_chain),
        summary=summary,
    )
