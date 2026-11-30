"""Real-time Voice Isolation DSP backend: Streaming Target Speaker Extraction (TSE)."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from utils.constants import CANONICAL_FRAME_SAMPLES, CANONICAL_SAMPLE_RATE
from utils.logger import get_logger

_logger = get_logger("dsp.voice_isolation.backends")

_DECIM_RATIO = 3
_TARGET_16K_RATE = 16_000


def _design_anti_alias_taps(num_taps: int = 21, cutoff_norm: float = 0.15) -> np.ndarray:
    """Design a causal Blackman-windowed sinc low-pass FIR filter for 3:1 rate conversion."""
    n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    h = np.sinc(2.0 * cutoff_norm * n) * np.blackman(num_taps)
    s = float(np.sum(h))
    if s > 0.0:
        h /= s
    return h.astype(np.float32)


class _Decimator3x:
    """Zero-allocation 48 kHz -> 16 kHz anti-aliased 3:1 FIR decimator."""

    def __init__(self, frame_samples: int = CANONICAL_FRAME_SAMPLES) -> None:
        if frame_samples % _DECIM_RATIO != 0:
            raise ValueError(f"frame_samples ({frame_samples}) must be divisible by {_DECIM_RATIO}.")
        self._frame_samples = frame_samples
        self._out_samples = frame_samples // _DECIM_RATIO
        self._taps = _design_anti_alias_taps(num_taps=21, cutoff_norm=0.45 / _DECIM_RATIO)
        self._num_taps = int(self._taps.size)
        self._delay_len = self._num_taps - 1
        self._history = np.zeros(self._delay_len + frame_samples, dtype=np.float32)
        self._scratch = np.zeros(self._out_samples, dtype=np.float32)

    @property
    def group_delay_samples(self) -> int:
        return self._delay_len // 2

    def reset(self) -> None:
        self._history.fill(0.0)
        self._scratch.fill(0.0)

    def process(self, frame_48k: np.ndarray, out_16k: np.ndarray) -> None:
        """Decimate ``frame_48k`` (480) into ``out_16k`` (160) with zero heap allocations."""
        delay = self._delay_len
        self._history[:delay] = self._history[self._frame_samples :]
        np.copyto(self._history[delay:], frame_48k)

        out_16k.fill(0.0)
        for k in range(self._num_taps):
            coeff = float(self._taps[self._num_taps - 1 - k])
            np.multiply(self._history[k : k + self._frame_samples : _DECIM_RATIO], coeff, out=self._scratch)
            np.add(out_16k, self._scratch, out=out_16k)


class _Interpolator3x:
    """Zero-allocation 16 kHz -> 48 kHz anti-imaged 3:1 polyphase FIR interpolator."""

    def __init__(self, in_samples_16k: int = CANONICAL_FRAME_SAMPLES // _DECIM_RATIO) -> None:
        self._in_samples = in_samples_16k
        self._out_samples = in_samples_16k * _DECIM_RATIO
        # 21 taps -> 3 polyphase branches of 7 taps each; scale by 3 for zero-insertion gain
        full_taps = _design_anti_alias_taps(num_taps=21, cutoff_norm=0.45 / _DECIM_RATIO) * float(_DECIM_RATIO)
        self._phase_len = int(full_taps.size // _DECIM_RATIO)
        self._phases = np.ascontiguousarray(
            np.stack([full_taps[p::_DECIM_RATIO][::-1] for p in range(_DECIM_RATIO)], axis=0),
            dtype=np.float32,
        )
        self._delay_len = self._phase_len - 1
        self._history = np.zeros(self._delay_len + in_samples_16k, dtype=np.float32)
        self._phase_acc = np.zeros(in_samples_16k, dtype=np.float32)
        self._scratch = np.zeros(in_samples_16k, dtype=np.float32)

    @property
    def group_delay_samples(self) -> int:
        return (self._phase_len * _DECIM_RATIO - 1) // 2

    def reset(self) -> None:
        self._history.fill(0.0)
        self._phase_acc.fill(0.0)
        self._scratch.fill(0.0)

    def process(self, frame_16k: np.ndarray, out_48k: np.ndarray) -> None:
        """Interpolate ``frame_16k`` (160) into ``out_48k`` (480) with zero heap allocations."""
        delay = self._delay_len
        self._history[:delay] = self._history[self._in_samples :]
        np.copyto(self._history[delay:], frame_16k)

        for phase in range(_DECIM_RATIO):
            self._phase_acc.fill(0.0)
            coeffs = self._phases[phase]
            for j in range(self._phase_len):
                np.multiply(self._history[j : j + self._in_samples], float(coeffs[j]), out=self._scratch)
                np.add(self._phase_acc, self._scratch, out=self._phase_acc)
            out_48k[phase::_DECIM_RATIO] = self._phase_acc


def _import_onnxruntime() -> Any:
    """Lazy import onnxruntime so missing package never breaks app startup."""
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for Voiceprint ONNX inference. "
            "Install onnxruntime to enable Voiceprint."
        ) from exc
    return ort


def _create_onnx_session(
    model_path: Path,
    *,
    intra_op_threads: int = 1,
    prefer_dml: bool = False,
) -> Any:
    if not model_path.is_file():
        raise FileNotFoundError(f"Voiceprint ONNX model not found: {model_path}")
    ort = _import_onnxruntime()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, int(intra_op_threads))
    opts.inter_op_num_threads = 1

    providers: list[str] = []
    if prefer_dml:
        try:
            available = ort.get_available_providers()
        except Exception as exc:
            _logger.debug("Unable to query ONNX Runtime execution providers: %s", exc)
            available = []
        if "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)


def _resolve_enroll_model_path(chunk_model_path: Path) -> Path:
    """Locate the paired ``enroll*.onnx`` encoder for a stateful TSE chunk model."""
    enroll_dir = chunk_model_path.parent / "enroll"
    prefer_fp16 = "fp16" in chunk_model_path.stem.lower()
    candidates = ("enroll_fp16.onnx", "enroll.onnx") if prefer_fp16 else ("enroll.onnx", "enroll_fp16.onnx")
    for name in candidates:
        cand = enroll_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Voiceprint enrollment ONNX model not found in {enroll_dir}")


def _pad_or_trim_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Return contiguous float32 1D array of exact length ``target_len``."""
    src = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if src.size == target_len:
        return src
    out = np.zeros(target_len, dtype=np.float32)
    n = min(src.size, target_len)
    if n > 0:
        out[:n] = src[:n]
    return out


class TSEIsolationBackend:
    """Streaming Target Speaker Extraction via ONNX (16 kHz).

    Supports both:
    - Stateful 6-input streaming TSE models (``enroll.onnx`` + ``chunk_*.onnx``
      with 512-sample STFT window / 128-sample hop and LSTM ``h``/``c`` state),
      executed asynchronously on a dedicated ``voiceprint-tse-infer`` worker
      thread via lock-free SPSC rings so Tier-2 never blocks.
    - Simple 1/2-input chunk models or injected ``model_runner`` callables.

    Implements non-canonical window accumulation per ``ARCHITECTURE.md §7.3.4``:
    consumes 480 samples (48 kHz) and emits 480 samples (48 kHz) per call.
    """

    _STFT_WIN = 512
    _STFT_HOP = 128
    _STFT_OVERLAP = _STFT_WIN - _STFT_HOP
    _OLA_SCALE = 0.5  # Hann COLA factor for 512-win / 128-hop (4x overlap)
    _STATEFUL_PRIMING_16K = 1024  # 64 ms at 16 kHz to absorb worker jitter
    _SPSC_RING_CAP = 8192  # Power-of-two capacity (>0.5 s at 16 kHz)
    _MAX_WORKER_HOPS = 4

    def __init__(
        self,
        reference_16k: np.ndarray,
        *,
        model_path: Path | None = None,
        enroll_model_path: Path | None = None,
        model_runner: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        sample_rate: int = CANONICAL_SAMPLE_RATE,
        frame_samples: int = CANONICAL_FRAME_SAMPLES,
        chunk_samples_16k: int = 320,
    ) -> None:
        ref = np.ascontiguousarray(reference_16k, dtype=np.float32).reshape(-1)
        if ref.size == 0:
            raise ValueError("reference_16k audio must be non-empty.")
        self._reference_16k = ref
        self._sample_rate = int(sample_rate)
        self._frame_samples = int(frame_samples)
        self._frame_16k = self._frame_samples // _DECIM_RATIO
        if chunk_samples_16k < self._frame_16k or chunk_samples_16k % self._frame_16k != 0:
            raise ValueError(
                f"chunk_samples_16k ({chunk_samples_16k}) must be a positive multiple of {self._frame_16k}."
            )
        self._chunk_samples_16k = int(chunk_samples_16k)

        self._session: Any = None
        self._stateful_stft: bool = False
        self._enroll_n: np.ndarray | None = None
        self._k: np.ndarray | None = None
        self._v: np.ndarray | None = None
        self._h: np.ndarray | None = None
        self._c: np.ndarray | None = None
        self._h_init_shape: tuple[int, ...] = (6, 32, 256)
        self._c_init_shape: tuple[int, ...] = (6, 32, 256)
        self._worker_thread: threading.Thread | None = None
        self._stopped: bool = False
        self._reset_epoch: int = 0

        if model_runner is not None:
            self._runner: Callable[[np.ndarray, np.ndarray], np.ndarray] = model_runner
        else:
            if model_path is None:
                raise ValueError("Either model_path or model_runner must be provided.")
            tse_threads = min(4, max(2, (os.cpu_count() or 2) // 2))
            prefer_dml = "fp16" in model_path.stem.lower()
            self._session = _create_onnx_session(
                model_path,
                intra_op_threads=tse_threads,
                prefer_dml=prefer_dml,
            )
            inputs = self._session.get_inputs()
            input_names = [inp.name for inp in inputs]

            if len(inputs) >= 6 and "enroll_n" in input_names and "h" in input_names:
                self._stateful_stft = True
                self._init_stateful_tse(model_path, enroll_model_path, inputs, intra_op_threads=tse_threads)
            else:
                mix_name = inputs[0].name
                ref_name = inputs[1].name if len(inputs) > 1 else None
                session_ref = self._session
                ref_batched = self._reference_16k[np.newaxis, :]

                def _ort_run(chunk_16k: np.ndarray, _ref: np.ndarray) -> np.ndarray:
                    feed: dict[str, Any] = {mix_name: chunk_16k[np.newaxis, :]}
                    if ref_name is not None:
                        feed[ref_name] = ref_batched
                    outputs = session_ref.run(None, feed)
                    return np.asarray(outputs[0], dtype=np.float32).reshape(-1)

                self._runner = _ort_run

        self._decimator = _Decimator3x(frame_samples=self._frame_samples)
        self._interpolator = _Interpolator3x(in_samples_16k=self._frame_16k)

        # Pre-allocated buffers (zero steady-state allocations on Tier-2)
        self._dec_buf = np.zeros(self._frame_16k, dtype=np.float32)
        self._out_16k = np.zeros(self._frame_16k, dtype=np.float32)
        self._similarity: float = 1.0

        # Non-stateful chunk accumulator
        self._in_acc = np.zeros(max(self._chunk_samples_16k, self._frame_16k * 4), dtype=np.float32)
        self._in_fill: int = 0

        # Lock-free SPSC rings (power-of-two capacity)
        self._in_cap = self._SPSC_RING_CAP
        self._in_mask = self._in_cap - 1
        self._in_ring = np.zeros(self._in_cap, dtype=np.float32)
        self._in_write_pos: int = 0

        self._priming_16k = self._STATEFUL_PRIMING_16K if self._stateful_stft else self._chunk_samples_16k
        self._out_cap = self._SPSC_RING_CAP if self._stateful_stft else max(2048, self._priming_16k * 4)
        self._out_mask = self._out_cap - 1
        self._out_ring = np.zeros(self._out_cap, dtype=np.float32)
        self._out_read_pos: int = 0
        self._out_write_pos: int = self._priming_16k

        if self._stateful_stft:
            self._worker_thread = threading.Thread(
                target=self._tse_worker_loop,
                name="voiceprint-tse-infer",
                daemon=True,
            )
            self._worker_thread.start()

    def _init_stateful_tse(
        self,
        chunk_model_path: Path,
        enroll_model_path: Path | None,
        inputs: list[Any],
        *,
        intra_op_threads: int = 2,
    ) -> None:
        """Run paired ``enroll.onnx`` once off-thread and initialize LSTM state."""
        resolved_enroll = enroll_model_path if enroll_model_path is not None else _resolve_enroll_model_path(chunk_model_path)
        enroll_sess = _create_onnx_session(
            resolved_enroll,
            intra_op_threads=intra_op_threads,
            prefer_dml="fp16" in resolved_enroll.stem.lower(),
        )
        try:
            e_in = enroll_sess.get_inputs()[0]
            e_len = int(e_in.shape[-1]) if len(e_in.shape) >= 2 and isinstance(e_in.shape[-1], int) else 48_000
            ref_padded = _pad_or_trim_1d(self._reference_16k, e_len)
            enroll_n, k, v = enroll_sess.run(None, {e_in.name: ref_padded[np.newaxis, :]})
            self._enroll_n = np.ascontiguousarray(enroll_n, dtype=np.float32)
            self._k = np.ascontiguousarray(k, dtype=np.float32)
            self._v = np.ascontiguousarray(v, dtype=np.float32)
        finally:
            del enroll_sess

        by_name = {inp.name: inp for inp in inputs}
        self._h_init_shape = tuple(int(d) for d in by_name["h"].shape)
        self._c_init_shape = tuple(int(d) for d in by_name["c"].shape)
        self._h = np.zeros(self._h_init_shape, dtype=np.float32)
        self._c = np.zeros(self._c_init_shape, dtype=np.float32)

    @property
    def latency_samples(self) -> int:
        return (
            self._priming_16k * _DECIM_RATIO
            + self._decimator.group_delay_samples
            + self._interpolator.group_delay_samples
        )

    @property
    def similarity_score(self) -> float:
        return self._similarity

    def _tse_worker_loop(self) -> None:
        """Dedicated background worker consuming 128-sample hops and OLA-synthesizing to ``_out_ring``."""
        in_read_pos = 0
        out_write_pos = self._out_write_pos
        seen_epoch = self._reset_epoch

        in_cap = self._in_cap
        in_mask = self._in_mask
        out_cap = self._out_cap
        out_mask = self._out_mask
        hop = self._STFT_HOP
        overlap = self._STFT_OVERLAP

        stft_hist = np.zeros(overlap, dtype=np.float32)
        wav_scratch = np.zeros(self._STFT_WIN + hop * self._MAX_WORKER_HOPS, dtype=np.float32)
        ola_buf = np.zeros(self._STFT_WIN, dtype=np.float32)

        while not self._stopped:
            cur_epoch = self._reset_epoch
            if cur_epoch != seen_epoch:
                seen_epoch = cur_epoch
                stft_hist.fill(0.0)
                ola_buf.fill(0.0)
                if self._h is not None:
                    self._h.fill(0.0)
                if self._c is not None:
                    self._c.fill(0.0)
                in_read_pos = self._in_write_pos
                out_write_pos = self._out_write_pos
                continue

            in_wpos = self._in_write_pos
            avail_in = in_wpos - in_read_pos
            if avail_in < hop:
                time.sleep(0.002)
                continue

            # Guard against input ring overflow if worker stalled
            if avail_in > in_cap - hop:
                in_read_pos = in_wpos - hop
                avail_in = hop
                stft_hist.fill(0.0)

            num_hops = min(self._MAX_WORKER_HOPS, avail_in // hop)
            new_samples = num_hops * hop

            # Guard against overwriting unread output samples
            if out_write_pos - self._out_read_pos + new_samples > out_cap:
                time.sleep(0.002)
                continue

            # Build STFT input window: [stft_hist (384) | new_samples (num_hops * 128)]
            total_wav = overlap + new_samples
            np.copyto(wav_scratch[:overlap], stft_hist)
            r_idx = in_read_pos & in_mask
            if r_idx + new_samples <= in_cap:
                np.copyto(wav_scratch[overlap:total_wav], self._in_ring[r_idx : r_idx + new_samples])
            else:
                first = in_cap - r_idx
                np.copyto(wav_scratch[overlap : overlap + first], self._in_ring[r_idx:])
                np.copyto(wav_scratch[overlap + first : total_wav], self._in_ring[: new_samples - first])
            in_read_pos += new_samples
            np.copyto(stft_hist, wav_scratch[total_wav - overlap : total_wav])

            session = self._session
            if session is None:
                break

            try:
                frames, h_out, c_out = session.run(
                    None,
                    {
                        "wav": wav_scratch[:total_wav][np.newaxis, :],
                        "enroll_n": self._enroll_n,
                        "k": self._k,
                        "v": self._v,
                        "h": self._h,
                        "c": self._c,
                    },
                )
            except Exception as exc:
                _logger.debug("Voiceprint TSE inference error: %s", exc)
                time.sleep(0.005)
                continue

            if self._reset_epoch != seen_epoch:
                continue

            self._h = h_out
            self._c = c_out

            frames_arr = np.asarray(frames[0], dtype=np.float32) * self._OLA_SCALE
            for idx in range(frames_arr.shape[0]):
                ola_buf += frames_arr[idx]
                w_idx = out_write_pos & out_mask
                if w_idx + hop <= out_cap:
                    np.copyto(self._out_ring[w_idx : w_idx + hop], ola_buf[:hop])
                else:
                    first = out_cap - w_idx
                    np.copyto(self._out_ring[w_idx:], ola_buf[:first])
                    np.copyto(self._out_ring[: hop - first], ola_buf[first:hop])
                out_write_pos += hop
                self._out_write_pos = out_write_pos

                ola_buf[:overlap] = ola_buf[hop:]
                ola_buf[overlap:] = 0.0

    def process_frame(self, frame: np.ndarray, out: np.ndarray) -> None:
        """Consume 480 samples (48 kHz) and emit 480 samples (48 kHz) with zero Tier-2 allocations."""
        # 1. Decimate 480 -> 160
        self._decimator.process(frame, self._dec_buf)
        n16 = self._frame_16k

        if self._stateful_stft:
            # 2a. Push 160 samples into lock-free SPSC input ring
            in_cap = self._in_cap
            w = self._in_write_pos & self._in_mask
            if w + n16 <= in_cap:
                np.copyto(self._in_ring[w : w + n16], self._dec_buf)
            else:
                first = in_cap - w
                np.copyto(self._in_ring[w:], self._dec_buf[:first])
                np.copyto(self._in_ring[: n16 - first], self._dec_buf[first:])
            self._in_write_pos += n16

            # 3a. Pop 160 samples from lock-free SPSC output ring (zero-fill on underrun)
            if self._out_write_pos - self._out_read_pos >= n16:
                out_cap = self._out_cap
                r = self._out_read_pos & self._out_mask
                if r + n16 <= out_cap:
                    np.copyto(self._out_16k, self._out_ring[r : r + n16])
                else:
                    first = out_cap - r
                    np.copyto(self._out_16k[:first], self._out_ring[r:])
                    np.copyto(self._out_16k[first:], self._out_ring[: n16 - first])
                self._out_read_pos += n16
            else:
                self._out_16k.fill(0.0)
        else:
            # 2b. Synchronous non-stateful / injected model_runner path
            end_fill = self._in_fill + n16
            np.copyto(self._in_acc[self._in_fill : end_fill], self._dec_buf)
            self._in_fill = end_fill

            if self._in_fill >= self._chunk_samples_16k:
                isolated = self._runner(self._in_acc[: self._chunk_samples_16k], self._reference_16k)
                self._in_fill = 0

                n = min(self._chunk_samples_16k, isolated.size)
                w = self._out_write_pos % self._out_cap
                if w + n <= self._out_cap:
                    np.copyto(self._out_ring[w : w + n], isolated[:n])
                else:
                    first = self._out_cap - w
                    np.copyto(self._out_ring[w:], isolated[:first])
                    np.copyto(self._out_ring[: n - first], isolated[first:n])
                self._out_write_pos += self._chunk_samples_16k

            # 3b. Pop 160 samples from output FIFO ring
            r = self._out_read_pos % self._out_cap
            if r + n16 <= self._out_cap:
                np.copyto(self._out_16k, self._out_ring[r : r + n16])
                self._out_ring[r : r + n16] = 0.0
            else:
                first = self._out_cap - r
                np.copyto(self._out_16k[:first], self._out_ring[r:])
                np.copyto(self._out_16k[first:], self._out_ring[: n16 - first])
                self._out_ring[r:] = 0.0
                self._out_ring[: n16 - first] = 0.0
            self._out_read_pos += n16

        # 4. Interpolate 160 -> 480 into caller's output buffer
        self._interpolator.process(self._out_16k, out)

    def reset(self) -> None:
        """Reset decimator, interpolator, ring buffers, and signal worker to reset LSTM/OLA state."""
        self._decimator.reset()
        self._interpolator.reset()
        self._dec_buf.fill(0.0)
        self._in_acc.fill(0.0)
        self._in_fill = 0
        self._in_ring.fill(0.0)
        self._in_write_pos = 0
        self._out_ring.fill(0.0)
        self._out_read_pos = 0
        self._out_write_pos = self._priming_16k
        self._out_16k.fill(0.0)
        self._reset_epoch += 1

    def release(self) -> None:
        """Stop background TSE worker thread and release ONNX session off the audio thread."""
        self._stopped = True
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._session = None
