"""Off-real-time-thread audio file decoding for background playback."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import samplerate
from pedalboard.io import AudioFile

from utils.constants import CANONICAL_SAMPLE_RATE
from utils.logger import get_logger

_logger = get_logger(__name__)


def load_audio_file(path: Path, target_rate: int, channels: int, converter: str = "sinc_fastest") -> np.ndarray:
    """Decode `path` fully into memory and resample it to the canonical rate.

    This performs blocking disk I/O and must only be called from a dedicated
    non-real-time worker thread, never from the Tier-1 hardware callback or
    the Tier-2 processing thread (see ARCHITECTURE.md §1.1 and §2.1).

    Returns:
        multi: shape (num_samples, channels), float32, resampled to
            `target_rate` and channel-matched to `channels`.
    """
    if not path.exists():
        raise FileNotFoundError(f"Background audio file not found: {path}")

    with AudioFile(str(path)) as f:
        raw = f.read(f.frames)
        source_rate = int(f.samplerate)

    data = np.ascontiguousarray(raw.T, dtype=np.float32)

    if source_rate != target_rate:
        ratio = target_rate / float(source_rate)
        data = samplerate.resample(data, ratio, converter)
        data = np.ascontiguousarray(data, dtype=np.float32)

    if data.ndim == 1:
        data = data[:, np.newaxis]

    source_channels = data.shape[1]
    if source_channels == channels:
        multi = data
    elif source_channels == 1:
        multi = np.repeat(data, channels, axis=1)
    elif channels == 1:
        multi = data.mean(axis=1, keepdims=True)
    else:
        # Arbitrary channel-count mismatch: downmix to mono first, then
        # broadcast to the target channel count. Keeps behavior well-defined
        # without guessing at a channel mapping.
        mono_mix = data.mean(axis=1, keepdims=True)
        multi = np.repeat(mono_mix, channels, axis=1)

    multi = np.ascontiguousarray(multi, dtype=np.float32)
    return multi


def probe_audio_duration(path: Path) -> float:
    """Read metadata header to retrieve duration in seconds without decoding audio."""
    if not path.exists():
        return 0.0
    try:
        with AudioFile(str(path)) as f:
            return float(f.duration)
    except (OSError, RuntimeError, ValueError) as exc:
        _logger.warning("Failed probing audio duration for %s: %s", path, exc)
        return 0.0


class AudioStreamReader:
    """Streams and decodes audio files in chunks using a ring buffer.

    Avoids loading entire long tracks into RAM while maintaining smooth,
    low-latency playback and fast seeking.
    """

    def __init__(
        self,
        path: Path | str,
        target_rate: int = CANONICAL_SAMPLE_RATE,
        channels: int = 2,
        buffer_seconds: float = 3.0,
        chunk_size: int = 4096,
        converter: str = "sinc_fastest",
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Audio file not found: {self.path}")

        self.target_rate = int(target_rate)
        self.channels = int(channels)
        self.capacity = max(chunk_size * 2, int(self.target_rate * buffer_seconds))
        self.chunk_size = chunk_size
        self.converter = converter

        with AudioFile(str(self.path)) as f:
            self.duration_seconds = float(f.duration)
        self.num_samples = int(self.duration_seconds * self.target_rate)

        # Pre-allocated ring buffer for decoded frames
        self._multi_buf = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._read_pos = 0
        self._write_pos = 0
        self._size = 0
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)

        self._current_sample_pos = 0
        self._pending_seek: int | None = None
        self._eof = False
        self._closing = False

        self._thread = threading.Thread(
            target=self._worker_loop,
            name=f"audio-stream-{self.path.stem[:12]}",
            daemon=True,
        )
        self._thread.start()

    def _worker_loop(self) -> None:
        from pedalboard.io import AudioFile

        from utils.resampler import StreamingResampler

        try:
            sfile = AudioFile(str(self.path))
        except (OSError, RuntimeError, ValueError) as exc:
            _logger.warning("Failed opening audio stream file %s: %s", self.path, exc)
            with self._cv:
                self._eof = True
            return

        try:
            src_rate = sfile.samplerate
            if src_rate <= 0:
                _logger.warning("Invalid sample rate %s in audio file %s", src_rate, self.path)
                with self._cv:
                    self._eof = True
                return
            src_channels = sfile.num_channels
            needs_resample = src_rate != self.target_rate
            ratio = self.target_rate / float(src_rate)
            resampler = StreamingResampler(src_channels, self.converter) if needs_resample else None

            while not self._closing:
                pending_target: int | None = None
                with self._cv:
                    if self._pending_seek is not None:
                        pending_target = self._pending_seek
                        self._pending_seek = None
                        self._read_pos = 0
                        self._write_pos = 0
                        self._size = 0
                        self._current_sample_pos = pending_target
                        self._eof = False
                    elif self._eof or (self._size + self.chunk_size > self.capacity):
                        self._cv.wait(timeout=0.05)
                        continue

                if pending_target is not None:
                    src_seek = int(pending_target / ratio) if needs_resample else pending_target
                    src_seek = max(0, min(src_seek, sfile.frames))
                    try:
                        sfile.seek(src_seek)
                    except (OSError, RuntimeError, ValueError) as exc:
                        _logger.warning("Failed seeking audio stream file %s: %s", self.path, exc)
                    if resampler is not None:
                        resampler.reset()
                    continue

                try:
                    frames = sfile.read(self.chunk_size)
                    raw = np.ascontiguousarray(frames.T, dtype=np.float32)
                except (OSError, RuntimeError, ValueError) as exc:
                    _logger.warning("Failed reading audio chunk from %s: %s", self.path, exc)
                    raw = np.empty((0, src_channels), dtype=np.float32)

                if len(raw) == 0:
                    if needs_resample and resampler is not None:
                        try:
                            tail = resampler.flush(ratio)
                        except (OSError, RuntimeError, ValueError) as exc:
                            _logger.warning("Failed flushing resampler for %s: %s", self.path, exc)
                            tail = np.empty((0, src_channels), dtype=np.float32)
                        if len(tail) > 0:
                            resampled = tail
                        else:
                            with self._cv:
                                if self._pending_seek is None:
                                    self._eof = True
                            continue
                    else:
                        with self._cv:
                            if self._pending_seek is None:
                                self._eof = True
                        continue
                elif needs_resample and resampler is not None:
                    resampled = resampler.process(raw, ratio)
                else:
                    resampled = raw

                if resampled.ndim == 1:
                    resampled = resampled[:, np.newaxis]

                curr_ch = resampled.shape[1]
                if curr_ch == self.channels:
                    multi = resampled
                elif curr_ch == 1:
                    multi = np.repeat(resampled, self.channels, axis=1)
                elif self.channels == 1:
                    multi = resampled.mean(axis=1, keepdims=True)
                else:
                    mono_mix = resampled.mean(axis=1, keepdims=True)
                    multi = np.repeat(mono_mix, self.channels, axis=1)

                multi = np.ascontiguousarray(multi, dtype=np.float32)

                to_write = multi.shape[0]
                written = 0
                while written < to_write and not self._closing:
                    with self._cv:
                        if self._pending_seek is not None:
                            break
                        avail = self.capacity - self._size
                        chunk_write = min(to_write - written, avail)
                        if chunk_write <= 0:
                            self._cv.wait(timeout=0.02)
                            continue

                        p1 = min(chunk_write, self.capacity - self._write_pos)
                        p2 = chunk_write - p1

                        self._multi_buf[self._write_pos : self._write_pos + p1] = multi[written : written + p1]
                        if p2 > 0:
                            self._multi_buf[:p2] = multi[written + p1 : written + chunk_write]

                        self._write_pos = (self._write_pos + chunk_write) % self.capacity
                        self._size += chunk_write
                        written += chunk_write
                        self._cv.notify()

                if len(raw) == 0:
                    with self._cv:
                        if self._pending_seek is None:
                            self._eof = True
        finally:
            try:
                sfile.close()
            except (OSError, RuntimeError, ValueError) as exc:
                _logger.warning("Failed closing audio stream file %s: %s", self.path, exc)

    def read_into(
        self,
        out_multi: np.ndarray | None,
        n_samples: int,
    ) -> int:
        """Read up to `n_samples` from the ring buffer into output array without allocating memory."""
        try:
            with self._lock:
                to_read = min(n_samples, self._size)
                if to_read <= 0:
                    return 0

                p1 = min(to_read, self.capacity - self._read_pos)
                p2 = to_read - p1

                if out_multi is not None:
                    out_multi[:p1] = self._multi_buf[self._read_pos : self._read_pos + p1]
                    if p2 > 0:
                        out_multi[p1 : p1 + p2] = self._multi_buf[:p2]

                self._read_pos = (self._read_pos + to_read) % self.capacity
                self._size -= to_read
                self._current_sample_pos += to_read
                self._cv.notify()
                return to_read
        except (OSError, RuntimeError, ValueError) as exc:
            _logger.warning("Error reading from audio stream %s: %s", self.path, exc)
            with self._lock:
                self._eof = True
            return 0

    def seek(self, sample_pos: int) -> None:
        """Request a seek to `sample_pos` in target_rate frame units."""
        try:
            with self._cv:
                clamped = max(0, min(int(sample_pos), self.num_samples))
                self._pending_seek = clamped
                self._current_sample_pos = clamped
                self._eof = False
                self._size = 0
                self._read_pos = 0
                self._write_pos = 0
                self._cv.notify()
        except (OSError, RuntimeError, ValueError) as exc:
            _logger.warning("Error seeking in audio stream %s: %s", self.path, exc)
            with self._cv:
                self._eof = True

    @property
    def position_samples(self) -> int:
        with self._lock:
            return self._current_sample_pos

    def is_finished(self) -> bool:
        with self._lock:
            return self._eof and self._size == 0

    def close(self) -> None:
        """Stop worker thread and free resources."""
        try:
            with self._cv:
                self._closing = True
                self._cv.notify()
            self._thread.join(timeout=1.0)
        except (OSError, RuntimeError, ValueError) as exc:
            _logger.warning("Error closing audio stream reader for %s: %s", self.path, exc)
            self._closing = True
