"""WASAPI speaker loopback capture and AEC reference accumulation using native Windows Core Audio."""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
from collections.abc import Callable
from ctypes import wintypes
from typing import Any

import numpy as np

try:
    import comtypes as _comtypes
    import pycaw.pycaw as _pc
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

    comtypes: Any = _comtypes
    pc: Any = _pc
except ImportError:
    comtypes = None
    pc = None

import contextlib

from core.buffer import BoundedFrameQueue
from utils.audio_streams import stop_and_close
from utils.frame_accumulator import FrameAccumulator
from utils.logger import get_logger
from utils.resampler import StreamingResampler

_logger = get_logger(__name__)

AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_BUFFERFLAGS_SILENT = 0x00000002


if comtypes is not None:

    class IAudioCaptureClient(IUnknown):
        _iid_ = GUID("{c8adbd64-e71e-48a0-a4de-185c395cd317}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "GetBuffer",
                (["out"], ctypes.POINTER(ctypes.c_void_p), "ppData"),
                (["out"], ctypes.POINTER(wintypes.UINT), "pNumFramesRead"),
                (["out"], ctypes.POINTER(wintypes.DWORD), "pdwFlags"),
                (["out"], ctypes.POINTER(ctypes.c_uint64), "pu64DevicePosition"),
                (["out"], ctypes.POINTER(ctypes.c_uint64), "pu64QPCPosition"),
            ),
            COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], wintypes.UINT, "NumFramesRead")),
            COMMETHOD(
                [],
                HRESULT,
                "GetNextPacketSize",
                (["out"], ctypes.POINTER(wintypes.UINT), "pNumFramesInNextPacket"),
            ),
        ]
else:

    class IAudioCaptureClient:  # type: ignore[no-redef]
        pass


class WasapiLoopbackStream:
    """Non-blocking Windows Core Audio WASAPI loopback input stream conforming to sounddevice Stream interface."""

    def __init__(
        self,
        device_id: str | None = None,
        callback: Callable[..., Any] | None = None,
        samplerate: float = 48000.0,
        channels: int = 2,
        blocksize: int = 480,
    ) -> None:
        self._device_id = device_id
        self._callback = callback
        self.samplerate = float(samplerate)
        self.channels = int(channels)
        self.blocksize = int(blocksize)
        self._active = False
        self._closed = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def active(self) -> bool:
        return self._active and not self._closed

    @property
    def closed(self) -> bool:
        return self._closed

    def start(self) -> None:
        if self._closed or self._active:
            return
        self._active = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="wasapi-loopback-reader",
            daemon=True,
        )
        self._thread.start()

    def _worker_loop(self) -> None:
        if sys.platform != "win32" or comtypes is None or pc is None:
            self._active = False
            return

        try:
            from core.system_watch.platform.com import init_mta_com

            init_mta_com()
        except Exception as exc:
            _logger.debug("init_mta_com failed in loopback worker, falling back to CoInitialize: %s", exc)
            try:
                comtypes.CoInitialize()
            except OSError as co_exc:
                _logger.debug("comtypes.CoInitialize failed in loopback worker: %s", co_exc)

        audio_client = None
        capture_client = None
        try:
            device = None
            if self._device_id:
                try:
                    for d in pc.AudioUtilities.GetAllDevices():
                        if getattr(d, "id", None) == self._device_id:
                            device = getattr(d, "_dev", d)
                            break
                except Exception as exc:
                    _logger.debug("Failed looking up device by id %s: %s", self._device_id, exc)

            if device is None:
                spk = pc.AudioUtilities.GetSpeakers()
                device = getattr(spk, "_dev", spk)

            client_p = device.Activate(pc.IAudioClient._iid_, comtypes.CLSCTX_ALL, None)
            audio_client = client_p.QueryInterface(pc.IAudioClient)
            wfx_ptr = audio_client.GetMixFormat()
            try:
                wfx = wfx_ptr.contents
                self.samplerate = float(wfx.nSamplesPerSec)
                self.channels = int(wfx.nChannels)
                bits_per_sample = int(getattr(wfx, "wBitsPerSample", 32))
                fmt_tag = int(getattr(wfx, "wFormatTag", 3))
                if bits_per_sample != 32 or fmt_tag not in (3, 0xFFFE):
                    raise RuntimeError(f"Unsupported WASAPI loopback mix format: tag={fmt_tag}, bits={bits_per_sample}")

                # 1 second buffer duration (10,000,000 in 100ns units)
                hns_duration = 10000000
                hr = audio_client.Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_LOOPBACK,
                    hns_duration,
                    0,
                    wfx,
                    None,
                )
            finally:
                try:
                    ctypes.windll.ole32.CoTaskMemFree(wfx_ptr)
                except (OSError, AttributeError) as exc:
                    _logger.debug("CoTaskMemFree failed for WASAPI loopback mix format: %s", exc)
            if hr != 0:
                raise RuntimeError(f"IAudioClient.Initialize failed with HRESULT 0x{hr & 0xFFFFFFFF:08X}")

            capture_client_p = audio_client.GetService(IAudioCaptureClient._iid_)
            capture_client = capture_client_p.QueryInterface(IAudioCaptureClient)
            audio_client.Start()

            while self._active and not self._stop_event.is_set():
                packet_size = capture_client.GetNextPacketSize()
                if packet_size > 0:
                    data_ptr, num_frames, flags, _, _ = capture_client.GetBuffer()
                    try:
                        if num_frames > 0 and data_ptr:
                            float_ptr = ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_float))
                            arr = np.ctypeslib.as_array(float_ptr, shape=(num_frames, self.channels)).copy()
                            if flags & AUDCLNT_BUFFERFLAGS_SILENT:
                                arr.fill(0.0)
                            if self._callback is not None:
                                self._callback(arr, num_frames, None, None)
                    finally:
                        capture_client.ReleaseBuffer(num_frames)
                else:
                    self._stop_event.wait(timeout=0.005)

        except Exception as exc:
            _logger.debug("Native WASAPI loopback reader error: %s", exc)
        finally:
            self._active = False
            if audio_client is not None:
                try:
                    audio_client.Stop()
                except (OSError, RuntimeError) as exc:
                    _logger.debug("IAudioClient.Stop failed during loopback cleanup: %s", exc)

    def stop(self) -> None:
        self._active = False
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
            self._thread = None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.stop()


def open_wasapi_loopback(
    device_index: int | str | None = None,
    callback: Callable[..., Any] | None = None,
    sample_rate: int | None = None,
    channels: int | None = None,
    blocksize: int | None = None,
) -> WasapiLoopbackStream:
    """Open a non-blocking Windows WASAPI loopback capture stream."""
    if sys.platform != "win32" or comtypes is None or pc is None:
        raise RuntimeError("Windows Core Audio (comtypes / pycaw) is required for WASAPI loopback capture")

    from core.system_watch.platform.com import init_mta_com

    init_mta_com()

    target_id: str | None = None
    target_dev: Any = None
    if device_index is not None:
        from core.win_audio_utils import enumerate_active_render_devices

        render_devs = enumerate_active_render_devices()

        if isinstance(device_index, int) and 0 <= device_index < len(render_devs):
            target_id = render_devs[device_index].id
            target_dev = getattr(render_devs[device_index], "_dev", render_devs[device_index])
        elif isinstance(device_index, str):
            target_str = device_index.strip().lower()
            for d in render_devs:
                d_name = getattr(d, "FriendlyName", "").strip().lower()
                d_id = getattr(d, "id", "").strip().lower()
                if target_str in d_name or target_str in d_id:
                    target_id = d.id
                    target_dev = getattr(d, "_dev", d)
                    break

    probed_rate = float(sample_rate) if sample_rate is not None else 48000.0
    probed_channels = int(channels) if channels is not None else 2
    if sample_rate is None or channels is None:
        try:
            probe_dev = target_dev
            if probe_dev is None:
                spk = pc.AudioUtilities.GetSpeakers()
                probe_dev = getattr(spk, "_dev", spk)
            if probe_dev is not None:
                client_p = probe_dev.Activate(pc.IAudioClient._iid_, comtypes.CLSCTX_ALL, None)
                probe_client = client_p.QueryInterface(pc.IAudioClient)
                wfx_ptr = probe_client.GetMixFormat()
                try:
                    wfx = wfx_ptr.contents
                    if sample_rate is None:
                        probed_rate = float(wfx.nSamplesPerSec)
                    if channels is None:
                        probed_channels = int(wfx.nChannels)
                finally:
                    try:
                        ctypes.windll.ole32.CoTaskMemFree(wfx_ptr)
                    except (OSError, AttributeError) as exc:
                        _logger.debug("CoTaskMemFree failed during loopback format probe: %s", exc)
        except Exception as exc:
            _logger.debug("Failed probing WASAPI loopback mix format, using defaults: %s", exc)

    resolved_blocksize = blocksize if blocksize is not None else max(2048, int(probed_rate * 0.05))

    stream = WasapiLoopbackStream(
        device_id=target_id,
        callback=callback,
        samplerate=probed_rate,
        channels=probed_channels,
        blocksize=resolved_blocksize,
    )
    return stream


class LoopbackReference:
    """Encapsulates hardware loopback stream and Tier-2 reference accumulation state."""

    def __init__(
        self,
        target_rate: int,
        frame_samples: int,
        converter: str = "sinc_fastest",
        capacity: int = 8,
        stream: Any = None,
    ) -> None:
        self.target_rate = int(target_rate)
        self.frame_samples = int(frame_samples)
        self.converter = converter or "sinc_fastest"
        self.capacity = int(capacity)
        self.resampler = StreamingResampler(1, self.converter)
        self.frame = np.zeros((self.frame_samples,), dtype=np.float32)
        self._stream = None
        if stream is not None:
            self.stream = stream
        else:
            self.rate: float = float(target_rate)
            self.channels: int = 1
            self.block: int = int(frame_samples)
            self._init_buffers()

    @property
    def stream(self) -> Any:
        return self._stream

    @stream.setter
    def stream(self, val: Any) -> None:
        self._stream = val
        if val is not None:
            self.rate = float(val.samplerate)
            self.channels = int(val.channels)
            self.block = int(val.blocksize)
            self._init_buffers()

    def _init_buffers(self) -> None:
        self.queue = BoundedFrameQueue(self.capacity, (self.block, self.channels))
        max_resampled_ref = int(np.ceil(self.block * max(self.target_rate / max(self.rate, 1.0), 1.0)))
        self._accum_capacity = max(
            self.frame_samples * (self.capacity + 2),
            (self.capacity + 2) * max_resampled_ref + 128,
        )
        self._accum = FrameAccumulator(self._accum_capacity, channels=1)
        max_ref_sz = max(self.block, self.frame_samples, 2048)
        self._mono_convert = np.zeros((max_ref_sz,), dtype=np.float32)
        self._resampler_input = np.zeros((max_ref_sz, 1), dtype=np.float32)
        resampler_output_cap = int(np.ceil(max_ref_sz * max(self.target_rate / max(self.rate, 1.0), 1.0))) + 32
        self._resampler_output = np.zeros((resampler_output_cap, 1), dtype=np.float32)

    @property
    def _accum_head(self) -> int:
        return self._accum.head

    @_accum_head.setter
    def _accum_head(self, val: int) -> None:
        self._accum.head = val

    @property
    def _accum_length(self) -> int:
        return self._accum.length

    @_accum_length.setter
    def _accum_length(self, val: int) -> None:
        self._accum.length = val

    def on_audio(self, indata: Any, frames: int, time: Any, status: Any) -> None:
        """Lock-free, zero-allocation Tier-1 callback for speaker loopback frames."""
        if isinstance(indata, (bytes, bytearray, memoryview)):
            self.push_raw_bytes(indata, frames)
            return
        reserved = self.queue.reserve_write()
        valid_frames = min(frames, reserved.shape[0])
        if valid_frames > 0 and indata.shape[1] == reserved.shape[1]:
            reserved[:valid_frames, :] = indata[:valid_frames, :]
            self.queue.commit_write(valid_frames)
        elif valid_frames > 0 and reserved.shape[1] == 1 and indata.shape[1] >= 1:
            reserved[:valid_frames, 0] = indata[:valid_frames, 0]
            self.queue.commit_write(valid_frames)

    def push_raw_bytes(self, raw_bytes: bytes | bytearray | memoryview, frames: int = 0) -> None:
        """Tier-1 zero-allocation raw byte ingestion from loopback callback."""
        if not raw_bytes:
            return
        reserved = self.queue.reserve_write()
        expected_bytes = reserved.nbytes
        nbytes = min(len(raw_bytes), expected_bytes)
        if nbytes <= 0:
            return
        memoryview(reserved).cast("B")[:nbytes] = memoryview(raw_bytes)[:nbytes]
        frame_count = nbytes // (reserved.shape[1] * reserved.dtype.itemsize)
        if frame_count > 0:
            self.queue.commit_write(frame_count)

    def reset(self) -> None:
        """Clear queue, accumulator head/length, and reset resampler.

        Called only from the Tier-2 thread. Zero allocations.
        """
        self.queue.clear()
        self._accum.reset()
        self.resampler.reset()

    def fetch_frame(self) -> np.ndarray | None:
        """Fetch next canonical reference frame from loopback queue.

        Non-blocking. Returns canonical frame or None when not enough data.
        Discards older backlog to keep time-alignment fresh.
        Zero memory allocations and zero logging on the audio path.
        """
        while self.queue.size > 2:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

        while not self.queue.empty():
            try:
                chunk, chunk_rows = self.queue.reserve_read()
            except queue.Empty:
                break
            try:
                if chunk_rows <= 0:
                    continue

                if self.channels == 1 or chunk.shape[1] == 1:
                    ref_mono = chunk[:chunk_rows, 0]
                else:
                    self._mono_convert[:chunk_rows] = chunk[:chunk_rows, 0]
                    for ch in range(1, min(self.channels, chunk.shape[1])):
                        np.add(self._mono_convert[:chunk_rows], chunk[:chunk_rows, ch], out=self._mono_convert[:chunk_rows])
                    self._mono_convert[:chunk_rows] /= float(self.channels)
                    ref_mono = self._mono_convert[:chunk_rows]

                if self.rate != self.target_rate:
                    self._resampler_input[:chunk_rows, 0] = ref_mono
                    ratio = self.target_rate / self.rate
                    resampled = self.resampler.process(
                        self._resampler_input[:chunk_rows, :],
                        ratio,
                        out=self._resampler_output,
                    )
                    resampled_rows = resampled.shape[0]
                    samples = self._resampler_output[:resampled_rows, 0]
                else:
                    samples = ref_mono

                if samples.shape[0] >= self._accum_capacity:
                    samples = samples[-self._accum_capacity :]
                    self._accum.reset()

                # Discard oldest reference frames if accumulator would overflow
                while self._accum.length + samples.shape[0] > self._accum_capacity:
                    if not self._accum.pop_frame(self.frame, self.frame_samples):
                        self._accum.reset()
                        break

                self._accum.push(samples)
            finally:
                with contextlib.suppress(queue.Empty):
                    self.queue.commit_read()

        # Keep backlog bounded to maintain fresh time-alignment
        while self._accum.length > 2 * self.frame_samples:
            self._accum.pop_frame(self.frame, self.frame_samples)

        if self._accum.pop_frame(self.frame, self.frame_samples):
            np.nan_to_num(self.frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            return self.frame

        return None

    def close(self) -> None:
        """Safely stops and closes self._stream."""
        if self._stream is not None:
            stop_and_close(self._stream, name="WASAPI loopback stream")
            self._stream = None


_LoopbackReference = LoopbackReference

__all__ = [
    "WasapiLoopbackStream",
    "open_wasapi_loopback",
    "LoopbackReference",
    "_LoopbackReference",
]
