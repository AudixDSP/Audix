"""RNNoise implementation of the DSP filter contract with unified C-API binding."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from dsp.base_filter import SpareRuntimeFilter
from dsp.native_lib import load_native_library
from utils.logger import get_logger
from utils.paths import bundled_root

_MODELS_SUBDIR = Path("assets") / "models"


def discover_models() -> list[str]:
    """Return display names of RNNoise models (.rnnn) present in assets/models/."""
    models_dir = bundled_root() / _MODELS_SUBDIR
    if not models_dir.is_dir():
        return []
    found: list[str] = []
    for p in sorted(models_dir.iterdir()):
        if p.suffix == ".rnnn":
            found.append(p.stem)
    return found


def resolve_model_path(model_name: str) -> Path | None:
    """Return the absolute path to the RNNoise model file, or None if not found."""
    models_dir = bundled_root() / _MODELS_SUBDIR
    candidate = models_dir / f"{model_name}.rnnn"
    if candidate.is_file():
        return candidate
    candidate_direct = Path(model_name)
    if candidate_direct.is_file():
        return candidate_direct
    return None


class RNNoiseRuntime:
    """Encapsulates native RNNoise C handle, model handle, and pre-allocated conversion buffers."""

    def __init__(
        self,
        state: ctypes.c_void_p,
        frame_samples: int,
        fn_process: Any,
        fn_destroy: Any,
        model: ctypes.c_void_p | None = None,
        fn_model_free: Any | None = None,
        channels: int = 1,
    ) -> None:
        self.state: Any = state
        self.model: Any = model
        self.frame_samples = frame_samples
        self.channels = channels
        self.fn_process = fn_process
        self.fn_destroy = fn_destroy
        self.fn_model_free = fn_model_free

        self.pcm_in = np.zeros(frame_samples, dtype=np.float32)
        self.pcm_out = np.zeros(frame_samples, dtype=np.float32)
        self.ptr_in = self.pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.ptr_out = self.pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        self._ret_buf_1d = np.zeros(frame_samples, dtype=np.float32)
        self._ret_buf_2d = np.zeros((frame_samples, channels), dtype=np.float32)
        self._closed = False

    def reset(self) -> None:
        """Zero out pre-allocated planar scratch buffers and return arrays."""
        self.pcm_in.fill(0.0)
        self.pcm_out.fill(0.0)
        self._ret_buf_1d.fill(0.0)
        self._ret_buf_2d.fill(0.0)

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if self._closed or not self.state:
            return frame, 0.0

        if frame.shape[0] != self.frame_samples:
            return frame, 0.0

        if frame.ndim == 1:
            np.multiply(frame, 32767.0, out=self.pcm_in)
        else:
            np.multiply(frame[:, 0], 32767.0, out=self.pcm_in)
        np.nan_to_num(self.pcm_in, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        try:
            probability = self.fn_process(self.state, self.ptr_out, self.ptr_in)
        except Exception:
            self.pcm_out.fill(0.0)
            probability = 0.0

        if not np.isfinite(probability):
            probability = 0.0
        else:
            probability = min(1.0, max(0.0, float(probability)))

        np.multiply(self.pcm_out, 1.0 / 32767.0, out=self.pcm_out)
        np.nan_to_num(self.pcm_out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        if frame.ndim == 1:
            np.copyto(self._ret_buf_1d, self.pcm_out)
            return self._ret_buf_1d, probability
        else:
            for ch in range(min(self.channels, frame.shape[1])):
                np.copyto(self._ret_buf_2d[:, ch], self.pcm_out)
            return self._ret_buf_2d, probability

    def close(self) -> None:
        if not self._closed:
            if self.state and self.fn_destroy:
                try:
                    self.fn_destroy(self.state)
                except Exception as exc:
                    logger = get_logger("dsp.rnnoise")
                    logger.debug("rnnoise destroy error on close: %s", exc)
                self.state = None
            if self.model and self.fn_model_free:
                try:
                    self.fn_model_free(self.model)
                except Exception as exc:
                    logger = get_logger("dsp.rnnoise")
                    logger.debug("rnnoise model free error on close: %s", exc)
                self.model = None
            self._closed = True


class RNNoiseFilter(SpareRuntimeFilter):
    """Wrapper for native RNNoise library conforming to unified filter lifecycle."""

    reports_vad: bool = True
    filter_key: str = "rnnoise"
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int | dict[str, Any] = 1,
        sample_rate: int = 48000,
        settings: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(channels, dict):
            settings = channels
            channels = int(kwargs.get("channels", 1))
            sample_rate = int(kwargs.get("sample_rate", 48000))
        elif settings is None and "settings" in kwargs:
            settings = kwargs["settings"]
        settings = settings or {}
        num_channels = int(channels) if isinstance(channels, int) else 1
        super().__init__(
            frame_samples=frame_samples,
            channels=num_channels,
            sample_rate=sample_rate,
            settings=settings,
        )
        self._frame_samples = frame_samples
        self._settings = dict(settings)
        self._model_name = str(settings.get("model_name") or "")

        self._fn_create: Any = None
        self._fn_process: Any = None
        self._fn_destroy: Any = None
        self._fn_get_frame_size: Any = None
        self._fn_get_size: Any = None
        self._fn_init: Any = None
        self._fn_model_from_filename: Any = None
        self._fn_model_from_buffer: Any = None
        self._fn_model_free: Any = None

        if self.enabled:
            self.request_prepare()

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load_library(self) -> None:
        if self._fn_create and self._fn_process:
            return

        library = load_native_library("rnnoise")
        try:
            self._fn_create = library.rnnoise_create
            self._fn_process = library.rnnoise_process_frame
            self._fn_destroy = getattr(library, "rnnoise_destroy", None)
        except AttributeError as exc:
            raise RuntimeError(f"Required RNNoise C-API symbol missing: {exc}") from exc

        if not self._fn_create or not self._fn_process:
            raise RuntimeError("Required RNNoise C-API functions not found.")

        self._fn_create.argtypes = [ctypes.c_void_p]
        self._fn_create.restype = ctypes.c_void_p

        self._fn_process.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._fn_process.restype = ctypes.c_float

        if self._fn_destroy:
            self._fn_destroy.argtypes = [ctypes.c_void_p]
            self._fn_destroy.restype = None

        self._fn_get_frame_size = getattr(library, "rnnoise_get_frame_size", None)
        if self._fn_get_frame_size:
            self._fn_get_frame_size.argtypes = []
            self._fn_get_frame_size.restype = ctypes.c_int

        self._fn_get_size = getattr(library, "rnnoise_get_size", None)
        if self._fn_get_size:
            self._fn_get_size.argtypes = []
            self._fn_get_size.restype = ctypes.c_int

        self._fn_init = getattr(library, "rnnoise_init", None)
        if self._fn_init:
            self._fn_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self._fn_init.restype = ctypes.c_int

        self._fn_model_from_filename = getattr(library, "rnnoise_model_from_filename", None)
        if self._fn_model_from_filename:
            self._fn_model_from_filename.argtypes = [ctypes.c_char_p]
            self._fn_model_from_filename.restype = ctypes.c_void_p

        self._fn_model_from_buffer = getattr(library, "rnnoise_model_from_buffer", None)
        if self._fn_model_from_buffer:
            self._fn_model_from_buffer.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._fn_model_from_buffer.restype = ctypes.c_void_p

        self._fn_model_free = getattr(library, "rnnoise_model_free", None)
        if self._fn_model_free:
            self._fn_model_free.argtypes = [ctypes.c_void_p]
            self._fn_model_free.restype = None

    def _create_runtime_instance(self) -> RNNoiseRuntime:
        model_handle = None
        if self._model_name and self._fn_model_from_filename:
            model_path = resolve_model_path(self._model_name)
            if model_path is not None:
                path_bytes = os.fsencode(model_path)
                model_handle = self._fn_model_from_filename(path_bytes)
                if not model_handle:
                    get_logger("dsp.rnnoise").warning(
                        "Failed to load custom RNNoise model '%s', falling back to default.",
                        self._model_name,
                    )

        assert self._fn_create is not None
        state = self._fn_create(model_handle)
        if not state:
            if model_handle and self._fn_model_free:
                self._fn_model_free(model_handle)
            raise RuntimeError("RNNoise init failed.")

        return RNNoiseRuntime(
            state=state,
            frame_samples=self._frame_samples,
            fn_process=self._fn_process,
            fn_destroy=self._fn_destroy,
            model=model_handle,
            fn_model_free=self._fn_model_free,
            channels=self.channels,
        )

    def _build_runtime(self, *args: Any, **kwargs: Any) -> RNNoiseRuntime:
        self._load_library()
        if self._fn_get_frame_size:
            expected = self._fn_get_frame_size()
            if expected > 0 and expected != self._frame_samples:
                raise ValueError(
                    f"RNNoise C library frame size is {expected}, but filter frame_samples is {self._frame_samples}"
                )
        return self._create_runtime_instance()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        if "model_name" in params:
            new_model = str(params.get("model_name") or "")
            if new_model != self._model_name:
                self._model_name = new_model
                self._spare_mgr.invalidate(self._destroy_runtime)
                self.request_prepare(force=True)

    def _reset_in_place(self, rt: Any) -> None:
        if isinstance(rt, RNNoiseRuntime):
            rt.reset()

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        if frame.shape[0] != self._frame_samples:
            self._enter_error_state(-1)
            return frame, None
        out, prob = rt.process(frame)
        return out, prob

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, RNNoiseRuntime):
            rt.close()
