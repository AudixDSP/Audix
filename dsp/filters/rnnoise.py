"""RNNoise implementation of the DSP filter contract with unified C-API binding."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import numpy as np

from dsp.base_filter import SpareRuntimeFilter
from dsp.native_lib import MonoNativePlanarRuntime, load_native_library
from utils.logger import get_logger
from utils.paths import bundled_models_dir


def discover_models() -> list[str]:
    """Return display names of RNNoise models (.rnnn) present in assets/models/."""
    models_dir = bundled_models_dir()
    if not models_dir.is_dir():
        return []
    found: list[str] = []
    for p in sorted(models_dir.iterdir()):
        if p.suffix == ".rnnn":
            found.append(p.stem)
    return found


def resolve_model_path(model_name: str) -> Path | None:
    """Return the absolute path to the RNNoise model file, or None if not found."""
    models_dir = bundled_models_dir()
    candidate = models_dir / f"{model_name}.rnnn"
    if candidate.is_file():
        return candidate
    candidate_direct = Path(model_name)
    if candidate_direct.is_file():
        return candidate_direct
    return None


class RNNoiseRuntime(MonoNativePlanarRuntime):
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
        super().__init__(frame_samples=frame_samples, channels=channels)
        self.state: Any = state
        self.model: Any = model
        self.fn_process = fn_process
        self.fn_destroy = fn_destroy
        self.fn_model_free = fn_model_free

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if self._closed or not self.state:
            return frame, 0.0

        if frame.shape[0] != self.frame_samples:
            return frame, 0.0

        self._prepare_mono_input(frame, scale=32767.0)

        probability = self.fn_process(self.state, self.ptr_out, self.ptr_in)
        probability = 0.0 if not np.isfinite(probability) else min(1.0, max(0.0, float(probability)))

        return self._finalize_mono_output(frame, scale=1.0 / 32767.0), probability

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

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int = 1,
        sample_rate: int = 48000,
        settings: dict[str, Any] | None = None,
    ) -> None:
        settings = settings or {}
        super().__init__(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings=settings,
        )
        self._model_name = str(settings.get("model_name") or "")

        self._fn_create: Any = None
        self._fn_process: Any = None
        self._fn_destroy: Any = None
        self._fn_get_frame_size: Any = None
        self._fn_model_from_filename: Any = None
        self._fn_model_free: Any = None

        if self.enabled:
            self.request_prepare()

    def _load_library(self) -> None:
        if self._fn_create is not None:
            return

        library = load_native_library("rnnoise")
        self._fn_create = library.rnnoise_create
        self._fn_process = library.rnnoise_process_frame
        self._fn_destroy = library.rnnoise_destroy
        self._fn_get_frame_size = library.rnnoise_get_frame_size
        self._fn_model_from_filename = library.rnnoise_model_from_filename
        self._fn_model_free = library.rnnoise_model_free

        self._fn_create.argtypes = [ctypes.c_void_p]
        self._fn_create.restype = ctypes.c_void_p

        self._fn_process.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._fn_process.restype = ctypes.c_float

        self._fn_destroy.argtypes = [ctypes.c_void_p]
        self._fn_destroy.restype = None

        self._fn_get_frame_size.argtypes = []
        self._fn_get_frame_size.restype = ctypes.c_int

        self._fn_model_from_filename.argtypes = [ctypes.c_char_p]
        self._fn_model_from_filename.restype = ctypes.c_void_p

        self._fn_model_free.argtypes = [ctypes.c_void_p]
        self._fn_model_free.restype = None

    def _create_runtime_instance(self) -> RNNoiseRuntime:
        model_handle = None
        if self._model_name:
            model_path = resolve_model_path(self._model_name)
            if model_path is not None:
                path_bytes = os.fsencode(model_path)
                model_handle = self._fn_model_from_filename(path_bytes)
                if not model_handle:
                    get_logger("dsp.rnnoise").warning(
                        "Failed to load custom RNNoise model '%s', falling back to default.",
                        self._model_name,
                    )

        state = self._fn_create(model_handle)
        if not state:
            if model_handle:
                self._fn_model_free(model_handle)
            raise RuntimeError("RNNoise init failed.")

        return RNNoiseRuntime(
            state=state,
            frame_samples=self.frame_samples,
            fn_process=self._fn_process,
            fn_destroy=self._fn_destroy,
            model=model_handle,
            fn_model_free=self._fn_model_free,
            channels=self.channels,
        )

    def _build_runtime(self, gen: int) -> RNNoiseRuntime:
        self._load_library()
        expected = self._fn_get_frame_size()
        if expected > 0 and expected != self.frame_samples:
            raise ValueError(
                f"RNNoise C library frame size is {expected}, but filter frame_samples is {self.frame_samples}"
            )
        return self._create_runtime_instance()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        if "model_name" in params:
            new_model = str(params.get("model_name") or "")
            if new_model != self._model_name:
                self._model_name = new_model
                self._spare_mgr.invalidate(self._free_runtime)
                self._invalidate_prepared_state()

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        if frame.shape[0] != self.frame_samples:
            self._enter_error_state()
            return frame, None
        out, prob = rt.process(frame)
        return out, prob
