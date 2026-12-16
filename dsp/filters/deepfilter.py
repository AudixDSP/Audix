"""DeepFilterNet noise suppression - native libDF ctypes binding with unified lifecycle."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dsp.base_filter import SpareRuntimeFilter
from dsp.native_lib import MonoNativePlanarRuntime, load_native_library
from utils.logger import get_logger
from utils.paths import bundled_models_dir, user_models_dir


def discover_models() -> list[str]:
    """Return sorted, deduplicated display names of DeepFilterNet models."""
    found: set[str] = set()
    for models_dir in (user_models_dir() / "deepfilter", bundled_models_dir() / "deepfilter"):
        if not models_dir.is_dir():
            continue
        for p in models_dir.iterdir():
            if p.suffix == ".gz" and p.stem.endswith(".tar"):
                stem = p.name[: -len(".tar.gz")]
                if stem.lower().startswith("deepfilternet"):
                    found.add(stem)
    return sorted(found)


def resolve_model_path(model_name: str) -> Path | None:
    """Return the absolute path to the model archive, or None if not found."""
    for models_dir in (user_models_dir() / "deepfilter", bundled_models_dir() / "deepfilter"):
        candidate = models_dir / f"{model_name}.tar.gz"
        if candidate.is_file():
            return candidate
    return None


@dataclass(frozen=True)
class DeepFilterParams:
    atten_lim_db: float = 100.0
    post_filter_beta: float = 0.0


class DeepFilterRuntime(MonoNativePlanarRuntime):
    """Encapsulates native df.dll model handle, buffers, and state parameters."""

    def __init__(
        self,
        handle: Any,
        frame_samples: int,
        lib: Any,
        params: DeepFilterParams,
        channels: int = 1,
    ) -> None:
        super().__init__(frame_samples=frame_samples, channels=channels)
        self.handle = handle
        self.lib = lib
        self._current_params = params
        self._sync_parameters(params)

    def _sync_parameters(self, params: DeepFilterParams) -> None:
        if self._closed or not self.handle or not self.lib:
            return
        self.lib.df_set_atten_lim(self.handle, ctypes.c_float(params.atten_lim_db))
        self.lib.df_set_post_filter_beta(self.handle, ctypes.c_float(params.post_filter_beta))
        self._current_params = params

    def sync_params_if_needed(self, params: DeepFilterParams) -> None:
        if params != self._current_params:
            self._sync_parameters(params)

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if self._closed or not self.handle or not self.lib:
            return frame, 0.0

        if frame.shape[0] != self.frame_samples:
            return frame, 0.0

        self._prepare_mono_input(frame)
        np.clip(self.pcm_in, -0.9999, 0.9999, out=self.pcm_in)

        snr = self.lib.df_process_frame(self.handle, self.ptr_in, self.ptr_out)
        if not np.isfinite(float(snr)):
            snr = 0.0

        return self._finalize_mono_output(frame), float(snr)

    def close(self) -> None:
        if not self._closed and self.handle and self.lib:
            try:
                self.lib.df_free(self.handle)
            except Exception as exc:
                logger = get_logger("dsp.deepfilter")
                logger.debug("df_free error on close: %s", exc)
            self.handle = None
            self._closed = True


class DeepFilterNet(SpareRuntimeFilter):
    """Wrapper for native DeepFilterNet library (df.dll) via unified lifecycle."""

    filter_key: str = "deepfilter"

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
        self._model_name = str(settings.get("model_name") or "DeepFilterNet3-LL")

        self._pending_params = DeepFilterParams(
            atten_lim_db=float(settings.get("atten_lim_db", 100.0)),
            post_filter_beta=float(settings.get("post_filter_beta", 0.0)),
        )

        self._lib: Any = None

        if self.enabled:
            self.request_prepare()

    def _load_library(self) -> None:
        if self._lib is not None:
            return

        lib = load_native_library("df")
        lib.df_create.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.c_char_p]
        lib.df_create.restype = ctypes.c_void_p

        lib.df_get_frame_length.argtypes = [ctypes.c_void_p]
        lib.df_get_frame_length.restype = ctypes.c_size_t

        lib.df_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.df_process_frame.restype = ctypes.c_float

        lib.df_set_atten_lim.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.df_set_atten_lim.restype = None

        lib.df_set_post_filter_beta.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.df_set_post_filter_beta.restype = None

        lib.df_free.argtypes = [ctypes.c_void_p]
        lib.df_free.restype = None

        self._lib = lib

    def _create_native_handle(self) -> Any:
        model_name = self._model_name
        if not model_name.strip():
            raise ValueError("No DeepFilterNet model selected.")
        model_path = resolve_model_path(model_name)
        if model_path is None:
            raise FileNotFoundError(
                f"DeepFilterNet model archive not found: {model_name}.tar.gz (looked in {bundled_models_dir() / 'deepfilter'})"
            )
        path_bytes = os.fsencode(model_path)
        handle = self._lib.df_create(
            path_bytes,
            ctypes.c_float(self._pending_params.atten_lim_db),
            b"warn",
        )
        if not handle:
            raise RuntimeError(f"DeepFilterNet: df_create returned NULL for model '{model_name}'.")

        expected_samples = self._lib.df_get_frame_length(handle)
        if expected_samples > 0 and expected_samples != self.frame_samples:
            self._lib.df_free(handle)
            raise ValueError(f"DeepFilterNet model '{model_name}' expects {expected_samples} samples/frame, got {self.frame_samples}")

        return handle

    def _create_runtime_instance(self) -> DeepFilterRuntime:
        handle = self._create_native_handle()
        return DeepFilterRuntime(
            handle=handle,
            frame_samples=self.frame_samples,
            lib=self._lib,
            params=self._pending_params,
            channels=self.channels,
        )

    def _build_runtime(self, gen: int) -> DeepFilterRuntime:
        """Executed on PrepareExecutor worker thread."""
        self._load_library()
        return self._create_runtime_instance()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        new_model = str(params.get("model_name", self._model_name)).strip()
        new_atten = float(params.get("atten_lim_db", self._pending_params.atten_lim_db))
        new_beta = float(params.get("post_filter_beta", self._pending_params.post_filter_beta))

        self._pending_params = DeepFilterParams(
            atten_lim_db=new_atten,
            post_filter_beta=new_beta,
        )

        if new_model != self._model_name:
            self._model_name = new_model
            self._spare_mgr.invalidate(self._free_runtime)
            self._invalidate_prepared_state()

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        if frame.shape[0] != self.frame_samples:
            self._enter_error_state()
            return frame, None
        # Consume non-realtime parameter snapshots lock-free at frame boundary
        rt.sync_params_if_needed(self._pending_params)
        return rt.process(frame)
