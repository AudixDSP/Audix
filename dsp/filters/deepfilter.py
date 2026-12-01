"""DeepFilterNet noise suppression - native libDF ctypes binding with unified lifecycle."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dsp.base_filter import SpareRuntimeFilter
from dsp.native_lib import load_native_library
from utils.logger import get_logger
from utils.paths import bundled_models_dir

_DLL_REL_PATH = Path("bin") / "win_x64" / "df.dll"


def discover_models() -> list[str]:
    """Return display names of DeepFilterNet models present in assets/models/deepfilter/."""
    models_dir = bundled_models_dir() / "deepfilter"
    if not models_dir.is_dir():
        return []
    found: list[str] = []
    for p in sorted(models_dir.iterdir()):
        if p.suffix == ".gz" and p.stem.endswith(".tar"):
            stem = p.name[: -len(".tar.gz")]
            if stem.lower().startswith("deepfilternet"):
                found.append(stem)
    return found


def resolve_model_path(model_name: str) -> Path | None:
    """Return the absolute path to the model archive, or None if not found."""
    models_dir = bundled_models_dir() / "deepfilter"
    candidate = models_dir / f"{model_name}.tar.gz"
    return candidate if candidate.is_file() else None


@dataclass(frozen=True)
class DeepFilterParams:
    atten_lim_db: float = 100.0
    post_filter_beta: float = 0.0


class DeepFilterRuntime:
    """Encapsulates native df.dll model handle, buffers, and state parameters."""

    def __init__(
        self,
        handle: Any,
        model_name: str,
        frame_samples: int,
        lib: Any,
        params: DeepFilterParams,
        channels: int = 1,
    ) -> None:
        self.handle = handle
        self.model_name = model_name
        self.frame_samples = frame_samples
        self.channels = channels
        self.lib = lib
        self.pcm_in = np.zeros(frame_samples, dtype=np.float32)
        self.pcm_out = np.zeros(frame_samples, dtype=np.float32)
        self.ptr_in = self.pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.ptr_out = self.pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._ret_buf_1d = np.zeros(frame_samples, dtype=np.float32)
        self._ret_buf_2d = np.zeros((frame_samples, channels), dtype=np.float32)
        self._current_params = params
        self._closed = False
        self._sync_parameters(params)

    def reset(self) -> None:
        """Zero out pre-allocated planar scratch buffers and return arrays."""
        self.pcm_in.fill(0.0)
        self.pcm_out.fill(0.0)
        self._ret_buf_1d.fill(0.0)
        self._ret_buf_2d.fill(0.0)

    def _sync_parameters(self, params: DeepFilterParams) -> None:
        if self._closed or not self.handle or not self.lib:
            return
        if hasattr(self.lib, "df_set_atten_lim"):
            try:
                self.lib.df_set_atten_lim(self.handle, ctypes.c_float(params.atten_lim_db))
            except Exception:
                self._sync_errors = getattr(self, "_sync_errors", 0) + 1
        if hasattr(self.lib, "df_set_post_filter_beta"):
            try:
                self.lib.df_set_post_filter_beta(self.handle, ctypes.c_float(params.post_filter_beta))
            except Exception:
                self._sync_errors = getattr(self, "_sync_errors", 0) + 1
        self._current_params = params

    def sync_params_if_needed(self, params: DeepFilterParams) -> None:
        if params != self._current_params:
            self._sync_parameters(params)

    def drain_log(self) -> list[str]:
        """Drain and return any available log messages from the native state."""
        logs: list[str] = []
        if not self._closed and self.handle and hasattr(self.lib, "df_next_log_msg"):
            while True:
                msg_ptr = self.lib.df_next_log_msg(self.handle)
                if not msg_ptr:
                    break
                logs.append(ctypes.string_at(msg_ptr).decode("utf-8", errors="replace"))
                if hasattr(self.lib, "df_free_log_msg"):
                    self.lib.df_free_log_msg(msg_ptr)
        return logs

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if self._closed or not self.handle or not self.lib:
            return frame, 0.0

        if frame.shape[0] != self.frame_samples:
            return frame, 0.0

        if frame.ndim == 1:
            np.copyto(self.pcm_in, frame)
        else:
            np.copyto(self.pcm_in, frame[:, 0])
        np.nan_to_num(self.pcm_in, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(self.pcm_in, -0.9999, 0.9999, out=self.pcm_in)

        try:
            snr = self.lib.df_process_frame(self.handle, self.ptr_in, self.ptr_out)
        except Exception:
            self.pcm_out.fill(0.0)
            snr = 0.0

        if not np.isfinite(float(snr)):
            snr = 0.0

        np.nan_to_num(self.pcm_out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        if frame.ndim == 1:
            np.copyto(self._ret_buf_1d, self.pcm_out)
            return self._ret_buf_1d, float(snr)
        else:
            for ch in range(min(self.channels, frame.shape[1])):
                np.copyto(self._ret_buf_2d[:, ch], self.pcm_out)
            return self._ret_buf_2d, float(snr)

    def close(self) -> None:
        if not self._closed and self.handle and self.lib:
            if hasattr(self.lib, "df_free"):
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
        self._model_name = str(settings.get("model_name", "DeepFilterNet3-LL"))

        self._pending_params = DeepFilterParams(
            atten_lim_db=float(settings.get("atten_lim_db", 100.0)),
            post_filter_beta=float(settings.get("post_filter_beta", 0.0)),
        )

        self._lib: Any = None

        if self.enabled:
            self.request_prepare()

    @property
    def model_name(self) -> str:
        return self._model_name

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

        if hasattr(lib, "df_next_log_msg"):
            lib.df_next_log_msg.argtypes = [ctypes.c_void_p]
            lib.df_next_log_msg.restype = ctypes.c_void_p

        if hasattr(lib, "df_free_log_msg"):
            lib.df_free_log_msg.argtypes = [ctypes.c_void_p]
            lib.df_free_log_msg.restype = None

        if hasattr(lib, "df_process_frame_raw"):
            lib.df_process_frame_raw.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ]
            lib.df_process_frame_raw.restype = ctypes.c_float

        self._lib = lib

    def _create_native_handle(self, model_name: str) -> Any:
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
        if expected_samples > 0 and expected_samples != self._frame_samples:
            self._lib.df_free(handle)
            raise ValueError(f"DeepFilterNet model '{model_name}' expects {expected_samples} samples/frame, got {self._frame_samples}")

        return handle

    def _create_runtime_instance(self, model_name: str) -> DeepFilterRuntime:
        handle = self._create_native_handle(model_name)
        return DeepFilterRuntime(
            handle=handle,
            model_name=model_name,
            frame_samples=self._frame_samples,
            lib=self._lib,
            params=self._pending_params,
            channels=self.channels,
        )

    def _build_runtime(self, *args: Any, **kwargs: Any) -> DeepFilterRuntime:
        """Executed on PrepareExecutor worker thread."""
        self._load_library()
        target_model = self._model_name
        return self._create_runtime_instance(target_model)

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
            self._spare_mgr.invalidate(self.destroy_runtime)
            if new_model:
                # Re-prepare with make-before-break (old runtime remains active on audio thread)
                self.request_prepare(force=True)

    def _reset_in_place(self, rt: Any) -> None:
        if isinstance(rt, DeepFilterRuntime):
            rt.reset()

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        if frame.shape[0] != self._frame_samples:
            self._enter_error_state(-1)
            return frame, None
        # Consume non-realtime parameter snapshots lock-free at frame boundary
        rt.sync_params_if_needed(self._pending_params)
        return rt.process(frame)

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, DeepFilterRuntime):
            rt.close()
