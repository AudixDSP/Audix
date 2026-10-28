"""DeepFilterNet noise suppression - native libDF ctypes binding with unified lifecycle."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import platform
from typing import Any, Optional

import numpy as np

from dsp.base_filter import BaseFilter, PrepareExecutor, FilterState
from utils.config import bundled_root
from utils.logger import get_logger

_MODELS_SUBDIR = Path("assets") / "models"
_DLL_REL_PATH = Path("bin") / "win_x64" / "df.dll"


def discover_models() -> list[str]:
    """Return display names of DeepFilterNet models present in assets/models/."""
    models_dir = bundled_root() / _MODELS_SUBDIR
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
    models_dir = bundled_root() / _MODELS_SUBDIR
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
    ) -> None:
        self.handle = handle
        self.model_name = model_name
        self.frame_samples = frame_samples
        self.lib = lib
        self.pcm_in = np.zeros(frame_samples, dtype=np.float32)
        self.pcm_out = np.zeros(frame_samples, dtype=np.float32)
        self.ptr_in = self.pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.ptr_out = self.pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._current_params = params
        self._closed = False
        self._sync_parameters(params)

    def _sync_parameters(self, params: DeepFilterParams) -> None:
        if self._closed or not self.handle or not self.lib:
            return
        if hasattr(self.lib, "df_set_atten_lim"):
            try:
                self.lib.df_set_atten_lim(self.handle, ctypes.c_float(params.atten_lim_db))
            except Exception:
                pass
        if hasattr(self.lib, "df_set_post_filter_beta") and params.post_filter_beta != 0.0:
            try:
                self.lib.df_set_post_filter_beta(self.handle, ctypes.c_float(params.post_filter_beta))
            except Exception:
                pass
        self._current_params = params

    def sync_params_if_needed(self, params: DeepFilterParams) -> None:
        if params != self._current_params:
            self._sync_parameters(params)

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if self._closed or not self.handle or not self.lib:
            return frame, 0.0
        np.clip(frame, -0.9999, 0.9999, out=self.pcm_in)
        try:
            snr = self.lib.df_process_frame(self.handle, self.ptr_in, self.ptr_out)
        except Exception:
            self.pcm_out.fill(0.0)
            snr = 0.0
        if not np.isfinite(float(snr)):
            snr = 0.0
        np.nan_to_num(self.pcm_out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self.pcm_out, float(snr)

    def close(self) -> None:
        if not self._closed and self.handle and self.lib:
            if hasattr(self.lib, "df_free"):
                try:
                    self.lib.df_free(self.handle)
                except Exception:
                    pass
            self.handle = None
            self._closed = True


class DeepFilterNet(BaseFilter):
    """Wrapper for native DeepFilterNet library (df.dll) via unified lifecycle."""

    filter_key: str = "deepfilter"
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int,
        settings: dict[str, Any],
        channels: int = 1,
        sample_rate: int = 48000,
    ) -> None:
        super().__init__(frame_samples=frame_samples, channels=1)
        self._frame_samples = frame_samples
        self.sample_rate = sample_rate
        self.enabled = bool(settings["enabled"])
        self._model_name = str(settings["model_name"])

        self._pending_params = DeepFilterParams(
            atten_lim_db=float(settings["atten_lim_db"]),
            post_filter_beta=float(settings["post_filter_beta"]),
        )

        self._lib: Any = None
        self._spare_rt: Optional[DeepFilterRuntime] = None
        self._spare_gen: int = 0
        self._spare_consumed_gen: int = 0

        if self.enabled:
            self.request_prepare()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def _state(self) -> Any:
        # Backward compatibility for tests inspecting _state
        rt = self._rt or self._pending_rt
        return rt.handle if rt is not None else None

    @_state.setter
    def _state(self, val: Any) -> None:
        # Compatibility hook for tests setting state mock
        if val is not None and (self._rt is None or getattr(self._rt, "handle", None) != val):
            rt = DeepFilterRuntime(val, self._model_name, self._frame_samples, self._lib, self._pending_params)
            self._rt = rt
            self._pending_rt = rt
        elif val is None and self._rt is not None:
            self._rt = None
            self._pending_rt = None

    def _load_library(self) -> None:
        if self._lib is not None:
            return

        system = platform.system().lower()
        if system == "windows":
            relative = _DLL_REL_PATH
        elif system == "darwin":
            relative = Path("bin") / "mac" / "libdf.dylib"
        elif system == "linux":
            arch = platform.machine().lower()
            if arch in ("aarch64", "arm64", "armv8l") or "arm" in arch:
                relative = Path("bin") / "linux" / "arm64" / "libdf.so"
            else:
                relative = Path("bin") / "linux" / "x64" / "libdf.so"
        else:
            raise RuntimeError(f"DeepFilterNet: unsupported OS '{system}'.")

        library_path = bundled_root() / relative
        if not library_path.exists():
            raise FileNotFoundError(
                f"DeepFilterNet DLL not found: {library_path}\n"
                "Build df.dll with: cargo build --release --features 'capi,tract' "
                "and place it in bin/win_x64/."
            )

        lib = ctypes.CDLL(os.fspath(library_path))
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

    def _create_native_handle(self, model_name: str) -> Any:
        model_path = resolve_model_path(model_name)
        if model_path is None:
            raise FileNotFoundError(
                f"DeepFilterNet model archive not found: {model_name}.tar.gz "
                f"(looked in {bundled_root() / _MODELS_SUBDIR})"
            )
        path_bytes = os.fsencode(model_path)
        handle = self._lib.df_create(
            path_bytes,
            ctypes.c_float(self._pending_params.atten_lim_db),
            b"warn",
        )
        if not handle:
            raise RuntimeError(f"DeepFilterNet: df_create returned NULL for model '{model_name}'.")
        return handle

    def _create_runtime_instance(self, model_name: str) -> DeepFilterRuntime:
        handle = self._create_native_handle(model_name)
        return DeepFilterRuntime(
            handle=handle,
            model_name=model_name,
            frame_samples=self._frame_samples,
            lib=self._lib,
            params=self._pending_params,
        )

    def _build_runtime(self, gen: int) -> DeepFilterRuntime:
        """Executed on PrepareExecutor worker thread."""
        self._load_library()
        target_model = self._model_name
        return self._create_runtime_instance(target_model)

    def _after_ready(self, gen: int) -> None:
        PrepareExecutor.shared().submit_spare_replenish(self)

    def warm_up(self) -> None:
        super().warm_up()
        if self.state != FilterState.RELEASED and self._spare_rt is None:
            try:
                spare = self._create_runtime_instance(self._model_name)
                self._spare_rt = spare
                self._spare_gen += 1
                self._spare_consumed_gen = 0
            except Exception:
                pass

    def _replenish_spare(self) -> None:
        """Executed on PrepareExecutor worker thread to build next spare."""
        if self.state == FilterState.RELEASED or self._spare_rt is not None:
            return
        if self._lib is not None:
            try:
                spare = self._create_runtime_instance(self._model_name)
                self._spare_rt = spare
                self._spare_gen += 1
            except Exception:
                pass

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        new_model = str(params.get("model_name", self._model_name))
        new_atten = float(params.get("atten_lim_db", self._pending_params.atten_lim_db))
        new_beta = float(params.get("post_filter_beta", self._pending_params.post_filter_beta))

        self._pending_params = DeepFilterParams(
            atten_lim_db=new_atten,
            post_filter_beta=new_beta,
        )

        if new_model != self._model_name:
            self._model_name = new_model
            # Re-prepare with make-before-break (old runtime remains active on audio thread)
            self.request_prepare()

    def _handle_active_reset(self, rt: Any) -> None:
        """Swap to pre-built spare runtime without audio-thread allocation."""
        if self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen:
            spare = self._spare_rt
            self._spare_consumed_gen = self._spare_gen
            self._spare_rt = None
            old_rt = self._rt
            self._rt = spare
            self._pending_rt = spare
            if old_rt is not None:
                self._graveyard.put_nowait(old_rt)
            PrepareExecutor.shared().submit_spare_replenish(self)
        elif rt is not None and hasattr(rt, "pcm_in"):
            rt.pcm_in.fill(0.0)
            rt.pcm_out.fill(0.0)

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, Optional[float]]:
        # Consume non-realtime parameter snapshots lock-free at frame boundary
        rt.sync_params_if_needed(self._pending_params)
        return rt.process(frame)

    def _free_runtime(self, rt: Any) -> None:
        if rt is not None and hasattr(rt, "close"):
            rt.close()

    def release(self) -> None:
        super().release()
        if self._spare_rt is not None:
            spare, self._spare_rt = self._spare_rt, None
            self._free_runtime(spare)
