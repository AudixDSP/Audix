"""DeepFilterNet noise suppression - native libDF ctypes binding."""
from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import Optional

import numpy as np

from dsp.base_filter import BaseFilter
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


class DeepFilterNet(BaseFilter):
    """Wrapper for the native DeepFilterNet library (df.dll) via ctypes."""

    def __init__(
        self,
        frame_samples: int,
        enabled: bool,
        model_name: str = "DeepFilterNet3-LL",
        atten_lim_db: float = 100.0,
        post_filter_beta: float = 0.0,
    ) -> None:
        super().__init__()
        self._frame_samples = frame_samples
        self.enabled = enabled
        self._model_name = model_name
        self._atten_lim_db = float(atten_lim_db)
        self._post_filter_beta = float(post_filter_beta)

        self._lib: ctypes.CDLL | None = None
        self._state: ctypes.c_void_p | None = None

        self._pcm_in: np.ndarray | None = None
        self._pcm_out: np.ndarray | None = None
        self._ptr_in: ctypes.POINTER | None = None
        self._ptr_out: ctypes.POINTER | None = None

        if self.enabled:
            self.trigger_prepare()

    def _prepare(self) -> None:
        """Load native library, instantiate model state, and allocate pre-allocated buffers."""
        if self._lib is None:
            self._load_library()
        if self._state is None:
            self._state = self._create_state(self._model_name)
            if not self._state:
                raise RuntimeError(
                    f"DeepFilterNet: df_create returned NULL for model '{self._model_name}'."
                )
            self._sync_state_parameters()
        if self._pcm_in is None:
            self._pcm_in = np.zeros(self._frame_samples, dtype=np.float32)
            self._pcm_out = np.zeros(self._frame_samples, dtype=np.float32)
            self._ptr_in = self._pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._ptr_out = self._pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def _load_library(self) -> None:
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

    def _create_state(self, model_name: str | None = None) -> ctypes.c_void_p | None:
        target = model_name or self._model_name
        model_path = resolve_model_path(target)
        if model_path is None:
            raise FileNotFoundError(
                f"DeepFilterNet model archive not found: {target}.tar.gz "
                f"(looked in {bundled_root() / _MODELS_SUBDIR})"
            )
        path_bytes: bytes = os.fsencode(model_path)
        state = self._lib.df_create(
            path_bytes,
            ctypes.c_float(self._atten_lim_db),
            b"warn",
        )
        return state or None

    def _sync_state_parameters(self) -> None:
        if not self._state or not self._lib:
            return
        try:
            self._lib.df_set_atten_lim(self._state, ctypes.c_float(self._atten_lim_db))
        except Exception:
            pass
        if self._post_filter_beta != 0.0:
            try:
                self._lib.df_set_post_filter_beta(self._state, ctypes.c_float(self._post_filter_beta))
            except Exception:
                pass

    def process(self, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, float]:
        if self._reset_pending and self.is_ready:
            self._reset_pending = False
            self.reset()

        if not self.enabled or not self.is_ready or not self._state:
            return frame, 0.0

        np.clip(frame, -0.9999, 0.9999, out=self._pcm_in)

        try:
            snr = self._lib.df_process_frame(self._state, self._ptr_in, self._ptr_out)
        except Exception:
            self._pcm_out.fill(0.0)
            snr = 0.0

        if not np.isfinite(float(snr)):
            snr = 0.0

        np.nan_to_num(self._pcm_out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self._pcm_out, float(snr)

    def configure(self, path: str, value) -> None:
        if path == "":
            if not isinstance(value, dict):
                return
            dsp = value.get("dsp", {})
            df_cfg = dsp.get("deepfilter", {})
            new_enabled = bool(dsp.get("deepfilter_enabled", self.enabled))
            new_model = str(df_cfg.get("model_name", self._model_name))
            new_atten = float(df_cfg.get("atten_lim_db", self._atten_lim_db))
            new_beta = float(df_cfg.get("post_filter_beta", self._post_filter_beta))
        elif path == "dsp.deepfilter_enabled":
            new_enabled = bool(value)
            new_model = self._model_name
            new_atten = self._atten_lim_db
            new_beta = self._post_filter_beta
        elif path == "dsp.deepfilter.model_name":
            new_enabled = self.enabled
            new_model = str(value)
            new_atten = self._atten_lim_db
            new_beta = self._post_filter_beta
        elif path == "dsp.deepfilter.atten_lim_db":
            new_enabled = self.enabled
            new_model = self._model_name
            new_atten = float(value)
            new_beta = self._post_filter_beta
        elif path == "dsp.deepfilter.post_filter_beta":
            new_enabled = self.enabled
            new_model = self._model_name
            new_atten = self._atten_lim_db
            new_beta = float(value)
        else:
            return

        model_changed = new_model != self._model_name
        if model_changed:
            self._model_name = new_model
            self._free_state()
            self._is_ready = False
            if new_enabled:
                self.trigger_prepare()

        if new_enabled and not self.is_ready:
            self.trigger_prepare()

        if new_enabled != self.enabled:
            if new_enabled:
                self._reset_pending = True
            self.enabled = new_enabled

        if new_atten != self._atten_lim_db:
            self._atten_lim_db = new_atten
            if self.is_ready and self._state and self._lib:
                try:
                    self._lib.df_set_atten_lim(self._state, ctypes.c_float(self._atten_lim_db))
                except Exception:
                    pass

        if new_beta != self._post_filter_beta:
            self._post_filter_beta = new_beta
            if self.is_ready and self._state and self._lib:
                try:
                    self._lib.df_set_post_filter_beta(self._state, ctypes.c_float(self._post_filter_beta))
                except Exception:
                    pass

    def reset(self) -> None:
        if not self.is_ready or self._lib is None or not self._state:
            return
        if self._pcm_in is not None:
            self._pcm_in.fill(0.0)
        if self._pcm_out is not None:
            self._pcm_out.fill(0.0)
        self._sync_state_parameters()

    def release(self) -> None:
        self._free_state()
        self._lib = None
        self._pcm_in = None
        self._pcm_out = None
        self._ptr_in = None
        self._ptr_out = None
        self._is_ready = False

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass

    def _free_state(self) -> None:
        state, self._state = self._state, None
        if state and self._lib:
            try:
                self._lib.df_free(state)
            except Exception:
                pass
