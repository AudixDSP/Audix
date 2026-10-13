"""DeepFilterNet noise suppression — native libDF ctypes binding.

Implements the :class:`BaseFilter` lifecycle contract (§7.3) using ``df.dll``
via ``ctypes``.  All steady-state allocations are performed during
``_ensure_loaded()`` so that ``process()`` is zero-allocation and fully
lock-free (§7.4).

Model discovery
---------------
:func:`discover_models` scans ``assets/models/`` for ``*.tar.gz`` files whose
stem starts with ``DeepFilterNet``.  Only files that physically exist on disk
are returned, which drives the dynamic dropdown in the UI card.

Lazy initialisation (§10)
--------------------------
The DLL and the DF model are loaded only when the filter is first *enabled*,
either at construction time (if ``enabled=True``) or when ``configure()``
transitions ``enabled`` from ``False`` to ``True``.  A disabled filter never
touches the DLL.

Reset semantics (§7.3 — single reset operation)
-----------------------------------------------
``reset()`` tears down and recreates the ``DFState`` via ``df_free`` /
``df_create``.  This clears all GRU hidden states accumulated by the DNN while
keeping the DLL handle and pre-allocated I/O buffers intact.

Non-canonical window (§7.3.1)
------------------------------
``df_process_frame`` consumes and emits exactly one frame of
``df_get_frame_length()`` samples.  For DeepFilterNet3-LL this equals the
canonical 480-sample frame, so no accumulation buffer is needed.  For the
standard model the library's internal look-ahead is handled entirely inside
the native code; the Python layer still exchanges exactly 480 samples per
``process()`` call, satisfying the pipeline stride contract.
"""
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

# ── Public helpers ────────────────────────────────────────────────────────────


def discover_models() -> list[str]:
    """Return display names of DeepFilterNet models present in ``assets/models/``.

    Each returned name is a bare stem (e.g. ``"DeepFilterNet3-LL"``) that can
    be passed back to :class:`DeepFilterNet` via the ``model_name`` parameter.
    Only ``.tar.gz`` files that physically exist on disk are included.
    """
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
    """Return the absolute path to the model archive, or ``None`` if not found."""
    models_dir = bundled_root() / _MODELS_SUBDIR
    candidate = models_dir / f"{model_name}.tar.gz"
    return candidate if candidate.is_file() else None


# ── Filter implementation ─────────────────────────────────────────────────────


class DeepFilterNet(BaseFilter):
    """Wrapper for the native DeepFilterNet library (``df.dll``) via ctypes.

    Parameters
    ----------
    frame_samples:
        Canonical frame length in samples (480 at 48 kHz / 10 ms).
    enabled:
        Whether to activate on construction.  When ``False`` the DLL is not
        loaded until the user explicitly enables the filter.
    model_name:
        Stem of the model archive under ``assets/models/``, e.g.
        ``"DeepFilterNet3-LL"`` (default) or ``"DeepFilterNet3"``.
    atten_lim_db:
        Attenuation limit in dB (passed to ``df_create`` and tunable at
        runtime via ``configure``).
    post_filter_beta:
        Post-filter beta.  ``0.0`` disables the post-filter; suitable range is
        ``0.0`` – ``0.05``.
    """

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

        # Lazy-loaded state (None until _ensure_loaded is called)
        self._loaded = False
        self._lib: ctypes.CDLL | None = None
        self._state: ctypes.c_void_p | None = None

        # Pre-allocated I/O buffers (populated by _ensure_loaded)
        self._pcm_in: np.ndarray | None = None
        self._pcm_out: np.ndarray | None = None
        self._ptr_in: ctypes.POINTER | None = None  # type: ignore[type-arg]
        self._ptr_out: ctypes.POINTER | None = None  # type: ignore[type-arg]

        if self.enabled:
            self._ensure_loaded()

    # ── Lazy initialisation ───────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """Load the DLL and create a DF state instance (idempotent)."""
        if self._loaded:
            return
        self._load_library()
        self._state = self._create_state()
        if not self._state:
            raise RuntimeError(
                f"DeepFilterNet: df_create returned NULL for model '{self._model_name}'."
            )
        # Allocate I/O buffers once — never reallocated in process()
        self._pcm_in = np.zeros(self._frame_samples, dtype=np.float32)
        self._pcm_out = np.zeros(self._frame_samples, dtype=np.float32)
        self._ptr_in = self._pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._ptr_out = self._pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._loaded = True

        # Apply post-filter beta if non-zero (may have been set before load)
        if self._post_filter_beta != 0.0:
            try:
                self._lib.df_set_post_filter_beta(self._state, ctypes.c_float(self._post_filter_beta))
            except Exception:
                pass

    def _load_library(self) -> None:
        """Resolve and load ``df.dll`` / ``libdf.so`` based on the current OS."""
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

        # ── Bind C API (matching docs/c_api/deep_filter.h) ────────────────
        #   DFState *df_create(const char *path, float atten_lim, const char *log_level);
        lib.df_create.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.c_char_p]
        lib.df_create.restype = ctypes.c_void_p

        #   uintptr_t df_get_frame_length(DFState *st);
        lib.df_get_frame_length.argtypes = [ctypes.c_void_p]
        lib.df_get_frame_length.restype = ctypes.c_size_t

        #   float df_process_frame(DFState *st, float *input, float *output);
        lib.df_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.df_process_frame.restype = ctypes.c_float

        #   void df_set_atten_lim(DFState *st, float lim_db);
        lib.df_set_atten_lim.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.df_set_atten_lim.restype = None

        #   void df_set_post_filter_beta(DFState *st, float beta);
        lib.df_set_post_filter_beta.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.df_set_post_filter_beta.restype = None

        #   void df_free(DFState *model);
        lib.df_free.argtypes = [ctypes.c_void_p]
        lib.df_free.restype = None

        self._lib = lib

    def _create_state(self) -> ctypes.c_void_p | None:
        """Instantiate a fresh ``DFState`` from the currently selected model."""
        model_path = resolve_model_path(self._model_name)
        if model_path is None:
            raise FileNotFoundError(
                f"DeepFilterNet model archive not found: {self._model_name}.tar.gz "
                f"(looked in {bundled_root() / _MODELS_SUBDIR})"
            )
        path_bytes: bytes = os.fsencode(model_path)
        state = self._lib.df_create(
            path_bytes,
            ctypes.c_float(self._atten_lim_db),
            b"warn",  # log_level
        )
        return state or None

    # ── BaseFilter interface ──────────────────────────────────────────────────

    def process(self, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, float]:
        """Run one canonical frame through DeepFilterNet (zero-allocation path).

        When disabled or not loaded the input frame is returned bit-exactly
        (§7.4 bypass requirement).
        """
        if not self.enabled or not self._loaded or not self._state:
            return frame, 0.0

        # Copy input into pre-allocated buffer (no heap allocation)
        np.copyto(self._pcm_in, frame)

        try:
            snr = self._lib.df_process_frame(self._state, self._ptr_in, self._ptr_out)
        except Exception:
            # Native fault: output silence to avoid robotic-loop artefacts
            self._pcm_out.fill(0.0)
            snr = 0.0

        if not np.isfinite(float(snr)):
            snr = 0.0

        # Sanitize NaN/inf from native code before returning
        np.nan_to_num(self._pcm_out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self._pcm_out, float(snr)

    def configure(self, path: str, value) -> None:
        """Apply parameter updates published via the Copy-On-Write config path (§4.2)."""
        changed = False

        if path == "":
            # Full snapshot — extract the deepfilter sub-section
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

        # ── Handle model switch (requires full reload) ────────────────────
        model_changed = new_model != self._model_name
        if model_changed:
            self._model_name = new_model
            if self._loaded:
                # Release existing state so _ensure_loaded recreates it
                self._free_state()
                self._loaded = False
            changed = True

        # ── Handle enable/disable transitions ────────────────────────────
        if new_enabled and not self._loaded:
            try:
                self._ensure_loaded()
            except Exception as exc:
                get_logger(__name__).exception("DeepFilterNet lazy load failed: %s", exc)
                self.enabled = False
                return
            changed = True
        elif not new_enabled and self.enabled:
            changed = True

        if new_enabled != self.enabled:
            if new_enabled and self._loaded and self._state:
                self.reset()
            self.enabled = new_enabled

        # ── Hot-update attenuation limit in running state ─────────────────
        if new_atten != self._atten_lim_db:
            self._atten_lim_db = new_atten
            if self._loaded and self._state and self._lib:
                try:
                    self._lib.df_set_atten_lim(self._state, ctypes.c_float(self._atten_lim_db))
                except Exception:
                    pass

        # ── Hot-update post-filter beta in running state ──────────────────
        if new_beta != self._post_filter_beta:
            self._post_filter_beta = new_beta
            if self._loaded and self._state and self._lib:
                try:
                    self._lib.df_set_post_filter_beta(self._state, ctypes.c_float(self._post_filter_beta))
                except Exception:
                    pass

    def reset(self) -> None:
        """Idempotently clear all internal GRU hidden states (§7.3 — single reset).

        The DLL handle and pre-allocated I/O buffers are preserved; only the
        ``DFState`` (which carries the RNN hidden states) is torn down and
        recreated.
        """
        if not self._loaded or self._lib is None:
            return
        self._free_state()
        self._state = self._create_state()
        if not self._state:
            raise RuntimeError("DeepFilterNet reset failed: df_create returned NULL.")

    def release(self) -> None:
        """Release the native ``DFState`` during pipeline teardown (§7.3)."""
        if not self._loaded:
            return
        self._free_state()
        self._lib = None
        self._pcm_in = None
        self._pcm_out = None
        self._ptr_in = None
        self._ptr_out = None
        self._loaded = False

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _free_state(self) -> None:
        """Free the native ``DFState``, nullifying the handle pointer."""
        state, self._state = self._state, None
        if state and self._lib:
            try:
                self._lib.df_free(state)
            except Exception:
                pass
