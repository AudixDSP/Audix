"""Ctypes bindings and ABI verification for the native C99 ``audix_dsp.dll`` library."""

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass
from typing import Any

from dsp.native_lib import load_native_library

EXPECTED_AUDIX_DSP_ABI_VERSION: int = 1
_FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
_INT32_PTR = ctypes.POINTER(ctypes.c_int32)

_BINDINGS_LOCK = threading.Lock()
_CACHED_BINDINGS: AudixDspBindings | None = None


@dataclass(frozen=True)
class AudixDspBindings:
    """Typed ctypes function bindings for ``audix_dsp.dll`` (ABI v1)."""

    dll: ctypes.CDLL
    agc_process: Any
    compressor_process: Any
    deesser_process: Any
    highpass_process: Any
    limiter_process: Any
    noise_gate_process: Any
    transient_removal_process: Any


def _configure_bindings(dll: ctypes.CDLL) -> AudixDspBindings:
    abi_fn = dll.audix_dsp_abi_version
    abi_fn.argtypes = []
    abi_fn.restype = ctypes.c_int32
    abi_version = int(abi_fn())
    if abi_version != EXPECTED_AUDIX_DSP_ABI_VERSION:
        raise RuntimeError(
            f"Unsupported audix_dsp.dll ABI version {abi_version} "
            f"(expected {EXPECTED_AUDIX_DSP_ABI_VERSION})"
        )

    agc_fn = dll.audix_agc_process
    agc_fn.argtypes = [
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    agc_fn.restype = None

    compressor_fn = dll.audix_compressor_process
    compressor_fn.argtypes = [
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    compressor_fn.restype = None

    deesser_fn = dll.audix_deesser_process
    deesser_fn.argtypes = [
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    deesser_fn.restype = None

    highpass_fn = dll.audix_highpass_process
    highpass_fn.argtypes = [
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    highpass_fn.restype = None

    limiter_fn = dll.audix_limiter_process
    limiter_fn.argtypes = [
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
    ]
    limiter_fn.restype = None

    noise_gate_fn = dll.audix_noise_gate_process
    noise_gate_fn.argtypes = [
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _INT32_PTR,
        _FLOAT_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_float,
    ]
    noise_gate_fn.restype = None

    transient_fn = dll.audix_transient_removal_process
    transient_fn.argtypes = [
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        _FLOAT_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    transient_fn.restype = None

    return AudixDspBindings(
        dll=dll,
        agc_process=agc_fn,
        compressor_process=compressor_fn,
        deesser_process=deesser_fn,
        highpass_process=highpass_fn,
        limiter_process=limiter_fn,
        noise_gate_process=noise_gate_fn,
        transient_removal_process=transient_fn,
    )


def load_audix_dsp_bindings() -> AudixDspBindings:
    """Lazily load and cache verified ``audix_dsp.dll`` bindings off the audio thread."""
    global _CACHED_BINDINGS
    if _CACHED_BINDINGS is not None:
        return _CACHED_BINDINGS
    with _BINDINGS_LOCK:
        if _CACHED_BINDINGS is None:
            dll = load_native_library("audix_dsp")
            _CACHED_BINDINGS = _configure_bindings(dll)
        return _CACHED_BINDINGS
