"""Voice Isolation (Streaming TSE) DSP filter node."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from dsp.base_filter import PreallocatedFrameFilter
from dsp.filters.voice_isolation.backends import TSEIsolationBackend
from dsp.filters.voice_isolation.enrollment import VoiceprintProfile, VoiceprintStore
from utils.constants import CANONICAL_FRAME_SAMPLES, CANONICAL_SAMPLE_RATE
from utils.paths import bundled_models_dir, user_models_dir

_DEFAULT_TSE_MODEL = "chunk_int8.onnx"


def _voice_isolation_model_dirs() -> tuple[Path, Path]:
    return (user_models_dir() / "voice_isolation", bundled_models_dir() / "voice_isolation")


def discover_voice_isolation_models() -> list[str]:
    """Return sorted, deduplicated stems of ONNX models across user and bundled directories.

    Side-effect free when the directories do not exist.
    """
    found: set[str] = set()
    for model_dir in _voice_isolation_model_dirs():
        if not model_dir.is_dir():
            continue
        for entry in model_dir.iterdir():
            if entry.is_file() and entry.suffix.lower() == ".onnx":
                found.add(entry.stem)
    return sorted(found)


def resolve_voice_isolation_model_path(
    model_name: str = "",
    model_path_override: str = "",
) -> Path:
    """Resolve TSE ONNX model path from override, model name, or default."""
    override = model_path_override.strip()
    if override:
        return Path(override)

    search_dirs = _voice_isolation_model_dirs()
    name = model_name.strip()
    if name:
        filename = name if name.lower().endswith(".onnx") else f"{name}.onnx"
        for model_dir in search_dirs:
            candidate = model_dir / filename
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"Voice Isolation ONNX model '{name}' not found in {search_dirs[0]} or {search_dirs[1]}."
        )

    default_stem = Path(_DEFAULT_TSE_MODEL).stem
    discovered = discover_voice_isolation_models()
    if discovered:
        target_stem = default_stem if default_stem in discovered else discovered[0]
        for model_dir in search_dirs:
            candidate = model_dir / f"{target_stem}.onnx"
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"No Voice Isolation ONNX models found in {search_dirs[0]} or {search_dirs[1]}."
    )


class VoiceIsolationTSEFilter(PreallocatedFrameFilter):
    """Streaming Target Speaker Extraction (TSE) ONNX filter."""

    filter_key: str = "voice_isolation_tse"

    def __init__(
        self,
        frame_samples: int = CANONICAL_FRAME_SAMPLES,
        channels: int = 1,
        sample_rate: int = CANONICAL_SAMPLE_RATE,
        settings: dict[str, Any] | None = None,
        *,
        store: VoiceprintStore | None = None,
        tse_runner: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        super().__init__(frame_samples=frame_samples, channels=channels)
        self.sample_rate = int(sample_rate)
        self._store = store if store is not None else VoiceprintStore()
        self._tse_runner = tse_runner

        cfg = settings or {}
        self.enabled = bool(cfg.get("enabled", False))
        self._profile_name = str(cfg.get("profile_name", "")).strip()
        self._model_name = str(cfg.get("model_name", "")).strip()
        self._model_path = str(cfg.get("model_path", "")).strip()

        # Pre-allocated mono scratch buffers for Tier-2 zero-allocation processing
        self._mono_in = np.zeros(self.frame_samples, dtype=np.float32)
        self._mono_out = np.zeros(self.frame_samples, dtype=np.float32)

        if self.enabled:
            self.request_prepare()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def latency_samples(self) -> int:
        rt = self._rt
        if isinstance(rt, TSEIsolationBackend):
            return rt.latency_samples
        return 0

    def _resolve_profile(self) -> VoiceprintProfile:
        profile_name = self._profile_name
        if not profile_name:
            raise ValueError("Voiceprint profile_name is not configured.")

        profile = self._store.get_profile(profile_name)
        if profile is None:
            raise FileNotFoundError(f"Voiceprint profile '{profile_name}' not found in {self._store.root_dir}.")
        return profile

    def _build_runtime(self, gen: int) -> TSEIsolationBackend:
        del gen
        profile = self._resolve_profile()
        reference_16k = self._store.load_reference_audio(profile)
        if self._tse_runner is not None:
            return TSEIsolationBackend(
                reference_16k=reference_16k,
                model_path=None,
                model_runner=self._tse_runner,
                frame_samples=self.frame_samples,
            )

        model_path = resolve_voice_isolation_model_path(self._model_name, self._model_path)
        return TSEIsolationBackend(
            reference_16k=reference_16k,
            model_path=model_path,
            model_runner=None,
            frame_samples=self.frame_samples,
        )

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        rebuild = False
        if "profile_name" in params:
            new_profile = str(params["profile_name"]).strip()
            if new_profile != self._profile_name:
                self._profile_name = new_profile
                rebuild = True

        if "model_name" in params:
            new_model_name = str(params["model_name"]).strip()
            if new_model_name != self._model_name:
                self._model_name = new_model_name
                rebuild = True

        if "model_path" in params:
            new_model_path = str(params["model_path"]).strip()
            if new_model_path != self._model_path:
                self._model_path = new_model_path
                rebuild = True

        if rebuild:
            self._invalidate_prepared_state()

    def _process_active(
        self,
        rt: Any,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        del far_end_ref
        matrix, mono = self._matrix(frame)

        if self.channels == 1:
            np.copyto(self._mono_in, matrix[:, 0])
        else:
            np.mean(matrix, axis=1, out=self._mono_in)
        np.nan_to_num(self._mono_in, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        rt.process_frame(self._mono_in, self._mono_out)

        for ch in range(self.channels):
            np.copyto(self._output[:, ch], self._mono_out)

        return self._result(mono), None
