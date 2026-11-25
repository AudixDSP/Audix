"""WebRTC Noise Suppression (NS) filter node conforming to unified lifecycle."""

from __future__ import annotations

from typing import Any

from dsp.filters.webrtc_apm import (
    WapConfig,
    WapNoiseSuppressionLevel,
    WebRTCAPMBinding,
    WebRTCAPMFilter,
)

_LEVEL_MAP = {
    "low": WapNoiseSuppressionLevel.Low,
    "moderate": WapNoiseSuppressionLevel.Moderate,
    "high": WapNoiseSuppressionLevel.High,
    "very_high": WapNoiseSuppressionLevel.VeryHigh,
    0: WapNoiseSuppressionLevel.Low,
    1: WapNoiseSuppressionLevel.Moderate,
    2: WapNoiseSuppressionLevel.High,
    3: WapNoiseSuppressionLevel.VeryHigh,
}


class WebRTCNoiseSuppressionFilter(WebRTCAPMFilter):
    """WebRTC Spectral Noise Suppression filter.

    Operates in canonical 48000 Hz 10 ms frames (480 samples).
    Provides classic multi-band spectral suppression with zero allocations on Tier-2.
    """

    filter_key: str = "webrtc_ns"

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
        lvl = settings["level"]
        self._level = _LEVEL_MAP[str(lvl).lower() if isinstance(lvl, str) else lvl]
        self._analyze_linear_aec = bool(settings["analyze_linear_aec"])

        if self.enabled:
            self.request_prepare()

    @property
    def level(self) -> int:
        return self._level

    def _build_wap_config(self, binding: WebRTCAPMBinding) -> WapConfig:
        cfg = binding.wap_config_default()
        cfg.noise_suppression_enabled = True
        cfg.noise_suppression_level = self._level
        cfg.noise_suppression_analyze_linear_aec_output_when_available = self._analyze_linear_aec
        return cfg

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_reprepare = False
        if "level" in params:
            lvl = params["level"]
            new_level = _LEVEL_MAP.get(str(lvl).lower() if isinstance(lvl, str) else lvl, self._level)
            if new_level != self._level:
                self._level = new_level
                needs_reprepare = True

        if "analyze_linear_aec" in params:
            new_aec = bool(params["analyze_linear_aec"])
            if new_aec != self._analyze_linear_aec:
                self._analyze_linear_aec = new_aec
                needs_reprepare = True

        if needs_reprepare:
            self._spare_mgr.invalidate(self._destroy_runtime)
            self.request_prepare(force=True)
