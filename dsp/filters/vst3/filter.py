"""VST3 DSP filter node with pre-allocated buffers and zero-allocation execution."""

from __future__ import annotations

from typing import Any

import numpy as np

from dsp.base_filter import PreallocatedFrameFilter
from dsp.filters.vst3.manager import VST3Manager, release_plugin
from utils.logger import get_logger

_AUTO_MUTE_PEAK_LINEAR: float = 10.0


def blend_dry_wet(
    dry: np.ndarray,
    wet: np.ndarray,
    dry_wet: float,
    out: np.ndarray,
    scratch: np.ndarray,
) -> np.ndarray:
    """In-place dry/wet blend: out = dry * (1 - dry_wet) + wet * dry_wet.

    Performs zero heap allocations on Tier-2.
    """
    if dry_wet <= 0.0:
        np.copyto(out, dry)
    elif dry_wet >= 1.0:
        np.copyto(out, wet)
    else:
        np.multiply(wet, dry_wet, out=scratch)
        np.multiply(dry, 1.0 - dry_wet, out=out)
        np.add(out, scratch, out=out)
    return out


class VST3Runtime:
    """Runtime representation of an active VST3 plugin instance."""

    def __init__(
        self,
        plugin: Any = None,
        latency_samples: int = 0,
        sample_rate: float = 48000.0,
        channels: int = 2,
        frame_samples: int = 480,
    ) -> None:
        self.plugin = plugin
        self.latency_samples = latency_samples
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_samples = frame_samples
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)

    def reset(self) -> None:
        if self.plugin is not None and hasattr(self.plugin, "reset"):
            try:  # noqa: SIM105
                self.plugin.reset()
            except (RuntimeError, ValueError, OSError):
                pass

    def close(self) -> None:
        if self.plugin is not None:
            plug, self.plugin = self.plugin, None
            release_plugin(plug)

    def process(self, frame: np.ndarray, out: np.ndarray) -> bool:
        """Process frame via plugin into out buffer with zero real-time heap allocations.

        Returns True on success, False if processing fails or output shape mismatches.
        """
        if self.plugin is None:
            return False

        frame_in = frame[:, np.newaxis] if frame.ndim == 1 else frame

        if frame_in.shape[0] != self.frame_samples:
            return False

        if frame_in.shape[1] == self.channels:
            np.copyto(self._plugin_input, frame_in.T)
        elif self.channels == 2 and frame_in.shape[1] == 1:
            np.copyto(self._plugin_input[0], frame_in[:, 0])
            np.copyto(self._plugin_input[1], frame_in[:, 0])
        elif self.channels == 1 and frame_in.shape[1] > 1:
            np.copyto(self._plugin_input[0], frame_in[:, 0])
        else:
            return False

        try:
            wet = self.plugin.process(
                self._plugin_input,
                self.sample_rate,
                reset=False,
            )
        except Exception:
            return False

        if wet is None:
            return False

        if wet.ndim == 1:
            wet = wet[np.newaxis, :]
        wet_out = wet.T

        if wet_out.shape[0] != out.shape[0]:
            return False

        if wet_out.shape == out.shape:
            np.copyto(out, wet_out)
        elif out.shape[1] == 1 and wet_out.shape[1] >= 1:
            np.copyto(out[:, 0], wet_out[:, 0])
        elif out.shape[1] == 2 and wet_out.shape[1] == 1:
            np.copyto(out[:, 0], wet_out[:, 0])
            np.copyto(out[:, 1], wet_out[:, 0])
        else:
            return False

        return True


class VST3Filter(PreallocatedFrameFilter):
    """Hosts an individual VST3 audio plugin on canonical frames.

    Complies strictly with the Tier-2 zero-allocation invariant (§1.1, §7.4):
    - All temporary and processing buffers are pre-allocated at construction.
    - Parameter mutations occur outside the audio thread via atomic single-writer updates.
    - Standard 1-frame crossfade when toggling active/bypass states.
    - When bypassed or without runtime, performs bit-exact identity pass-through.
    """

    filter_key: str = "vst3"

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict[str, Any] | None = None,
        filter_key: str = "vst3",
        channel: int = 0,
        vst3_manager: VST3Manager | None = None,
    ) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self.filter_key = filter_key
        self.channel = channel
        self._vst3_manager = vst3_manager
        self._logger = get_logger(__name__)

        settings = settings or {}
        raw_path = settings.get("path")
        self.path: str = str(raw_path) if raw_path is not None else ""
        self.dry_wet: float = float(np.clip(float(settings.get("dry_wet", 1.0)), 0.0, 1.0))
        params = settings.get("parameters")
        self.parameters: dict[str, Any] = dict(params) if isinstance(params, dict) else {}
        self.enabled: bool = bool(settings.get("enabled", False))

        # Pre-allocated arrays for zero-allocation Tier-2 execution
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)

        if self._vst3_manager is not None:
            self._vst3_manager.register_filter(self.filter_key, self.channel, self)

        if self.enabled and self.path:
            self.request_prepare()

    @property
    def latency_samples(self) -> int:
        """Reported plugin latency in audio samples."""
        rt = self._rt
        if isinstance(rt, VST3Runtime):
            return rt.latency_samples
        return 0

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_prep = False
        updated_params: dict[str, Any] = {}
        if "dry_wet" in params:
            self.dry_wet = float(np.clip(float(params["dry_wet"]), 0.0, 1.0))
        if "parameters" in params and isinstance(params["parameters"], dict):
            self.parameters = dict(params["parameters"])
            updated_params.update(self.parameters)
        for key, val in params.items():
            if key.startswith("parameters."):
                p_name = key[len("parameters.") :]
                if p_name:
                    self.parameters[p_name] = val
                    updated_params[p_name] = val
        if "path" in params:
            new_path = str(params["path"]) if params["path"] is not None else ""
            if new_path != self.path:
                self.path = new_path
                needs_prep = True

        if needs_prep:
            self._invalidate_prepared_state()
        elif updated_params and self.channel == 0 and self._vst3_manager is not None:
            self._vst3_manager.update_instance_parameters(self.filter_key, updated_params)

    def _build_runtime(self, gen: int) -> VST3Runtime | None:
        if not self.path:
            return None

        if self._vst3_manager is None:
            raise RuntimeError("VST3Manager is required to load VST3 plugins.")

        plugin = self._vst3_manager.get_or_load_plugin(
            instance_id=self.filter_key,
            path=self.path,
            channel=self.channel,
            sample_rate=self.sample_rate,
            frame_samples=self.frame_samples,
            parameter_values=self.parameters,
        )

        latency = getattr(plugin, "reported_latency_samples", 0) if plugin else 0
        return VST3Runtime(
            plugin=plugin,
            latency_samples=latency,
            sample_rate=float(self.sample_rate),
            channels=self.channels,
            frame_samples=self.frame_samples,
        )

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, VST3Runtime):
            if self._vst3_manager is not None:
                plug, rt.plugin = rt.plugin, None
                if plug is not None:
                    self._vst3_manager.release_channel_plugin(self.filter_key, self.channel, plug)
            else:
                rt.close()

    def _handle_active_reset(self, rt: Any) -> None:
        if isinstance(rt, VST3Runtime):
            rt.reset()
        self._blend_scratch.fill(0.0)

    def _process_active(
        self,
        rt: Any,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        matrix, mono = self._matrix(frame)
        if not rt.process(matrix, self._output):
            self._enter_error_state()
            return frame, None

        max_val = float(np.max(self._output))
        min_val = float(np.min(self._output))
        if max_val > _AUTO_MUTE_PEAK_LINEAR or min_val < -_AUTO_MUTE_PEAK_LINEAR or not (np.isfinite(max_val) and np.isfinite(min_val)):
            # Auto-mute excessive or non-finite plugin output by returning zeroed output buffer
            self._output.fill(0.0)
            return self._result(mono, sanitize=False), 0.0

        if self.dry_wet < 1.0:
            blend_dry_wet(
                matrix,
                self._output,
                self.dry_wet,
                self._output,
                self._blend_scratch,
            )

        out = self._result(mono, sanitize=True)
        activity = float(max(abs(np.max(out)), abs(np.min(out))))
        return out, activity


__all__ = [
    "VST3Filter",
    "VST3Runtime",
    "blend_dry_wet",
]
