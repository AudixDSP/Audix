"""VST3 DSP filter node with pre-allocated buffers and zero-allocation execution."""

from __future__ import annotations

from typing import Any

import numpy as np

from dsp.base_filter import PreallocatedFrameFilter
from dsp.filters.vst3.manager import (
    VST3Manager,
    _get_pedalboard,
    get_bundled_vst3_dir,
    get_user_vst3_dir,
    get_vst3_search_paths,
    import_vst3,
    is_bundled_vst3,
    is_user_vst3,
    release_plugin,
    resolve_vst3_path,
    sanitize_vst3_name,
    scan_standard_paths,
    validate_vst3_path,
)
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
            try:
                self.plugin.reset()
            except (RuntimeError, ValueError, OSError):
                pass

    def close(self) -> None:
        if self.plugin is not None:
            release_plugin(self.plugin)

    def process(self, frame: np.ndarray, out: np.ndarray) -> bool:
        """Process frame via plugin into out buffer with zero real-time heap allocations.

        Returns True on success, False if processing fails or output shape mismatches.
        """
        if self.plugin is None:
            return False

        if frame.ndim == 1:
            frame_in = frame[:, np.newaxis]
        else:
            frame_in = frame

        if frame_in.shape[0] != self.frame_samples:
            return False

        if self._plugin_input.shape != (self.channels, self.frame_samples):
            self._plugin_input = np.empty((self.channels, self.frame_samples), dtype=np.float32)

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
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict | None = None,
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
        self._last_log_time = 0.0

        settings = settings or {}
        self.path: str = str(settings.get("path", ""))
        self.dry_wet: float = float(np.clip(float(settings.get("dry_wet", 1.0)), 0.0, 1.0))
        params = settings.get("parameters")
        self.parameters: dict[str, Any] = dict(params) if isinstance(params, dict) else {}
        self.enabled: bool = bool(settings.get("enabled", False))

        # Pre-allocated arrays for zero-allocation Tier-2 execution
        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)

        if self._vst3_manager is not None and hasattr(self._vst3_manager, "register_filter"):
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

    @latency_samples.setter
    def latency_samples(self, value: int) -> None:
        pass

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_prep = False
        if "dry_wet" in params:
            self.dry_wet = float(np.clip(float(params["dry_wet"]), 0.0, 1.0))
        if "parameters" in params and isinstance(params["parameters"], dict):
            self.parameters = dict(params["parameters"])
        if "path" in params:
            new_path = str(params["path"]) if params["path"] is not None else ""
            if new_path != self.path:
                self.path = new_path
                needs_prep = True

        if needs_prep and self.enabled:
            self.request_prepare(force=True)

    def _build_runtime(self, gen: int) -> VST3Runtime | None:
        if not self.path:
            return None

        plugin = None
        if self._vst3_manager is not None:
            plugin = self._vst3_manager.get_or_load_plugin(
                instance_id=self.filter_key,
                path=self.path,
                channel=self.channel,
                sample_rate=self.sample_rate,
                frame_samples=self.frame_samples,
                parameter_values=self.parameters,
            )
        else:
            pb = _get_pedalboard()
            if pb is None:
                raise RuntimeError("Pedalboard package is not installed.")
            resolved = resolve_vst3_path(self.path)
            if resolved is None or not resolved.exists():
                raise FileNotFoundError(f"VST3 plugin not found: {self.path}")
            plugin = pb.load_plugin(str(resolved), parameter_values=self.parameters or None)
            prime_buf = np.zeros((2, self.frame_samples), dtype=np.float32)
            try:
                plugin.process(prime_buf, float(self.sample_rate), reset=False)
                if hasattr(plugin, "reset"):
                    plugin.reset()
            except Exception as exc:
                self._logger.debug("Plugin prime warning: %s", exc)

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
                self._vst3_manager.release_channel_plugin(self.filter_key, self.channel, rt.plugin)
            else:
                rt.close()

    def _handle_active_reset(self, rt: Any) -> None:
        if isinstance(rt, VST3Runtime):
            rt.reset()
        self._dry_buffer.fill(0.0)
        self._plugin_input.fill(0.0)
        self._blend_scratch.fill(0.0)

    def _process_active(
        self,
        rt: Any,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        if not rt.process(frame, self._output):
            self._enter_error_state(-1)
            return frame, None

        max_val = float(np.max(self._output))
        min_val = float(np.min(self._output))
        if max_val > _AUTO_MUTE_PEAK_LINEAR or min_val < -_AUTO_MUTE_PEAK_LINEAR or not (np.isfinite(max_val) and np.isfinite(min_val)):
            # Auto-mute excessive or non-finite plugin output by returning zeroed output buffer
            self._output.fill(0.0)
            self._error_code = -2
            if frame.ndim == 1 and self._output.ndim == 2:
                return self._output[:, 0], 0.0
            return self._output, 0.0

        if self.dry_wet < 1.0:
            frame_in = frame[:, np.newaxis] if frame.ndim == 1 else frame
            blend_dry_wet(
                frame_in,
                self._output,
                self.dry_wet,
                self._output,
                self._blend_scratch,
            )

        activity = max(abs(max_val), abs(min_val))
        if frame.ndim == 1 and self._output.ndim == 2:
            return self._output[:, 0], activity
        return self._output, activity


__all__ = [
    "VST3Filter",
    "VST3Manager",
    "VST3Runtime",
    "blend_dry_wet",
    "get_bundled_vst3_dir",
    "get_user_vst3_dir",
    "get_vst3_search_paths",
    "import_vst3",
    "is_bundled_vst3",
    "is_user_vst3",
    "release_plugin",
    "resolve_vst3_path",
    "sanitize_vst3_name",
    "scan_standard_paths",
    "validate_vst3_path",
]
