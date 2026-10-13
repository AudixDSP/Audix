"""VST3 host DSP filter node with pre-allocated buffers and zero-allocation execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from dsp.base_filter import PreallocatedFrameFilter
from utils.logger import get_logger


@dataclass(frozen=True)
class VST3PluginInstance:
    """Immutable metadata and native reference for an active VST3 plugin slot."""
    plugin_id: str
    path: str
    name: str
    enabled: bool = True
    dry_wet: float = 1.0
    plugin: Any = None
    reported_latency: int = 0


class VST3HostFilter(PreallocatedFrameFilter):
    """Hosts an ordered chain of VST3 audio plugins on canonical frames.

    Complies strictly with the Tier-2 zero-allocation invariant (§1.1, §7.4):
    - All temporary and processing buffers are pre-allocated at construction.
    - Parameter and plugin chain updates occur via lock-free atomic reference
      swaps (Copy-On-Write) prepared outside the audio thread.
    - When bypassed or empty, performs bit-exact identity pass-through.
    """

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict | None = None,
    ) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._logger = get_logger(__name__)

        # Configuration scalars
        cfg = settings or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.dry_wet = float(np.clip(cfg.get("dry_wet", 1.0), 0.0, 1.0))

        # Pre-allocated arrays for zero-allocation Tier-2 execution
        # _output is (frame_samples, channels) allocated in super().__init__
        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)

        # Atomic reference to immutable sequence of VST3PluginInstance (COW)
        self._plugins: tuple[VST3PluginInstance, ...] = ()
        self._is_ready = True

    @property
    def plugins(self) -> tuple[VST3PluginInstance, ...]:
        return self._plugins

    def set_plugins(self, plugins: Sequence[VST3PluginInstance]) -> None:
        """Atomically swap the active plugin chain from control context."""
        self._plugins = tuple(plugins)
        self._reset_pending = True

    def process(
        self, frame: np.ndarray, far_end_ref: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        if self._reset_pending and self.is_ready:
            self._reset_pending = False
            self.reset()

        matrix, mono = self._matrix(frame)
        active_chain = self._plugins

        # Bit-exact identity pass-through when disabled or no plugins loaded (§7.4)
        if not self.enabled or not active_chain:
            np.copyto(self._output, matrix)
            return self._result(mono, sanitize=False), 0.0

        # Save dry input for master and per-plugin dry/wet blending
        np.copyto(self._dry_buffer, matrix)
        np.copyto(self._output, matrix)

        any_processed = False
        for item in active_chain:
            if not item.enabled or item.plugin is None:
                continue

            # Copy current stage output into plugin input layout (channels, samples)
            np.copyto(self._plugin_input, self._output.T)

            try:
                # Continuous streaming requires reset=False to maintain phase and delay lines
                proc = item.plugin.process(
                    self._plugin_input,
                    self.sample_rate,
                    reset=False,
                )

                if proc is not None:
                    # Adapt output channel count if plugin matches input channels
                    if proc.shape == self._plugin_input.shape:
                        if item.dry_wet < 1.0:
                            # In-place per-plugin dry/wet blending
                            # _blend_scratch = processed * wet
                            np.multiply(proc.T, item.dry_wet, out=self._blend_scratch)
                            # _output = current_dry * (1 - wet)
                            np.multiply(self._output, 1.0 - item.dry_wet, out=self._output)
                            # _output = _output + _blend_scratch
                            np.add(self._output, self._blend_scratch, out=self._output)
                        else:
                            np.copyto(self._output, proc.T)
                        any_processed = True
                    elif proc.ndim == 2:
                        # Channel mismatch adapter (e.g. plugin emitted stereo for mono pipeline)
                        if self.channels == 1 and proc.shape[0] >= 1:
                            sub = proc[0:1, :].T
                            if item.dry_wet < 1.0:
                                np.multiply(sub, item.dry_wet, out=self._blend_scratch)
                                np.multiply(self._output, 1.0 - item.dry_wet, out=self._output)
                                np.add(self._output, self._blend_scratch, out=self._output)
                            else:
                                np.copyto(self._output, sub)
                            any_processed = True

            except Exception:
                # Per §7.4: third-party plugin misbehavior must never stall or crash Tier-2
                pass

        if not any_processed:
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        # Master Dry/Wet blend
        if self.dry_wet <= 0.0:
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0
        elif self.dry_wet < 1.0:
            # _output = _output * master_wet + _dry_buffer * (1 - master_wet)
            np.multiply(self._output, self.dry_wet, out=self._output)
            np.multiply(self._dry_buffer, 1.0 - self.dry_wet, out=self._blend_scratch)
            np.add(self._output, self._blend_scratch, out=self._output)

        return self._result(mono, sanitize=True), 0.0

    def reset(self) -> None:
        """Idempotently clear internal filter delay lines and plugin states (§7.3)."""
        for item in self._plugins:
            if item.plugin is not None and hasattr(item.plugin, "reset"):
                try:
                    item.plugin.reset()
                except Exception:
                    pass
        self._dry_buffer.fill(0.0)
        self._plugin_input.fill(0.0)
        self._blend_scratch.fill(0.0)
        self._output.fill(0.0)

    def release(self) -> None:
        """Release allocated resources during pipeline teardown (§7.3)."""
        for item in self._plugins:
            if item.plugin is not None and hasattr(item.plugin, "release"):
                try:
                    item.plugin.release()
                except Exception:
                    pass
        self._plugins = ()

    def configure(self, path: str, value) -> None:
        """Apply a non-real-time parameter mutation in O(1) lock-free time (§7.3)."""
        old_enabled = self.enabled
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "vst3" in value["dsp"]:
                vst_cfg = value["dsp"]["vst3"]
                if "enabled" in vst_cfg:
                    self.enabled = bool(vst_cfg["enabled"])
                if "dry_wet" in vst_cfg:
                    self.dry_wet = float(np.clip(vst_cfg["dry_wet"], 0.0, 1.0))
        elif path == "dsp.vst3.enabled":
            self.enabled = bool(value)
        elif path == "dsp.vst3.dry_wet":
            self.dry_wet = float(np.clip(value, 0.0, 1.0))
        elif path == "dsp.vst3":
            if isinstance(value, dict):
                if "enabled" in value:
                    self.enabled = bool(value["enabled"])
                if "dry_wet" in value:
                    self.dry_wet = float(np.clip(value["dry_wet"], 0.0, 1.0))

        if self.enabled != old_enabled:
            if self.enabled:
                self._reset_pending = True

    def warm_up(self) -> None:
        """Warm up execution kernels outside the audio thread (§7.4)."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        np.copyto(self._output, dummy)
        np.copyto(self._dry_buffer, dummy)
        np.copyto(self._plugin_input, dummy.T)
        np.copyto(self._blend_scratch, dummy)
