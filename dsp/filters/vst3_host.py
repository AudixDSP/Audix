"""VST3 host DSP filter node with pre-allocated buffers and zero-allocation execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from dsp.base_filter import PreallocatedFrameFilter, FilterState
from utils.logger import get_logger


def release_plugin(plugin: Any) -> None:
    """Safely release an external native audio plugin instance (Pedalboard / VST3)."""
    if plugin is None:
        return
    for method_name in ("release", "close"):
        fn = getattr(plugin, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception as exc:
                logger = get_logger("dsp.vst3_host")
                logger.debug("Exception while releasing plugin %r: %s", plugin, exc)
            break


def blend_dry_wet(
    dry: np.ndarray,
    wet: np.ndarray,
    dry_wet: float,
    out: np.ndarray,
    scratch: np.ndarray,
) -> np.ndarray:
    """In-place dry/wet blend: out = dry * (1 - dry_wet) + wet * dry_wet.

    Performs zero heap allocations.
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

    def close(self) -> None:
        """Release underlying plugin instance."""
        if self.plugin is not None:
            release_plugin(self.plugin)


@dataclass(frozen=True)
class VST3HostRuntimeSnapshot:
    """Immutable snapshot of the active VST3 plugin chain."""
    plugins: tuple[VST3PluginInstance, ...] = ()

    def __len__(self) -> int:
        return len(self.plugins)

    def __iter__(self):
        return iter(self.plugins)

    def __getitem__(self, index: int) -> VST3PluginInstance:
        return self.plugins[index]

    def reset(self) -> None:
        for p in self.plugins:
            if p.plugin is not None and hasattr(p.plugin, "reset"):
                try:
                    p.plugin.reset()
                except Exception as exc:
                    logger = get_logger("dsp.vst3_host")
                    logger.debug("Plugin reset error: %s", exc)

    def close(self) -> None:
        for p in self.plugins:
            p.close()


class VST3HostFilter(PreallocatedFrameFilter):
    """Hosts an ordered chain of VST3 audio plugins on canonical frames.

    Complies strictly with the Tier-2 zero-allocation invariant (§1.1, §7.4):
    - All temporary and processing buffers are pre-allocated at construction.
    - Parameter and plugin chain updates occur via lock-free atomic reference
      swaps (Copy-On-Write) prepared outside the audio thread.
    - Standard 1-frame crossfade when toggling active/bypass states.
    - When bypassed or empty, performs bit-exact identity pass-through.
    """

    filter_key: str = "vst3"
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int = 48000,
        settings: dict | None = None,
    ) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self.filter_key = "vst3"
        self._logger = get_logger(__name__)

        # Configuration scalars
        settings = settings or {}
        self.enabled = bool(settings.get("enabled", False))
        self.dry_wet = float(np.clip(float(settings.get("dry_wet", 1.0)), 0.0, 1.0))
        self.channel: int = 0

        # Pre-allocated arrays for zero-allocation Tier-2 execution
        self._dry_buffer = np.empty((frame_samples, channels), dtype=np.float32)
        self._plugin_input = np.empty((channels, frame_samples), dtype=np.float32)
        self._blend_scratch = np.empty((frame_samples, channels), dtype=np.float32)

        # Atomic runtime snapshot
        self._pending_plugins: tuple[VST3PluginInstance, ...] = ()
        self._rt: VST3HostRuntimeSnapshot | None = None
        self._pending_rt: VST3HostRuntimeSnapshot | None = None
        self._lifecycle_state = FilterState.READY

    def _build_runtime(self, gen: int) -> Any:
        """Construct a new runtime snapshot for the given generation."""
        return VST3HostRuntimeSnapshot(self._pending_plugins)

    @property
    def plugins(self) -> tuple[VST3PluginInstance, ...]:
        if self._pending_plugins:
            return self._pending_plugins
        if isinstance(self._pending_rt, VST3HostRuntimeSnapshot):
            return self._pending_rt.plugins
        if isinstance(self._rt, VST3HostRuntimeSnapshot):
            return self._rt.plugins
        return ()

    def set_plugins(self, plugins: Sequence[VST3PluginInstance]) -> None:
        """Atomically swap the active plugin chain from control context."""
        new_plugins = tuple(plugins)
        self._pending_plugins = new_plugins
        snapshot = VST3HostRuntimeSnapshot(new_plugins)
        self._pending_rt = snapshot
        self.request_reset()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        """Apply parameter mutations from declarative configuration protocol."""
        if "dry_wet" in params:
            self.dry_wet = float(np.clip(float(params["dry_wet"]), 0.0, 1.0))

    def _process_bypass(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Bit-exact identity pass-through when disabled or inactive."""
        matrix, mono = self._matrix(frame)
        np.copyto(self._output, matrix)
        return self._result(mono, sanitize=False), 0.0

    def _process_active(
        self,
        rt: Any,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Execute active plugin chain processing on Tier-2 without heap allocations."""
        matrix, mono = self._matrix(frame)
        plugins: Sequence[VST3PluginInstance] = ()
        if isinstance(rt, VST3HostRuntimeSnapshot):
            plugins = rt.plugins
        elif isinstance(rt, (tuple, list)):
            plugins = rt

        if not plugins:
            np.copyto(self._output, matrix)
            return self._result(mono, sanitize=False), 0.0

        # Save dry input for master dry/wet blending
        np.copyto(self._dry_buffer, matrix)
        np.copyto(self._output, matrix)

        any_processed = False
        for item in plugins:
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
                    if proc.shape == self._plugin_input.shape:
                        blend_dry_wet(
                            dry=self._output,
                            wet=proc.T,
                            dry_wet=item.dry_wet,
                            out=self._output,
                            scratch=self._blend_scratch,
                        )
                        any_processed = True
                    elif proc.ndim == 2:
                        # Channel mismatch adapter (e.g. plugin emitted stereo for mono pipeline)
                        if self.channels == 1 and proc.shape[0] >= 1:
                            sub = proc[0:1, :].T
                            blend_dry_wet(
                                dry=self._output,
                                wet=sub,
                                dry_wet=item.dry_wet,
                                out=self._output,
                                scratch=self._blend_scratch,
                            )
                            any_processed = True
            except Exception as exc:
                self._last_error = f"VST3 plugin '{item.name}' process error: {exc}"
                self._logger.warning("VST3 plugin '%s' process failed: %s", item.name, exc)

        if not any_processed:
            np.copyto(self._output, self._dry_buffer)
            return self._result(mono, sanitize=False), 0.0

        # Master Dry/Wet blend
        blend_dry_wet(
            dry=self._dry_buffer,
            wet=self._output,
            dry_wet=self.dry_wet,
            out=self._output,
            scratch=self._blend_scratch,
        )

        return self._result(mono, sanitize=True), 0.0

    def _handle_active_reset(self, rt: Any) -> None:
        """Idempotently clear internal filter delay lines and plugin states on Tier-2 (§7.3)."""
        if isinstance(rt, VST3HostRuntimeSnapshot):
            rt.reset()
        elif isinstance(rt, (tuple, list)):
            for item in rt:
                plug = item.plugin if isinstance(item, VST3PluginInstance) else item
                if plug is not None and hasattr(plug, "reset"):
                    try:
                        plug.reset()
                    except Exception:
                        # Real-time audio boundary: do not interrupt audio processing on plugin reset failure
                        pass
        self._dry_buffer.fill(0.0)
        self._plugin_input.fill(0.0)
        self._blend_scratch.fill(0.0)
        self._output.fill(0.0)

    def release(self) -> None:
        """Release allocated resources during pipeline teardown (§7.3)."""
        plugins_to_release: list[Any] = []
        for snapshot in (self._rt, self._pending_rt):
            if snapshot is not None:
                chain = snapshot.plugins if isinstance(snapshot, VST3HostRuntimeSnapshot) else (
                    snapshot if isinstance(snapshot, (tuple, list)) else []
                )
                for item in chain:
                    plug = item.plugin if isinstance(item, VST3PluginInstance) else item
                    if plug is not None and plug not in plugins_to_release:
                        plugins_to_release.append(plug)

        for item in self._pending_plugins:
            plug = item.plugin if isinstance(item, VST3PluginInstance) else item
            if plug is not None and plug not in plugins_to_release:
                plugins_to_release.append(plug)

        super().release()
        self._pending_plugins = ()

        for plug in plugins_to_release:
            release_plugin(plug)

    def _free_runtime(self, rt: Any) -> None:
        """Release native pedalboard plugin instances drained from graveyard."""
        if rt is None:
            return

        active_plugin_ids = set()
        if self._lifecycle_state != FilterState.RELEASED:
            for active_rt in (self._rt, self._pending_rt):
                if active_rt is not None and active_rt is not rt:
                    chain = active_rt.plugins if isinstance(active_rt, VST3HostRuntimeSnapshot) else (
                        active_rt if isinstance(active_rt, (tuple, list)) else []
                    )
                    for item in chain:
                        plug = item.plugin if isinstance(item, VST3PluginInstance) else item
                        if plug is not None:
                            active_plugin_ids.add(id(plug))

        dead_items = rt.plugins if isinstance(rt, VST3HostRuntimeSnapshot) else (
            rt if isinstance(rt, (tuple, list)) else [rt]
        )
        for item in dead_items:
            plug = item.plugin if isinstance(item, VST3PluginInstance) else item
            if plug is not None and id(plug) not in active_plugin_ids:
                release_plugin(plug)

    @property
    def last_error(self) -> str | None:
        return self._last_error
