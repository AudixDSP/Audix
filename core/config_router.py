"""Configuration routing and pipeline synchronization for audio engine buses."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from utils.logger import get_logger

if TYPE_CHECKING:
    from core.engine import AudioEngine
    from utils.config import ConfigManager

logger = get_logger(__name__)


class ConfigRouter:
    """Routes configuration change events to the AudioEngine and its DSP pipelines.

    Encapsulates bus configuration routing and ensures:
    - Zero private attribute access on AudioEngine (uses engine.pipelines and
      engine.sync_loopback_reference_state()).
    - Unified _apply_filter_node dispatch across pipelines without repetitive per-filter tables.
    - Automatic reference stream synchronization when AEC settings or presence changes.
    - Explicit exception reporting with no silent fallback / pass blocks.
    """

    def __init__(
        self,
        engine: AudioEngine,
        bus_id: str,
        config: ConfigManager | None = None,
    ) -> None:
        self._engine = engine
        self._bus_id = bus_id
        self._config = config
        self._logger = logger

    def subscribe(self) -> None:
        """Subscribe this router to configuration manager updates."""
        if self._config is not None:
            self._config.subscribe(self.route_change)

    def unsubscribe(self) -> None:
        """Unsubscribe this router from configuration manager updates."""
        if self._config is not None:
            self._config.unsubscribe(self.route_change)

    def _apply_filter_node(self, filter_id: str, settings: dict[str, Any]) -> None:
        """Unified filter configuration dispatch across all pipelines in the engine.

        Delegates directly to pipeline.get_filter(filter_id).apply_settings(settings)
        across engine pipelines, triggers loopback reference synchronization when
        filter_id == "webrtc_aec", and forwards RNNoise VAD gate settings via
        pipeline.apply_vad_gate_config.
        """
        is_rnnoise = filter_id.partition(":")[0] == "rnnoise"
        has_vad = "vad_gate_enabled" in settings or "vad_threshold" in settings

        for pipeline in self._engine.pipelines:
            if is_rnnoise and has_vad:
                pipeline.apply_vad_gate_config(settings)
            flt = pipeline.get_filter(filter_id)
            if flt is not None:
                flt.apply_settings(settings)

        if filter_id == "webrtc_aec":
            self._engine.sync_loopback_reference_state()

    def _apply_instances_dict(self, instances: dict[str, Any]) -> None:
        for inst_id, inst_cfg in instances.items():
            if isinstance(inst_cfg, dict):
                self._apply_filter_node(inst_id, inst_cfg)

    def _apply_dsp_dict(self, dsp_dict: dict[str, Any]) -> None:
        """Apply a full DSP configuration dictionary (chain order, instances, and filters)."""
        if "chain" in dsp_dict and isinstance(dsp_dict["chain"], list):
            self._engine.set_chain_order(dsp_dict["chain"])
        for k, v in dsp_dict.items():
            if k == "chain" or not isinstance(v, dict):
                continue
            if k == "instances":
                self._apply_instances_dict(v)
            else:
                self._apply_filter_node(k, v)

    def route_change(self, path: str, value: Any) -> None:
        """Route a configuration change notification from ConfigManager."""
        try:
            self._route_change_internal(path, value)
        except Exception as exc:
            self._logger.error(
                "Failed to apply config change for path '%s' (value=%r): %s",
                path,
                value,
                exc,
                exc_info=True,
            )
            raise

    def _apply_engine_settings(self, settings: dict[str, Any], *, reset_on_mono_change: bool = True) -> None:
        """Apply bus engine gain/mono settings, optionally resetting state on force_mono toggle."""
        for key in ("raw_input_gain", "input_gain", "output_gain"):
            if key in settings:
                setattr(self._engine, key, float(settings[key]))
        if "force_mono" in settings:
            prev = self._engine.force_mono
            new_val = bool(settings["force_mono"])
            self._engine.force_mono = new_val
            if reset_on_mono_change and new_val != prev:
                self._engine.reset_state()

    def _apply_output_device(self, device_name: Any) -> None:
        self._engine.output_device = device_name
        self._engine.sync_loopback_reference_state(force_restart=True)

    @staticmethod
    def _configure_prepare_workers(workers: Any) -> None:
        if workers is not None:
            from dsp.prepare_executor import PrepareExecutor

            PrepareExecutor.configure(int(workers))

    def _route_change_internal(self, path: str, value: Any) -> None:
        if path == "":
            if not isinstance(value, dict):
                return
            buses = value.get("buses")
            if isinstance(buses, dict) and self._bus_id in buses:
                bus_data = buses[self._bus_id]
                if isinstance(bus_data, dict):
                    engine_conf = bus_data.get("engine")
                    if isinstance(engine_conf, dict):
                        self._apply_engine_settings(engine_conf, reset_on_mono_change=False)

                    dsp_dict = bus_data.get("dsp")
                    if isinstance(dsp_dict, dict):
                        self._apply_dsp_dict(dsp_dict)

            global_engine = value.get("engine")
            if isinstance(global_engine, dict) and "mic_muted" in global_engine:
                self._engine.mic_muted = bool(global_engine["mic_muted"])

            st_conf = value.get("sidetone")
            if isinstance(st_conf, dict) and "source_bus" in st_conf:
                self._engine.sidetone_source_bus = str(st_conf["source_bus"])

            audio_conf = value.get("audio")
            if isinstance(audio_conf, dict):
                for key, val in audio_conf.items():
                    self._engine.update_audio_setting(f"audio.{key}", val)

            perf_conf = value.get("performance")
            if isinstance(perf_conf, dict):
                self._configure_prepare_workers(perf_conf.get("prepare_workers"))

            self._engine.sync_loopback_reference_state()
            self._engine.reset_state()
            return

        bus_prefix = f"buses.{self._bus_id}."
        if path.startswith(bus_prefix):
            sub = path[len(bus_prefix) :]
            if sub == "dsp.chain":
                if isinstance(value, list):
                    self._engine.set_chain_order(value)
                self._engine.sync_loopback_reference_state()
            elif sub == "dsp":
                if isinstance(value, dict):
                    self._apply_dsp_dict(value)
                self._engine.sync_loopback_reference_state()
            elif sub.startswith("dsp."):
                rel = sub[len("dsp.") :]
                if rel == "instances":
                    if isinstance(value, dict):
                        self._apply_instances_dict(value)
                else:
                    node = rel[len("instances.") :] if rel.startswith("instances.") else rel
                    target_key, _, param = node.partition(".")
                    if param:
                        self._apply_filter_node(target_key, {param: value})
                    elif isinstance(value, dict):
                        self._apply_filter_node(target_key, value)
            elif sub == "engine":
                if isinstance(value, dict):
                    self._apply_engine_settings(value)
            elif sub.startswith("engine."):
                eng_key = sub[len("engine.") :]
                self._apply_engine_settings({eng_key: value})
            elif sub == "device.saved_output_name":
                self._apply_output_device(value)
            elif sub == "device" and isinstance(value, dict) and "saved_output_name" in value:
                self._apply_output_device(value["saved_output_name"])
            return

        if path.startswith("buses."):
            return

        if path == "performance.prepare_workers":
            self._configure_prepare_workers(value)
        elif path == "engine.mic_muted":
            self._engine.mic_muted = bool(value)
        elif path == "sidetone.source_bus":
            self._engine.sidetone_source_bus = str(value) if value is not None else None
        elif path.startswith("audio."):
            self._engine.update_audio_setting(path, value)
