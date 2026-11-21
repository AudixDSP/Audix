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
        bus_id: str = "bus_1",
        config: ConfigManager | None = None,
    ) -> None:
        self._engine = engine
        self._bus_id: str
        self._config: ConfigManager | None
        # Support flexible parameter ordering if (engine, config, bus_id) is passed
        if not isinstance(bus_id, str):
            self._config = bus_id  # type: ignore[assignment]
            self._bus_id = str(config) if config is not None else "bus_1"
        else:
            self._bus_id = bus_id
            self._config = config
        self._logger = logger

    @property
    def engine(self) -> AudioEngine:
        return self._engine

    @property
    def bus_id(self) -> str:
        return self._bus_id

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

        Delegates directly to pipeline.get_filter(filter_id).apply_config(settings)
        across engine pipelines, triggers loopback reference synchronization when
        filter_id == "webrtc_aec", and handles "vad_gate" via pipeline.apply_vad_gate_config.
        """
        if not isinstance(settings, dict):
            return

        if filter_id == "vad_gate":
            for pipeline in self._engine.pipelines:
                pipeline.apply_vad_gate_config(settings)
            return

        for pipeline in self._engine.pipelines:
            flt = pipeline.get_filter(filter_id)
            if flt is not None:
                flt.apply_config(settings)

        if filter_id == "webrtc_aec":
            self._engine.sync_loopback_reference_state()

    def apply_filter_node(self, filter_id: str, settings: dict[str, Any]) -> None:
        """Public entry point for routing filter configuration."""
        self._apply_filter_node(filter_id, settings)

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

    def __call__(self, path: str, value: Any) -> None:
        """Callable protocol adapter for config subscriptions."""
        self.route_change(path, value)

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
                        if "raw_input_gain" in engine_conf:
                            self._engine.raw_input_gain = float(engine_conf["raw_input_gain"])
                        if "input_gain" in engine_conf:
                            self._engine.input_gain = float(engine_conf["input_gain"])
                        if "output_gain" in engine_conf:
                            self._engine.output_gain = float(engine_conf["output_gain"])
                        if "force_mono" in engine_conf:
                            self._engine.force_mono = bool(engine_conf["force_mono"])

                    dsp_dict = bus_data.get("dsp")
                    if isinstance(dsp_dict, dict):
                        if "chain" in dsp_dict and isinstance(dsp_dict["chain"], list):
                            self._engine.set_chain_order(dsp_dict["chain"])
                        if "vad_gate_enabled" in dsp_dict or "vad_threshold" in dsp_dict:
                            self._apply_filter_node("vad_gate", dsp_dict)
                        for k, v in dsp_dict.items():
                            if k in ("chain", "vad_gate_enabled", "vad_threshold"):
                                continue
                            if k == "instances" and isinstance(v, dict):
                                for inst_id, inst_cfg in v.items():
                                    if isinstance(inst_cfg, dict):
                                        self._apply_filter_node(inst_id, inst_cfg)
                            elif isinstance(v, dict):
                                self._apply_filter_node(k, v)

            global_engine = value.get("engine")
            if isinstance(global_engine, dict) and "mic_muted" in global_engine:
                self._engine.mic_muted = bool(global_engine["mic_muted"])

            dev_conf = value.get("device")
            if isinstance(dev_conf, dict) and "loopback_device_index" in dev_conf:
                self._engine.loopback_device_index = dev_conf["loopback_device_index"]

            st_conf = value.get("sidetone")
            if isinstance(st_conf, dict) and "source_bus" in st_conf:
                self._engine.sidetone_source_bus = str(st_conf["source_bus"])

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
                    if "chain" in value and isinstance(value["chain"], list):
                        self._engine.set_chain_order(value["chain"])
                    if "vad_gate_enabled" in value or "vad_threshold" in value:
                        self._apply_filter_node("vad_gate", value)
                    for k, v in value.items():
                        if k in ("chain", "vad_gate_enabled", "vad_threshold"):
                            continue
                        if k == "instances" and isinstance(v, dict):
                            for inst_id, inst_cfg in v.items():
                                if isinstance(inst_cfg, dict):
                                    self._apply_filter_node(inst_id, inst_cfg)
                        elif isinstance(v, dict):
                            self._apply_filter_node(k, v)
                self._engine.sync_loopback_reference_state()
            elif sub.startswith("dsp."):
                rel = sub[len("dsp.") :]
                if rel == "chain":
                    if isinstance(value, list):
                        self._engine.set_chain_order(value)
                    self._engine.sync_loopback_reference_state()
                elif rel in ("vad_gate_enabled", "vad_threshold", "vad_gate"):
                    if rel == "vad_gate_enabled":
                        self._apply_filter_node("vad_gate", {"enabled": value})
                    elif rel == "vad_threshold":
                        self._apply_filter_node("vad_gate", {"threshold": value})
                    elif isinstance(value, dict):
                        self._apply_filter_node("vad_gate", value)
                elif rel.startswith("instances."):
                    sub_inst = rel[len("instances.") :]
                    target_key, _, param = sub_inst.partition(".")
                    if param:
                        self._apply_filter_node(target_key, {param: value})
                    elif isinstance(value, dict):
                        self._apply_filter_node(target_key, value)
                elif "." in rel:
                    target_key, _, param = rel.partition(".")
                    self._apply_filter_node(target_key, {param: value})
                else:
                    if isinstance(value, dict):
                        self._apply_filter_node(rel, value)
            elif sub == "engine":
                if isinstance(value, dict):
                    if "raw_input_gain" in value:
                        self._engine.raw_input_gain = float(value["raw_input_gain"])
                    if "input_gain" in value:
                        self._engine.input_gain = float(value["input_gain"])
                    if "output_gain" in value:
                        self._engine.output_gain = float(value["output_gain"])
                    if "force_mono" in value:
                        prev = self._engine.force_mono
                        self._engine.force_mono = bool(value["force_mono"])
                        if self._engine.force_mono != prev:
                            self._engine.reset_state()
            elif sub.startswith("engine."):
                eng_key = sub[len("engine.") :]
                if eng_key == "raw_input_gain":
                    self._engine.raw_input_gain = float(value)
                elif eng_key == "input_gain":
                    self._engine.input_gain = float(value)
                elif eng_key == "output_gain":
                    self._engine.output_gain = float(value)
                elif eng_key == "force_mono":
                    prev = self._engine.force_mono
                    self._engine.force_mono = bool(value)
                    if self._engine.force_mono != prev:
                        self._engine.reset_state()
            elif sub == "device.saved_output_name":
                self._engine.output_device = value
                self._engine.sync_loopback_reference_state(force_restart=True)
            elif sub == "device" and isinstance(value, dict) and "saved_output_name" in value:
                self._engine.output_device = value["saved_output_name"]
                self._engine.sync_loopback_reference_state(force_restart=True)
            return

        if path.startswith("buses."):
            return

        if path == "performance.prepare_workers":
            if value is not None:
                from dsp.base_filter import PrepareExecutor

                PrepareExecutor.configure(int(value))
        elif path == "engine.mic_muted":
            self._engine.mic_muted = bool(value)
        elif path == "device.loopback_device_index":
            self._engine.loopback_device_index = value
        elif path == "sidetone.source_bus":
            self._engine.sidetone_source_bus = str(value) if value is not None else None
        elif path.startswith("audio."):
            self._engine.update_audio_setting(path, value)
