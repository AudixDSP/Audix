"""Unit tests for ConfigRouter and AudioEngine configuration routing."""

import unittest
from unittest.mock import MagicMock

from core.config_router import ConfigRouter
from dsp.pipeline import DSPPipeline


class TestConfigRouter(unittest.TestCase):
    def setUp(self):
        self.mock_engine = MagicMock()
        self.mock_pipeline = MagicMock(spec=DSPPipeline)
        self.mock_filter = MagicMock()
        self.mock_pipeline.get_filter.return_value = self.mock_filter
        self.mock_engine.pipelines = (self.mock_pipeline,)
        self.mock_config = MagicMock()
        self.router = ConfigRouter(self.mock_engine, bus_id="bus_1", config=self.mock_config)

    def test_apply_filter_node_rnnoise_with_vad_gate(self):
        """'rnnoise' filter_id with VAD keys routes to both apply_vad_gate_config and filter.apply_settings."""
        settings = {"enabled": True, "vad_gate_enabled": True, "vad_threshold": 0.5}
        self.router._apply_filter_node("rnnoise", settings)
        self.mock_pipeline.apply_vad_gate_config.assert_called_once_with(settings)
        self.mock_pipeline.get_filter.assert_called_once_with("rnnoise")
        self.mock_filter.apply_settings.assert_called_once_with(settings)
        self.mock_engine.sync_loopback_reference_state.assert_not_called()

    def test_apply_filter_node_rnnoise_without_vad_gate(self):
        """'rnnoise' filter_id without VAD keys does not call apply_vad_gate_config."""
        settings = {"enabled": True}
        self.router._apply_filter_node("rnnoise", settings)
        self.mock_pipeline.apply_vad_gate_config.assert_not_called()
        self.mock_pipeline.get_filter.assert_called_once_with("rnnoise")
        self.mock_filter.apply_settings.assert_called_once_with(settings)

    def test_apply_filter_node_standard_filter(self):
        """Standard filter delegates to pipeline.get_filter(filter_id).apply_settings(settings)."""
        settings = {"enabled": True, "cutoff_hz": 80.0}
        self.router._apply_filter_node("highpass", settings)
        self.mock_pipeline.get_filter.assert_called_once_with("highpass")
        self.mock_filter.apply_settings.assert_called_once_with(settings)
        self.mock_engine.sync_loopback_reference_state.assert_not_called()

    def test_apply_filter_node_webrtc_aec_triggers_loopback_sync(self):
        """'webrtc_aec' routes settings and triggers engine.sync_loopback_reference_state()."""
        settings = {"enabled": True, "suppression_level": 2}
        self.router._apply_filter_node("webrtc_aec", settings)
        self.mock_pipeline.get_filter.assert_called_once_with("webrtc_aec")
        self.mock_filter.apply_settings.assert_called_once_with(settings)
        self.mock_engine.sync_loopback_reference_state.assert_called_once()

    def test_no_private_engine_attribute_access(self):
        """ConfigRouter must never access _pipelines or _sync_loopback_reference_state."""

        # Delete or ensure private attributes raise AttributeError if touched
        class StrictEngine:
            def __init__(self, pipeline):
                self._pipelines = [pipeline]

            @property
            def pipelines(self):
                return tuple(self._pipelines)

            def sync_loopback_reference_state(self, force_restart: bool = False):
                self.sync_called = True

            def __getattr__(self, name):
                if name.startswith("_"):
                    raise AttributeError(f"Private access disallowed: {name}")
                return super().__getattribute__(name)

        strict = StrictEngine(self.mock_pipeline)
        router = ConfigRouter(strict, bus_id="bus_1")  # type: ignore[arg-type]
        router._apply_filter_node("webrtc_aec", {"enabled": True})
        self.assertTrue(strict.sync_called)

    def test_route_change_chain_update(self):
        """Route change for dsp.chain sets chain order and syncs loopback."""
        chain = ["highpass", "noise_gate"]
        self.router.route_change("buses.bus_1.dsp.chain", chain)
        self.mock_engine.set_chain_order.assert_called_once_with(chain)
        self.mock_engine.sync_loopback_reference_state.assert_called_once()

    def test_route_change_vad_gate_enabled(self):
        """Route change for rnnoise.vad_gate_enabled delegates to rnnoise and vad_gate config."""
        self.router.route_change("buses.bus_1.dsp.rnnoise.vad_gate_enabled", True)
        self.mock_pipeline.apply_vad_gate_config.assert_called_once_with({"vad_gate_enabled": True})
        self.mock_pipeline.get_filter.assert_called_once_with("rnnoise")
        self.mock_filter.apply_settings.assert_called_once_with({"vad_gate_enabled": True})

    def test_route_change_vad_threshold(self):
        """Route change for rnnoise.vad_threshold delegates to rnnoise and vad_gate config."""
        self.router.route_change("buses.bus_1.dsp.rnnoise.vad_threshold", 0.45)
        self.mock_pipeline.apply_vad_gate_config.assert_called_once_with({"vad_threshold": 0.45})
        self.mock_pipeline.get_filter.assert_called_once_with("rnnoise")
        self.mock_filter.apply_settings.assert_called_once_with({"vad_threshold": 0.45})

    def test_route_change_filter_param(self):
        """Route change for a single filter parameter applies {param: value}."""
        self.router.route_change("buses.bus_1.dsp.compressor.threshold_db", -18.0)
        self.mock_pipeline.get_filter.assert_called_once_with("compressor")
        self.mock_filter.apply_settings.assert_called_once_with({"threshold_db": -18.0})

    def test_route_change_root_snapshot(self):
        """Root snapshot path '' applies full configuration and resets state."""
        snapshot = {
            "buses": {
                "bus_1": {
                    "engine": {
                        "raw_input_gain": 1.5,
                        "input_gain": 1.0,
                        "output_gain": 0.8,
                        "force_mono": True,
                    },
                    "dsp": {
                        "chain": ["noise_gate"],
                        "rnnoise": {
                            "enabled": False,
                            "vad_gate_enabled": True,
                            "vad_threshold": 0.35,
                        },
                        "noise_gate": {"enabled": True, "threshold_db": -40.0},
                    },
                }
            },
            "engine": {"mic_muted": False},
            "sidetone": {"source_bus": "bus_1"},
        }
        self.router.route_change("", snapshot)
        self.assertEqual(self.mock_engine.raw_input_gain, 1.5)
        self.assertEqual(self.mock_engine.input_gain, 1.0)
        self.assertEqual(self.mock_engine.output_gain, 0.8)
        self.assertTrue(self.mock_engine.force_mono)
        self.assertFalse(self.mock_engine.mic_muted)
        self.assertEqual(self.mock_engine.sidetone_source_bus, "bus_1")
        self.mock_engine.set_chain_order.assert_called_once_with(["noise_gate"])
        self.mock_engine.sync_loopback_reference_state.assert_called()
        self.mock_engine.reset_state.assert_called_once()

    def test_route_change_error_is_logged_and_raised(self):
        """Exceptions during routing must be logged and not silently swallowed."""
        from unittest.mock import PropertyMock

        type(self.mock_engine).pipelines = PropertyMock(side_effect=RuntimeError("Boom"))
        try:
            with self.assertLogs("core.config_router", level="ERROR") as cm, self.assertRaises(RuntimeError):
                self.router.route_change("buses.bus_1.dsp.highpass.enabled", True)
            self.assertTrue(any("Failed to apply config change" in msg for msg in cm.output))
        finally:
            del type(self.mock_engine).pipelines


if __name__ == "__main__":
    unittest.main()
