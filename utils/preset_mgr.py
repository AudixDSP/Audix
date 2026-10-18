"""Dynamic user preset (profile) manager with JSON persistence.

Allows creating, loading, modifying, saving, and deleting custom audio DSP
configurations with non-blocking atomic file writes and built-in starting templates.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from utils.logger import get_logger

# Built-in starting templates seeded on first launch if presets directory is empty
DEFAULT_PRESETS: dict[str, dict[str, Any]] = {
    "Default": {
        "name": "Default",
        "description": "Baseline natural audio pass-through with DSP processing disabled.",
        "dsp": {
            "chain": ["highpass", "noise_gate", "rnnoise", "compressor", "limiter"],
            "deepfilter_enabled": False,
            "deepfilter": {
                "model_name": "DeepFilterNet3-LL",
                "atten_lim_db": 100.0,
                "post_filter_beta": 0.0,
            },
            "rnnoise_enabled": False,
            "vad_gate_enabled": False,
            "vad_threshold": 0.3,
            "highpass": {"enabled": False, "cutoff_hz": 80.0, "q": 0.707},
            "webrtc_aec": {"enabled": False, "enforce_high_pass": True, "stream_delay_ms": 0},
            "transient_removal": {"enabled": False, "attack_ms": 1.0, "release_ms": 50.0, "threshold_ratio": 3.0, "rms_window_ms": 50.0, "max_attenuation_db": 18.0},
            "webrtc_transient": {"enabled": False, "sensitivity": 0.8, "max_attenuation_db": 18.0, "attack_ms": 1.0, "release_ms": 40.0},
            "noise_gate": {"enabled": False, "threshold_db": -40.0, "floor_db": -80.0, "attack_ms": 5.0, "hold_ms": 100.0, "release_ms": 200.0},
            "webrtc_ns": {"enabled": False, "level": "high", "analyze_linear_aec": False},
            "ir_convolution": {"enabled": False, "mix": 0.25, "ir_file": ""},
            "deesser": {"enabled": False, "low_hz": 5000.0, "high_hz": 8000.0, "threshold_db": -15.0, "ratio": 4.0, "attack_ms": 1.0, "release_ms": 20.0},
            "compressor": {"enabled": False, "threshold_db": -20.0, "ratio": 3.0, "knee_width_db": 6.0, "makeup_gain_db": 0.0, "attack_ms": 10.0, "release_ms": 100.0, "rms_window_ms": 10.0},
            "agc": {"enabled": False, "target_db": -12.0, "max_gain_db": 12.0, "attack_ms": 10.0, "release_ms": 200.0},
            "webrtc_agc": {"enabled": False, "fixed_gain_db": 0.0, "adaptive_digital": True, "headroom_db": 5.0, "max_gain_db": 30.0, "initial_gain_db": 15.0, "max_gain_change_db_per_sec": 6.0, "max_output_noise_dbfs": -50.0},
            "limiter": {"enabled": False, "threshold": 0.95, "release_ms": 50.0},
            "vst3": {"enabled": False, "dry_wet": 1.0, "plugins": []},
        },
        "engine": {"force_mono": False, "input_gain": 1.0},
        "sidetone": {"enabled": False},
    },
    "Gaming": {
        "name": "Gaming",
        "description": "Noise suppression and rumble filtering optimized for Discord & in-game voice chat.",
        "dsp": {
            "chain": ["highpass", "transient_removal", "webrtc_transient", "noise_gate", "rnnoise", "limiter"],
            "deepfilter_enabled": False,
            "deepfilter": {
                "model_name": "DeepFilterNet3-LL",
                "atten_lim_db": 100.0,
                "post_filter_beta": 0.0,
            },
            "rnnoise_enabled": True,
            "vad_gate_enabled": False,
            "vad_threshold": 0.3,
            "highpass": {"enabled": True, "cutoff_hz": 80.0, "q": 0.707},
            "webrtc_aec": {"enabled": False, "enforce_high_pass": True, "stream_delay_ms": 0},
            "transient_removal": {"enabled": True, "attack_ms": 1.0, "release_ms": 50.0, "threshold_ratio": 3.0, "rms_window_ms": 50.0, "max_attenuation_db": 18.0},
            "webrtc_transient": {"enabled": True, "sensitivity": 0.8, "max_attenuation_db": 18.0, "attack_ms": 1.0, "release_ms": 40.0},
            "noise_gate": {"enabled": True, "threshold_db": -38.0, "floor_db": -80.0, "attack_ms": 5.0, "hold_ms": 100.0, "release_ms": 200.0},
            "webrtc_ns": {"enabled": False, "level": "high", "analyze_linear_aec": False},
            "ir_convolution": {"enabled": False, "mix": 0.25, "ir_file": ""},
            "deesser": {"enabled": False, "low_hz": 5000.0, "high_hz": 8000.0, "threshold_db": -15.0, "ratio": 4.0, "attack_ms": 1.0, "release_ms": 20.0},
            "compressor": {"enabled": False, "threshold_db": -20.0, "ratio": 3.0, "knee_width_db": 6.0, "makeup_gain_db": 0.0, "attack_ms": 10.0, "release_ms": 100.0, "rms_window_ms": 10.0},
            "agc": {"enabled": False, "target_db": -12.0, "max_gain_db": 12.0, "attack_ms": 10.0, "release_ms": 200.0},
            "webrtc_agc": {"enabled": False, "fixed_gain_db": 0.0, "adaptive_digital": True, "headroom_db": 5.0, "max_gain_db": 30.0, "initial_gain_db": 15.0, "max_gain_change_db_per_sec": 6.0, "max_output_noise_dbfs": -50.0},
            "limiter": {"enabled": True, "threshold": 0.95, "release_ms": 50.0},
            "vst3": {"enabled": False, "dry_wet": 1.0, "plugins": []},
        },
        "engine": {"force_mono": False, "input_gain": 1.0},
        "sidetone": {"enabled": False},
    },
    "Work Meetings": {
        "name": "Work Meetings",
        "description": "Clear dialogue with AI noise gate and automatic leveling for Zoom, Teams, and Google Meet.",
        "dsp": {
            "chain": ["highpass", "webrtc_aec", "webrtc_transient", "noise_gate", "rnnoise", "deesser", "agc", "limiter"],
            "deepfilter_enabled": False,
            "deepfilter": {
                "model_name": "DeepFilterNet3-LL",
                "atten_lim_db": 100.0,
                "post_filter_beta": 0.0,
            },
            "rnnoise_enabled": True,
            "vad_gate_enabled": True,
            "vad_threshold": 0.35,
            "highpass": {"enabled": True, "cutoff_hz": 90.0, "q": 0.707},
            "webrtc_aec": {"enabled": True, "enforce_high_pass": True, "stream_delay_ms": 0},
            "transient_removal": {"enabled": False, "attack_ms": 1.0, "release_ms": 50.0, "threshold_ratio": 3.0, "rms_window_ms": 50.0, "max_attenuation_db": 18.0},
            "webrtc_transient": {"enabled": True, "sensitivity": 0.8, "max_attenuation_db": 18.0, "attack_ms": 1.0, "release_ms": 40.0},
            "noise_gate": {"enabled": True, "threshold_db": -35.0, "floor_db": -80.0, "attack_ms": 5.0, "hold_ms": 100.0, "release_ms": 200.0},
            "webrtc_ns": {"enabled": False, "level": "high", "analyze_linear_aec": False},
            "ir_convolution": {"enabled": False, "mix": 0.25, "ir_file": ""},
            "deesser": {"enabled": True, "low_hz": 5000.0, "high_hz": 8000.0, "threshold_db": -16.0, "ratio": 3.5, "attack_ms": 1.0, "release_ms": 20.0},
            "compressor": {"enabled": False, "threshold_db": -20.0, "ratio": 3.0, "knee_width_db": 6.0, "makeup_gain_db": 0.0, "attack_ms": 10.0, "release_ms": 100.0, "rms_window_ms": 10.0},
            "agc": {"enabled": True, "target_db": -14.0, "max_gain_db": 10.0, "attack_ms": 10.0, "release_ms": 200.0},
            "webrtc_agc": {"enabled": False, "fixed_gain_db": 0.0, "adaptive_digital": True, "headroom_db": 5.0, "max_gain_db": 30.0, "initial_gain_db": 15.0, "max_gain_change_db_per_sec": 6.0, "max_output_noise_dbfs": -50.0},
            "limiter": {"enabled": True, "threshold": 0.95, "release_ms": 50.0},
            "vst3": {"enabled": False, "dry_wet": 1.0, "plugins": []},
        },
        "engine": {"force_mono": False, "input_gain": 1.0},
        "sidetone": {"enabled": False},
    },
    "Music": {
        "name": "Music",
        "description": "Transparent, full-spectrum dynamics with gentle compression for singing and instruments.",
        "dsp": {
            "chain": ["highpass", "compressor", "limiter"],
            "deepfilter_enabled": False,
            "deepfilter": {
                "model_name": "DeepFilterNet3-LL",
                "atten_lim_db": 100.0,
                "post_filter_beta": 0.0,
            },
            "rnnoise_enabled": False,
            "vad_gate_enabled": False,
            "vad_threshold": 0.3,
            "highpass": {"enabled": True, "cutoff_hz": 40.0, "q": 0.707},
            "webrtc_aec": {"enabled": False, "enforce_high_pass": True, "stream_delay_ms": 0},
            "transient_removal": {"enabled": False, "attack_ms": 1.0, "release_ms": 50.0, "threshold_ratio": 3.0, "rms_window_ms": 50.0, "max_attenuation_db": 18.0},
            "webrtc_transient": {"enabled": False, "sensitivity": 0.8, "max_attenuation_db": 18.0, "attack_ms": 1.0, "release_ms": 40.0},
            "noise_gate": {"enabled": False, "threshold_db": -40.0, "floor_db": -80.0, "attack_ms": 5.0, "hold_ms": 100.0, "release_ms": 200.0},
            "webrtc_ns": {"enabled": False, "level": "high", "analyze_linear_aec": False},
            "ir_convolution": {"enabled": False, "mix": 0.25, "ir_file": ""},
            "deesser": {"enabled": False, "low_hz": 5000.0, "high_hz": 8000.0, "threshold_db": -15.0, "ratio": 4.0, "attack_ms": 1.0, "release_ms": 20.0},
            "compressor": {"enabled": True, "threshold_db": -18.0, "ratio": 2.0, "knee_width_db": 6.0, "makeup_gain_db": 2.0, "attack_ms": 15.0, "release_ms": 120.0, "rms_window_ms": 10.0},
            "agc": {"enabled": False, "target_db": -12.0, "max_gain_db": 12.0, "attack_ms": 10.0, "release_ms": 200.0},
            "webrtc_agc": {"enabled": False, "fixed_gain_db": 0.0, "adaptive_digital": True, "headroom_db": 5.0, "max_gain_db": 30.0, "initial_gain_db": 15.0, "max_gain_change_db_per_sec": 6.0, "max_output_noise_dbfs": -50.0},
            "limiter": {"enabled": True, "threshold": 0.98, "release_ms": 80.0},
            "vst3": {"enabled": False, "dry_wet": 1.0, "plugins": []},
        },
        "engine": {"force_mono": False, "input_gain": 1.0},
        "sidetone": {"enabled": False},
    },
    "Broadcasting": {
        "name": "Broadcasting",
        "description": "Rich, warm vocal profile with full DSP mastering chain for podcasting and streaming.",
        "dsp": {
            "chain": ["highpass", "noise_gate", "rnnoise", "deesser", "agc", "compressor", "limiter"],
            "deepfilter_enabled": False,
            "deepfilter": {
                "model_name": "DeepFilterNet3-LL",
                "atten_lim_db": 100.0,
                "post_filter_beta": 0.0,
            },
            "rnnoise_enabled": True,
            "vad_gate_enabled": False,
            "vad_threshold": 0.3,
            "highpass": {"enabled": True, "cutoff_hz": 75.0, "q": 0.707},
            "webrtc_aec": {"enabled": False, "enforce_high_pass": True, "stream_delay_ms": 0},
            "transient_removal": {"enabled": False, "attack_ms": 1.0, "release_ms": 50.0, "threshold_ratio": 3.0, "rms_window_ms": 50.0, "max_attenuation_db": 18.0},
            "webrtc_transient": {"enabled": False, "sensitivity": 0.8, "max_attenuation_db": 18.0, "attack_ms": 1.0, "release_ms": 40.0},
            "noise_gate": {"enabled": True, "threshold_db": -40.0, "floor_db": -80.0, "attack_ms": 5.0, "hold_ms": 100.0, "release_ms": 200.0},
            "webrtc_ns": {"enabled": False, "level": "high", "analyze_linear_aec": False},
            "ir_convolution": {"enabled": False, "mix": 0.25, "ir_file": ""},
            "deesser": {"enabled": True, "low_hz": 5500.0, "high_hz": 8500.0, "threshold_db": -15.0, "ratio": 4.0, "attack_ms": 1.0, "release_ms": 20.0},
            "compressor": {"enabled": True, "threshold_db": -20.0, "ratio": 3.5, "knee_width_db": 6.0, "makeup_gain_db": 3.0, "attack_ms": 10.0, "release_ms": 100.0, "rms_window_ms": 10.0},
            "agc": {"enabled": True, "target_db": -12.0, "max_gain_db": 8.0, "attack_ms": 10.0, "release_ms": 200.0},
            "webrtc_agc": {"enabled": False, "fixed_gain_db": 0.0, "adaptive_digital": True, "headroom_db": 5.0, "max_gain_db": 30.0, "initial_gain_db": 15.0, "max_gain_change_db_per_sec": 6.0, "max_output_noise_dbfs": -50.0},
            "limiter": {"enabled": True, "threshold": 0.95, "release_ms": 50.0},
            "vst3": {"enabled": False, "dry_wet": 1.0, "plugins": []},
        },
        "engine": {"force_mono": False, "input_gain": 1.0},
        "sidetone": {"enabled": False},
    },
}


def sanitize_preset_name(name: str) -> str:
    """Strip illegal characters and normalize name for filesystem storage."""
    clean = re.sub(r'[\\/*?:"<>|]', "", name)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean if clean else "Untitled Preset"


class PresetManager:
    """Manages reading, writing, and lifecycle of dynamic preset profile JSON files."""

    def __init__(self, presets_dir: Path) -> None:
        self._logger = get_logger(__name__)
        self._dir = presets_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._seed_defaults()

    def _seed_defaults(self) -> None:
        """Seed default presets if the presets directory is empty."""
        try:
            existing = list(self._dir.glob("*.json"))
            if not existing:
                for name, data in DEFAULT_PRESETS.items():
                    self.save_preset(name, data, description=data.get("description", ""))
        except Exception as exc:
            self._logger.exception(f"Failed to seed default presets: {exc}")

    def list_presets(self) -> list[str]:
        """Return list of all available preset profile names."""
        try:
            names = [p.stem for p in self._dir.glob("*.json")]
            # Keep Default at top if present, sort others alphabetically
            if "Default" in names:
                names.remove("Default")
                names.sort(key=str.lower)
                return ["Default"] + names
            names.sort(key=str.lower)
            return names
        except Exception as exc:
            self._logger.exception(f"Failed to list presets from {self._dir}: {exc}")
            return ["Default"]

    def has_preset(self, name: str) -> bool:
        """Check if a preset exists on disk."""
        path = self._dir / f"{sanitize_preset_name(name)}.json"
        return path.is_file()

    def load_preset(self, name: str) -> dict[str, Any]:
        """Load and return preset configuration data from disk."""
        path = self._dir / f"{sanitize_preset_name(name)}.json"
        if not path.is_file():
            # Fallback to default template if file missing
            if name in DEFAULT_PRESETS:
                return copy.deepcopy(DEFAULT_PRESETS[name])
            raise FileNotFoundError(f"Preset file not found: {path}")

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Preset file must contain a JSON object: {path}")
        return data

    def save_preset(
        self,
        name: str,
        settings: dict[str, Any],
        description: str = "",
    ) -> str:
        """Save DSP and engine settings under the given preset name atomically."""
        clean_name = sanitize_preset_name(name)
        path = self._dir / f"{clean_name}.json"
        temp_path = self._dir / f"{clean_name}.tmp"

        dsp_data = settings.get("dsp")
        if dsp_data is None and "buses" in settings:
            active_bus = settings.get("active_bus", "bus_1")
            bus_data = settings.get("buses", {}).get(active_bus, {})
            dsp_data = bus_data.get("dsp", {})
        elif dsp_data is None:
            dsp_data = {}

        payload = {
            "name": clean_name,
            "description": description or settings.get("description", f"Custom preset: {clean_name}"),
            "dsp": copy.deepcopy(dsp_data),
            "engine": copy.deepcopy(settings.get("engine", {"force_mono": False, "input_gain": 1.0})),
            "sidetone": copy.deepcopy(settings.get("sidetone", {"enabled": False})),
        }

        self._dir.mkdir(parents=True, exist_ok=True)
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        temp_path.replace(path)
        return clean_name

    def create_preset(
        self,
        name: str,
        settings: dict[str, Any],
        description: str = "",
    ) -> str:
        """Create a new preset file from the provided settings."""
        clean_name = sanitize_preset_name(name)
        return self.save_preset(clean_name, settings, description=description)

    def delete_preset(self, name: str) -> bool:
        """Delete a preset file from disk. Refuses if only 1 preset exists."""
        all_presets = self.list_presets()
        if len(all_presets) <= 1:
            raise ValueError("Cannot delete the only remaining preset profile.")

        clean_name = sanitize_preset_name(name)
        path = self._dir / f"{clean_name}.json"
        if path.is_file():
            path.unlink()
            return True
        return False

    def rename_preset(self, old_name: str, new_name: str) -> str:
        """Rename a preset file on disk."""
        clean_old = sanitize_preset_name(old_name)
        clean_new = sanitize_preset_name(new_name)
        if clean_old == clean_new:
            return clean_new
        if not self.has_preset(clean_old):
            raise FileNotFoundError(f"Preset '{clean_old}' not found.")
        data = self.load_preset(clean_old)
        data["name"] = clean_new
        self.save_preset(clean_new, data, description=data.get("description", ""))
        old_path = self._dir / f"{clean_old}.json"
        if old_path.is_file():
            old_path.unlink()
        return clean_new

