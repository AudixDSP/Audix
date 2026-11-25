"""Dynamic user preset (profile) manager with JSON persistence.

Allows creating, loading, modifying, saving, and deleting custom audio DSP
configurations with non-blocking atomic file writes and built-in starting templates.
"""

from __future__ import annotations

import copy
import functools
import json
import re
from pathlib import Path
from typing import Any

from utils.dict_ops import merge_dicts as _merge
from utils.logger import get_logger
from utils.paths import atomic_replace, bundled_root, ensure_dir


@functools.lru_cache(maxsize=1)
def _load_default_bus_template() -> dict[str, Any]:
    default_cfg = bundled_root() / "config-default.json"
    with default_cfg.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data["buses"]["bus_1"]


def _get_default_bus_template() -> dict[str, Any]:
    return copy.deepcopy(_load_default_bus_template())


def extract_bus_preset(bus_cfg: dict[str, Any], name: str = "", description: str = "") -> dict[str, Any]:
    """Extract preset payload containing dsp and engine settings from a bus configuration dict."""
    dsp = copy.deepcopy(bus_cfg.get("dsp", {}))
    default_engine = _get_default_bus_template().get("engine", {})
    engine_cfg = bus_cfg.get("engine", {})
    engine = {
        "raw_input_gain": float(engine_cfg.get("raw_input_gain", default_engine["raw_input_gain"])),
        "input_gain": float(engine_cfg.get("input_gain", default_engine["input_gain"])),
        "output_gain": float(engine_cfg.get("output_gain", default_engine["output_gain"])),
        "force_mono": bool(engine_cfg.get("force_mono", default_engine["force_mono"])),
    }
    return {
        "name": name,
        "description": description,
        "dsp": dsp,
        "engine": engine,
    }


# Minimal delta overrides applied on top of the canonical bus template from config-default.json
_PRESET_DELTAS: dict[str, dict[str, Any]] = {
    "Default": {
        "description": "Baseline natural audio pass-through with no active filters.",
        "delta": {},
    },
    "Gaming": {
        "description": "Ultra-low-latency profile with keyboard click suppression, AI denoising, voice leveling, and peak protection for Discord & gaming.",
        "delta": {
            "dsp": {
                "chain": ["highpass", "transient_removal", "noise_gate", "rnnoise", "compressor", "limiter"],
                "transient_removal": {"threshold_ratio": 2.5},
                "noise_gate": {"hold_ms": 120.0, "release_ms": 180.0},
                "compressor": {
                    "threshold_db": -18.0,
                    "ratio": 3.5,
                    "makeup_gain_db": 2.0,
                    "attack_ms": 8.0,
                    "release_ms": 80.0,
                },
                "limiter": {"release_ms": 40.0},
            },
        },
    },
    "Work Meetings": {
        "description": "Clear dialogue with AI noise gate, keyboard suppression, sibilance reduction, and automatic leveling for Zoom, Teams, and Google Meet.",
        "delta": {
            "dsp": {
                "chain": ["highpass", "webrtc_aec", "transient_removal", "noise_gate", "rnnoise", "deesser", "agc", "limiter"],
                "vad_threshold": 0.35,
                "highpass": {"cutoff_hz": 90.0},
                "transient_removal": {"threshold_ratio": 2.5},
                "noise_gate": {"threshold_db": -36.0},
                "deesser": {"threshold_db": -16.0, "ratio": 3.5},
                "agc": {"target_db": -14.0, "max_gain_db": 10.0},
            },
        },
    },
    "Broadcasting": {
        "description": "Warm, polished studio vocal profile with transparent expansion, sibilance control, and broadcast compression for podcasting and streaming.",
        "delta": {
            "dsp": {
                "chain": ["highpass", "noise_gate", "rnnoise", "deesser", "compressor", "limiter"],
                "highpass": {"cutoff_hz": 75.0},
                "noise_gate": {
                    "threshold_db": -42.0,
                    "floor_db": -60.0,
                    "hold_ms": 120.0,
                    "release_ms": 220.0,
                },
                "deesser": {
                    "low_hz": 5500.0,
                    "high_hz": 8500.0,
                    "threshold_db": -16.0,
                    "ratio": 3.5,
                },
                "compressor": {
                    "threshold_db": -18.0,
                    "ratio": 3.5,
                    "makeup_gain_db": 3.0,
                    "attack_ms": 12.0,
                },
                "agc": {"max_gain_db": 8.0},
            },
        },
    },
}


def _build_default_presets() -> dict[str, dict[str, Any]]:
    template = _get_default_bus_template()
    presets: dict[str, dict[str, Any]] = {}
    for name, spec in _PRESET_DELTAS.items():
        bus_cfg = _merge(template, spec["delta"])
        presets[name] = extract_bus_preset(
            bus_cfg,
            name=name,
            description=spec["description"],
        )
    return presets


@functools.lru_cache(maxsize=1)
def _get_default_presets() -> dict[str, dict[str, Any]]:
    return _build_default_presets()


def __getattr__(name: str) -> Any:
    if name == "DEFAULT_PRESETS":
        return _get_default_presets()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def sanitize_preset_name(name: str) -> str:
    """Strip illegal characters and normalize name for filesystem storage."""
    clean = re.sub(r'[\x00-\x1f\\/*?:"<>|]', "", name)
    clean = re.sub(r"\s+", " ", clean).strip(" .")
    if not clean or clean.upper() in _WINDOWS_RESERVED_NAMES:
        return "Untitled Preset"
    return clean


class PresetManager:
    """Manages reading, writing, and lifecycle of dynamic preset profile JSON files."""

    extract_bus_preset = staticmethod(extract_bus_preset)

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
                for name, data in _get_default_presets().items():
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
            default_presets = _get_default_presets()
            if name in default_presets:
                return copy.deepcopy(default_presets[name])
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
            engine_in = bus_data.get("engine", {})
        else:
            if dsp_data is None:
                dsp_data = {}
            engine_in = settings.get("engine", {})

        engine_fallback = _get_default_bus_template().get("engine", {})
        if isinstance(engine_in, dict):
            engine_payload = {**engine_fallback, **copy.deepcopy(engine_in)}
        else:
            engine_payload = copy.deepcopy(engine_fallback)

        payload = {
            "name": clean_name,
            "description": description or settings.get("description", f"Custom preset: {clean_name}"),
            "dsp": copy.deepcopy(dsp_data),
            "engine": engine_payload,
        }

        ensure_dir(self._dir)
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        atomic_replace(temp_path, path)
        return clean_name

    def create_preset(
        self,
        name: str,
        settings: dict[str, Any],
        description: str = "",
    ) -> str:
        """Create a new preset file from the provided settings."""
        clean_name = sanitize_preset_name(name)
        if self.has_preset(clean_name):
            raise FileExistsError(f"Preset '{clean_name}' already exists.")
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
        """Rename a preset file on disk (safe for case-only renames on NTFS)."""
        clean_old = sanitize_preset_name(old_name)
        clean_new = sanitize_preset_name(new_name)
        if clean_old == clean_new:
            return clean_new
        if not self.has_preset(clean_old):
            raise FileNotFoundError(f"Preset '{clean_old}' not found.")
        is_case_only = clean_old.lower() == clean_new.lower()
        if not is_case_only and self.has_preset(clean_new):
            raise FileExistsError(f"Preset '{clean_new}' already exists.")
        old_path = self._dir / f"{clean_old}.json"
        new_path = self._dir / f"{clean_new}.json"
        data = self.load_preset(clean_old)
        data["name"] = clean_new
        if is_case_only:
            staging = self._dir / f".{clean_new}.rename.tmp"
            moved_to_staging = False
            if old_path.is_file():
                old_path.rename(staging)
                moved_to_staging = True
            try:
                self.save_preset(clean_new, data, description=data.get("description", ""))
            except Exception:
                if moved_to_staging and staging.is_file() and not old_path.exists():
                    staging.rename(old_path)
                raise
            if staging.is_file():
                staging.unlink()
        else:
            self.save_preset(clean_new, data, description=data.get("description", ""))
            if old_path.is_file() and old_path.resolve() != new_path.resolve():
                old_path.unlink()
        return clean_new
