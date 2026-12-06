"""Shared audio-device enumeration, combo-box population, and index lookup helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from PyQt6.QtWidgets import QComboBox

from core.device_manager import AudioDeviceManager

DeviceKind = Literal["input", "output"]


def collect_audio_devices(
    kind: DeviceKind,
    device_manager: AudioDeviceManager | None,
    watch_bridge: Any | None = None,
    *,
    require_index: bool = False,
) -> list[tuple[str, int | None]]:
    """Collect ``(device_name, portaudio_index)`` pairs from watch bridge or device manager."""
    items: list[tuple[str, int | None]] = []
    if watch_bridge is not None and watch_bridge.devices:
        catalog = device_manager.get_cached_catalog() if device_manager is not None else None
        name_map = (
            (catalog.name_to_input_index if kind == "input" else catalog.name_to_output_index)
            if catalog is not None
            else {}
        )
        raw_devices = watch_bridge.input_devices if kind == "input" else watch_bridge.output_devices
        for dev in raw_devices:
            pa_idx = dev.portaudio_index if dev.portaudio_index is not None else name_map.get(dev.name.lower())
            if require_index and pa_idx is None:
                continue
            items.append((dev.name, pa_idx))
        return items

    if device_manager is not None:
        host_idx = device_manager.default_host_api_index()
        clean_ins, clean_outs = device_manager.get_clean_device_list(host_idx)
        source = clean_ins if kind == "input" else clean_outs
        return [(name, idx) for idx, name in source.items()]

    return items


def default_device_index(
    kind: DeviceKind,
    device_manager: AudioDeviceManager | None,
    watch_bridge: Any | None = None,
) -> int | None:
    """Return the system/API default PortAudio index for ``kind``, if known."""
    if device_manager is not None:
        return device_manager.default_input_device_index() if kind == "input" else device_manager.default_output_device_index()
    if watch_bridge is not None:
        dev = watch_bridge.default_input_device if kind == "input" else watch_bridge.default_output_device
        return dev.portaudio_index if dev is not None else None
    return None


def select_device_combo(
    combo: QComboBox,
    saved_name: str | None,
    default_index: int | None = None,
) -> tuple[str, bool]:
    """Select an item in an already-populated device combo by saved name, default index, or row 0.

    Returns ``(selected_text, matched_saved_name)``.
    """
    combo.blockSignals(True)
    matched_saved = False
    try:
        selected_idx = -1
        if saved_name:
            for i in range(combo.count()):
                if combo.itemText(i) == saved_name:
                    selected_idx = i
                    matched_saved = True
                    break

        if selected_idx >= 0:
            combo.setCurrentIndex(selected_idx)
        else:
            idx = combo.findData(default_index) if default_index is not None else -1
            if idx >= 0:
                combo.setCurrentIndex(idx)
            elif combo.count() > 0:
                combo.setCurrentIndex(0)
        return combo.currentText(), matched_saved
    finally:
        combo.blockSignals(False)


def populate_device_combo(
    combo: QComboBox,
    items: Sequence[tuple[str, int | None]],
    saved_name: str | None,
    default_index: int | None = None,
) -> tuple[str, bool]:
    """Populate a device combo with ``(name, index)`` pairs and apply selection."""
    combo.blockSignals(True)
    try:
        combo.clear()
        for name, idx in items:
            combo.addItem(name, idx)
    finally:
        combo.blockSignals(False)
    return select_device_combo(combo, saved_name, default_index)


def resolve_combo_device_index(
    combo: QComboBox,
    kind: DeviceKind,
    device_manager: AudioDeviceManager | None,
) -> int | None:
    """Resolve the active PortAudio device index from combo item data or cached catalog name."""
    idx = combo.currentIndex()
    if idx < 0:
        return None
    data = combo.itemData(idx)
    if isinstance(data, int) and not isinstance(data, bool):
        return data
    if device_manager is None:
        return None
    name = combo.itemText(idx)
    catalog = device_manager.get_cached_catalog()
    name_map = catalog.name_to_input_index if kind == "input" else catalog.name_to_output_index
    return name_map.get(name.lower())
