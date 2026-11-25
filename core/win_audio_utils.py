"""Shared Windows Core Audio (pycaw) endpoint enumeration helpers."""

from __future__ import annotations

import sys
from typing import Any

from utils.logger import get_logger

_logger = get_logger(__name__)


def enumerate_active_render_devices() -> list[Any]:
    """Return all active Windows Core Audio render (output) endpoints."""
    if sys.platform != "win32":
        return []
    from core.system_watch.platform.com import init_mta_com

    init_mta_com()
    try:
        from pycaw import pycaw as pc
    except ImportError:
        return []

    render_devs: list[Any] = []
    try:
        for dev in pc.AudioUtilities.GetAllDevices():
            if getattr(dev, "state", None) != pc.AudioDeviceState.Active:
                continue
            try:
                ep = dev._dev.QueryInterface(pc.IMMEndpoint)
                if ep.GetDataFlow() == pc.EDataFlow.eRender.value:
                    render_devs.append(dev)
            except Exception as exc:
                _logger.debug("Skipping non-endpoint Core Audio device: %s", exc)
    except Exception as exc:
        _logger.debug("Failed querying Core Audio render devices: %s", exc)
    return render_devs
