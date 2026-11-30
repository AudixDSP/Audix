"""Qt message handler integration forwarding PyQt6 log messages into Python logging."""

from __future__ import annotations

import logging
from typing import Any

from utils.logger import get_logger

_logger = get_logger("audix")


def install_qt_message_handler() -> None:
    """Install a Qt message handler routing Qt messages to the PyQt6 logger."""
    try:
        from PyQt6.QtCore import QtMsgType, qInstallMessageHandler

        def _handler(msg_type: QtMsgType, _context: Any, message: str | None) -> None:
            qt_logger = logging.getLogger("PyQt6")
            if msg_type == QtMsgType.QtFatalMsg:
                qt_logger.critical("%s", message)
            elif msg_type == QtMsgType.QtCriticalMsg:
                qt_logger.error("%s", message)
            elif msg_type == QtMsgType.QtWarningMsg:
                qt_logger.warning("%s", message)
            elif msg_type == QtMsgType.QtInfoMsg:
                qt_logger.info("%s", message)
            else:
                qt_logger.debug("%s", message)

        qInstallMessageHandler(_handler)
    except (ImportError, RuntimeError) as exc:
        _logger.debug("Qt message handler installation bypassed: %s", exc)
