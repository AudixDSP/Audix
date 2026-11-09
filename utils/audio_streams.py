"""Audio stream lifecycle and cleanup utilities."""
from __future__ import annotations

from typing import Any

import sounddevice as sd

from utils.logger import get_logger

_logger = get_logger(__name__)

_STREAM_TEARDOWN_ERRORS = (OSError, RuntimeError, sd.PortAudioError)


def stop_and_close(stream: Any, name: str = "audio stream") -> None:
    """Safely stop and close an audio stream, logging warnings gracefully.

    Handles sounddevice Streams, PyAudio streams, and test mock stream objects.
    Ensures both stop and close are attempted even if stop raises an exception.
    """
    if stream is None:
        return

    # Attempt to stop the stream
    try:
        if hasattr(stream, "stop"):
            stream.stop()
        elif hasattr(stream, "stop_stream"):
            stream.stop_stream()
    except _STREAM_TEARDOWN_ERRORS as exc:
        _logger.debug("Expected error while stopping %s: %s", name, exc, exc_info=True)
    except Exception as exc:
        _logger.warning("Failed to stop %s: %s", name, exc, exc_info=True)

    # Attempt to close the stream regardless of stop result
    try:
        if hasattr(stream, "close"):
            stream.close()
    except _STREAM_TEARDOWN_ERRORS as exc:
        _logger.debug("Expected error while closing %s: %s", name, exc, exc_info=True)
    except Exception as exc:
        _logger.warning("Failed to close %s: %s", name, exc, exc_info=True)
