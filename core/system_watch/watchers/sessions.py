"""Audio sessions watcher tracking running applications with active audio sessions."""

from __future__ import annotations

from collections.abc import Mapping

from core.app_audio import enumerate_audio_processes
from core.system_watch.types import WATCHER_AUDIO_SESSIONS, AudioSessionItem
from core.system_watch.watcher import Watcher
from utils.logger import get_logger

_logger = get_logger(__name__)


class AudioSessionsWatcher(Watcher[AudioSessionItem]):
    """Monitors running applications that have active WASAPI audio sessions.

    Uses COM-safe enumeration resolving topmost root process IDs for Chromium/Electron
    process-tree capture.
    """

    def __init__(self, base_poll_interval: float = 2.0) -> None:
        self._base_poll_interval = max(0.5, float(base_poll_interval))

    @property
    def key(self) -> str:
        return WATCHER_AUDIO_SESSIONS

    @property
    def base_poll_interval(self) -> float:
        return self._base_poll_interval

    def snapshot(self) -> Mapping[str, AudioSessionItem]:
        """Produce an immutable mapping of process_name -> AudioSessionItem."""
        procs = enumerate_audio_processes()
        snapshot: dict[str, AudioSessionItem] = {}
        for p in procs:
            item = AudioSessionItem(
                process_name=p.process_name,
                display_name=p.display_name,
                root_pid=p.root_pid,
                exe_path=p.exe_path,
            )
            snapshot[p.process_name] = item
        return snapshot
