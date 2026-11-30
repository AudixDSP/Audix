"""Windows audio process discovery helpers for WASAPI Process Loopback capture."""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from utils.logger import get_logger

_logger = get_logger(__name__)

# Minimum Windows build for AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK / proctap (Windows Build 20348+)
_MIN_WINDOWS_BUILD = 20348


def is_app_audio_supported() -> tuple[bool, str]:
    """Feature-detect whether WASAPI Process Loopback is supported on this system."""
    if sys.platform != "win32":
        return False, "App Audio capture requires Windows 10 (Build 2004+) or Windows 11."

    try:
        win_ver = sys.getwindowsversion()
        if win_ver.major < 10 or (win_ver.major == 10 and win_ver.build < _MIN_WINDOWS_BUILD):
            return (
                False,
                f"Windows 10 Build {_MIN_WINDOWS_BUILD}+ required (current build: {win_ver.build}).",
            )
    except (OSError, AttributeError) as exc:
        return False, f"Failed detecting Windows version: {exc}"

    try:
        import proctap  # noqa: F401
    except ImportError as exc:
        return False, f"proc-tap library unavailable: {exc}"

    try:
        import pycaw  # noqa: F401
    except ImportError as exc:
        return False, f"pycaw library unavailable: {exc}"

    try:
        import psutil  # noqa: F401
    except ImportError as exc:
        return False, f"psutil library unavailable: {exc}"

    return True, "Supported"


def find_root_process(pid: int, expected_name: str | None = None) -> int:
    """Find the topmost ancestor process sharing the same executable name."""
    if sys.platform != "win32" or pid <= 0:
        return pid

    try:
        import psutil
    except ImportError:
        return pid

    try:
        current = psutil.Process(pid)
        target_name = (expected_name or current.name()).lower().strip()
        root_proc = current

        while True:
            parent = root_proc.parent()
            if parent is None:
                break
            try:
                pname = parent.name().lower().strip()
                if pname == target_name:
                    root_proc = parent
                else:
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                break

        return root_proc.pid
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
        return pid


def get_exe_file_description(exe_path: str) -> str | None:
    """Query the Windows FileDescription metadata string from an executable via ctypes."""
    if sys.platform != "win32":
        return None
    if not isinstance(exe_path, (str, Path)) or hasattr(exe_path, "_mock_name"):
        return None
    clean_path = str(exe_path)
    if not clean_path or not os.path.isfile(clean_path):
        return None
    try:
        import ctypes
        from ctypes import wintypes

        version = ctypes.windll.version

        size = version.GetFileVersionInfoSizeW(clean_path, None)
        if not size:
            return None

        res = ctypes.create_string_buffer(size)
        if not version.GetFileVersionInfoW(clean_path, 0, size, res):
            return None

        u_len = wintypes.UINT()
        trans_ptr = ctypes.c_void_p()

        if (
            version.VerQueryValueW(
                res,
                r"\VarFileInfo\Translation",
                ctypes.byref(trans_ptr),
                ctypes.byref(u_len),
            )
            and u_len.value >= 4
            and trans_ptr.value
        ):
            trans = ctypes.cast(trans_ptr, ctypes.POINTER(wintypes.WORD))
            lang = trans[0]
            codepage = trans[1]
            sub_block = rf"\StringFileInfo\{lang:04x}{codepage:04x}\FileDescription"
        else:
            sub_block = r"\StringFileInfo\040904b0\FileDescription"

        desc_ptr = ctypes.c_void_p()
        desc_len = wintypes.UINT()
        if (
            version.VerQueryValueW(
                res,
                sub_block,
                ctypes.byref(desc_ptr),
                ctypes.byref(desc_len),
            )
            and desc_ptr.value
        ):
            desc = ctypes.wstring_at(desc_ptr.value)
            if desc and desc.strip():
                return desc.strip()
    except (OSError, RuntimeError, ValueError, AttributeError) as exc:
        _logger.debug("Failed querying exe file description for %s: %s", exe_path, exc)
    return None


@dataclass(frozen=True)
class AudioProcessInfo:
    """Core enumeration record for a running audio application."""

    process_name: str  # normalized lowercase executable name (e.g. 'spotify.exe')
    display_name: str  # friendly display name (e.g. 'Spotify')
    root_pid: int  # topmost ancestor PID sharing the executable name
    exe_path: str  # absolute executable path

    @property
    def name(self) -> str:
        return self.process_name

    @property
    def pid(self) -> int:
        return self.root_pid

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_name": self.process_name,
            "name": self.process_name,
            "display_name": self.display_name,
            "root_pid": self.root_pid,
            "pid": self.root_pid,
            "exe_path": self.exe_path,
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]


def enumerate_audio_processes() -> list[AudioProcessInfo]:
    """Enumerate running processes that have active WASAPI audio sessions.

    Guarantees COM-safety on any calling thread via MTA COM helper.
    Does NOT call CoUninitialize per call, preventing premature teardown.
    Releases COM references deterministically; one failing session never aborts the rest.
    """
    if sys.platform != "win32":
        return []

    from core.system_watch.platform.com import init_mta_com

    init_mta_com()

    try:
        import psutil
        from pycaw.pycaw import AudioUtilities

        own_pid = os.getpid()
        apps_by_name: dict[str, AudioProcessInfo] = {}

        try:
            sessions = AudioUtilities.GetAllSessions()
        except (OSError, RuntimeError) as exc:
            _logger.warning("Failed enumerating WASAPI audio sessions: %s", exc)
            return []

        for session in sessions:
            proc = None
            try:
                proc = session.Process
                if proc is None:
                    continue
                pid = session.ProcessId
                if pid == 0 or pid == own_pid:
                    continue
                raw_name = proc.name()
                if not raw_name:
                    continue
                pname = raw_name.lower().strip()
                if pname in apps_by_name:
                    continue

                root_pid = find_root_process(pid, pname)

                exe_path = ""
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                    raw_exe = psutil.Process(root_pid).exe()
                    if isinstance(raw_exe, (str, Path)) and not hasattr(raw_exe, "_mock_name"):
                        exe_path = str(raw_exe)
                if not exe_path:
                    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError, AttributeError):
                        raw_exe = proc.exe()
                        if isinstance(raw_exe, (str, Path)) and not hasattr(raw_exe, "_mock_name"):
                            exe_path = str(raw_exe)

                display_name = ""
                sess_disp = str(getattr(session, "DisplayName", "") or "").strip()
                if sess_disp and not sess_disp.startswith("@"):
                    display_name = sess_disp
                elif exe_path:
                    file_desc = get_exe_file_description(exe_path)
                    if file_desc:
                        display_name = file_desc

                if not display_name:
                    stem = Path(pname).stem
                    display_name = stem.capitalize() if stem.islower() else stem

                apps_by_name[pname] = AudioProcessInfo(
                    process_name=pname,
                    display_name=display_name,
                    root_pid=root_pid,
                    exe_path=exe_path,
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                continue
            finally:
                del proc
                del session

        return sorted(apps_by_name.values(), key=lambda a: a.display_name.lower())
    except (OSError, RuntimeError) as exc:
        _logger.warning("Unexpected error in enumerate_audio_processes: %s", exc)
        return []


__all__ = [
    "AudioProcessInfo",
    "enumerate_audio_processes",
    "find_root_process",
    "get_exe_file_description",
    "is_app_audio_supported",
]
