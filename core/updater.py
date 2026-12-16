"""GitHub Releases auto-updater core logic for Audix."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.resource_manager import (
    DownloadCancelledError,
    parse_sha256_sums,
    stream_download,
    verify_file_sha256,
)
from utils.constants import get_app_version

GITHUB_LATEST_RELEASE_URL = "https://api.github.com/repos/AudixDSP/Audix/releases/latest"
INSTALLER_ASSET_NAME = "Audix-Setup.exe"
CHECKSUMS_ASSET_NAME = "SHA256SUMS.txt"

_SEMVER_RE = re.compile(r"^[vV]?(\d+)\.(\d+)\.(\d+)$")
_CHECK_TIMEOUT_S = 15.0
_DOWNLOAD_TIMEOUT_S = 120.0


def _user_agent() -> str:
    return f"Audix-Updater/{get_app_version()}"


class UpdateCheckError(RuntimeError):
    """Raised when querying or parsing the latest GitHub release fails."""


@dataclass(frozen=True)
class ReleaseInfo:
    """Validated metadata for a stable GitHub release with installer and checksums."""

    version: str
    tag_name: str
    release_notes: str
    installer_url: str
    checksums_url: str
    installer_size_bytes: int
    html_url: str


def parse_semver(raw: str) -> tuple[int, int, int]:
    """Parse ``vX.Y.Z`` or ``X.Y.Z`` into a ``(major, minor, patch)`` tuple."""
    match = _SEMVER_RE.fullmatch(raw.strip())
    if match is None:
        raise ValueError(f"Invalid semantic version: {raw!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def is_newer_version(candidate: str, current: str | None = None) -> bool:
    """Return True if ``candidate`` is strictly newer than ``current``."""
    effective_current = get_app_version() if current is None else current
    return parse_semver(candidate) > parse_semver(effective_current)


def _validate_download_url(raw_url: Any, asset_name: str) -> str:
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError(f"Release asset {asset_name!r} is missing 'browser_download_url'")
    parsed = urllib.parse.urlsplit(raw_url.strip())
    if parsed.scheme == "https" and parsed.netloc:
        return raw_url.strip()
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost"):
        return raw_url.strip()
    raise ValueError(f"Unsupported download URL for {asset_name!r}: {raw_url!r}")


def parse_release_payload(payload: Any) -> ReleaseInfo:
    """Parse and validate a GitHub Releases API JSON response object."""
    if not isinstance(payload, dict):
        raise ValueError("Invalid GitHub release payload: expected JSON object")
    if bool(payload.get("draft")) or bool(payload.get("prerelease")):
        raise ValueError("Latest release is marked as draft or prerelease")

    raw_tag = payload.get("tag_name")
    if not isinstance(raw_tag, str) or not raw_tag.strip():
        raise ValueError("Release payload missing 'tag_name'")
    major, minor, patch = parse_semver(raw_tag)
    normalized_version = f"{major}.{minor}.{patch}"

    assets = payload.get("assets")
    if not isinstance(assets, list):
        raise ValueError("Release payload missing 'assets' list")

    by_name: dict[str, dict[str, Any]] = {}
    for asset in assets:
        if isinstance(asset, dict):
            name = asset.get("name")
            if isinstance(name, str) and name in (INSTALLER_ASSET_NAME, CHECKSUMS_ASSET_NAME):
                by_name[name] = asset

    if INSTALLER_ASSET_NAME not in by_name:
        raise ValueError(f"Release {raw_tag} is missing required asset {INSTALLER_ASSET_NAME!r}")
    if CHECKSUMS_ASSET_NAME not in by_name:
        raise ValueError(f"Release {raw_tag} is missing required asset {CHECKSUMS_ASSET_NAME!r}")

    installer_asset = by_name[INSTALLER_ASSET_NAME]
    checksums_asset = by_name[CHECKSUMS_ASSET_NAME]

    installer_url = _validate_download_url(installer_asset.get("browser_download_url"), INSTALLER_ASSET_NAME)
    checksums_url = _validate_download_url(checksums_asset.get("browser_download_url"), CHECKSUMS_ASSET_NAME)
    raw_size = installer_asset.get("size", 0)
    installer_size = int(raw_size) if isinstance(raw_size, int) and raw_size >= 0 else 0

    body = payload.get("body")
    release_notes = body.strip() if isinstance(body, str) else ""
    html_url = payload.get("html_url")

    return ReleaseInfo(
        version=normalized_version,
        tag_name=raw_tag.strip(),
        release_notes=release_notes,
        installer_url=installer_url,
        checksums_url=checksums_url,
        installer_size_bytes=installer_size,
        html_url=html_url.strip() if isinstance(html_url, str) else "",
    )


def check_for_update(
    *,
    current_version: str | None = None,
    release_url: str = GITHUB_LATEST_RELEASE_URL,
    timeout: float = _CHECK_TIMEOUT_S,
) -> ReleaseInfo | None:
    """Query GitHub Releases for a newer stable release, returning ``None`` if up to date."""
    req = urllib.request.Request(
        release_url,
        headers={
            "User-Agent": _user_agent(),
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw_bytes = response.read()
    except urllib.error.HTTPError as exc:
        raise UpdateCheckError(f"GitHub API returned HTTP {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise UpdateCheckError(f"Network error while checking for updates: {exc.reason}") from exc
    except OSError as exc:
        raise UpdateCheckError(f"Failed to connect to GitHub API: {exc}") from exc

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
        release = parse_release_payload(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise UpdateCheckError(f"Invalid release metadata received: {exc}") from exc

    if is_newer_version(release.version, current_version):
        return release
    return None


def download_and_verify_installer(
    release: ReleaseInfo,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download ``Audix-Setup.exe`` and ``SHA256SUMS.txt`` to a temp folder and verify SHA-256."""
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError("Update download cancelled.")

    temp_dir = Path(tempfile.mkdtemp(prefix="audix-update-"))
    checksums_path = temp_dir / CHECKSUMS_ASSET_NAME
    installer_path = temp_dir / INSTALLER_ASSET_NAME

    try:
        ua = _user_agent()
        stream_download(
            release.checksums_url,
            checksums_path,
            user_agent=ua,
            timeout=_DOWNLOAD_TIMEOUT_S,
            cancel_event=cancel_event,
        )
        stream_download(
            release.installer_url,
            installer_path,
            user_agent=ua,
            timeout=_DOWNLOAD_TIMEOUT_S,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

        expected_sha256 = parse_sha256_sums(
            checksums_path.read_text(encoding="utf-8"),
            INSTALLER_ASSET_NAME,
        )
        verify_file_sha256(installer_path, expected_sha256)

        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Update download cancelled.")
    except BaseException:
        if installer_path.exists():
            installer_path.unlink(missing_ok=True)
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return installer_path


def launch_installer_detached(installer_path: Path) -> subprocess.Popen[bytes]:
    """Start the downloaded Inno Setup installer silently and detached from this process."""
    if not installer_path.is_file():
        raise FileNotFoundError(f"Installer executable not found: {installer_path}")

    cmd = [
        str(installer_path),
        "/SILENT",
        "/CLOSEAPPLICATIONS",
        "/NORESTART",
        "/SP-",
        "/RELAUNCH",
    ]
    if sys.platform == "win32":
        creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        return subprocess.Popen(
            cmd,
            cwd=str(installer_path.parent),
            creationflags=creationflags,
            close_fds=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    return subprocess.Popen(
        cmd,
        cwd=str(installer_path.parent),
        start_new_session=True,
        close_fds=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
