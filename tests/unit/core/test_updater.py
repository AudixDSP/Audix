"""Pure unit tests for core.updater (no external network, no UI widgets)."""

from __future__ import annotations

import copy
import hashlib
import http.server
import json
import shutil
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from core.resource_manager import DownloadCancelledError
from core.updater import (
    CHECKSUMS_ASSET_NAME,
    INSTALLER_ASSET_NAME,
    ReleaseInfo,
    UpdateCheckError,
    check_for_update,
    download_and_verify_installer,
    is_newer_version,
    parse_release_payload,
    parse_semver,
)
from utils.config_schema import validate_settings
from utils.constants import DEV_FALLBACK_VERSION, get_app_version
from utils.paths import bundled_root


@contextmanager
def _serve_dir(directory: Path) -> Iterator[str]:
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_parse_semver_and_comparison() -> None:
    assert parse_semver("v1.2.3") == (1, 2, 3)
    assert parse_semver("V2.0.10") == (2, 0, 10)
    assert parse_semver("1.0.0") == (1, 0, 0)

    assert is_newer_version("v1.0.1", "1.0.0") is True
    assert is_newer_version("v1.2.0", "1.1.9") is True
    assert is_newer_version("v2.0.0", "1.9.9") is True
    assert is_newer_version("v1.0.0", "1.0.0") is False
    assert is_newer_version("v0.9.9", "1.0.0") is False

    for invalid in ("", "1.0", "1.0.0-rc1", "abc", "1.2.3.4"):
        with pytest.raises(ValueError):
            parse_semver(invalid)


def test_parse_release_payload_validation() -> None:
    valid_payload = {
        "tag_name": "v1.2.0",
        "draft": False,
        "prerelease": False,
        "body": "Bug fixes and improvements.",
        "html_url": "https://github.com/AudixDSP/Audix/releases/tag/v1.2.0",
        "assets": [
            {
                "name": INSTALLER_ASSET_NAME,
                "size": 123456,
                "browser_download_url": "https://github.com/AudixDSP/Audix/releases/download/v1.2.0/Audix-Setup.exe",
            },
            {
                "name": CHECKSUMS_ASSET_NAME,
                "size": 84,
                "browser_download_url": "https://github.com/AudixDSP/Audix/releases/download/v1.2.0/SHA256SUMS.txt",
            },
        ],
    }

    info = parse_release_payload(valid_payload)
    assert info.version == "1.2.0"
    assert info.tag_name == "v1.2.0"
    assert info.release_notes == "Bug fixes and improvements."
    assert info.installer_size_bytes == 123456
    assert info.html_url.endswith("/v1.2.0")

    draft_payload = copy.deepcopy(valid_payload)
    draft_payload["draft"] = True
    with pytest.raises(ValueError, match="draft or prerelease"):
        parse_release_payload(draft_payload)

    pre_payload = copy.deepcopy(valid_payload)
    pre_payload["prerelease"] = True
    with pytest.raises(ValueError, match="draft or prerelease"):
        parse_release_payload(pre_payload)

    missing_installer = copy.deepcopy(valid_payload)
    missing_installer["assets"] = [valid_payload["assets"][1]]
    with pytest.raises(ValueError, match=INSTALLER_ASSET_NAME):
        parse_release_payload(missing_installer)

    missing_sums = copy.deepcopy(valid_payload)
    missing_sums["assets"] = [valid_payload["assets"][0]]
    with pytest.raises(ValueError, match=CHECKSUMS_ASSET_NAME):
        parse_release_payload(missing_sums)


def test_check_for_update_local_http(tmp_path: Path) -> None:
    serve_root = tmp_path / "api"
    serve_root.mkdir()
    release_file = serve_root / "latest.json"
    release_file.write_text(
        json.dumps(
            {
                "tag_name": "v2.0.0",
                "draft": False,
                "prerelease": False,
                "body": "Major update",
                "assets": [
                    {
                        "name": INSTALLER_ASSET_NAME,
                        "size": 100,
                        "browser_download_url": "https://example.com/Audix-Setup.exe",
                    },
                    {
                        "name": CHECKSUMS_ASSET_NAME,
                        "size": 80,
                        "browser_download_url": "https://example.com/SHA256SUMS.txt",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    with _serve_dir(serve_root) as base_url:
        found = check_for_update(current_version="1.0.0", release_url=f"{base_url}/latest.json")
        assert isinstance(found, ReleaseInfo)
        assert found.version == "2.0.0"

        none_when_same = check_for_update(current_version="2.0.0", release_url=f"{base_url}/latest.json")
        assert none_when_same is None

        with pytest.raises(UpdateCheckError, match="HTTP 404"):
            check_for_update(current_version="1.0.0", release_url=f"{base_url}/missing.json")


def test_download_and_verify_installer_success_mismatch_and_cancel(tmp_path: Path) -> None:
    serve_root = tmp_path / "dl"
    serve_root.mkdir()
    installer_bytes = b"MZ" + b"\x90" * 4096
    installer_src = serve_root / INSTALLER_ASSET_NAME
    installer_src.write_bytes(installer_bytes)
    real_digest = hashlib.sha256(installer_bytes).hexdigest()
    sums_file = serve_root / CHECKSUMS_ASSET_NAME
    sums_file.write_text(f"{real_digest}  {INSTALLER_ASSET_NAME}\n", encoding="utf-8")

    with _serve_dir(serve_root) as base_url:
        release = ReleaseInfo(
            version="2.0.0",
            tag_name="v2.0.0",
            release_notes="",
            installer_url=f"{base_url}/{INSTALLER_ASSET_NAME}",
            checksums_url=f"{base_url}/{CHECKSUMS_ASSET_NAME}",
            installer_size_bytes=len(installer_bytes),
            html_url="",
        )

        progress_events: list[tuple[int, int]] = []
        downloaded_path = download_and_verify_installer(
            release,
            progress_cb=lambda done, total: progress_events.append((done, total)),
        )
        try:
            assert downloaded_path.is_file()
            assert downloaded_path.name == INSTALLER_ASSET_NAME
            assert downloaded_path.read_bytes() == installer_bytes
            assert progress_events[-1][0] == len(installer_bytes)
        finally:
            shutil.rmtree(downloaded_path.parent, ignore_errors=True)

        # Hash mismatch must delete the downloaded installer and raise ValueError
        sums_file.write_text(f"{'0' * 64}  {INSTALLER_ASSET_NAME}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            download_and_verify_installer(release)

        # Cancelled download must raise DownloadCancelledError
        cancel_ev = threading.Event()
        cancel_ev.set()
        with pytest.raises(DownloadCancelledError):
            download_and_verify_installer(release, cancel_event=cancel_ev)


def test_get_app_version_frozen_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_semver(get_app_version()) >= (0, 0, 0)
    assert parse_semver(DEV_FALLBACK_VERSION) == (0, 0, 0)

    import utils.paths as paths_mod

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "VERSION").write_text("2.4.1\n", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(paths_mod, "bundled_root", lambda: bundle_dir)
    assert get_app_version() == "2.4.1"


def test_check_for_updates_config_schema() -> None:
    defaults = json.loads((bundled_root() / "config-default.json").read_text(encoding="utf-8"))
    assert defaults["ui"]["check_for_updates"] is True
    validate_settings(defaults)

    bad = copy.deepcopy(defaults)
    bad["ui"]["check_for_updates"] = "yes"
    with pytest.raises(ValueError, match="check_for_updates"):
        validate_settings(bad)
