"""Pure unit tests for core.resource_manager."""

from __future__ import annotations

import hashlib
import http.server
import json
import logging
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import core.resource_manager as rm_mod
from core.resource_manager import (
    DownloadCancelledError,
    ResourceCategory,
    ResourceInUseError,
    ResourceManager,
    format_bytes,
)
from dsp.filters.voice_isolation.enrollment import VoiceprintStore
from utils.paths import bundled_root


def _build_zip(dest: Path, members: dict[str, bytes]) -> str:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


@contextmanager
def _serve_dir(directory: Path) -> Iterator[str]:
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        addr = server.server_address
        yield f"http://{addr[0]}:{addr[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.fixture()
def isolated_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    dirs = {
        "models": tmp_path / "models",
        "vst3": tmp_path / "vst3",
        "ir_profiles": tmp_path / "ir_profiles",
        "voiceprints": tmp_path / "voiceprints",
        "logs": tmp_path / "logs",
    }
    monkeypatch.setattr(rm_mod, "user_models_dir", lambda: dirs["models"])
    monkeypatch.setattr(rm_mod, "user_vst3_dir", lambda: dirs["vst3"])
    monkeypatch.setattr(rm_mod, "user_ir_dir", lambda: dirs["ir_profiles"])
    monkeypatch.setattr(rm_mod, "user_logs_dir", lambda: dirs["logs"])
    return dirs


def test_format_bytes() -> None:
    assert format_bytes(0) == "0 B"
    assert format_bytes(512) == "512 B"
    assert format_bytes(1024) == "1.0 KB"
    assert format_bytes(1024 * 1024 * 5) == "5.0 MB"


def test_load_model_pack_spec_reads_real_manifest() -> None:
    mgr = ResourceManager(manifest_path=bundled_root() / "deps-manifest.json")

    df_url, df_sums, df_files = mgr.load_model_pack_spec("deepfilter")
    assert "deepfilter-builder" in df_url
    assert "SHA256SUMS.txt" in df_sums
    assert "lib/df.dll" not in df_files
    assert df_files == {
        "models/DeepFilterNet3.tar.gz": "DeepFilterNet3.tar.gz",
        "models/DeepFilterNet3-LL.tar.gz": "DeepFilterNet3-LL.tar.gz",
    }

    vi_url, _, vi_files = mgr.load_model_pack_spec("voice_isolation")
    assert "voice-isolation-builder" in vi_url
    assert vi_files == {
        "chunk_int8.onnx": "chunk_int8.onnx",
        "chunk_fp16.onnx": "chunk_fp16.onnx",
        "enroll/enroll.onnx": "enroll/enroll.onnx",
        "enroll/enroll_fp16.onnx": "enroll/enroll_fp16.onnx",
    }


def test_download_model_pack_verifies_sha256_and_preserves_subdirs(
    tmp_path: Path,
    isolated_storage: dict[str, Path],
) -> None:
    serve_root = tmp_path / "server"
    serve_root.mkdir()
    zip_path = serve_root / "voice-isolation-models.zip"
    digest = _build_zip(
        zip_path,
        {
            "chunk_int8.onnx": b"int8-data",
            "chunk_fp16.onnx": b"fp16-data",
            "enroll/enroll.onnx": b"enroll-data",
            "enroll/enroll_fp16.onnx": b"enroll-fp16-data",
            "extra/ignored.txt": b"should-not-extract",
        },
    )
    (serve_root / "SHA256SUMS.txt").write_text(
        f"{digest}  voice-isolation-models.zip\n",
        encoding="utf-8",
    )

    with _serve_dir(serve_root) as base_url:
        manifest_path = tmp_path / "deps-manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "voice_isolation": {
                        "url": f"{base_url}/voice-isolation-models.zip",
                        "checksums_url": f"{base_url}/SHA256SUMS.txt",
                        "files": {
                            "chunk_int8.onnx": "assets/models/voice_isolation/chunk_int8.onnx",
                            "chunk_fp16.onnx": "assets/models/voice_isolation/chunk_fp16.onnx",
                            "enroll/enroll.onnx": "assets/models/voice_isolation/enroll/enroll.onnx",
                            "enroll/enroll_fp16.onnx": "assets/models/voice_isolation/enroll/enroll_fp16.onnx",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        mgr = ResourceManager(manifest_path=manifest_path)
        progress_events: list[tuple[int, int]] = []

        target = mgr.download_model_pack(
            "voice_isolation",
            progress_cb=lambda done, total: progress_events.append((done, total)),
        )

    assert target == isolated_storage["models"] / "voice_isolation"
    assert (target / "chunk_int8.onnx").read_bytes() == b"int8-data"
    assert (target / "enroll" / "enroll.onnx").read_bytes() == b"enroll-data"
    assert not (target / "extra" / "ignored.txt").exists()
    assert progress_events
    assert progress_events[-1][0] == zip_path.stat().st_size

    info = mgr.get_model_pack_info("voice_isolation")
    assert info.installed is True
    assert info.size_bytes == len(b"int8-data" + b"fp16-data" + b"enroll-data" + b"enroll-fp16-data")


def test_download_model_pack_rejects_sha256_mismatch(
    tmp_path: Path,
    isolated_storage: dict[str, Path],
) -> None:
    serve_root = tmp_path / "server"
    serve_root.mkdir()
    zip_path = serve_root / "deepfilter-windows-x64.zip"
    _build_zip(
        zip_path,
        {
            "lib/df.dll": b"dll",
            "models/DeepFilterNet3.tar.gz": b"df3",
            "models/DeepFilterNet3-LL.tar.gz": b"df3ll",
        },
    )
    (serve_root / "SHA256SUMS.txt").write_text(
        f"{'0' * 64}  deepfilter-windows-x64.zip\n",
        encoding="utf-8",
    )

    with _serve_dir(serve_root) as base_url:
        manifest_path = tmp_path / "deps-manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "deepfilter": {
                        "url": f"{base_url}/deepfilter-windows-x64.zip",
                        "checksums_url": f"{base_url}/SHA256SUMS.txt",
                        "files": {
                            "lib/df.dll": "bin/win_x64/df.dll",
                            "models/DeepFilterNet3.tar.gz": "assets/models/deepfilter/DeepFilterNet3.tar.gz",
                            "models/DeepFilterNet3-LL.tar.gz": "assets/models/deepfilter/DeepFilterNet3-LL.tar.gz",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        mgr = ResourceManager(manifest_path=manifest_path)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            mgr.download_model_pack("deepfilter")

    assert not (isolated_storage["models"] / "deepfilter").exists()


def test_download_model_pack_cancellation(
    tmp_path: Path,
    isolated_storage: dict[str, Path],
) -> None:
    serve_root = tmp_path / "server"
    serve_root.mkdir()
    zip_path = serve_root / "deepfilter-windows-x64.zip"
    digest = _build_zip(
        zip_path,
        {
            "models/DeepFilterNet3.tar.gz": b"x" * 2048,
            "models/DeepFilterNet3-LL.tar.gz": b"y" * 2048,
        },
    )
    (serve_root / "SHA256SUMS.txt").write_text(
        f"{digest}  deepfilter-windows-x64.zip\n",
        encoding="utf-8",
    )

    with _serve_dir(serve_root) as base_url:
        manifest_path = tmp_path / "deps-manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "deepfilter": {
                        "url": f"{base_url}/deepfilter-windows-x64.zip",
                        "checksums_url": f"{base_url}/SHA256SUMS.txt",
                        "files": {
                            "models/DeepFilterNet3.tar.gz": "assets/models/deepfilter/DeepFilterNet3.tar.gz",
                            "models/DeepFilterNet3-LL.tar.gz": "assets/models/deepfilter/DeepFilterNet3-LL.tar.gz",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        mgr = ResourceManager(manifest_path=manifest_path)
        cancel_event = threading.Event()
        cancel_event.set()
        with pytest.raises(DownloadCancelledError):
            mgr.download_model_pack("deepfilter", cancel_event=cancel_event)

    assert not (isolated_storage["models"] / "deepfilter").exists()


@pytest.mark.parametrize("bad_name", ["", ".", "..", "../secret", "a/b", "a\\b", "bad\x00name"])
def test_delete_resource_rejects_path_traversal(
    isolated_storage: dict[str, Path],
    bad_name: str,
) -> None:
    isolated_storage["ir_profiles"].mkdir(parents=True)
    mgr = ResourceManager()
    with pytest.raises(ValueError):
        mgr.delete_resource("ir_profiles", bad_name)


def test_uniform_in_use_guard_blocks_and_allows_deletion(
    isolated_storage: dict[str, Path],
) -> None:
    # Populate each category
    df_dir = isolated_storage["models"] / "deepfilter"
    df_dir.mkdir(parents=True)
    (df_dir / "DeepFilterNet3.tar.gz").write_bytes(b"df-model")

    vst_bundle = isolated_storage["vst3"] / "MyPlugin.vst3"
    vst_bundle.mkdir(parents=True)
    (vst_bundle / "plugin.dll").write_bytes(b"vst-bin")

    isolated_storage["ir_profiles"].mkdir(parents=True)
    ir_file = isolated_storage["ir_profiles"] / "room.wav"
    ir_file.write_bytes(b"wav-data")

    store = VoiceprintStore(isolated_storage["voiceprints"])
    store.save_profile("Alice", np.zeros(16000, dtype=np.float32), sample_rate=16000)

    config: dict[str, Any] = {
        "buses": {
            "bus_1": {
                "name": "Primary Bus",
                "dsp": {
                    "chain": ["deepfilter", "ir_1", "vst_1", "voice_isolation_tse"],
                    "deepfilter": {"enabled": True, "model_name": "DeepFilterNet3"},
                    "voice_isolation_tse": {
                        "enabled": True,
                        "profile_name": "Alice",
                        "model_name": "chunk_int8",
                    },
                    "instances": {
                        "ir_1": {"type": "ir_convolution", "ir_file": "room.wav"},
                        "vst_1": {"type": "vst3", "path": str(vst_bundle)},
                    },
                },
            }
        }
    }

    mgr = ResourceManager(
        config=config,
        manifest_path=bundled_root() / "deps-manifest.json",
        voiceprint_store=store,
    )

    checks: tuple[tuple[ResourceCategory, str], ...] = (
        ("models", "deepfilter"),
        ("vst3", "MyPlugin.vst3"),
        ("ir_profiles", "room.wav"),
        ("voiceprints", "Alice"),
    )
    for category, name in checks:
        with pytest.raises(ResourceInUseError, match="Primary Bus"):
            mgr.delete_resource(category, name)

    # Clear bus references -> deletion succeeds across all categories
    config["buses"]["bus_1"]["dsp"] = {"chain": [], "instances": {}}

    assert mgr.delete_resource("models", "deepfilter") is True
    assert not df_dir.exists()

    assert mgr.delete_resource("vst3", "MyPlugin.vst3") is True
    assert not vst_bundle.exists()

    assert mgr.delete_resource("ir_profiles", "room.wav") is True
    assert not ir_file.exists()

    assert mgr.delete_resource("voiceprints", "Alice") is True
    assert store.get_profile("Alice") is None


def test_logs_clear_category_preserves_active_handlers(
    isolated_storage: dict[str, Path],
) -> None:
    logs_dir = isolated_storage["logs"]
    logs_dir.mkdir(parents=True)
    active_log = logs_dir / "audix.log"
    crash_log = logs_dir / "crash.log"
    rotated_1 = logs_dir / "audix.log.1"
    rotated_2 = logs_dir / "audix.log.2"

    active_log.write_text("active", encoding="utf-8")
    crash_log.write_text("crash", encoding="utf-8")
    rotated_1.write_text("old-1", encoding="utf-8")
    rotated_2.write_text("old-22", encoding="utf-8")

    handler = logging.FileHandler(active_log, encoding="utf-8")
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    try:
        mgr = ResourceManager()
        items = mgr.list_resources("logs")
        by_name = {item.name: item for item in items}
        assert by_name["audix.log"].deletable is False
        assert by_name["crash.log"].deletable is False
        assert by_name["audix.log.1"].deletable is True
        assert by_name["audix.log.2"].deletable is True

        deleted_count, freed_bytes = mgr.clear_category("logs")
        assert deleted_count == 2
        assert freed_bytes == len("old-1") + len("old-22")
        assert active_log.exists()
        assert crash_log.exists()
        assert not rotated_1.exists()
        assert not rotated_2.exists()
    finally:
        root_logger.removeHandler(handler)
        handler.close()
