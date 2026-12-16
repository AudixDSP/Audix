"""Unified Storage & Model Resource Manager for Audix.

Manages downloadable AI model packs (from ``deps-manifest.json``) and user
storage categories under ``%APPDATA%\\Audix`` with SHA-256 verification,
cancellation, path-traversal protection, and uniform in-use bus guards.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
import threading
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dsp.filters.voice_isolation.enrollment import VoiceprintStore
from utils.paths import (
    atomic_replace,
    bundled_root,
    ensure_dir,
    user_ir_dir,
    user_logs_dir,
    user_models_dir,
    user_vst3_dir,
)

ResourceCategory = Literal["models", "vst3", "ir_profiles", "voiceprints", "logs"]

MODEL_PACK_LABELS: dict[str, str] = {
    "deepfilter": "DeepFilterNet3",
    "voice_isolation": "Voice Isolation (VoxLock)",
}

_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_USER_AGENT = "Audix-ResourceManager/1.0"


class DownloadCancelledError(RuntimeError):
    """Raised when a model pack download is cancelled via threading.Event."""


class ResourceInUseError(RuntimeError):
    """Raised when attempting to delete a resource currently referenced by a bus."""


@dataclass(frozen=True)
class ModelPackInfo:
    """Status and storage metadata for a downloadable AI model pack."""

    pack_id: str
    display_name: str
    installed: bool
    size_bytes: int
    target_dir: Path
    expected_files: tuple[str, ...]


@dataclass(frozen=True)
class ResourceItem:
    """Metadata for a single stored user resource item."""

    category: ResourceCategory
    name: str
    path: Path
    size_bytes: int
    in_use_by: tuple[str, ...] = ()
    deletable: bool = True


def format_bytes(size_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    size = float(max(0, size_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{int(size_bytes)} B"


def _validate_single_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid resource name: {name!r}")
    if "/" in cleaned or "\\" in cleaned or "\x00" in cleaned or ".." in cleaned:
        raise ValueError(f"Resource name contains forbidden path characters: {name!r}")
    return cleaned


def _resolve_within(root_dir: Path, name: str) -> Path:
    sanitized = _validate_single_name(name)
    root_resolved = root_dir.resolve()
    candidate = (root_resolved / sanitized).resolve()
    if candidate.parent != root_resolved:
        raise ValueError(f"Path traversal rejected for resource: {name!r}")
    return root_dir / sanitized


def _resolve_relative_within(root_dir: Path, rel_path: str) -> Path:
    normalized = rel_path.replace("\\", "/").strip("/")
    parts = [p for p in normalized.split("/") if p]
    if not parts or any(p in (".", "..") or "\x00" in p for p in parts):
        raise ValueError(f"Invalid relative resource path: {rel_path!r}")
    root_resolved = root_dir.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    if not candidate.is_relative_to(root_resolved) or candidate == root_resolved:
        raise ValueError(f"Path traversal rejected for relative path: {rel_path!r}")
    return root_dir.joinpath(*parts)


def _entry_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def _active_log_paths(logs_dir: Path) -> set[Path]:
    active: set[Path] = {(logs_dir / "crash.log").resolve()}
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.FileHandler):
            base = getattr(handler, "baseFilename", None)
            if isinstance(base, str) and base:
                active.add(Path(base).resolve())
    return active


def parse_sha256_sums(checksums_text: str, filename: str) -> str:
    """Extract the expected SHA-256 hex digest for ``filename`` from ``SHA256SUMS.txt``."""
    for line in checksums_text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        digest, entry_name = parts[0], parts[1].lstrip("*").strip()
        if Path(entry_name).name == filename:
            normalized = digest.lower()
            if len(normalized) != 64 or any(c not in "0123456789abcdef" for c in normalized):
                raise ValueError(f"Invalid SHA-256 digest for {filename!r} in SHA256SUMS.txt")
            return normalized
    raise ValueError(f"Checksum for {filename!r} not found in SHA256SUMS.txt")


def verify_file_sha256(file_path: Path, expected_digest: str) -> None:
    """Verify ``file_path`` matches ``expected_digest``, raising ``ValueError`` on mismatch."""
    with file_path.open("rb") as fh:
        actual_digest = hashlib.file_digest(fh, "sha256").hexdigest().lower()
    if actual_digest != expected_digest.lower():
        raise ValueError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected_digest.lower()}, got {actual_digest}"
        )


def stream_download(
    url: str,
    dest: Path,
    *,
    user_agent: str = _USER_AGENT,
    timeout: float = 120.0,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Stream-download ``url`` to ``dest`` with progress reporting and cancellation support."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as response, dest.open("wb") as out_fh:
        raw_len = response.headers.get("Content-Length") if response.headers else None
        total_bytes = int(raw_len) if raw_len and raw_len.isdigit() else 0
        downloaded = 0
        if progress_cb is not None:
            progress_cb(0, total_bytes)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")
            chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            out_fh.write(chunk)
            downloaded += len(chunk)
            if progress_cb is not None:
                progress_cb(downloaded, total_bytes)


class ResourceManager:
    """Manages downloadable AI model packs and user storage under ``%APPDATA%\\Audix``."""

    def __init__(
        self,
        *,
        config: Any | None = None,
        manifest_path: Path | None = None,
        voiceprint_store: VoiceprintStore | None = None,
    ) -> None:
        self._config = config
        self._manifest_path = Path(manifest_path) if manifest_path is not None else bundled_root() / "deps-manifest.json"
        self._voiceprint_store = voiceprint_store

    def _get_voiceprint_store(self) -> VoiceprintStore:
        if self._voiceprint_store is not None:
            return self._voiceprint_store
        return VoiceprintStore()

    def _get_buses_config(self) -> dict[str, Any]:
        if self._config is None:
            return {}
        if isinstance(self._config, Mapping):
            buses = self._config.get("buses", {})
            return dict(buses) if isinstance(buses, Mapping) else {}
        get_fn = getattr(self._config, "get", None)
        if callable(get_fn):
            try:
                buses = get_fn("buses")
                return dict(buses) if isinstance(buses, Mapping) else {}
            except KeyError:
                return {}
        return {}

    def load_model_pack_spec(self, pack_id: str) -> tuple[str, str, dict[str, str]]:
        """Load ``(url, checksums_url, {zip_member: rel_dest})`` for a model pack."""
        if pack_id not in MODEL_PACK_LABELS:
            raise ValueError(f"Unknown model pack: {pack_id!r}")
        raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid manifest root in {self._manifest_path}")
        entry = raw.get(pack_id)
        if not isinstance(entry, dict):
            raise ValueError(f"Model pack {pack_id!r} missing from {self._manifest_path}")

        url = entry.get("url")
        checksums_url = entry.get("checksums_url")
        files = entry.get("files")
        if not isinstance(url, str) or not url:
            raise ValueError(f"Model pack {pack_id!r} missing 'url'")
        if not isinstance(checksums_url, str) or not checksums_url:
            raise ValueError(f"Model pack {pack_id!r} missing 'checksums_url'")
        if not isinstance(files, dict):
            raise ValueError(f"Model pack {pack_id!r} missing 'files' mapping")

        prefix = f"assets/models/{pack_id}/"
        model_files: dict[str, str] = {}
        for src_member, dst_rel in files.items():
            if not isinstance(src_member, str) or not isinstance(dst_rel, str):
                raise ValueError(f"Invalid file mapping in {pack_id!r}: {src_member!r} -> {dst_rel!r}")
            normalized_dst = dst_rel.replace("\\", "/")
            if normalized_dst.startswith(prefix):
                rel_dest = normalized_dst[len(prefix) :]
                if not rel_dest:
                    raise ValueError(f"Empty model relative destination for {src_member!r}")
                model_files[src_member] = rel_dest

        if not model_files:
            raise ValueError(f"No model files found for pack {pack_id!r} in {self._manifest_path}")

        return url, checksums_url, model_files

    def category_dir(self, category: ResourceCategory) -> Path:
        """Return the root directory for a user storage category."""
        resolvers: dict[ResourceCategory, Callable[[], Path]] = {
            "models": user_models_dir,
            "vst3": user_vst3_dir,
            "ir_profiles": user_ir_dir,
            "voiceprints": lambda: self._get_voiceprint_store().root_dir,
            "logs": user_logs_dir,
        }
        return resolvers[category]()

    def get_model_pack_info(self, pack_id: str) -> ModelPackInfo:
        """Return installation status and byte size for a model pack in ``user_models_dir()``."""
        _, _, model_files = self.load_model_pack_spec(pack_id)
        target_dir = user_models_dir() / pack_id
        expected = tuple(model_files.values())
        installed = target_dir.is_dir() and all(
            _resolve_relative_within(target_dir, rel).is_file() for rel in expected
        )
        size_bytes = _entry_size(target_dir) if target_dir.is_dir() else 0
        return ModelPackInfo(
            pack_id=pack_id,
            display_name=MODEL_PACK_LABELS[pack_id],
            installed=installed,
            size_bytes=size_bytes,
            target_dir=target_dir,
            expected_files=expected,
        )

    def list_model_packs(self) -> list[ModelPackInfo]:
        """List status and sizes for all supported AI model packs."""
        return [self.get_model_pack_info(pack_id) for pack_id in MODEL_PACK_LABELS]

    def download_model_pack(
        self,
        pack_id: str,
        *,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        """Stream-download, verify SHA-256, and atomically install a model pack."""
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError(f"Download cancelled for {pack_id}.")

        url, checksums_url, model_files = self.load_model_pack_spec(pack_id)
        archive_name = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        target_dir = user_models_dir() / pack_id

        with tempfile.TemporaryDirectory(prefix=f"audix-res-{pack_id}-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            checksums_path = tmp_path / "SHA256SUMS.txt"
            archive_path = tmp_path / archive_name
            stage_dir = tmp_path / "stage"

            stream_download(checksums_url, checksums_path, cancel_event=cancel_event)
            stream_download(
                url,
                archive_path,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

            expected_sha256 = parse_sha256_sums(
                checksums_path.read_text(encoding="utf-8"),
                archive_name,
            )
            verify_file_sha256(archive_path, expected_sha256)

            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError(f"Download cancelled for {pack_id}.")

            staged_pairs: list[tuple[Path, Path]] = []
            with zipfile.ZipFile(archive_path, "r") as zf:
                for src_member, rel_dst in model_files.items():
                    if cancel_event is not None and cancel_event.is_set():
                        raise DownloadCancelledError(f"Download cancelled for {pack_id}.")
                    final_dest = _resolve_relative_within(target_dir, rel_dst)
                    staged_file = _resolve_relative_within(stage_dir, rel_dst)
                    staged_file.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(src_member, "r") as src_fh, staged_file.open("wb") as dst_fh:
                        while chunk := src_fh.read(_DOWNLOAD_CHUNK_BYTES):
                            dst_fh.write(chunk)
                    staged_pairs.append((staged_file, final_dest))

            ensure_dir(target_dir)
            for staged_file, final_dest in staged_pairs:
                atomic_replace(staged_file, final_dest)

        return target_dir

    def find_buses_using_resource(self, category: ResourceCategory, name: str) -> list[str]:
        """Return display names of buses currently referencing the given resource."""
        if category == "logs":
            return []

        buses = self._get_buses_config()
        using_buses: list[str] = []
        name_lower = name.strip().lower()

        for bus_id, bus_data in buses.items():
            if not isinstance(bus_data, Mapping):
                continue
            dsp = bus_data.get("dsp")
            if not isinstance(dsp, Mapping):
                continue
            bus_label = str(bus_data.get("name") or bus_id)
            if self._bus_uses_resource(dsp, category, name, name_lower):
                using_buses.append(bus_label)

        return using_buses

    @staticmethod
    def _bus_uses_resource(
        dsp: Mapping[str, Any],
        category: ResourceCategory,
        name: str,
        name_lower: str,
    ) -> bool:
        raw_chain = dsp.get("chain")
        chain = [str(item) for item in raw_chain] if isinstance(raw_chain, list) else []

        if category == "models":
            if name == "deepfilter":
                df_cfg = dsp.get("deepfilter")
                if isinstance(df_cfg, Mapping) and ("deepfilter" in chain or bool(df_cfg.get("enabled"))):
                    return bool(str(df_cfg.get("model_name") or "").strip())
            elif name == "voice_isolation":
                vi_cfg = dsp.get("voice_isolation_tse")
                if isinstance(vi_cfg, Mapping) and ("voice_isolation_tse" in chain or bool(vi_cfg.get("enabled"))):
                    return bool(str(vi_cfg.get("model_name") or vi_cfg.get("model_path") or "").strip())
            return False

        if category == "voiceprints":
            vi_cfg = dsp.get("voice_isolation_tse")
            if isinstance(vi_cfg, Mapping):
                profile_name = str(vi_cfg.get("profile_name") or "").strip()
                if profile_name and profile_name.lower() == name_lower:
                    return True
            return False

        instances = dsp.get("instances")
        if not isinstance(instances, Mapping):
            return False

        for inst in instances.values():
            if not isinstance(inst, Mapping):
                continue
            inst_type = str(inst.get("type") or "")
            if category == "ir_profiles" and inst_type == "ir_convolution":
                ir_file = str(inst.get("ir_file") or "").strip()
                if ir_file and Path(ir_file).name.lower() == name_lower:
                    return True
            elif category == "vst3" and inst_type == "vst3":
                vst_path = str(inst.get("path") or "").strip()
                if vst_path and Path(vst_path).name.lower() == name_lower:
                    return True

        return False

    def list_resources(self, category: ResourceCategory) -> list[ResourceItem]:
        """List stored items and sizes for a user storage category."""
        root = self.category_dir(category)
        if not root.is_dir():
            return []

        if category == "voiceprints":
            store = self._get_voiceprint_store()
            items: list[ResourceItem] = []
            for prof in store.list_profiles():
                prof_dir = root / prof.name
                items.append(
                    ResourceItem(
                        category="voiceprints",
                        name=prof.name,
                        path=prof_dir,
                        size_bytes=_entry_size(prof_dir),
                        in_use_by=tuple(self.find_buses_using_resource("voiceprints", prof.name)),
                        deletable=True,
                    )
                )
            return items

        if category == "models":
            items = []
            for pack in self.list_model_packs():
                if pack.target_dir.is_dir():
                    items.append(
                        ResourceItem(
                            category="models",
                            name=pack.pack_id,
                            path=pack.target_dir,
                            size_bytes=pack.size_bytes,
                            in_use_by=tuple(self.find_buses_using_resource("models", pack.pack_id)),
                            deletable=True,
                        )
                    )
            return items

        if category == "logs":
            active = _active_log_paths(root)
            items = []
            for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_file():
                    continue
                is_active = entry.resolve() in active
                items.append(
                    ResourceItem(
                        category="logs",
                        name=entry.name,
                        path=entry,
                        size_bytes=entry.stat().st_size,
                        in_use_by=(),
                        deletable=not is_active,
                    )
                )
            return items

        # vst3 or ir_profiles
        items = []
        for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if category == "ir_profiles" and not entry.is_file():
                continue
            items.append(
                ResourceItem(
                    category=category,
                    name=entry.name,
                    path=entry,
                    size_bytes=_entry_size(entry),
                    in_use_by=tuple(self.find_buses_using_resource(category, entry.name)),
                    deletable=True,
                )
            )
        return items

    def category_size(self, category: ResourceCategory) -> int:
        """Return total byte size of all stored resources in a category."""
        return sum(item.size_bytes for item in self.list_resources(category))

    def delete_resource(self, category: ResourceCategory, name: str) -> bool:
        """Safely delete a single resource item, enforcing traversal and in-use guards."""
        root = self.category_dir(category)
        target = _resolve_within(root, name)

        if category != "logs":
            using_buses = self.find_buses_using_resource(category, target.name)
            if using_buses:
                bus_list = ", ".join(using_buses)
                raise ResourceInUseError(
                    f"Cannot delete {target.name!r} because it is currently in use by: {bus_list}."
                )

        if category == "voiceprints":
            return self._get_voiceprint_store().delete_profile(target.name)

        if category == "logs":
            if target.resolve() in _active_log_paths(root):
                raise PermissionError(f"Cannot delete active log file {target.name!r}.")
            if not target.is_file():
                return False
            target.unlink()
            return True

        if not target.exists():
            return False
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return True

    def clear_category(self, category: ResourceCategory) -> tuple[int, int]:
        """Clear all deletable items in a category, raising ResourceInUseError if any item is in use."""
        items = self.list_resources(category)
        if not items:
            return 0, 0

        if category != "logs":
            for item in items:
                if item.in_use_by:
                    bus_list = ", ".join(item.in_use_by)
                    raise ResourceInUseError(
                        f"Cannot clear {category}: {item.name!r} is currently in use by {bus_list}."
                    )

        deleted_count = 0
        freed_bytes = 0
        for item in items:
            if not item.deletable:
                continue
            size = item.size_bytes
            if self.delete_resource(category, item.name):
                deleted_count += 1
                freed_bytes += size
        return deleted_count, freed_bytes
