"""Fetch and verify prebuilt native libraries and AI models from deps-manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "deps-manifest.json"
CHUNK_SIZE = 1024 * 1024


def _load_manifest(path: Path) -> dict[str, dict[str, object]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid manifest root in {path}")
    manifest: dict[str, dict[str, object]] = {}
    for name, entry in raw.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ValueError(f"Invalid manifest entry: {name!r}")
        manifest[name] = entry
    return manifest


def _entry_files(entry: dict[str, object]) -> dict[str, str]:
    files = entry.get("files")
    if not isinstance(files, dict):
        raise ValueError("Manifest entry 'files' must be an object")
    result: dict[str, str] = {}
    for src, dst in files.items():
        if not isinstance(src, str) or not isinstance(dst, str):
            raise ValueError(f"Invalid file mapping: {src!r} -> {dst!r}")
        result[src] = dst
    return result


def _entry_str(entry: dict[str, object], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Manifest entry missing non-empty string {key!r}")
    return value


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Audix-fetch-deps/1.0"})
    with urllib.request.urlopen(req, timeout=120) as response, dest.open("wb") as out_file:
        while chunk := response.read(CHUNK_SIZE):
            out_file.write(chunk)


def _parse_expected_sha256(checksums_text: str, archive_name: str) -> str:
    for line in checksums_text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        digest, filename = parts[0], parts[1].lstrip("*").strip()
        if Path(filename).name == archive_name:
            return digest.lower()
    raise ValueError(f"Checksum for {archive_name!r} not found in SHA256SUMS.txt")


def _verify_sha256(file_path: Path, expected_digest: str) -> None:
    with file_path.open("rb") as fh:
        actual_digest = hashlib.file_digest(fh, "sha256").hexdigest().lower()
    if actual_digest != expected_digest:
        raise ValueError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected_digest}, got {actual_digest}"
        )


def _extract_mapped_files(archive_path: Path, files: dict[str, str], root_dir: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as zf:
        for src_member, dst_rel in files.items():
            dest_path = root_dir / dst_rel
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(src_member, "r") as src_fh, dest_path.open("wb") as dst_fh:
                while chunk := src_fh.read(CHUNK_SIZE):
                    dst_fh.write(chunk)


_NATIVE_LIB_SUFFIXES = (".dll", ".so", ".dylib")


def _filter_files(files: dict[str, str], *, libs_only: bool) -> dict[str, str]:
    if not libs_only:
        return files
    return {src: dst for src, dst in files.items() if dst.lower().endswith(_NATIVE_LIB_SUFFIXES)}


def _find_missing_files(
    manifest: dict[str, dict[str, object]],
    root_dir: Path,
    *,
    libs_only: bool = False,
) -> list[Path]:
    missing: list[Path] = []
    for entry in manifest.values():
        files = _filter_files(_entry_files(entry), libs_only=libs_only)
        for dst_rel in files.values():
            target = root_dir / dst_rel
            if not target.is_file():
                missing.append(target)
    return missing


def fetch_dependencies(
    manifest_path: Path,
    root_dir: Path,
    *,
    check_only: bool,
    force: bool,
    libs_only: bool = False,
) -> int:
    manifest = _load_manifest(manifest_path)

    if check_only:
        missing = _find_missing_files(manifest, root_dir, libs_only=libs_only)
        if missing:
            for path in missing:
                print(f"MISSING: {path.relative_to(root_dir)}")
            return 1
        print("All dependencies are present.")
        return 0

    for name, entry in manifest.items():
        files = _filter_files(_entry_files(entry), libs_only=libs_only)
        if not files:
            print(f"[skip] {name}: no matching files requested")
            continue
        missing_for_entry = [dst for dst in files.values() if not (root_dir / dst).is_file()]
        if not force and not missing_for_entry:
            print(f"[skip] {name}: all {len(files)} file(s) already present")
            continue

        url = _entry_str(entry, "url")
        checksums_url = _entry_str(entry, "checksums_url")
        archive_name = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]

        print(f"[fetch] {name}: downloading {archive_name}...")
        with tempfile.TemporaryDirectory(prefix=f"audix-{name}-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            checksums_path = tmp_path / "SHA256SUMS.txt"
            archive_path = tmp_path / archive_name

            _download_file(checksums_url, checksums_path)
            _download_file(url, archive_path)

            expected_sha256 = _parse_expected_sha256(
                checksums_path.read_text(encoding="utf-8"),
                archive_name,
            )
            _verify_sha256(archive_path, expected_sha256)
            _extract_mapped_files(archive_path, files, root_dir)

        print(f"[ok] {name}: extracted {len(files)} file(s)")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and verify Audix native dependencies and AI models."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify all target files exist without downloading (exits 1 if any are missing).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite all dependency files.",
    )
    parser.add_argument(
        "--libs-only",
        action="store_true",
        help="Fetch and verify only prebuilt native libraries, skipping AI model files.",
    )
    args = parser.parse_args()
    return fetch_dependencies(
        MANIFEST_PATH,
        ROOT_DIR,
        check_only=bool(args.check),
        force=bool(args.force),
        libs_only=bool(args.libs_only),
    )


if __name__ == "__main__":
    raise SystemExit(main())
