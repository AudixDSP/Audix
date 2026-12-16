"""Build the PyInstaller onedir bundle and optional Windows installer for Audix."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.constants import get_app_version  # noqa: E402

BIN_DIR = ROOT_DIR / "bin" / "win_x64"
BUILD_VERSION_PATH = ROOT_DIR / "build" / "VERSION"
SPEC_PATH = ROOT_DIR / "audix.spec"
ISS_PATH = ROOT_DIR / "installer" / "audix.iss"
DIST_DIR = ROOT_DIR / "dist" / "Audix"
EXE_NAME = "Audix.exe" if sys.platform == "win32" else "Audix"
EXE_PATH = DIST_DIR / EXE_NAME
INSTALLER_PATH = ROOT_DIR / "dist" / "installer" / "Audix-Setup.exe"

REQUIRED_WIN_DLLS: tuple[str, ...] = (
    "rnnoise.dll",
    "df.dll",
    "webrtc_audio_processing.dll",
    "audix_dsp.dll",
)


def _find_missing_win_dlls(bin_dir: Path) -> list[str]:
    return [dll for dll in REQUIRED_WIN_DLLS if not (bin_dir / dll).is_file()]


def _to_windows_file_version(version: str) -> str:
    """Convert ``X.Y.Z`` (with optional ``-suffix``) to 4-part Windows ``X.Y.Z.0``."""
    base = version.strip().lstrip("vV").split("-", 1)[0]
    parts = base.split(".")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return f"{int(parts[0])}.{int(parts[1])}.{int(parts[2])}.0"
    return "0.0.0.0"


def _directory_size_mb(directory: Path) -> float:
    total_bytes = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
    return total_bytes / (1024 * 1024)


def _find_iscc() -> Path | None:
    which_iscc = shutil.which("ISCC.exe") or shutil.which("iscc")
    if which_iscc:
        return Path(which_iscc)

    candidates: list[Path] = []
    for env_var, rel in (
        ("ProgramFiles(x86)", Path("Inno Setup 6") / "ISCC.exe"),
        ("ProgramFiles", Path("Inno Setup 6") / "ISCC.exe"),
        ("LOCALAPPDATA", Path("Programs") / "Inno Setup 6" / "ISCC.exe"),
    ):
        base = os.environ.get(env_var)
        if base:
            candidates.append(Path(base) / rel)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Audix application bundle and optional installer.")
    parser.add_argument(
        "--installer",
        action="store_true",
        help="Also compile the Windows Inno Setup installer (requires ISCC.exe).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Application version passed to Inno Setup via /DAppVersion=<version> (defaults to latest Git tag).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Validate platform dependencies, run PyInstaller, and optionally build the Windows installer."""
    args = _parse_args(argv)

    if sys.platform == "win32":
        missing_dlls = _find_missing_win_dlls(BIN_DIR)
        if missing_dlls:
            missing_list = ", ".join(missing_dlls)
            print(
                f"Error: Missing required native DLL(s) in {BIN_DIR}: {missing_list}\n"
                "Run `python scripts/fetch_deps.py` first.",
                file=sys.stderr,
            )
            return 1

    if not SPEC_PATH.is_file():
        print(f"Error: PyInstaller spec file not found at {SPEC_PATH}", file=sys.stderr)
        return 1

    iscc_path: Path | None = None
    if args.installer:
        if sys.platform != "win32":
            print("Error: --installer is only supported on Windows.", file=sys.stderr)
            return 1
        if not ISS_PATH.is_file():
            print(f"Error: Inno Setup script not found at {ISS_PATH}", file=sys.stderr)
            return 1
        iscc_path = _find_iscc()
        if iscc_path is None:
            print(
                "Error: Inno Setup 6 compiler (ISCC.exe) not found on PATH or standard install directories.\n"
                "Install it with `winget install JRSoftware.InnoSetup` and retry.",
                file=sys.stderr,
            )
            return 1

    version = (args.version or get_app_version()).strip() or get_app_version()
    BUILD_VERSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUILD_VERSION_PATH.write_text(f"{version}\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "audix.spec"],
        cwd=ROOT_DIR,
        check=False,
    )
    if result.returncode != 0:
        print(f"Error: PyInstaller failed with exit code {result.returncode}.", file=sys.stderr)
        return result.returncode

    if not EXE_PATH.is_file():
        print(f"Error: Expected executable was not produced at {EXE_PATH}.", file=sys.stderr)
        return 1

    size_mb = _directory_size_mb(DIST_DIR)
    print(f"Build succeeded: {EXE_PATH} (version: {version}, bundle size: {size_mb:.2f} MB)")

    if args.installer:
        assert iscc_path is not None
        file_version = _to_windows_file_version(version)
        iscc_cmd = [
            str(iscc_path),
            f"/DAppVersion={version}",
            f"/DAppFileVersion={file_version}",
            str(ISS_PATH),
        ]

        iscc_result = subprocess.run(iscc_cmd, cwd=ROOT_DIR, check=False)
        if iscc_result.returncode != 0:
            print(f"Error: ISCC.exe failed with exit code {iscc_result.returncode}.", file=sys.stderr)
            return iscc_result.returncode

        if not INSTALLER_PATH.is_file():
            print(f"Error: Expected installer was not produced at {INSTALLER_PATH}.", file=sys.stderr)
            return 1

        installer_mb = INSTALLER_PATH.stat().st_size / (1024 * 1024)
        print(f"Installer build succeeded: {INSTALLER_PATH} (size: {installer_mb:.2f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
