"""Build the PyInstaller onedir bundle for Audix."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT_DIR / "bin" / "win_x64"
SPEC_PATH = ROOT_DIR / "audix.spec"
DIST_DIR = ROOT_DIR / "dist" / "Audix"
EXE_NAME = "Audix.exe" if sys.platform == "win32" else "Audix"
EXE_PATH = DIST_DIR / EXE_NAME

REQUIRED_WIN_DLLS: tuple[str, ...] = (
    "rnnoise.dll",
    "df.dll",
    "webrtc_audio_processing.dll",
    "audix_dsp.dll",
)


def _find_missing_win_dlls(bin_dir: Path) -> list[str]:
    return [dll for dll in REQUIRED_WIN_DLLS if not (bin_dir / dll).is_file()]


def _directory_size_mb(directory: Path) -> float:
    total_bytes = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
    return total_bytes / (1024 * 1024)


def main() -> int:
    """Validate platform dependencies, run PyInstaller, and verify the output bundle."""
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
    print(f"Build succeeded: {EXE_PATH} (bundle size: {size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
