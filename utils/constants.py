"""Canonical application and audio processing constants shared across core, dsp, and utils."""

from __future__ import annotations

import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

CANONICAL_SAMPLE_RATE: int = 48_000
CANONICAL_FRAME_MS: int = 10
CANONICAL_FRAME_SAMPLES: int = CANONICAL_SAMPLE_RATE * CANONICAL_FRAME_MS // 1000
DB_EPSILON: float = 1e-12

_TAG_SEMVER_RE = re.compile(r"^[vV]?(\d+\.\d+\.\d+)$")
DEV_FALLBACK_VERSION: str = "0.0.0"


@lru_cache(maxsize=1)
def _resolve_git_tag_version() -> str:
    """Resolve the latest ``vX.Y.Z`` Git tag when running from a source checkout."""
    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / ".git").exists():
        return DEV_FALLBACK_VERSION
    try:
        proc = subprocess.run(
            ["git", "describe", "--tags", "--match", "v[0-9]*.[0-9]*.[0-9]*", "--abbrev=0"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return DEV_FALLBACK_VERSION
    if proc.returncode != 0:
        return DEV_FALLBACK_VERSION
    match = _TAG_SEMVER_RE.fullmatch(proc.stdout.strip())
    return match.group(1) if match is not None else DEV_FALLBACK_VERSION


def get_app_version() -> str:
    """Return the active application version (bundled VERSION file when frozen, else latest Git tag)."""
    if getattr(sys, "frozen", False):
        from utils.paths import bundled_root

        version_file = bundled_root() / "VERSION"
        if version_file.is_file():
            raw = version_file.read_text(encoding="utf-8").strip()
            if raw:
                return raw
    return _resolve_git_tag_version()
