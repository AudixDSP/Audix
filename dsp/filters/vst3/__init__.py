"""VST3 plugin filter and lifecycle management."""

from __future__ import annotations

from .filter import VST3Filter, VST3Runtime, blend_dry_wet
from .manager import (
    VST3Manager,
    get_bundled_vst3_dir,
    get_user_vst3_dir,
    get_vst3_search_paths,
    import_vst3,
    is_bundled_vst3,
    is_user_vst3,
    release_plugin,
    resolve_vst3_path,
    sanitize_vst3_name,
    scan_standard_paths,
    validate_vst3_path,
)

__all__ = [
    "VST3Filter",
    "VST3Manager",
    "VST3Runtime",
    "blend_dry_wet",
    "get_bundled_vst3_dir",
    "get_user_vst3_dir",
    "get_vst3_search_paths",
    "import_vst3",
    "is_bundled_vst3",
    "is_user_vst3",
    "release_plugin",
    "resolve_vst3_path",
    "sanitize_vst3_name",
    "scan_standard_paths",
    "validate_vst3_path",
]
