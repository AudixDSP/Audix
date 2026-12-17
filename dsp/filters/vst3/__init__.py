"""VST3 plugin filter and lifecycle management."""

from __future__ import annotations

from .filter import VST3Filter, VST3Runtime, blend_dry_wet
from .manager import (
    VST3LibraryEntry,
    VST3Manager,
    delete_user_vst3,
    get_vst3_search_paths,
    import_vst3,
    is_bundled_vst3,
    is_user_vst3,
    list_vst3_library,
    release_plugin,
    rename_user_vst3,
    resolve_vst3_path,
    sanitize_vst3_name,
    validate_vst3_path,
)

__all__ = [
    "VST3Filter",
    "VST3LibraryEntry",
    "VST3Manager",
    "VST3Runtime",
    "blend_dry_wet",
    "delete_user_vst3",
    "get_vst3_search_paths",
    "import_vst3",
    "is_bundled_vst3",
    "is_user_vst3",
    "list_vst3_library",
    "release_plugin",
    "rename_user_vst3",
    "resolve_vst3_path",
    "sanitize_vst3_name",
    "validate_vst3_path",
]
