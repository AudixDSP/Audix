"""Generic diffing engine for system watch snapshots."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, TypeVar

from core.system_watch.types import ChangeSet

T = TypeVar("T")


def compute_changeset(old_snapshot: Mapping[str, T], new_snapshot: Mapping[str, T]) -> ChangeSet[T]:
    """Compute generic diff between previous and current snapshots.

    Compares dictionary items by identity and equality.
    Returns a ChangeSet containing added, removed, updated, and current items.
    """
    added: dict[str, T] = {}
    removed: dict[str, T] = {}
    updated: dict[str, tuple[T, T]] = {}

    for k, new_item in new_snapshot.items():
        if k not in old_snapshot:
            added[k] = new_item
        else:
            old_item = old_snapshot[k]
            if old_item != new_item:
                updated[k] = (old_item, new_item)

    for k, old_item in old_snapshot.items():
        if k not in new_snapshot:
            removed[k] = old_item

    return ChangeSet(
        added=MappingProxyType(added),
        removed=MappingProxyType(removed),
        updated=MappingProxyType(updated),
        current=MappingProxyType(dict(new_snapshot)),
    )
