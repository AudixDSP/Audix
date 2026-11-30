"""Shared DSP lifecycle state enum and runtime structural protocols."""

from __future__ import annotations

from enum import Enum
from typing import Protocol, runtime_checkable


@runtime_checkable
class FilterRuntime(Protocol):
    """Runtime protocol for DSP filters with explicit teardown."""

    def close(self) -> None:
        """Release underlying native or internal resources."""
        ...


@runtime_checkable
class ResettableRuntime(Protocol):
    """Runtime protocol for DSP filters with state reset."""

    def reset(self) -> None:
        """Reset internal filter history and delay lines."""
        ...


@runtime_checkable
class ReleasableRuntime(Protocol):
    """Runtime protocol for DSP filters with release teardown."""

    def release(self) -> None:
        """Release underlying native resources."""
        ...


class FilterState(Enum):
    """Lifecycle states of a DSP filter node."""

    UNPREPARED = "UNPREPARED"
    PREPARING = "PREPARING"
    READY = "READY"
    FAILED = "FAILED"
    RELEASED = "RELEASED"
    ERROR = "ERROR"


__all__ = [
    "FilterRuntime",
    "FilterState",
    "ReleasableRuntime",
    "ResettableRuntime",
]
