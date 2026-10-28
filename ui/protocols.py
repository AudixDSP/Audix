"""Explicit typing.Protocol interfaces and navigation helpers for UI components (Task 13)."""
from __future__ import annotations

from typing import Any, Protocol, TypeVar, runtime_checkable
from PyQt6.QtWidgets import QWidget

T = TypeVar("T")


@runtime_checkable
class Themable(Protocol):
    """Component that can dynamically update its styles, colors, or icons on theme change."""

    def update_theme(self, theme_mode: str | None = None) -> None:
        ...


@runtime_checkable
class KeyboardNavigable(Protocol):
    """Container supporting micro arrow-key navigation between child input options."""

    def navigate_option_down(self, current_widget: QWidget) -> bool:
        ...

    def navigate_option_up(self, current_widget: QWidget) -> bool:
        ...


@runtime_checkable
class CardOptionContainer(KeyboardNavigable, Protocol):
    """Container supporting both option navigation and first/last option focus."""

    def focus_first_option(self) -> bool:
        ...

    def focus_last_option(self) -> bool:
        ...


@runtime_checkable
class CompositeSlider(Protocol):
    """Composite control wrapping an inner focusable QSlider."""

    @property
    def slider_widget(self) -> QWidget:
        ...


@runtime_checkable
class FilterCardProtocol(Protocol):
    """Protocol for filter card actions, expansion, and keyboard traversal."""

    @property
    def header_widget(self) -> QWidget:
        ...

    @property
    def is_expanded(self) -> bool:
        ...

    def set_expanded(self, expanded: bool) -> None:
        ...

    def toggle_expanded(self) -> None:
        ...

    def toggle_filter(self) -> None:
        ...

    def request_move_up(self) -> None:
        ...

    def request_move_down(self) -> None:
        ...

    def request_remove(self) -> None:
        ...

    def focus_next_card(self) -> None:
        ...

    def focus_prev_card(self, to_last_option: bool = False) -> None:
        ...

    def focus_first_option(self) -> bool:
        ...

    def focus_last_option(self) -> bool:
        ...


@runtime_checkable
class SlideNavigable(Protocol):
    """Stacked widget supporting sliding transition to a page index."""

    def slide_to_index(self, index: int) -> None:
        ...


@runtime_checkable
class DeviceRefreshable(Protocol):
    """Component supporting dynamic audio device list refresh on hotplug."""

    def refresh_devices(self) -> None:
        ...


@runtime_checkable
class TabWidgetProvider(Protocol):
    """Component exposing its full sequential tab traversal ring."""

    def get_all_tab_widgets(self) -> list[QWidget]:
        ...


@runtime_checkable
class FocusableCollector(Protocol):
    """Component exposing focusable widgets collection."""

    def collect_focusables(self, root_layout: Any = None, *, include_hidden: bool = False) -> list[QWidget]:
        ...


@runtime_checkable
class DSPRackProtocol(Protocol):
    """Protocol for rack container providing ordered active filter cards."""

    def get_ordered_cards(self) -> list[Any]:
        ...


def find_typed_ancestor(widget: QWidget, target_type: type[T]) -> T | None:
    """Traverse parent hierarchy with explicit type checking rather than duck typing."""
    w = widget.parentWidget()
    while w is not None:
        if isinstance(w, target_type):
            return w
        w = w.parentWidget()
    return None
