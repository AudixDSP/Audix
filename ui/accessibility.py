from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QCoreApplication, QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLayout,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QToolButton,
    QWidget,
)

from ui.protocols import (
    CardOptionContainer,
    CompositeSlider,
    FilterCardProtocol,
    FocusableCollector,
    KeyboardNavigable,
    TabWidgetProvider,
    find_typed_ancestor,
)
from utils.logger import get_logger

if TYPE_CHECKING:
    from ui.config_bridge import ConfigBridge

_logger = get_logger(__name__)
_speaker: Any = None
_screen_reader_enabled = False


def is_screen_reader_enabled() -> bool:
    if _screen_reader_enabled:
        return True
    try:
        spk = _get_speaker()
        if spk is not None:
            for out in getattr(spk, "outputs", []):
                if getattr(out, "name", "").lower() != "sapi5" and getattr(out, "is_active", lambda: False)():
                    return True
    except Exception as exc:
        _logger.debug("Failed querying screen reader outputs: %s", exc)
    return False


def set_screen_reader_enabled(enabled: bool) -> None:
    global _screen_reader_enabled
    _screen_reader_enabled = bool(enabled)


def _get_speaker() -> Any:
    global _speaker
    if _speaker is None:
        try:
            import accessible_output2.outputs.auto

            _speaker = accessible_output2.outputs.auto.Auto()
        except Exception as exc:
            _logger.debug("accessible_output2 init error: %s", exc)
            _speaker = False
    return _speaker if _speaker is not False else None


def announce(text: str, widget: QWidget | None = None) -> None:
    """Announce text immediately to the screen reader in English."""
    if not text or not is_screen_reader_enabled():
        return

    try:
        try:
            import pythoncom

            pythoncom.CoInitialize()
        except (ImportError, OSError, RuntimeError) as exc:
            # Boundary: pythoncom already initialized on thread or not installed
            _logger.debug("pythoncom CoInitialize bypassed: %s", exc)
        spk = _get_speaker()
        if spk is not None:
            active_out = None
            for out in getattr(spk, "outputs", []):
                if getattr(out, "name", "").lower() != "sapi5" and getattr(out, "is_active", lambda: False)():
                    active_out = out
                    break
            if active_out is not None:
                active_out.speak(text, interrupt=True)
            elif _screen_reader_enabled:
                spk.speak(text, interrupt=True)
    except Exception as exc:
        _logger.debug("Screen reader announcement error: %s", exc)


class ComboBoxNavigationFilter(QObject):
    """Event filter that blocks accidental arrow-key changes and wheel scroll on standard QComboBox.

    - When popup is closed: Up/Down arrow keys are blocked from changing selection
      or opening the popup; instead focus moves to the next/prev option or widget.
    - When popup is closed: mouse wheel events are ignored to prevent accidental changes.
    - Space, Enter, and popup navigation/selection are handled natively by Qt.
    """

    def __init__(self, combo: QComboBox, container: KeyboardNavigable | None = None) -> None:
        super().__init__(combo)
        self._combo = combo
        self._container = container

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:
        watched, event = a0, a1
        if watched is None or event is None:
            return False
        try:
            combo = self._combo
            if combo is None or watched != combo:
                return False
            if event.type() not in (QEvent.Type.Wheel, QEvent.Type.KeyPress):
                return super().eventFilter(watched, event)

            view = combo.view()
            if view is None or not view.isVisible():
                if event.type() == QEvent.Type.Wheel:
                    event.ignore()
                    return True

                if isinstance(event, QKeyEvent):
                    if event.key() == Qt.Key.Key_Down:
                        card = self._container or find_typed_ancestor(combo, KeyboardNavigable)
                        if isinstance(card, KeyboardNavigable) and card.navigate_option_down(combo):
                            return True
                        combo.focusNextPrevChild(True)
                        return True
                    elif event.key() == Qt.Key.Key_Up:
                        card = self._container or find_typed_ancestor(combo, KeyboardNavigable)
                        if isinstance(card, KeyboardNavigable) and card.navigate_option_up(combo):
                            return True
                        combo.focusNextPrevChild(False)
                        return True

            return super().eventFilter(watched, event)
        except Exception as exc:
            _logger.debug("Error in combo event filter: %s", exc)
            return False

    @staticmethod
    def _find_card(widget: QWidget) -> KeyboardNavigable | None:
        return find_typed_ancestor(widget, KeyboardNavigable)


UNSELECTED_COMBO_TEXT = "Not selected"


def populate_optional_combo(
    combo: QComboBox,
    items: Sequence[str],
    current_value: str = "",
    *,
    empty_label: str = UNSELECTED_COMBO_TEXT,
) -> str:
    """Populate a QComboBox with optional entries or an empty placeholder.

    When ``items`` is empty, adds only ``(empty_label, "")`` (``"Not selected"``
    by default), selects index ``0``, keeps the combo enabled for accessibility
    and keyboard navigation, and returns ``""``.

    When ``items`` is non-empty, adds only the entries from ``items`` (without
    inserting ``empty_label``), selects the item matching ``current_value`` (or
    index ``0`` if no item matches), keeps the combo enabled, and returns the
    selected item's data string. Never mutates config.
    """
    combo.blockSignals(True)
    try:
        combo.clear()
        if not items:
            combo.addItem(empty_label, "")
            combo.setCurrentIndex(0)
            combo.setEnabled(True)
            return ""
        select_idx = 0
        for idx, value in enumerate(items):
            combo.addItem(value, value)
            if value == current_value:
                select_idx = idx
        combo.setCurrentIndex(select_idx)
        combo.setEnabled(True)
        return str(combo.itemData(select_idx) or "")
    finally:
        combo.blockSignals(False)


def install_combo_navigation_filter(
    combo: QComboBox,
    container: KeyboardNavigable | None = None,
) -> ComboBoxNavigationFilter:
    """Block accidental arrow-key changes and wheel scroll on any standard QComboBox."""
    filt = ComboBoxNavigationFilter(combo, container=container)
    combo.installEventFilter(filt)
    return filt


class ModalDimmerOverlay(QWidget):
    """Semi-transparent dimming overlay covering parent window while modal dialog is active."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setStyleSheet("background-color: rgba(0, 0, 0, 0.55);")
        self.setGeometry(parent.rect())
        parent.installEventFilter(self)
        self.show()

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:
        if a1 is not None and a0 == self.parentWidget() and a1.type() == QEvent.Type.Resize:
            parent = self.parentWidget()
            if isinstance(parent, QWidget):
                self.setGeometry(parent.rect())
        return super().eventFilter(a0, a1)


def exec_modal_with_dimmer(dialog: QWidget, parent: QWidget | None = None) -> int:
    """Execute a modal dialog while dimming the parent background window."""
    target = parent if parent is not None else dialog.parentWidget()
    top_parent = target.window() if target is not None else None
    overlay = ModalDimmerOverlay(top_parent) if top_parent is not None and top_parent != dialog else None
    try:
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        if isinstance(dialog, QDialog):
            return dialog.exec()
        return 0
    finally:
        if overlay is not None:
            if top_parent is not None:
                top_parent.removeEventFilter(overlay)
            overlay.deleteLater()


class _WheelIgnoreFilter(QObject):
    """Event filter that ignores mouse wheel events without monkey-patching widget methods."""

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:  # noqa: N802
        if a1 is not None and a1.type() == QEvent.Type.Wheel:
            a1.ignore()
            return True
        return super().eventFilter(a0, a1)


def block_wheel_scroll(widget: QWidget) -> None:
    """Block mouse wheel adjustments on any widget via a standard Qt event filter."""
    if widget.property("_audix_wheel_filter") is None:
        flt = _WheelIgnoreFilter(widget)
        widget.setProperty("_audix_wheel_filter", flt)
        widget.installEventFilter(flt)


class StandardButtonNavigationFilter(QObject):
    """Application-level event filter for focus management and keyboard navigation.

    Responsibilities:
    - **Focus → scroll (FocusIn):** When any widget receives focus, auto-scrolls
      the nearest enclosing ``QScrollArea`` to make it visible via the standard
      ``ensureWidgetVisible()`` API.  An ``isAncestorOf`` guard prevents
      unintended scrolling triggered by transient popup widgets (e.g. combo-box
      drop-downs) whose Qt parent chain passes through a scroll area.
    - **Standalone buttons** (Start Engine, Stop Engine, Hamburger, card
      headers, etc.): arrow keys are blocked to prevent focus from leaking to
      unrelated panels.  Traversed via Tab / Shift+Tab; activated via Space /
      Enter.
    - **Sibling button groups and dialogs** (QMessageBox Yes/No,
      QDialogButtonBox, button rows): Left/Right and Up/Down navigate smoothly
      between siblings within the container, wrapping at boundaries without
      leaking focus.
    - **Child controls inside composite containers** (cards / panels): Up/Down
      delegates to micro-navigation within options; Left/Right does not leak
      focus to action buttons outside the card body.
    """

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:
        watched, event = a0, a1
        if watched is None or event is None:
            return False
        if event.type() == QEvent.Type.FocusIn and isinstance(watched, QWidget):
            # Auto-scroll the nearest enclosing QScrollArea to keep the focused
            # widget visible.  Uses find_typed_ancestor — the project-standard
            # helper — instead of an inline loop.
            scroll_area = find_typed_ancestor(watched, QScrollArea)
            if scroll_area is not None:
                scroll_content = scroll_area.widget()
                if scroll_content is not None and scroll_content.isAncestorOf(watched):
                    scroll_area.ensureWidgetVisible(watched)

        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            # Accordion and card headers implement their own complete keyboard navigation.
            if watched.objectName() == "CardHeader" or isinstance(watched, KeyboardNavigable):
                return super().eventFilter(watched, event)

            if isinstance(watched, QAbstractButton):
                key = event.key()
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    if (
                        not event.isAutoRepeat()
                        and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier))
                        and watched.isEnabled()
                    ):
                        watched.click()
                    event.accept()
                    return True
                if key in (
                    Qt.Key.Key_Up,
                    Qt.Key.Key_Down,
                    Qt.Key.Key_Left,
                    Qt.Key.Key_Right,
                ):
                    siblings = self._get_sibling_buttons(watched)
                    if len(siblings) > 1 and watched in siblings:
                        idx = siblings.index(watched)
                        if key in (Qt.Key.Key_Right, Qt.Key.Key_Down):
                            if idx < len(siblings) - 1:
                                siblings[idx + 1].setFocus(Qt.FocusReason.TabFocusReason)
                        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Up) and idx > 0:
                            siblings[idx - 1].setFocus(Qt.FocusReason.TabFocusReason)
                        event.accept()
                        return True

                    # Micro-navigation inside containers (e.g., BaseFilterCard options)
                    container = find_typed_ancestor(watched, KeyboardNavigable)
                    if isinstance(container, KeyboardNavigable):
                        if key == Qt.Key.Key_Down:
                            if container.navigate_option_down(watched):
                                event.accept()
                                return True
                        elif key == Qt.Key.Key_Up:
                            if container.navigate_option_up(watched):
                                event.accept()
                                return True
                        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                            event.accept()
                            return True

                    event.accept()
                    return True
        return super().eventFilter(watched, event)

    @staticmethod
    def _find_containing_layout(layout: QLayout | None, widget: QWidget) -> QLayout | None:
        if layout is None:
            return None
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item is None:
                continue
            if item.widget() == widget:
                return layout
            child_layout = item.layout()
            if child_layout is not None:
                found = StandardButtonNavigationFilter._find_containing_layout(child_layout, widget)
                if found is not None:
                    return found
        return None

    @staticmethod
    def _get_sibling_buttons(btn: QAbstractButton) -> list[QAbstractButton]:
        parent = btn.parentWidget()
        if parent is None:
            return []

        # 1. Dialog button boxes (QMessageBox, QDialogButtonBox)
        if isinstance(parent, QDialogButtonBox):
            btns: list[QAbstractButton] = [b for b in parent.buttons() if isinstance(b, (QPushButton, QToolButton)) and not b.isHidden() and b.isEnabled()]
            btns.sort(key=lambda b: (b.y(), b.x()))
            return btns

        win = parent.window()
        if isinstance(win, QMessageBox):
            msg_btns: list[QAbstractButton] = [b for b in win.findChildren((QPushButton, QToolButton)) if not b.isHidden() and b.isEnabled()]
            msg_btns.sort(key=lambda b: (b.y(), b.x()))
            return msg_btns

        # 2. Direct layout or nested sub-layout containing this button (standard push / tool buttons only)
        if not isinstance(btn, (QPushButton, QToolButton)):
            return []

        root_layout = parent.layout()
        if root_layout is not None:
            cont_layout = StandardButtonNavigationFilter._find_containing_layout(root_layout, btn)
            if cont_layout is not None:
                btns = []
                for i in range(cont_layout.count()):
                    item = cont_layout.itemAt(i)
                    w = item.widget() if item else None
                    if isinstance(w, (QPushButton, QToolButton)) and not w.isHidden() and w.isEnabled():
                        btns.append(w)
                if len(btns) > 1:
                    return btns

        return []


class DynamicFocusManager:
    """Unified manager for dynamic, reorderable container layouts and Tab/arrow focus chains.

    Solves Qt focus chain disconnections when widgets are dynamically added, removed,
    or reordered inside layouts (DSP Core filter cards, VST3 rack cards, Media Player playlist).
    """

    @staticmethod
    def extract_tab_widgets(item: Any, *, include_hidden: bool = False) -> list[QWidget]:
        """Extract all focusable widgets from an item, card, or widget group in visual order."""
        if item is None:
            return []
        if isinstance(item, (list, tuple)):
            res: list[QWidget] = []
            for sub in item:
                res.extend(DynamicFocusManager.extract_tab_widgets(sub, include_hidden=include_hidden))
            return res
        if isinstance(item, TabWidgetProvider):
            return item.get_all_tab_widgets()
        if isinstance(item, FocusableCollector):
            return item.collect_focusables(include_hidden=include_hidden)
        if isinstance(item, CompositeSlider):
            target = item.slider_widget
            if (include_hidden or not target.isHidden()) and target.isEnabled():
                return [target]
        if isinstance(item, QWidget) and (include_hidden or not item.isHidden()) and item.isEnabled() and (item.focusPolicy() & (Qt.FocusPolicy.TabFocus | Qt.FocusPolicy.StrongFocus)) != 0:
            return [item]
        return []

    @staticmethod
    def sync_tab_order(*groups_or_widgets: Any, include_hidden: bool = False) -> list[QWidget]:
        """Flatten and dynamically return all focusable controls in visual order.

        Preserves 1:1 synchronization between current visual layout order and Tab traversal
        without artificially manipulating Qt's native focus ring.
        """
        flat_widgets: list[QWidget] = []
        for grp in groups_or_widgets:
            flat_widgets.extend(DynamicFocusManager.extract_tab_widgets(grp, include_hidden=include_hidden))

        unique_widgets: list[QWidget] = []
        seen = set()
        for w in flat_widgets:
            if w is not None and w not in seen:
                seen.add(w)
                unique_widgets.append(w)

        return unique_widgets

    @staticmethod
    def safe_remove_widget(layout: QLayout, widget: QWidget) -> None:
        """Immediately hide, remove from layout, and schedule widget for deletion.

        Hiding the widget immediately drops it from Qt's active focus chain before the
        next event loop iteration processes deleteLater().
        """
        widget.setVisible(False)
        layout.removeWidget(widget)
        widget.deleteLater()

    @staticmethod
    def navigate_card_down(
        cards: Sequence[QWidget],
        current_card: QWidget,
    ) -> bool:
        """Focus the next card's header in the ordered card list."""
        if current_card in cards:
            idx = cards.index(current_card)
            if idx + 1 < len(cards):
                next_card = cards[idx + 1]
                target = next_card.header_widget if isinstance(next_card, FilterCardProtocol) else next_card
                target.setFocus(Qt.FocusReason.TabFocusReason)
                return True
        return False

    @staticmethod
    def navigate_card_up(
        cards: Sequence[QWidget],
        current_card: QWidget,
        to_last_option: bool = True,
    ) -> bool:
        """Focus the previous card (its last option if expanded, else header)."""
        if current_card in cards:
            idx = cards.index(current_card)
            if idx - 1 >= 0:
                prev_card = cards[idx - 1]
                is_expanded = prev_card.is_expanded if isinstance(prev_card, FilterCardProtocol) else False
                if to_last_option and isinstance(prev_card, CardOptionContainer) and is_expanded and prev_card.focus_last_option():
                    return True
                target = prev_card.header_widget if isinstance(prev_card, FilterCardProtocol) else prev_card
                target.setFocus(Qt.FocusReason.TabFocusReason)
                return True
        return False


class DynamicFocusChainMixin:
    """Unified mixin for container widgets managing dynamic lists/racks of reorderable items."""

    def sync_dynamic_focus_chain(
        self,
        *groups_or_widgets: Any,
        include_hidden: bool = False,
    ) -> list[QWidget]:
        """Re-chain Tab navigation order across all provided controls in sequence."""
        return DynamicFocusManager.sync_tab_order(*groups_or_widgets, include_hidden=include_hidden)


class FocusContainerMixin(DynamicFocusChainMixin):
    """Reusable mixin for composite UI containers (cards, panels, dialog sections).

    Provides unified, two-tier keyboard accessibility:
    - Sequential Tab Order (Macro navigation): Naturally traversed through the container's
      layout tree in visual order without disrupting Qt layout focus hierarchy.
    - Directional Arrow Navigation (Micro navigation): Returns form/value controls in
      order, while allowing action/utility buttons to be explicitly excluded via `exclude_from_arrow_nav`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._arrow_nav_excluded: set[QWidget] = set()
        self._focus_root_layout: QLayout | None = None

    def set_focus_root_layout(self, layout: QLayout) -> None:
        """Explicitly set the layout to search for focusable controls."""
        self._focus_root_layout = layout

    def exclude_from_arrow_nav(self, widget: QWidget) -> None:
        """Mark a widget (e.g. an action button) to be skipped during arrow navigation, retaining Tab access."""
        self._arrow_nav_excluded.add(widget)

    def include_in_arrow_nav(self, widget: QWidget) -> None:
        """Re-include a widget in arrow navigation if previously excluded."""
        self._arrow_nav_excluded.discard(widget)

    def collect_focusables(
        self,
        root_layout: QLayout | None = None,
        *,
        include_hidden: bool = False,
    ) -> list[QWidget]:
        """Collect all interactive widgets inside the container in visual layout order."""
        layout = root_layout
        if layout is None:
            layout = self._focus_root_layout
        if layout is None and isinstance(self, QWidget):
            layout = self.layout()
        if layout is None:
            return []

        focusables: list[QWidget] = []

        def collect(lay: QLayout) -> None:
            for i in range(lay.count()):
                item = lay.itemAt(i)
                if item is None:
                    continue
                w = item.widget()
                if w is not None:
                    if not include_hidden and (w.isHidden() or not w.isEnabled()):
                        continue
                    # ParamSlider or similar composite controls expose inner slider_widget
                    if isinstance(w, CompositeSlider):
                        target = w.slider_widget
                        if (include_hidden or (not target.isHidden() and target.isEnabled())) and target not in focusables:
                            focusables.append(target)
                    elif (w.focusPolicy() & Qt.FocusPolicy.TabFocus) and w not in focusables:
                        focusables.append(w)
                elif (sub_layout := item.layout()) is not None:
                    collect(sub_layout)

        collect(layout)
        return focusables

    def sync_tab_order(
        self,
        root_layout: QLayout | None = None,
    ) -> None:
        """No-op: Qt layout hierarchy naturally manages linear, unbroken Tab traversal."""
        pass

    def get_focusable_options(self) -> list[QWidget]:
        """Return ordered list of form controls for arrow navigation, excluding tab-only actions."""
        focusables = self.collect_focusables()
        excluded = self._arrow_nav_excluded
        return [w for w in focusables if w not in excluded]

    def navigate_option_down(self, current_widget: QWidget) -> bool:
        """Move focus downward within the container options."""
        options = self.get_focusable_options()
        if current_widget in options:
            idx = options.index(current_widget)
            if idx + 1 < len(options):
                options[idx + 1].setFocus(Qt.FocusReason.TabFocusReason)
            return True
        return False

    def navigate_option_up(self, current_widget: QWidget) -> bool:
        """Move focus upward within the container options."""
        options = self.get_focusable_options()
        if current_widget in options:
            idx = options.index(current_widget)
            if idx - 1 >= 0:
                options[idx - 1].setFocus(Qt.FocusReason.TabFocusReason)
            return True
        return False


class AccessibilityManager(QObject):
    """Manages global accessibility preferences:
    - show_focus_indicator: controls prominent keyboard focus styling.
    """

    accessibility_changed = pyqtSignal()

    def __init__(self, bridge: ConfigBridge, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._show_focus_indicator = bool(bridge.get("ui", "accessibility", "show_focus_indicator"))

        # Install button navigation event filter on QApplication instance
        self._button_nav_filter: StandardButtonNavigationFilter | None = StandardButtonNavigationFilter(self)
        app = QCoreApplication.instance()
        if app is not None:
            app.installEventFilter(self._button_nav_filter)

        bridge.config_changed.connect(self._on_config_changed)

    @property
    def show_focus_indicator(self) -> bool:
        return self._show_focus_indicator

    def set_show_focus_indicator(self, enabled: bool) -> None:
        self._show_focus_indicator = bool(enabled)
        self._bridge.set("ui.accessibility.show_focus_indicator", self._show_focus_indicator)
        self.accessibility_changed.emit()

    def _on_config_changed(self, path: str, value) -> None:
        if path == "ui.accessibility.show_focus_indicator":
            self._show_focus_indicator = bool(value)
            self.accessibility_changed.emit()
        elif path == "" and isinstance(value, dict):  # full snapshot reload
            acc = value.get("ui", {}).get("accessibility", {})
            self._show_focus_indicator = bool(acc.get("show_focus_indicator", False))
            self.accessibility_changed.emit()

    def close(self) -> None:
        """Remove application event filter and disconnect config listener."""
        if self._button_nav_filter is not None:
            app = QCoreApplication.instance()
            if app is not None:
                app.removeEventFilter(self._button_nav_filter)
            self._button_nav_filter = None
        with contextlib.suppress(TypeError, RuntimeError):
            self._bridge.config_changed.disconnect(self._on_config_changed)
