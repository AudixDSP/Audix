from __future__ import annotations

import ctypes
from ctypes import byref, c_int, c_void_p, wintypes
from typing import TYPE_CHECKING
from PyQt6.QtCore import QCoreApplication, QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QDialogButtonBox, QMessageBox, QPushButton, QWidget

if TYPE_CHECKING:
    from ui.config_bridge import ConfigBridge


_speaker = None
_screen_reader_enabled = False


def is_screen_reader_enabled() -> bool:
    if _screen_reader_enabled:
        return True
    try:
        pv = wintypes.BOOL()
        if ctypes.windll.user32.SystemParametersInfoW(70, 0, byref(pv), 0):
            if bool(pv.value):
                return True
    except Exception:
        pass
    try:
        spk = _get_speaker()
        if spk is not None:
            for out in getattr(spk, "outputs", []):
                if getattr(out, "name", "").lower() != "sapi5" and getattr(out, "is_active", lambda: False)():
                    return True
    except Exception:
        pass
    return False


def set_screen_reader_enabled(enabled: bool) -> None:
    global _screen_reader_enabled
    _screen_reader_enabled = bool(enabled)


def _get_speaker():
    global _speaker
    if _speaker is None:
        try:
            import accessible_output2.outputs.auto
            _speaker = accessible_output2.outputs.auto.Auto()
        except Exception:
            _speaker = False
    return _speaker if _speaker is not False else None


def announce(text: str, widget: QWidget | None = None) -> None:
    """Announce text immediately to the screen reader in English."""
    if not text or not is_screen_reader_enabled():
        return

    try:
        spk = _get_speaker()
        if spk is not None:
            spk.speak(text, interrupt=True)
    except Exception:
        pass





class ComboBoxNavigationFilter(QObject):
    """Event filter that blocks accidental arrow-key changes and wheel scroll on standard QComboBox.

    - When popup is closed: Up/Down arrow keys are blocked from changing selection
      or opening the popup; instead focus moves to the next/prev option or widget.
    - When popup is closed: mouse wheel events are ignored to prevent accidental changes.
    - Space, Enter, and popup navigation/selection are handled natively by Qt.
    """

    def __init__(self, combo: QComboBox) -> None:
        super().__init__(combo)
        self._combo = combo

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        try:
            combo = getattr(self, "_combo", None)
            if combo is None or watched != combo:
                return False

            if event.type() == QEvent.Type.Wheel:
                if not combo.view().isVisible():
                    event.ignore()
                    return True

            elif event.type() == QEvent.Type.KeyPress:
                if not combo.view().isVisible():
                    if event.key() == Qt.Key.Key_Down:
                        card = self._find_card(combo)
                        if card and hasattr(card, "navigate_option_down"):
                            if card.navigate_option_down(combo):
                                return True
                        combo.focusNextChild()
                        return True
                    elif event.key() == Qt.Key.Key_Up:
                        card = self._find_card(combo)
                        if card and hasattr(card, "navigate_option_up"):
                            if card.navigate_option_up(combo):
                                return True
                        combo.focusPreviousChild()
                        return True

            return super().eventFilter(watched, event)
        except Exception:
            return False

    @staticmethod
    def _find_card(widget: QWidget) -> QWidget | None:
        w = widget.parentWidget()
        while w is not None:
            if hasattr(w, "navigate_option_down"):
                return w
            w = w.parentWidget()
        return None


def install_combo_navigation_filter(combo: QComboBox) -> ComboBoxNavigationFilter:
    """Block accidental arrow-key changes and wheel scroll on any standard QComboBox."""
    filt = ComboBoxNavigationFilter(combo)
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

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched == self.parentWidget() and event.type() == QEvent.Type.Resize:
            parent = self.parentWidget()
            if isinstance(parent, QWidget):
                self.setGeometry(parent.rect())
        return super().eventFilter(watched, event)


def exec_modal_with_dimmer(dialog: QWidget, parent: QWidget | None = None) -> int:
    """Execute a modal dialog while dimming the parent background window."""
    target = parent if parent is not None else dialog.parentWidget()
    top_parent = target.window() if target is not None else None
    overlay = ModalDimmerOverlay(top_parent) if top_parent is not None and top_parent != dialog else None
    try:
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        if hasattr(dialog, "exec"):
            return dialog.exec()
        return 0
    finally:
        if overlay is not None:
            if top_parent is not None:
                top_parent.removeEventFilter(overlay)
            overlay.deleteLater()


def block_wheel_scroll(widget: QWidget) -> None:
    """Block mouse wheel adjustments on any widget (slider, combo, spinbox) without subclassing."""
    widget.wheelEvent = lambda event: event.ignore()


class StandardButtonNavigationFilter(QObject):
    """Governs keyboard arrow navigation across QPushButton widgets.

    - Standalone buttons (Start Engine, Stop Engine, Hamburger, card headers, etc.):
      arrow keys are blocked to prevent focus from leaking to unrelated panels.
      They are traversed via Tab / Shift+Tab and activated via Space / Enter.
    - Sibling button groups and dialog boxes (QMessageBox Yes/No, QDialogButtonBox, button rows):
      Left/Right and Up/Down arrow keys navigate smoothly between sibling buttons
      within the container, wrapping at boundaries without leaking focus.
    """

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.KeyPress:
            if isinstance(watched, QPushButton):
                key = event.key()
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
                        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Up):
                            if idx > 0:
                                siblings[idx - 1].setFocus(Qt.FocusReason.TabFocusReason)
                    event.accept()
                    return True
        return super().eventFilter(watched, event)

    @staticmethod
    def _get_sibling_buttons(btn: QPushButton) -> list[QPushButton]:
        parent = btn.parentWidget()
        if parent is None:
            return []
        if isinstance(parent, QDialogButtonBox):
            return [b for b in parent.buttons() if not b.isHidden() and b.isEnabled()]
        win = parent.window()
        if isinstance(win, QMessageBox):
            return [b for b in win.findChildren(QPushButton) if not b.isHidden() and b.isEnabled()]
        layout = parent.layout()
        if layout is not None:
            btns: list[QPushButton] = []
            for i in range(layout.count()):
                item = layout.itemAt(i)
                w = item.widget() if item else None
                if isinstance(w, QPushButton) and not w.isHidden() and w.isEnabled():
                    btns.append(w)
            if len(btns) > 1:
                return btns
        return []


class AccessibilityManager(QObject):
    """Manages global accessibility preferences:
    - show_focus_indicator: controls prominent keyboard focus styling.
    """

    accessibility_changed = pyqtSignal()

    def __init__(self, bridge: ConfigBridge, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._show_focus_indicator = bool(
            bridge.get("ui", "accessibility", "show_focus_indicator")
        )

        # Install button navigation event filter on QApplication instance
        self._button_nav_filter = StandardButtonNavigationFilter(self)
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
        elif path == "":  # full snapshot reload
            if isinstance(value, dict):
                acc = value.get("ui", {}).get("accessibility", {})
                self._show_focus_indicator = bool(acc.get("show_focus_indicator", False))
                self.accessibility_changed.emit()
