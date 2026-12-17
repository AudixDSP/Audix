"""Interactive keyboard shortcut recorder widget for Audix Settings."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QCursor, QFocusEvent, QKeyEvent
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from ui.accessibility import announce
from ui.hotkey_manager import is_valid_hotkey
from ui.theme import get_icon

_MODIFIER_KEYS: frozenset[int] = frozenset(
    {
        Qt.Key.Key_Control,
        Qt.Key.Key_Shift,
        Qt.Key.Key_Alt,
        Qt.Key.Key_AltGr,
        Qt.Key.Key_Meta,
        Qt.Key.Key_Super_L,
        Qt.Key.Key_Super_R,
    }
)

_SPECIAL_KEY_TOKENS: dict[int, str] = {
    Qt.Key.Key_Backspace: "backspace",
    Qt.Key.Key_Return: "enter",
    Qt.Key.Key_Enter: "enter",
    Qt.Key.Key_Pause: "pause",
    Qt.Key.Key_CapsLock: "capslock",
    Qt.Key.Key_Space: "space",
    Qt.Key.Key_PageUp: "pageup",
    Qt.Key.Key_PageDown: "pagedown",
    Qt.Key.Key_End: "end",
    Qt.Key.Key_Home: "home",
    Qt.Key.Key_Left: "left",
    Qt.Key.Key_Up: "up",
    Qt.Key.Key_Right: "right",
    Qt.Key.Key_Down: "down",
    Qt.Key.Key_Print: "printscreen",
    Qt.Key.Key_Insert: "insert",
    Qt.Key.Key_Delete: "delete",
    Qt.Key.Key_Minus: "-",
    Qt.Key.Key_Equal: "=",
    Qt.Key.Key_BracketLeft: "[",
    Qt.Key.Key_BracketRight: "]",
    Qt.Key.Key_Backslash: "\\",
    Qt.Key.Key_Semicolon: ";",
    Qt.Key.Key_Apostrophe: "'",
    Qt.Key.Key_Comma: ",",
    Qt.Key.Key_Period: ".",
    Qt.Key.Key_Slash: "/",
    Qt.Key.Key_QuoteLeft: "`",
}

_DISPLAY_LABELS: dict[str, str] = {
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "shift": "Shift",
    "alt": "Alt",
    "win": "Win",
    "windows": "Win",
    "super": "Win",
    "backspace": "Backspace",
    "enter": "Enter",
    "return": "Enter",
    "pause": "Pause",
    "capslock": "CapsLock",
    "space": "Space",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "end": "End",
    "home": "Home",
    "left": "Left",
    "up": "Up",
    "right": "Right",
    "down": "Down",
    "printscreen": "PrintScreen",
    "prtsc": "PrintScreen",
    "insert": "Insert",
    "delete": "Delete",
    "del": "Delete",
}


def format_hotkey_display(hotkey: str) -> str:
    """Format a normalized hotkey string (e.g. 'ctrl+shift+m') for display."""
    parts = [p.strip().lower() for p in hotkey.split("+") if p.strip()]
    if not parts:
        return "Not set"
    formatted: list[str] = []
    for part in parts:
        if part in _DISPLAY_LABELS:
            formatted.append(_DISPLAY_LABELS[part])
        elif (part.startswith("f") and part[1:].isdigit()) or len(part) == 1:
            formatted.append(part.upper())
        else:
            formatted.append(part.title())
    return " + ".join(formatted)


def _qt_key_to_token(key: int) -> str | None:
    """Map a Qt key code to the lowercase token expected by ``parse_hotkey``."""
    if Qt.Key.Key_A <= key <= Qt.Key.Key_Z:
        return chr(key).lower()
    if Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
        return chr(key)
    if Qt.Key.Key_F1 <= key <= Qt.Key.Key_F12:
        return f"f{key - Qt.Key.Key_F1 + 1}"
    return _SPECIAL_KEY_TOKENS.get(key)


class _CaptureButton(QPushButton):
    """PushButton that captures key combinations when in recording mode."""

    def __init__(self, owner: HotkeyRecorder) -> None:
        super().__init__(owner)
        self._owner = owner
        self.setObjectName("HotkeyCaptureButton")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumWidth(220)

    def event(self, e: QEvent | None) -> bool:
        if e is not None and self._owner.is_recording and e.type() == QEvent.Type.ShortcutOverride:
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, a0: QKeyEvent | None) -> None:  # noqa: N802
        if a0 is None:
            return
        if not self._owner.is_recording:
            if a0.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                self._owner.start_recording()
                a0.accept()
                return
            super().keyPressEvent(a0)
            return

        key = a0.key()
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            self._owner.cancel_recording(silent=True)
            super().keyPressEvent(a0)
            return
        if key == Qt.Key.Key_Escape:
            self._owner.cancel_recording()
            a0.accept()
            return
        if key in _MODIFIER_KEYS:
            a0.accept()
            return

        self._owner.handle_recorded_key(key, a0.modifiers())
        a0.accept()

    def focusOutEvent(self, a0: QFocusEvent | None) -> None:  # noqa: N802
        super().focusOutEvent(a0)
        self._owner.handle_focus_out()


class HotkeyRecorder(QWidget):
    """Accessible interactive shortcut recorder with Clear action."""

    hotkey_changed = pyqtSignal(str)

    def __init__(self, label_prefix: str = "Shortcut", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label_prefix = label_prefix
        self._hotkey = ""
        self._is_recording = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._capture_btn = _CaptureButton(self)
        self._capture_btn.clicked.connect(self._on_capture_clicked)
        layout.addWidget(self._capture_btn, stretch=1)

        self._clear_btn = QPushButton()
        self._clear_btn.setObjectName("HotkeyClearButton")
        self._clear_btn.setIcon(get_icon("fa5s.times"))
        self._clear_btn.setIconSize(QSize(11, 11))
        self._clear_btn.setFixedSize(28, 28)
        self._clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._clear_btn.setAccessibleName(f"Clear {self._label_prefix}")
        self._clear_btn.setToolTip("Clear shortcut")
        self._clear_btn.clicked.connect(self._on_action_btn_clicked)
        layout.addWidget(self._clear_btn)

        self._sync_ui()

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    def hotkey(self) -> str:
        """Return the current normalized hotkey string."""
        return self._hotkey

    def set_hotkey(self, value: str) -> None:
        """Set the displayed hotkey without emitting ``hotkey_changed``."""
        self._hotkey = value.strip().lower()
        if self._is_recording:
            self._set_recording_state(False)
        else:
            self._sync_ui()

    def start_recording(self) -> None:
        """Enter interactive shortcut recording mode."""
        if self._is_recording:
            return
        self._set_recording_state(True)
        self._capture_btn.setFocus(Qt.FocusReason.OtherFocusReason)
        announce("Press shortcut")

    def handle_focus_out(self) -> None:
        """Cancel recording on focus loss unless focus moved to the cancel button."""
        if self._is_recording and self.focusWidget() is not self._clear_btn:
            self.cancel_recording(silent=True)

    def cancel_recording(self, *, silent: bool = False) -> None:
        """Exit recording mode without modifying the stored shortcut."""
        if not self._is_recording:
            return
        self._set_recording_state(False)
        if not silent:
            announce("Cancelled")

    def handle_recorded_key(self, key: int, modifiers: Qt.KeyboardModifier) -> None:
        """Convert a captured Qt key press into a normalized hotkey and emit if valid."""
        token = _qt_key_to_token(key)
        if token is None:
            return

        mods: list[str] = []
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            mods.append("ctrl")
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            mods.append("shift")
        if modifiers & Qt.KeyboardModifier.AltModifier:
            mods.append("alt")
        if modifiers & Qt.KeyboardModifier.MetaModifier:
            mods.append("win")

        is_function_key = token.startswith("f") and token[1:].isdigit()
        if not mods and not is_function_key:
            announce("Use a modifier key")
            return

        normalized = "+".join([*mods, token])
        if not is_valid_hotkey(normalized):
            return

        self._hotkey = normalized
        self._set_recording_state(False)
        announce(format_hotkey_display(normalized))
        self.hotkey_changed.emit(normalized)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh themed icons."""
        self._clear_btn.setIcon(get_icon("fa5s.times", theme_mode=theme_mode))

    def clear_hotkey(self) -> None:
        """Clear the current shortcut and exit recording mode."""
        changed = bool(self._hotkey)
        self._hotkey = ""
        self._set_recording_state(False)
        announce("Cleared")
        if changed:
            self.hotkey_changed.emit("")

    def _on_capture_clicked(self) -> None:
        if self._is_recording:
            self.cancel_recording()
        else:
            self.start_recording()

    def _on_action_btn_clicked(self) -> None:
        if self._is_recording:
            self.cancel_recording()
        else:
            self.clear_hotkey()

    def _set_recording_state(self, recording: bool) -> None:
        self._is_recording = recording
        self._capture_btn.setProperty("recording", recording)
        if (style := self._capture_btn.style()) is not None:
            style.unpolish(self._capture_btn)
            style.polish(self._capture_btn)
        self._sync_ui()

    def _sync_ui(self) -> None:
        if self._is_recording:
            self._capture_btn.setText("Press shortcut...")
            self._capture_btn.setAccessibleName(f"{self._label_prefix}: Press shortcut")
            self._clear_btn.setAccessibleName("Cancel")
            self._clear_btn.setToolTip("Cancel")
            self._clear_btn.setVisible(True)
        else:
            formatted = format_hotkey_display(self._hotkey)
            self._capture_btn.setText(formatted)
            self._capture_btn.setAccessibleName(f"{self._label_prefix}: {formatted}")
            self._clear_btn.setAccessibleName(f"Clear {self._label_prefix}")
            self._clear_btn.setToolTip("Clear shortcut")
            self._clear_btn.setVisible(bool(self._hotkey))
