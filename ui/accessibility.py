from __future__ import annotations

import ctypes
from ctypes import byref, c_int, c_void_p, wintypes
from typing import TYPE_CHECKING
from PyQt6.QtCore import QCoreApplication, QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QWidget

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

    # 1. Direct screen reader speech engine (NVDA, JAWS, Narrator/SAPI)
    try:
        spk = _get_speaker()
        if spk is not None:
            spk.speak(text, interrupt=True)
    except Exception:
        pass

    # 2. Windows UI Automation Live Notification
    try:
        uia = ctypes.windll.UIAutomationCore
        oleaut32 = ctypes.windll.oleaut32

        hwnd = 0
        if widget is not None:
            top = widget.window()
            if top is not None:
                hwnd = int(top.winId())
        if not hwnd:
            hwnd = ctypes.windll.user32.GetForegroundWindow()
        if hwnd:
            SysAllocString = oleaut32.SysAllocString
            SysAllocString.restype = c_void_p
            SysAllocString.argtypes = [ctypes.c_wchar_p]
            SysFreeString = oleaut32.SysFreeString
            SysFreeString.argtypes = [c_void_p]

            uia.UiaRaiseNotificationEvent.argtypes = [c_void_p, c_int, c_int, c_void_p, c_void_p]
            uia.UiaRaiseNotificationEvent.restype = c_int

            pProvider = c_void_p()
            hr = uia.UiaHostProviderFromHwnd(wintypes.HWND(hwnd), byref(pProvider))
            if hr == 0 and pProvider.value:
                bstr = SysAllocString(text)
                act_bstr = SysAllocString("AudixLiveNotification")
                uia.UiaRaiseNotificationEvent(pProvider, 2, 2, bstr, act_bstr)
                SysFreeString(bstr)
                SysFreeString(act_bstr)
    except Exception:
        pass

    # 3. NotifyWinEvent state change hook
    if widget is not None:
        try:
            w_hwnd = int(widget.winId())
            user32 = ctypes.windll.user32
            user32.NotifyWinEvent(0x800A, wintypes.HWND(w_hwnd), -4, 0)
        except Exception:
            pass



class TooltipFilter(QObject):
    """Event filter that globally intercepts QEvent.Type.ToolTip to suppress
    unwanted screen reader announcements and popup chatter when tooltips are disabled."""

    def __init__(self, is_enabled_fn, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._is_enabled_fn = is_enabled_fn

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            if not self._is_enabled_fn():
                # Consume the event — prevents tooltip window creation and screen reader interruption
                return True
        return super().eventFilter(watched, event)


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
    """Execute a modal dialog while dimming and deactivating the parent background window."""
    top_parent = parent.window() if parent is not None else None
    overlay = ModalDimmerOverlay(top_parent) if top_parent is not None else None
    inert_target = (
        top_parent.centralWidget()
        if top_parent is not None and hasattr(top_parent, "centralWidget") and top_parent.centralWidget() is not None
        else top_parent
    )
    if inert_target is not None:
        inert_target.setEnabled(False)
    dialog.setEnabled(True)
    try:
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        if hasattr(dialog, "exec"):
            return dialog.exec()
        return 0
    finally:
        if inert_target is not None:
            inert_target.setEnabled(True)
        if overlay is not None:
            if top_parent is not None:
                top_parent.removeEventFilter(overlay)
            overlay.deleteLater()


def block_wheel_scroll(widget: QWidget) -> None:
    """Block mouse wheel adjustments on any widget (slider, combo, spinbox) without subclassing."""
    widget.wheelEvent = lambda event: event.ignore()


class AccessibilityManager(QObject):
    """Manages global accessibility preferences:
    - announce_tooltips: toggles whether tooltips pop up and are read by screen readers.
    - announce_containers: controls whether background card frames declare grouping names.
    - verbose_descriptions: controls whether verbose descriptions are announced.
    - high_contrast_focus: controls prominent keyboard focus styling.
    """

    accessibility_changed = pyqtSignal()

    def __init__(self, bridge: ConfigBridge, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._announce_tooltips = bool(
            bridge.get("ui", "accessibility", "announce_tooltips")
        )
        self._announce_containers = bool(
            bridge.get("ui", "accessibility", "announce_containers")
        )
        self._verbose_descriptions = bool(
            bridge.get("ui", "accessibility", "verbose_descriptions")
        )
        self._high_contrast_focus = bool(
            bridge.get("ui", "accessibility", "high_contrast_focus")
        )
        self._screen_reader_mode = bool(
            bridge.get("ui", "accessibility", "screen_reader_mode")
        )
        set_screen_reader_enabled(self._screen_reader_mode)
        self._show_focus_indicator = bool(
            bridge.get("ui", "accessibility", "show_focus_indicator")
        )

        # Install global tooltip filter on QApplication instance
        self._tooltip_filter = TooltipFilter(lambda: self._announce_tooltips, self)
        app = QCoreApplication.instance()
        if app is not None:
            app.installEventFilter(self._tooltip_filter)

        bridge.config_changed.connect(self._on_config_changed)

    @property
    def announce_tooltips(self) -> bool:
        return self._announce_tooltips

    @property
    def announce_containers(self) -> bool:
        return self._announce_containers

    @property
    def verbose_descriptions(self) -> bool:
        return self._verbose_descriptions

    @property
    def high_contrast_focus(self) -> bool:
        return self._high_contrast_focus

    @property
    def screen_reader_mode(self) -> bool:
        return self._screen_reader_mode

    @property
    def show_focus_indicator(self) -> bool:
        return self._show_focus_indicator

    def set_announce_tooltips(self, enabled: bool) -> None:
        self._announce_tooltips = bool(enabled)
        self._bridge.set("ui.accessibility.announce_tooltips", self._announce_tooltips)
        self.accessibility_changed.emit()

    def set_announce_containers(self, enabled: bool) -> None:
        self._announce_containers = bool(enabled)
        self._bridge.set("ui.accessibility.announce_containers", self._announce_containers)
        self.accessibility_changed.emit()

    def set_verbose_descriptions(self, enabled: bool) -> None:
        self._verbose_descriptions = bool(enabled)
        self._bridge.set("ui.accessibility.verbose_descriptions", self._verbose_descriptions)
        self.accessibility_changed.emit()

    def set_high_contrast_focus(self, enabled: bool) -> None:
        self._high_contrast_focus = bool(enabled)
        self._bridge.set("ui.accessibility.high_contrast_focus", self._high_contrast_focus)
        self.accessibility_changed.emit()

    def set_screen_reader_mode(self, enabled: bool) -> None:
        self._screen_reader_mode = bool(enabled)
        self._bridge.set("ui.accessibility.screen_reader_mode", self._screen_reader_mode)
        self.accessibility_changed.emit()

    def set_show_focus_indicator(self, enabled: bool) -> None:
        self._show_focus_indicator = bool(enabled)
        self._bridge.set("ui.accessibility.show_focus_indicator", self._show_focus_indicator)
        self.accessibility_changed.emit()

    def apply_recommended_profile(self) -> None:
        """Applies the recommended screen reader accessibility profile."""
        self.set_announce_tooltips(False)
        self.set_announce_containers(False)
        self.set_verbose_descriptions(False)
        self.set_high_contrast_focus(False)
        self.set_show_focus_indicator(False)
        self.set_screen_reader_mode(True)

    def _on_config_changed(self, path: str, value) -> None:
        if path == "ui.accessibility.announce_tooltips":
            self._announce_tooltips = bool(value)
            self.accessibility_changed.emit()
        elif path == "ui.accessibility.announce_containers":
            self._announce_containers = bool(value)
            self.accessibility_changed.emit()
        elif path == "ui.accessibility.verbose_descriptions":
            self._verbose_descriptions = bool(value)
            self.accessibility_changed.emit()
        elif path == "ui.accessibility.high_contrast_focus":
            self._high_contrast_focus = bool(value)
            self.accessibility_changed.emit()
        elif path == "ui.accessibility.screen_reader_mode":
            self._screen_reader_mode = bool(value)
            set_screen_reader_enabled(self._screen_reader_mode)
            self.accessibility_changed.emit()
        elif path == "ui.accessibility.show_focus_indicator":
            self._show_focus_indicator = bool(value)
            self.accessibility_changed.emit()
        elif path == "":  # full snapshot reload
            if isinstance(value, dict):
                acc = value.get("ui", {}).get("accessibility", {})
                self._announce_tooltips = bool(acc.get("announce_tooltips", False))
                self._announce_containers = bool(acc.get("announce_containers", False))
                self._verbose_descriptions = bool(acc.get("verbose_descriptions", False))
                self._high_contrast_focus = bool(acc.get("high_contrast_focus", True))
                self._screen_reader_mode = bool(acc.get("screen_reader_mode", False))
                set_screen_reader_enabled(self._screen_reader_mode)
                self._show_focus_indicator = bool(acc.get("show_focus_indicator", False))
                self.accessibility_changed.emit()
