"""Accessible application audio capture table and row widgets for Auxiliary Inputs."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QFileInfo, QModelIndex, QSize, Qt
from PyQt6.QtGui import QFocusEvent, QIcon, QKeyEvent, QPainter
from PyQt6.QtWidgets import (
    QApplication,
    QFileIconProvider,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ui.accessibility import announce, block_wheel_scroll
from ui.theme import get_icon, get_theme_color
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch

_ICON_CACHE: dict[str, QIcon] = {}
_ICON_PROVIDER: QFileIconProvider | None = None
_CLEANUP_CONNECTED: bool = False


def _clear_icon_cache() -> None:
    """Release cached Qt GUI icon objects before QApplication teardown."""
    global _ICON_PROVIDER, _CLEANUP_CONNECTED
    _ICON_CACHE.clear()
    _ICON_PROVIDER = None
    _CLEANUP_CONNECTED = False


def get_app_icon(exe_path: str, theme_mode: str | None = None) -> QIcon:
    """Retrieve application icon from executable file with theme-icon fallback (cached)."""
    global _ICON_PROVIDER, _CLEANUP_CONNECTED
    if exe_path:
        norm_path = os.path.normcase(os.path.normpath(exe_path))
        if norm_path in _ICON_CACHE:
            return _ICON_CACHE[norm_path]
        if os.path.isfile(norm_path):
            if _ICON_PROVIDER is None:
                _ICON_PROVIDER = QFileIconProvider()
                if not _CLEANUP_CONNECTED:
                    app = QApplication.instance()
                    if app is not None:
                        app.aboutToQuit.connect(_clear_icon_cache)
                        _CLEANUP_CONNECTED = True
            icon = _ICON_PROVIDER.icon(QFileInfo(norm_path))
            if not icon.isNull():
                _ICON_CACHE[norm_path] = icon
                return icon

    return get_icon("fa5s.window-maximize", theme_mode=theme_mode)


class AppAudioRowWidget(QWidget):
    """Row widget representing a single application's capture controls.

    Inner controls (ParamSlider, ToggleSwitch) are configured with NoFocus so they do
    not act as Tab stops, preserving table-level keyboard traversal while remaining
    fully mouse-operable.
    """

    def __init__(
        self,
        app_id: str,
        process_name: str,
        display_name: str,
        exe_path: str,
        is_running: bool,
        enabled: bool,
        volume: float,
        status: str,
        status_message: str,
        on_toggle_callback: Callable[[str, bool], None],
        on_volume_callback: Callable[[str, float], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.app_id = app_id
        self.process_name = process_name
        self.display_name = display_name
        self.exe_path = exe_path
        self.is_running = is_running
        self.enabled = enabled
        self.volume = volume
        self.status = status
        self.status_message = status_message
        self._on_toggle = on_toggle_callback
        self._on_volume = on_volume_callback

        self.setObjectName("AppAudioRow")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(12)

        # 1. App Logo (from executable via QFileIconProvider with theme fallback)
        self._logo_label = QLabel(self)
        self._logo_label.setObjectName("AppAudioLogo")
        self._logo_label.setFixedSize(28, 28)
        self._logo_label.setScaledContents(True)
        self._logo_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._update_logo()
        layout.addWidget(self._logo_label)

        # 2. App Name & Subtitle column
        name_col = QVBoxLayout()
        name_col.setSpacing(2)
        name_col.setContentsMargins(0, 0, 0, 0)

        self._title_label = QLabel(self.display_name, self)
        self._title_label.setObjectName("AppAudioTitle")
        self._title_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._title_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        name_col.addWidget(self._title_label)

        self._subtitle_label = QLabel(self._build_subtitle(), self)
        self._subtitle_label.setObjectName("AppAudioSubtitle")
        self._subtitle_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._subtitle_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        name_col.addWidget(self._subtitle_label)

        layout.addLayout(name_col, stretch=1)

        # 3. Volume Slider (ParamSlider widget standard across the app)
        self._slider = ParamSlider(
            "",
            0.0,
            2.0,
            initial=self.volume,
            step=0.01,
            suffix="%",
            decimals=2,
            display_as_percent=True,
            parent=self,
        )
        self._slider.set_label_visible(False)
        self._slider.setAccessibleName(f"{self.display_name} Volume")
        self._slider.setFixedWidth(240)
        self._slider.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        block_wheel_scroll(self._slider)
        # Use ClickFocus: controls accept clicks and programmatic focus, but do not act as Tab stops
        self._slider.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._slider.slider_widget.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._slider.value_box_widget.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._slider.value_changed.connect(self._handle_volume_changed)
        layout.addWidget(self._slider)

        # 4. Toggle Switch
        self._toggle = ToggleSwitch(parent=self, checked=self.enabled)
        self._toggle.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._toggle.toggled_signal.connect(self._handle_toggle_changed)
        layout.addWidget(self._toggle)

        self.setAccessibleName(self.get_accessible_name())
        self._apply_dimming()

    def _update_logo(self, theme_mode: str | None = None) -> None:
        icon = get_app_icon(self.exe_path, theme_mode=theme_mode)
        pix = icon.pixmap(28, 28)
        self._logo_label.setPixmap(pix)

    def _build_subtitle(self) -> str:
        if not self.is_running:
            return "Not running"
        if self.status == "capturing":
            return f"{self.process_name} • Capturing"
        elif self.status == "error":
            return f"{self.process_name} • Error"
        return f"{self.process_name} • Ready"

    def _apply_dimming(self) -> None:
        is_run = self.is_running
        self._title_label.setProperty("running", "true" if is_run else "false")
        self._subtitle_label.setProperty("running", "true" if is_run else "false")

        # Visual text color updates based on running state
        if not is_run:
            muted = get_theme_color("text_muted") or "#484f58"
            self._title_label.setStyleSheet(f"QLabel#AppAudioTitle {{ color: {muted}; font-weight: 600; font-size: 13px; }}")
            self._subtitle_label.setStyleSheet(f"QLabel#AppAudioSubtitle {{ color: {muted}; font-size: 11px; }}")
        else:
            primary = get_theme_color("text_primary") or "#e6edf3"
            secondary = get_theme_color("text_secondary") or "#8b949e"
            self._title_label.setStyleSheet(f"QLabel#AppAudioTitle {{ color: {primary}; font-weight: 600; font-size: 13px; }}")
            self._subtitle_label.setStyleSheet(f"QLabel#AppAudioSubtitle {{ color: {secondary}; font-size: 11px; }}")

    def _handle_volume_changed(self, value: float) -> None:
        self.volume = value
        self._on_volume(self.app_id, value)

    def _handle_toggle_changed(self, checked: bool) -> None:
        self.enabled = checked
        self.setAccessibleName(self.get_accessible_name())
        self._on_toggle(self.app_id, checked)

    def set_state(
        self,
        is_running: bool,
        enabled: bool,
        volume: float,
        status: str,
        status_message: str,
        display_name: str | None = None,
        exe_path: str = "",
    ) -> None:
        """Update row state in place with no flicker or signal bounce."""
        self.is_running = is_running
        self.enabled = enabled
        self.volume = volume
        self.status = status
        self.status_message = status_message
        if display_name:
            self.display_name = display_name
            self._title_label.setText(display_name)
            self._slider.setAccessibleName(f"{display_name} Volume")
        if exe_path and exe_path != self.exe_path:
            self.exe_path = exe_path
            self._update_logo()

        self._subtitle_label.setText(self._build_subtitle())
        self._apply_dimming()
        self.setAccessibleName(self.get_accessible_name())

        # Update slider without firing redundant signals
        if abs(self._slider.value() - volume) > 0.005:
            self._slider.set_value(volume)

        # Update toggle without firing redundant signals
        if self._toggle.isChecked() != enabled:
            self._toggle.set_checked_no_signal(enabled)

    @property
    def slider(self) -> ParamSlider:
        return self._slider

    def start_value_edit(self) -> None:
        """Open direct numeric value edit on this row's volume slider."""
        self._slider.value_box_widget.start_edit()

    def set_volume_no_signal(self, volume: float) -> None:
        """Set volume slider value without firing redundant signals."""
        self.volume = volume
        if abs(self._slider.value() - volume) > 0.005:
            self._slider.set_value(volume)

    def set_enabled_no_signal(self, enabled: bool) -> None:
        """Set toggle switch state without firing redundant signals."""
        self.enabled = enabled
        if self._toggle.isChecked() != enabled:
            self._toggle.set_checked_no_signal(enabled)

    def step_volume(self, delta: float) -> float:
        """Step volume by delta, updating slider and firing callback."""
        new_vol = max(0.0, min(2.0, round(self.volume + delta, 2)))
        if abs(new_vol - self.volume) > 1e-4:
            self.volume = new_vol
            self._slider.set_value(new_vol)
            self._on_volume(self.app_id, new_vol)
            pct = int(round(new_vol * 100))
            announce(str(pct), self)
        return self.volume

    def toggle_enabled(self) -> bool:
        """Toggle capture enable state, updating switch and firing callback."""
        new_en = not self.enabled
        self.enabled = new_en
        self._toggle.set_checked_no_signal(new_en)
        self.setAccessibleName(self.get_accessible_name())
        self._on_toggle(self.app_id, new_en)
        return self.enabled

    def get_accessible_name(self) -> str:
        return self.display_name

    def update_theme(self, theme_mode: str | None = None) -> None:
        self._update_logo(theme_mode=theme_mode)
        self._apply_dimming()


class AppAudioRowDelegate(QStyledItemDelegate):
    """Delegate ensuring full row coverage for AppAudioRowWidget without default checkbox indicator margin."""

    def updateEditorGeometry(self, editor: QWidget | None, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        if editor is not None:
            editor.setGeometry(option.rect)

    def paint(self, painter: QPainter | None, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        pass


class AppAudioTable(QListWidget):
    """Single focusable list widget for multi-application loopback capture.

    Keyboard Specification:
    - Up / Down: Move between apps (read natively by screen reader via item focus)
    - Left / Right: Change current app's volume slider by its step (0.01 / 1%)
    - Enter or Space: Toggle capture on/off for current app
    - Home / End: Jump to first / last app
    - Tab / Shift+Tab: Leave the list cleanly
    - Consumes its own arrow keys to prevent container interference
    """

    def __init__(
        self,
        on_toggle_callback: Callable[[str, bool], None],
        on_volume_callback: Callable[[str, float], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_toggle = on_toggle_callback
        self._on_volume = on_volume_callback

        self.setObjectName("AppAudioTable")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAccessibleName("App Audio")
        self.setItemDelegate(AppAudioRowDelegate(self))
        self.currentItemChanged.connect(self._on_current_item_changed)

    def _handle_row_toggle(self, app_id: str, enabled: bool) -> None:
        for r in range(self.count()):
            it = self.item(r)
            if it is not None and it.data(Qt.ItemDataRole.UserRole) == app_id:
                it.setCheckState(Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)
                break
        self._on_toggle(app_id, enabled)

    def _get_current_row_widget(self) -> AppAudioRowWidget | None:
        item = self.currentItem()
        if item is not None:
            w = self.itemWidget(item)
            if isinstance(w, AppAudioRowWidget):
                return w
        return None

    def focusInEvent(self, event: QFocusEvent | None) -> None:  # noqa: N802
        super().focusInEvent(event)
        if self.currentRow() < 0 and self.count() > 0:
            self.setCurrentRow(0)

    def focusOutEvent(self, event: QFocusEvent | None) -> None:  # noqa: N802
        super().focusOutEvent(event)

    def _on_current_item_changed(self, current: QListWidgetItem | None, previous: QListWidgetItem | None) -> None:
        pass

    def keyPressEvent(self, event: QKeyEvent | None) -> None:  # noqa: N802
        if event is None:
            return
        key = event.key()

        # 1. Up / Down: Move between apps
        if key == Qt.Key.Key_Up:
            cur = self.currentRow()
            if cur > 0:
                self.setCurrentRow(cur - 1)
            event.accept()
            return

        elif key == Qt.Key.Key_Down:
            cur = self.currentRow()
            if cur < self.count() - 1:
                self.setCurrentRow(cur + 1)
            event.accept()
            return

        # 2. Home / End: Jump to first / last app
        elif key == Qt.Key.Key_Home:
            if self.count() > 0:
                self.setCurrentRow(0)
            event.accept()
            return

        elif key == Qt.Key.Key_End:
            if self.count() > 0:
                self.setCurrentRow(self.count() - 1)
            event.accept()
            return

        # 3. Left / Right: Change current app's volume slider by step (0.01)
        elif key == Qt.Key.Key_Left:
            w = self._get_current_row_widget()
            if w is not None:
                w.step_volume(-0.01)
            event.accept()
            return

        elif key == Qt.Key.Key_Right:
            w = self._get_current_row_widget()
            if w is not None:
                w.step_volume(0.01)
            event.accept()
            return

        # 4. Space: Toggle capture on/off for current app
        elif key == Qt.Key.Key_Space:
            row_w = self._get_current_row_widget()
            item = self.currentItem()
            if row_w is not None and item is not None:
                new_en = row_w.toggle_enabled()
                item.setCheckState(Qt.CheckState.Checked if new_en else Qt.CheckState.Unchecked)
            event.accept()
            return

        # 5. Enter: Open direct numeric value edit on current app's volume slider
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            row_w = self._get_current_row_widget()
            if row_w is not None:
                row_w.start_value_edit()
            event.accept()
            return

        super().keyPressEvent(event)

    def sync_apps(self, app_items: list[dict[str, Any]]) -> None:
        """Diff-update app rows in place without rebuild, flicker, or selection jumps.

        Stable case-insensitive alphabetical order by display_name.
        """
        # Sort stable case-insensitively
        sorted_items = sorted(
            app_items,
            key=lambda x: (str(x.get("display_name", "")).lower(), str(x.get("process_name", "")).lower()),
        )

        # Remember currently selected app ID to preserve focus
        cur_row = self.currentRow()
        cur_item = self.item(cur_row) if cur_row >= 0 else None
        selected_app_id = cur_item.data(Qt.ItemDataRole.UserRole) if cur_item is not None else None

        # Existing items map: app_id -> (row_idx, item, widget)
        existing: dict[str, tuple[int, QListWidgetItem, AppAudioRowWidget]] = {}
        for r in range(self.count()):
            it = self.item(r)
            if it is None:
                continue
            aid = str(it.data(Qt.ItemDataRole.UserRole) or "")
            w = self.itemWidget(it)
            if aid and isinstance(w, AppAudioRowWidget):
                existing[aid] = (r, it, w)

        desired_ids = [str(x["app_id"]) for x in sorted_items]
        desired_id_set = set(desired_ids)

        # 1. Remove obsolete items (iterating backwards)
        for r in range(self.count() - 1, -1, -1):
            it = self.item(r)
            if it is None:
                continue
            aid = str(it.data(Qt.ItemDataRole.UserRole) or "")
            if aid not in desired_id_set:
                row_widget = self.itemWidget(it)
                if row_widget is not None:
                    self.removeItemWidget(it)
                    row_widget.deleteLater()
                self.takeItem(r)

        # 2. Update existing items in-place and insert new ones in sorted order
        for target_idx, app_data in enumerate(sorted_items):
            aid = str(app_data["app_id"])
            pname = str(app_data.get("process_name", ""))
            dname = str(app_data.get("display_name", ""))
            exe_path = str(app_data.get("exe_path", ""))
            is_running = bool(app_data.get("is_running", False))
            enabled = bool(app_data.get("enabled", False))
            volume = float(app_data.get("volume", 1.0))
            status = str(app_data.get("status", "idle"))
            status_message = str(app_data.get("status_message", ""))

            if aid in existing:
                _, item, widget = existing[aid]
                item.setText(dname)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)
                current_idx = self.row(item)
                if current_idx != target_idx:
                    self.removeItemWidget(item)
                    widget.deleteLater()
                    taken_item = self.takeItem(current_idx)
                    new_widget = AppAudioRowWidget(
                        app_id=aid,
                        process_name=pname,
                        display_name=dname,
                        exe_path=exe_path,
                        is_running=is_running,
                        enabled=enabled,
                        volume=volume,
                        status=status,
                        status_message=status_message,
                        on_toggle_callback=self._handle_row_toggle,
                        on_volume_callback=self._on_volume,
                        parent=self,
                    )
                    if taken_item is not None:
                        self.insertItem(target_idx, taken_item)
                        self.setItemWidget(taken_item, new_widget)
                        existing[aid] = (target_idx, taken_item, new_widget)
                else:
                    widget.set_state(
                        is_running=is_running,
                        enabled=enabled,
                        volume=volume,
                        status=status,
                        status_message=status_message,
                        display_name=dname,
                        exe_path=exe_path,
                    )
            else:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, aid)
                item.setSizeHint(QSize(0, 56))
                item.setText(dname)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)

                widget = AppAudioRowWidget(
                    app_id=aid,
                    process_name=pname,
                    display_name=dname,
                    exe_path=exe_path,
                    is_running=is_running,
                    enabled=enabled,
                    volume=volume,
                    status=status,
                    status_message=status_message,
                    on_toggle_callback=self._handle_row_toggle,
                    on_volume_callback=self._on_volume,
                    parent=self,
                )
                self.insertItem(target_idx, item)
                self.setItemWidget(item, widget)
                existing[aid] = (target_idx, item, widget)

        # 3. Restore selection and focus without jumping
        if selected_app_id is not None:
            for r in range(self.count()):
                it = self.item(r)
                if it is not None and it.data(Qt.ItemDataRole.UserRole) == selected_app_id:
                    if self.currentRow() != r:
                        self.setCurrentRow(r)
                    break
        elif self.count() > 0 and self.currentRow() < 0:
            self.setCurrentRow(0)

    def update_row_volume(self, app_id: str, volume: float) -> None:
        """Update volume for a specific application row without signal feedback."""
        for r in range(self.count()):
            it = self.item(r)
            if it is not None and it.data(Qt.ItemDataRole.UserRole) == app_id:
                w = self.itemWidget(it)
                if isinstance(w, AppAudioRowWidget):
                    w.set_volume_no_signal(volume)
                break

    def update_row_enabled(self, app_id: str, enabled: bool) -> None:
        """Update enabled toggle for a specific application row without signal feedback."""
        for r in range(self.count()):
            it = self.item(r)
            if it is not None and it.data(Qt.ItemDataRole.UserRole) == app_id:
                it.setCheckState(Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)
                w = self.itemWidget(it)
                if isinstance(w, AppAudioRowWidget):
                    w.set_enabled_no_signal(enabled)
                break

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme updates across all row widgets."""
        for r in range(self.count()):
            it = self.item(r)
            if it is not None:
                w = self.itemWidget(it)
                if isinstance(w, AppAudioRowWidget):
                    w.update_theme(theme_mode=theme_mode)
