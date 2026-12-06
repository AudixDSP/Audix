"""Studio-grade Crosspoint Patchbay + Route Inspector UI for the Audix Routing Matrix."""

from __future__ import annotations

import contextlib
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import QPoint, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QContextMenuEvent,
    QFocusEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QResizeEvent,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.routing import (
    MONITOR_DEST_ID,
    AudioRoutingMatrix,
    RouteCell,
    RoutingChangeEvent,
    SourceDescriptor,
    SourceKind,
)
from ui.accessibility import FocusContainerMixin, announce, install_combo_navigation_filter, safe_remove_widget, sync_tab_order
from ui.config_bridge import ConfigBridge
from ui.theme import get_colors, get_current_theme, get_theme_color
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch

_GROUP_ORDER: tuple[tuple[SourceKind, str], ...] = (
    (SourceKind.MICROPHONE, "MICROPHONES"),
    (SourceKind.MEDIA_PLAYER, "MEDIA"),
    (SourceKind.APPLICATION, "APPLICATIONS"),
)


class _MatrixScrollArea(QScrollArea):
    """Scroll area that ignores Ctrl+Wheel so crosspoint volume adjustment never scrolls the grid."""

    def wheelEvent(self, a0: QWheelEvent | None) -> None:  # noqa: N802
        if a0 is not None and (a0.modifiers() & Qt.KeyboardModifier.ControlModifier):
            a0.ignore()
            return
        super().wheelEvent(a0)


class _CrosspointButton(QPushButton):
    """Compact matrix crosspoint button with 2D arrow navigation, wheel volume, and NVDA state.

    Implements ``KeyboardNavigable`` methods so ``StandardButtonNavigationFilter`` delegates
    arrow-key navigation directly to the patchbay grid.
    """

    selected = pyqtSignal(str, str)
    multi_select_requested = pyqtSignal(str, str)
    toggle_requested = pyqtSignal(str, str)
    volume_delta_requested = pyqtSignal(str, str, float)
    ducking_toggle_requested = pyqtSignal(str, str)
    reset_requested = pyqtSignal(str, str)
    navigate_requested = pyqtSignal(int, int, int, int)

    def __init__(
        self,
        source_id: str,
        dest_id: str,
        row_idx: int,
        col_idx: int,
        *,
        source_name: str,
        dest_name: str,
        is_self_mic: bool,
        is_microphone: bool = False,
        volume_step: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._source_id = source_id
        self._dest_id = dest_id
        self._row_idx = row_idx
        self._col_idx = col_idx
        self._source_name = source_name
        self._dest_name = dest_name
        self._is_microphone = is_microphone or is_self_mic
        self._volume_step = volume_step
        self._cell = RouteCell(enabled=False, volume=1.0, ducking=False)
        self._is_selected = False
        self._last_style_key: tuple[str, bool, bool] | None = None

        self.setObjectName("RoutingCrosspointButton")
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        fm = self.fontMetrics()
        min_w = max(78, fm.horizontalAdvance("100% D") + fm.horizontalAdvance("00"))
        row_h = max(34, fm.height() + 16)
        self.setMinimumSize(min_w, row_h)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.clicked.connect(self._on_clicked)

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    def dest_id(self) -> str:
        return self._dest_id

    @property
    def supports_ducking(self) -> bool:
        return not self._is_microphone and self._dest_id != MONITOR_DEST_ID

    def set_selected_visual(self, selected: bool, theme_mode: str | None = None) -> None:
        self._is_selected = selected
        self.apply_theme(theme_mode)

    def update_cell(self, cell: RouteCell, theme_mode: str | None = None) -> None:
        self._cell = cell
        self._refresh_text_and_a11y()
        self.apply_theme(theme_mode)

    def _refresh_text_and_a11y(self) -> None:
        pct = int(round(self._cell.volume * 100.0))
        if not self._cell.enabled:
            self.setText("—")
            a11y = f"{self._source_name} to {self._dest_name}, Off"
        else:
            show_duck = self.supports_ducking and self._cell.ducking
            self.setText(f"{pct}% D" if show_duck else f"{pct}%")
            a11y = f"{self._source_name} to {self._dest_name}, {pct}%"
            if show_duck:
                a11y = f"{a11y}, Ducking"
        self.setAccessibleName(a11y)
        self.setToolTip(a11y)

    def apply_theme(self, theme_mode: str | None = None) -> None:
        mode = theme_mode or get_current_theme()
        style_key = (mode, self._cell.enabled, self._is_selected)
        if style_key == self._last_style_key:
            self.update()
            return
        self._last_style_key = style_key
        colors = get_colors(mode)
        if self._cell.enabled:
            bg = colors["bg_selected"] if self._is_selected else colors["bg_button"]
            border = colors["border_focus"] if self._is_selected else colors["toggle_on"]
            fg = colors["text_primary"]
            weight = "600"
        else:
            bg = colors["bg_hover"] if self._is_selected else colors["bg_darkest"]
            border = colors["border_focus"] if self._is_selected else colors["border"]
            fg = colors["text_muted"]
            weight = "400"

        border_w = 2 if self._is_selected else 1
        hover_bg = colors["bg_button_hover"]
        focus_border = colors["border_focus"]
        self.setStyleSheet(
            f"""
            QPushButton#RoutingCrosspointButton {{
                background-color: {bg};
                color: {fg};
                border: {border_w}px solid {border};
                border-radius: 6px;
                font-size: 12px;
                font-weight: {weight};
                padding: 4px 6px;
            }}
            QPushButton#RoutingCrosspointButton:hover {{
                background-color: {hover_bg};
                border-color: {focus_border};
            }}
            QPushButton#RoutingCrosspointButton:focus {{
                border: 2px solid {focus_border};
            }}
            """
        )

    def _on_clicked(self) -> None:
        self.selected.emit(self._source_id, self._dest_id)
        self.toggle_requested.emit(self._source_id, self._dest_id)

    def mousePressEvent(self, e: QMouseEvent | None) -> None:  # noqa: N802
        if e is not None and e.button() == Qt.MouseButton.LeftButton and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.multi_select_requested.emit(self._source_id, self._dest_id)
            e.accept()
            return
        super().mousePressEvent(e)

    def paintEvent(self, a0: QPaintEvent | None) -> None:  # noqa: N802
        super().paintEvent(a0)
        if not self._cell.enabled or self._cell.volume <= 0.0:
            return
        ratio = max(0.0, min(1.0, self._cell.volume))
        inner = QRectF(self.rect()).adjusted(2.0, 2.0, -2.0, -2.0)
        if inner.width() <= 0.0 or inner.height() <= 0.0:
            return
        fill_rect = QRectF(inner.left(), inner.top(), inner.width() * ratio, inner.height())
        colors = get_colors(get_current_theme())
        fill_color = QColor(colors["toggle_on"])
        fill_color.setAlpha(36)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        clip = QPainterPath()
        clip.addRoundedRect(inner, 4.0, 4.0)
        painter.setClipPath(clip)
        painter.fillRect(fill_rect, fill_color)
        painter.end()

    # -- KeyboardNavigable protocol methods ---------------------------------

    def navigate_option_down(self, current_widget: QWidget) -> bool:
        _ = current_widget
        self.navigate_requested.emit(self._row_idx, self._col_idx, 1, 0)
        return True

    def navigate_option_up(self, current_widget: QWidget) -> bool:
        _ = current_widget
        self.navigate_requested.emit(self._row_idx, self._col_idx, -1, 0)
        return True

    # -- Events -------------------------------------------------------------

    def focusInEvent(self, a0: QFocusEvent | None) -> None:  # noqa: N802
        super().focusInEvent(a0)
        self.selected.emit(self._source_id, self._dest_id)

    def keyPressEvent(self, a0: QKeyEvent | None) -> None:  # noqa: N802
        if a0 is None:
            return
        key = a0.key()
        if key == Qt.Key.Key_Up:
            self.navigate_requested.emit(self._row_idx, self._col_idx, -1, 0)
            a0.accept()
            return
        if key == Qt.Key.Key_Down:
            self.navigate_requested.emit(self._row_idx, self._col_idx, 1, 0)
            a0.accept()
            return
        if key == Qt.Key.Key_Left:
            self.navigate_requested.emit(self._row_idx, self._col_idx, 0, -1)
            a0.accept()
            return
        if key == Qt.Key.Key_Right:
            self.navigate_requested.emit(self._row_idx, self._col_idx, 0, 1)
            a0.accept()
            return
        if key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.selected.emit(self._source_id, self._dest_id)
            self.toggle_requested.emit(self._source_id, self._dest_id)
            a0.accept()
            return
        if (a0.modifiers() & Qt.KeyboardModifier.ControlModifier) and key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.volume_delta_requested.emit(self._source_id, self._dest_id, self._volume_step)
            a0.accept()
            return
        if (a0.modifiers() & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_Minus:
            self.volume_delta_requested.emit(self._source_id, self._dest_id, -self._volume_step)
            a0.accept()
            return
        super().keyPressEvent(a0)

    def wheelEvent(self, a0: QWheelEvent | None) -> None:  # noqa: N802
        if a0 is None:
            return
        if not (a0.modifiers() & Qt.KeyboardModifier.ControlModifier):
            a0.ignore()
            return
        delta = a0.angleDelta().y()
        if delta != 0:
            direction = 1.0 if delta > 0 else -1.0
            self.selected.emit(self._source_id, self._dest_id)
            self.volume_delta_requested.emit(self._source_id, self._dest_id, direction * self._volume_step)
            a0.accept()
            return
        a0.ignore()

    def contextMenuEvent(self, a0: QContextMenuEvent | None) -> None:  # noqa: N802
        if a0 is None:
            return
        self.selected.emit(self._source_id, self._dest_id)
        menu = QMenu(self)
        toggle_action = QAction("Disable Route" if self._cell.enabled else "Enable Route", menu)
        toggle_action.triggered.connect(lambda: self.toggle_requested.emit(self._source_id, self._dest_id))
        menu.addAction(toggle_action)

        if self.supports_ducking:
            duck_action = QAction("Disable Auto-Duck" if self._cell.ducking else "Enable Auto-Duck", menu)
            duck_action.triggered.connect(lambda: self.ducking_toggle_requested.emit(self._source_id, self._dest_id))
            menu.addAction(duck_action)

        reset_action = QAction("Reset to Default", menu)
        reset_action.triggered.connect(lambda: self.reset_requested.emit(self._source_id, self._dest_id))
        menu.addAction(reset_action)

        menu.exec(a0.globalPos())
        a0.accept()


class RoutingMatrixPanel(QWidget, FocusContainerMixin):
    """Unified Per-Source x Per-Bus Crosspoint Patchbay with bottom Route Inspector."""

    _matrix_event_signal = pyqtSignal(object)

    def __init__(
        self,
        bridge: ConfigBridge,
        routing_matrix: AudioRoutingMatrix,
        watch_bridge: Any | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._matrix = routing_matrix
        self._watch_bridge = watch_bridge or bridge.watch_bridge

        self._cells_map: dict[tuple[str, str], _CrosspointButton] = {}
        self._grid_buttons: list[list[_CrosspointButton]] = []
        self._row_headers: list[QFrame] = []
        self._active_row_idx: int | None = None
        self._selected_key: tuple[str, str] | None = None
        self._selected_keys: list[tuple[str, str]] = []
        self._syncing_inspector = False
        self._syncing_monitor = False
        self._subscribed = False

        self.setObjectName("RoutingMatrixPanel")
        self.setAccessibleName("Routing Matrix")
        self.setAccessibleDescription("")

        self._setup_ui()

        self._matrix_event_signal.connect(self._on_matrix_event)
        self._matrix.subscribe(self._on_matrix_event_threadsafe)
        self._subscribed = True

        self._bridge.config_changed.connect(self._on_config_changed)
        self._bridge.bus_list_changed.connect(self._rebuild_grid)
        if self._watch_bridge is not None:
            self._watch_bridge.devices_changed.connect(self._on_devices_changed)

        self._populate_monitor_devices()
        self._sync_monitor_controls_from_config()
        self._rebuild_grid()
        self.update_theme()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _read_monitor_bounds(self) -> tuple[float, float, float]:
        try:
            v_min = float(self._bridge.get("background_audio", "monitor_volume_min"))
            v_max = float(self._bridge.get("background_audio", "monitor_volume_max"))
            v_step = float(self._bridge.get("background_audio", "monitor_volume_step"))
            return v_min, v_max, v_step
        except (KeyError, TypeError, ValueError):
            return self._matrix.volume_min, self._matrix.volume_max, self._matrix.volume_step

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(12)

        # 1. Header + Local Monitor Controls
        header_row = QHBoxLayout()
        header_row.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel("Routing Matrix")
        title_lbl.setObjectName("PageTitle")
        title_col.addWidget(title_lbl)

        desc_lbl = QLabel("Route microphones, media, and applications to output buses and local monitor")
        desc_lbl.setObjectName("PageSubtitle")
        title_col.addWidget(desc_lbl)
        header_row.addLayout(title_col)

        self._monitor_card = QFrame()
        self._monitor_card.setObjectName("RoutingMonitorHeader")
        mon_layout = QHBoxLayout(self._monitor_card)
        mon_layout.setContentsMargins(12, 8, 12, 8)
        mon_layout.setSpacing(10)

        mon_lbl = QLabel("LOCAL MONITOR")
        mon_lbl.setObjectName("SectionHeaderLabel")
        mon_layout.addWidget(mon_lbl)

        self._monitor_toggle = ToggleSwitch(checked=False)
        self._monitor_toggle.setAccessibleName("Local Monitor")
        self._monitor_toggle.toggled_signal.connect(self._on_monitor_enabled_toggled)
        mon_layout.addWidget(self._monitor_toggle)

        self._monitor_device_combo = QComboBox()
        self._monitor_device_combo.setObjectName("MonitorDeviceCombo")
        self._monitor_device_combo.setAccessibleName("Monitor Device")
        self._monitor_device_combo.setMinimumWidth(180)
        self._monitor_device_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._monitor_device_combo.setMinimumContentsLength(16)
        install_combo_navigation_filter(self._monitor_device_combo)
        self._monitor_device_combo.currentIndexChanged.connect(self._on_monitor_device_changed)
        mon_layout.addWidget(self._monitor_device_combo)

        mon_min, mon_max, mon_step = self._read_monitor_bounds()
        self._monitor_vol_slider = ParamSlider(
            "Master",
            mon_min,
            mon_max,
            mon_min,
            step=mon_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._monitor_vol_slider.setAccessibleName("Monitor Volume")
        self._monitor_vol_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._monitor_vol_slider.slider_widget.setMinimumWidth(
            max(100, self.fontMetrics().horizontalAdvance("M" * 8))
        )
        self._monitor_vol_slider.value_changed.connect(self._on_monitor_volume_changed)
        mon_layout.addWidget(self._monitor_vol_slider, stretch=1)

        header_row.addWidget(self._monitor_card, stretch=1)
        main_layout.addLayout(header_row)

        # 2. Patchbay Grid inside Scroll Area with Sticky Column Header
        self._grid_pane = QFrame()
        self._grid_pane.setObjectName("RoutingPatchbayPane")
        pane_layout = QVBoxLayout(self._grid_pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)
        pane_layout.setSpacing(0)

        self._header_scroll = QScrollArea()
        self._header_scroll.setWidgetResizable(True)
        self._header_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._header_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._header_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._header_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._header_scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if (hvp := self._header_scroll.viewport()) is not None:
            hvp.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._header_host = QFrame()
        self._header_host.setObjectName("RoutingHeaderBar")
        self._header_host.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._header_layout = QGridLayout(self._header_host)
        self._header_layout.setContentsMargins(14, 10, 14, 8)
        self._header_layout.setHorizontalSpacing(8)
        self._header_layout.setVerticalSpacing(0)
        self._header_scroll.setWidget(self._header_host)
        pane_layout.addWidget(self._header_scroll)

        self._scroll_area = _MatrixScrollArea()
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if (vp := self._scroll_area.viewport()) is not None:
            vp.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._grid_host = QWidget()
        self._grid_host.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._grid_layout = QGridLayout(self._grid_host)
        self._grid_layout.setContentsMargins(14, 8, 14, 12)
        self._grid_layout.setHorizontalSpacing(8)
        self._grid_layout.setVerticalSpacing(6)
        self._grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._scroll_area.setWidget(self._grid_host)

        if (hsb := self._scroll_area.horizontalScrollBar()) is not None and (
            hdr_hsb := self._header_scroll.horizontalScrollBar()
        ) is not None:
            hsb.valueChanged.connect(hdr_hsb.setValue)
        if (vsb := self._scroll_area.verticalScrollBar()) is not None:
            vsb.rangeChanged.connect(lambda _min, _max: QTimer.singleShot(0, self._sync_header_geometry))

        pane_layout.addWidget(self._scroll_area, stretch=1)
        main_layout.addWidget(self._grid_pane, stretch=1)

        # 3. Bottom Horizontal Route Inspector Bar
        self._inspector_bar = QFrame()
        self._inspector_bar.setObjectName("RouteInspectorBar")
        insp_layout = QHBoxLayout(self._inspector_bar)
        insp_layout.setContentsMargins(16, 10, 16, 10)
        insp_layout.setSpacing(14)

        self._inspector_title = QLabel("Select a crosspoint to inspect")
        self._inspector_title.setObjectName("RouteInspectorTitle")
        self._inspector_title.setMinimumWidth(200)
        insp_layout.addWidget(self._inspector_title)

        enabled_lbl = QLabel("Route")
        enabled_lbl.setObjectName("ParamLabel")
        insp_layout.addWidget(enabled_lbl)

        self._inspector_enabled = ToggleSwitch(checked=False)
        self._inspector_enabled.setAccessibleName("Route")
        self._inspector_enabled.toggled_signal.connect(self._on_inspector_enabled_toggled)
        insp_layout.addWidget(self._inspector_enabled)

        self._inspector_volume = ParamSlider(
            "Send Vol",
            self._matrix.volume_min,
            self._matrix.volume_max,
            self._matrix.default_cell.volume,
            step=self._matrix.volume_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._inspector_volume.setAccessibleName("Send Volume")
        self._inspector_volume.value_changed.connect(self._on_inspector_volume_changed)
        insp_layout.addWidget(self._inspector_volume, stretch=1)

        duck_lbl = QLabel("Auto-Duck")
        duck_lbl.setObjectName("ParamLabel")
        insp_layout.addWidget(duck_lbl)

        self._inspector_ducking = ToggleSwitch(checked=False)
        self._inspector_ducking.setAccessibleName("Auto-Duck")
        self._inspector_ducking.toggled_signal.connect(self._on_inspector_ducking_toggled)
        insp_layout.addWidget(self._inspector_ducking)

        self._inspector_reset_btn = QPushButton("Reset")
        self._inspector_reset_btn.setObjectName("RouteInspectorResetButton")
        self._inspector_reset_btn.setAccessibleName("Reset")
        self._inspector_reset_btn.clicked.connect(self._on_inspector_reset_clicked)
        insp_layout.addWidget(self._inspector_reset_btn)

        main_layout.addWidget(self._inspector_bar)
        self._set_inspector_controls_enabled(False)
        self.set_focus_root_layout(main_layout)

    # ------------------------------------------------------------------
    # Thread-Safe Matrix Subscription & Config Sync
    # ------------------------------------------------------------------

    def _on_matrix_event_threadsafe(self, event: RoutingChangeEvent) -> None:
        if not self._subscribed or sip.isdeleted(self):
            return
        self._matrix_event_signal.emit(event)

    def _on_matrix_event(self, event: object) -> None:
        if not isinstance(event, RoutingChangeEvent):
            return
        if event.kind == "cell_changed" and event.source_id is not None and event.dest_id is not None:
            key = (event.source_id, event.dest_id)
            btn = self._cells_map.get(key)
            if btn is not None:
                btn.update_cell(self._matrix.get_cell(event.source_id, event.dest_id))
            if self._selected_key == key:
                self._sync_inspector()
            return
        self._rebuild_grid()

    def _on_config_changed(self, path: str, _value: Any) -> None:
        if path in (
            "",
            "background_audio.monitor_enabled",
            "background_audio.monitor_volume",
            "background_audio.monitor_device_index",
        ):
            self._sync_monitor_controls_from_config()
            if path in ("", "background_audio.monitor_enabled") and not self._matrix.is_config_synced:
                self._rebuild_grid()
        elif path.startswith("buses.") and path.endswith(".name"):
            self._rebuild_grid()

    # ------------------------------------------------------------------
    # Monitor Header Controls
    # ------------------------------------------------------------------

    def _populate_monitor_devices(self) -> None:
        self._syncing_monitor = True
        try:
            self._monitor_device_combo.clear()
            self._monitor_device_combo.addItem("System Default", None)
            devices = (
                self._watch_bridge.output_devices
                if self._watch_bridge is not None and self._watch_bridge.devices
                else []
            )
            for dev in devices:
                idx = dev.portaudio_index
                name = dev.name
                self._monitor_device_combo.addItem(name, idx)
        finally:
            self._syncing_monitor = False

    def _sync_monitor_controls_from_config(self) -> None:
        self._syncing_monitor = True
        try:
            try:
                enabled = bool(self._bridge.get("background_audio", "monitor_enabled"))
                vol = float(self._bridge.get("background_audio", "monitor_volume"))
                dev_idx = self._bridge.get("background_audio", "monitor_device_index")
            except (KeyError, TypeError, ValueError):
                enabled = False
                vol = self._matrix.default_cell.volume
                dev_idx = None

            self._monitor_toggle.set_checked_no_signal(enabled)
            self._monitor_vol_slider.set_value(vol)
            self._monitor_vol_slider.setEnabled(enabled)
            self._monitor_device_combo.setEnabled(enabled)

            for i in range(self._monitor_device_combo.count()):
                if self._monitor_device_combo.itemData(i) == dev_idx:
                    self._monitor_device_combo.setCurrentIndex(i)
                    break
        finally:
            self._syncing_monitor = False

    def _on_monitor_enabled_toggled(self, enabled: bool) -> None:
        if self._syncing_monitor:
            return
        self._monitor_vol_slider.setEnabled(enabled)
        self._monitor_device_combo.setEnabled(enabled)
        self._bridge.set("background_audio.monitor_enabled", enabled)
        self._sync_panel_focus()

    def _on_monitor_volume_changed(self, value: float) -> None:
        if self._syncing_monitor:
            return
        self._bridge.set("background_audio.monitor_volume", value)

    def _on_monitor_device_changed(self, index: int) -> None:
        if self._syncing_monitor or index < 0:
            return
        self._bridge.set("background_audio.monitor_device_index", self._monitor_device_combo.itemData(index))

    # ------------------------------------------------------------------
    # Patchbay Grid Reconstruction
    # ------------------------------------------------------------------

    def _on_devices_changed(self, _changeset: Any = None) -> None:
        self._populate_monitor_devices()
        self._sync_monitor_controls_from_config()

    def _resolve_dest_name(self, dest_id: str) -> str:
        if dest_id == MONITOR_DEST_ID:
            return "Local Monitor"
        with contextlib.suppress(KeyError, TypeError):
            cfg_name = self._bridge.get("buses", dest_id, "name")
            if isinstance(cfg_name, str) and cfg_name.strip():
                return cfg_name.strip()
        return self._matrix.get_bus_name(dest_id)

    @staticmethod
    def _clear_grid_layout(layout: QGridLayout) -> None:
        while layout.count():
            item = layout.itemAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                safe_remove_widget(layout, widget)
            else:
                layout.takeAt(0)
        for col in range(layout.columnCount()):
            layout.setColumnStretch(col, 0)
            layout.setColumnMinimumWidth(col, 0)
        for row in range(layout.rowCount()):
            layout.setRowStretch(row, 0)

    def _clear_grid(self) -> None:
        self._clear_grid_layout(self._header_layout)
        self._clear_grid_layout(self._grid_layout)
        self._cells_map.clear()
        self._grid_buttons.clear()
        self._row_headers.clear()
        self._active_row_idx = None
        self._selected_keys.clear()

    def _sync_header_geometry(self) -> None:
        """Keep the sticky column header aligned with grid columns and scrollbar width."""
        if sip.isdeleted(self) or sip.isdeleted(self._header_scroll) or sip.isdeleted(self._scroll_area):
            return
        vsb = self._scroll_area.verticalScrollBar()
        right_pad = vsb.width() if (vsb is not None and vsb.isVisible()) else 0
        self._header_layout.setContentsMargins(14, 10, 14 + right_pad, 8)
        hdr_h = self._header_host.sizeHint().height()
        if hdr_h > 0:
            self._header_scroll.setFixedHeight(hdr_h)

    def _show_bulk_route_menu(self, label: str, pairs: list[tuple[str, str]], global_pos: QPoint) -> None:
        """Show a context menu to enable, disable, or reset all crosspoints in a row or column."""
        if not pairs:
            return
        menu = QMenu(self)
        enable_act = QAction(f"Enable All ({label})", menu)
        enable_act.triggered.connect(lambda: self._apply_bulk_route(pairs, enabled=True))
        menu.addAction(enable_act)

        disable_act = QAction(f"Disable All ({label})", menu)
        disable_act.triggered.connect(lambda: self._apply_bulk_route(pairs, enabled=False))
        menu.addAction(disable_act)

        reset_act = QAction(f"Reset All ({label})", menu)
        reset_act.triggered.connect(lambda: self._reset_bulk_route(pairs))
        menu.addAction(reset_act)

        menu.exec(global_pos)

    def _apply_bulk_route(self, pairs: list[tuple[str, str]], *, enabled: bool) -> None:
        for source_id, dest_id in pairs:
            self._matrix.set_cell(source_id, dest_id, enabled=enabled)

    def _reset_bulk_route(self, pairs: list[tuple[str, str]]) -> None:
        for source_id, dest_id in pairs:
            self._matrix.reset_cell(source_id, dest_id)

    def _is_monitor_enabled(self) -> bool:
        try:
            return bool(self._bridge.get("background_audio", "monitor_enabled"))
        except (KeyError, TypeError, ValueError):
            return False

    def _sync_panel_focus(self) -> None:
        """Maintain logical Tab order: Monitor Header -> Active Matrix Cell -> Route Inspector."""
        active_btn = self._cells_map.get(self._selected_key) if self._selected_key is not None else None
        chain: list[QWidget] = [
            self._monitor_toggle,
            self._monitor_device_combo,
            self._monitor_vol_slider.slider_widget,
        ]
        if active_btn is not None:
            chain.append(active_btn)
        chain.extend(
            [
                self._inspector_enabled,
                self._inspector_volume.slider_widget,
                self._inspector_ducking,
                self._inspector_reset_btn,
            ]
        )
        sync_tab_order(*chain)

    def _rebuild_grid(self) -> None:
        prev_selected = self._selected_key
        self._selected_key = None
        self._clear_grid()

        buses = self._matrix.list_buses()
        dest_ids = [*buses, MONITOR_DEST_ID] if self._is_monitor_enabled() else [*buses]
        dest_names = [self._resolve_dest_name(d) for d in dest_ids]

        is_single_dest = len(dest_ids) == 1
        fm = self.fontMetrics()
        single_dest_max_w = max(120, fm.horizontalAdvance("100% D") + fm.horizontalAdvance("M" * 6))
        single_dest_min_w = max(78, fm.horizontalAdvance("100% D") + fm.horizontalAdvance("00"))

        all_sources = self._matrix.list_sources()
        grouped: list[tuple[str, list[SourceDescriptor]]] = []
        visible_sources: list[SourceDescriptor] = []
        for kind, heading in _GROUP_ORDER:
            items = [
                s
                for s in all_sources
                if s.kind == kind and (kind == SourceKind.MICROPHONE or s.active)
            ]
            if items:
                grouped.append((heading, items))
                visible_sources.extend(items)

        # Sticky column headers (placed in _header_layout above _scroll_area)
        corner_lbl = QLabel("SOURCE")
        corner_lbl.setObjectName("SectionHeaderLabel")
        corner_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._header_layout.addWidget(corner_lbl, 0, 0)

        col_headers: list[QLabel] = []
        for col_offset, (dest_id, dest_name) in enumerate(zip(dest_ids, dest_names), start=1):
            col_hdr = QLabel(dest_name)
            col_hdr.setObjectName("SectionHeaderLabel")
            col_hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col_hdr.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            if is_single_dest:
                col_hdr.setMinimumWidth(single_dest_min_w)
                col_hdr.setMaximumWidth(single_dest_max_w)
                self._header_layout.setColumnStretch(col_offset, 0)
                self._grid_layout.setColumnStretch(col_offset, 0)
            else:
                self._header_layout.setColumnStretch(col_offset, 1)
                self._grid_layout.setColumnStretch(col_offset, 1)
            col_hdr.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            col_hdr.customContextMenuRequested.connect(
                lambda pos, lbl=col_hdr, d_id=dest_id, d_name=dest_name: self._show_bulk_route_menu(
                    d_name,
                    [(s.source_id, d_id) for s in visible_sources],
                    lbl.mapToGlobal(pos),
                )
            )
            self._header_layout.addWidget(col_hdr, 0, col_offset)
            col_headers.append(col_hdr)

        col0_stretch = 1 if is_single_dest else 2
        self._header_layout.setColumnStretch(0, col0_stretch)
        self._grid_layout.setColumnStretch(0, col0_stretch)

        grid_row = 0
        button_row_idx = 0
        theme_mode = get_current_theme()

        if not grouped:
            empty_lbl = QLabel("No active audio sources registered.")
            empty_lbl.setObjectName("PageSubtitle")
            empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._grid_layout.addWidget(empty_lbl, grid_row, 0, 1, len(dest_ids) + 1)
            self._selected_key = None
            self._sync_inspector()
            self._sync_panel_focus()
            self._apply_panel_styles(theme_mode)
            QTimer.singleShot(0, self._sync_header_geometry)
            return

        row_header_widgets: list[QFrame] = []
        for group_idx, (heading, sources) in enumerate(grouped):
            grp_lbl = QLabel(heading)
            grp_lbl.setObjectName("RoutingGroupHeader")
            grp_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            if group_idx > 0:
                grp_lbl.setContentsMargins(0, 8, 0, 0)
            self._grid_layout.addWidget(grp_lbl, grid_row, 0, 1, len(dest_ids) + 1)
            grid_row += 1

            for src in sources:
                src_box = QFrame()
                src_box.setObjectName("RoutingSourceBox")
                src_box.setProperty("activeRow", False)
                src_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
                src_vbox = QVBoxLayout(src_box)
                src_vbox.setContentsMargins(6, 4, 8, 4)
                src_vbox.setSpacing(1)
                name_lbl = QLabel(src.display_name)
                name_lbl.setObjectName("RoutingSourceName")
                src_vbox.addWidget(name_lbl)
                if src.subtitle:
                    sub_lbl = QLabel(src.subtitle)
                    sub_lbl.setObjectName("RoutingSourceSubtitle")
                    src_vbox.addWidget(sub_lbl)
                src_box.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                src_box.customContextMenuRequested.connect(
                    lambda pos, box=src_box, s_id=src.source_id, s_name=src.display_name: self._show_bulk_route_menu(
                        s_name,
                        [(s_id, d_id) for d_id in dest_ids],
                        box.mapToGlobal(pos),
                    )
                )
                self._grid_layout.addWidget(src_box, grid_row, 0)
                row_header_widgets.append(src_box)
                self._row_headers.append(src_box)

                row_buttons: list[_CrosspointButton] = []
                for col_idx, (dest_id, dest_name) in enumerate(zip(dest_ids, dest_names)):
                    is_microphone = src.kind == SourceKind.MICROPHONE
                    is_self_mic = is_microphone and src.bus_id == dest_id
                    btn = _CrosspointButton(
                        src.source_id,
                        dest_id,
                        button_row_idx,
                        col_idx,
                        source_name=src.display_name,
                        dest_name=dest_name,
                        is_self_mic=is_self_mic,
                        is_microphone=is_microphone,
                        volume_step=self._matrix.volume_step,
                        parent=self._grid_host,
                    )
                    if is_single_dest:
                        btn.setMaximumWidth(single_dest_max_w)
                    btn.update_cell(self._matrix.get_cell(src.source_id, dest_id), theme_mode=theme_mode)
                    btn.selected.connect(self._on_crosspoint_selected)
                    btn.multi_select_requested.connect(self._on_crosspoint_multi_select)
                    btn.toggle_requested.connect(self._on_crosspoint_toggle)
                    btn.volume_delta_requested.connect(self._on_crosspoint_volume_delta)
                    btn.ducking_toggle_requested.connect(self._on_crosspoint_ducking_toggle)
                    btn.reset_requested.connect(self._on_crosspoint_reset)
                    btn.navigate_requested.connect(self._on_crosspoint_navigate)

                    self._grid_layout.addWidget(btn, grid_row, col_idx + 1)
                    self._cells_map[(src.source_id, dest_id)] = btn
                    row_buttons.append(btn)

                self._grid_buttons.append(row_buttons)
                button_row_idx += 1
                grid_row += 1

        col0_min_w = max(corner_lbl.sizeHint().width(), *(w.sizeHint().width() for w in row_header_widgets))
        self._header_layout.setColumnMinimumWidth(0, col0_min_w)
        self._grid_layout.setColumnMinimumWidth(0, col0_min_w)

        for col_offset, col_hdr in enumerate(col_headers, start=1):
            btn_col_min = max((row[col_offset - 1].sizeHint().width() for row in self._grid_buttons), default=0)
            col_min_w = max(col_hdr.sizeHint().width(), btn_col_min, single_dest_min_w if is_single_dest else 0)
            self._header_layout.setColumnMinimumWidth(col_offset, col_min_w)
            self._grid_layout.setColumnMinimumWidth(col_offset, col_min_w)

        if prev_selected is not None and prev_selected in self._cells_map:
            self._select_crosspoint(prev_selected[0], prev_selected[1])
        elif self._grid_buttons and self._grid_buttons[0]:
            first = self._grid_buttons[0][0]
            self._select_crosspoint(first.source_id, first.dest_id)
        else:
            self._selected_key = None
            self._sync_inspector()
            self._sync_panel_focus()

        self._apply_panel_styles(theme_mode)
        QTimer.singleShot(0, self._sync_header_geometry)

    # ------------------------------------------------------------------
    # Crosspoint Interaction Handlers
    # ------------------------------------------------------------------

    def _update_row_highlight(self, row_idx: int | None) -> None:
        if self._active_row_idx == row_idx:
            return
        if self._active_row_idx is not None and 0 <= self._active_row_idx < len(self._row_headers):
            prev_box = self._row_headers[self._active_row_idx]
            prev_box.setProperty("activeRow", False)
            if (st := prev_box.style()) is not None:
                st.unpolish(prev_box)
                st.polish(prev_box)
        self._active_row_idx = row_idx
        if row_idx is not None and 0 <= row_idx < len(self._row_headers):
            cur_box = self._row_headers[row_idx]
            cur_box.setProperty("activeRow", True)
            if (st := cur_box.style()) is not None:
                st.unpolish(cur_box)
                st.polish(cur_box)

    def _select_crosspoint(
        self,
        source_id: str,
        dest_id: str,
        *,
        multi_select: bool = False,
    ) -> None:
        key = (source_id, dest_id)
        if key not in self._cells_map:
            return
        if not multi_select and self._selected_keys == [key] and self._selected_key == key:
            self._sync_inspector()
            return
        theme_mode = get_current_theme()
        prev_selected_set = set(self._selected_keys)

        if multi_select:
            if key in self._selected_keys and len(self._selected_keys) > 1:
                self._selected_keys.remove(key)
            elif key not in self._selected_keys:
                self._selected_keys.append(key)
            self._selected_key = self._selected_keys[-1]
        else:
            self._selected_keys = [key]
            self._selected_key = key

        new_selected_set = set(self._selected_keys)
        for changed_key in prev_selected_set ^ new_selected_set:
            btn = self._cells_map.get(changed_key)
            if btn is not None:
                btn.setFocusPolicy(
                    Qt.FocusPolicy.StrongFocus if changed_key == self._selected_key else Qt.FocusPolicy.ClickFocus
                )
                btn.set_selected_visual(changed_key in new_selected_set, theme_mode=theme_mode)

        if self._selected_key in self._cells_map:
            primary_btn = self._cells_map[self._selected_key]
            primary_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self._update_row_highlight(primary_btn._row_idx)
        else:
            self._update_row_highlight(None)

        self._sync_inspector()
        self._sync_panel_focus()

    def _on_crosspoint_selected(self, source_id: str, dest_id: str) -> None:
        self._select_crosspoint(source_id, dest_id)

    def _on_crosspoint_multi_select(self, source_id: str, dest_id: str) -> None:
        self._select_crosspoint(source_id, dest_id, multi_select=True)

    def _on_crosspoint_toggle(self, source_id: str, dest_id: str) -> None:
        current = self._matrix.get_cell(source_id, dest_id)
        updated = self._matrix.set_cell(source_id, dest_id, enabled=not current.enabled)
        btn = self._cells_map.get((source_id, dest_id))
        if btn is not None:
            btn.update_cell(updated)
            announce(btn.accessibleName())

    def _on_crosspoint_volume_delta(self, source_id: str, dest_id: str, delta: float) -> None:
        current = self._matrix.get_cell(source_id, dest_id)
        updated = self._matrix.set_cell(source_id, dest_id, volume=current.volume + delta)
        btn = self._cells_map.get((source_id, dest_id))
        if btn is not None:
            btn.update_cell(updated)
            announce(f"{int(round(updated.volume * 100.0))}%")

    def _on_crosspoint_ducking_toggle(self, source_id: str, dest_id: str) -> None:
        current = self._matrix.get_cell(source_id, dest_id)
        updated = self._matrix.set_cell(source_id, dest_id, ducking=not current.ducking)
        btn = self._cells_map.get((source_id, dest_id))
        if btn is not None:
            btn.update_cell(updated)
            announce("Ducking on" if updated.ducking else "Ducking off")

    def _on_crosspoint_reset(self, source_id: str, dest_id: str) -> None:
        updated = self._matrix.reset_cell(source_id, dest_id)
        btn = self._cells_map.get((source_id, dest_id))
        if btn is not None:
            btn.update_cell(updated)
            announce(f"Reset, {btn.accessibleName()}")

    def _on_crosspoint_navigate(self, row_idx: int, col_idx: int, d_row: int, d_col: int) -> None:
        if not self._grid_buttons:
            return
        num_rows = len(self._grid_buttons)
        next_row = max(0, min(num_rows - 1, row_idx + d_row))
        row_btns = self._grid_buttons[next_row]
        if not row_btns:
            return
        next_col = max(0, min(len(row_btns) - 1, col_idx + d_col))
        target = row_btns[next_col]
        self._select_crosspoint(target.source_id, target.dest_id)
        self._scroll_area.ensureWidgetVisible(target)
        target.setFocus(Qt.FocusReason.TabFocusReason)

    # ------------------------------------------------------------------
    # Bottom Route Inspector
    # ------------------------------------------------------------------

    def _set_inspector_controls_enabled(self, enabled: bool) -> None:
        self._inspector_enabled.setEnabled(enabled)
        self._inspector_volume.setEnabled(enabled)
        self._inspector_ducking.setEnabled(enabled)
        self._inspector_reset_btn.setEnabled(enabled)

    def _sync_inspector(self) -> None:
        self._syncing_inspector = True
        try:
            active_keys = [k for k in self._selected_keys if k in self._cells_map]
            if not active_keys:
                self._inspector_title.setText("Select a crosspoint to inspect")
                self._set_inspector_controls_enabled(False)
                return

            primary_key = self._selected_key if self._selected_key in self._cells_map else active_keys[0]
            assert primary_key is not None
            source_id, dest_id = primary_key
            cell = self._matrix.get_cell(source_id, dest_id)

            if len(active_keys) > 1:
                self._inspector_title.setText(f"{len(active_keys)} Routes Selected")
                supports_duck = any(self._cells_map[k].supports_ducking for k in active_keys)
            else:
                src = self._matrix.get_source(source_id)
                src_name = src.display_name if src is not None else source_id
                dest_name = self._resolve_dest_name(dest_id)
                self._inspector_title.setText(f"{src_name} \u2192 {dest_name}")
                supports_duck = self._cells_map[primary_key].supports_ducking

            self._inspector_enabled.setEnabled(True)
            self._inspector_enabled.set_checked_no_signal(cell.enabled)

            self._inspector_volume.setEnabled(True)
            self._inspector_volume.set_value(cell.volume)

            self._inspector_ducking.setEnabled(supports_duck)
            self._inspector_ducking.set_checked_no_signal(cell.ducking if supports_duck else False)

            self._inspector_reset_btn.setEnabled(True)
        finally:
            self._syncing_inspector = False

    def _on_inspector_enabled_toggled(self, enabled: bool) -> None:
        if self._syncing_inspector or not self._selected_keys:
            return
        for source_id, dest_id in self._selected_keys:
            self._matrix.set_cell(source_id, dest_id, enabled=enabled)

    def _on_inspector_volume_changed(self, volume: float) -> None:
        if self._syncing_inspector or not self._selected_keys:
            return
        for source_id, dest_id in self._selected_keys:
            self._matrix.set_cell(source_id, dest_id, volume=volume)

    def _on_inspector_ducking_toggled(self, ducking: bool) -> None:
        if self._syncing_inspector or not self._selected_keys:
            return
        for source_id, dest_id in self._selected_keys:
            self._matrix.set_cell(source_id, dest_id, ducking=ducking)

    def _on_inspector_reset_clicked(self) -> None:
        if not self._selected_keys:
            return
        for source_id, dest_id in self._selected_keys:
            self._matrix.reset_cell(source_id, dest_id)

    # ------------------------------------------------------------------
    # Lifecycle & Theming (Themable Protocol)
    # ------------------------------------------------------------------

    def cleanup(self) -> None:
        """Release routing matrix and watch bridge subscriptions cleanly."""
        if self._subscribed:
            self._subscribed = False
            self._matrix.unsubscribe(self._on_matrix_event_threadsafe)
        if self._watch_bridge is not None:
            with contextlib.suppress(TypeError, RuntimeError):
                self._watch_bridge.devices_changed.disconnect(self._on_devices_changed)

    def resizeEvent(self, a0: QResizeEvent | None) -> None:  # noqa: N802
        super().resizeEvent(a0)
        self._sync_header_geometry()

    def closeEvent(self, a0: QCloseEvent | None) -> None:  # noqa: N802
        self.cleanup()
        super().closeEvent(a0)

    def _apply_panel_styles(self, theme_mode: str | None = None) -> None:
        bg_dark = get_theme_color("bg_dark", theme_mode=theme_mode) or "#161b22"
        bg_card = get_theme_color("bg_card", theme_mode=theme_mode) or "#1c2333"
        border = get_theme_color("border", theme_mode=theme_mode) or "#30363d"
        text_primary = get_theme_color("text_primary", theme_mode=theme_mode) or "#e6edf3"
        text_secondary = get_theme_color("text_secondary", theme_mode=theme_mode) or "#8b949e"
        accent = get_theme_color("accent", theme_mode=theme_mode) or "#e94560"

        self._monitor_card.setStyleSheet(
            f"""
            QFrame#RoutingMonitorHeader {{
                background-color: {bg_card};
                border: 1px solid {border};
                border-radius: 8px;
            }}
            """
        )
        self._grid_pane.setStyleSheet(
            f"""
            QFrame#RoutingPatchbayPane {{
                background-color: {bg_dark};
                border: 1px solid {border};
                border-radius: 8px;
            }}
            QFrame#RoutingHeaderBar {{
                background-color: {bg_card};
                border-bottom: 1px solid {border};
                border-top-left-radius: 7px;
                border-top-right-radius: 7px;
            }}
            QLabel#RoutingGroupHeader {{
                color: {accent};
                font-size: 11px;
                font-weight: 700;
                padding-top: 6px;
                padding-bottom: 2px;
            }}
            QLabel#RoutingSourceName {{
                color: {text_primary};
                font-size: 12px;
                font-weight: 600;
            }}
            QLabel#RoutingSourceSubtitle {{
                color: {text_secondary};
                font-size: 11px;
            }}
            QFrame#RoutingSourceBox {{
                border-left: 2px solid transparent;
                border-radius: 4px;
            }}
            QFrame#RoutingSourceBox[activeRow="true"] {{
                background-color: {bg_card};
                border-left: 2px solid {accent};
            }}
            """
        )
        self._inspector_bar.setStyleSheet(
            f"""
            QFrame#RouteInspectorBar {{
                background-color: {bg_card};
                border: 1px solid {border};
                border-radius: 8px;
            }}
            QLabel#RouteInspectorTitle {{
                color: {text_primary};
                font-size: 13px;
                font-weight: 600;
            }}
            """
        )

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Apply theme tokens across header, patchbay crosspoints, and inspector bar."""
        self._apply_panel_styles(theme_mode)
        for btn in self._cells_map.values():
            btn.apply_theme(theme_mode)
