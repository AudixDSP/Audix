"""Studio-grade Crosspoint Patchbay + Route Inspector UI for the Audix Routing Matrix."""

from __future__ import annotations

import contextlib
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QCloseEvent, QContextMenuEvent, QFocusEvent, QKeyEvent, QWheelEvent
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


class _CrosspointButton(QPushButton):
    """Compact matrix crosspoint button with 2D arrow navigation, wheel volume, and NVDA state.

    Implements ``KeyboardNavigable`` methods so ``StandardButtonNavigationFilter`` delegates
    arrow-key navigation directly to the patchbay grid.
    """

    selected = pyqtSignal(str, str)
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
        self._is_self_mic = is_self_mic
        self._volume_step = volume_step
        self._cell = RouteCell(enabled=False, volume=1.0, ducking=False)
        self._is_selected = False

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
        return not self._is_self_mic and self._dest_id != MONITOR_DEST_ID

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
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            mult = 5.0 if (a0.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1.0
            self.volume_delta_requested.emit(self._source_id, self._dest_id, self._volume_step * mult)
            a0.accept()
            return
        if key == Qt.Key.Key_Minus:
            mult = 5.0 if (a0.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1.0
            self.volume_delta_requested.emit(self._source_id, self._dest_id, -self._volume_step * mult)
            a0.accept()
            return
        if key == Qt.Key.Key_D and self.supports_ducking:
            self.ducking_toggle_requested.emit(self._source_id, self._dest_id)
            a0.accept()
            return
        super().keyPressEvent(a0)

    def wheelEvent(self, a0: QWheelEvent | None) -> None:  # noqa: N802
        if a0 is None:
            return
        delta = a0.angleDelta().y()
        if delta != 0:
            step_mult = 5.0 if (a0.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1.0
            direction = 1.0 if delta > 0 else -1.0
            self.selected.emit(self._source_id, self._dest_id)
            self.volume_delta_requested.emit(self._source_id, self._dest_id, direction * self._volume_step * step_mult)
            a0.accept()
            return
        super().wheelEvent(a0)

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
        device_manager: Any | None = None,
        watch_bridge: Any | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._matrix = routing_matrix
        self._device_manager = device_manager
        self._watch_bridge = watch_bridge or bridge.watch_bridge

        self._cells_map: dict[tuple[str, str], _CrosspointButton] = {}
        self._grid_buttons: list[list[_CrosspointButton]] = []
        self._selected_key: tuple[str, str] | None = None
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

        # 2. Patchbay Grid inside Scroll Area
        self._grid_pane = QFrame()
        self._grid_pane.setObjectName("RoutingPatchbayPane")
        pane_layout = QVBoxLayout(self._grid_pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)
        pane_layout.setSpacing(0)

        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if (vp := self._scroll_area.viewport()) is not None:
            vp.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._grid_host = QWidget()
        self._grid_host.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._grid_layout = QGridLayout(self._grid_host)
        self._grid_layout.setContentsMargins(14, 12, 14, 12)
        self._grid_layout.setHorizontalSpacing(8)
        self._grid_layout.setVerticalSpacing(6)
        self._grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._scroll_area.setWidget(self._grid_host)

        pane_layout.addWidget(self._scroll_area)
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
            if path in ("", "background_audio.monitor_enabled"):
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
            if self._watch_bridge is not None and self._watch_bridge.devices:
                devices = self._watch_bridge.output_devices
            elif self._device_manager is not None and hasattr(self._device_manager, "list_output_devices"):
                devices = self._device_manager.list_output_devices()
            else:
                devices = []
            for dev in devices:
                idx = getattr(dev, "index", None)
                name = getattr(dev, "name", str(dev))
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

    def _clear_grid(self) -> None:
        while self._grid_layout.count():
            item = self._grid_layout.itemAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                safe_remove_widget(self._grid_layout, widget)
            else:
                self._grid_layout.takeAt(0)
        for col in range(self._grid_layout.columnCount()):
            self._grid_layout.setColumnStretch(col, 0)
        for row in range(self._grid_layout.rowCount()):
            self._grid_layout.setRowStretch(row, 0)
        self._cells_map.clear()
        self._grid_buttons.clear()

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

        # Column headers (Row 0)
        corner_lbl = QLabel("SOURCE")
        corner_lbl.setObjectName("SectionHeaderLabel")
        corner_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._grid_layout.addWidget(corner_lbl, 0, 0)

        for col_offset, dest_name in enumerate(dest_names, start=1):
            col_hdr = QLabel(dest_name)
            col_hdr.setObjectName("SectionHeaderLabel")
            col_hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col_hdr.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            if is_single_dest:
                col_hdr.setMinimumWidth(single_dest_min_w)
                col_hdr.setMaximumWidth(single_dest_max_w)
                self._grid_layout.setColumnStretch(col_offset, 0)
            else:
                self._grid_layout.setColumnStretch(col_offset, 1)
            self._grid_layout.addWidget(col_hdr, 0, col_offset)

        self._grid_layout.setColumnStretch(0, 1 if is_single_dest else 2)

        all_sources = self._matrix.list_sources()
        grouped: list[tuple[str, list[SourceDescriptor]]] = []
        for kind, heading in _GROUP_ORDER:
            items = [
                s
                for s in all_sources
                if s.kind == kind and (kind == SourceKind.MICROPHONE or s.active)
            ]
            if items:
                grouped.append((heading, items))

        grid_row = 1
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
            return

        for group_idx, (heading, sources) in enumerate(grouped):
            grp_lbl = QLabel(heading)
            grp_lbl.setObjectName("RoutingGroupHeader")
            grp_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            if group_idx > 0:
                grp_lbl.setContentsMargins(0, 8, 0, 0)
            self._grid_layout.addWidget(grp_lbl, grid_row, 0, 1, len(dest_ids) + 1)
            grid_row += 1

            for src in sources:
                src_box = QWidget()
                src_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
                src_vbox = QVBoxLayout(src_box)
                src_vbox.setContentsMargins(2, 2, 8, 2)
                src_vbox.setSpacing(1)
                name_lbl = QLabel(src.display_name)
                name_lbl.setObjectName("RoutingSourceName")
                src_vbox.addWidget(name_lbl)
                if src.subtitle:
                    sub_lbl = QLabel(src.subtitle)
                    sub_lbl.setObjectName("RoutingSourceSubtitle")
                    src_vbox.addWidget(sub_lbl)
                self._grid_layout.addWidget(src_box, grid_row, 0)

                row_buttons: list[_CrosspointButton] = []
                for col_idx, (dest_id, dest_name) in enumerate(zip(dest_ids, dest_names)):
                    is_self_mic = src.kind == SourceKind.MICROPHONE and src.bus_id == dest_id
                    btn = _CrosspointButton(
                        src.source_id,
                        dest_id,
                        button_row_idx,
                        col_idx,
                        source_name=src.display_name,
                        dest_name=dest_name,
                        is_self_mic=is_self_mic,
                        volume_step=self._matrix.volume_step,
                        parent=self._grid_host,
                    )
                    if is_single_dest:
                        btn.setMaximumWidth(single_dest_max_w)
                    btn.update_cell(self._matrix.get_cell(src.source_id, dest_id), theme_mode=theme_mode)
                    btn.selected.connect(self._on_crosspoint_selected)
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

    # ------------------------------------------------------------------
    # Crosspoint Interaction Handlers
    # ------------------------------------------------------------------

    def _select_crosspoint(self, source_id: str, dest_id: str) -> None:
        key = (source_id, dest_id)
        if self._selected_key == key:
            self._sync_inspector()
            return
        theme_mode = get_current_theme()
        if self._selected_key is not None:
            prev_btn = self._cells_map.get(self._selected_key)
            if prev_btn is not None:
                prev_btn.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
                prev_btn.set_selected_visual(False, theme_mode=theme_mode)
        self._selected_key = key
        btn = self._cells_map.get(key)
        if btn is not None:
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.set_selected_visual(True, theme_mode=theme_mode)
        self._sync_inspector()
        self._sync_panel_focus()

    def _on_crosspoint_selected(self, source_id: str, dest_id: str) -> None:
        self._select_crosspoint(source_id, dest_id)

    def _on_crosspoint_toggle(self, source_id: str, dest_id: str) -> None:
        current = self._matrix.get_cell(source_id, dest_id)
        updated = self._matrix.set_cell(source_id, dest_id, enabled=not current.enabled)
        btn = self._cells_map.get((source_id, dest_id))
        if btn is not None:
            btn.update_cell(updated)
            announce(btn.accessibleName(), btn)

    def _on_crosspoint_volume_delta(self, source_id: str, dest_id: str, delta: float) -> None:
        current = self._matrix.get_cell(source_id, dest_id)
        updated = self._matrix.set_cell(source_id, dest_id, volume=current.volume + delta)
        btn = self._cells_map.get((source_id, dest_id))
        if btn is not None:
            btn.update_cell(updated)
            announce(f"{int(round(updated.volume * 100.0))}%", btn)

    def _on_crosspoint_ducking_toggle(self, source_id: str, dest_id: str) -> None:
        current = self._matrix.get_cell(source_id, dest_id)
        updated = self._matrix.set_cell(source_id, dest_id, ducking=not current.ducking)
        btn = self._cells_map.get((source_id, dest_id))
        if btn is not None:
            btn.update_cell(updated)
            announce("Ducking on" if updated.ducking else "Ducking off", btn)

    def _on_crosspoint_reset(self, source_id: str, dest_id: str) -> None:
        updated = self._matrix.reset_cell(source_id, dest_id)
        btn = self._cells_map.get((source_id, dest_id))
        if btn is not None:
            btn.update_cell(updated)
            announce(f"Reset, {btn.accessibleName()}", btn)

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
            if self._selected_key is None or self._selected_key not in self._cells_map:
                self._inspector_title.setText("Select a crosspoint to inspect")
                self._set_inspector_controls_enabled(False)
                return

            source_id, dest_id = self._selected_key
            src = self._matrix.get_source(source_id)
            src_name = src.display_name if src is not None else source_id
            dest_name = self._resolve_dest_name(dest_id)
            cell = self._matrix.get_cell(source_id, dest_id)
            btn = self._cells_map[self._selected_key]

            self._inspector_title.setText(f"{src_name} \u2192 {dest_name}")
            self._inspector_enabled.setEnabled(True)
            self._inspector_enabled.set_checked_no_signal(cell.enabled)

            self._inspector_volume.setEnabled(True)
            self._inspector_volume.set_value(cell.volume)

            supports_duck = btn.supports_ducking
            self._inspector_ducking.setEnabled(supports_duck)
            self._inspector_ducking.set_checked_no_signal(cell.ducking if supports_duck else False)

            self._inspector_reset_btn.setEnabled(True)
        finally:
            self._syncing_inspector = False

    def _on_inspector_enabled_toggled(self, enabled: bool) -> None:
        if self._syncing_inspector or self._selected_key is None:
            return
        source_id, dest_id = self._selected_key
        self._matrix.set_cell(source_id, dest_id, enabled=enabled)

    def _on_inspector_volume_changed(self, volume: float) -> None:
        if self._syncing_inspector or self._selected_key is None:
            return
        source_id, dest_id = self._selected_key
        self._matrix.set_cell(source_id, dest_id, volume=volume)

    def _on_inspector_ducking_toggled(self, ducking: bool) -> None:
        if self._syncing_inspector or self._selected_key is None:
            return
        source_id, dest_id = self._selected_key
        self._matrix.set_cell(source_id, dest_id, ducking=ducking)

    def _on_inspector_reset_clicked(self) -> None:
        if self._selected_key is None:
            return
        source_id, dest_id = self._selected_key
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
