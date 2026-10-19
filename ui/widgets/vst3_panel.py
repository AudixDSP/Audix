"""VST3 Plugin Host tab: minimal, accessible, real-time effects rack view."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QObject, QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QCursor, QDesktopServices
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.vst3_manager import VST3Item, VST3Manager
from ui.accessibility import DynamicFocusChainMixin, DynamicFocusManager, FocusContainerMixin, announce
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_dialog import BaseModalDialog
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class VST3Bridge(QObject):
    """Thread-safe bridge that marshals manager callbacks to the Qt main thread."""

    rack_changed = pyqtSignal()
    load_completed = pyqtSignal(bool, str)
    execute_on_main = pyqtSignal(object)

    def __init__(self, manager: VST3Manager | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._manager = manager
        self.execute_on_main.connect(self._run_on_main)
        if manager is not None:
            self.bind_manager(manager)

    def bind_manager(self, manager: VST3Manager) -> None:
        if self._manager is not None and self._manager is not manager:
            self._manager.unsubscribe_changes(self._on_rack_changed)
        self._manager = manager
        manager.subscribe_changes(self._on_rack_changed)
        manager.set_main_thread_runner(lambda fn: self.execute_on_main.emit(fn))

    def _on_rack_changed(self) -> None:
        self.rack_changed.emit()

    def _run_on_main(self, fn: Any) -> None:
        try:
            fn()
        except Exception:
            pass


class PluginParametersDialog(BaseModalDialog):
    """Modal dialog for plugin parameters."""

    def __init__(
        self,
        item: VST3Item,
        manager: VST3Manager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            title=f"{item.name} Settings",
            icon_name="fa5s.sliders-h",
            parent=parent,
            min_size=QSize(480, 360),
            default_size=QSize(520, 420),
        )
        self.item = item
        self._manager = manager

        # ── Parameters List ───────────────────────────────────────────
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        scroll_content = QWidget()
        self._content_lay = QVBoxLayout(scroll_content)
        self._content_lay.setContentsMargins(0, 4, 0, 4)
        self._content_lay.setSpacing(8)

        self._param_widgets: dict[str, Any] = {}
        parameters = getattr(item.plugin, "parameters", {}) if item.plugin else {}

        if not parameters:
            empty_lbl = QLabel("No adjustable parameters.", self)
            empty_lbl.setObjectName("CardStatusLabel")
            empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._content_lay.addWidget(empty_lbl)
        else:
            for p_key, param in parameters.items():
                self._add_parameter_card(scroll_content, p_key, param)

        self._content_lay.addStretch(1)
        scroll.setWidget(scroll_content)
        self.body_layout.addWidget(scroll, stretch=1)

        # ── Action Button: Open Plugin Interface ──────────────────────
        if item.has_editor:
            self._gui_btn = QPushButton(" Open Plugin Interface", self)
            self._gui_btn.setObjectName("SettingsButton")
            self._gui_btn.setIcon(get_icon("fa5s.window-restore"))
            self._gui_btn.setIconSize(QSize(13, 13))
            self._gui_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            self._gui_btn.clicked.connect(self._on_open_native_clicked)
            self.add_action_button(self._gui_btn)

    def _add_parameter_card(self, parent_widget: QWidget, p_key: str, param: Any) -> None:
        p_name = getattr(param, "name", p_key) or p_key
        python_name = getattr(param, "python_name", p_key)
        p_type = getattr(param, "type", float)
        current_val = getattr(self.item.plugin, python_name, None)

        card = QFrame(parent_widget)
        card.setObjectName("FilterCard")
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(14, 10, 14, 10)
        card_lay.setSpacing(6)

        if p_type is bool:
            row = QHBoxLayout()
            lbl = QLabel(p_name)
            lbl.setObjectName("CardFieldLabel")
            row.addWidget(lbl)
            row.addStretch(1)

            sw = ToggleSwitch(checked=bool(current_val), parent=card)
            sw.setAccessibleName(p_name)
            sw.toggled_signal.connect(lambda chk, pn=python_name: self._on_bool_changed(pn, chk))
            row.addWidget(sw)
            card_lay.addLayout(row)
            self._param_widgets[python_name] = sw
        else:
            min_v = float(getattr(param, "min_value", 0.0))
            max_v = float(getattr(param, "max_value", 1.0))
            step_v = float(getattr(param, "step_size", 0.01) or 0.01)
            units = getattr(param, "units", "") or ""

            if step_v >= 1.0:
                decimals = 0
            elif step_v >= 0.1:
                decimals = 1
            else:
                decimals = 2

            init_v = float(current_val if current_val is not None else min_v)
            slider = ParamSlider(
                label=p_name,
                min_val=min_v,
                max_val=max_v,
                default=init_v,
                step=step_v,
                suffix=f" {units}" if units else "",
                decimals=decimals,
                parent=card,
            )
            slider.value_changed.connect(lambda v, pn=python_name: self._on_float_changed(pn, v))
            card_lay.addWidget(slider)
            self._param_widgets[python_name] = slider

        self._content_lay.addWidget(card)

    def _on_bool_changed(self, param_name: str, value: bool) -> None:
        if self.item.plugin and hasattr(self.item.plugin, param_name):
            try:
                setattr(self.item.plugin, param_name, bool(value))
                self._manager._save_rack_config()
            except Exception:
                pass

    def _on_float_changed(self, param_name: str, value: float) -> None:
        if self.item.plugin and hasattr(self.item.plugin, param_name):
            try:
                setattr(self.item.plugin, param_name, float(value))
                self._manager._save_rack_config()
            except Exception:
                pass

    def _on_open_native_clicked(self) -> None:
        self.accept()
        self._manager.open_plugin_editor(self.item.item_id)


class VST3RackCard(QFrame, FocusContainerMixin):
    """Individual plugin card in the VST3 effects rack."""

    def __init__(
        self,
        item: VST3Item,
        index: int,
        total_count: int,
        manager: VST3Manager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.item = item
        self._manager = manager
        self._index = index

        self.setObjectName("VST3Card")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(14, 12, 14, 12)
        root_lay.setSpacing(10)

        # ── Top Row: Index Badge, Bypass Toggle, Name/Vendor, and Actions ──
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        # Order Index Badge
        idx_badge = QLabel(f"#{index + 1}")
        idx_badge.setObjectName("VST3IndexBadge")
        top_row.addWidget(idx_badge)

        # Enable / Bypass Switch
        self._bypass_switch = ToggleSwitch(checked=item.enabled)
        self._bypass_switch.setAccessibleName(item.name)
        self._bypass_switch.toggled_signal.connect(self._on_toggle_enabled)
        top_row.addWidget(self._bypass_switch)

        # Title and Vendor/Category metadata
        meta_box = QVBoxLayout()
        meta_box.setSpacing(2)

        self._title_label = QLabel(item.name)
        self._title_label.setObjectName("VST3PluginTitle")
        meta_box.addWidget(self._title_label)

        sub_text = f"{item.vendor} • {item.category}"
        if item.latency_samples > 0:
            sub_text += f" • {item.latency_samples} smp latency"
        self._sub_label = QLabel(sub_text)
        self._sub_label.setObjectName("VST3PluginSubtitle")
        meta_box.addWidget(self._sub_label)

        top_row.addLayout(meta_box)
        top_row.addStretch(1)

        # Move Up Button
        self._up_btn = QPushButton()
        self._up_btn.setIcon(get_icon("fa5s.arrow-up", color=get_theme_color("text_secondary")))
        self._up_btn.setIconSize(QSize(12, 12))
        self._up_btn.setFixedSize(28, 28)
        self._up_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._up_btn.setAccessibleName("Move up")
        self._up_btn.setEnabled(index > 0)
        self._up_btn.clicked.connect(lambda: self._manager.reorder_plugin(index, index - 1))
        top_row.addWidget(self._up_btn)

        # Move Down Button
        self._down_btn = QPushButton()
        self._down_btn.setIcon(get_icon("fa5s.arrow-down", color=get_theme_color("text_secondary")))
        self._down_btn.setIconSize(QSize(12, 12))
        self._down_btn.setFixedSize(28, 28)
        self._down_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._down_btn.setAccessibleName("Move down")
        self._down_btn.setEnabled(index < total_count - 1)
        self._down_btn.clicked.connect(lambda: self._manager.reorder_plugin(index, index + 1))
        top_row.addWidget(self._down_btn)

        # Settings Modal Button (Icon-only)
        self._settings_btn = QPushButton()
        self._settings_btn.setObjectName("SettingsButton")
        self._settings_btn.setIcon(get_icon("fa5s.cog", color=get_theme_color("text_secondary")))
        self._settings_btn.setIconSize(QSize(13, 13))
        self._settings_btn.setFixedSize(28, 28)
        self._settings_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._settings_btn.setAccessibleName("Settings")
        self._settings_btn.clicked.connect(self._on_settings_clicked)
        top_row.addWidget(self._settings_btn)

        # Remove Button
        self._remove_btn = QPushButton()
        self._remove_btn.setIcon(qta.icon("fa5s.trash-alt", color="#e94560"))
        self._remove_btn.setIconSize(QSize(13, 13))
        self._remove_btn.setFixedSize(30, 30)
        self._remove_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._remove_btn.setAccessibleName("Remove")
        self._remove_btn.clicked.connect(self._on_remove_clicked)
        top_row.addWidget(self._remove_btn)

        root_lay.addLayout(top_row)

        # ── Bottom Row: Per-Plugin Dry/Wet Blend Slider ───────────────
        self._dry_wet_slider = ParamSlider(
            label="Blend",
            min_val=0.0,
            max_val=1.0,
            default=item.dry_wet,
            step=0.01,
            suffix="%",
            decimals=2,
            parent=self,
            display_as_percent=True,
        )
        self._dry_wet_slider.value_changed.connect(self._on_dry_wet_changed)
        root_lay.addWidget(self._dry_wet_slider)

        for btn in (self._up_btn, self._down_btn, self._settings_btn, self._remove_btn):
            self.exclude_from_arrow_nav(btn)
        self.sync_tab_order()

        self._update_visual_state()

    def get_all_tab_widgets(self) -> list[QWidget]:
        """Return all focusable widgets of this VST3 plugin card in visual order."""
        return [
            self._bypass_switch,
            self._up_btn,
            self._down_btn,
            self._settings_btn,
            self._remove_btn,
            self._dry_wet_slider.slider_widget,
        ]

    def _update_visual_state(self) -> None:
        active = self.item.enabled
        self.setProperty("active", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def _on_toggle_enabled(self, checked: bool) -> None:
        self._manager.set_plugin_enabled(self.item.item_id, checked)
        self._update_visual_state()

    def _on_dry_wet_changed(self, value: float) -> None:
        self._manager.set_plugin_dry_wet(self.item.item_id, value)

    def _on_remove_clicked(self) -> None:
        name = self.item.name
        self._manager.remove_plugin(self.item.item_id)
        announce(f"Removed {name}")

    def _on_settings_clicked(self) -> None:
        dialog = PluginParametersDialog(self.item, self._manager, self.window())
        dialog.exec()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh icons for current theme."""
        self._up_btn.setIcon(get_icon("fa5s.arrow-up", color=get_theme_color("text_secondary", theme_mode=theme_mode), theme_mode=theme_mode))
        self._down_btn.setIcon(get_icon("fa5s.arrow-down", color=get_theme_color("text_secondary", theme_mode=theme_mode), theme_mode=theme_mode))
        if hasattr(self, "_settings_btn"):
            self._settings_btn.setIcon(get_icon("fa5s.cog", color=get_theme_color("text_secondary", theme_mode=theme_mode), theme_mode=theme_mode))


class VST3Panel(QWidget, DynamicFocusChainMixin):
    """Full VST3 effects rack tab: loading .vst3 files, rack management, master Dry/Wet."""

    def __init__(
        self,
        bridge: ConfigBridge,
        manager: VST3Manager,
        qt_bridge: VST3Bridge | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._manager = manager
        self._qt_bridge = qt_bridge if qt_bridge is not None else VST3Bridge(manager, self)
        if qt_bridge is not None:
            qt_bridge.bind_manager(manager)
        self._qt_bridge.rack_changed.connect(self._rebuild_rack)

        self.setObjectName("VST3Panel")

        main_lay = QVBoxLayout(self)
        main_lay.setContentsMargins(20, 16, 20, 16)
        main_lay.setSpacing(14)

        # ── Header Card: Title, Master Controls & Toolbar ─────────────
        header_card = QFrame()
        header_card.setObjectName("FilterCard")
        header_card.setFrameShape(QFrame.Shape.StyledPanel)
        head_lay = QVBoxLayout(header_card)
        head_lay.setContentsMargins(16, 14, 16, 14)
        head_lay.setSpacing(12)

        # Title Row
        title_row = QHBoxLayout()
        title_row.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setPixmap(qta.icon("fa5s.plug", color="#e94560").pixmap(20, 20))
        title_row.addWidget(icon_lbl)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        h_title = QLabel("VST3 Plugin Rack")
        h_title.setObjectName("PageTitle")
        title_box.addWidget(h_title)
        title_row.addLayout(title_box)

        title_row.addStretch(1)

        # Master Enable Toggle
        self._master_toggle = ToggleSwitch(checked=self._manager.master_enabled)
        self._master_toggle.setAccessibleName("VST3 Rack")
        self._master_toggle.toggled_signal.connect(self._on_master_toggled)
        title_row.addWidget(self._master_toggle)

        head_lay.addLayout(title_row)

        # Master Dry/Wet Slider
        self._master_dry_wet = ParamSlider(
            label="Master Blend",
            min_val=0.0,
            max_val=1.0,
            default=self._manager.master_dry_wet,
            step=0.01,
            suffix="%",
            decimals=2,
            parent=self,
            display_as_percent=True,
        )
        self._master_dry_wet.value_changed.connect(self._on_master_dry_wet_changed)
        head_lay.addWidget(self._master_dry_wet)

        # Action Toolbar Row
        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        # Add Plugin Button
        self._add_btn = QPushButton("  Add VST3 Plugin")
        self._add_btn.setObjectName("SettingsPrimaryButton")
        self._add_btn.setIcon(qta.icon("fa5s.folder-open", color="#ffffff"))
        self._add_btn.setIconSize(QSize(13, 13))
        self._add_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._add_btn.setAccessibleName("Add Plugin")
        self._add_btn.clicked.connect(self._on_add_plugin_clicked)
        action_row.addWidget(self._add_btn)

        # Scan System Button
        self._scan_btn = QPushButton("  Scan System")
        self._scan_btn.setObjectName("SettingsButton")
        self._scan_btn.setIcon(get_icon("fa5s.search"))
        self._scan_btn.setIconSize(QSize(13, 13))
        self._scan_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._scan_btn.setAccessibleName("Scan Plugins")
        self._scan_btn.clicked.connect(self._on_scan_clicked)
        action_row.addWidget(self._scan_btn)

        # Open VST3 Storage Folder Button
        self._folder_btn = QPushButton("  Open Folder")
        self._folder_btn.setObjectName("SettingsButton")
        self._folder_btn.setIcon(get_icon("fa5s.folder"))
        self._folder_btn.setIconSize(QSize(13, 13))
        self._folder_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._folder_btn.setAccessibleName("Open Plugins Folder")
        self._folder_btn.clicked.connect(self._on_open_folder_clicked)
        action_row.addWidget(self._folder_btn)

        action_row.addStretch(1)

        # Clear Rack Button
        self._clear_btn = QPushButton("  Clear Rack")
        self._clear_btn.setObjectName("SettingsButton")
        self._clear_btn.setIcon(get_icon("fa5s.trash-alt", color=get_theme_color("text_secondary")))
        self._clear_btn.setIconSize(QSize(12, 12))
        self._clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._clear_btn.setAccessibleName("Clear Rack")
        self._clear_btn.clicked.connect(self._on_clear_clicked)
        action_row.addWidget(self._clear_btn)

        head_lay.addLayout(action_row)
        main_lay.addWidget(header_card)

        # ── Scroll Area for Plugin Rack Cards ─────────────────────────
        self._scroll = QScrollArea()
        self._scroll.setObjectName("VST3ScrollArea")
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._rack_container = QWidget()
        self._rack_container.setObjectName("RackContainer")
        self._rack_container.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._rack_lay = QVBoxLayout(self._rack_container)
        self._rack_lay.setContentsMargins(0, 0, 0, 0)
        self._rack_lay.setSpacing(10)

        # Empty State Widget
        self._empty_widget = QFrame()
        self._empty_widget.setObjectName("VST3EmptyFrame")
        self._empty_widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._empty_widget.setAccessibleName("Empty Plugin Rack")
        empty_lay = QVBoxLayout(self._empty_widget)
        empty_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_lay.setSpacing(8)

        self._empty_icon = QLabel()
        self._empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_icon.setPixmap(get_icon("fa5s.plug", color=get_theme_color("text_muted")).pixmap(32, 32))
        empty_lay.addWidget(self._empty_icon)

        empty_txt = QLabel("No VST3 plugins active in rack")
        empty_txt.setObjectName("VST3EmptyText")
        empty_txt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_lay.addWidget(empty_txt)

        empty_desc = QLabel("Click '+ Add VST3 Plugin' or 'Scan System' to load 64-bit audio effect plugins.")
        empty_desc.setObjectName("VST3EmptyDesc")
        empty_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_lay.addWidget(empty_desc)

        self._rack_lay.addWidget(self._empty_widget)

        # Container layout for plugin rack cards
        self._cards_layout = QVBoxLayout()
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        self._cards_layout.setSpacing(10)
        self._rack_lay.addLayout(self._cards_layout)

        self._rack_lay.addStretch(1)

        self._scroll.setWidget(self._rack_container)
        main_lay.addWidget(self._scroll, stretch=1)

        self._rebuild_rack()

    def set_manager(self, manager: VST3Manager) -> None:
        """Switch the VST3Panel to manage the given VST3Manager instance."""
        self._manager = manager
        if self._qt_bridge is not None:
            self._qt_bridge.bind_manager(manager)
        self._master_toggle.set_checked_no_signal(manager.master_enabled)
        self._master_dry_wet.set_value(manager.master_dry_wet)
        self._rebuild_rack()

    def _on_master_toggled(self, checked: bool) -> None:
        self._manager.set_master_enabled(checked)

    def _on_open_folder_clicked(self) -> None:
        """Open the user VST3 storage directory in the default system file manager."""
        folder = self._manager.get_user_vst3_dir(create=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _on_master_dry_wet_changed(self, value: float) -> None:
        self._manager.set_master_dry_wet(value)

    def _on_add_plugin_clicked(self) -> None:
        """Open file dialog to pick a .vst3 file or bundle directory."""
        user_dir = self._manager.get_user_vst3_dir(create=True)
        start_dir = str(user_dir) if user_dir.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select VST3 Plugin",
            start_dir,
            "VST3 Plugins (*.vst3);;All Files (*.*)",
        )
        if not path:
            return

        source_path = Path(path).resolve()
        valid, err = self._manager.validate_vst3_path(source_path)
        if not valid:
            QMessageBox.critical(self.window(), "Invalid VST3 Plugin", f"The selected file is not a valid VST3 plugin:\n\n{err}")
            return

        # If external plugin, import a managed copy into user VST3 storage so Audix owns its copy
        if not self._manager.is_user_vst3(source_path) and not self._manager.is_bundled_vst3(source_path):
            try:
                imported_path = self._manager.import_vst3(source_path, overwrite=True)
                path = str(imported_path)
            except Exception:
                pass

        self._load_path(path)

    def _load_path(self, path: str) -> None:
        def on_complete(success: bool, msg: str, item: VST3Item | None) -> None:
            # Marshal UI feedback safely onto the main Qt event loop
            QTimer.singleShot(0, lambda: self._on_plugin_loaded_result(success, msg, item))

        self._manager.load_plugin_async(path, on_complete=on_complete)

    def _on_plugin_loaded_result(self, success: bool, msg: str, item: VST3Item | None) -> None:
        if success and item:
            announce(f"Loaded {item.name}")
        else:
            QMessageBox.critical(self.window(), "Plugin Load Error", msg)
            announce("Failed to load plugin")

    def _on_scan_clicked(self) -> None:
        """Scan standard system folders and show a popup menu of discovered plugins."""
        found = self._manager.scan_standard_paths()
        if not found:
            QMessageBox.information(
                self.window(),
                "Scan Complete",
                "No VST3 plugins found in standard operating system directories.\n\n"
                "You can still load plugin files directly using 'Add VST3 Plugin'.",
            )
            return

        menu = QMenu(self)

        for p in found:
            act = menu.addAction(p.stem)
            act.setToolTip(str(p))
            act.triggered.connect(lambda checked, path=str(p): self._load_path(path))

        # Show menu below scan button
        menu.exec(self._scan_btn.mapToGlobal(self._scan_btn.rect().bottomLeft()))

    def _on_clear_clicked(self) -> None:
        items = self._manager.items
        if not items:
            return
        res = QMessageBox.question(
            self.window(),
            "Clear VST3 Rack",
            f"Are you sure you want to unload all {len(items)} plugin(s) from the rack?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if res == QMessageBox.StandardButton.Yes:
            self._manager.clear_rack()
            announce("Rack cleared")

    def _rebuild_rack(self) -> None:
        """Synchronize rack cards with current manager items."""
        # Clear existing card widgets from cards layout safely
        while self._cards_layout.count() > 0:
            child = self._cards_layout.takeAt(0)
            if child.widget():
                DynamicFocusManager.safe_remove_widget(self._cards_layout, child.widget())

        items = self._manager.items
        if not items:
            self._empty_widget.show()
            self.sync_focus_chain()
            return

        self._empty_widget.hide()
        total = len(items)
        for idx, it in enumerate(items):
            card = VST3RackCard(it, idx, total, self._manager, parent=self._rack_container)
            self._cards_layout.addWidget(card)

        self.sync_focus_chain()

    def sync_focus_chain(self) -> None:
        """Dynamically link Tab navigation order across VST3 panel toolbar and cards."""
        cards = [
            self._cards_layout.itemAt(i).widget()
            for i in range(self._cards_layout.count())
            if self._cards_layout.itemAt(i) and self._cards_layout.itemAt(i).widget()
        ]
        toolbar_widgets = [
            self._master_toggle,
            getattr(self._master_dry_wet, "slider_widget", self._master_dry_wet),
            self._add_btn,
            self._scan_btn,
            self._folder_btn,
            self._clear_btn,
        ]
        self.sync_dynamic_focus_chain(toolbar_widgets, cards)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh VST3 panel icons for the active theme."""
        self._scan_btn.setIcon(get_icon("fa5s.search", theme_mode=theme_mode))
        self._folder_btn.setIcon(get_icon("fa5s.folder", theme_mode=theme_mode))
        self._clear_btn.setIcon(get_icon("fa5s.trash-alt", color=get_theme_color("text_secondary", theme_mode=theme_mode), theme_mode=theme_mode))
        self._empty_icon.setPixmap(get_icon("fa5s.plug", color=get_theme_color("text_muted", theme_mode=theme_mode), theme_mode=theme_mode).pixmap(32, 32))
        for i in range(self._cards_layout.count()):
            child = self._cards_layout.itemAt(i)
            if child and child.widget() and hasattr(child.widget(), "update_theme"):
                child.widget().update_theme(theme_mode)
