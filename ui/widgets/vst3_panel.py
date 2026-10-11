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
from ui.accessibility import announce
from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class VST3Bridge(QObject):
    """Thread-safe bridge that marshals manager callbacks to the Qt main thread."""

    rack_changed = pyqtSignal()
    load_completed = pyqtSignal(bool, str)

    def __init__(self, manager: VST3Manager, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._manager = manager
        manager.subscribe_changes(self._on_rack_changed)

    def _on_rack_changed(self) -> None:
        self.rack_changed.emit()


class VST3RackCard(QFrame):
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
        idx_badge.setStyleSheet(
            "background-color: #21262d; color: #8b949e; font-weight: bold; "
            "font-size: 11px; padding: 3px 6px; border-radius: 4px; border: 1px solid #30363d;"
        )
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
        self._title_label.setStyleSheet("font-size: 14px; font-weight: 700; color: #e6edf3;")
        meta_box.addWidget(self._title_label)

        sub_text = f"{item.vendor} • {item.category}"
        if item.latency_samples > 0:
            sub_text += f" • {item.latency_samples} smp latency"
        self._sub_label = QLabel(sub_text)
        self._sub_label.setStyleSheet("font-size: 11px; color: #8b949e;")
        meta_box.addWidget(self._sub_label)

        top_row.addLayout(meta_box)
        top_row.addStretch(1)

        # Move Up Button
        self._up_btn = QPushButton()
        self._up_btn.setIcon(qta.icon("fa5s.arrow-up", color="#8b949e"))
        self._up_btn.setIconSize(QSize(12, 12))
        self._up_btn.setFixedSize(28, 28)
        self._up_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._up_btn.setAccessibleName("Move up")
        self._up_btn.setEnabled(index > 0)
        self._up_btn.clicked.connect(lambda: self._manager.reorder_plugin(index, index - 1))
        top_row.addWidget(self._up_btn)

        # Move Down Button
        self._down_btn = QPushButton()
        self._down_btn.setIcon(qta.icon("fa5s.arrow-down", color="#8b949e"))
        self._down_btn.setIconSize(QSize(12, 12))
        self._down_btn.setFixedSize(28, 28)
        self._down_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._down_btn.setAccessibleName("Move down")
        self._down_btn.setEnabled(index < total_count - 1)
        self._down_btn.clicked.connect(lambda: self._manager.reorder_plugin(index, index + 1))
        top_row.addWidget(self._down_btn)

        # Open GUI Button (Requirement 3)
        self._gui_btn = QPushButton(" GUI")
        self._gui_btn.setObjectName("SettingsButton")
        self._gui_btn.setIcon(qta.icon("fa5s.window-restore", color="#e6edf3"))
        self._gui_btn.setIconSize(QSize(13, 13))
        self._gui_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._gui_btn.setAccessibleName("Plugin GUI")
        self._gui_btn.clicked.connect(self._on_gui_clicked)
        top_row.addWidget(self._gui_btn)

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

        self._update_visual_state()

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

    def _on_gui_clicked(self) -> None:
        if self._manager.is_editor_open(self.item.item_id):
            self._manager.close_plugin_editor(self.item.item_id)
            return

        self._gui_btn.setText(" Closing...")
        self._gui_btn.setEnabled(False)

        def on_close() -> None:
            self._gui_btn.setText(" GUI")
            self._gui_btn.setIcon(qta.icon("fa5s.window-restore", color="#e6edf3"))
            self._gui_btn.setEnabled(True)

        success, err = self._manager.open_plugin_editor(self.item.item_id, on_close=on_close)
        if not success:
            self._gui_btn.setText(" GUI")
            self._gui_btn.setEnabled(True)
            QMessageBox.information(
                self,
                "Plugin Editor",
                f"Could not open native GUI for {self.item.name}:\n\n{err}",
            )


class VST3Panel(QWidget):
    """Full VST3 effects rack tab: loading .vst3 files, rack management, master Dry/Wet."""

    def __init__(
        self,
        bridge: ConfigBridge,
        manager: VST3Manager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._manager = manager
        self._qt_bridge = VST3Bridge(manager, self)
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
        h_title.setStyleSheet("font-size: 16px; font-weight: 800; color: #e6edf3; letter-spacing: 1px;")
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
        self._add_btn.setAccessibleName("Add plugin")
        self._add_btn.clicked.connect(self._on_add_plugin_clicked)
        action_row.addWidget(self._add_btn)

        # Manage Library Button
        self._manage_btn = QPushButton("  Manage Library")
        self._manage_btn.setObjectName("SettingsButton")
        self._manage_btn.setIcon(qta.icon("fa5s.sliders-h", color="#e6edf3"))
        self._manage_btn.setIconSize(QSize(13, 13))
        self._manage_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._manage_btn.setAccessibleName("Manage VST3 library")
        self._manage_btn.clicked.connect(self._on_manage_library_clicked)
        action_row.addWidget(self._manage_btn)

        # Scan System Button
        self._scan_btn = QPushButton("  Scan System")
        self._scan_btn.setObjectName("SettingsButton")
        self._scan_btn.setIcon(qta.icon("fa5s.search", color="#e6edf3"))
        self._scan_btn.setIconSize(QSize(13, 13))
        self._scan_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._scan_btn.setAccessibleName("Scan system")
        self._scan_btn.clicked.connect(self._on_scan_clicked)
        action_row.addWidget(self._scan_btn)

        # Open VST3 Storage Folder Button
        self._folder_btn = QPushButton("  Open Folder")
        self._folder_btn.setObjectName("SettingsButton")
        self._folder_btn.setIcon(qta.icon("fa5s.folder", color="#e6edf3"))
        self._folder_btn.setIconSize(QSize(13, 13))
        self._folder_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._folder_btn.setAccessibleName("Open folder")
        self._folder_btn.clicked.connect(self._on_open_folder_clicked)
        action_row.addWidget(self._folder_btn)

        action_row.addStretch(1)

        # Clear Rack Button
        self._clear_btn = QPushButton("  Clear Rack")
        self._clear_btn.setObjectName("SettingsButton")
        self._clear_btn.setIcon(qta.icon("fa5s.trash-alt", color="#8b949e"))
        self._clear_btn.setIconSize(QSize(12, 12))
        self._clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._clear_btn.setAccessibleName("Clear rack")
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

        self._rack_container = QWidget()
        self._rack_container.setObjectName("RackContainer")
        self._rack_lay = QVBoxLayout(self._rack_container)
        self._rack_lay.setContentsMargins(0, 0, 0, 0)
        self._rack_lay.setSpacing(10)

        # Empty State Widget
        self._empty_widget = QFrame()
        self._empty_widget.setObjectName("VST3EmptyFrame")
        self._empty_widget.setStyleSheet(
            "background-color: #161b22; border: 1px dashed #30363d; border-radius: 8px; padding: 36px;"
        )
        empty_lay = QVBoxLayout(self._empty_widget)
        empty_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_lay.setSpacing(8)

        empty_icon = QLabel()
        empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_icon.setPixmap(qta.icon("fa5s.plug", color="#484f58").pixmap(32, 32))
        empty_lay.addWidget(empty_icon)

        empty_txt = QLabel("No VST3 plugins active in rack")
        empty_txt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_txt.setStyleSheet("font-size: 14px; font-weight: 700; color: #8b949e;")
        empty_lay.addWidget(empty_txt)

        empty_desc = QLabel("Click '+ Add VST3 Plugin' or 'Scan System' to load 64-bit audio effect plugins.")
        empty_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_desc.setStyleSheet("font-size: 12px; color: #484f58;")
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

    def _on_master_toggled(self, checked: bool) -> None:
        self._manager.set_master_enabled(checked)

    def _on_open_folder_clicked(self) -> None:
        """Open the user VST3 storage directory in the default system file manager."""
        folder = self._manager.get_user_vst3_dir(create=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _on_master_dry_wet_changed(self, value: float) -> None:
        self._manager.set_master_dry_wet(value)

    def _on_manage_library_clicked(self) -> None:
        """Open the VST3 Manager modal dialog to import, rename, delete, and add plugins."""
        from ui.widgets.vst3_dialog import VST3ManagerDialog

        dlg = VST3ManagerDialog(self._manager, self._bridge, parent=self)
        dlg.exec()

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
            QMessageBox.critical(self, "Invalid VST3 Plugin", f"The selected file is not a valid VST3 plugin:\n\n{err}")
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
            QMessageBox.critical(self, "Plugin Load Error", msg)
            announce("Failed to load plugin")

    def _on_scan_clicked(self) -> None:
        """Scan standard system folders and show a popup menu of discovered plugins."""
        found = self._manager.scan_standard_paths()
        if not found:
            QMessageBox.information(
                self,
                "Scan Complete",
                "No VST3 plugins found in standard operating system directories.\n\n"
                "You can still load plugin files directly using 'Add VST3 Plugin'.",
            )
            return

        menu = QMenu(self)
        menu.setStyleSheet("QMenu { background-color: #161b22; color: #e6edf3; border: 1px solid #30363d; }")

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
            self,
            "Clear VST3 Rack",
            f"Are you sure you want to unload all {len(items)} plugin(s) from the rack?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if res == QMessageBox.StandardButton.Yes:
            self._manager.clear_rack()
            announce("Rack cleared")

    def _rebuild_rack(self) -> None:
        """Synchronize rack cards with current manager items."""
        # Clear existing card widgets from cards layout only
        while self._cards_layout.count() > 0:
            child = self._cards_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        items = self._manager.items
        if not items:
            self._empty_widget.show()
            return

        self._empty_widget.hide()
        total = len(items)
        for idx, it in enumerate(items):
            card = VST3RackCard(it, idx, total, self._manager, parent=self._rack_container)
            self._cards_layout.addWidget(card)
