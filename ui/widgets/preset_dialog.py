"""Preset manager modal dialog for Audix.

Provides an interactive dialog to create, rename, save, delete, and switch
audio DSP presets.
"""

from __future__ import annotations

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_dialog import BaseModalDialog
from utils.preset_manager import sanitize_preset_name


class PresetManagerDialog(BaseModalDialog):
    """Modal dialog for comprehensive preset profile management."""

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        bus_id: str | None = None,
    ) -> None:
        super().__init__(
            title="Audio DSP Presets",
            icon_name="fa5s.sliders-h",
            icon_color="#e94560",
            parent=parent,
            min_size=QSize(480, 380),
            default_size=QSize(520, 420),
        )
        self._bridge = bridge
        self._bus_id = bus_id
        self._save_btn: QPushButton | None = None
        self._new_btn: QPushButton | None = None
        self._rename_btn: QPushButton | None = None
        app_name = str(bridge.get("application", "name"))
        self.setWindowTitle(f"Manage Presets — {app_name}")
        self.setObjectName("PresetManagerDialog")
        self.setAccessibleName("Preset Manager Dialog")

        self._setup_ui()
        self._populate_list()
        self._bridge.preset_list_changed.connect(self._populate_list)

    def _setup_ui(self) -> None:
        # ── Main Content Area: List + Action Buttons ──────────────────
        content_row = QHBoxLayout()
        content_row.setSpacing(12)

        # Left: Presets List
        self._preset_list = QListWidget()
        self._preset_list.setObjectName("PresetListWidget")
        self._preset_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._preset_list.setAccessibleName("Available Presets")
        self._preset_list.itemSelectionChanged.connect(self._on_selection_changed)
        self._preset_list.itemDoubleClicked.connect(self._on_apply_clicked)
        content_row.addWidget(self._preset_list, stretch=1)

        # Right: Action Buttons Column
        btn_col = QVBoxLayout()
        btn_col.setSpacing(8)

        self._apply_btn = QPushButton(" Apply Preset")
        self._apply_btn.setObjectName("SettingsButton")
        self._apply_btn.setIcon(qta.icon("fa5s.check", color="#2ea043"))
        self._apply_btn.setIconSize(QSize(13, 13))
        self._apply_btn.clicked.connect(self._on_apply_clicked)
        btn_col.addWidget(self._apply_btn)

        self._save_btn = QPushButton(" Save Current")
        self._save_btn.setObjectName("SettingsButton")
        self._save_btn.setIcon(get_icon("fa5s.save"))
        self._save_btn.setIconSize(QSize(13, 13))
        self._save_btn.clicked.connect(self._on_save_clicked)
        btn_col.addWidget(self._save_btn)

        self._new_btn = QPushButton(" New Preset")
        self._new_btn.setObjectName("SettingsButton")
        self._new_btn.setIcon(get_icon("fa5s.plus"))
        self._new_btn.setIconSize(QSize(13, 13))
        self._new_btn.clicked.connect(self._on_new_clicked)
        btn_col.addWidget(self._new_btn)

        self._rename_btn = QPushButton(" Rename")
        self._rename_btn.setObjectName("SettingsButton")
        self._rename_btn.setIcon(get_icon("fa5s.edit"))
        self._rename_btn.setIconSize(QSize(13, 13))
        self._rename_btn.clicked.connect(self._on_rename_clicked)
        btn_col.addWidget(self._rename_btn)

        self._delete_btn = QPushButton(" Delete")
        self._delete_btn.setObjectName("SettingsButton")
        self._delete_btn.setIcon(qta.icon("fa5s.trash-alt", color="#e94560"))
        self._delete_btn.setIconSize(QSize(13, 13))
        self._delete_btn.clicked.connect(self._on_delete_clicked)
        btn_col.addWidget(self._delete_btn)

        btn_col.addStretch()
        content_row.addLayout(btn_col)

        self.body_layout.addLayout(content_row)

    def _populate_list(self) -> None:
        """Populate preset list and select active one."""
        selected_text = None
        current_item = self._preset_list.currentItem()
        if current_item is not None:
            selected_text = current_item.data(Qt.ItemDataRole.UserRole)

        self._preset_list.blockSignals(True)
        self._preset_list.clear()
        presets = self._bridge.list_presets()
        active = self._bridge.get_active_preset(self._bus_id)

        target_row = 0
        for i, name in enumerate(presets):
            is_active = name == active
            label = f"{name} (Active)" if is_active else name
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, name)
            if is_active:
                item.setIcon(qta.icon("fa5s.check-circle", color="#2ea043"))
            else:
                item.setIcon(get_icon("fa5s.file-audio", color=get_theme_color("text_muted")))
            self._preset_list.addItem(item)

            if selected_text and name == selected_text or not selected_text and is_active:
                target_row = i

        if self._preset_list.count() > 0:
            self._preset_list.setCurrentRow(target_row)

        self._preset_list.blockSignals(False)
        self._update_button_states()

    def _get_selected_preset_name(self) -> str | None:
        item = self._preset_list.currentItem()
        if item is not None:
            return item.data(Qt.ItemDataRole.UserRole)
        return None

    def _on_selection_changed(self) -> None:
        self._update_button_states()

    def _update_button_states(self) -> None:
        has_sel = self._preset_list.currentItem() is not None
        preset_count = self._preset_list.count()

        self._apply_btn.setEnabled(has_sel)
        if self._save_btn is not None:
            self._save_btn.setEnabled(has_sel)
        if self._rename_btn is not None:
            self._rename_btn.setEnabled(has_sel)
        self._delete_btn.setEnabled(has_sel and preset_count > 1)

    def _on_apply_clicked(self, *args) -> None:
        name = self._get_selected_preset_name()
        if name:
            self._bridge.apply_preset(name, bus_id=self._bus_id)
            self._populate_list()

    def _on_save_clicked(self, *args) -> None:
        name = self._get_selected_preset_name()
        if name:
            reply = QMessageBox.question(
                self,
                "Overwrite Preset",
                f"Are you sure you want to overwrite preset '{name}' with current settings?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            self._bridge.save_current_as_preset(name, bus_id=self._bus_id)
            QMessageBox.information(
                self,
                "Preset Saved",
                f"Current DSP settings saved to preset '{name}'.",
            )
            self._populate_list()

    def _on_new_clicked(self, *args) -> None:
        name, ok = QInputDialog.getText(
            self,
            "New Preset",
            "Enter name for new preset profile:",
            QLineEdit.EchoMode.Normal,
        )
        if ok and name.strip():
            clean = sanitize_preset_name(name)
            existing = self._bridge.list_presets()
            if clean in existing:
                QMessageBox.warning(
                    self,
                    "Preset Exists",
                    f"A preset profile named '{clean}' already exists.",
                )
                return
            self._bridge.create_preset(clean, bus_id=self._bus_id)
            self._populate_list()

    def _on_rename_clicked(self, *args) -> None:
        old_name = self._get_selected_preset_name()
        if not old_name:
            return

        new_name, ok = QInputDialog.getText(
            self,
            "Rename Preset",
            f"Enter new name for preset '{old_name}':",
            QLineEdit.EchoMode.Normal,
            old_name,
        )
        if ok and new_name.strip() and new_name.strip() != old_name:
            clean = sanitize_preset_name(new_name)
            existing = self._bridge.list_presets()
            if clean in existing and clean != old_name:
                QMessageBox.warning(
                    self,
                    "Preset Exists",
                    f"A preset named '{clean}' already exists.",
                )
                return
            self._bridge.rename_preset(old_name, clean)
            self._populate_list()

    def _on_delete_clicked(self, *args) -> None:
        name = self._get_selected_preset_name()
        if not name:
            return

        all_presets = self._bridge.list_presets()
        if len(all_presets) <= 1:
            QMessageBox.information(
                self,
                "Cannot Delete",
                "At least one preset profile must remain active.",
            )
            return

        reply = QMessageBox.question(
            self,
            "Delete Preset",
            f"Are you sure you want to permanently delete '{name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._bridge.delete_preset(name)
            self._populate_list()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Update icons and items on theme switch."""
        super().update_theme(theme_mode)
        if self._save_btn is not None:
            self._save_btn.setIcon(get_icon("fa5s.save", theme_mode=theme_mode))
        if self._new_btn is not None:
            self._new_btn.setIcon(get_icon("fa5s.plus", theme_mode=theme_mode))
        if self._rename_btn is not None:
            self._rename_btn.setIcon(get_icon("fa5s.edit", theme_mode=theme_mode))
        self._populate_list()
