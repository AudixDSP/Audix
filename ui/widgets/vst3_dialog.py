"""VST3 plugin manager modal dialog for Audix.

Provides an interactive dialog to import, rename, delete, and manage
VST3 audio plugins between user storage and system locations.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.vst3_manager import (
    VST3Manager,
    delete_user_vst3,
    get_user_vst3_dir,
    import_vst3,
    is_user_vst3,
    list_available_vst3_plugins,
    rename_user_vst3,
    resolve_vst3_path,
    sanitize_vst3_name,
    validate_vst3_path,
)
from ui.accessibility import announce
from ui.config_bridge import ConfigBridge


class VST3ManagerDialog(QDialog):
    """Modal dialog for VST3 plugin management and storage."""

    def __init__(
        self,
        manager: VST3Manager,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        self._bridge = bridge

        self.setWindowTitle("Manage VST3 Plugins — Audix")
        self.setMinimumSize(QSize(480, 380))
        self.resize(520, 400)
        self.setObjectName("VST3ManagerDialog")
        self.setAccessibleName("Manage VST3")

        self._setup_ui()
        self._populate_list()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        # ── Header Row ────────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setPixmap(qta.icon("fa5s.plug", color="#e94560").pixmap(QSize(20, 20)))
        header_row.addWidget(icon_lbl)

        title_lbl = QLabel("VST3 Plugins Library")
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #e6edf3;")
        header_row.addWidget(title_lbl)
        header_row.addStretch()

        layout.addLayout(header_row)

        # ── Main Content Area: List + Action Buttons ──────────────────
        content_row = QHBoxLayout()
        content_row.setSpacing(12)

        # Left: Plugins List
        self._plugin_list = QListWidget()
        self._plugin_list.setObjectName("PresetListWidget")
        self._plugin_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._plugin_list.setAccessibleName("Available VST3 Plugins")
        self._plugin_list.itemSelectionChanged.connect(self._on_selection_changed)
        self._plugin_list.itemDoubleClicked.connect(self._on_add_to_rack_clicked)
        content_row.addWidget(self._plugin_list, stretch=1)

        # Right: Action Buttons Column
        btn_col = QVBoxLayout()
        btn_col.setSpacing(8)

        self._add_rack_btn = QPushButton(" Add to Rack")
        self._add_rack_btn.setObjectName("SettingsPrimaryButton")
        self._add_rack_btn.setIcon(qta.icon("fa5s.plus-circle", color="#ffffff"))
        self._add_rack_btn.setIconSize(QSize(13, 13))
        self._add_rack_btn.clicked.connect(self._on_add_to_rack_clicked)
        btn_col.addWidget(self._add_rack_btn)

        self._import_btn = QPushButton(" Import")
        self._import_btn.setObjectName("SettingsButton")
        self._import_btn.setIcon(qta.icon("fa5s.file-import", color="#e6edf3"))
        self._import_btn.setIconSize(QSize(13, 13))
        self._import_btn.clicked.connect(self._on_import_clicked)
        btn_col.addWidget(self._import_btn)

        self._rename_btn = QPushButton(" Rename")
        self._rename_btn.setObjectName("SettingsButton")
        self._rename_btn.setIcon(qta.icon("fa5s.edit", color="#e6edf3"))
        self._rename_btn.setIconSize(QSize(13, 13))
        self._rename_btn.clicked.connect(self._on_rename_clicked)
        btn_col.addWidget(self._rename_btn)

        self._delete_btn = QPushButton(" Delete")
        self._delete_btn.setObjectName("SettingsButton")
        self._delete_btn.setIcon(qta.icon("fa5s.trash-alt", color="#e94560"))
        self._delete_btn.setIconSize(QSize(13, 13))
        self._delete_btn.clicked.connect(self._on_delete_clicked)
        btn_col.addWidget(self._delete_btn)

        self._folder_btn = QPushButton(" Open Folder")
        self._folder_btn.setObjectName("SettingsButton")
        self._folder_btn.setIcon(qta.icon("fa5s.folder", color="#8b949e"))
        self._folder_btn.setIconSize(QSize(13, 13))
        self._folder_btn.clicked.connect(self._on_open_folder_clicked)
        btn_col.addWidget(self._folder_btn)

        btn_col.addStretch()
        content_row.addLayout(btn_col)

        layout.addLayout(content_row, stretch=1)

        # ── Dialog Bottom Buttons ─────────────────────────────────────
        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btn_box.rejected.connect(self.accept)
        layout.addWidget(btn_box)

    def _populate_list(self) -> None:
        """Populate the plugin list and mark active rack status and ownership."""
        current_sel_path = self._get_selected_plugin_path()

        self._plugin_list.blockSignals(True)
        self._plugin_list.clear()

        plugins = list_available_vst3_plugins()
        rack_paths = {Path(item.path).resolve() for item in self._manager.items}

        target_row = 0
        for i, info in enumerate(plugins):
            p = info["path"].resolve()
            is_active = p in rack_paths
            is_user = info["is_user"]
            is_bundled = info["is_bundled"]

            tags = []
            if is_active:
                tags.append("Active in Rack")
            if is_bundled:
                tags.append("Built-in")
            elif is_user:
                tags.append("User")
            else:
                tags.append("System")

            tag_suffix = f" ({', '.join(tags)})" if tags else ""
            label = f"{info['stem']}{tag_suffix}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, str(info["path"]))

            if is_active:
                item.setIcon(qta.icon("fa5s.check-circle", color="#2ea043"))
            elif is_bundled or not is_user:
                item.setIcon(qta.icon("fa5s.lock", color="#8b949e"))
            else:
                item.setIcon(qta.icon("fa5s.plug", color="#58a6ff"))

            self._plugin_list.addItem(item)

            if current_sel_path and str(p) == current_sel_path:
                target_row = i

        if self._plugin_list.count() > 0:
            self._plugin_list.setCurrentRow(target_row)

        self._plugin_list.blockSignals(False)
        self._update_button_states()

    def _get_selected_plugin_path(self) -> str | None:
        item = self._plugin_list.currentItem()
        if item is not None:
            return item.data(Qt.ItemDataRole.UserRole)
        return None

    def _on_selection_changed(self) -> None:
        self._update_button_states()

    def _update_button_states(self) -> None:
        path_str = self._get_selected_plugin_path()
        has_sel = path_str is not None
        user_owned = is_user_vst3(path_str) if path_str else False

        self._add_rack_btn.setEnabled(has_sel)
        self._rename_btn.setEnabled(has_sel and user_owned)
        self._delete_btn.setEnabled(has_sel and user_owned)

    def _on_add_to_rack_clicked(self) -> None:
        path_str = self._get_selected_plugin_path()
        if not path_str:
            return

        def on_complete(success: bool, msg: str, item: Any) -> None:
            self._populate_list()
            if success and item:
                announce(f"Loaded {item.name}")
            else:
                QMessageBox.critical(self, "Plugin Load Error", msg)

        self._manager.load_plugin_async(path_str, on_complete=on_complete)

    def _on_import_clicked(self) -> None:
        user_dir = get_user_vst3_dir(create=True)
        start_dir = os.fspath(user_dir) if user_dir.is_dir() else ""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select VST3 Plugin to Import",
            start_dir,
            "VST3 Plugins (*.vst3);;All Files (*.*)",
        )
        if not file_path:
            return

        source_path = Path(file_path).resolve()
        valid, err_msg = validate_vst3_path(source_path)
        if not valid:
            QMessageBox.critical(
                self,
                "Invalid VST3 Plugin",
                f"The selected file is not a valid VST3 plugin:\n{err_msg}",
            )
            return

        target_dir = get_user_vst3_dir(create=True)
        dest_name = sanitize_vst3_name(source_path.stem) + ".vst3"
        dest_path = target_dir / dest_name

        if dest_path.exists() and dest_path.resolve() != source_path.resolve():
            reply = QMessageBox.question(
                self,
                "Overwrite Existing Plugin",
                f"A plugin named '{dest_path.stem}' already exists in your user VST3 storage.\nDo you want to overwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            imported = import_vst3(source_path, overwrite=True)
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", f"Failed to copy VST3 plugin to user storage:\n{exc}")
            return

        announce(f"Imported {imported.stem}")
        self._populate_list()

    def _on_rename_clicked(self) -> None:
        path_str = self._get_selected_plugin_path()
        if not path_str or not is_user_vst3(path_str):
            return

        old_stem = Path(path_str).stem
        new_name, ok = QInputDialog.getText(
            self,
            "Rename VST3 Plugin",
            f"Enter new name for plugin '{old_stem}':",
            QLineEdit.EchoMode.Normal,
            old_stem,
        )
        if not ok or not new_name.strip() or new_name.strip() == old_stem:
            return

        try:
            renamed_path = rename_user_vst3(path_str, new_name)
        except Exception as exc:
            QMessageBox.critical(self, "Rename Failed", f"Failed to rename plugin:\n{exc}")
            return

        # If plugin is currently loaded in rack, update its path and name
        with self._manager._lock:
            for item in self._manager._items:
                if Path(item.path).resolve() == Path(path_str).resolve():
                    item.path = str(renamed_path)
                    item.name = renamed_path.stem
            self._manager._save_rack_config()
            self._manager._sync_filters_locked()

        self._manager._notify_changes()
        announce(f"Renamed {renamed_path.stem}")
        self._populate_list()

    def _on_delete_clicked(self) -> None:
        path_str = self._get_selected_plugin_path()
        if not path_str or not is_user_vst3(path_str):
            return

        stem = Path(path_str).stem
        reply = QMessageBox.question(
            self,
            "Delete VST3 Plugin",
            f"Are you sure you want to permanently delete VST3 plugin '{stem}' from Audix storage?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        resolved = resolve_vst3_path(path_str)
        # If currently loaded in rack, remove it first
        if resolved:
            to_remove = []
            with self._manager._lock:
                for item in self._manager._items:
                    if Path(item.path).resolve() == resolved.resolve():
                        to_remove.append(item.item_id)
            for item_id in to_remove:
                self._manager.remove_plugin(item_id)

        try:
            delete_user_vst3(path_str)
        except Exception as exc:
            QMessageBox.critical(self, "Delete Failed", f"Failed to delete plugin:\n{exc}")
            return

        announce(f"Deleted {stem}")
        self._populate_list()

    def _on_open_folder_clicked(self) -> None:
        folder = get_user_vst3_dir(create=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
