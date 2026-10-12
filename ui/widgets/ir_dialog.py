"""Impulse Response (IR) profile manager modal dialog for Audix.

Provides an interactive dialog to import, rename, delete, and select
acoustic impulse response WAV profiles.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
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

from dsp.filters.ir_convolution import (
    get_ir_profiles_dir,
    get_user_ir_profiles_dir,
    invalidate_wet_gain_cache,
    is_user_profile,
    list_available_ir_profiles,
    resolve_ir_path,
    sanitize_ir_name,
    validate_ir_file,
)

from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color


class IRManagerDialog(QDialog):
    """Modal dialog for impulse response profile management."""

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self.setWindowTitle("Manage IRC — Audix")
        self.setMinimumSize(QSize(440, 360))
        self.resize(480, 380)
        self.setObjectName("IRManagerDialog")
        self.setAccessibleName("Manage IRC")

        self._setup_ui()
        self._populate_list()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        # ── Header ────────────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setPixmap(qta.icon("fa5s.wave-square", color="#58a6ff").pixmap(QSize(20, 20)))
        header_row.addWidget(icon_lbl)

        title_lbl = QLabel("IRC Profiles")
        title_lbl.setObjectName("PageTitle")
        header_row.addWidget(title_lbl)
        header_row.addStretch()

        layout.addLayout(header_row)

        # ── Main Content Area: List + Action Buttons ──────────────────
        content_row = QHBoxLayout()
        content_row.setSpacing(12)

        # Left: Profiles List
        self._ir_list = QListWidget()
        self._ir_list.setObjectName("PresetListWidget")
        self._ir_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._ir_list.setAccessibleName("Available IRC Profiles")
        self._ir_list.itemSelectionChanged.connect(self._on_selection_changed)
        self._ir_list.itemDoubleClicked.connect(self._on_select_clicked)
        content_row.addWidget(self._ir_list, stretch=1)

        # Right: Action Buttons Column
        btn_col = QVBoxLayout()
        btn_col.setSpacing(8)

        self._select_btn = QPushButton(" Select")
        self._select_btn.setObjectName("SettingsButton")
        self._select_btn.setIcon(qta.icon("fa5s.check", color="#2ea043"))
        self._select_btn.setIconSize(QSize(13, 13))
        self._select_btn.clicked.connect(self._on_select_clicked)
        btn_col.addWidget(self._select_btn)

        self._import_btn = QPushButton(" Import")
        self._import_btn.setObjectName("SettingsButton")
        self._import_btn.setIcon(get_icon("fa5s.plus"))
        self._import_btn.setIconSize(QSize(13, 13))
        self._import_btn.clicked.connect(self._on_import_clicked)
        btn_col.addWidget(self._import_btn)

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

        layout.addLayout(content_row, stretch=1)

        # ── Dialog Bottom Buttons ─────────────────────────────────────
        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btn_box.rejected.connect(self.accept)
        layout.addWidget(btn_box)

    def _populate_list(self) -> None:
        """Populate profile list and mark currently active profile and built-in status."""
        current_sel_name = self._get_selected_ir_name()

        self._ir_list.blockSignals(True)
        self._ir_list.clear()

        profiles = list_available_ir_profiles()
        active_file = str(self._bridge.get("dsp", "ir_convolution", "ir_file", default="") or "")
        active_stem = Path(active_file).stem if active_file else ""

        target_row = 0
        for i, fname in enumerate(profiles):
            stem = Path(fname).stem
            is_active = (active_file == fname or stem == active_stem or active_file == stem)
            user_owned = is_user_profile(fname)

            tags = []
            if is_active:
                tags.append("Active")
            if not user_owned:
                tags.append("Built-in")

            tag_suffix = f" ({', '.join(tags)})" if tags else ""
            label = f"{stem}{tag_suffix}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, fname)
            if is_active:
                item.setIcon(qta.icon("fa5s.check-circle", color="#2ea043"))
            elif not user_owned:
                item.setIcon(get_icon("fa5s.lock", color=get_theme_color("text_muted")))
            else:
                item.setIcon(get_icon("fa5s.file-audio", color=get_theme_color("text_muted")))
            self._ir_list.addItem(item)

            if current_sel_name and (fname == current_sel_name or stem == current_sel_name):
                target_row = i
            elif not current_sel_name and is_active:
                target_row = i

        if self._ir_list.count() > 0:
            self._ir_list.setCurrentRow(target_row)

        self._ir_list.blockSignals(False)
        self._update_button_states()

    def _get_selected_ir_name(self) -> str | None:
        item = self._ir_list.currentItem()
        if item is not None:
            return item.data(Qt.ItemDataRole.UserRole)
        return None

    def _on_selection_changed(self) -> None:
        self._update_button_states()

    def _update_button_states(self) -> None:
        fname = self._get_selected_ir_name()
        has_sel = fname is not None
        user_owned = is_user_profile(fname) if fname else False
        self._select_btn.setEnabled(has_sel)
        self._rename_btn.setEnabled(has_sel and user_owned)
        self._delete_btn.setEnabled(has_sel and user_owned)

    def _on_select_clicked(self) -> None:
        fname = self._get_selected_ir_name()
        if not fname:
            return
        self._bridge.set("dsp.ir_convolution.ir_file", fname)
        self._populate_list()

    def _on_import_clicked(self) -> None:
        user_dir = get_user_ir_profiles_dir()
        start_dir = os.fspath(user_dir) if user_dir.is_dir() else ""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Impulse Response WAV",
            start_dir,
            "Audio Files (*.wav);;All Files (*)",
        )
        if not file_path:
            return

        source_path = Path(file_path).resolve()
        if not source_path.is_file():
            return

        # Validate with the exact same validator as filter load
        valid, err_msg = validate_ir_file(source_path)
        if not valid:
            QMessageBox.critical(
                self,
                "Invalid IR File",
                f"The selected file is not a valid impulse response:\n{err_msg}",
            )
            return

        target_dir = get_user_ir_profiles_dir()
        target_dir.mkdir(parents=True, exist_ok=True)

        dest_name = sanitize_ir_name(source_path.stem) + ".wav"
        dest_path = target_dir / dest_name

        if dest_path.is_file() and dest_path.resolve() != source_path.resolve():
            reply = QMessageBox.question(
                self,
                "Overwrite Existing Profile",
                f"A profile named '{dest_path.stem}' already exists in your user IR profiles.\nDo you want to overwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            if dest_path.resolve() != source_path.resolve():
                shutil.copy2(source_path, dest_path)
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", f"Failed to import IR file:\n{exc}")
            return

        invalidate_wet_gain_cache(dest_path)
        self._bridge.set("dsp.ir_convolution.ir_file", dest_path.name)
        self._populate_list()

    def _on_rename_clicked(self) -> None:
        fname = self._get_selected_ir_name()
        if not fname or not is_user_profile(fname):
            return

        old_stem = Path(fname).stem
        new_name, ok = QInputDialog.getText(
            self,
            "Rename IR Profile",
            f"Enter new name for profile '{old_stem}':",
            QLineEdit.EchoMode.Normal,
            old_stem,
        )
        if not ok or not new_name.strip() or new_name.strip() == old_stem:
            return

        clean = sanitize_ir_name(new_name)
        new_fname = f"{clean}.wav"

        resolved = resolve_ir_path(fname)
        if not resolved or not resolved.is_file():
            QMessageBox.warning(self, "File Not Found", f"Cannot find original file for '{old_stem}'.")
            return

        new_path = resolved.parent / new_fname
        if new_path.is_file() and new_path.resolve() != resolved.resolve():
            QMessageBox.warning(self, "Profile Exists", f"A profile named '{clean}' already exists.")
            return

        try:
            resolved.rename(new_path)
        except Exception as exc:
            QMessageBox.critical(self, "Rename Failed", f"Failed to rename file:\n{exc}")
            return

        invalidate_wet_gain_cache(resolved)
        invalidate_wet_gain_cache(new_path)

        # If currently active, update active config to the new filename
        active_file = str(self._bridge.get("dsp", "ir_convolution", "ir_file", default="") or "")
        if active_file in (fname, old_stem, os.fspath(resolved)):
            self._bridge.set("dsp.ir_convolution.ir_file", new_fname)

        self._populate_list()

    def _on_delete_clicked(self) -> None:
        fname = self._get_selected_ir_name()
        if not fname or not is_user_profile(fname):
            return

        stem = Path(fname).stem
        reply = QMessageBox.question(
            self,
            "Delete IR Profile",
            f"Are you sure you want to permanently delete impulse response '{stem}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        resolved = resolve_ir_path(fname)
        if resolved and resolved.is_file():
            try:
                resolved.unlink()
            except Exception as exc:
                QMessageBox.critical(self, "Delete Failed", f"Failed to delete IR file:\n{exc}")
                return
            invalidate_wet_gain_cache(resolved)

        active_file = str(self._bridge.get("dsp", "ir_convolution", "ir_file", default="") or "")
        if active_file in (fname, stem, (os.fspath(resolved) if resolved else "")):
            self._bridge.set("dsp.ir_convolution.ir_file", "")

        self._populate_list()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Update icons and items on theme switch."""
        if hasattr(self, "_import_btn"):
            self._import_btn.setIcon(get_icon("fa5s.plus", theme_mode=theme_mode))
        if hasattr(self, "_rename_btn"):
            self._rename_btn.setIcon(get_icon("fa5s.edit", theme_mode=theme_mode))
        self._populate_list()

