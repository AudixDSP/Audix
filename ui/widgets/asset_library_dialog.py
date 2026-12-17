"""Reusable modal library dialog for browsing, importing, renaming, and deleting DSP assets."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PyQt6.QtCore import QEvent, QObject, QSize, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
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

from ui.theme import get_icon, get_theme_color
from ui.widgets.base_dialog import BaseModalDialog


class AssetEntry(Protocol):
    """Structural contract for library entries displayed by AssetLibraryDialog."""

    @property
    def name(self) -> str: ...

    @property
    def path(self) -> Path: ...

    @property
    def is_bundled(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class AssetLibraryConfig:
    """Configuration defining an asset domain for AssetLibraryDialog."""

    title: str
    icon_name: str
    accessible_name: str
    list_accessible_name: str
    import_dialog_title: str
    import_file_filter: str
    item_noun: str
    list_entries: Callable[[], Sequence[AssetEntry]]
    import_asset: Callable[[Path], Path]
    rename_asset: Callable[[Path, str], Path]
    delete_asset: Callable[[Path], None]


class AssetLibraryDialog(BaseModalDialog):
    """Modal dialog to browse, select, import, rename, and delete DSP library assets."""

    def __init__(self, config: AssetLibraryConfig, parent: QWidget | None = None) -> None:
        super().__init__(
            title=config.title,
            icon_name=config.icon_name,
            parent=parent,
            min_size=QSize(480, 380),
            default_size=QSize(520, 420),
        )
        self._config = config
        self._selected_path: Path | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setAccessibleName(config.accessible_name)

        self._close_btn.clicked.disconnect()
        self._close_btn.clicked.connect(self.reject)

        self._setup_ui()
        self._populate_list()

    @property
    def selected_path(self) -> Path | None:
        """Return the asset path chosen via 'Add to Chain', or None if cancelled."""
        return self._selected_path

    @classmethod
    def choose_asset(cls, config: AssetLibraryConfig, parent: QWidget | None = None) -> Path | None:
        """Show the modal library dialog and return the chosen asset path, if any."""
        dlg = cls(config, parent=parent)
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                return dlg.selected_path
            return None
        finally:
            dlg.deleteLater()

    def _setup_ui(self) -> None:
        content_row = QHBoxLayout()
        content_row.setSpacing(12)

        self._asset_list = QListWidget(self)
        self._asset_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._asset_list.setAccessibleName(self._config.list_accessible_name)
        self._asset_list.itemSelectionChanged.connect(self._update_button_states)
        self._asset_list.itemDoubleClicked.connect(lambda _item: self._on_add_clicked())
        self._asset_list.installEventFilter(self)
        content_row.addWidget(self._asset_list, stretch=1)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(8)

        self._add_btn = QPushButton(" Add to Chain", self)
        self._add_btn.setObjectName("SettingsPrimaryButton")
        self._add_btn.setIcon(get_icon("fa5s.plus", color="#ffffff"))
        self._add_btn.setIconSize(QSize(12, 12))
        self._add_btn.clicked.connect(self._on_add_clicked)
        btn_col.addWidget(self._add_btn)

        self._import_btn = QPushButton(" Import...", self)
        self._import_btn.setObjectName("SettingsButton")
        self._import_btn.setIcon(get_icon("fa5s.file-import"))
        self._import_btn.setIconSize(QSize(13, 13))
        self._import_btn.clicked.connect(self._on_import_clicked)
        btn_col.addWidget(self._import_btn)

        self._rename_btn = QPushButton(" Rename", self)
        self._rename_btn.setObjectName("SettingsButton")
        self._rename_btn.setIcon(get_icon("fa5s.edit"))
        self._rename_btn.setIconSize(QSize(13, 13))
        self._rename_btn.clicked.connect(self._on_rename_clicked)
        btn_col.addWidget(self._rename_btn)

        self._delete_btn = QPushButton(" Delete", self)
        self._delete_btn.setObjectName("SettingsButton")
        self._delete_btn.setIcon(get_icon("fa5s.trash-alt", color=get_theme_color("accent")))
        self._delete_btn.setIconSize(QSize(13, 13))
        self._delete_btn.clicked.connect(self._on_delete_clicked)
        btn_col.addWidget(self._delete_btn)

        btn_col.addStretch()
        content_row.addLayout(btn_col)
        self.body_layout.addLayout(content_row)

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:
        if (
            a0 is self._asset_list
            and isinstance(a1, QKeyEvent)
            and a1.type() == QEvent.Type.KeyPress
            and a1.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            self._on_add_clicked()
            return True
        return super().eventFilter(a0, a1)

    def _populate_list(self, select_path: Path | None = None) -> None:
        if select_path is None:
            current = self._selected_entry()
            if current is not None:
                select_path = current.path

        self._asset_list.blockSignals(True)
        self._asset_list.clear()

        entries = self._config.list_entries()
        target_row = 0 if entries else -1
        resolved_select = select_path.resolve() if select_path is not None else None

        for idx, entry in enumerate(entries):
            label = f"{entry.name} (Built-in)" if entry.is_bundled else entry.name
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            icon_color = get_theme_color("text_muted") if entry.is_bundled else get_theme_color("text_secondary")
            item.setIcon(get_icon(self._config.icon_name, color=icon_color))
            self._asset_list.addItem(item)
            if resolved_select is not None and entry.path.resolve() == resolved_select:
                target_row = idx

        if target_row >= 0:
            self._asset_list.setCurrentRow(target_row)

        self._asset_list.blockSignals(False)
        self._update_button_states()

    def _selected_entry(self) -> AssetEntry | None:
        item = self._asset_list.currentItem()
        if item is None:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def _update_button_states(self) -> None:
        entry = self._selected_entry()
        has_sel = entry is not None
        is_user_item = entry is not None and not entry.is_bundled
        self._add_btn.setEnabled(has_sel)
        self._rename_btn.setEnabled(is_user_item)
        self._delete_btn.setEnabled(is_user_item)

    def _on_add_clicked(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        self._selected_path = entry.path
        self.accept()

    def _on_import_clicked(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            self._config.import_dialog_title,
            "",
            self._config.import_file_filter,
        )
        if not chosen:
            return
        try:
            imported_path = self._config.import_asset(Path(chosen))
        except Exception as exc:
            QMessageBox.warning(
                self,
                f"Import {self._config.item_noun} Failed",
                f"Cannot import {self._config.item_noun}:\n{exc}",
            )
            return

        self._populate_list(select_path=imported_path)
        self._asset_list.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_rename_clicked(self) -> None:
        entry = self._selected_entry()
        if entry is None or entry.is_bundled:
            return

        new_name, ok = QInputDialog.getText(
            self,
            f"Rename {self._config.item_noun}",
            f"Enter new name for '{entry.name}':",
            QLineEdit.EchoMode.Normal,
            entry.name,
        )
        if not ok or not new_name.strip() or new_name.strip() == entry.name:
            return

        try:
            renamed_path = self._config.rename_asset(entry.path, new_name)
        except (FileExistsError, ValueError, PermissionError, OSError) as exc:
            QMessageBox.warning(
                self,
                f"Rename {self._config.item_noun} Failed",
                str(exc),
            )
            return

        self._populate_list(select_path=renamed_path)

    def _on_delete_clicked(self) -> None:
        entry = self._selected_entry()
        if entry is None or entry.is_bundled:
            return

        reply = QMessageBox.question(
            self,
            f"Delete {self._config.item_noun}",
            f"Are you sure you want to permanently delete '{entry.name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            self._config.delete_asset(entry.path)
        except (PermissionError, OSError) as exc:
            QMessageBox.warning(
                self,
                f"Delete {self._config.item_noun} Failed",
                str(exc),
            )
            return

        self._populate_list()
