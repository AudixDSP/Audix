"""Impulse Response (IR) Convolution UI card with standard keyboard navigation and accessibility."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QFileSystemWatcher, QSize, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from dsp.filters.ir_convolution import (
    get_ir_profiles_dir,
    get_user_ir_profiles_dir,
    list_available_ir_profiles,
    resolve_ir_path,
    validate_ir_file,
)
from ui.accessibility import install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_filter_card import BaseFilterCard


class IRConvolutionCard(BaseFilterCard):
    """Impulse Response Convolution filter card with profile selector and Dry/Wet mix slider."""

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(
            bridge,
            "IR Convolution",
            "dsp.ir_convolution",
            description="Impulse response acoustic simulation",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="dsp.ir_convolution.enabled",
        )

        self._updating_controls = False

        # ── Profile Selection & Custom WAV Loader ─────────────────────
        profile_row = QHBoxLayout()
        profile_row.setContentsMargins(0, 2, 0, 4)
        profile_row.setSpacing(8)

        self._profile_label = QLabel("Profile:")
        self._profile_label.setObjectName("CardFieldLabel")
        self._profile_label.setFixedWidth(52)
        profile_row.addWidget(self._profile_label)

        self._profile_combo = QComboBox(self._body)
        self._profile_combo.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._profile_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._profile_combo.setAccessibleName("IR Profile")
        install_combo_navigation_filter(self._profile_combo)
        profile_row.addWidget(self._profile_combo)

        self._manage_btn = QPushButton(" Manage IRC", self._body)
        self._manage_btn.setObjectName("SettingsButton")
        self._manage_btn.setIcon(get_icon("fa5s.cog", color=get_theme_color("text_muted")))
        self._manage_btn.setIconSize(QSize(13, 13))
        self._manage_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._manage_btn.setAccessibleName("Manage IRC")
        profile_row.addWidget(self._manage_btn)

        self._body_layout.addLayout(profile_row)

        self._status_label = QLabel(self._body)
        self._status_label.setObjectName("CardStatusLabel")
        self._status_label.setVisible(False)
        self._body_layout.addWidget(self._status_label)

        # ── Mix Slider (Dry / Wet 0% - 100%) ───────────────────────────
        # Dynamically fetch backend/core configured default via bridge
        current_mix = float(self._bridge.get("dsp", "ir_convolution", "mix", default=0.25))
        self._mix_slider = self._add_slider(
            "Mix",
            "mix",
            0.0,
            1.0,
            default=current_mix,
            step=0.01,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )

        # Sequential tab order matching project conventions (e.g. RNNoiseCard)
        QWidget.setTabOrder(self._toggle, self._profile_combo)
        QWidget.setTabOrder(self._profile_combo, self._manage_btn)
        QWidget.setTabOrder(self._manage_btn, self._mix_slider.slider_widget)

        # ── Wiring ────────────────────────────────────────────────────
        self._profile_combo.currentIndexChanged.connect(self._on_combo_index_changed)
        self._manage_btn.clicked.connect(self._on_manage_irc_clicked)

        # Watch assets/ir_profiles/ and user ir_profiles/ folders for live changes
        self._dir_watcher = QFileSystemWatcher(self)
        for p_dir in (get_ir_profiles_dir(), get_user_ir_profiles_dir()):
            if p_dir.is_dir():
                self._dir_watcher.addPath(os.fspath(p_dir))
        self._dir_watcher.directoryChanged.connect(self._on_profiles_dir_changed)

        self._populate_profiles()
        self._load_ir_initial_state()

    def _on_profiles_dir_changed(self, _path: str) -> None:
        """Dynamically repopulate profiles whenever files in IR profile directories change."""
        current_file = str(self._bridge.get("dsp", "ir_convolution", "ir_file", default="") or "")
        self._populate_profiles(current_file=current_file)

    def get_focusable_options(self) -> list[QWidget]:
        """Return list of child option widgets inside this card for keyboard arrow navigation."""
        options = []
        if hasattr(self, "_profile_combo") and self._profile_combo.isVisible():
            options.append(self._profile_combo)
        if hasattr(self, "_mix_slider") and self._mix_slider.isVisible():
            options.append(self._mix_slider.slider_widget)
        return options

    def _populate_profiles(self, current_file: str = "") -> None:
        """Populate the dropdown with available profiles and any active custom file."""
        self._updating_controls = True
        self._profile_combo.blockSignals(True)
        self._profile_combo.clear()

        self._profile_combo.addItem("(None)", "")

        available = list_available_ir_profiles()
        selected_idx = 0
        resolved_current = resolve_ir_path(current_file) if current_file else None

        for fname in available:
            display_name = Path(fname).stem
            resolved_fname = resolve_ir_path(fname)
            self._profile_combo.addItem(display_name, fname)

            if resolved_current and (
                resolved_fname == resolved_current
                or current_file == fname
                or current_file == display_name
            ):
                selected_idx = self._profile_combo.count() - 1

        if resolved_current and selected_idx == 0:
            # Display cleanly by file stem name without redundant "Custom:" prefix
            self._profile_combo.addItem(resolved_current.stem, os.fspath(resolved_current))
            selected_idx = self._profile_combo.count() - 1

        self._profile_combo.setCurrentIndex(selected_idx)
        self._profile_combo.blockSignals(False)
        self._updating_controls = False
        self._update_status_ui(current_file)

    def _update_status_ui(self, current_file: str) -> None:
        """Update status line and tooltip based on selected IR profile state."""
        if not hasattr(self, "_status_label"):
            return

        if not current_file:
            self._status_label.setText("No IR profile selected (bypassed)")
            self._status_label.setStyleSheet("")
            self._status_label.setVisible(True)
            self._profile_combo.setToolTip("No impulse response selected")
            return

        resolved = resolve_ir_path(current_file)
        if resolved is None or not resolved.is_file():
            self._status_label.setText("Error: IR file not found")
            self._status_label.setStyleSheet("color: #f85149; font-size: 11px;")
            self._status_label.setVisible(True)
            self._profile_combo.setToolTip(f"IR file not found: {current_file}")
            return

        valid, err_msg = validate_ir_file(resolved)
        if not valid:
            self._status_label.setText(f"Error: {err_msg}")
            self._status_label.setStyleSheet("color: #f85149; font-size: 11px;")
            self._status_label.setVisible(True)
            self._profile_combo.setToolTip(f"Invalid IR: {err_msg}")
            return

        self._status_label.setText("")
        self._status_label.setVisible(False)
        self._profile_combo.setToolTip(f"Active IR: {resolved.name}")

    def _on_combo_index_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        file_val = self._profile_combo.itemData(index) or ""
        self._bridge.set("dsp.ir_convolution.ir_file", file_val)

    def _on_manage_irc_clicked(self) -> None:
        from ui.accessibility import exec_modal_with_dimmer
        from ui.widgets.ir_dialog import IRManagerDialog

        dialog = IRManagerDialog(self._bridge, self.window())
        exec_modal_with_dimmer(dialog, self.window())
        current_file = str(self._bridge.get("dsp", "ir_convolution", "ir_file", default="") or "")
        self._populate_profiles(current_file=current_file)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)

        if path == "dsp.ir_convolution.ir_file":
            self._sync_combo_to_file(str(value or ""))
        elif path == "":
            try:
                dsp_sec = value.get("dsp", {})
                ir_sec = dsp_sec.get("ir_convolution", {})
                if "ir_file" in ir_sec:
                    self._sync_combo_to_file(str(ir_sec["ir_file"] or ""))
            except (AttributeError, TypeError):
                pass

    def _sync_combo_to_file(self, file_path: str) -> None:
        if self._updating_controls:
            return
        resolved = resolve_ir_path(file_path) if file_path else None

        for idx in range(self._profile_combo.count()):
            data = self._profile_combo.itemData(idx)
            if not data and not file_path:
                self._profile_combo.setCurrentIndex(idx)
                return
            if data and (
                data == file_path
                or (resolved and resolve_ir_path(data) == resolved)
                or Path(data).stem == file_path
            ):
                self._profile_combo.setCurrentIndex(idx)
                return

        self._populate_profiles(current_file=file_path)

    def _load_ir_initial_state(self) -> None:
        self.load_initial_state()
        ir_file = str(self._bridge.get("dsp", "ir_convolution", "ir_file", default="") or "")
        self._populate_profiles(current_file=ir_file)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Update icons and styling on theme change."""
        if hasattr(self, "_manage_btn"):
            muted_col = get_theme_color("text_muted", theme_mode=theme_mode)
            self._manage_btn.setIcon(get_icon("fa5s.cog", color=muted_col, theme_mode=theme_mode))

