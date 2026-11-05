"""App Audio tab for Auxiliary Inputs panel."""
from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.background_audio import BackgroundAudioController
from ui.accessibility import FocusContainerMixin
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color


class AppAudioTab(QWidget, FocusContainerMixin):
    """Tab for configuring live application audio capture (WASAPI Process Loopback)."""

    def __init__(
        self,
        bridge: ConfigBridge,
        controller: BackgroundAudioController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._controller = controller
        self._known_processes: list[dict[str, Any]] = []

        self._setup_ui()

        # Connect signals
        self._bridge.config_changed.connect(self._on_config_changed)
        self._bridge.app_audio_processes_updated.connect(self._on_processes_updated)

        # Initial population of running audio processes
        if self._controller.app_source.is_supported:
            self._bridge.refresh_app_audio_processes()
        else:
            self._set_unsupported_state()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(12)

        # ── Main Settings Card ─────────────────────────────────────────
        card = QFrame()
        card.setObjectName("FilterCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 16, 20, 16)
        card_layout.setSpacing(14)

        # Row 1: Target Application Selection
        app_header = QLabel("TARGET APPLICATION")
        app_header.setObjectName("SectionHeaderLabel")
        card_layout.addWidget(app_header)

        app_row = QHBoxLayout()
        app_row.setSpacing(10)

        self._app_combo = QComboBox()
        self._app_combo.setObjectName("SettingsComboBox")
        self._app_combo.setAccessibleName("Target Application")
        self._app_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._app_combo.currentIndexChanged.connect(self._on_app_selected)
        app_row.addWidget(self._app_combo, stretch=1)

        self._refresh_btn = QPushButton(" Refresh")
        self._refresh_btn.setObjectName("SettingsButton")
        self._refresh_btn.setIcon(get_icon("fa5s.sync-alt"))
        self._refresh_btn.setIconSize(QSize(13, 13))
        self._refresh_btn.setAccessibleName("Refresh Applications")
        self._refresh_btn.clicked.connect(self._on_refresh_clicked)
        app_row.addWidget(self._refresh_btn)

        card_layout.addLayout(app_row)

        # Divider line
        div1 = QFrame()
        div1.setFrameShape(QFrame.Shape.HLine)
        div1.setObjectName("SectionDivider")
        card_layout.addWidget(div1)

        # Row 2: Status Indicator
        status_header = QLabel("CAPTURE STATUS")
        status_header.setObjectName("SectionHeaderLabel")
        card_layout.addWidget(status_header)

        status_row = QHBoxLayout()
        status_row.setSpacing(12)

        self._status_badge = QLabel("Idle")
        self._status_badge.setObjectName("StatusBadge")
        self._status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_badge.setMinimumSize(90, 26)
        status_row.addWidget(self._status_badge)

        self._status_detail = QLabel("No application selected")
        self._status_detail.setObjectName("TrackMetaLabel")
        self._status_detail.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        status_row.addWidget(self._status_detail, stretch=1)

        card_layout.addLayout(status_row)

        # Divider line
        div2 = QFrame()
        div2.setFrameShape(QFrame.Shape.HLine)
        div2.setObjectName("SectionDivider")
        card_layout.addWidget(div2)

        # Row 3: Architectural Hint
        hint_row = QHBoxLayout()
        hint_row.setSpacing(8)

        self._hint_icon = QLabel()
        self._hint_icon.setPixmap(get_icon("fa5s.info-circle").pixmap(QSize(14, 14)))
        hint_row.addWidget(self._hint_icon)

        hint_lbl = QLabel(
            "Captures entire process tree (Chromium and Electron applications like Discord, Chrome, and Spotify are supported)."
        )
        hint_lbl.setObjectName("TrackMetaLabel")
        hint_lbl.setWordWrap(True)
        hint_row.addWidget(hint_lbl, stretch=1)

        card_layout.addLayout(hint_row)

        layout.addWidget(card)
        layout.addStretch(1)

        self._update_badge_style("idle")
        self.set_focus_root_layout(layout)
        self._sync_tab_focus()

    def _sync_tab_focus(self) -> None:
        """Chain Tab order across App Audio controls."""
        self.sync_dynamic_focus_chain(
            self._app_combo,
            self._refresh_btn,
        )

    def _set_unsupported_state(self) -> None:
        """Disable controls and display diagnostic reason when platform loopback is unavailable."""
        self._app_combo.clear()
        self._app_combo.addItem("App Audio capture unsupported")
        self._app_combo.setEnabled(False)
        self._refresh_btn.setEnabled(False)
        reason = self._controller.app_source.unsupported_reason
        self._status_detail.setText(reason)
        self._update_badge_style("unsupported")

    def _update_badge_style(self, status: str) -> None:
        """Update badge appearance using active theme tokens."""
        norm = status.lower().replace("_", " ").strip()
        bg_col = get_theme_color("bg_button") or "#21262d"
        text_col = get_theme_color("text_secondary") or "#8b949e"
        border_col = get_theme_color("border") or "#30363d"

        if norm == "capturing":
            bg_col = get_theme_color("toggle_on") or "#2ea043"
            text_col = "#ffffff"
            border_col = bg_col
            self._status_badge.setText("Capturing")
        elif norm == "app closed":
            bg_col = "#855800"
            text_col = "#ffdf5d"
            border_col = "#9e6a03"
            self._status_badge.setText("App Closed")
        elif norm in ("unsupported", "error"):
            bg_col = get_theme_color("bg_stop_btn") or "#da3633"
            text_col = "#ffffff"
            border_col = bg_col
            self._status_badge.setText("Unsupported" if norm == "unsupported" else "Error")
        else:  # idle
            self._status_badge.setText("Idle")

        self._status_badge.setStyleSheet(
            f"""
            QLabel#StatusBadge {{
                background-color: {bg_col};
                color: {text_col};
                border: 1px solid {border_col};
                border-radius: 4px;
                font-weight: 600;
                font-size: 11px;
                padding: 3px 8px;
            }}
            """
        )

    # -- User Interactions -------------------------------------------------

    def _on_refresh_clicked(self) -> None:
        self._bridge.refresh_app_audio_processes()

    def _on_app_selected(self, index: int) -> None:
        if index < 0 or index >= self._app_combo.count():
            return
        proc_name = str(self._app_combo.itemData(index) or "").strip()
        current_cfg = str(self._bridge.get("background_audio", "app_audio", "process_name") or "").strip()
        if proc_name and proc_name != current_cfg:
            self._bridge.set("background_audio.app_audio.process_name", proc_name)

    # -- Signal Handlers ---------------------------------------------------

    def _on_processes_updated(self, procs: Any) -> None:
        """Handle worker callback with fresh process enumeration list."""
        if not isinstance(procs, list):
            return

        self._known_processes = procs
        current_proc = str(self._bridge.get("background_audio", "app_audio", "process_name") or "").strip()

        self._app_combo.blockSignals(True)
        self._app_combo.clear()

        selected_idx = -1
        if not procs:
            self._app_combo.addItem("(No running audio applications detected)", "")
        else:
            for i, p in enumerate(procs):
                name = p.get("name", "")
                pid = p.get("pid", 0)
                display_text = f"{name}  (PID {pid})"
                self._app_combo.addItem(display_text, name)
                if current_proc and name.lower() == current_proc.lower():
                    selected_idx = i

        if current_proc and selected_idx == -1 and procs:
            # Configured process is not actively producing audio, but keep it in combo
            self._app_combo.addItem(f"{current_proc}  (Not active)", current_proc)
            selected_idx = self._app_combo.count() - 1

        if selected_idx >= 0:
            self._app_combo.setCurrentIndex(selected_idx)

        self._app_combo.blockSignals(False)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "background_audio.app_audio.process_name":
            target = str(value or "").strip().lower()
            self._app_combo.blockSignals(True)
            for i in range(self._app_combo.count()):
                data = str(self._app_combo.itemData(i) or "").strip().lower()
                if data == target:
                    self._app_combo.setCurrentIndex(i)
                    break
            self._app_combo.blockSignals(False)

    # -- UI Refresh & Timer Tick --------------------------------------------

    def on_tick(self) -> None:
        """Periodic tick updating status badge and detail message."""
        if not self._controller.app_source.is_supported:
            return

        status = self._controller.app_source.status
        msg = self._controller.app_source.status_message
        self._update_badge_style(status)
        if self._status_detail.text() != msg:
            self._status_detail.setText(msg)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh icons and theme styling."""
        self._refresh_btn.setIcon(get_icon("fa5s.sync-alt", theme_mode=theme_mode))
        self._hint_icon.setPixmap(get_icon("fa5s.info-circle", theme_mode=theme_mode).pixmap(QSize(14, 14)))
        self._update_badge_style(self._controller.app_source.status)
