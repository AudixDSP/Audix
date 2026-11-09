"""App Audio tab for Auxiliary Inputs panel."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.app_audio import AudioProcessInfo, app_id_from_process_name
from core.background_audio import BackgroundAudioController
from ui.accessibility import FocusContainerMixin
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon
from ui.widgets.auxiliary.app_audio_widgets import AppAudioTable


class AppAudioTab(QWidget, FocusContainerMixin):
    """Tab for configuring live application audio capture (WASAPI Process Loopback).

    Unified with Media Player layout:
    - Middle: stretching focusable table of audio applications (running ∪ persisted)
    - Bottom: slim status area displaying overall capture summary
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        controller: BackgroundAudioController,
        parent: QWidget | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._controller = controller
        self._watch_bridge = watch_bridge or bridge.watch_bridge
        self._known_processes: list[Any] = []

        self._setup_ui()

        # Connect signals
        self._bridge.config_changed.connect(self._on_config_changed)
        if self._watch_bridge is not None:
            self._watch_bridge.sessions_changed.connect(self._on_sessions_changed)
            if self._watch_bridge.sessions:
                self._on_processes_updated(list(self._watch_bridge.sessions.values()))

        if not self._controller.app_source.is_supported:
            self._set_unsupported_state()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(10)

        # ── 1. Middle: Stretching App Audio List ──────────────────────
        self._table = AppAudioTable(
            on_toggle_callback=self._on_app_toggle,
            on_volume_callback=self._on_app_volume,
            parent=self,
        )
        layout.addWidget(self._table, stretch=1)

        # ── 2. Bottom: Slim Status Area ───────────────────────────────
        self._status_bar = QFrame(self)
        self._status_bar.setObjectName("AuxiliaryStatusBar")
        status_layout = QHBoxLayout(self._status_bar)
        status_layout.setContentsMargins(14, 8, 14, 8)
        status_layout.setSpacing(10)

        self._status_icon = QLabel(self)
        self._status_icon.setPixmap(get_icon("fa5s.desktop").pixmap(QSize(14, 14)))
        status_layout.addWidget(self._status_icon)

        self._status_summary = QLabel("Initializing application audio capture...", self)
        self._status_summary.setObjectName("StatusSummaryLabel")
        self._status_summary.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        status_layout.addWidget(self._status_summary, stretch=1)

        layout.addWidget(self._status_bar)

        self.set_focus_root_layout(layout)
        self.sync_dynamic_focus_chain(self._table)

    def _on_sessions_changed(self, changeset: Any) -> None:
        """Triggered when running audio application sessions change."""
        if hasattr(changeset, "current"):
            current_apps = list(changeset.current.values())
        elif isinstance(changeset, list):
            current_apps = changeset
        else:
            current_apps = []
        self._on_processes_updated(current_apps)

    def _set_unsupported_state(self) -> None:
        """Disable list and display diagnostic reason when platform loopback is unavailable."""
        self._table.setEnabled(False)
        reason = self._controller.app_source.unsupported_reason
        self._status_summary.setText(f"App Audio capture unsupported: {reason}")

    # ── User Interaction Handlers ─────────────────────────────────────

    def _on_app_toggle(self, app_id: str, enabled: bool) -> None:
        """Handle individual app toggle switch change."""
        self._controller.set_app_enabled(app_id, enabled)
        if enabled and not self._controller.app_audio_enabled:
            self._bridge.set("background_audio.app_audio.enabled", True)
            self._controller.set_app_audio_enabled(True)
        self._update_status_summary()

    def _on_app_volume(self, app_id: str, volume: float) -> None:
        """Handle individual app volume slider change."""
        self._controller.set_app_volume(app_id, volume)
        self._update_status_summary()

    def _find_process_name_for_app(self, app_id: str) -> str:
        """Resolve executable name for an app ID from running apps or channel registry."""
        for p in self._known_processes:
            if isinstance(p, AudioProcessInfo):
                pname = p.process_name
            elif isinstance(p, dict):
                pname = str(p.get("process_name") or p.get("name") or "")
            else:
                pname = str(getattr(p, "process_name", "") or "")
            if app_id_from_process_name(pname) == app_id:
                return pname

        ch_status = self._controller.get_app_status(app_id)
        if ch_status and "process_name" in ch_status:
            return str(ch_status["process_name"])

        return f"{app_id}.exe"

    # ── Signal & Config Updates ───────────────────────────────────────

    def _on_processes_updated(self, procs: Any) -> None:
        """Handle worker callback with fresh process enumeration list."""
        if not isinstance(procs, list):
            return

        self._known_processes = procs
        # Reconcile controller channels off audio thread
        # UI slot only updates the presentation table;
        # BackgroundAudioController's system watch subscription is the sole reconcile entry point.
        self._sync_app_list()
        self._update_status_summary()

    def _sync_app_list(self) -> None:
        """Sync running audio applications into the table."""
        merged_by_id: dict[str, dict[str, Any]] = {}

        # Only display currently running audio apps
        for p in self._known_processes:
            if isinstance(p, AudioProcessInfo):
                pname = p.process_name.lower().strip()
                dname = p.display_name
                exe_path = p.exe_path
            elif isinstance(p, dict):
                pname = str(p.get("process_name") or p.get("name") or "").lower().strip()
                dname = str(p.get("display_name") or "")
                exe_path = str(p.get("exe_path") or "")
            else:
                pname = str(getattr(p, "process_name", "")).lower().strip()
                dname = str(getattr(p, "display_name", ""))
                exe_path = str(getattr(p, "exe_path", ""))

            if not pname:
                continue

            aid = app_id_from_process_name(pname)
            if not dname:
                stem = Path(pname).stem
                dname = stem.capitalize() if stem.islower() else stem

            # Live status and settings from controller
            ch_status = self._controller.get_app_status(aid)
            enabled = bool(ch_status.get("enabled", False)) if ch_status else False
            volume = float(ch_status.get("volume", 1.0)) if ch_status else 1.0
            status = str(ch_status.get("status", "idle")) if ch_status else "idle"
            status_msg = str(ch_status.get("status_message", "Idle")) if ch_status else "Idle"

            merged_by_id[aid] = {
                "app_id": aid,
                "process_name": pname,
                "display_name": dname,
                "exe_path": exe_path,
                "is_running": True,
                "enabled": enabled,
                "volume": volume,
                "status": status,
                "status_message": status_msg,
            }

        self._table.sync_apps(list(merged_by_id.values()))

    def _on_config_changed(self, path: str, value: Any) -> None:
        """Handle live configuration updates."""
        if path in ("background_audio.app_audio.enabled", "background_audio.app_audio.volume", ""):
            self._update_status_summary()

        elif path == "":
            # Full snapshot / factory reset
            self._sync_app_list()
            self._update_status_summary()

    # ── UI Telemetry & Timer Tick ─────────────────────────────────────

    def _update_status_summary(self) -> None:
        """Update slim status area text with overall capture telemetry."""
        if not self._controller.app_source.is_supported:
            self._set_unsupported_state()
            return

        master_enabled = self._controller.app_source.is_enabled
        capturing = self._controller.app_source.capturing_count
        enabled = self._controller.app_source.enabled_count

        if enabled == 0:
            summary_text = "No applications enabled for capture"
        else:
            app_word = "app" if enabled == 1 else "apps"
            if not master_enabled:
                summary_text = f"App Audio master disabled in footer ({enabled} {app_word} armed)"
            else:
                summary_text = f"Capturing {capturing} of {enabled} enabled {app_word}"

        if self._status_summary.text() != summary_text:
            self._status_summary.setText(summary_text)

    def on_tick(self) -> None:
        """Periodic tick (~12 fps) driving live status summary updates."""
        if self._controller.app_source.is_supported:
            self._update_status_summary()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh styling and icons across table and status bar."""
        self._status_icon.setPixmap(get_icon("fa5s.desktop", theme_mode=theme_mode).pixmap(QSize(14, 14)))
        self._table.update_theme(theme_mode=theme_mode)
        self._update_status_summary()
