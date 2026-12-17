"""Categorized Settings panel and dialog for the Audix application.

Organizes general settings, audio engine, global shortcuts, and storage into
four balanced tabs with QtAwesome vector icons and live configuration bindings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PyQt6.QtCore import QSize, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QCursor, QDesktopServices, QKeyEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.resource_manager import (
    MODEL_PACK_LABELS,
    ResourceCategory,
    ResourceInUseError,
    ResourceManager,
    format_bytes,
)
from ui.accessibility import announce, install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.hotkey_manager import is_valid_hotkey
from ui.theme import THEME_AUTO, THEME_DARK, THEME_LIGHT, get_icon, get_theme_color
from ui.widgets.hotkey_recorder import HotkeyRecorder
from ui.widgets.model_download_helper import ModelDownloadWorker
from ui.widgets.tab_nav_bar import TabNavBar
from ui.widgets.update_dialog import UpdateCheckWorker, UpdateDialog
from utils.constants import DEV_FALLBACK_VERSION, get_app_version


class _StorageItemRow(QFrame):
    """Focusable list row supporting Up/Down arrow navigation across sibling rows."""

    def __init__(self, siblings: list[_StorageItemRow], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._siblings = siblings
        self.setObjectName("StorageItemRow")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def keyPressEvent(self, a0: QKeyEvent | None) -> None:  # noqa: N802
        if a0 is not None and a0.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and len(self._siblings) > 1:
            try:
                idx = self._siblings.index(self)
            except ValueError:
                super().keyPressEvent(a0)
                return
            if a0.key() == Qt.Key.Key_Up and idx > 0:
                self._siblings[idx - 1].setFocus(Qt.FocusReason.TabFocusReason)
            elif a0.key() == Qt.Key.Key_Down and idx < len(self._siblings) - 1:
                self._siblings[idx + 1].setFocus(Qt.FocusReason.TabFocusReason)
            a0.accept()
            return
        super().keyPressEvent(a0)


@dataclass
class _ModelRowWidgets:
    pack_id: str
    display_name: str
    row_widget: _StorageItemRow
    status_label: QLabel
    progress_bar: QProgressBar
    action_btn: QPushButton
    is_installed: bool = False
    worker: ModelDownloadWorker | None = None


@dataclass
class _StorageRowWidgets:
    category: ResourceCategory
    display_name: str
    row_widget: _StorageItemRow
    size_label: QLabel
    delete_btn: QPushButton


_RESTART_REQUIRED_PATHS: frozenset[str] = frozenset(
    {
        "audio.resampler_converter",
        "audio.stream_latency",
    }
)


class SettingsPanel(QWidget):
    """Modern categorized Settings widget with tabbed navigation and dynamic bindings."""

    update_install_requested = pyqtSignal()

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._is_loading = False
        self._pending_changes: dict[str, Any] = {}
        self._resource_mgr = ResourceManager(config=self._bridge)
        self._storage_nav_rows: list[_StorageItemRow] = []
        self._model_rows: dict[str, _ModelRowWidgets] = {}
        self._storage_rows: dict[ResourceCategory, _StorageRowWidgets] = {}
        self._update_worker: UpdateCheckWorker | None = None

        self.setAccessibleName("Settings")

        self._setup_ui()
        self._load_from_config()
        self._refresh_storage_tab()
        self._bridge.config_changed.connect(self._on_config_changed)

    def _setup_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        # Scrollable container
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setObjectName("RackContainer")
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        container = QWidget()
        container.setObjectName("RackContainer")
        container.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(16)

        # ── Page Header ───────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        self._header_icon_lbl = QLabel()
        self._header_icon_lbl.setPixmap(
            get_icon("fa5s.cog", color=get_theme_color("accent_secondary")).pixmap(QSize(22, 22))
        )
        header_row.addWidget(self._header_icon_lbl)

        header_lbl = QLabel("Settings")
        header_lbl.setObjectName("PageTitle")
        header_row.addWidget(header_lbl)
        header_row.addStretch()

        main_layout.addLayout(header_row)

        # ── Categorized Tab Navigation & Content Pane ─────────────────
        self._tab_nav = TabNavBar(accessible_name="Settings Categories", parent=self)
        self._content_pane = QFrame()
        self._content_pane.setObjectName("TabContentPane")
        pane_layout = QVBoxLayout(self._content_pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)
        pane_layout.setSpacing(0)

        self._stack = QStackedWidget()
        pane_layout.addWidget(self._stack)

        tab_specs = [
            ("fa5s.sliders-h", "General", self._create_general_tab()),
            ("fa5s.wave-square", "Audio", self._create_audio_tab()),
            ("fa5s.keyboard", "Shortcuts", self._create_shortcuts_tab()),
            ("fa5s.hdd", "Storage", self._create_storage_tab()),
        ]
        for icon_name, title, page in tab_specs:
            self._tab_nav.add_tab(icon_name, title)
            self._stack.addWidget(page)

        self._storage_tab_index = len(tab_specs) - 1
        self._tab_nav.set_active_index(0)
        self._stack.setCurrentIndex(0)
        self._tab_nav.tab_activated.connect(self._on_tab_changed)

        main_layout.addWidget(self._tab_nav)
        main_layout.addWidget(self._content_pane)

        # ── Bottom Action Toolbar ─────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 6, 0, 0)
        btn_row.setSpacing(10)

        self._reset_btn = QPushButton(" Restore Defaults")
        self._reset_btn.setObjectName("SettingsButton")
        self._reset_btn.setIcon(get_icon("fa5s.undo-alt"))
        self._reset_btn.setIconSize(QSize(13, 13))
        self._reset_btn.setAccessibleName("Restore Defaults")
        self._reset_btn.clicked.connect(self._on_restore_defaults)
        btn_row.addWidget(self._reset_btn)

        btn_row.addStretch()

        self._discard_btn = QPushButton(" Discard")
        self._discard_btn.setObjectName("SettingsButton")
        self._discard_btn.setIcon(get_icon("fa5s.times"))
        self._discard_btn.setIconSize(QSize(13, 13))
        self._discard_btn.setAccessibleName("Discard")
        self._discard_btn.setEnabled(False)
        self._discard_btn.clicked.connect(self._on_discard_clicked)
        btn_row.addWidget(self._discard_btn)

        self._save_btn = QPushButton(" Save")
        self._save_btn.setObjectName("SettingsPrimaryButton")
        self._save_btn.setIcon(get_icon("fa5s.check", color="#ffffff"))
        self._save_btn.setIconSize(QSize(13, 13))
        self._save_btn.setAccessibleName("Save")
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._on_save_clicked)
        btn_row.addWidget(self._save_btn)

        main_layout.addLayout(btn_row)

        main_layout.addStretch()
        scroll.setWidget(container)
        outer_layout.addWidget(scroll)

    # ── Tab 1: General ────────────────────────────────────────────────

    def _create_general_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # Appearance Group
        theme_group = QGroupBox("Appearance")
        theme_lay = QFormLayout(theme_group)
        theme_lay.setContentsMargins(14, 14, 14, 14)
        theme_lay.setSpacing(10)

        self._theme_combo = QComboBox()
        self._theme_combo.setAccessibleName("Theme Mode")
        install_combo_navigation_filter(self._theme_combo)
        self._theme_combo.addItem("Auto (Sync with OS, Default)", THEME_AUTO)
        self._theme_combo.addItem("Dark Mode", THEME_DARK)
        self._theme_combo.addItem("Light Mode", THEME_LIGHT)
        self._theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        theme_lay.addRow("Theme Mode:", self._theme_combo)

        layout.addWidget(theme_group)

        # Window & Tray Group
        tray_group = QGroupBox("Window & Tray")
        tray_lay = QVBoxLayout(tray_group)
        tray_lay.setContentsMargins(14, 14, 14, 14)
        tray_lay.setSpacing(10)

        self._close_to_tray_cb = QCheckBox("Minimize to system tray when closing window (X)")
        self._close_to_tray_cb.setAccessibleName("Close to System Tray")
        self._close_to_tray_cb.toggled.connect(self._on_close_to_tray_toggled)
        tray_lay.addWidget(self._close_to_tray_cb)

        app_name = str(self._bridge.get("application", "name"))
        self._start_minimized_cb = QCheckBox(f"Start {app_name} minimized to system tray on launch")
        self._start_minimized_cb.setAccessibleName("Start Minimized")
        self._start_minimized_cb.toggled.connect(self._on_start_minimized_toggled)
        tray_lay.addWidget(self._start_minimized_cb)

        layout.addWidget(tray_group)

        # Notifications Group
        notif_group = QGroupBox("Notifications")
        notif_lay = QVBoxLayout(notif_group)
        notif_lay.setContentsMargins(14, 14, 14, 14)
        notif_lay.setSpacing(10)

        self._notif_tray_cb = QCheckBox("Show balloon notification when minimizing to system tray")
        self._notif_tray_cb.setAccessibleName("Tray Minimize Notification")
        self._notif_tray_cb.toggled.connect(self._on_notif_tray_toggled)
        notif_lay.addWidget(self._notif_tray_cb)

        self._notif_mic_cb = QCheckBox("Show balloon notification when toggling microphone mute")
        self._notif_mic_cb.setAccessibleName("Microphone Mute Notification")
        self._notif_mic_cb.toggled.connect(self._on_notif_mic_toggled)
        notif_lay.addWidget(self._notif_mic_cb)

        layout.addWidget(notif_group)

        # Updates Group
        updates_group = QGroupBox("Updates")
        updates_lay = QVBoxLayout(updates_group)
        updates_lay.setContentsMargins(14, 14, 14, 14)
        updates_lay.setSpacing(10)

        self._check_updates_cb = QCheckBox("Automatically check for updates on launch")
        self._check_updates_cb.setAccessibleName("Check for Updates Automatically")
        self._check_updates_cb.toggled.connect(self._on_check_updates_toggled)
        updates_lay.addWidget(self._check_updates_cb)

        update_row = QHBoxLayout()
        update_row.setSpacing(10)

        current_ver = get_app_version()
        ver_display = f"v{current_ver}" if current_ver != DEV_FALLBACK_VERSION else "Dev (untagged)"
        version_lbl = QLabel(f"Current Version: {ver_display}")
        version_lbl.setObjectName("SettingsHintText")
        version_lbl.setAccessibleName(f"Current Version {ver_display}")
        update_row.addWidget(version_lbl)
        update_row.addStretch()

        self._check_updates_btn = QPushButton(" Check for Updates")
        self._check_updates_btn.setObjectName("SettingsButton")
        self._check_updates_btn.setIcon(get_icon("fa5s.sync-alt"))
        self._check_updates_btn.setIconSize(QSize(13, 13))
        self._check_updates_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._check_updates_btn.setAccessibleName("Check for Updates")
        self._check_updates_btn.clicked.connect(self._on_check_updates_clicked)
        update_row.addWidget(self._check_updates_btn)

        updates_lay.addLayout(update_row)
        layout.addWidget(updates_group)

        layout.addStretch()
        return tab

    # ── Tab 2: Audio ──────────────────────────────────────────────────

    def _create_audio_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # Audio Engine Group
        buffer_group = QGroupBox("Audio Engine")
        buffer_lay = QFormLayout(buffer_group)
        buffer_lay.setContentsMargins(14, 14, 14, 14)
        buffer_lay.setSpacing(10)

        self._stream_latency_combo = QComboBox()
        self._stream_latency_combo.setAccessibleName("Stream Latency Mode")
        install_combo_navigation_filter(self._stream_latency_combo)
        self._stream_latency_combo.addItem("Low Latency (Interactive, default)", "low")
        self._stream_latency_combo.addItem("High Latency (Safe / High Buffer)", "high")
        self._stream_latency_combo.currentIndexChanged.connect(self._on_stream_latency_changed)
        buffer_lay.addRow("Hardware Latency Target:", self._stream_latency_combo)

        self._resampler_combo = QComboBox()
        self._resampler_combo.setAccessibleName("Resampling Quality Mode")
        install_combo_navigation_filter(self._resampler_combo)
        self._resampler_combo.addItem("Sinc Fastest (Balanced, recommended)", "sinc_fastest")
        self._resampler_combo.addItem("Sinc Medium (High quality)", "sinc_medium")
        self._resampler_combo.addItem("Sinc Best (Mastering quality, higher CPU)", "sinc_best")
        self._resampler_combo.addItem("Linear Interpolation (Ultra-low CPU)", "linear")
        self._resampler_combo.addItem("Zero Order Hold (Minimal)", "zero_order_hold")
        self._resampler_combo.currentIndexChanged.connect(self._on_resampler_changed)
        buffer_lay.addRow("Resampling Algorithm:", self._resampler_combo)

        layout.addWidget(buffer_group)

        # Engine Architecture Info Box
        info_frame = QFrame()
        info_frame.setObjectName("SettingsInfoFrame")
        info_layout = QHBoxLayout(info_frame)
        info_layout.setContentsMargins(10, 8, 10, 8)
        info_layout.setSpacing(8)

        self._bolt_icon = QLabel()
        self._bolt_icon.setPixmap(get_icon("fa5s.bolt", color=get_theme_color("accent")).pixmap(QSize(14, 14)))
        info_layout.addWidget(self._bolt_icon)

        info_text = QLabel(
            "<b>DSP Pipeline:</b> 48 kHz · 32-bit Float · 10 ms fixed frames.<br>"
            "Changes to hardware latency target or resampling algorithm apply after restarting the audio engine."
        )
        info_text.setObjectName("SettingsInfoText")
        info_text.setWordWrap(True)
        info_layout.addWidget(info_text, stretch=1)
        layout.addWidget(info_frame)

        layout.addStretch()
        return tab

    # ── Tab 3: Shortcuts ──────────────────────────────────────────────

    def _create_shortcuts_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        hk_group = QGroupBox("Global Keyboard Shortcuts")
        hk_lay = QFormLayout(hk_group)
        hk_lay.setContentsMargins(14, 14, 14, 14)
        hk_lay.setSpacing(10)

        self._hotkey_recorder = HotkeyRecorder(label_prefix="Toggle Mic Mute Shortcut", parent=self)
        self._hotkey_recorder.hotkey_changed.connect(self._on_hotkey_changed)
        hk_lay.addRow("Toggle Mic Mute:", self._hotkey_recorder)

        layout.addWidget(hk_group)

        hint_frame = QFrame()
        hint_frame.setObjectName("SettingsHintFrame")
        hint_lay = QHBoxLayout(hint_frame)
        hint_lay.setContentsMargins(8, 6, 8, 6)
        hint_lay.setSpacing(8)

        self._hint_info_ic = QLabel()
        self._hint_info_ic.setPixmap(get_icon("fa5s.info-circle", color=get_theme_color("text_muted")).pixmap(QSize(14, 14)))
        hint_lay.addWidget(self._hint_info_ic)

        hint_text = QLabel("Global hotkeys work across all applications and fullscreen games.")
        hint_text.setObjectName("SettingsHintText")
        hint_text.setWordWrap(True)
        hint_lay.addWidget(hint_text, stretch=1)
        layout.addWidget(hint_frame)

        layout.addStretch()
        return tab

    # ── Tab 4: Storage ────────────────────────────────────────────────

    def _create_storage_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # AI Models Group
        models_group = QGroupBox("AI Models")
        models_lay = QVBoxLayout(models_group)
        models_lay.setContentsMargins(14, 14, 14, 14)
        models_lay.setSpacing(10)

        for pack_id, display_name in MODEL_PACK_LABELS.items():
            row_widget = _StorageItemRow(self._storage_nav_rows, parent=models_group)
            self._storage_nav_rows.append(row_widget)
            row_col = QVBoxLayout(row_widget)
            row_col.setContentsMargins(8, 6, 8, 6)
            row_col.setSpacing(4)

            top_row = QHBoxLayout()
            top_row.setSpacing(10)

            name_lbl = QLabel(display_name)
            name_lbl.setObjectName("CardFieldLabel")
            name_lbl.setMinimumWidth(180)
            top_row.addWidget(name_lbl)

            status_lbl = QLabel("Not Downloaded")
            status_lbl.setObjectName("SettingsHintText")
            top_row.addWidget(status_lbl, stretch=1)

            action_btn = QPushButton(" Download")
            action_btn.setObjectName("SettingsButton")
            action_btn.setIcon(get_icon("fa5s.download"))
            action_btn.setIconSize(QSize(12, 12))
            action_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            action_btn.setAccessibleName(f"Download {display_name}")
            action_btn.clicked.connect(lambda _checked=False, pid=pack_id: self._on_model_action_clicked(pid))
            top_row.addWidget(action_btn)

            row_col.addLayout(top_row)

            progress = QProgressBar()
            progress.setRange(0, 100)
            progress.setValue(0)
            progress.setFixedHeight(12)
            progress.setAccessibleName(f"{display_name} Download Progress")
            progress.setVisible(False)
            row_col.addWidget(progress)

            models_lay.addWidget(row_widget)
            self._model_rows[pack_id] = _ModelRowWidgets(
                pack_id=pack_id,
                display_name=display_name,
                row_widget=row_widget,
                status_label=status_lbl,
                progress_bar=progress,
                action_btn=action_btn,
            )

        layout.addWidget(models_group)

        # User Data Group
        storage_group = QGroupBox("User Data")
        storage_lay = QVBoxLayout(storage_group)
        storage_lay.setContentsMargins(14, 14, 14, 14)
        storage_lay.setSpacing(10)

        storage_specs: tuple[tuple[ResourceCategory, str], ...] = (
            ("vst3", "VST3 Plugins"),
            ("ir_profiles", "IR Profiles"),
            ("voiceprints", "Voiceprints"),
            ("logs", "Logs"),
        )
        for category, display_name in storage_specs:
            row_widget = _StorageItemRow(self._storage_nav_rows, parent=storage_group)
            self._storage_nav_rows.append(row_widget)
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(8, 6, 8, 6)
            row.setSpacing(10)

            cat_lbl = QLabel(display_name)
            cat_lbl.setObjectName("CardFieldLabel")
            cat_lbl.setMinimumWidth(130)
            row.addWidget(cat_lbl)

            size_lbl = QLabel("0 B")
            size_lbl.setObjectName("SettingsHintText")
            row.addWidget(size_lbl, stretch=1)

            del_btn = QPushButton(" Clear")
            del_btn.setObjectName("SettingsButton")
            del_btn.setIcon(get_icon("fa5s.trash-alt"))
            del_btn.setIconSize(QSize(12, 12))
            del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            del_btn.setAccessibleName(f"Clear {display_name}")
            del_btn.clicked.connect(
                lambda _checked=False, c=category: self._on_storage_delete_clicked(c)  # pyright: ignore[reportArgumentType]
            )
            row.addWidget(del_btn)

            storage_lay.addWidget(row_widget)
            self._storage_rows[category] = _StorageRowWidgets(
                category=category,
                display_name=display_name,
                row_widget=row_widget,
                size_label=size_lbl,
                delete_btn=del_btn,
            )

        open_row = QHBoxLayout()
        open_row.setContentsMargins(0, 4, 0, 0)
        open_row.addStretch()

        self._open_data_btn = QPushButton(" Open Data Folder")
        self._open_data_btn.setObjectName("SettingsButton")
        self._open_data_btn.setIcon(get_icon("fa5s.folder-open"))
        self._open_data_btn.setIconSize(QSize(12, 12))
        self._open_data_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._open_data_btn.setAccessibleName("Open Data Folder")
        self._open_data_btn.clicked.connect(self._on_open_data_dir)
        open_row.addWidget(self._open_data_btn)

        storage_lay.addLayout(open_row)

        layout.addWidget(storage_group)
        layout.addStretch()
        return tab

    def _on_tab_changed(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        if index == self._storage_tab_index:
            self._refresh_storage_tab()

    def _refresh_storage_tab(self) -> None:
        for pack in self._resource_mgr.list_model_packs():
            row = self._model_rows.get(pack.pack_id)
            if row is None:
                continue
            row.is_installed = pack.installed
            is_downloading = row.worker is not None and row.worker.isRunning()
            status_text = f"Installed ({format_bytes(pack.size_bytes)})" if pack.installed else "Not Downloaded"
            row.status_label.setText(status_text)

            if is_downloading:
                row.action_btn.setText(" Cancel")
                row.action_btn.setIcon(get_icon("fa5s.times"))
                row.action_btn.setAccessibleName(f"Cancel {row.display_name} Download")
                row.row_widget.setAccessibleName(f"{row.display_name} — Downloading")
            elif pack.installed:
                row.action_btn.setText(" Delete")
                row.action_btn.setIcon(get_icon("fa5s.trash-alt"))
                row.action_btn.setAccessibleName(f"Delete {row.display_name}")
                row.action_btn.setEnabled(True)
                row.row_widget.setAccessibleName(f"{row.display_name} — {status_text}")
            else:
                row.action_btn.setText(" Download")
                row.action_btn.setIcon(get_icon("fa5s.download"))
                row.action_btn.setAccessibleName(f"Download {row.display_name}")
                row.action_btn.setEnabled(True)
                row.row_widget.setAccessibleName(f"{row.display_name} — {status_text}")

        for category, row in self._storage_rows.items():
            items = self._resource_mgr.list_resources(category)
            total_bytes = sum(item.size_bytes for item in items)
            has_deletable = any(item.deletable for item in items)
            if category == "logs":
                deletable_bytes = sum(item.size_bytes for item in items if item.deletable)
                summary = f"{format_bytes(total_bytes)} ({format_bytes(deletable_bytes)} clearable)"
            else:
                summary = f"{format_bytes(total_bytes)} ({len(items)} items)"
            row.size_label.setText(summary)
            row.delete_btn.setEnabled(has_deletable)
            row.row_widget.setAccessibleName(f"{row.display_name} — {summary}")

    def _on_model_action_clicked(self, pack_id: str) -> None:
        row = self._model_rows.get(pack_id)
        if row is None:
            return
        if row.worker is not None and row.worker.isRunning():
            row.action_btn.setEnabled(False)
            row.worker.cancel()
            announce(f"Cancelling {row.display_name} download")
            return
        if row.is_installed:
            self._on_model_delete_clicked(pack_id)
            return

        worker = ModelDownloadWorker(pack_id, resource_manager=self._resource_mgr, parent=self)
        row.worker = worker
        worker.progress.connect(lambda done, total, pid=pack_id: self._on_model_download_progress(pid, done, total))
        worker.succeeded.connect(self._on_model_download_succeeded)
        worker.cancelled.connect(self._on_model_download_cancelled)
        worker.failed.connect(self._on_model_download_failed)

        row.progress_bar.setRange(0, 0)
        row.progress_bar.setVisible(True)
        row.action_btn.setText(" Cancel")
        row.action_btn.setIcon(get_icon("fa5s.times"))
        row.action_btn.setAccessibleName(f"Cancel {row.display_name} Download")
        row.row_widget.setAccessibleName(f"{row.display_name} — Downloading")
        announce(f"Downloading {row.display_name}")
        worker.start()

    def _on_model_download_progress(self, pack_id: str, downloaded: int, total: int) -> None:
        row = self._model_rows.get(pack_id)
        if row is None:
            return
        if total > 0:
            pct = min(100, int((downloaded * 100) / total))
            row.progress_bar.setRange(0, 100)
            row.progress_bar.setValue(pct)
            row.row_widget.setAccessibleName(f"{row.display_name} — Downloading {pct}%")
        else:
            row.progress_bar.setRange(0, 0)
            row.row_widget.setAccessibleName(f"{row.display_name} — Downloading")

    def _on_model_download_succeeded(self, pack_id: str) -> None:
        row = self._model_rows.get(pack_id)
        if row is not None:
            row.progress_bar.setVisible(False)
            row.progress_bar.setRange(0, 100)
            row.progress_bar.setValue(0)
            row.worker = None
            announce(f"{row.display_name} downloaded successfully")
        self._refresh_storage_tab()

    def _on_model_download_cancelled(self, pack_id: str) -> None:
        row = self._model_rows.get(pack_id)
        if row is not None:
            row.progress_bar.setVisible(False)
            row.progress_bar.setRange(0, 100)
            row.progress_bar.setValue(0)
            row.worker = None
            announce(f"{row.display_name} download cancelled")
        self._refresh_storage_tab()

    def _on_model_download_failed(self, pack_id: str, error_msg: str) -> None:
        row = self._model_rows.get(pack_id)
        title = row.display_name if row is not None else pack_id
        if row is not None:
            row.progress_bar.setVisible(False)
            row.progress_bar.setRange(0, 100)
            row.progress_bar.setValue(0)
            row.worker = None
        self._refresh_storage_tab()
        announce(f"{title} download failed")
        QMessageBox.warning(self, "Download Failed", f"Failed to download {title}:\n{error_msg}")

    def _on_model_delete_clicked(self, pack_id: str) -> None:
        row = self._model_rows.get(pack_id)
        display_name = row.display_name if row is not None else pack_id
        reply = QMessageBox.question(
            self,
            "Delete Model Pack",
            f"Are you sure you want to delete {display_name} from user storage?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            self._resource_mgr.delete_resource("models", pack_id)
        except ResourceInUseError as exc:
            QMessageBox.warning(self, "Resource In Use", str(exc))
            return
        except Exception as exc:
            QMessageBox.warning(self, "Delete Failed", f"Could not delete {display_name}:\n{exc}")
            return
        self._refresh_storage_tab()
        announce(f"Deleted {display_name}")

    def _on_storage_delete_clicked(self, category: ResourceCategory) -> None:
        row = self._storage_rows[category]
        extra = " (active log files will be preserved)" if category == "logs" else ""
        reply = QMessageBox.question(
            self,
            f"Delete {row.display_name}",
            f"Are you sure you want to clear {row.display_name}{extra}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            deleted_count, freed_bytes = self._resource_mgr.clear_category(category)
        except ResourceInUseError as exc:
            QMessageBox.warning(self, "Resource In Use", str(exc))
            return
        except Exception as exc:
            QMessageBox.warning(self, "Delete Failed", f"Could not clear {row.display_name}:\n{exc}")
            return
        if category == "voiceprints" and deleted_count > 0:
            self._bridge.notify_voiceprint_profiles_changed()
        self._refresh_storage_tab()
        announce(f"Cleared {deleted_count} items ({format_bytes(freed_bytes)}) from {row.display_name}")

    def cleanup(self) -> None:
        """Cancel and wait on any background download or update workers before shutdown."""
        for row in self._model_rows.values():
            if row.worker is not None and row.worker.isRunning():
                row.worker.cancel()
                row.worker.wait(1500)
        if self._update_worker is not None and self._update_worker.isRunning():
            self._update_worker.wait(1500)

    def closeEvent(self, a0: QCloseEvent | None) -> None:  # noqa: N802
        self.cleanup()
        super().closeEvent(a0)

    # ── Population & Data Binding ─────────────────────────────────────

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: Any) -> None:
        idx = combo.findData(value)
        if idx >= 0 and combo.currentIndex() != idx:
            combo.setCurrentIndex(idx)

    def _sync_control(self, path: str, value: Any) -> None:
        """Apply a persisted config value to the corresponding Settings control."""
        if path == "audio.resampler_converter":
            self._select_combo_data(self._resampler_combo, str(value))
        elif path == "audio.stream_latency":
            self._select_combo_data(self._stream_latency_combo, str(value))
        elif path == "ui.theme":
            self._select_combo_data(self._theme_combo, str(value).lower())
        elif path == "ui.close_to_tray":
            self._close_to_tray_cb.setChecked(bool(value))
        elif path == "ui.start_minimized_to_tray":
            self._start_minimized_cb.setChecked(bool(value))
        elif path == "ui.notifications.tray_minimize":
            self._notif_tray_cb.setChecked(bool(value))
        elif path == "ui.notifications.mic_mute_toggle":
            self._notif_mic_cb.setChecked(bool(value))
        elif path == "ui.check_for_updates":
            self._check_updates_cb.setChecked(bool(value))
        elif path == "ui.mute_hotkey":
            self._hotkey_recorder.set_hotkey(str(value))

    def _load_from_config(self) -> None:
        """Load current settings into the dialog controls without triggering write signals."""
        self._is_loading = True
        try:
            self._pending_changes.clear()
            self._update_dirty_ui()

            self._sync_control("audio.resampler_converter", self._bridge.get("audio", "resampler_converter"))
            self._sync_control("audio.stream_latency", self._bridge.get("audio", "stream_latency"))
            self._sync_control("ui.theme", self._bridge.get("ui", "theme"))
            self._sync_control("ui.close_to_tray", self._bridge.get("ui", "close_to_tray"))
            self._sync_control("ui.start_minimized_to_tray", self._bridge.get("ui", "start_minimized_to_tray"))
            self._sync_control("ui.notifications.tray_minimize", self._bridge.get("ui", "notifications", "tray_minimize"))
            self._sync_control("ui.notifications.mic_mute_toggle", self._bridge.get("ui", "notifications", "mic_mute_toggle"))
            self._sync_control("ui.check_for_updates", self._bridge.get("ui", "check_for_updates"))
            self._sync_control("ui.mute_hotkey", self._bridge.get("ui", "mute_hotkey"))
        finally:
            self._is_loading = False

    # ── Change Tracking & Save / Discard ──────────────────────────────

    def _mark_dirty(self, path: str, new_val: Any, orig_val: Any) -> None:
        """Track staged changes comparing with persisted configuration values."""
        if self._is_loading:
            return
        if new_val == orig_val:
            self._pending_changes.pop(path, None)
        else:
            self._pending_changes[path] = new_val
        self._update_dirty_ui()

    def _update_dirty_ui(self) -> None:
        """Enable or disable Save and Discard buttons based on staged changes."""
        has_changes = bool(self._pending_changes)
        self._save_btn.setEnabled(has_changes)
        self._discard_btn.setEnabled(has_changes)

    def _on_save_clicked(self) -> None:
        """Validate and apply all pending changes to the live config bridge."""
        if not self._pending_changes:
            return
        if "ui.mute_hotkey" in self._pending_changes:
            candidate = str(self._pending_changes["ui.mute_hotkey"])
            if not is_valid_hotkey(candidate):
                QMessageBox.warning(
                    self,
                    "Invalid Shortcut",
                    f"'{candidate}' is not a valid hotkey combination.\n\n"
                    "Use modifier+key syntax such as 'ctrl+shift+alt+m', or leave empty to disable.",
                )
                return

        changes_to_apply = dict(self._pending_changes)
        self._pending_changes.clear()
        self._update_dirty_ui()

        for path, val in changes_to_apply.items():
            self._bridge.set(path, val)

        if any(path in _RESTART_REQUIRED_PATHS for path in changes_to_apply):
            announce("Settings saved. Restart the audio engine for buffer or driver changes to take effect.")
        else:
            announce("Settings saved successfully")

    def _on_discard_clicked(self) -> None:
        """Revert all uncommitted controls back to persisted config values."""
        if not self._pending_changes:
            return
        self._pending_changes.clear()
        self._load_from_config()
        announce("Settings changes discarded")

    # ── Signal Handlers ───────────────────────────────────────────────

    def _on_resampler_changed(self) -> None:
        orig = str(self._bridge.get("audio", "resampler_converter"))
        val = self._resampler_combo.currentData()
        if val is not None:
            self._mark_dirty("audio.resampler_converter", str(val), orig)

    def _on_stream_latency_changed(self) -> None:
        orig = str(self._bridge.get("audio", "stream_latency"))
        val = self._stream_latency_combo.currentData()
        if val is not None:
            self._mark_dirty("audio.stream_latency", str(val), orig)

    def _on_theme_changed(self) -> None:
        orig = str(self._bridge.get("ui", "theme")).lower()
        val = self._theme_combo.currentData()
        if val is not None:
            self._mark_dirty("ui.theme", str(val), orig)

    def _on_close_to_tray_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "close_to_tray"))
        self._mark_dirty("ui.close_to_tray", bool(checked), orig)

    def _on_start_minimized_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "start_minimized_to_tray"))
        self._mark_dirty("ui.start_minimized_to_tray", bool(checked), orig)

    def _on_notif_tray_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "notifications", "tray_minimize"))
        self._mark_dirty("ui.notifications.tray_minimize", bool(checked), orig)

    def _on_notif_mic_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "notifications", "mic_mute_toggle"))
        self._mark_dirty("ui.notifications.mic_mute_toggle", bool(checked), orig)

    def _on_check_updates_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "check_for_updates"))
        self._mark_dirty("ui.check_for_updates", bool(checked), orig)

    def _on_check_updates_clicked(self) -> None:
        if self._update_worker is not None and self._update_worker.isRunning():
            return
        self._check_updates_btn.setEnabled(False)
        self._check_updates_btn.setText(" Checking...")
        announce("Checking for updates")

        worker = UpdateCheckWorker(parent=self)
        self._update_worker = worker
        worker.update_available.connect(self._on_manual_update_available)
        worker.up_to_date.connect(self._on_manual_up_to_date)
        worker.check_failed.connect(self._on_manual_update_failed)
        worker.start()

    def _reset_check_updates_btn(self) -> None:
        self._check_updates_btn.setEnabled(True)
        self._check_updates_btn.setText(" Check for Updates")
        self._update_worker = None

    def _on_manual_update_available(self, release: Any) -> None:
        self._reset_check_updates_btn()
        dialog = UpdateDialog(release, parent=self)
        dialog.install_launched.connect(self.update_install_requested.emit)
        dialog.exec()

    def _on_manual_up_to_date(self, version: str) -> None:
        self._reset_check_updates_btn()
        announce(f"Audix v{version} is up to date")
        QMessageBox.information(self, "Up to Date", f"Audix v{version} is already the latest version.")

    def _on_manual_update_failed(self, error_msg: str) -> None:
        self._reset_check_updates_btn()
        announce("Update check failed")
        QMessageBox.warning(self, "Update Check Failed", f"Could not check for updates:\n\n{error_msg}")

    def _on_hotkey_changed(self, text: str) -> None:
        orig = str(self._bridge.get("ui", "mute_hotkey")).strip().lower()
        clean = text.strip().lower()
        self._mark_dirty("ui.mute_hotkey", clean, orig)

    def _on_restore_defaults(self) -> None:
        reply = QMessageBox.question(
            self,
            "Restore Defaults",
            "Are you sure you want to restore all settings to factory defaults?\n\n"
            "This will reset all buses, selected audio devices, DSP filter chains, "
            "routing, and application settings. Saved presets, downloaded AI models, "
            "IR profiles, and voiceprints will remain on disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._pending_changes.clear()
            self._bridge.factory_reset()
            announce("Settings restored to factory defaults")

    def _on_open_data_dir(self) -> None:
        data_dir = self._bridge.config_path.parent
        data_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_dir)))

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            self._load_from_config()
            return
        if path not in self._pending_changes:
            self._is_loading = True
            try:
                self._sync_control(path, value)
            finally:
                self._is_loading = False

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Update icons and child elements on theme switch."""
        self._header_icon_lbl.setPixmap(
            get_icon("fa5s.cog", color=get_theme_color("accent_secondary", theme_mode=theme_mode)).pixmap(QSize(22, 22))
        )
        self._bolt_icon.setPixmap(
            get_icon("fa5s.bolt", color=get_theme_color("accent", theme_mode=theme_mode)).pixmap(QSize(14, 14))
        )
        self._tab_nav.update_theme(theme_mode)
        self._hotkey_recorder.update_theme(theme_mode)
        self._reset_btn.setIcon(get_icon("fa5s.undo-alt", theme_mode=theme_mode))
        self._discard_btn.setIcon(get_icon("fa5s.times", theme_mode=theme_mode))
        self._open_data_btn.setIcon(get_icon("fa5s.folder-open", theme_mode=theme_mode))
        self._check_updates_btn.setIcon(get_icon("fa5s.sync-alt", theme_mode=theme_mode))
        for model_row in self._model_rows.values():
            is_downloading = model_row.worker is not None and model_row.worker.isRunning()
            if is_downloading:
                icon_name = "fa5s.times"
            elif model_row.is_installed:
                icon_name = "fa5s.trash-alt"
            else:
                icon_name = "fa5s.download"
            model_row.action_btn.setIcon(get_icon(icon_name, theme_mode=theme_mode))
        for storage_row in self._storage_rows.values():
            storage_row.delete_btn.setIcon(get_icon("fa5s.trash-alt", theme_mode=theme_mode))
        muted_col = get_theme_color("text_muted", theme_mode=theme_mode)
        self._hint_info_ic.setPixmap(get_icon("fa5s.info-circle", color=muted_col).pixmap(QSize(14, 14)))
