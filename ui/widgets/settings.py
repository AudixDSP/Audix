"""Categorized Settings panel and dialog for the Audix application.

Organizes audio engine, appearance, system behavior, and global shortcuts into
distinct tabs with QtAwesome vector icons and live configuration bindings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PyQt6.QtCore import QSize, Qt, QUrl
from PyQt6.QtGui import QCloseEvent, QCursor, QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.device_manager import AudioDeviceManager
from core.resource_manager import (
    MODEL_PACK_LABELS,
    ResourceCategory,
    ResourceInUseError,
    ResourceManager,
    format_bytes,
)
from ui.accessibility import announce, block_wheel_scroll, install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.theme import THEME_AUTO, THEME_DARK, THEME_LIGHT, get_icon, get_theme_color
from ui.widgets.model_download_helper import ModelDownloadWorker
from utils.paths import ensure_dir


@dataclass
class _ModelRowWidgets:
    pack_id: str
    display_name: str
    status_label: QLabel
    progress_bar: QProgressBar
    download_btn: QPushButton
    delete_btn: QPushButton
    worker: ModelDownloadWorker | None = None


@dataclass
class _StorageRowWidgets:
    category: ResourceCategory
    display_name: str
    size_label: QLabel
    delete_btn: QPushButton
    open_btn: QPushButton


class SettingsPanel(QWidget):
    """Modern categorized Settings widget with tabbed navigation and dynamic bindings."""

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._dm = device_manager
        self._watch_bridge = watch_bridge or bridge.watch_bridge
        self._is_loading = False
        self._pending_changes: dict[str, Any] = {}
        self._resource_mgr = ResourceManager(config=self._bridge)
        self._model_rows: dict[str, _ModelRowWidgets] = {}
        self._storage_rows: dict[ResourceCategory, _StorageRowWidgets] = {}

        self.setAccessibleName("Settings")

        self._setup_ui()
        self._load_from_config()
        self._refresh_resources_tab()
        self._bridge.config_changed.connect(self._on_config_changed)
        if self._watch_bridge is not None:
            self._watch_bridge.devices_changed.connect(self.refresh_devices)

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

        # ── Categorized Tab Widget ────────────────────────────────────
        self._tabs = QTabWidget()
        self._tabs.setIconSize(QSize(16, 16))
        self._tabs.setAccessibleName("Settings Categories")

        # 1. Audio Engine Tab
        self._tabs.addTab(
            self._create_audio_tab(),
            get_icon("fa5s.wave-square"),
            "Audio Engine",
        )

        # 2. Appearance Tab
        self._tabs.addTab(
            self._create_appearance_tab(),
            get_icon("fa5s.palette"),
            "Appearance",
        )

        # 3. System Behavior Tab
        self._tabs.addTab(
            self._create_behavior_tab(),
            get_icon("fa5s.desktop"),
            "System Behavior",
        )

        # 4. Global Shortcuts Tab
        self._tabs.addTab(
            self._create_shortcuts_tab(),
            get_icon("fa5s.keyboard"),
            "Shortcuts",
        )

        # 5. Resources Tab
        self._resources_tab_index = self._tabs.addTab(
            self._create_resources_tab(),
            get_icon("fa5s.hdd"),
            "Resources",
        )
        self._tabs.currentChanged.connect(self._on_tab_changed)

        main_layout.addWidget(self._tabs)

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

    # ── Tab 1: Audio Engine & DSP ─────────────────────────────────────

    def _create_audio_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # Hardware & Driver Group
        driver_group = QGroupBox("Driver and Endpoint Configuration")
        driver_lay = QFormLayout(driver_group)
        driver_lay.setContentsMargins(14, 14, 14, 14)
        driver_lay.setSpacing(10)

        self._host_api_combo = QComboBox()
        self._host_api_combo.setAccessibleName("Host Audio API")
        install_combo_navigation_filter(self._host_api_combo)
        self._populate_host_apis()
        self._host_api_combo.currentIndexChanged.connect(self._on_host_api_changed)
        driver_lay.addRow("Host Audio API:", self._host_api_combo)

        self._failover_poll_spin = QSpinBox()
        self._failover_poll_spin.setRange(200, 5000)
        self._failover_poll_spin.setSingleStep(100)
        self._failover_poll_spin.setSuffix(" ms")
        self._failover_poll_spin.setAccessibleName("Failover Poll Interval")
        block_wheel_scroll(self._failover_poll_spin)
        self._failover_poll_spin.valueChanged.connect(self._on_failover_poll_changed)
        driver_lay.addRow("Failover Poll Interval:", self._failover_poll_spin)

        layout.addWidget(driver_group)

        # DSP Buffer & Latency Tuning Group
        buffer_group = QGroupBox("DSP Buffer and Latency Tuning")
        buffer_lay = QFormLayout(buffer_group)
        buffer_lay.setContentsMargins(14, 14, 14, 14)
        buffer_lay.setSpacing(10)

        self._queue_capacity_combo = QComboBox()
        self._queue_capacity_combo.setAccessibleName("Queue Buffer Capacity")
        install_combo_navigation_filter(self._queue_capacity_combo)
        for cap in (16, 32, 64, 128, 256):
            self._queue_capacity_combo.addItem(f"{cap} frames ({cap * 10} ms)", cap)
        self._queue_capacity_combo.currentIndexChanged.connect(self._on_queue_capacity_changed)
        buffer_lay.addRow("Queue Buffer Depth:", self._queue_capacity_combo)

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

        self._stream_latency_combo = QComboBox()
        self._stream_latency_combo.setAccessibleName("Stream Latency Mode")
        install_combo_navigation_filter(self._stream_latency_combo)
        self._stream_latency_combo.addItem("Low Latency (Interactive, default)", "low")
        self._stream_latency_combo.addItem("High Latency (Safe / High Buffer)", "high")
        self._stream_latency_combo.currentIndexChanged.connect(self._on_stream_latency_changed)
        buffer_lay.addRow("Hardware Latency Target:", self._stream_latency_combo)

        self._worker_timeout_spin = QSpinBox()
        self._worker_timeout_spin.setRange(10, 500)
        self._worker_timeout_spin.setSingleStep(10)
        self._worker_timeout_spin.setSuffix(" ms")
        self._worker_timeout_spin.setAccessibleName("Worker Poll Timeout")
        block_wheel_scroll(self._worker_timeout_spin)
        self._worker_timeout_spin.valueChanged.connect(self._on_worker_timeout_changed)
        buffer_lay.addRow("Worker Poll Timeout:", self._worker_timeout_spin)

        layout.addWidget(buffer_group)

        # Engine Architecture Info Box
        info_frame = QFrame()
        info_frame.setObjectName("SettingsInfoFrame")
        info_layout = QHBoxLayout(info_frame)
        info_layout.setContentsMargins(10, 8, 10, 8)
        info_layout.setSpacing(8)

        bolt_icon = QLabel()
        bolt_icon.setPixmap(get_icon("fa5s.bolt", color=get_theme_color("accent")).pixmap(QSize(14, 14)))
        info_layout.addWidget(bolt_icon)

        info_text = QLabel("<b>DSP Pipeline:</b> 48 kHz · 32-bit Float · 10 ms fixed frames.")
        info_text.setObjectName("SettingsInfoText")
        info_layout.addWidget(info_text, stretch=1)
        layout.addWidget(info_frame)

        layout.addStretch()
        return tab

    # ── Tab 2: Appearance ─────────────────────────────────────────────

    def _create_appearance_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        theme_group = QGroupBox("Theme and Color Scheme")
        theme_lay = QFormLayout(theme_group)
        theme_lay.setContentsMargins(14, 14, 14, 14)
        theme_lay.setSpacing(10)

        self._theme_combo = QComboBox()
        self._theme_combo.setAccessibleName("Theme Mode")
        install_combo_navigation_filter(self._theme_combo)
        self._theme_combo.addItem("Auto (Sync with OS)", THEME_AUTO)
        self._theme_combo.addItem("Dark Mode (Default)", THEME_DARK)
        self._theme_combo.addItem("Light Mode", THEME_LIGHT)
        self._theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        theme_lay.addRow("Theme Mode:", self._theme_combo)

        layout.addWidget(theme_group)
        layout.addStretch()
        return tab

    # ── Tab 3: System Behavior ────────────────────────────────────────

    def _create_behavior_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # Window & Tray Behavior Group
        tray_group = QGroupBox("Window and Tray Management")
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

        # System Notifications Group
        notif_group = QGroupBox("System Notifications")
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

        # Persistence & Storage Group
        storage_group = QGroupBox("Persistence and Storage Locations")
        storage_lay = QFormLayout(storage_group)
        storage_lay.setContentsMargins(14, 14, 14, 14)
        storage_lay.setSpacing(10)

        self._shutdown_timeout_spin = QSpinBox()
        self._shutdown_timeout_spin.setRange(500, 5000)
        self._shutdown_timeout_spin.setSingleStep(250)
        self._shutdown_timeout_spin.setSuffix(" ms")
        self._shutdown_timeout_spin.setAccessibleName("Shutdown Timeout")
        block_wheel_scroll(self._shutdown_timeout_spin)
        self._shutdown_timeout_spin.valueChanged.connect(self._on_shutdown_timeout_changed)
        storage_lay.addRow("Shutdown Flush Timeout:", self._shutdown_timeout_spin)

        # Quick Explorer Shortcuts
        btn_box = QHBoxLayout()
        btn_box.setSpacing(8)

        self._open_config_btn = QPushButton(" Open Config Folder")
        self._open_config_btn.setObjectName("SettingsButton")
        self._open_config_btn.setIcon(get_icon("fa5s.folder-open"))
        self._open_config_btn.setAccessibleName("Open Config Folder")
        self._open_config_btn.clicked.connect(self._on_open_config_dir)
        btn_box.addWidget(self._open_config_btn)

        self._open_presets_btn = QPushButton(" Open Presets Folder")
        self._open_presets_btn.setObjectName("SettingsButton")
        self._open_presets_btn.setIcon(get_icon("fa5s.sliders-h"))
        self._open_presets_btn.setAccessibleName("Open Presets Folder")
        self._open_presets_btn.clicked.connect(self._on_open_presets_dir)
        btn_box.addWidget(self._open_presets_btn)

        storage_lay.addRow("Storage Folders:", btn_box)
        layout.addWidget(storage_group)

        layout.addStretch()
        return tab

    # ── Tab 4: Global Shortcuts ───────────────────────────────────────

    def _create_shortcuts_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        hk_group = QGroupBox("Global Keyboard Shortcuts")
        hk_lay = QFormLayout(hk_group)
        hk_lay.setContentsMargins(14, 14, 14, 14)
        hk_lay.setSpacing(10)

        self._hotkey_edit = QLineEdit()
        self._hotkey_edit.setPlaceholderText("e.g. ctrl+shift+alt+m")
        self._hotkey_edit.setAccessibleName("Microphone Mute Hotkey")
        self._hotkey_edit.textChanged.connect(self._on_hotkey_changed)
        hk_lay.addRow("Toggle Mic Mute:", self._hotkey_edit)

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

    # ── Tab 5: Resources ──────────────────────────────────────────────

    def _create_resources_tab(self) -> QWidget:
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
            row_widget = QWidget()
            row_col = QVBoxLayout(row_widget)
            row_col.setContentsMargins(0, 0, 0, 0)
            row_col.setSpacing(4)

            top_row = QHBoxLayout()
            top_row.setSpacing(10)

            name_lbl = QLabel(display_name)
            name_lbl.setObjectName("CardFieldLabel")
            name_lbl.setMinimumWidth(180)
            top_row.addWidget(name_lbl)

            status_lbl = QLabel("Not Downloaded")
            status_lbl.setObjectName("SettingsHintText")
            status_lbl.setAccessibleName(f"{display_name} Status")
            top_row.addWidget(status_lbl, stretch=1)

            dl_btn = QPushButton(" Download")
            dl_btn.setObjectName("SettingsButton")
            dl_btn.setIcon(get_icon("fa5s.download"))
            dl_btn.setIconSize(QSize(12, 12))
            dl_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            dl_btn.setAccessibleName(f"Download {display_name}")
            dl_btn.clicked.connect(lambda _checked=False, pid=pack_id: self._on_model_download_clicked(pid))
            top_row.addWidget(dl_btn)

            del_btn = QPushButton(" Delete")
            del_btn.setObjectName("SettingsButton")
            del_btn.setIcon(get_icon("fa5s.trash-alt"))
            del_btn.setIconSize(QSize(12, 12))
            del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            del_btn.setAccessibleName(f"Delete {display_name}")
            del_btn.clicked.connect(lambda _checked=False, pid=pack_id: self._on_model_delete_clicked(pid))
            top_row.addWidget(del_btn)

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
                status_label=status_lbl,
                progress_bar=progress,
                download_btn=dl_btn,
                delete_btn=del_btn,
            )

        layout.addWidget(models_group)

        # User Storage Group
        storage_group = QGroupBox("User Storage")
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
            row = QHBoxLayout()
            row.setSpacing(10)

            cat_lbl = QLabel(display_name)
            cat_lbl.setObjectName("CardFieldLabel")
            cat_lbl.setMinimumWidth(130)
            row.addWidget(cat_lbl)

            size_lbl = QLabel("0 B")
            size_lbl.setObjectName("SettingsHintText")
            size_lbl.setAccessibleName(f"{display_name} Size")
            row.addWidget(size_lbl, stretch=1)

            del_btn = QPushButton(" Delete")
            del_btn.setObjectName("SettingsButton")
            del_btn.setIcon(get_icon("fa5s.trash-alt"))
            del_btn.setIconSize(QSize(12, 12))
            del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            del_btn.setAccessibleName(f"Delete {display_name}")
            del_btn.clicked.connect(
                lambda _checked=False, c=category: self._on_storage_delete_clicked(c)  # pyright: ignore[reportArgumentType]
            )
            row.addWidget(del_btn)

            open_btn = QPushButton(" Open Folder")
            open_btn.setObjectName("SettingsButton")
            open_btn.setIcon(get_icon("fa5s.folder-open"))
            open_btn.setIconSize(QSize(12, 12))
            open_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            open_btn.setAccessibleName(f"Open {display_name} Folder")
            open_btn.clicked.connect(
                lambda _checked=False, c=category: self._on_open_storage_folder(c)  # pyright: ignore[reportArgumentType]
            )
            row.addWidget(open_btn)

            storage_lay.addLayout(row)
            self._storage_rows[category] = _StorageRowWidgets(
                category=category,
                display_name=display_name,
                size_label=size_lbl,
                delete_btn=del_btn,
                open_btn=open_btn,
            )

        layout.addWidget(storage_group)
        layout.addStretch()
        return tab

    def _on_tab_changed(self, index: int) -> None:
        if index == self._resources_tab_index:
            self._refresh_resources_tab()

    def _refresh_resources_tab(self) -> None:
        for pack in self._resource_mgr.list_model_packs():
            row = self._model_rows.get(pack.pack_id)
            if row is None:
                continue
            is_downloading = row.worker is not None and row.worker.isRunning()
            if pack.installed:
                row.status_label.setText(f"Installed ({format_bytes(pack.size_bytes)})")
            else:
                row.status_label.setText("Not Downloaded")
            row.delete_btn.setEnabled(pack.installed and not is_downloading)
            if not is_downloading:
                row.download_btn.setText(" Re-download" if pack.installed else " Download")
                row.download_btn.setIcon(get_icon("fa5s.download"))
                row.download_btn.setAccessibleName(f"Download {row.display_name}")
                row.download_btn.setEnabled(True)

        for category, row in self._storage_rows.items():
            items = self._resource_mgr.list_resources(category)
            total_bytes = sum(item.size_bytes for item in items)
            has_deletable = any(item.deletable for item in items)
            if category == "logs":
                deletable_bytes = sum(item.size_bytes for item in items if item.deletable)
                row.size_label.setText(
                    f"{format_bytes(total_bytes)} ({format_bytes(deletable_bytes)} clearable)"
                )
            else:
                row.size_label.setText(f"{format_bytes(total_bytes)} ({len(items)} items)")
            row.delete_btn.setEnabled(has_deletable)

    def _on_model_download_clicked(self, pack_id: str) -> None:
        row = self._model_rows.get(pack_id)
        if row is None:
            return
        if row.worker is not None and row.worker.isRunning():
            row.download_btn.setEnabled(False)
            row.worker.cancel()
            announce(f"Cancelling {row.display_name} download")
            return

        worker = ModelDownloadWorker(pack_id, resource_manager=self._resource_mgr, parent=self)
        row.worker = worker
        worker.progress.connect(lambda done, total, pid=pack_id: self._on_model_download_progress(pid, done, total))
        worker.succeeded.connect(self._on_model_download_succeeded)
        worker.cancelled.connect(self._on_model_download_cancelled)
        worker.failed.connect(self._on_model_download_failed)

        row.progress_bar.setRange(0, 0)
        row.progress_bar.setVisible(True)
        row.download_btn.setText(" Cancel")
        row.download_btn.setIcon(get_icon("fa5s.times"))
        row.download_btn.setAccessibleName(f"Cancel {row.display_name} Download")
        row.delete_btn.setEnabled(False)
        announce(f"Downloading {row.display_name}")
        worker.start()

    def _on_model_download_progress(self, pack_id: str, downloaded: int, total: int) -> None:
        row = self._model_rows.get(pack_id)
        if row is None:
            return
        if total > 0:
            row.progress_bar.setRange(0, 100)
            row.progress_bar.setValue(min(100, int((downloaded * 100) / total)))
        else:
            row.progress_bar.setRange(0, 0)

    def _on_model_download_succeeded(self, pack_id: str) -> None:
        row = self._model_rows.get(pack_id)
        if row is not None:
            row.progress_bar.setVisible(False)
            row.progress_bar.setRange(0, 100)
            row.progress_bar.setValue(0)
            row.worker = None
            announce(f"{row.display_name} downloaded successfully")
        self._refresh_resources_tab()

    def _on_model_download_cancelled(self, pack_id: str) -> None:
        row = self._model_rows.get(pack_id)
        if row is not None:
            row.progress_bar.setVisible(False)
            row.progress_bar.setRange(0, 100)
            row.progress_bar.setValue(0)
            row.worker = None
            announce(f"{row.display_name} download cancelled")
        self._refresh_resources_tab()

    def _on_model_download_failed(self, pack_id: str, error_msg: str) -> None:
        row = self._model_rows.get(pack_id)
        title = row.display_name if row is not None else pack_id
        if row is not None:
            row.progress_bar.setVisible(False)
            row.progress_bar.setRange(0, 100)
            row.progress_bar.setValue(0)
            row.worker = None
        self._refresh_resources_tab()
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
        self._refresh_resources_tab()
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
        self._refresh_resources_tab()
        announce(f"Cleared {deleted_count} items ({format_bytes(freed_bytes)}) from {row.display_name}")

    def _on_open_storage_folder(self, category: ResourceCategory) -> None:
        folder = ensure_dir(self._resource_mgr.category_dir(category))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def closeEvent(self, a0: QCloseEvent | None) -> None:  # noqa: N802
        for row in self._model_rows.values():
            if row.worker is not None and row.worker.isRunning():
                row.worker.cancel()
                row.worker.wait(1500)
        super().closeEvent(a0)

    # ── Population & Data Binding ─────────────────────────────────────

    def refresh_devices(self, _changeset: Any = None) -> None:
        """Refresh driver host APIs on hotplug without discarding unsaved user edits."""
        current_selection = str(
            self._pending_changes.get("device.host_api_name")
            or self._host_api_combo.currentData()
            or self._bridge.get("device", "host_api_name")
        )
        self._populate_host_apis()
        self._host_api_combo.blockSignals(True)
        try:
            self._select_host_api(current_selection)
        finally:
            self._host_api_combo.blockSignals(False)

    def _select_host_api(self, api_name: str) -> None:
        """Select host API by exact data match, then case-insensitive substring fallback."""
        idx = self._host_api_combo.findData(api_name)
        if idx >= 0:
            self._host_api_combo.setCurrentIndex(idx)
            return
        needle = api_name.lower()
        for i in range(self._host_api_combo.count()):
            if needle in self._host_api_combo.itemText(i).lower():
                self._host_api_combo.setCurrentIndex(i)
                return

    def _populate_host_apis(self) -> None:
        self._host_api_combo.blockSignals(True)
        try:
            self._host_api_combo.clear()
            if self._dm is not None:
                host_apis = self._dm.list_host_apis()
                for api in host_apis:
                    self._host_api_combo.addItem(api["name"], api["name"])
        finally:
            self._host_api_combo.blockSignals(False)

    def _load_from_config(self) -> None:
        """Load current settings into the dialog controls without triggering write signals."""
        self._is_loading = True
        self._pending_changes.clear()
        self._update_dirty_ui()

        # Host API
        self._select_host_api(str(self._bridge.get("device", "host_api_name")))

        # Device failover poll
        self._failover_poll_spin.setValue(int(self._bridge.get("device", "failover_poll_ms")))

        # Queue capacity
        queue_cap = int(self._bridge.get("audio", "queue_capacity"))
        idx = self._queue_capacity_combo.findData(queue_cap)
        if idx >= 0:
            self._queue_capacity_combo.setCurrentIndex(idx)

        # Resampler converter
        resampler = str(self._bridge.get("audio", "resampler_converter"))
        idx = self._resampler_combo.findData(resampler)
        if idx >= 0:
            self._resampler_combo.setCurrentIndex(idx)

        # Stream latency
        latency = str(self._bridge.get("audio", "stream_latency"))
        idx = self._stream_latency_combo.findData(latency)
        if idx >= 0:
            self._stream_latency_combo.setCurrentIndex(idx)

        # Worker timeout
        self._worker_timeout_spin.setValue(int(self._bridge.get("audio", "worker_poll_timeout_ms")))

        # Theme
        theme = str(self._bridge.get("ui", "theme")).lower()
        idx = self._theme_combo.findData(theme)
        if idx >= 0:
            self._theme_combo.setCurrentIndex(idx)

        # Behavior & Notifications
        self._close_to_tray_cb.setChecked(bool(self._bridge.get("ui", "close_to_tray")))
        self._start_minimized_cb.setChecked(bool(self._bridge.get("ui", "start_minimized_to_tray")))
        self._notif_tray_cb.setChecked(bool(self._bridge.get("ui", "notifications", "tray_minimize")))
        self._notif_mic_cb.setChecked(bool(self._bridge.get("ui", "notifications", "mic_mute_toggle")))
        self._shutdown_timeout_spin.setValue(int(self._bridge.get("persistence", "shutdown_timeout_ms")))

        # Hotkeys
        self._hotkey_edit.setText(str(self._bridge.get("ui", "mute_hotkey")))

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
        """Apply all pending changes to the live config bridge and persist."""
        if not self._pending_changes:
            return
        changes_to_apply = dict(self._pending_changes)
        self._pending_changes.clear()
        self._update_dirty_ui()

        for path, val in changes_to_apply.items():
            self._bridge.set(path, val)

        announce("Settings saved successfully")

    def _on_discard_clicked(self) -> None:
        """Revert all uncommitted controls back to persisted config values."""
        if not self._pending_changes:
            return
        self._pending_changes.clear()
        self._load_from_config()
        announce("Settings changes discarded")

    # ── Signal Handlers ───────────────────────────────────────────────

    def _on_host_api_changed(self) -> None:
        orig = str(self._bridge.get("device", "host_api_name"))
        selected = self._host_api_combo.currentText()
        # If the selected item represents the original configured API (e.g. "Windows WASAPI" matches "WASAPI"),
        # consider them equivalent to avoid false dirty state.
        if selected.lower() == orig.lower() or (bool(orig) and orig.lower() in selected.lower()):
            self._mark_dirty("device.host_api_name", orig, orig)
        else:
            self._mark_dirty("device.host_api_name", selected, orig)

    def _on_failover_poll_changed(self, val: int) -> None:
        orig = int(self._bridge.get("device", "failover_poll_ms"))
        self._mark_dirty("device.failover_poll_ms", int(val), orig)

    def _on_queue_capacity_changed(self) -> None:
        orig = int(self._bridge.get("audio", "queue_capacity"))
        val = self._queue_capacity_combo.currentData()
        if val is not None:
            self._mark_dirty("audio.queue_capacity", int(val), orig)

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

    def _on_worker_timeout_changed(self, val: int) -> None:
        orig = int(self._bridge.get("audio", "worker_poll_timeout_ms"))
        self._mark_dirty("audio.worker_poll_timeout_ms", int(val), orig)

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

    def _on_shutdown_timeout_changed(self, val: int) -> None:
        orig = int(self._bridge.get("persistence", "shutdown_timeout_ms"))
        self._mark_dirty("persistence.shutdown_timeout_ms", int(val), orig)

    def _on_hotkey_changed(self, text: str) -> None:
        orig = str(self._bridge.get("ui", "mute_hotkey")).strip().lower()
        clean = text.strip().lower()
        self._mark_dirty("ui.mute_hotkey", clean, orig)

    def _on_restore_defaults(self) -> None:
        reply = QMessageBox.question(
            self,
            "Restore Defaults",
            "Are you sure you want to restore all application settings back to factory defaults?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._pending_changes.clear()
            self._bridge.factory_reset()
            announce("Settings restored to factory defaults")

    def _on_open_config_dir(self) -> None:
        cfg_path = self._bridge.config_path.parent
        cfg_path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(cfg_path)))

    def _on_open_presets_dir(self) -> None:
        presets_path = self._bridge.config_path.parent / "presets"
        presets_path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(presets_path)))

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            self._pending_changes.clear()
            self._load_from_config()
            return
        # If external config change occurred for a key not in pending changes, sync control
        if path not in self._pending_changes:
            if path == "ui.theme":
                mode = str(value).lower()
                idx = self._theme_combo.findData(mode)
                if idx >= 0 and self._theme_combo.currentIndex() != idx:
                    self._is_loading = True
                    self._theme_combo.setCurrentIndex(idx)
                    self._is_loading = False
            elif path == "ui.notifications.tray_minimize":
                self._is_loading = True
                self._notif_tray_cb.setChecked(bool(value))
                self._is_loading = False
            elif path == "ui.notifications.mic_mute_toggle":
                self._is_loading = True
                self._notif_mic_cb.setChecked(bool(value))
                self._is_loading = False
            elif path == "ui.mute_hotkey":
                self._is_loading = True
                self._hotkey_edit.setText(str(value))
                self._is_loading = False

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Update icons and child elements on theme switch."""
        self._header_icon_lbl.setPixmap(
            get_icon("fa5s.cog", color=get_theme_color("accent_secondary", theme_mode=theme_mode)).pixmap(QSize(22, 22))
        )
        tab_icons = [
            "fa5s.wave-square",
            "fa5s.palette",
            "fa5s.desktop",
            "fa5s.keyboard",
            "fa5s.hdd",
        ]
        for idx, icon_name in enumerate(tab_icons):
            if idx < self._tabs.count():
                self._tabs.setTabIcon(idx, get_icon(icon_name, theme_mode=theme_mode))
        self._reset_btn.setIcon(get_icon("fa5s.undo-alt", theme_mode=theme_mode))
        self._discard_btn.setIcon(get_icon("fa5s.times", theme_mode=theme_mode))
        self._open_config_btn.setIcon(get_icon("fa5s.folder-open", theme_mode=theme_mode))
        self._open_presets_btn.setIcon(get_icon("fa5s.sliders-h", theme_mode=theme_mode))
        for model_row in self._model_rows.values():
            is_downloading = model_row.worker is not None and model_row.worker.isRunning()
            model_row.download_btn.setIcon(
                get_icon("fa5s.times" if is_downloading else "fa5s.download", theme_mode=theme_mode)
            )
            model_row.delete_btn.setIcon(get_icon("fa5s.trash-alt", theme_mode=theme_mode))
        for storage_row in self._storage_rows.values():
            storage_row.delete_btn.setIcon(get_icon("fa5s.trash-alt", theme_mode=theme_mode))
            storage_row.open_btn.setIcon(get_icon("fa5s.folder-open", theme_mode=theme_mode))
        muted_col = get_theme_color("text_muted", theme_mode=theme_mode)
        self._hint_info_ic.setPixmap(get_icon("fa5s.info-circle", color=muted_col).pixmap(QSize(14, 14)))
