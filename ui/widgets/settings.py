"""Categorized Settings panel and dialog for the Audix application.

Organizes audio engine, appearance, system behavior, and global shortcuts into
distinct tabs with QtAwesome vector icons and live configuration bindings.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from ui.accessibility import announce, block_wheel_scroll, install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.theme import THEME_AUTO, THEME_DARK, THEME_LIGHT, apply_theme, get_icon, get_theme_color


class SettingsPanel(QWidget):
    """Modern categorized Settings widget with tabbed navigation and dynamic bindings."""

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._dm = device_manager
        self._is_loading = False
        self._pending_changes: dict[str, Any] = {}

        self.setObjectName("SettingsPanel")
        self.setAccessibleName("Application Settings Panel")

        self._setup_ui()
        self._load_from_config()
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

        container = QWidget()
        container.setObjectName("RackContainer")
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(16)

        # ── Page Header ───────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        self._header_icon_lbl = QLabel()
        self._header_icon_lbl.setPixmap(get_icon("fa5s.cog", color="#58a6ff").pixmap(QSize(22, 22)))
        header_row.addWidget(self._header_icon_lbl)

        header_lbl = QLabel("Settings")
        header_lbl.setObjectName("PageTitle")
        header_row.addWidget(header_lbl)
        header_row.addStretch()

        main_layout.addLayout(header_row)

        # ── Categorized Tab Widget ────────────────────────────────────
        self._tabs = QTabWidget()
        self._tabs.setObjectName("SettingsTabs")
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

        # 5. Accessibility Tab
        self._tabs.addTab(
            self._create_accessibility_tab(),
            get_icon("fa5s.universal-access"),
            "Accessibility",
        )

        main_layout.addWidget(self._tabs)

        # ── Bottom Action Toolbar ─────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 6, 0, 0)
        btn_row.setSpacing(10)

        self._reset_btn = QPushButton(" Restore Defaults")
        self._reset_btn.setObjectName("SettingsButton")
        self._reset_btn.setIcon(get_icon("fa5s.undo-alt"))
        self._reset_btn.setIconSize(QSize(13, 13))
        self._reset_btn.setAccessibleName("Restore Default Settings")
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
        self._save_btn.setIcon(qta.icon("fa5s.check", color="#ffffff"))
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
        driver_group = QGroupBox("Driver & Endpoint Configuration")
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
        buffer_group = QGroupBox("DSP Buffer & Latency Tuning")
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
        bolt_icon.setPixmap(qta.icon("fa5s.bolt", color="#e94560").pixmap(QSize(14, 14)))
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

        theme_group = QGroupBox("Theme & Color Scheme")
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
        tray_group = QGroupBox("Window & Tray Management")
        tray_lay = QVBoxLayout(tray_group)
        tray_lay.setContentsMargins(14, 14, 14, 14)
        tray_lay.setSpacing(10)

        self._close_to_tray_cb = QCheckBox("Minimize to system tray when closing window (X)")
        self._close_to_tray_cb.setAccessibleName("Close to System Tray")
        self._close_to_tray_cb.toggled.connect(self._on_close_to_tray_toggled)
        tray_lay.addWidget(self._close_to_tray_cb)

        self._start_minimized_cb = QCheckBox("Start Audix minimized to system tray on launch")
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
        storage_group = QGroupBox("Persistence & Storage Locations")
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
        self._open_config_btn.setAccessibleName("Open Configuration Directory")
        self._open_config_btn.clicked.connect(self._on_open_config_dir)
        btn_box.addWidget(self._open_config_btn)

        self._open_presets_btn = QPushButton(" Open Presets Folder")
        self._open_presets_btn.setObjectName("SettingsButton")
        self._open_presets_btn.setIcon(get_icon("fa5s.sliders-h"))
        self._open_presets_btn.setAccessibleName("Open Presets Directory")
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

    # ── Tab 5: Accessibility ──────────────────────────────────────────

    def _create_accessibility_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # 1. Screen Reader Verbosity
        group_sr = QGroupBox("Screen Reader & Verbosity")
        lay_sr = QVBoxLayout(group_sr)
        lay_sr.setContentsMargins(14, 14, 14, 14)
        lay_sr.setSpacing(10)

        # 1.1 Announce Tooltips Checkbox
        self._announce_tooltips_cb = QCheckBox("Read tooltips with screen reader (Announce Tooltips)")
        self._announce_tooltips_cb.setAccessibleName("Announce Tooltips")
        self._announce_tooltips_cb.toggled.connect(self._on_announce_tooltips_toggled)
        lay_sr.addWidget(self._announce_tooltips_cb)

        tt_desc = QLabel("When disabled, mouse hover tooltips are silenced to prevent interruption during screen reader mouse review.")
        tt_desc.setObjectName("SettingDesc")
        lay_sr.addWidget(tt_desc)

        # 1.2 Announce Containers Checkbox
        self._announce_containers_cb = QCheckBox("Announce card and section groupings (Announce Containers)")
        self._announce_containers_cb.setAccessibleName("Announce Card and Section Containers")
        self._announce_containers_cb.toggled.connect(self._on_announce_containers_toggled)
        lay_sr.addWidget(self._announce_containers_cb)

        ac_desc = QLabel("When disabled, background card frames are silent, preventing repetitive grouping and section chatter.")
        ac_desc.setObjectName("SettingDesc")
        lay_sr.addWidget(ac_desc)

        # 1.3 Verbose Descriptions Checkbox
        self._verbose_desc_cb = QCheckBox("Speak detailed descriptions when navigating controls")
        self._verbose_desc_cb.setAccessibleName("Verbose Descriptions")
        self._verbose_desc_cb.toggled.connect(self._on_verbose_desc_toggled)
        lay_sr.addWidget(self._verbose_desc_cb)

        vd_desc = QLabel("When disabled, screen readers announce only control names and states without reciting paragraphs.")
        vd_desc.setObjectName("SettingDesc")
        lay_sr.addWidget(vd_desc)

        layout.addWidget(group_sr)

        # 2. Visual Aids & Keyboard Navigation
        group_kb = QGroupBox("Visual Aids & Keyboard Navigation")
        lay_kb = QVBoxLayout(group_kb)
        lay_kb.setContentsMargins(14, 14, 14, 14)
        lay_kb.setSpacing(10)

        self._screen_reader_mode_cb = QCheckBox("Screen reader compatibility mode")
        self._screen_reader_mode_cb.setAccessibleName("Screen Reader Compatibility Mode")
        self._screen_reader_mode_cb.toggled.connect(self._on_screen_reader_mode_toggled)
        lay_kb.addWidget(self._screen_reader_mode_cb)

        srm_desc = QLabel("Enables UIA-compatible accessibility roles for full screen reader support (NVDA, JAWS, Narrator).")
        srm_desc.setObjectName("SettingDesc")
        lay_kb.addWidget(srm_desc)

        self._show_focus_indicator_cb = QCheckBox("Show keyboard focus indicator")
        self._show_focus_indicator_cb.setAccessibleName("Show Focus Indicator")
        self._show_focus_indicator_cb.toggled.connect(self._on_show_focus_indicator_toggled)
        lay_kb.addWidget(self._show_focus_indicator_cb)

        fi_desc = QLabel("Shows a visible border around the currently focused control when navigating with the keyboard.")
        fi_desc.setObjectName("SettingDesc")
        lay_kb.addWidget(fi_desc)

        self._high_contrast_focus_cb = QCheckBox("High-contrast keyboard focus indicators")
        self._high_contrast_focus_cb.setAccessibleName("High Contrast Focus Indicators")
        self._high_contrast_focus_cb.toggled.connect(self._on_high_contrast_focus_toggled)
        lay_kb.addWidget(self._high_contrast_focus_cb)

        foc_desc = QLabel("Highlights focused controls with a prominent high-contrast border for keyboard navigation.")
        foc_desc.setObjectName("SettingDesc")
        lay_kb.addWidget(foc_desc)

        self._btn_apply_profile = QPushButton("Apply Recommended Screen Reader Profile")
        self._btn_apply_profile.setAccessibleName("Apply Recommended Screen Reader Profile")
        self._btn_apply_profile.clicked.connect(self._on_apply_recommended_profile)
        lay_kb.addWidget(self._btn_apply_profile)

        layout.addWidget(group_kb)
        layout.addStretch()
        return tab

    # ── Population & Data Binding ─────────────────────────────────────

    def _populate_host_apis(self) -> None:
        self._host_api_combo.clear()
        if self._dm is not None:
            host_apis = self._dm.list_host_apis()
            for api in host_apis:
                self._host_api_combo.addItem(api["name"], api["name"])
        else:
            self._host_api_combo.addItems(["WASAPI", "MME", "Windows DirectSound"])

    def _load_from_config(self) -> None:
        """Load current settings into the dialog controls without triggering write signals."""
        self._is_loading = True
        self._pending_changes.clear()
        self._update_dirty_ui()

        # Host API
        current_api = str(self._bridge.get("device", "host_api_name", default="WASAPI"))
        for i in range(self._host_api_combo.count()):
            if current_api.lower() in self._host_api_combo.itemText(i).lower():
                self._host_api_combo.setCurrentIndex(i)
                break

        # Device failover poll
        self._failover_poll_spin.setValue(int(self._bridge.get("device", "failover_poll_ms", default=1000)))

        # Queue capacity
        queue_cap = int(self._bridge.get("audio", "queue_capacity", default=64))
        idx = self._queue_capacity_combo.findData(queue_cap)
        if idx >= 0:
            self._queue_capacity_combo.setCurrentIndex(idx)

        # Resampler converter
        resampler = str(self._bridge.get("audio", "resampler_converter", default="sinc_fastest"))
        idx = self._resampler_combo.findData(resampler)
        if idx >= 0:
            self._resampler_combo.setCurrentIndex(idx)

        # Stream latency
        latency = str(self._bridge.get("audio", "stream_latency", default="low"))
        idx = self._stream_latency_combo.findData(latency)
        if idx >= 0:
            self._stream_latency_combo.setCurrentIndex(idx)

        # Worker timeout
        self._worker_timeout_spin.setValue(int(self._bridge.get("audio", "worker_poll_timeout_ms", default=100)))

        # Theme
        theme = str(self._bridge.get("ui", "theme", default=THEME_AUTO)).lower()
        idx = self._theme_combo.findData(theme)
        if idx >= 0:
            self._theme_combo.setCurrentIndex(idx)

        # Behavior & Notifications
        self._close_to_tray_cb.setChecked(bool(self._bridge.get("ui", "close_to_tray", default=False)))
        self._start_minimized_cb.setChecked(bool(self._bridge.get("ui", "start_minimized_to_tray", default=False)))
        self._notif_tray_cb.setChecked(bool(self._bridge.get("ui", "notifications", "tray_minimize", default=False)))
        self._notif_mic_cb.setChecked(bool(self._bridge.get("ui", "notifications", "mic_mute_toggle", default=False)))
        self._shutdown_timeout_spin.setValue(int(self._bridge.get("persistence", "shutdown_timeout_ms", default=2000)))

        # Hotkeys
        self._hotkey_edit.setText(str(self._bridge.get("ui", "mute_hotkey", default="ctrl+shift+alt+m")))

        # Accessibility
        self._announce_tooltips_cb.setChecked(
            bool(self._bridge.get("ui", "accessibility", "announce_tooltips", default=False))
        )
        self._announce_containers_cb.setChecked(
            bool(self._bridge.get("ui", "accessibility", "announce_containers", default=False))
        )
        self._verbose_desc_cb.setChecked(
            bool(self._bridge.get("ui", "accessibility", "verbose_descriptions", default=False))
        )
        self._high_contrast_focus_cb.setChecked(
            bool(self._bridge.get("ui", "accessibility", "high_contrast_focus", default=True))
        )
        self._screen_reader_mode_cb.setChecked(
            bool(self._bridge.get("ui", "accessibility", "screen_reader_mode", default=False))
        )
        self._show_focus_indicator_cb.setChecked(
            bool(self._bridge.get("ui", "accessibility", "show_focus_indicator", default=False))
        )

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
        if hasattr(self, "_save_btn"):
            self._save_btn.setEnabled(has_changes)
        if hasattr(self, "_discard_btn"):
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

        # If theme was among the saved changes, ensure top-level window updates immediately
        if "ui.theme" in changes_to_apply:
            new_theme = str(changes_to_apply["ui.theme"])
            top_level = self.window()
            if top_level is not None:
                apply_theme(top_level, new_theme)
                if hasattr(top_level, "update_theme"):
                    top_level.update_theme(new_theme)
            self.update_theme(new_theme)

        announce("Settings saved successfully", self)

    def _on_discard_clicked(self) -> None:
        """Revert all uncommitted controls back to persisted config values."""
        if not self._pending_changes:
            return
        self._pending_changes.clear()
        self._load_from_config()
        announce("Settings changes discarded", self)

    # ── Signal Handlers ───────────────────────────────────────────────

    def _on_host_api_changed(self) -> None:
        orig = str(self._bridge.get("device", "host_api_name", default="WASAPI"))
        selected = self._host_api_combo.currentText()
        self._mark_dirty("device.host_api_name", selected, orig)

    def _on_failover_poll_changed(self, val: int) -> None:
        orig = int(self._bridge.get("device", "failover_poll_ms", default=1000))
        self._mark_dirty("device.failover_poll_ms", int(val), orig)

    def _on_queue_capacity_changed(self) -> None:
        orig = int(self._bridge.get("audio", "queue_capacity", default=64))
        val = self._queue_capacity_combo.currentData()
        if val is not None:
            self._mark_dirty("audio.queue_capacity", int(val), orig)

    def _on_resampler_changed(self) -> None:
        orig = str(self._bridge.get("audio", "resampler_converter", default="sinc_fastest"))
        val = self._resampler_combo.currentData()
        if val is not None:
            self._mark_dirty("audio.resampler_converter", str(val), orig)

    def _on_stream_latency_changed(self) -> None:
        orig = str(self._bridge.get("audio", "stream_latency", default="low"))
        val = self._stream_latency_combo.currentData()
        if val is not None:
            self._mark_dirty("audio.stream_latency", str(val), orig)

    def _on_worker_timeout_changed(self, val: int) -> None:
        orig = int(self._bridge.get("audio", "worker_poll_timeout_ms", default=100))
        self._mark_dirty("audio.worker_poll_timeout_ms", int(val), orig)

    def _on_theme_changed(self) -> None:
        orig = str(self._bridge.get("ui", "theme", default=THEME_AUTO)).lower()
        val = self._theme_combo.currentData()
        if val is not None:
            self._mark_dirty("ui.theme", str(val), orig)

    def _on_close_to_tray_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "close_to_tray", default=False))
        self._mark_dirty("ui.close_to_tray", bool(checked), orig)

    def _on_start_minimized_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "start_minimized_to_tray", default=False))
        self._mark_dirty("ui.start_minimized_to_tray", bool(checked), orig)

    def _on_notif_tray_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "notifications", "tray_minimize", default=False))
        self._mark_dirty("ui.notifications.tray_minimize", bool(checked), orig)

    def _on_notif_mic_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "notifications", "mic_mute_toggle", default=False))
        self._mark_dirty("ui.notifications.mic_mute_toggle", bool(checked), orig)

    def _on_shutdown_timeout_changed(self, val: int) -> None:
        orig = int(self._bridge.get("persistence", "shutdown_timeout_ms", default=2000))
        self._mark_dirty("persistence.shutdown_timeout_ms", int(val), orig)

    def _on_hotkey_changed(self, text: str) -> None:
        orig = str(self._bridge.get("ui", "mute_hotkey", default="ctrl+shift+alt+m")).strip().lower()
        clean = text.strip().lower()
        self._mark_dirty("ui.mute_hotkey", clean, orig)

    def _on_announce_tooltips_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "accessibility", "announce_tooltips", default=False))
        self._mark_dirty("ui.accessibility.announce_tooltips", bool(checked), orig)

    def _on_announce_containers_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "accessibility", "announce_containers", default=False))
        self._mark_dirty("ui.accessibility.announce_containers", bool(checked), orig)

    def _on_verbose_desc_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "accessibility", "verbose_descriptions", default=False))
        self._mark_dirty("ui.accessibility.verbose_descriptions", bool(checked), orig)

    def _on_high_contrast_focus_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "accessibility", "high_contrast_focus", default=True))
        self._mark_dirty("ui.accessibility.high_contrast_focus", bool(checked), orig)

    def _on_screen_reader_mode_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "accessibility", "screen_reader_mode", default=False))
        self._mark_dirty("ui.accessibility.screen_reader_mode", bool(checked), orig)

    def _on_show_focus_indicator_toggled(self, checked: bool) -> None:
        orig = bool(self._bridge.get("ui", "accessibility", "show_focus_indicator", default=False))
        self._mark_dirty("ui.accessibility.show_focus_indicator", bool(checked), orig)

    def _on_apply_recommended_profile(self) -> None:
        self._is_loading = True
        self._announce_tooltips_cb.setChecked(False)
        self._announce_containers_cb.setChecked(False)
        self._verbose_desc_cb.setChecked(False)
        self._high_contrast_focus_cb.setChecked(False)
        self._show_focus_indicator_cb.setChecked(False)
        self._screen_reader_mode_cb.setChecked(True)
        self._is_loading = False

        self._mark_dirty(
            "ui.accessibility.announce_tooltips",
            False,
            bool(self._bridge.get("ui", "accessibility", "announce_tooltips", default=False)),
        )
        self._mark_dirty(
            "ui.accessibility.announce_containers",
            False,
            bool(self._bridge.get("ui", "accessibility", "announce_containers", default=False)),
        )
        self._mark_dirty(
            "ui.accessibility.verbose_descriptions",
            False,
            bool(self._bridge.get("ui", "accessibility", "verbose_descriptions", default=False)),
        )
        self._mark_dirty(
            "ui.accessibility.high_contrast_focus",
            False,
            bool(self._bridge.get("ui", "accessibility", "high_contrast_focus", default=True)),
        )
        self._mark_dirty(
            "ui.accessibility.show_focus_indicator",
            False,
            bool(self._bridge.get("ui", "accessibility", "show_focus_indicator", default=False)),
        )
        self._mark_dirty(
            "ui.accessibility.screen_reader_mode",
            True,
            bool(self._bridge.get("ui", "accessibility", "screen_reader_mode", default=False)),
        )
        announce("Recommended screen reader profile staged for saving", self)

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
            self._bridge._config.factory_reset()
            self._load_from_config()
            announce("Settings restored to factory defaults", self)

    def _on_open_config_dir(self) -> None:
        cfg_path = self._bridge._config.path.parent
        cfg_path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(cfg_path)))

    def _on_open_presets_dir(self) -> None:
        presets_path = self._bridge._config.path.parent / "presets"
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
                self.update_theme(mode)
            elif path == "ui.accessibility.announce_tooltips":
                self._is_loading = True
                self._announce_tooltips_cb.setChecked(bool(value))
                self._is_loading = False
            elif path == "ui.accessibility.announce_containers":
                self._is_loading = True
                self._announce_containers_cb.setChecked(bool(value))
                self._is_loading = False
            elif path == "ui.accessibility.verbose_descriptions":
                self._is_loading = True
                self._verbose_desc_cb.setChecked(bool(value))
                self._is_loading = False
            elif path == "ui.accessibility.high_contrast_focus":
                self._is_loading = True
                self._high_contrast_focus_cb.setChecked(bool(value))
                self._is_loading = False
            elif path == "ui.accessibility.screen_reader_mode":
                self._is_loading = True
                self._screen_reader_mode_cb.setChecked(bool(value))
                self._is_loading = False
            elif path == "ui.accessibility.show_focus_indicator":
                self._is_loading = True
                self._show_focus_indicator_cb.setChecked(bool(value))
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
        if hasattr(self, "_header_icon_lbl"):
            self._header_icon_lbl.setPixmap(get_icon("fa5s.cog", color="#58a6ff", theme_mode=theme_mode).pixmap(QSize(22, 22)))
        if hasattr(self, "_tabs"):
            tab_icons = [
                "fa5s.wave-square",
                "fa5s.palette",
                "fa5s.desktop",
                "fa5s.keyboard",
                "fa5s.universal-access",
            ]
            for idx, icon_name in enumerate(tab_icons):
                if idx < self._tabs.count():
                    self._tabs.setTabIcon(idx, get_icon(icon_name, theme_mode=theme_mode))
        if hasattr(self, "_reset_btn"):
            self._reset_btn.setIcon(get_icon("fa5s.undo-alt", theme_mode=theme_mode))
        if hasattr(self, "_discard_btn"):
            self._discard_btn.setIcon(get_icon("fa5s.times", theme_mode=theme_mode))
        if hasattr(self, "_open_config_btn"):
            self._open_config_btn.setIcon(get_icon("fa5s.folder-open", theme_mode=theme_mode))
        if hasattr(self, "_open_presets_btn"):
            self._open_presets_btn.setIcon(get_icon("fa5s.sliders-h", theme_mode=theme_mode))
        if hasattr(self, "_hint_info_ic"):
            muted_col = get_theme_color("text_muted", theme_mode=theme_mode)
            self._hint_info_ic.setPixmap(get_icon("fa5s.info-circle", color=muted_col, theme_mode=theme_mode).pixmap(QSize(14, 14)))


class SettingsDialog(QDialog):
    """Settings modal dialog wrapper."""

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — Audix")
        self.setMinimumSize(QSize(640, 520))
        self.setAccessibleName("Settings Dialog")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        self._panel = SettingsPanel(bridge, device_manager, self)
        layout.addWidget(self._panel, stretch=1)

        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btn_box.rejected.connect(self.accept)
        layout.addWidget(btn_box)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme update to inner panel."""
        if hasattr(self, "_panel"):
            self._panel.update_theme(theme_mode)
