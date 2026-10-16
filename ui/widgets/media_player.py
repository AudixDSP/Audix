"""Media Player & Playlist view for mixing background audio with microphone input."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QObject, QPoint, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor, QDragEnterEvent, QDropEvent, QIcon
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.background_audio import BackgroundAudioController, RepeatMode
from ui.accessibility import block_wheel_scroll
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class BackgroundAudioBridge(QObject):
    """Thread-safe bridge that re-emits raw Python callbacks as queued Qt signals.

    The BackgroundAudioController fires its callbacks from the Tier-2 audio
    thread or the lazy-loader worker thread.  Qt strictly forbids mutating GUI
    elements from non-main threads.  This bridge subscribes to those raw
    callbacks and emits Qt signals which, when connected across threads, use a
    QueuedConnection by default — marshalling the call safely onto the main
    event-loop thread.
    """

    track_changed = pyqtSignal(int)
    playlist_changed = pyqtSignal()

    def __init__(self, controller: BackgroundAudioController, parent: QObject | None = None) -> None:
        super().__init__(parent)
        controller.subscribe_track_changed(self._on_track_changed)
        controller.subscribe_playlist_changed(self._on_playlist_changed)

    def _on_track_changed(self, index: int) -> None:
        self.track_changed.emit(index)

    def _on_playlist_changed(self) -> None:
        self.playlist_changed.emit()


def format_time(seconds: float) -> str:
    """Format seconds into MM:SS string."""
    mins = int(seconds) // 60
    secs = int(seconds) % 60
    return f"{mins:02d}:{secs:02d}"


class PlaylistTable(QTableWidget):
    """Table widget supporting drag-and-drop file import and row reordering."""

    def __init__(
        self,
        on_files_dropped_callback,
        on_move_track_callback=None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_files_dropped = on_files_dropped_callback
        self._on_move_track = on_move_track_callback
        self.setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QTableWidget.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.setShowGrid(False)
        self.setObjectName("PlaylistTable")
        self.setAlternatingRowColors(False)
        self.verticalHeader().setVisible(False)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            paths = []
            for url in event.mimeData().urls():
                p = Path(url.toLocalFile())
                if p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif", ".m4a", ".aac"):
                    paths.append(str(p))
            if paths:
                self._on_files_dropped(paths)
                event.acceptProposedAction()
                return

        if event.source() is self:
            source_row = self.currentRow()
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            target_index = self.indexAt(pos)
            target_row = target_index.row() if target_index.isValid() else self.rowCount() - 1

            if source_row >= 0 and target_row >= 0 and source_row != target_row:
                if self._on_move_track:
                    self._on_move_track(source_row, target_row)
            event.acceptProposedAction()
            return

        super().dropEvent(event)


class MediaPlayerPanel(QWidget):
    """Full-featured Media Player and Playlist view."""

    def __init__(
        self,
        bridge: ConfigBridge,
        controller: BackgroundAudioController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._controller = controller
        self._is_seeking = False

        self._setup_ui()

        # Thread-safe callback bridge: raw Python callbacks from the controller
        # fire on non-GUI threads.  BackgroundAudioBridge re-emits them as Qt
        # signals, which use QueuedConnection across threads by default.
        self._audio_bridge = BackgroundAudioBridge(controller, parent=self)
        self._audio_bridge.playlist_changed.connect(self._on_playlist_changed)
        self._audio_bridge.track_changed.connect(self._on_track_changed)
        self._bridge.config_changed.connect(self._on_config_changed)

        # Periodic UI update timer for seek bar & time readout
        self._timer = QTimer(self)
        self._timer.setInterval(80)  # ~12 fps smooth update
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

        self._refresh_playlist_table()

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(12)

        # ── 1. Top Section: Header & Playlist Toolbar ─────────────────
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel("Media Player")
        title_lbl.setObjectName("PageTitle")
        title_col.addWidget(title_lbl)

        desc_lbl = QLabel("Mix background music & sound effects into your mic stream")
        desc_lbl.setObjectName("PageSubtitle")
        title_col.addWidget(desc_lbl)
        header_row.addLayout(title_col)
        header_row.addStretch()

        main_layout.addLayout(header_row)

        # Playlist Action Toolbar
        tb_row = QHBoxLayout()
        tb_row.setSpacing(8)

        self._add_files_btn = QPushButton(" Add Audio Files...")
        self._add_files_btn.setObjectName("SettingsButton")
        self._add_files_btn.setIcon(get_icon("fa5s.folder-open"))
        self._add_files_btn.setIconSize(QSize(13, 13))
        self._add_files_btn.setAccessibleName("Add Files")
        self._add_files_btn.clicked.connect(self._on_add_files)
        tb_row.addWidget(self._add_files_btn)

        self._remove_btn = QPushButton(" Remove")
        self._remove_btn.setObjectName("SettingsButton")
        self._remove_btn.setIcon(get_icon("fa5s.trash-alt"))
        self._remove_btn.setIconSize(QSize(13, 13))
        self._remove_btn.setAccessibleName("Remove")
        self._remove_btn.clicked.connect(self._on_remove_selected)
        tb_row.addWidget(self._remove_btn)

        self._move_up_btn = QPushButton(" Move Up")
        self._move_up_btn.setObjectName("SettingsButton")
        self._move_up_btn.setIcon(get_icon("fa5s.arrow-up"))
        self._move_up_btn.setIconSize(QSize(13, 13))
        self._move_up_btn.setAccessibleName("Move Up")
        self._move_up_btn.clicked.connect(self._on_move_up)
        tb_row.addWidget(self._move_up_btn)

        self._move_down_btn = QPushButton(" Move Down")
        self._move_down_btn.setObjectName("SettingsButton")
        self._move_down_btn.setIcon(get_icon("fa5s.arrow-down"))
        self._move_down_btn.setIconSize(QSize(13, 13))
        self._move_down_btn.setAccessibleName("Move Down")
        self._move_down_btn.clicked.connect(self._on_move_down)
        tb_row.addWidget(self._move_down_btn)

        tb_row.addStretch()

        self._clear_btn = QPushButton(" Clear Playlist")
        self._clear_btn.setObjectName("SettingsButton")
        self._clear_btn.setIcon(get_icon("fa5s.times"))
        self._clear_btn.setIconSize(QSize(13, 13))
        self._clear_btn.setAccessibleName("Clear Playlist")
        self._clear_btn.clicked.connect(self._controller.clear_playlist)
        tb_row.addWidget(self._clear_btn)

        main_layout.addLayout(tb_row)

        # ── 2. Middle Section: Playlist Table (Central Stretched Space) ───
        self._table = PlaylistTable(self._on_files_dropped, self._on_move_track, self)
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["Status", "#", "Title", "Duration"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self._table.setColumnWidth(0, 50)
        self._table.setColumnWidth(1, 40)
        self._table.setColumnWidth(3, 80)
        self._table.setAccessibleName("Playlist")
        self._table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        main_layout.addWidget(self._table, stretch=1)

        # ── 3. Bottom Section: Pinned Playback Controls & Transport Card ─
        self._now_playing_card = QFrame()
        self._now_playing_card.setObjectName("FilterCard")
        card_layout = QVBoxLayout(self._now_playing_card)
        card_layout.setContentsMargins(18, 12, 18, 12)
        card_layout.setSpacing(10)

        # Track Info Row
        info_row = QHBoxLayout()
        track_info_col = QVBoxLayout()
        track_info_col.setSpacing(2)

        self._track_title = QLabel("No track selected")
        self._track_title.setObjectName("FilterTitle")
        track_info_col.addWidget(self._track_title)

        self._track_meta = QLabel("Add audio files to playlist")
        self._track_meta.setObjectName("TrackMetaLabel")
        track_info_col.addWidget(self._track_meta)
        info_row.addLayout(track_info_col)
        info_row.addStretch()

        self._track_count_lbl = QLabel("0 tracks")
        self._track_count_lbl.setObjectName("TrackCountLabel")
        info_row.addWidget(self._track_count_lbl)
        card_layout.addLayout(info_row)

        # Progress / Seek Bar Row
        seek_row = QHBoxLayout()
        seek_row.setSpacing(10)

        self._time_elapsed_lbl = QLabel("00:00")
        self._time_elapsed_lbl.setObjectName("TimeLabel")
        seek_row.addWidget(self._time_elapsed_lbl)

        self._seek_slider = QSlider(Qt.Orientation.Horizontal)
        self._seek_slider.setObjectName("ProgressSlider")
        self._seek_slider.setRange(0, 1000)
        self._seek_slider.setValue(0)
        self._seek_slider.setAccessibleName("Playback Position")
        self._seek_slider.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        block_wheel_scroll(self._seek_slider)
        self._seek_slider.sliderPressed.connect(self._on_seek_pressed)
        self._seek_slider.sliderReleased.connect(self._on_seek_released)
        seek_row.addWidget(self._seek_slider, stretch=1)

        self._time_total_lbl = QLabel("00:00")
        self._time_total_lbl.setObjectName("TimeLabel")
        seek_row.addWidget(self._time_total_lbl)
        card_layout.addLayout(seek_row)

        # Transport Buttons & Volume Row
        controls_row = QHBoxLayout()
        controls_row.setSpacing(10)

        # Repeat Button
        self._repeat_btn = QPushButton(" Off")
        self._repeat_btn.setObjectName("SettingsButton")
        self._repeat_btn.setIcon(get_icon("fa5s.redo"))
        self._repeat_btn.setIconSize(QSize(13, 13))
        self._repeat_btn.setAccessibleName("Repeat")
        self._repeat_btn.clicked.connect(self._on_toggle_repeat)
        controls_row.addWidget(self._repeat_btn)

        # Shuffle Button
        self._shuffle_btn = QPushButton(" Shuffle")
        self._shuffle_btn.setObjectName("SettingsButton")
        self._shuffle_btn.setIcon(get_icon("fa5s.random"))
        self._shuffle_btn.setIconSize(QSize(13, 13))
        self._shuffle_btn.setAccessibleName("Shuffle")
        self._shuffle_btn.clicked.connect(self._on_toggle_shuffle)
        controls_row.addWidget(self._shuffle_btn)

        controls_row.addStretch()

        # Previous Track
        self._prev_btn = QPushButton()
        self._prev_btn.setObjectName("SettingsButton")
        self._prev_btn.setIcon(get_icon("fa5s.step-backward"))
        self._prev_btn.setIconSize(QSize(13, 13))
        self._prev_btn.setMinimumSize(36, 34)
        self._prev_btn.setAccessibleName("Previous Track")
        self._prev_btn.clicked.connect(self._controller.previous_track)
        controls_row.addWidget(self._prev_btn)

        # Play / Pause (Primary Prominent Button)
        self._play_btn = QPushButton()
        self._play_btn.setObjectName("StartButton")
        self._play_btn.setIcon(qta.icon("fa5s.play", color="#ffffff"))
        self._play_btn.setIconSize(QSize(16, 16))
        self._play_btn.setMinimumSize(44, 34)
        self._play_btn.setAccessibleName("Play")
        self._play_btn.clicked.connect(self._on_play_clicked)
        controls_row.addWidget(self._play_btn)

        # Next Track
        self._next_btn = QPushButton()
        self._next_btn.setObjectName("SettingsButton")
        self._next_btn.setIcon(get_icon("fa5s.step-forward"))
        self._next_btn.setIconSize(QSize(13, 13))
        self._next_btn.setMinimumSize(36, 34)
        self._next_btn.setAccessibleName("Next Track")
        self._next_btn.clicked.connect(self._controller.next_track)
        controls_row.addWidget(self._next_btn)

        controls_row.addStretch()

        # Audio Volume & Routing Section (Stream Mix + Local Monitoring)
        audio_routing_layout = QHBoxLayout()
        audio_routing_layout.setSpacing(14)

        # 1. Stream Mix Volume Column
        mix_col = QVBoxLayout()
        mix_col.setSpacing(4)
        mix_header = QHBoxLayout()
        mix_header.setSpacing(6)
        mix_lbl = QLabel("STREAM MIX")
        mix_lbl.setObjectName("SectionHeaderLabel")
        mix_header.addWidget(mix_lbl)
        mix_header.addStretch()
        mix_col.addLayout(mix_header)

        vol_min = float(self._bridge.get("background_audio", "volume_min", default=0.0))
        vol_max = float(self._bridge.get("background_audio", "volume_max", default=2.0))
        vol_step = float(self._bridge.get("background_audio", "volume_step", default=0.01))
        self._vol_slider = ParamSlider(
            "Mix Vol",
            vol_min,
            vol_max,
            self._bridge.get("background_audio", "volume"),
            step=vol_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._vol_slider.setAccessibleName("Mix Volume")
        self._vol_slider.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._vol_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.volume", v)
        )
        mix_col.addWidget(self._vol_slider)
        audio_routing_layout.addLayout(mix_col)

        # 2. Local Media Monitor Column (Toggle + Volume Slider)
        mon_col = QVBoxLayout()
        mon_col.setSpacing(4)
        mon_header = QHBoxLayout()
        mon_header.setSpacing(8)
        mon_lbl = QLabel("LOCAL MONITOR")
        mon_lbl.setObjectName("SectionHeaderLabel")
        mon_header.addWidget(mon_lbl)
        mon_header.addStretch()

        is_mon_enabled = bool(self._bridge.get("background_audio", "monitor_enabled"))
        self._monitor_toggle = ToggleSwitch(checked=is_mon_enabled)
        self._monitor_toggle.setAccessibleName("Monitor")
        self._monitor_toggle.toggled_signal.connect(self._on_monitor_toggled)
        mon_header.addWidget(self._monitor_toggle)
        mon_col.addLayout(mon_header)

        mon_vol = float(self._bridge.get("background_audio", "monitor_volume"))
        mon_min = float(self._bridge.get("background_audio", "monitor_volume_min", default=0.0))
        mon_max = float(self._bridge.get("background_audio", "monitor_volume_max", default=2.0))
        mon_step = float(self._bridge.get("background_audio", "monitor_volume_step", default=0.01))
        self._monitor_vol_slider = ParamSlider(
            "Monitor Vol",
            mon_min,
            mon_max,
            mon_vol,
            step=mon_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._monitor_vol_slider.setAccessibleName("Monitor Volume")
        self._monitor_vol_slider.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._monitor_vol_slider.setEnabled(is_mon_enabled)
        self._monitor_vol_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.monitor_volume", v)
        )
        self._monitor_toggle.toggled_signal.connect(self._monitor_vol_slider.setEnabled)
        mon_col.addWidget(self._monitor_vol_slider)
        audio_routing_layout.addLayout(mon_col)

        controls_row.addLayout(audio_routing_layout)

        card_layout.addLayout(controls_row)

        # Divider line
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setObjectName("SectionDivider")
        card_layout.addWidget(divider)

        # Auto-Ducking Row
        duck_row = QHBoxLayout()
        duck_row.setSpacing(14)

        duck_header = QHBoxLayout()
        duck_header.setSpacing(8)
        duck_lbl = QLabel("AUTO-DUCKING")
        duck_lbl.setObjectName("SectionHeaderLabel")
        duck_header.addWidget(duck_lbl)

        is_duck_enabled = bool(self._bridge.get("background_audio", "ducking", "enabled"))
        self._duck_toggle = ToggleSwitch(checked=is_duck_enabled)
        self._duck_toggle.setAccessibleName("Auto-Ducking")
        self._duck_toggle.toggled_signal.connect(self._on_duck_toggled)
        duck_header.addWidget(self._duck_toggle)
        duck_row.addLayout(duck_header)

        duck_threshold = float(self._bridge.get("background_audio", "ducking", "threshold_db"))
        self._duck_threshold_slider = ParamSlider(
            "Threshold",
            -60.0,
            -10.0,
            duck_threshold,
            step=0.5,
            suffix=" dB",
            decimals=1,
        )
        self._duck_threshold_slider.setAccessibleName("Ducking Threshold")
        self._duck_threshold_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._duck_threshold_slider.setEnabled(is_duck_enabled)
        self._duck_threshold_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.ducking.threshold_db", v)
        )
        duck_row.addWidget(self._duck_threshold_slider, stretch=1)

        duck_attenuation = float(self._bridge.get("background_audio", "ducking", "attenuation_db"))
        self._duck_attenuation_slider = ParamSlider(
            "Reduction",
            0.0,
            30.0,
            duck_attenuation,
            step=0.5,
            suffix=" dB",
            decimals=1,
        )
        self._duck_attenuation_slider.setAccessibleName("Ducking Reduction")
        self._duck_attenuation_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._duck_attenuation_slider.setEnabled(is_duck_enabled)
        self._duck_attenuation_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.ducking.attenuation_db", v)
        )
        duck_row.addWidget(self._duck_attenuation_slider, stretch=1)

        card_layout.addLayout(duck_row)

        main_layout.addWidget(self._now_playing_card)

    # -- Playback & Transport Callbacks -------------------------------------

    def _on_play_clicked(self) -> None:
        self._controller.toggle_play_pause()

    def _on_toggle_repeat(self) -> None:
        mode = self._controller.repeat_mode
        if mode == RepeatMode.OFF:
            new_mode = RepeatMode.ALL
            self._repeat_btn.setText(" All")
        elif mode == RepeatMode.ALL:
            new_mode = RepeatMode.ONE
            self._repeat_btn.setText(" One")
        else:
            new_mode = RepeatMode.OFF
            self._repeat_btn.setText(" Off")
        self._controller.set_repeat_mode(new_mode)

    def _on_toggle_shuffle(self) -> None:
        new_shuffle = not self._controller.is_shuffle
        self._controller.set_shuffle(new_shuffle)
        if new_shuffle:
            self._shuffle_btn.setText(" On")
        else:
            self._shuffle_btn.setText(" Off")

    def _on_seek_pressed(self) -> None:
        self._is_seeking = True

    def _on_seek_released(self) -> None:
        if self._controller.current_track:
            fraction = self._seek_slider.value() / 1000.0
            target_sec = fraction * self._controller.current_track.duration_seconds
            self._controller.seek(target_sec)
        self._is_seeking = False

    # -- Playlist Actions ---------------------------------------------------

    def _on_add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Audio Files to Playlist",
            "",
            "Audio Files (*.wav *.mp3 *.flac *.ogg *.m4a);;All Files (*)",
        )
        for f in files:
            self._controller.enqueue_file(Path(f))

    def _on_files_dropped(self, paths: list[str]) -> None:
        for p in paths:
            self._controller.enqueue_file(p, play_when_ready=False)

    def _on_remove_selected(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._controller.remove_track(row)

    def _on_move_up(self) -> None:
        row = self._table.currentRow()
        if row > 0:
            self._controller.move_track(row, row - 1)
            self._table.setCurrentCell(row - 1, 2)

    def _on_move_down(self) -> None:
        row = self._table.currentRow()
        if 0 <= row < self._table.rowCount() - 1:
            self._controller.move_track(row, row + 1)
            self._table.setCurrentCell(row + 1, 2)

    def _on_move_track(self, from_row: int, to_row: int) -> None:
        self._controller.move_track(from_row, to_row)
        self._table.setCurrentCell(to_row, 2)

    def _on_cell_double_clicked(self, row: int, column: int) -> None:
        self._controller.play(row)

    # -- UI Refresh & Timer Tick --------------------------------------------

    def _on_tick(self) -> None:
        status = self._controller.get_playback_status()

        # Update Play/Pause button
        if status["is_playing"]:
            self._play_btn.setIcon(qta.icon("fa5s.pause", color="#ffffff"))
            self._play_btn.setAccessibleName("Pause")
        else:
            self._play_btn.setIcon(qta.icon("fa5s.play", color="#ffffff"))
            self._play_btn.setAccessibleName("Play")

        # Update Track info
        self._track_title.setText(status["title"])
        curr_idx = status["current_index"]
        total = status["playlist_count"]
        if curr_idx >= 0 and total > 0:
            self._track_meta.setText(f"Track {curr_idx + 1} of {total}")
        else:
            self._track_meta.setText("Playlist is empty" if total == 0 else "Ready")
        self._track_count_lbl.setText(f"{total} track{'s' if total != 1 else ''}")

        # Update progress and time labels
        pos = status["position_seconds"]
        dur = status["duration_seconds"]
        self._time_elapsed_lbl.setText(format_time(pos))
        self._time_total_lbl.setText(format_time(dur))

        if not self._is_seeking and dur > 0.0:
            slider_val = int((pos / dur) * 1000)
            self._seek_slider.setValue(slider_val)
        elif dur <= 0.0:
            self._seek_slider.setValue(0)

        # Update active row status in table
        for r in range(self._table.rowCount()):
            status_item = self._table.item(r, 0)
            if status_item is not None:
                if r == curr_idx and status["is_playing"]:
                    status_item.setIcon(qta.icon("fa5s.play", color="#2ea043"))
                    status_item.setText("")
                elif r == curr_idx and status["is_paused"]:
                    status_item.setIcon(qta.icon("fa5s.pause", color=get_theme_color("text_secondary")))
                    status_item.setText("")
                else:
                    status_item.setIcon(QIcon())
                    status_item.setText("")

    def _on_playlist_changed(self) -> None:
        self._refresh_playlist_table()

    def _on_track_changed(self, index: int) -> None:
        if 0 <= index < self._table.rowCount():
            self._table.setCurrentCell(index, 2)

    def _refresh_playlist_table(self) -> None:
        playlist = self._controller.playlist
        curr_idx = self._controller.current_index
        is_playing = self._controller.is_playing

        self._table.setRowCount(len(playlist))
        for i, track in enumerate(playlist):
            # Status icon
            status_item = QTableWidgetItem()
            if i == curr_idx and is_playing:
                status_item.setIcon(qta.icon("fa5s.play", color="#2ea043"))
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item.setFlags(status_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(i, 0, status_item)

            # Number
            num_item = QTableWidgetItem(str(i + 1))
            num_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            num_item.setFlags(num_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(i, 1, num_item)

            # Title
            title_item = QTableWidgetItem(track.title)
            title_item.setFlags(title_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(i, 2, title_item)

            # Duration
            dur_item = QTableWidgetItem(format_time(track.duration_seconds))
            dur_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            dur_item.setFlags(dur_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(i, 3, dur_item)

        if 0 <= curr_idx < len(playlist):
            self._table.setCurrentCell(curr_idx, 2)

    def _on_monitor_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.monitor_enabled", checked)

    def _on_duck_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.ducking.enabled", checked)
        self._duck_threshold_slider.setEnabled(checked)
        self._duck_attenuation_slider.setEnabled(checked)
        self._controller.set_ducking_enabled(checked)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "background_audio.volume":
            self._vol_slider.set_value(float(value))
            self._controller.set_volume(float(value))
        elif path == "background_audio.monitor_volume":
            self._monitor_vol_slider.set_value(float(value))
            self._controller.set_monitor_volume(float(value))
        elif path == "background_audio.monitor_enabled":
            checked = bool(value)
            self._monitor_toggle.set_checked_no_signal(checked)
            self._monitor_vol_slider.setEnabled(checked)
            self._controller.set_monitor_enabled(checked)
        elif path == "background_audio.ducking.enabled":
            checked = bool(value)
            self._duck_toggle.set_checked_no_signal(checked)
            self._duck_threshold_slider.setEnabled(checked)
            self._duck_attenuation_slider.setEnabled(checked)
            self._controller.set_ducking_enabled(checked)
        elif path == "background_audio.ducking.threshold_db":
            val = float(value)
            self._duck_threshold_slider.set_value(val)
            self._controller.set_ducking_threshold(val)
        elif path == "background_audio.ducking.attenuation_db":
            val = float(value)
            self._duck_attenuation_slider.set_value(val)
            self._controller.set_ducking_attenuation(val)
        elif path == "":
            try:
                bg = value["background_audio"]
                if "volume" in bg:
                    vol = float(bg["volume"])
                    self._vol_slider.set_value(vol)
                    self._controller.set_volume(vol)
                if "monitor_volume" in bg:
                    mvol = float(bg["monitor_volume"])
                    self._monitor_vol_slider.set_value(mvol)
                    self._controller.set_monitor_volume(mvol)
                if "monitor_enabled" in bg:
                    menabled = bool(bg["monitor_enabled"])
                    self._monitor_toggle.set_checked_no_signal(menabled)
                    self._monitor_vol_slider.setEnabled(menabled)
                    self._controller.set_monitor_enabled(menabled)
                if "ducking" in bg and isinstance(bg["ducking"], dict):
                    duck = bg["ducking"]
                    if "enabled" in duck:
                        d_enabled = bool(duck["enabled"])
                        self._duck_toggle.set_checked_no_signal(d_enabled)
                        self._duck_threshold_slider.setEnabled(d_enabled)
                        self._duck_attenuation_slider.setEnabled(d_enabled)
                        self._controller.set_ducking_enabled(d_enabled)
                    if "threshold_db" in duck:
                        d_thresh = float(duck["threshold_db"])
                        self._duck_threshold_slider.set_value(d_thresh)
                        self._controller.set_ducking_threshold(d_thresh)
                    if "attenuation_db" in duck:
                        d_atten = float(duck["attenuation_db"])
                        self._duck_attenuation_slider.set_value(d_atten)
                        self._controller.set_ducking_attenuation(d_atten)
            except (KeyError, TypeError):
                pass

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh media player icons for active theme."""
        self._add_files_btn.setIcon(get_icon("fa5s.folder-open", theme_mode=theme_mode))
        self._remove_btn.setIcon(get_icon("fa5s.trash-alt", theme_mode=theme_mode))
        self._move_up_btn.setIcon(get_icon("fa5s.arrow-up", theme_mode=theme_mode))
        self._move_down_btn.setIcon(get_icon("fa5s.arrow-down", theme_mode=theme_mode))
        self._clear_btn.setIcon(get_icon("fa5s.times", theme_mode=theme_mode))
        self._repeat_btn.setIcon(get_icon("fa5s.redo", theme_mode=theme_mode))
        self._shuffle_btn.setIcon(get_icon("fa5s.random", theme_mode=theme_mode))
        self._prev_btn.setIcon(get_icon("fa5s.step-backward", theme_mode=theme_mode))
        self._next_btn.setIcon(get_icon("fa5s.step-forward", theme_mode=theme_mode))
