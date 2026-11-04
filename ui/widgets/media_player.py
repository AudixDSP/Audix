"""Media Player & Playlist view for mixing background audio with microphone input."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QObject, QPoint, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFocusEvent,
    QIcon,
    QKeyEvent,
    QMouseEvent,
    QPaintEvent,
    QPainter,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from core.background_audio import BackgroundAudioController, PlaylistItem, RepeatMode
from ui.accessibility import FocusContainerMixin, announce, block_wheel_scroll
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


class PlaylistTable(QListWidget):
    """Accessible playlist widget supporting drag-and-drop import and standard screen reader navigation."""

    def __init__(
        self,
        on_files_dropped_callback,
        on_move_track_callback=None,
        on_play_toggle_callback=None,
        on_delete_track_callback=None,
        parent: QWidget | None = None,
        *,
        on_move_up_callback=None,
        on_move_down_callback=None,
    ) -> None:
        super().__init__(parent)
        self._on_files_dropped = on_files_dropped_callback
        self._on_move_track = on_move_track_callback
        self._on_play_toggle = on_play_toggle_callback
        self._on_delete_track = on_delete_track_callback
        self._on_move_up = on_move_up_callback
        self._on_move_down = on_move_down_callback
        if self._on_move_up is None and self._on_move_track is not None:
            self._on_move_up = lambda r: self._on_move_track(r, r - 1)
        if self._on_move_down is None and self._on_move_track is not None:
            self._on_move_down = lambda r: self._on_move_track(r, r + 1)

        self.setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QListWidget.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.setObjectName("PlaylistTable")
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setAccessibleName("Playlist")

    def rowCount(self) -> int:  # noqa: N802
        return self.count()

    def setRowCount(self, count: int) -> None:  # noqa: N802
        pass

    def setCurrentCell(self, row: int, col: int = 0) -> None:  # noqa: N802
        if 0 <= row < self.count():
            self.setCurrentRow(row)

    def focus_track(self, index: int) -> None:
        """Select, focus, and ensure visible the specified playlist track row."""
        if 0 <= index < self.count():
            self.setCurrentRow(index)
            it = self.item(index)
            if it is not None:
                self.scrollToItem(it)

    def item(self, row: int, col: int | None = None) -> QListWidgetItem | None:  # noqa: N802
        return super().item(row)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        modifiers = event.modifiers()

        # Alt + Up / Alt + Down -> Reorder track up / down
        if modifiers & Qt.KeyboardModifier.AltModifier:
            if key == Qt.Key.Key_Up:
                row = self.currentRow()
                if row > 0 and self._on_move_up:
                    self._on_move_up(row)
                    event.accept()
                    return
            elif key == Qt.Key.Key_Down:
                row = self.currentRow()
                if 0 <= row < self.count() - 1 and self._on_move_down:
                    self._on_move_down(row)
                    event.accept()
                    return

        # Enter / Space -> Toggle Play / Pause on selected track
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            row = self.currentRow()
            if row >= 0 and self._on_play_toggle:
                self._on_play_toggle(row)
                event.accept()
                return

        # Delete -> Remove track
        elif key == Qt.Key.Key_Delete:
            row = self.currentRow()
            if row >= 0 and self._on_delete_track:
                self._on_delete_track(row)
                event.accept()
                return

        # Tab -> Exit list cleanly to next control
        elif key == Qt.Key.Key_Tab and not bool(modifiers & Qt.KeyboardModifier.ShiftModifier):
            self.focusNextChild()
            event.accept()
            return

        # Shift+Tab or Backtab -> Exit list cleanly to previous control
        elif key == Qt.Key.Key_Backtab or (
            key == Qt.Key.Key_Tab and bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        ):
            self.focusPreviousChild()
            event.accept()
            return

        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:  # noqa: N802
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
            if paths and self._on_files_dropped:
                self._on_files_dropped(paths)
                event.acceptProposedAction()
                return

        if event.source() is self:
            source_row = self.currentRow()
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            target_item = self.itemAt(pos)
            target_row = self.row(target_item) if target_item is not None else self.count() - 1

            if source_row >= 0 and target_row >= 0 and source_row != target_row:
                if self._on_move_track:
                    self._on_move_track(source_row, target_row)
            event.acceptProposedAction()
            return

        super().dropEvent(event)


class PlaybackSeekSlider(QWidget):
    """Custom progress seek slider that speaks only the current playback time when changed."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ProgressSlider")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Playback Position")
        self.setAccessibleDescription("")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFixedHeight(24)
        block_wheel_scroll(self)

        self._seek_callback = None
        self._get_time_callback = None
        self._is_scrubbing = False
        self._pos: float = 0.0
        self._dur: float = 0.0

    def set_callbacks(self, seek_cb, get_time_cb) -> None:
        self._seek_callback = seek_cb
        self._get_time_callback = get_time_cb

    def is_scrubbing(self) -> bool:
        return self._is_scrubbing

    def update_position(self, pos: float, dur: float, force: bool = False) -> None:
        """Update slider visual position on timer tick without triggering screen reader speech."""
        if self._is_scrubbing and not force:
            return
        self._pos = pos
        self._dur = dur
        self.update()

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusInEvent(event)
        if self._get_time_callback:
            pos, dur = self._get_time_callback()
            if dur > 0.0:
                announce(f"{format_time(pos)} of {format_time(dur)}", self)
            else:
                announce(format_time(pos), self)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        modifiers = event.modifiers()

        if key in (
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_PageUp,
            Qt.Key.Key_PageDown,
            Qt.Key.Key_Home,
            Qt.Key.Key_End,
        ):
            if self._get_time_callback and self._seek_callback:
                pos, dur = self._get_time_callback()
                if dur > 0.0:
                    if key == Qt.Key.Key_Home:
                        new_pos = 0.0
                    elif key == Qt.Key.Key_End:
                        new_pos = dur
                    else:
                        if bool(modifiers & Qt.KeyboardModifier.ShiftModifier):
                            step = 1.0
                        elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown) or bool(
                            modifiers & Qt.KeyboardModifier.ControlModifier
                        ):
                            step = 20.0
                        else:
                            step = 5.0

                        if key in (Qt.Key.Key_Left, Qt.Key.Key_PageDown):
                            new_pos = max(0.0, pos - step)
                        else:
                            new_pos = min(dur, pos + step)

                    self._seek_callback(new_pos)
                    self.update_position(new_pos, dur, force=True)
                    # ONLY speak the current time, no extra labels or duration
                    announce(format_time(new_pos), self)
                    event.accept()
                    return

        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._is_scrubbing = True
            pos_x = event.position().x() if hasattr(event, "position") else event.x()
            self._seek_from_pixel(pos_x)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._is_scrubbing:
            pos_x = event.position().x() if hasattr(event, "position") else event.x()
            self._seek_from_pixel(pos_x)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._is_scrubbing = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _seek_from_pixel(self, x: float) -> None:
        w = self.rect().width()
        if w > 0 and self._dur > 0.0 and self._seek_callback:
            ratio = max(0.0, min(1.0, x / float(w)))
            target_sec = ratio * self._dur
            self._seek_callback(target_sec)
            self.update_position(target_sec, self._dur, force=True)
            announce(format_time(target_sec), self)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect()
        w = rect.width()
        h = rect.height()

        groove_h = 6
        groove_y = (h - groove_h) // 2

        groove_color = QColor(get_theme_color("slider_groove") or "#30363d")
        fill_color = QColor(get_theme_color("accent") or "#e94560")
        thumb_color = QColor("#ffffff")

        # 1. Background Groove
        groove_rect = QRect(0, groove_y, w, groove_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(groove_color)
        painter.drawRoundedRect(groove_rect, 3, 3)

        # 2. Filled Progress Bar
        ratio = max(0.0, min(1.0, (self._pos / self._dur))) if self._dur > 0.0 else 0.0
        fill_w = int(ratio * w)
        if fill_w > 0:
            fill_rect = QRect(0, groove_y, fill_w, groove_h)
            painter.setBrush(fill_color)
            painter.drawRoundedRect(fill_rect, 3, 3)

        # 3. Thumb Handle
        thumb_radius = 7
        thumb_x = max(thumb_radius, min(w - thumb_radius, int(ratio * w)))
        thumb_y = h // 2

        # Outer ring
        painter.setBrush(fill_color)
        painter.drawEllipse(QPoint(thumb_x, thumb_y), thumb_radius, thumb_radius)

        # Inner core
        painter.setBrush(thumb_color)
        painter.drawEllipse(QPoint(thumb_x, thumb_y), thumb_radius - 2, thumb_radius - 2)

        # 4. Keyboard focus indicator
        if self.hasFocus():
            painter.setPen(QColor(get_theme_color("accent") or "#e94560"))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 4, 4)

        painter.end()


class MediaPlayerPanel(QWidget, FocusContainerMixin):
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
        self._bus_checkboxes: dict[str, QCheckBox] = {}
        self._bus_checkboxes_layout: QLayout | None = None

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
        self._refresh_bus_routing_checkboxes()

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
        self._remove_btn.setAccessibleName("Remove Track")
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
        self._clear_btn.clicked.connect(self._on_clear_playlist)
        tb_row.addWidget(self._clear_btn)

        main_layout.addLayout(tb_row)

        # ── 2. Middle Section: Playlist List Widget ───────────────────────
        self._table = PlaylistTable(
            self._on_files_dropped,
            self._on_move_track,
            self._on_track_toggle_play,
            self._on_remove_idx,
            self,
            on_move_up_callback=self._on_move_up_idx,
            on_move_down_callback=self._on_move_down_idx,
        )
        self._table.itemDoubleClicked.connect(
            lambda item: self._on_track_toggle_play(self._table.row(item))
        )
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

        self._seek_slider = PlaybackSeekSlider(self)
        self._seek_slider.set_callbacks(
            self._controller.seek,
            self._get_playback_time,
        )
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

        vol_min = float(self._bridge.get("background_audio", "volume_min"))
        vol_max = float(self._bridge.get("background_audio", "volume_max"))
        vol_step = float(self._bridge.get("background_audio", "volume_step"))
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
        mon_min = float(self._bridge.get("background_audio", "monitor_volume_min"))
        mon_max = float(self._bridge.get("background_audio", "monitor_volume_max"))
        mon_step = float(self._bridge.get("background_audio", "monitor_volume_step"))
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

        # 3. Target Buses Column (Multi-Bus Routing Selector)
        routing_col = QVBoxLayout()
        routing_col.setSpacing(4)
        routing_header = QHBoxLayout()
        routing_header.setSpacing(6)
        routing_lbl = QLabel("BUS ROUTING")
        routing_lbl.setObjectName("SectionHeaderLabel")
        routing_header.addWidget(routing_lbl)
        routing_header.addStretch()
        routing_col.addLayout(routing_header)

        self._bus_checkboxes_container = QWidget()
        self._bus_checkboxes_container.setStyleSheet(
            """
            QCheckBox#BusRoutingCheckBox {
                font-size: 11px;
                font-weight: 500;
                spacing: 5px;
                padding: 1px 2px;
            }
            QCheckBox#BusRoutingCheckBox::indicator {
                width: 14px;
                height: 14px;
            }
            """
        )
        self._bus_checkboxes_layout = QHBoxLayout(self._bus_checkboxes_container)
        self._bus_checkboxes_layout.setContentsMargins(0, 4, 0, 4)
        self._bus_checkboxes_layout.setSpacing(8)
        self._bus_checkboxes: dict[str, QCheckBox] = {}
        routing_col.addWidget(self._bus_checkboxes_container)
        routing_col.addStretch()
        audio_routing_layout.addLayout(routing_col)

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

        self.set_focus_root_layout(main_layout)
        self._sync_panel_tab_order()

    def _refresh_bus_routing_checkboxes(self) -> None:
        """Dynamically populate target bus checkboxes based on registered buses."""
        if self._bus_checkboxes_layout is None:
            return
        while self._bus_checkboxes_layout.count() > 0:
            item = self._bus_checkboxes_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self._bus_checkboxes.clear()

        buses = self._bridge.get_buses()
        target_buses = self._controller.target_buses
        if target_buses is None:
            target_buses = []

        for bus_id, bus_info in buses.items():
            name = bus_info.get("name", bus_id)
            cb = QCheckBox(name)
            cb.setObjectName("BusRoutingCheckBox")
            cb.setAccessibleName(name)
            cb.setChecked(bus_id in target_buses)
            cb.toggled.connect(lambda checked, b=bus_id: self._on_bus_routing_toggled(b, checked))
            self._bus_checkboxes[bus_id] = cb
            self._bus_checkboxes_layout.addWidget(cb)
        self._bus_checkboxes_layout.addStretch(1)
        self._sync_panel_tab_order()

    def _on_bus_routing_toggled(self, bus_id: str, checked: bool) -> None:
        selected = [b_id for b_id, cb in self._bus_checkboxes.items() if cb.isChecked()]
        self._bridge.set("background_audio.target_buses", selected)

    def _sync_panel_tab_order(self) -> None:
        """Chain Tab order across all controls with standard playlist navigation."""
        self.sync_dynamic_focus_chain(
            [
                self._add_files_btn,
                self._remove_btn,
                self._move_up_btn,
                self._move_down_btn,
                self._clear_btn,
            ],
            self._table,
            self._seek_slider,
            [
                self._repeat_btn,
                self._shuffle_btn,
                self._prev_btn,
                self._play_btn,
                self._next_btn,
            ],
            self._vol_slider.slider_widget,
            self._monitor_toggle,
            self._monitor_vol_slider.slider_widget,
            list(self._bus_checkboxes.values()),
            self._duck_toggle,
            self._duck_threshold_slider.slider_widget,
            self._duck_attenuation_slider.slider_widget,
        )

    # -- Playback & Transport Callbacks -------------------------------------

    def _get_playback_time(self) -> tuple[float, float]:
        status = self._controller.get_playback_status()
        return (status["position_seconds"], status["duration_seconds"])

    def _on_play_clicked(self) -> None:
        self._controller.toggle_play_pause()

    def _on_toggle_repeat(self) -> None:
        mode = self._controller.repeat_mode
        if mode == RepeatMode.OFF:
            new_mode = RepeatMode.ALL
            self._repeat_btn.setText(" All")
            announce("Repeat All", self)
        elif mode == RepeatMode.ALL:
            new_mode = RepeatMode.ONE
            self._repeat_btn.setText(" One")
            announce("Repeat One", self)
        else:
            new_mode = RepeatMode.OFF
            self._repeat_btn.setText(" Off")
            announce("Repeat Off", self)
        self._controller.set_repeat_mode(new_mode)

    def _on_toggle_shuffle(self) -> None:
        new_shuffle = not self._controller.is_shuffle
        self._controller.set_shuffle(new_shuffle)
        if new_shuffle:
            self._shuffle_btn.setText(" On")
            announce("Shuffle On", self)
        else:
            self._shuffle_btn.setText(" Off")
            announce("Shuffle Off", self)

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
        if files:
            announce(f"Added {len(files)} file{'s' if len(files) != 1 else ''} to playlist", self)

    def _on_files_dropped(self, paths: list[str]) -> None:
        for p in paths:
            self._controller.enqueue_file(p, play_when_ready=False)
        if paths:
            announce(f"Added {len(paths)} file{'s' if len(paths) != 1 else ''} to playlist", self)

    def _on_remove_selected(self, row: int | None = None) -> None:
        target_row = row if isinstance(row, int) and not isinstance(row, bool) else self._table.currentRow()
        if target_row >= 0:
            self._on_remove_idx(target_row)

    def _on_remove_idx(self, row: int) -> None:
        if 0 <= row < self._table.count():
            self._controller.remove_track(row)
            announce("Removed track from playlist", self)
            next_idx = min(row, self._table.count() - 2)
            if next_idx >= 0:
                self._table.focus_track(next_idx)

    def _on_move_up_idx(self, row: int) -> None:
        if row > 0:
            new_row = row - 1
            self._controller.move_track(row, new_row)
            self._refresh_playlist_table(target_row=new_row)
            playlist = self._controller.playlist
            title = playlist[new_row].title if 0 <= new_row < len(playlist) else "track"
            announce(f"Moved {title} to position {new_row + 1}", self)

    def _on_move_down_idx(self, row: int) -> None:
        if 0 <= row < self._table.count() - 1:
            new_row = row + 1
            self._controller.move_track(row, new_row)
            self._refresh_playlist_table(target_row=new_row)
            playlist = self._controller.playlist
            title = playlist[new_row].title if 0 <= new_row < len(playlist) else "track"
            announce(f"Moved {title} to position {new_row + 1}", self)

    def _on_clear_playlist(self) -> None:
        self._controller.clear_playlist()
        self._refresh_playlist_table()
        announce("Playlist cleared", self)

    def _on_move_up(self) -> None:
        row = self._table.currentRow()
        if row > 0:
            self._on_move_up_idx(row)

    def _on_move_down(self) -> None:
        row = self._table.currentRow()
        if 0 <= row < self._table.count() - 1:
            self._on_move_down_idx(row)

    def _on_move_track(self, from_row: int, to_row: int) -> None:
        if 0 <= from_row < self._table.count() and 0 <= to_row < self._table.count() and from_row != to_row:
            self._controller.move_track(from_row, to_row)
            self._refresh_playlist_table(target_row=to_row)
            playlist = self._controller.playlist
            title = playlist[to_row].title if 0 <= to_row < len(playlist) else "track"
            announce(f"Moved {title} to position {to_row + 1}", self)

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
        self._seek_slider.update_position(pos, dur)

        # Update active row item status in table
        for r in range(self._table.count()):
            item = self._table.item(r)
            if not item:
                continue
            orig_title = item.data(Qt.ItemDataRole.UserRole)
            orig_dur = item.data(Qt.ItemDataRole.UserRole + 1)
            if orig_title is None:
                continue

            dur_str = format_time(orig_dur) if orig_dur else "--:--"
            is_active = (r == curr_idx)
            if is_active:
                if status["is_playing"] and not status["is_paused"]:
                    prefix = "[Playing] "
                    icon = qta.icon("fa5s.volume-up", color="#e94560")
                elif status["is_paused"]:
                    prefix = "[Paused] "
                    icon = qta.icon("fa5s.pause", color="#e94560")
                else:
                    prefix = ""
                    icon = qta.icon("fa5s.music", color="#8b949e")
            else:
                prefix = ""
                icon = qta.icon("fa5s.music", color="#8b949e")

            new_text = f"{prefix}{r + 1}. {orig_title}  ({dur_str})"
            if item.text() != new_text:
                item.setText(new_text)
                item.setIcon(icon)

    def _on_playlist_changed(self) -> None:
        self._refresh_playlist_table()

    def _on_track_changed(self, index: int) -> None:
        if 0 <= index < self._table.count():
            self._table.setCurrentRow(index)

    def _on_track_toggle_play(self, index: int) -> None:
        status = self._controller.get_playback_status()
        curr_idx = status["current_index"]
        is_playing = status["is_playing"]
        is_paused = status["is_paused"]

        if curr_idx == index:
            if is_playing and not is_paused:
                self._controller.pause()
                announce("Paused", self)
            elif is_paused:
                self._controller.resume()
                announce("Playing", self)
            else:
                self._controller.play(index)
        else:
            self._controller.play(index)

    def _refresh_playlist_table(self, target_row: int | None = None) -> None:
        playlist = self._controller.playlist
        curr_idx = self._controller.current_index
        is_playing = self._controller.is_playing
        is_paused = self._controller.is_paused

        prev_selected = self._table.currentRow()
        self._table.clear()

        for i, track in enumerate(playlist):
            dur = track.duration_seconds
            dur_str = format_time(dur) if dur > 0.0 else "--:--"
            is_active = (i == curr_idx)
            if is_active:
                if is_playing and not is_paused:
                    prefix = "[Playing] "
                    icon = qta.icon("fa5s.volume-up", color="#e94560")
                elif is_paused:
                    prefix = "[Paused] "
                    icon = qta.icon("fa5s.pause", color="#e94560")
                else:
                    prefix = ""
                    icon = qta.icon("fa5s.music", color="#8b949e")
            else:
                prefix = ""
                icon = qta.icon("fa5s.music", color="#8b949e")

            text = f"{prefix}{i + 1}. {track.title}  ({dur_str})"
            item = QListWidgetItem(icon, text)
            item.setData(Qt.ItemDataRole.UserRole, track.title)
            item.setData(Qt.ItemDataRole.UserRole + 1, dur)
            self._table.addItem(item)

        if self._table.count() > 0:
            if target_row is not None and 0 <= target_row < self._table.count():
                self._table.focus_track(target_row)
            else:
                sel = curr_idx if curr_idx >= 0 else (prev_selected if 0 <= prev_selected < self._table.count() else 0)
                self._table.focus_track(sel)

        self._sync_panel_tab_order()

    def _on_monitor_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.monitor_enabled", checked)

    def _on_duck_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.ducking.enabled", checked)
        self._duck_threshold_slider.setEnabled(checked)
        self._duck_attenuation_slider.setEnabled(checked)
        self._controller.set_ducking_enabled(checked)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path in ("bus.added", "bus.deleted") or (path.startswith("buses.") and path.endswith(".name")):
            self._refresh_bus_routing_checkboxes()
        elif path == "background_audio.volume":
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
        elif path == "background_audio.target_buses":
            targets = list(value) if isinstance(value, list) else []
            for b_id, cb in self._bus_checkboxes.items():
                cb.blockSignals(True)
                cb.setChecked(b_id in targets)
                cb.blockSignals(False)
        elif path == "":
            self._refresh_bus_routing_checkboxes()
            try:
                bg = value["background_audio"]
                if "target_buses" in bg and isinstance(bg["target_buses"], list):
                    targets = list(bg["target_buses"])
                    for b_id, cb in self._bus_checkboxes.items():
                        cb.blockSignals(True)
                        cb.setChecked(b_id in targets)
                        cb.blockSignals(False)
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
                # Boundary: ducking config section missing or malformed; retain current slider settings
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
        self._refresh_playlist_table()
