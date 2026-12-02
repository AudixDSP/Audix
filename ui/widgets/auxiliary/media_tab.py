"""Media Player tab for Auxiliary Inputs panel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import qtawesome as qta
from PyQt6 import sip
from PyQt6.QtCore import QObject, QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.auxiliary import BackgroundAudioController, RepeatMode
from ui.accessibility import FocusContainerMixin, announce, sync_tab_order
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon
from ui.widgets.auxiliary.playlist_widgets import PlaybackSeekSlider, PlaylistTable, format_time
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class BackgroundAudioBridge(QObject):
    """Thread-safe bridge that re-emits raw Python callbacks as queued Qt signals."""

    track_changed = pyqtSignal(int)
    playlist_changed = pyqtSignal()

    def __init__(self, controller: BackgroundAudioController, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._subscribed = True
        controller.subscribe_track_changed(self._on_track_changed)
        controller.subscribe_playlist_changed(self._on_playlist_changed)

    def close(self) -> None:
        """Unsubscribe from controller callbacks before QObject destruction."""
        if self._subscribed:
            self._subscribed = False
            self._controller.unsubscribe_track_changed(self._on_track_changed)
            self._controller.unsubscribe_playlist_changed(self._on_playlist_changed)

    def _on_track_changed(self, index: int) -> None:
        if not self._subscribed or sip.isdeleted(self):
            return
        self.track_changed.emit(index)

    def _on_playlist_changed(self) -> None:
        if not self._subscribed or sip.isdeleted(self):
            return
        self.playlist_changed.emit()


class MediaPlayerTab(QWidget, FocusContainerMixin):
    """Media Player tab containing playlist management and transport controls."""

    def __init__(
        self,
        bridge: ConfigBridge,
        controller: BackgroundAudioController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._controller = controller
        self._last_is_playing: bool | None = None
        self._refresh_cached_icons()

        self._setup_ui()

        # Thread-safe callback bridge
        self._audio_bridge = BackgroundAudioBridge(controller, parent=self)
        self._audio_bridge.playlist_changed.connect(self._on_playlist_changed)
        self._audio_bridge.track_changed.connect(self._on_track_changed)
        self._bridge.config_changed.connect(self._on_config_changed)

        self._refresh_playlist_table()

    def _refresh_cached_icons(self) -> None:
        self._icon_play = qta.icon("fa5s.play", color="#ffffff")
        self._icon_pause = qta.icon("fa5s.pause", color="#ffffff")
        self._icon_row_playing = qta.icon("fa5s.volume-up", color="#e94560")
        self._icon_row_paused = qta.icon("fa5s.pause", color="#e94560")
        self._icon_row_idle = qta.icon("fa5s.music", color="#8b949e")

    def cleanup(self) -> None:
        """Close background audio callback bridge on shutdown."""
        self._audio_bridge.close()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(10)

        # ── 0. Media Player Source Bar (Toggle + Volume) ──────────────
        source_card = QFrame()
        source_card.setObjectName("FilterCard")
        source_row = QHBoxLayout(source_card)
        source_row.setContentsMargins(14, 8, 14, 8)
        source_row.setSpacing(12)

        media_lbl = QLabel("MEDIA PLAYER")
        media_lbl.setObjectName("SectionHeaderLabel")
        source_row.addWidget(media_lbl)

        is_media_enabled = bool(self._bridge.get("background_audio", "media_player", "enabled"))
        self._media_toggle = ToggleSwitch(checked=is_media_enabled)
        self._media_toggle.setAccessibleName("Media Player")
        self._media_toggle.toggled_signal.connect(self._on_media_enabled_toggled)
        source_row.addWidget(self._media_toggle)

        media_vol = float(self._bridge.get("background_audio", "media_player", "volume"))
        vol_min = float(self._bridge.get("routing_matrix", "volume_min"))
        vol_max = float(self._bridge.get("routing_matrix", "volume_max"))
        vol_step = float(self._bridge.get("routing_matrix", "volume_step"))
        self._media_vol_slider = ParamSlider(
            "Media Vol",
            vol_min,
            vol_max,
            media_vol,
            step=vol_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._media_vol_slider.setAccessibleName("Media Volume")
        self._media_vol_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._media_vol_slider.setEnabled(is_media_enabled)
        self._media_vol_slider.value_changed.connect(lambda v: self._bridge.set("background_audio.media_player.volume", v))
        self._media_toggle.toggled_signal.connect(self._media_vol_slider.setEnabled)
        source_row.addWidget(self._media_vol_slider, stretch=1)
        layout.addWidget(source_card)

        # ── 1. Playlist Action Toolbar ────────────────────────────────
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

        layout.addLayout(tb_row)

        # ── 2. Playlist Table / Empty State Stack ─────────────────────
        self._playlist_stack = QStackedWidget(self)

        self._empty_state = QFrame(self._playlist_stack)
        self._empty_state.setObjectName("FilterCard")
        self._empty_state.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        empty_layout = QVBoxLayout(self._empty_state)
        empty_layout.setContentsMargins(24, 24, 24, 24)
        empty_layout.setSpacing(10)
        empty_layout.addStretch(1)

        self._empty_icon_lbl = QLabel(self._empty_state)
        self._empty_icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_icon_lbl.setStyleSheet("background: transparent;")
        self._empty_icon_lbl.setPixmap(get_icon("fa5s.music").pixmap(QSize(28, 28)))
        self._empty_icon_lbl.setAccessibleName("")
        empty_layout.addWidget(self._empty_icon_lbl)

        self._empty_text_lbl = QLabel(
            "No audio files added — click 'Add Audio Files...' to build a playlist",
            self._empty_state,
        )
        self._empty_text_lbl.setObjectName("PageSubtitle")
        self._empty_text_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_text_lbl.setWordWrap(True)
        self._empty_text_lbl.setStyleSheet("background: transparent;")
        self._empty_text_lbl.setAccessibleName(
            "No audio files added. Click Add Audio Files to build a playlist."
        )
        empty_layout.addWidget(self._empty_text_lbl)
        empty_layout.addStretch(1)

        self._table = PlaylistTable(
            self._on_files_dropped,
            self._on_move_track,
            self._on_track_toggle_play,
            self._on_remove_idx,
            self,
            on_move_up_callback=self._on_move_up_idx,
            on_move_down_callback=self._on_move_down_idx,
        )
        self._table.itemDoubleClicked.connect(lambda item: self._on_track_toggle_play(self._table.row(item)))

        self._playlist_stack.addWidget(self._empty_state)
        self._playlist_stack.addWidget(self._table)
        self._playlist_stack.setCurrentIndex(0)
        layout.addWidget(self._playlist_stack, stretch=1)

        # ── 3. Transport Card ─────────────────────────────────────────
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

        # Transport Buttons Row
        controls_row = QHBoxLayout()
        controls_row.setSpacing(10)

        # Repeat Button
        repeat_labels = {
            RepeatMode.OFF: " Off",
            RepeatMode.ALL: " All",
            RepeatMode.ONE: " One",
        }
        self._repeat_btn = QPushButton(repeat_labels.get(self._controller.repeat_mode, " Off"))
        self._repeat_btn.setObjectName("SettingsButton")
        self._repeat_btn.setIcon(get_icon("fa5s.redo"))
        self._repeat_btn.setIconSize(QSize(13, 13))
        self._repeat_btn.setAccessibleName("Repeat")
        self._repeat_btn.clicked.connect(self._on_toggle_repeat)
        controls_row.addWidget(self._repeat_btn)

        # Shuffle Button
        self._shuffle_btn = QPushButton(" Shuffle: On" if self._controller.is_shuffle else " Shuffle: Off")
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
        self._play_btn.setIcon(self._icon_play)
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
        card_layout.addLayout(controls_row)

        layout.addWidget(self._now_playing_card)

        self.set_focus_root_layout(layout)
        self._sync_tab_focus()

    def _sync_tab_focus(self) -> None:
        """Chain Tab order across playlist controls."""
        chain: list[Any] = [
            self._media_toggle,
            self._media_vol_slider.slider_widget,
            [
                self._add_files_btn,
                self._remove_btn,
                self._move_up_btn,
                self._move_down_btn,
                self._clear_btn,
            ],
        ]
        if self._table.count() > 0:
            chain.append(self._table)
        chain.extend(
            [
                self._seek_slider,
                [
                    self._repeat_btn,
                    self._shuffle_btn,
                    self._prev_btn,
                    self._play_btn,
                    self._next_btn,
                ],
            ]
        )
        sync_tab_order(*chain)

    def _on_media_enabled_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.media_player.enabled", checked)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "background_audio.media_player.enabled":
            checked = bool(value)
            self._media_toggle.set_checked_no_signal(checked)
            self._media_vol_slider.setEnabled(checked)
            self._sync_tab_focus()
        elif path == "background_audio.media_player.volume":
            self._media_vol_slider.set_value(float(value))
        elif path == "" and isinstance(value, dict):
            bg = value.get("background_audio")
            mp = bg.get("media_player") if isinstance(bg, dict) else None
            if isinstance(mp, dict):
                if "enabled" in mp:
                    mp_en = bool(mp["enabled"])
                    self._media_toggle.set_checked_no_signal(mp_en)
                    self._media_vol_slider.setEnabled(mp_en)
                    self._sync_tab_focus()
                if "volume" in mp:
                    self._media_vol_slider.set_value(float(mp["volume"]))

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
            self._shuffle_btn.setText(" Shuffle: On")
            announce("Shuffle On", self)
        else:
            self._shuffle_btn.setText(" Shuffle: Off")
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
            next_idx = min(row, self._table.count() - 1)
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

    def on_tick(self) -> None:
        """Periodic tick (~12 fps) for transport updates."""
        status = self._controller.get_playback_status()

        # Update Play/Pause button only when play state changes
        is_playing = bool(status["is_playing"])
        if is_playing != self._last_is_playing:
            self._last_is_playing = is_playing
            if is_playing:
                self._play_btn.setIcon(self._icon_pause)
                self._play_btn.setAccessibleName("Pause")
            else:
                self._play_btn.setIcon(self._icon_play)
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
            is_active = r == curr_idx
            if is_active:
                if status["is_playing"] and not status["is_paused"]:
                    prefix = "[Playing] "
                    icon = self._icon_row_playing
                elif status["is_paused"]:
                    prefix = "[Paused] "
                    icon = self._icon_row_paused
                else:
                    prefix = ""
                    icon = self._icon_row_idle
            else:
                prefix = ""
                icon = self._icon_row_idle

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
            is_active = i == curr_idx
            if is_active:
                if is_playing and not is_paused:
                    prefix = "[Playing] "
                    icon = self._icon_row_playing
                elif is_paused:
                    prefix = "[Paused] "
                    icon = self._icon_row_paused
                else:
                    prefix = ""
                    icon = self._icon_row_idle
            else:
                prefix = ""
                icon = self._icon_row_idle

            text = f"{prefix}{i + 1}. {track.title}  ({dur_str})"
            item = QListWidgetItem(icon, text)
            item.setData(Qt.ItemDataRole.UserRole, track.title)
            item.setData(Qt.ItemDataRole.UserRole + 1, dur)
            self._table.addItem(item)

        if self._table.count() > 0:
            self._playlist_stack.setCurrentIndex(1)
            if target_row is not None and 0 <= target_row < self._table.count():
                self._table.focus_track(target_row)
            else:
                sel = curr_idx if curr_idx >= 0 else (prev_selected if 0 <= prev_selected < self._table.count() else 0)
                self._table.focus_track(sel)
        else:
            self._playlist_stack.setCurrentIndex(0)

        self._sync_tab_focus()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh media player icons for active theme."""
        self._refresh_cached_icons()
        self._last_is_playing = None
        self._play_btn.setIcon(self._icon_pause if self._controller.is_playing else self._icon_play)
        self._add_files_btn.setIcon(get_icon("fa5s.folder-open", theme_mode=theme_mode))
        self._remove_btn.setIcon(get_icon("fa5s.trash-alt", theme_mode=theme_mode))
        self._move_up_btn.setIcon(get_icon("fa5s.arrow-up", theme_mode=theme_mode))
        self._move_down_btn.setIcon(get_icon("fa5s.arrow-down", theme_mode=theme_mode))
        self._clear_btn.setIcon(get_icon("fa5s.times", theme_mode=theme_mode))
        self._repeat_btn.setIcon(get_icon("fa5s.redo", theme_mode=theme_mode))
        self._shuffle_btn.setIcon(get_icon("fa5s.random", theme_mode=theme_mode))
        self._prev_btn.setIcon(get_icon("fa5s.step-backward", theme_mode=theme_mode))
        self._next_btn.setIcon(get_icon("fa5s.step-forward", theme_mode=theme_mode))
        self._empty_icon_lbl.setPixmap(get_icon("fa5s.music", theme_mode=theme_mode).pixmap(QSize(28, 28)))
        self._refresh_playlist_table()
