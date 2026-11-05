"""Playlist table and playback seek slider widgets for Auxiliary Inputs."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PyQt6.QtCore import QPoint, QRect, Qt
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFocusEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
)
from PyQt6.QtWidgets import QListWidget, QListWidgetItem, QWidget

from ui.accessibility import announce, block_wheel_scroll
from ui.theme import get_theme_color


def format_time(seconds: float) -> str:
    """Format seconds into MM:SS string."""
    mins = int(seconds) // 60
    secs = int(seconds) % 60
    return f"{mins:02d}:{secs:02d}"


class PlaylistTable(QListWidget):
    """Accessible playlist widget supporting drag-and-drop import and standard screen reader navigation."""

    def __init__(
        self,
        on_files_dropped_callback: Callable[[list[str]], None] | None = None,
        on_move_track_callback: Callable[[int, int], None] | None = None,
        on_play_toggle_callback: Callable[[int], None] | None = None,
        on_delete_track_callback: Callable[[int], None] | None = None,
        parent: QWidget | None = None,
        *,
        on_move_up_callback: Callable[[int], None] | None = None,
        on_move_down_callback: Callable[[int], None] | None = None,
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

        self._seek_callback: Callable[[float], None] | None = None
        self._get_time_callback: Callable[[], tuple[float, float]] | None = None
        self._is_scrubbing = False
        self._pos: float = 0.0
        self._dur: float = 0.0

    def set_callbacks(
        self,
        seek_cb: Callable[[float], None],
        get_time_cb: Callable[[], tuple[float, float]],
    ) -> None:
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
