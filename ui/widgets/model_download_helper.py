"""Shared Qt worker and compact inline download controls for AI model packs."""

from __future__ import annotations

import threading

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QMessageBox,
    QProgressBar,
    QPushButton,
    QWidget,
)

from core.resource_manager import (
    DownloadCancelledError,
    ResourceManager,
)
from ui.accessibility import announce


class ModelDownloadWorker(QThread):
    """Background QThread running ``ResourceManager.download_model_pack``."""

    progress = pyqtSignal(int, int)
    succeeded = pyqtSignal(str)
    cancelled = pyqtSignal(str)
    failed = pyqtSignal(str, str)

    def __init__(
        self,
        pack_id: str,
        resource_manager: ResourceManager | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._pack_id = pack_id
        self._rm = resource_manager or ResourceManager()
        self._cancel_event = threading.Event()

    @property
    def pack_id(self) -> str:
        return self._pack_id

    def cancel(self) -> None:
        """Request cooperative cancellation of the active download."""
        self._cancel_event.set()

    def run(self) -> None:
        try:
            self._rm.download_model_pack(
                self._pack_id,
                progress_cb=lambda done, total: self.progress.emit(done, total),
                cancel_event=self._cancel_event,
            )
        except DownloadCancelledError:
            self.cancelled.emit(self._pack_id)
        except Exception as exc:
            self.failed.emit(self._pack_id, str(exc))
        else:
            self.succeeded.emit(self._pack_id)


class InlineModelDownloadControls(QObject):
    """Provides a compact inline Download button and progress bar for filter cards."""

    models_downloaded = pyqtSignal()
    layout_changed = pyqtSignal()

    def __init__(
        self,
        pack_id: str,
        *,
        accessible_label: str = "Download",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pack_id = pack_id
        self._host = parent
        self._accessible_label = accessible_label
        self._worker: ModelDownloadWorker | None = None

        self.button = QPushButton("Download", parent)
        self.button.setObjectName("SettingsButton")
        self.button.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.button.setAccessibleName(accessible_label)
        self.button.setVisible(False)
        self.button.clicked.connect(self._on_button_clicked)

        self.progress_bar = QProgressBar(parent)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(12)
        self.progress_bar.setAccessibleName("Download Progress")
        self.progress_bar.setVisible(False)

    def set_download_available(self, available: bool) -> None:
        """Show or hide the inline Download button when not actively downloading."""
        is_downloading = self._worker is not None and self._worker.isRunning()
        if is_downloading:
            self.button.setVisible(True)
            return
        self.button.setVisible(available)
        if not available and self.progress_bar.isVisible():
            self.progress_bar.setVisible(False)
            self.layout_changed.emit()

    def _on_button_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.button.setEnabled(False)
            self._worker.cancel()
            announce("Cancelling model download")
            return
        self._start_download()

    def _start_download(self) -> None:
        self._worker = ModelDownloadWorker(self._pack_id, parent=self)
        self._worker.progress.connect(self._on_progress)
        self._worker.succeeded.connect(self._on_succeeded)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.failed.connect(self._on_failed)

        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)
        self.button.setText("Cancel")
        self.button.setAccessibleName("Cancel Download")
        self.layout_changed.emit()
        announce("Downloading models")
        self._worker.start()

    def _on_progress(self, downloaded: int, total: int) -> None:
        if total > 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(min(100, int((downloaded * 100) / total)))
        else:
            self.progress_bar.setRange(0, 0)

    def _reset_ui(self) -> None:
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.button.setEnabled(True)
        self.button.setText("Download")
        self.button.setAccessibleName(self._accessible_label)
        self.layout_changed.emit()

    def _on_succeeded(self, _pack_id: str) -> None:
        self._worker = None
        self._reset_ui()
        announce("Models downloaded successfully")
        self.models_downloaded.emit()

    def _on_cancelled(self, _pack_id: str) -> None:
        self._worker = None
        self._reset_ui()
        announce("Model download cancelled")

    def _on_failed(self, _pack_id: str, error_msg: str) -> None:
        self._worker = None
        self._reset_ui()
        announce(f"Model download failed: {error_msg}")
        parent_win = self._host.window() if self._host is not None else None
        QMessageBox.warning(
            parent_win,
            "Model Download Failed",
            f"Could not download models:\n{error_msg}",
        )

    def cleanup(self) -> None:
        """Cancel any active download before widget destruction."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)
