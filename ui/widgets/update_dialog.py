"""Background update workers and modal update dialog for Audix."""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path

from PyQt6.QtCore import QObject, QSize, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QCursor
from PyQt6.QtWidgets import (
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QWidget,
)

from core.resource_manager import DownloadCancelledError, format_bytes
from core.updater import (
    ReleaseInfo,
    check_for_update,
    download_and_verify_installer,
    launch_installer_detached,
)
from ui.accessibility import announce
from ui.theme import get_icon
from ui.widgets.base_dialog import BaseModalDialog
from utils.constants import get_app_version


class UpdateCheckWorker(QThread):
    """Background QThread querying GitHub Releases for a newer Audix release."""

    update_available = pyqtSignal(object)
    up_to_date = pyqtSignal(str)
    check_failed = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)

    def run(self) -> None:
        try:
            release = check_for_update()
        except Exception as exc:
            self.check_failed.emit(str(exc))
            return
        if release is not None:
            self.update_available.emit(release)
        else:
            self.up_to_date.emit(get_app_version())


class UpdateDownloadWorker(QThread):
    """Background QThread streaming and SHA-256 verifying ``Audix-Setup.exe``."""

    progress = pyqtSignal(int, int)
    succeeded = pyqtSignal(str)
    cancelled = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, release: ReleaseInfo, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._release = release
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation of the update download."""
        self._cancel_event.set()

    def run(self) -> None:
        try:
            installer_path = download_and_verify_installer(
                self._release,
                progress_cb=lambda done, total: self.progress.emit(done, total),
                cancel_event=self._cancel_event,
            )
        except DownloadCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(str(installer_path))


class UpdateDialog(BaseModalDialog):
    """Modal dialog displaying available release notes, download progress, and install launch."""

    install_launched = pyqtSignal()

    def __init__(self, release: ReleaseInfo, parent: QWidget | None = None) -> None:
        super().__init__(
            title="Software Update Available",
            icon_name="fa5s.arrow-circle-up",
            parent=parent,
            min_size=QSize(480, 340),
            default_size=QSize(520, 400),
        )
        self._release = release
        self._worker: UpdateDownloadWorker | None = None

        size_hint = f" ({format_bytes(release.installer_size_bytes)})" if release.installer_size_bytes > 0 else ""
        self._summary_lbl = QLabel(
            f"Audix <b>v{release.version}</b> is available{size_hint}. "
            f"You are currently running <b>v{get_app_version()}</b>.",
            self,
        )
        self._summary_lbl.setWordWrap(True)
        self.body_layout.addWidget(self._summary_lbl)

        self._notes_edit = QPlainTextEdit(self)
        self._notes_edit.setReadOnly(True)
        self._notes_edit.setPlainText(release.release_notes or "No release notes provided.")
        self._notes_edit.setAccessibleName("Release Notes")
        self.body_layout.addWidget(self._notes_edit, stretch=1)

        self._status_lbl = QLabel("", self)
        self._status_lbl.setObjectName("SettingsHintText")
        self._status_lbl.setVisible(False)
        self.body_layout.addWidget(self._status_lbl)

        self._progress_bar = QProgressBar(self)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFixedHeight(14)
        self._progress_bar.setAccessibleName("Update Download Progress")
        self._progress_bar.setVisible(False)
        self.body_layout.addWidget(self._progress_bar)

        self._install_btn = QPushButton(" Download && Install", self)
        self._install_btn.setObjectName("SettingsPrimaryButton")
        self._install_btn.setIcon(get_icon("fa5s.download", color="#ffffff"))
        self._install_btn.setIconSize(QSize(13, 13))
        self._install_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._install_btn.setAccessibleName("Download and Install Update")
        self._install_btn.clicked.connect(self._on_install_clicked)
        self.add_action_button(self._install_btn)

        self._close_btn.setText("Later")
        self._close_btn.setAccessibleName("Later")
        with contextlib.suppress(TypeError, RuntimeError):
            self._close_btn.clicked.disconnect()
        self._close_btn.clicked.connect(self._on_close_or_cancel_clicked)

    def _on_install_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        worker = UpdateDownloadWorker(self._release, parent=self)
        self._worker = worker
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(self._on_download_succeeded)
        worker.cancelled.connect(self._on_download_cancelled)
        worker.failed.connect(self._on_download_failed)

        self._install_btn.setEnabled(False)
        self._close_btn.setText("Cancel")
        self._close_btn.setAccessibleName("Cancel Update Download")
        self._status_lbl.setText("Downloading installer...")
        self._status_lbl.setVisible(True)
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setVisible(True)
        announce(f"Downloading Audix v{self._release.version}")
        worker.start()

    def _on_close_or_cancel_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._close_btn.setEnabled(False)
            self._status_lbl.setText("Cancelling download...")
            self._worker.cancel()
            announce("Cancelling update download")
            return
        self.reject()

    def _on_progress(self, downloaded: int, total: int) -> None:
        if total > 0:
            self._progress_bar.setRange(0, 100)
            pct = min(100, int((downloaded * 100) / total))
            self._progress_bar.setValue(pct)
            self._status_lbl.setText(
                f"Downloading installer: {format_bytes(downloaded)} / {format_bytes(total)} ({pct}%)"
            )
            if pct >= 100:
                self._status_lbl.setText("Verifying SHA-256 signature...")
        else:
            self._progress_bar.setRange(0, 0)
            self._status_lbl.setText(f"Downloading installer: {format_bytes(downloaded)}")

    def _reset_idle_ui(self) -> None:
        self._progress_bar.setVisible(False)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._status_lbl.setVisible(False)
        self._install_btn.setEnabled(True)
        self._close_btn.setEnabled(True)
        self._close_btn.setText("Later")
        self._close_btn.setAccessibleName("Later")
        self._worker = None

    def _on_download_cancelled(self) -> None:
        self._reset_idle_ui()
        announce("Update download cancelled")

    def _on_download_failed(self, error_msg: str) -> None:
        self._reset_idle_ui()
        announce("Update failed")
        QMessageBox.warning(
            self,
            "Update Failed",
            f"Could not download or verify Audix v{self._release.version}:\n\n{error_msg}",
        )

    def _on_download_succeeded(self, installer_path_str: str) -> None:
        self._worker = None
        installer_path = Path(installer_path_str)
        try:
            launch_installer_detached(installer_path)
        except Exception as exc:
            self._reset_idle_ui()
            QMessageBox.warning(
                self,
                "Installer Launch Failed",
                f"Verified installer could not be launched:\n\n{exc}",
            )
            return

        announce("Launching update installer and closing Audix")
        self.install_launched.emit()
        self.accept()

    def reject(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._on_close_or_cancel_clicked()
            return
        super().reject()

    def closeEvent(self, a0: QCloseEvent | None) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)
        super().closeEvent(a0)
