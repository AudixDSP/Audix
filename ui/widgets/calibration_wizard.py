"""Accessible Auto-Calibrate Wizard modal dialog for microphone and room profiling.

Guides the user through:
1. Overview & Bus confirmation
2. Room Silence capture (configured countdown + live dB meter)
3. Normal Speech capture (configured countdown + sample sentence + live dB meter)
4. Review & Apply page with Current vs Recommended table, per-item checkboxes,
   Apply, Undo, and Save as Preset controls.
"""

from __future__ import annotations

import html
import threading
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QCursor
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.calibration_session import (
    PHASE_SILENCE,
    PHASE_SPEECH,
    CalibrationSession,
    CalibrationTap,
)
from dsp.calibration import (
    AcousticMetrics,
    CalibrationPlan,
    SilenceMetrics,
    SpeechMetrics,
    analyze_silence,
    analyze_speech,
    build_calibration_plan,
)
from ui.accessibility import announce
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_dialog import BaseModalDialog
from utils.constants import CANONICAL_FRAME_SAMPLES, CANONICAL_SAMPLE_RATE
from utils.logger import get_logger

_logger = get_logger(__name__)

_PAGE_INTRO: int = 0
_PAGE_SILENCE: int = 1
_PAGE_SPEECH: int = 2
_PAGE_REVIEW: int = 3

_SAMPLE_SENTENCE: str = (
    "The quick brown fox jumps over the lazy dog while crisp, clear studio speech stays steady and balanced."
)


class _CalibrationSignals(QObject):
    """Thread-safe Qt signal relay from the calibration capture worker to the UI thread."""

    level_updated = pyqtSignal(int, float)
    progress_updated = pyqtSignal(int, str, float)
    phase_completed = pyqtSignal(int, str, object)
    phase_failed = pyqtSignal(int, str, str)


def _format_value(value: Any) -> str:
    """Format a configuration value cleanly for the Current vs Recommended table."""
    if isinstance(value, bool):
        return "On" if value else "Off"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value) if value else "(empty)"
    if value is None:
        return "—"
    return str(value)


def _dbfs_to_meter_value(dbfs: float) -> int:
    """Map dBFS in [-90, 0] to a 0..100 QProgressBar percentage."""
    clamped = max(-90.0, min(0.0, dbfs))
    return int(round((clamped + 90.0) * (100.0 / 90.0)))


class CalibrationWizardDialog(BaseModalDialog):
    """3-step accessible Auto-Calibrate Wizard with Review, Apply, Undo, and Save as Preset."""

    def __init__(
        self,
        config_manager: Any,
        bus_id: str,
        *,
        tap: CalibrationTap | None = None,
        device_manager: Any | None = None,
        input_device: int | str | None = None,
        sample_rate: int = CANONICAL_SAMPLE_RATE,
        frame_samples: int = CANONICAL_FRAME_SAMPLES,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            title="Auto-Calibrate",
            icon_name="fa5s.magic",
            parent=parent,
            min_size=QSize(640, 480),
            default_size=QSize(720, 540),
        )
        self._config = config_manager
        self._bus_id = bus_id
        self._calibration_cfg: dict[str, Any] = dict(self._config.get("calibration"))
        self._sample_rate = int(sample_rate)

        self._signals = _CalibrationSignals(self)
        self._signals.level_updated.connect(self._on_level_updated)
        self._signals.progress_updated.connect(self._on_progress_updated)
        self._signals.phase_completed.connect(self._on_phase_completed)
        self._signals.phase_failed.connect(self._on_phase_failed)

        self._session = CalibrationSession(
            config_manager=self._config,
            bus_id=self._bus_id,
            calibration_cfg=self._calibration_cfg,
            tap=tap,
            device_manager=device_manager,
            input_device=input_device,
            sample_rate=self._sample_rate,
            frame_samples=frame_samples,
        )

        self._worker_thread: threading.Thread | None = None
        self._capture_generation: int = 0
        self._active_cancel_event: threading.Event | None = None
        self._active_phase: str | None = None
        self._silence_metrics: SilenceMetrics | None = None
        self._speech_metrics: SpeechMetrics | None = None
        self._plan: CalibrationPlan | None = None

        self.setObjectName("CalibrationWizardDialog")
        self.setAccessibleName("Auto-Calibrate")

        self._setup_ui()
        self._show_page(_PAGE_INTRO)

    # ── UI Construction ───────────────────────────────────────────────

    def _setup_ui(self) -> None:
        self._step_indicator = QLabel(self)
        self._step_indicator.setObjectName("SubtitleLabel")
        self.body_layout.addWidget(self._step_indicator)

        self._stack = QStackedWidget(self)
        self._stack.addWidget(self._build_intro_page())
        self._stack.addWidget(self._build_capture_page(PHASE_SILENCE))
        self._stack.addWidget(self._build_capture_page(PHASE_SPEECH))
        self._stack.addWidget(self._build_review_page())
        self.body_layout.addWidget(self._stack, stretch=1)

        # Bottom action buttons
        self._undo_btn = QPushButton(" Undo Last Apply", self)
        self._undo_btn.setObjectName("SettingsButton")
        self._undo_btn.setIcon(get_icon("fa5s.undo"))
        self._undo_btn.setIconSize(QSize(13, 13))
        self._undo_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._undo_btn.setAccessibleName("Undo")
        self._undo_btn.setVisible(False)
        self._undo_btn.setEnabled(False)
        self._undo_btn.clicked.connect(self._on_undo_clicked)
        self.add_action_button(self._undo_btn)

        self._apply_btn = QPushButton(" Apply Selected", self)
        self._apply_btn.setObjectName("PrimaryButton")
        self._apply_btn.setIcon(get_icon("fa5s.check", color=get_theme_color("text_primary")))
        self._apply_btn.setIconSize(QSize(13, 13))
        self._apply_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._apply_btn.setAccessibleName("Apply")
        self._apply_btn.setVisible(False)
        self._apply_btn.clicked.connect(self._on_apply_clicked)
        self.add_action_button(self._apply_btn)

    def _build_intro_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        bus_name = str(self._config.get("buses", self._bus_id, "name"))
        input_name = self._config.get("buses", self._bus_id, "device", "saved_input_name") or "System Default Input"

        silence_s = self._session.phase_duration_s(PHASE_SILENCE)
        speech_s = self._session.phase_duration_s(PHASE_SPEECH)

        intro_lbl = QLabel(
            f"Bus: <b>{html.escape(bus_name)}</b> ({html.escape(self._bus_id)})<br>"
            f"Input: <b>{html.escape(str(input_name))}</b>",
            page,
        )
        intro_lbl.setWordWrap(True)
        layout.addWidget(intro_lbl)

        steps_lbl = QLabel(
            f"1. Silence ({silence_s:.0f}s)<br>"
            f"2. Speech ({speech_s:.0f}s)",
            page,
        )
        steps_lbl.setWordWrap(True)
        layout.addWidget(steps_lbl)

        layout.addStretch(1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._start_btn = QPushButton(" Start", page)
        self._start_btn.setObjectName("PrimaryButton")
        self._start_btn.setIcon(get_icon("fa5s.play"))
        self._start_btn.setIconSize(QSize(13, 13))
        self._start_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._start_btn.setAccessibleName("Start")
        self._start_btn.clicked.connect(self._on_start_clicked)
        btn_row.addWidget(self._start_btn)
        layout.addLayout(btn_row)
        return page

    def _build_capture_page(self, phase: str) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        duration_s = self._session.phase_duration_s(phase)
        instruction = (
            f"Press Record, then stay quiet for {duration_s:.0f}s."
            if phase == PHASE_SILENCE
            else f"Press Record and read aloud for {duration_s:.0f}s:"
        )

        desc_lbl = QLabel(instruction, page)
        desc_lbl.setWordWrap(True)
        layout.addWidget(desc_lbl)

        if phase == PHASE_SPEECH:
            sample_lbl = QLabel(f'<i>"{_SAMPLE_SENTENCE}"</i>', page)
            sample_lbl.setWordWrap(True)
            sample_lbl.setObjectName("CardSubtitle")
            sample_lbl.setAccessibleName("Sample sentence")
            layout.addWidget(sample_lbl)

        countdown_lbl = QLabel(f"Ready ({duration_s:.1f}s)", page)
        countdown_lbl.setAccessibleName("Remaining time")
        layout.addWidget(countdown_lbl)

        progress_bar = QProgressBar(page)
        progress_bar.setRange(0, 100)
        progress_bar.setValue(0)
        progress_bar.setAccessibleName("Progress")
        layout.addWidget(progress_bar)

        level_row = QHBoxLayout()
        level_title = QLabel("Input Level:", page)
        level_bar = QProgressBar(page)
        level_bar.setRange(0, 100)
        level_bar.setValue(0)
        level_bar.setTextVisible(False)
        level_bar.setAccessibleName("Input level")
        level_db_lbl = QLabel("-90.0 dBFS", page)
        level_db_lbl.setMinimumWidth(84)
        level_row.addWidget(level_title)
        level_row.addWidget(level_bar, stretch=1)
        level_row.addWidget(level_db_lbl)
        layout.addLayout(level_row)

        layout.addStretch(1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel", page)
        cancel_btn.setObjectName("SettingsButton")
        cancel_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        cancel_btn.setAccessibleName("Cancel")
        cancel_btn.clicked.connect(self._cancel_active_capture)
        btn_row.addWidget(cancel_btn)

        record_btn = QPushButton(" Record", page)
        record_btn.setObjectName("PrimaryButton")
        record_btn.setIcon(get_icon("fa5s.microphone"))
        record_btn.setIconSize(QSize(13, 13))
        record_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        record_btn.setAccessibleName("Record")
        if phase == PHASE_SILENCE:
            record_btn.clicked.connect(self._start_silence_phase)
        else:
            record_btn.clicked.connect(self._start_speech_phase)
        btn_row.addWidget(record_btn)
        layout.addLayout(btn_row)

        if phase == PHASE_SILENCE:
            self._silence_countdown_lbl = countdown_lbl
            self._silence_progress = progress_bar
            self._silence_level_bar = level_bar
            self._silence_level_lbl = level_db_lbl
            self._silence_record_btn = record_btn
        else:
            self._speech_countdown_lbl = countdown_lbl
            self._speech_progress = progress_bar
            self._speech_level_bar = level_bar
            self._speech_level_lbl = level_db_lbl
            self._speech_record_btn = record_btn

        return page

    def _build_review_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        self._summary_lbl = QLabel("", page)
        self._summary_lbl.setWordWrap(True)
        layout.addWidget(self._summary_lbl)

        self._review_table = QTableWidget(0, 4, page)
        self._review_table.setHorizontalHeaderLabels(["Setting", "Current", "Recommended", "Reason"])
        self._review_table.setAccessibleName("Recommendations")
        self._review_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._review_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = self._review_table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._review_table, stretch=1)

        preset_row = QHBoxLayout()
        self._save_preset_chk = QCheckBox("Save as Preset:", page)
        self._save_preset_chk.setAccessibleName("Save as Preset")
        self._preset_name_edit = QLineEdit(page)
        self._preset_name_edit.setPlaceholderText("e.g. Studio Calibrated")
        self._preset_name_edit.setAccessibleName("Preset name")
        self._preset_name_edit.setEnabled(False)
        self._save_preset_chk.toggled.connect(self._preset_name_edit.setEnabled)
        preset_row.addWidget(self._save_preset_chk)
        preset_row.addWidget(self._preset_name_edit, stretch=1)
        layout.addLayout(preset_row)

        return page

    # ── Wizard State & Phase Execution ────────────────────────────────

    def _show_page(self, page_index: int) -> None:
        self._stack.setCurrentIndex(page_index)
        titles = {
            _PAGE_INTRO: "Step 1 of 3 — Overview",
            _PAGE_SILENCE: "Step 2 of 3 — Silence",
            _PAGE_SPEECH: "Step 3 of 3 — Speech",
            _PAGE_REVIEW: "Review & Apply",
        }
        title = titles.get(page_index, "")
        self._step_indicator.setText(title)

        is_review = page_index == _PAGE_REVIEW
        self._apply_btn.setVisible(is_review)
        self._undo_btn.setVisible(is_review)
        self._undo_btn.setEnabled(self._session.can_rollback)
        announce(title)

        if page_index == _PAGE_SILENCE:
            self._silence_record_btn.setEnabled(True)
            self._silence_record_btn.setFocus(Qt.FocusReason.OtherFocusReason)
        elif page_index == _PAGE_SPEECH:
            self._speech_record_btn.setEnabled(True)
            self._speech_record_btn.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_start_clicked(self) -> None:
        self._silence_metrics = None
        self._speech_metrics = None
        self._plan = None
        silence_s = self._session.phase_duration_s(PHASE_SILENCE)
        speech_s = self._session.phase_duration_s(PHASE_SPEECH)
        self._silence_countdown_lbl.setText(f"Ready ({silence_s:.1f}s)")
        self._speech_countdown_lbl.setText(f"Ready ({speech_s:.1f}s)")
        self._silence_progress.setValue(0)
        self._speech_progress.setValue(0)
        self._silence_level_bar.setValue(0)
        self._speech_level_bar.setValue(0)
        self._silence_level_lbl.setText("-90.0 dBFS")
        self._speech_level_lbl.setText("-90.0 dBFS")
        self._show_page(_PAGE_SILENCE)

    def _start_phase_worker(self, phase: str) -> None:
        self._capture_generation += 1
        gen = self._capture_generation
        cancel_token = threading.Event()
        self._active_cancel_event = cancel_token
        self._active_phase = phase
        duration_s = self._session.phase_duration_s(phase)

        def _worker() -> None:
            try:
                audio = self._session.record_phase(
                    phase,
                    duration_s=duration_s,
                    cancel_event=cancel_token,
                    on_level=lambda dbfs: self._signals.level_updated.emit(gen, dbfs),
                    on_progress=lambda p, frac: self._signals.progress_updated.emit(gen, p, frac),
                )
                if cancel_token.is_set():
                    return
                self._signals.phase_completed.emit(gen, phase, audio)
            except Exception as exc:
                if cancel_token.is_set():
                    return
                _logger.warning("Calibration phase '%s' failed: %s", phase, exc)
                self._signals.phase_failed.emit(gen, phase, str(exc))

        self._worker_thread = threading.Thread(target=_worker, name=f"calibration-{phase}", daemon=True)
        self._worker_thread.start()

    def _start_silence_phase(self) -> None:
        self._silence_record_btn.setEnabled(False)
        self._silence_progress.setValue(0)
        self._start_phase_worker(PHASE_SILENCE)

    def _start_speech_phase(self) -> None:
        self._speech_record_btn.setEnabled(False)
        self._speech_progress.setValue(0)
        self._start_phase_worker(PHASE_SPEECH)

    def _shutdown_capture(self) -> None:
        self._capture_generation += 1
        self._active_phase = None
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
            self._active_cancel_event = None
        self._session.cancel()
        thread = self._worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        if thread is not None and not thread.is_alive():
            self._worker_thread = None

    def _cancel_active_capture(self) -> None:
        self._shutdown_capture()
        self._show_page(_PAGE_INTRO)
        announce("Calibration capture cancelled.")

    def _on_level_updated(self, gen: int, dbfs: float) -> None:
        if gen != self._capture_generation:
            return
        meter_val = _dbfs_to_meter_value(dbfs)
        label_text = f"{dbfs:.1f} dBFS"
        if self._active_phase == PHASE_SILENCE:
            self._silence_level_bar.setValue(meter_val)
            self._silence_level_lbl.setText(label_text)
        elif self._active_phase == PHASE_SPEECH:
            self._speech_level_bar.setValue(meter_val)
            self._speech_level_lbl.setText(label_text)

    def _on_progress_updated(self, gen: int, phase: str, progress: float) -> None:
        if gen != self._capture_generation or self._active_phase != phase:
            return
        pct = int(round(max(0.0, min(1.0, progress)) * 100.0))
        duration_s = self._session.phase_duration_s(phase)
        remaining_s = max(0.0, duration_s * (1.0 - progress))
        if phase == PHASE_SILENCE:
            self._silence_progress.setValue(pct)
            self._silence_countdown_lbl.setText(f"Remaining: {remaining_s:.1f}s")
        elif phase == PHASE_SPEECH:
            self._speech_progress.setValue(pct)
            self._speech_countdown_lbl.setText(f"Remaining: {remaining_s:.1f}s")

    def _on_phase_completed(self, gen: int, phase: str, audio_obj: object) -> None:
        if gen != self._capture_generation or self._active_phase != phase:
            return
        self._active_phase = None
        audio = audio_obj if isinstance(audio_obj, np.ndarray) else np.empty(0, dtype=np.float32)

        if phase == PHASE_SILENCE:
            self._silence_metrics = analyze_silence(audio, sample_rate=self._sample_rate)
            self._silence_record_btn.setEnabled(True)
            self._show_page(_PAGE_SPEECH)
        elif phase == PHASE_SPEECH:
            self._speech_metrics = analyze_speech(audio, sample_rate=self._sample_rate, silence=self._silence_metrics)
            self._speech_record_btn.setEnabled(True)
            self._finalize_and_show_review()

    def _on_phase_failed(self, gen: int, phase: str, error_text: str) -> None:
        if gen != self._capture_generation or self._active_phase != phase:
            return
        self._active_phase = None
        self._silence_record_btn.setEnabled(True)
        self._speech_record_btn.setEnabled(True)
        QMessageBox.warning(self, "Calibration Capture Error", f"Failed during {phase} capture:\n{error_text}")
        self._show_page(_PAGE_INTRO)

    def _finalize_and_show_review(self) -> None:
        if self._silence_metrics is None or self._speech_metrics is None:
            return
        metrics = AcousticMetrics(
            silence=self._silence_metrics,
            speech=self._speech_metrics,
        )
        bus_cfg = self._config.get("buses", self._bus_id)
        engine_bounds = self._config.get("engine")
        self._plan = build_calibration_plan(metrics, bus_cfg, engine_bounds)

        self._summary_lbl.setText(self._plan.summary)
        self._populate_review_table(self._plan)
        self._show_page(_PAGE_REVIEW)

    def _populate_review_table(self, plan: CalibrationPlan) -> None:
        self._review_table.setRowCount(len(plan.recommendations))
        for row_idx, rec in enumerate(plan.recommendations):
            setting_item = QTableWidgetItem(rec.label)
            setting_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            setting_item.setCheckState(Qt.CheckState.Checked)
            setting_item.setData(Qt.ItemDataRole.UserRole, rec.config_rel_path)

            current_item = QTableWidgetItem(_format_value(rec.current_value))
            recommended_item = QTableWidgetItem(_format_value(rec.recommended_value))
            reason_item = QTableWidgetItem(rec.reason)

            self._review_table.setItem(row_idx, 0, setting_item)
            self._review_table.setItem(row_idx, 1, current_item)
            self._review_table.setItem(row_idx, 2, recommended_item)
            self._review_table.setItem(row_idx, 3, reason_item)

        self._apply_btn.setEnabled(len(plan.recommendations) > 0)

    def _selected_recommendation_paths(self) -> list[str]:
        selected: list[str] = []
        for row_idx in range(self._review_table.rowCount()):
            item = self._review_table.item(row_idx, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                rel_path = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(rel_path, str):
                    selected.append(rel_path)
        return selected

    def _on_apply_clicked(self) -> None:
        if self._plan is None:
            return
        selected_paths = self._selected_recommendation_paths()
        if not selected_paths:
            QMessageBox.information(self, "No Changes Selected", "Select at least one recommendation to apply.")
            return

        preset_name: str | None = None
        if self._save_preset_chk.isChecked():
            candidate = self._preset_name_edit.text().strip()
            if not candidate:
                QMessageBox.warning(self, "Preset Name Required", "Enter a preset name or uncheck 'Save as Preset'.")
                return
            preset_name = candidate

        try:
            applied = self._session.apply_plan(
                self._bus_id,
                self._plan,
                selected_paths,
                preset_name=preset_name,
            )
        except Exception as exc:
            _logger.warning("Failed to apply calibration plan: %s", exc)
            QMessageBox.warning(
                self,
                "Calibration Apply Error",
                f"Failed to apply calibration changes:\n{exc}",
            )
            return
        finally:
            self._undo_btn.setEnabled(self._session.can_rollback)

        announce(f"Applied {len(applied)} calibration adjustments.")
        QMessageBox.information(
            self,
            "Calibration Applied",
            f"Applied {len(applied)} setting(s) to {self._bus_id}.",
        )

    def _on_undo_clicked(self) -> None:
        if self._session.rollback():
            self._undo_btn.setEnabled(False)
            announce("Reverted calibration changes.")
            QMessageBox.information(self, "Calibration Reverted", "Previous bus configuration has been restored.")

    def done(self, a0: int) -> None:
        self._shutdown_capture()
        super().done(a0)

    def closeEvent(self, a0: QCloseEvent | None) -> None:
        self._shutdown_capture()
        super().closeEvent(a0)
