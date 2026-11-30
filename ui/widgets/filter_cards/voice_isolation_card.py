"""Voice Isolation UI card (TSE) and Voiceprint enrollment dialog."""

from __future__ import annotations

import contextlib
import math
import threading
from typing import Any

import numpy as np
from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QCloseEvent, QCursor
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from dsp.filters.voice_isolation import (
    VoiceprintProfile,
    VoiceprintStore,
    discover_voice_isolation_models,
    enroll_voiceprint,
)
from ui.accessibility import announce, install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.widgets.base_dialog import BaseModalDialog
from ui.widgets.base_filter_card import BaseFilterCard
from utils.constants import CANONICAL_SAMPLE_RATE
from utils.logger import get_logger

_logger = get_logger("ui.voice_isolation_card")

_SAMPLE_SENTENCE = (
    'Sample sentence: "The quick brown fox jumps over the lazy dog while '
    'bright morning sunlight fills the quiet room."'
)


class VoiceprintEnrollDialog(BaseModalDialog):
    """Modal dialog for recording and saving a speaker voiceprint profile."""

    def __init__(
        self,
        store: VoiceprintStore,
        *,
        duration_s: float,
        input_device: int | str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            title="Record Voiceprint",
            icon_name="fa5s.microphone-alt",
            parent=parent,
            min_size=QSize(440, 360),
            default_size=QSize(480, 390),
        )
        self._store = store
        self._duration_s = max(3.0, float(duration_s))
        self._input_device: int | str | None = input_device
        self._enrolled_profile: VoiceprintProfile | None = None

        # Recording state (audio callback appends chunks under _rec_lock)
        self._rec_lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._recorded_samples: int = 0
        self._capture_rate: int = CANONICAL_SAMPLE_RATE
        self._target_samples: int = int(round(self._duration_s * self._capture_rate))
        self._latest_rms: float = 0.0
        self._stream: Any = None
        self._is_recording: bool = False

        # ── Instructions ──────────────────────────────────────────────────────
        instructions = QLabel(
            f"Enter a profile name and speak naturally for {self._duration_s:.0f}s.",
            self,
        )
        instructions.setWordWrap(True)
        instructions.setObjectName("CardFieldLabel")
        self.body_layout.addWidget(instructions)

        sample_label = QLabel(_SAMPLE_SENTENCE, self)
        sample_label.setWordWrap(True)
        sample_label.setObjectName("CardSubtitle")
        sample_label.setAccessibleName("Sample sentence")
        self.body_layout.addWidget(sample_label)

        # ── Profile Name Row ──────────────────────────────────────────────────
        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        name_label = QLabel("Profile Name:", self)
        name_label.setObjectName("CardFieldLabel")
        name_row.addWidget(name_label)

        self._name_edit = QLineEdit(self)
        self._name_edit.setPlaceholderText("e.g., My Voice")
        self._name_edit.setAccessibleName("Profile Name")
        name_row.addWidget(self._name_edit)
        self.body_layout.addLayout(name_row)

        # ── Live Input Level Bar ──────────────────────────────────────────────
        level_label = QLabel("Input Level:", self)
        level_label.setObjectName("CardFieldLabel")
        self.body_layout.addWidget(level_label)

        self._level_bar = QProgressBar(self)
        self._level_bar.setRange(0, 100)
        self._level_bar.setValue(0)
        self._level_bar.setTextVisible(False)
        self._level_bar.setFixedHeight(14)
        self._level_bar.setAccessibleName("Input Level")
        self.body_layout.addWidget(self._level_bar)

        # ── Status / Countdown Label ──────────────────────────────────────────
        self._status_label = QLabel("Ready.", self)
        self._status_label.setObjectName("CardStatusLabel")
        self._status_label.setAccessibleName("Status")
        self.body_layout.addWidget(self._status_label)
        self.body_layout.addStretch(1)

        # ── Action Buttons ────────────────────────────────────────────────────
        self._record_btn = QPushButton("Record", self)
        self._record_btn.setObjectName("PrimaryButton")
        self._record_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._record_btn.setAccessibleName("Record")
        self._record_btn.clicked.connect(self._on_record_clicked)
        self.add_action_button(self._record_btn)

        # ── UI Poll Timer (live level bar + countdown) ────────────────────────
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(50)
        self._poll_timer.timeout.connect(self._on_poll_tick)

    @property
    def enrolled_profile(self) -> VoiceprintProfile | None:
        """Return the newly enrolled profile if recording succeeded."""
        return self._enrolled_profile

    def _on_record_clicked(self) -> None:
        if self._is_recording:
            self._stop_recording(save=False)
            self._status_label.setText("Cancelled.")
            announce("Cancelled.", self)
            return

        name = self._name_edit.text().strip()
        if not name:
            self._status_label.setText("Enter a profile name first.")
            announce("Enter a profile name first.", self)
            self._name_edit.setFocus(Qt.FocusReason.OtherFocusReason)
            return

        self._start_recording()

    def _open_input_stream(self, sd: Any, audio_cb: Any) -> tuple[Any, int]:
        """Open microphone stream at 48 kHz, falling back to native format or default device."""
        candidates: list[int | str | None] = [self._input_device]
        if self._input_device is not None:
            candidates.append(None)

        last_exc: Exception | None = None
        for dev in candidates:
            try:
                stream = sd.InputStream(
                    device=dev,
                    samplerate=CANONICAL_SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    blocksize=480,
                    callback=audio_cb,
                )
                return stream, CANONICAL_SAMPLE_RATE
            except Exception as primary_exc:
                last_exc = primary_exc
                _logger.debug(
                    "Enrollment 48 kHz mono stream failed on device %r (%s); trying native format.",
                    dev,
                    primary_exc,
                )
                try:
                    dev_info = sd.query_devices(dev, "input")
                    native_rate = int(round(float(dev_info.get("default_samplerate", CANONICAL_SAMPLE_RATE))))
                    if native_rate <= 0:
                        native_rate = CANONICAL_SAMPLE_RATE
                    max_ch = int(dev_info.get("max_input_channels", 1))
                    channels = min(2, max(1, max_ch))
                    stream = sd.InputStream(
                        device=dev,
                        samplerate=native_rate,
                        channels=channels,
                        dtype="float32",
                        callback=audio_cb,
                    )
                    return stream, native_rate
                except Exception as native_exc:
                    last_exc = native_exc
                    _logger.debug("Enrollment native stream failed on device %r: %s", dev, native_exc)

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No usable audio input device found for voiceprint enrollment.")

    def _start_recording(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            msg = "Audio capture library (sounddevice) is unavailable."
            self._status_label.setText(msg)
            announce(msg, self)
            return

        with self._rec_lock:
            self._chunks.clear()
            self._recorded_samples = 0
            self._latest_rms = 0.0

        def _audio_cb(indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
            del frames
            mono = np.asarray(indata[:, 0] if indata.ndim > 1 else indata, dtype=np.float32).copy()
            rms = float(np.sqrt(np.mean(mono * mono, dtype=np.float64))) if mono.size > 0 else 0.0
            with self._rec_lock:
                self._chunks.append(mono)
                self._recorded_samples += int(mono.size)
                self._latest_rms = rms

        # Announce BEFORE starting audio capture so screen-reader speech does not pollute the recording
        announce(f"Recording {self._duration_s:.0f}s.", self)

        try:
            stream, capture_rate = self._open_input_stream(sd, _audio_cb)
            self._stream = stream
            self._capture_rate = capture_rate
            self._target_samples = max(1, int(round(self._duration_s * self._capture_rate)))
            self._stream.start()
        except Exception as exc:
            _logger.warning("Failed to open microphone for voiceprint enrollment: %s", exc)
            if self._stream is not None:
                with contextlib.suppress(Exception):
                    self._stream.close()
                self._stream = None
            msg = f"Could not start microphone capture: {exc}"
            self._status_label.setText(msg)
            announce(msg, self)
            return

        self._is_recording = True
        self._name_edit.setEnabled(False)
        self._record_btn.setText("Stop")
        self._record_btn.setAccessibleName("Stop")
        self._status_label.setText(f"Recording... {self._duration_s:.1f}s")
        self._poll_timer.start()

    def _on_poll_tick(self) -> None:
        with self._rec_lock:
            recorded = self._recorded_samples
            rms = self._latest_rms

        db = 20.0 * math.log10(max(rms, 1e-6))
        level_pct = int(max(0.0, min(100.0, (db + 60.0) * (100.0 / 60.0))))
        self._level_bar.setValue(level_pct)

        remaining_s = max(0.0, (self._target_samples - recorded) / float(self._capture_rate))
        self._status_label.setText(f"Recording... {remaining_s:.1f}s")

        if recorded >= self._target_samples:
            self._stop_recording(save=True)

    def _stop_recording(self, *, save: bool) -> None:
        self._poll_timer.stop()
        self._is_recording = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception as exc:
                _logger.debug("Error closing enrollment stream: %s", exc)

        self._level_bar.setValue(0)
        self._name_edit.setEnabled(True)
        self._record_btn.setText("Record")
        self._record_btn.setAccessibleName("Record")

        if not save:
            return

        with self._rec_lock:
            audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)

        name = self._name_edit.text().strip()
        try:
            profile = enroll_voiceprint(
                self._store,
                name=name,
                samples_48k=audio,
                sample_rate=self._capture_rate,
                target_duration_s=self._duration_s,
            )
        except Exception as exc:
            _logger.warning("Voiceprint enrollment failed: %s", exc)
            msg = f"Enrollment failed: {exc}"
            self._status_label.setText(msg)
            announce(msg, self)
            return

        self._enrolled_profile = profile
        self._status_label.setText(f"Saved voiceprint '{profile.name}'.")
        announce(f"Voiceprint {profile.name} saved.", self)
        self.accept()

    def closeEvent(self, a0: QCloseEvent | None) -> None:  # noqa: N802
        if self._is_recording:
            self._stop_recording(save=False)
        super().closeEvent(a0)


class VoiceIsolationTSECard(BaseFilterCard):
    """Voice Isolation Streaming TSE card providing model and voiceprint profile controls."""

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
        store: VoiceprintStore | None = None,
    ) -> None:
        super().__init__(
            bridge,
            "Voice Isolation — TSE",
            "voice_isolation_tse",
            dsp_prefix=dsp_prefix,
            description="Streaming target speaker extraction",
            parent=parent,
            initially_expanded=initially_expanded,
        )

        self._filter_key = "voice_isolation_tse"
        self._store = store if store is not None else VoiceprintStore()
        self._updating_controls = False

        # ── Model Selection Row ───────────────────────────────────────────────
        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 2, 0, 4)
        model_row.setSpacing(8)

        model_label = QLabel("Model:", self._body)
        model_label.setObjectName("CardFieldLabel")
        model_label.setFixedWidth(56)
        model_row.addWidget(model_label)

        self._model_combo = QComboBox(self._body)
        self._model_combo.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setAccessibleName("Model")
        install_combo_navigation_filter(self._model_combo)
        model_row.addWidget(self._model_combo)
        self._body_layout.addLayout(model_row)

        self._no_models_label = QLabel(
            f"No models found in assets/models/voice_isolation/{self._isolation_mode.value}/",
            self._body,
        )
        self._no_models_label.setObjectName("CardStatusLabel")
        self._no_models_label.setVisible(False)
        self._body_layout.addWidget(self._no_models_label)

        # ── Profile Selection + Record / Delete Row ───────────────────────────
        profile_row = QHBoxLayout()
        profile_row.setContentsMargins(0, 2, 0, 4)
        profile_row.setSpacing(8)

        profile_label = QLabel("Profile:", self._body)
        profile_label.setObjectName("CardFieldLabel")
        profile_label.setFixedWidth(56)
        profile_row.addWidget(profile_label)

        self._profile_combo = QComboBox(self._body)
        self._profile_combo.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._profile_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._profile_combo.setAccessibleName("Profile")
        install_combo_navigation_filter(self._profile_combo)
        profile_row.addWidget(self._profile_combo)

        self._record_btn = QPushButton("Record", self._body)
        self._record_btn.setObjectName("SettingsButton")
        self._record_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._record_btn.setAccessibleName("Record")
        self.exclude_from_arrow_nav(self._record_btn)
        profile_row.addWidget(self._record_btn)

        self._delete_btn = QPushButton("Delete", self._body)
        self._delete_btn.setObjectName("SettingsButton")
        self._delete_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._delete_btn.setAccessibleName("Delete")
        self.exclude_from_arrow_nav(self._delete_btn)
        profile_row.addWidget(self._delete_btn)
        self._body_layout.addLayout(profile_row)

        self._no_profiles_label = QLabel("No profiles yet. Click Record to add one.", self._body)
        self._no_profiles_label.setObjectName("CardStatusLabel")
        self._no_profiles_label.setVisible(False)
        self._body_layout.addWidget(self._no_profiles_label)

        self.sync_tab_order()

        # ── Wire signals ──────────────────────────────────────────────────────
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        self._profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        self._record_btn.clicked.connect(self._on_record_clicked)
        self._delete_btn.clicked.connect(self._on_delete_clicked)
        self._bridge.voiceprint_profiles_changed.connect(self._on_voiceprint_profiles_changed)

        # ── Populate and load initial state ───────────────────────────────────
        self._populate_models()
        self._populate_profiles()
        self._load_voiceprint_initial_state()

    def _resolve_bus_input_device(self) -> str | None:
        """Resolve this bus's saved input device name if configured."""
        if self._dsp_prefix.endswith(".dsp"):
            bus_prefix = self._dsp_prefix[: -len(".dsp")]
            parts = bus_prefix.split(".")
            if len(parts) == 2 and parts[0] == "buses":
                val = self._bridge.get("buses", parts[1], "device", "saved_input_name")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return None

    def _populate_models(self, current_name: str = "") -> None:
        self._updating_controls = True
        self._model_combo.blockSignals(True)
        self._model_combo.clear()

        available = discover_voice_isolation_models()
        if not available:
            self._no_models_label.setVisible(True)
            self._model_combo.setEnabled(False)
        else:
            self._no_models_label.setVisible(False)
            self._model_combo.setEnabled(True)
            select_idx = 0
            for idx, name in enumerate(available):
                self._model_combo.addItem(name, name)
                if name == current_name:
                    select_idx = idx
            self._model_combo.setCurrentIndex(select_idx)

        self._model_combo.blockSignals(False)
        self._updating_controls = False

    def _populate_profiles(self, current_name: str = "") -> None:
        self._updating_controls = True
        self._profile_combo.blockSignals(True)
        self._profile_combo.clear()

        profiles = self._store.list_profiles()
        if not profiles:
            self._no_profiles_label.setVisible(True)
            self._profile_combo.addItem("(No profiles)", "")
            self._profile_combo.setCurrentIndex(0)
            self._profile_combo.setEnabled(True)
            self._delete_btn.setEnabled(False)
        else:
            self._no_profiles_label.setVisible(False)
            self._profile_combo.setEnabled(True)
            self._profile_combo.addItem("(Select profile)", "")
            select_idx = 0
            for idx, prof in enumerate(profiles, start=1):
                self._profile_combo.addItem(prof.name, prof.name)
                if prof.name == current_name:
                    select_idx = idx
            self._profile_combo.setCurrentIndex(select_idx)
            self._delete_btn.setEnabled(select_idx > 0)

        self._profile_combo.blockSignals(False)
        self._updating_controls = False

    def _on_voiceprint_profiles_changed(self) -> None:
        configured = str(self._get(f"{self._filter_key}.profile_name") or "").strip()
        self._populate_profiles(current_name=configured)
        selected = str(self._profile_combo.currentData() or "").strip()
        if selected != configured:
            self._set(f"{self._filter_key}.profile_name", selected)

    def _on_model_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        name = str(self._model_combo.itemData(index) or "").strip()
        if not name:
            return
        self._set(f"{self._filter_key}.model_name", name)

    def _on_profile_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        name = str(self._profile_combo.itemData(index) or "").strip()
        self._delete_btn.setEnabled(bool(name))
        if not name:
            return
        self._set(f"{self._filter_key}.profile_name", name)

    def _on_record_clicked(self) -> None:
        duration_s = float(self._get(f"{self._filter_key}.enrollment_duration_s"))
        input_device = self._resolve_bus_input_device()
        dialog = VoiceprintEnrollDialog(
            self._store,
            duration_s=duration_s,
            input_device=input_device,
            parent=self,
        )
        dialog.exec()
        enrolled = dialog.enrolled_profile
        if enrolled is not None:
            self._populate_profiles(current_name=enrolled.name)
            self._set(f"{self._filter_key}.profile_name", enrolled.name)
            self._bridge.notify_voiceprint_profiles_changed()

    def _on_delete_clicked(self) -> None:
        name = str(self._profile_combo.currentData() or "").strip()
        if not name:
            return
        self._store.delete_profile(name)
        self._populate_profiles()
        next_name = str(self._profile_combo.currentData() or "").strip()
        self._set(f"{self._filter_key}.profile_name", next_name)
        self._bridge.notify_voiceprint_profiles_changed()
        announce(f"Deleted '{name}'.", self)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path == self._path(f"{self._filter_key}.model_name"):
            self._sync_combo_to_model(str(value or ""))
        elif path == self._path(f"{self._filter_key}.profile_name"):
            self._sync_combo_to_profile(str(value or ""))

    def _refresh_extra(self) -> None:
        model_name = str(self._get(f"{self._filter_key}.model_name") or "")
        profile_name = str(self._get(f"{self._filter_key}.profile_name") or "")
        self._sync_combo_to_model(model_name)
        selected_model = str(self._model_combo.currentData() or "").strip()
        if selected_model and selected_model != model_name:
            self._set(f"{self._filter_key}.model_name", selected_model)
        self._sync_combo_to_profile(profile_name)

    def _sync_combo_to_model(self, model_name: str) -> None:
        if self._updating_controls:
            return
        for idx in range(self._model_combo.count()):
            if self._model_combo.itemData(idx) == model_name:
                self._model_combo.blockSignals(True)
                try:
                    self._model_combo.setCurrentIndex(idx)
                finally:
                    self._model_combo.blockSignals(False)
                return
        self._populate_models(current_name=model_name)

    def _sync_combo_to_profile(self, profile_name: str) -> None:
        if self._updating_controls:
            return
        for idx in range(self._profile_combo.count()):
            if self._profile_combo.itemData(idx) == profile_name:
                self._profile_combo.blockSignals(True)
                try:
                    self._profile_combo.setCurrentIndex(idx)
                finally:
                    self._profile_combo.blockSignals(False)
                self._delete_btn.setEnabled(bool(profile_name))
                return
        self._populate_profiles(current_name=profile_name)

    def _load_voiceprint_initial_state(self) -> None:
        self.load_initial_state()
        self._refresh_extra()
