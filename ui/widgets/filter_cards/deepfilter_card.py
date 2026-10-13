"""DeepFilterNet UI card — Windows 11-style collapsible accordion.

Inherits :class:`BaseFilterCard` for the shared accordion animation, rotating
chevron, toggle switch, and keyboard navigation.  Adds:

* A model dropdown populated **dynamically** from :func:`discover_models` so
  only model archives that physically exist in ``assets/models/`` appear.
* An *Attenuation Limit* slider (``atten_lim_db`` — 0 – 100 dB).
* A *Post-Filter* slider (``post_filter_beta`` — 0.00 – 0.05).
"""
from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QWidget,
)

from dsp.filters.deepfilter import discover_models
from ui.accessibility import install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class DeepFilterCard(BaseFilterCard):
    """DeepFilterNet AI noise-suppression card.

    Controls
    --------
    * **Enable toggle** — maps to ``dsp.deepfilter_enabled``
    * **Model dropdown** — dynamically lists ``assets/models/DeepFilterNet*.tar.gz``
      files; maps to ``dsp.deepfilter.model_name``
    * **Attenuation Limit** slider — maps to ``dsp.deepfilter.atten_lim_db``
    * **Post-Filter β** slider — maps to ``dsp.deepfilter.post_filter_beta``
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(
            bridge,
            "DeepFilterNet — AI Denoiser",
            "dsp.deepfilter",
            description="Neural noise suppression (DeepFilterNet3)",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="dsp.deepfilter_enabled",
        )

        self._updating_controls = False

        # ── Model Selection Row ───────────────────────────────────────────────
        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 2, 0, 4)
        model_row.setSpacing(8)

        model_label = QLabel("Model:")
        model_label.setObjectName("CardFieldLabel")
        model_label.setFixedWidth(52)
        model_row.addWidget(model_label)

        self._model_combo = QComboBox(self._body)
        self._model_combo.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setAccessibleName("DeepFilterNet Model")
        install_combo_navigation_filter(self._model_combo)
        model_row.addWidget(self._model_combo)
        self._body_layout.addLayout(model_row)

        # Status label shown when no models are found
        self._no_models_label = QLabel(
            "No DeepFilterNet models found in assets/models/", self._body
        )
        self._no_models_label.setObjectName("CardStatusLabel")
        self._no_models_label.setStyleSheet("color: #f85149; font-size: 11px;")
        self._no_models_label.setVisible(False)
        self._body_layout.addWidget(self._no_models_label)

        # ── Parameter Sliders ─────────────────────────────────────────────────
        self._atten_slider = self._add_slider(
            "Attenuation Limit",
            "atten_lim_db",
            min_val=0.0,
            max_val=100.0,
            default=100.0,
            step=1.0,
            suffix=" dB",
            decimals=0,
            single_step=1.0,
        )
        self._beta_slider = self._add_slider(
            "Post-Filter β",
            "post_filter_beta",
            min_val=0.0,
            max_val=0.05,
            default=0.0,
            step=0.005,
            suffix="",
            decimals=3,
            single_step=0.005,
        )

        # ── Tab order ─────────────────────────────────────────────────────────
        QWidget.setTabOrder(self._toggle, self._model_combo)
        QWidget.setTabOrder(self._model_combo, self._atten_slider.slider_widget)
        QWidget.setTabOrder(self._atten_slider.slider_widget, self._beta_slider.slider_widget)

        # ── Wire signals ──────────────────────────────────────────────────────
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)

        # ── Populate and load initial state ───────────────────────────────────
        self._populate_models()
        self._load_deepfilter_initial_state()

    # ── Model dropdown population ─────────────────────────────────────────────

    def _populate_models(self, current_name: str = "") -> None:
        """Refresh the dropdown from models physically present on disk."""
        self._updating_controls = True
        self._model_combo.blockSignals(True)
        self._model_combo.clear()

        available = discover_models()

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

    # ── Focusable option override ─────────────────────────────────────────────

    def get_focusable_options(self) -> list[QWidget]:
        options: list[QWidget] = []
        if hasattr(self, "_model_combo") and self._model_combo.isVisible():
            options.append(self._model_combo)
        for slider in (getattr(self, "_atten_slider", None), getattr(self, "_beta_slider", None)):
            if slider is not None and slider.isVisible():
                options.append(slider.slider_widget)
        return options

    # ── Signal handlers ───────────────────────────────────────────────────────

    def _on_model_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        name = self._model_combo.itemData(index) or ""
        if name:
            self._bridge.set("dsp.deepfilter.model_name", name)

    # ── Config change reflection ──────────────────────────────────────────────

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)

        if path == "dsp.deepfilter.model_name":
            self._sync_combo_to_model(str(value or ""))
        elif path == "":
            try:
                dsp_sec = value.get("dsp", {})
                df_sec = dsp_sec.get("deepfilter", {})
                if "model_name" in df_sec:
                    self._sync_combo_to_model(str(df_sec["model_name"] or ""))
            except (AttributeError, TypeError):
                pass

    def _sync_combo_to_model(self, model_name: str) -> None:
        """Update combo selection to match an externally-changed model name."""
        if self._updating_controls:
            return
        for idx in range(self._model_combo.count()):
            if self._model_combo.itemData(idx) == model_name:
                self._model_combo.setCurrentIndex(idx)
                return
        # Model not in list — repopulate (model files may have changed on disk)
        self._populate_models(current_name=model_name)

    # ── Initial state loader ──────────────────────────────────────────────────

    def _load_deepfilter_initial_state(self) -> None:
        self.load_initial_state()
        model_name = str(self._bridge.get("dsp", "deepfilter", "model_name") or "DeepFilterNet3-LL")
        self._populate_models(current_name=model_name)
