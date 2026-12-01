"""DeepFilterNet UI card — Windows 11-style collapsible accordion.

Inherits :class:`BaseFilterCard` for the shared accordion animation, rotating
chevron, toggle switch, and keyboard navigation.  Adds:

* A model dropdown populated **dynamically** from :func:`discover_models` so
  only model archives that physically exist in ``assets/models/deepfilter/`` appear.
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
from ui.accessibility import install_combo_navigation_filter, populate_optional_combo
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class DeepFilterCard(BaseFilterCard):
    """DeepFilterNet AI noise-suppression card.

    Controls
    --------
    * **Enable toggle** — maps to ``dsp.deepfilter.enabled``
    * **Model dropdown** — dynamically lists ``assets/models/deepfilter/DeepFilterNet*.tar.gz``
      files; maps to ``dsp.deepfilter.model_name``
    * **Attenuation Limit** slider — maps to ``dsp.deepfilter.atten_lim_db``
    * **Post-Filter β** slider — maps to ``dsp.deepfilter.post_filter_beta``
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(
            bridge,
            "DeepFilterNet — AI Denoiser",
            "deepfilter",
            dsp_prefix=dsp_prefix,
            description="Neural noise suppression (DeepFilterNet3)",
            parent=parent,
            initially_expanded=initially_expanded,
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

        # ── Parameter Sliders ─────────────────────────────────────────────────
        self._atten_slider = self._add_slider(
            "Attenuation Limit",
            "atten_lim_db",
            min_val=0.0,
            max_val=100.0,
            step=1.0,
            suffix=" dB",
            decimals=0,
            single_step=1.0,
        )
        self._beta_slider = self._add_slider(
            "Post-Filter Beta",
            "post_filter_beta",
            min_val=0.0,
            max_val=0.05,
            step=0.005,
            suffix="",
            decimals=3,
            single_step=0.005,
        )

        self.sync_tab_order()

        # ── Wire signals ──────────────────────────────────────────────────────
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)

        # ── Populate and load initial state ───────────────────────────────────
        self._populate_models()
        self._load_deepfilter_initial_state()

    # ── Model dropdown population ─────────────────────────────────────────────

    def _populate_models(self, current_name: str = "") -> None:
        """Refresh the dropdown from models physically present on disk."""
        self._updating_controls = True
        try:
            populate_optional_combo(self._model_combo, discover_models(), current_name)
        finally:
            self._updating_controls = False

    # ── Signal handlers ───────────────────────────────────────────────────────

    def _on_model_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        name = str(self._model_combo.itemData(index) or "").strip()
        if not name:
            return
        self._set("deepfilter.model_name", name)

    # ── Config change reflection ──────────────────────────────────────────────

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)

        if path == self._path("deepfilter.model_name"):
            self._sync_combo_to_model(str(value or ""))

    def _refresh_extra(self) -> None:
        model_name = str(self._get("deepfilter.model_name") or "DeepFilterNet3-LL")
        self._sync_combo_to_model(model_name)

    def _sync_combo_to_model(self, model_name: str) -> None:
        """Update combo selection to match an externally-changed model name."""
        if self._updating_controls:
            return
        self._updating_controls = True
        try:
            self._sync_optional_combo(
                self._model_combo,
                "deepfilter.model_name",
                discover_models,
                model_name,
            )
        finally:
            self._updating_controls = False

    # ── Initial state loader ──────────────────────────────────────────────────

    def _load_deepfilter_initial_state(self) -> None:
        self.load_initial_state()
        self._refresh_extra()
