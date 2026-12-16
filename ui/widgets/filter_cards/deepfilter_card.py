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

from PyQt6.QtWidgets import QWidget

from dsp.filters.deepfilter import discover_models
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.model_download_helper import InlineModelDownloadControls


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
    ) -> None:
        super().__init__(
            bridge,
            "DeepFilterNet — AI Denoiser",
            "deepfilter",
            dsp_prefix=dsp_prefix,
            description="Neural noise suppression (DeepFilterNet3)",
            parent=parent,
        )

        self._updating_controls = False

        # ── Model Selection Row ───────────────────────────────────────────────
        self._download_ctrl = InlineModelDownloadControls(
            "deepfilter",
            accessible_label="Download",
            parent=self._body,
        )
        self.exclude_from_arrow_nav(self._download_ctrl.button)
        self._download_ctrl.models_downloaded.connect(self._on_models_downloaded)
        self._download_ctrl.layout_changed.connect(self._on_download_layout_changed)

        self._model_combo = self._add_combo_row(
            "Model:",
            accessible_name="DeepFilterNet Model",
            label_width=52,
            extra_widgets=(self._download_ctrl.button,),
        )
        self._body_layout.addWidget(self._download_ctrl.progress_bar)

        # ── Parameter Sliders ─────────────────────────────────────────────────
        self._add_slider(
            "Attenuation Limit",
            "atten_lim_db",
            min_val=0.0,
            max_val=100.0,
            step=1.0,
            suffix=" dB",
            decimals=0,
            single_step=1.0,
        )
        self._add_slider(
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

        # ── Populate and load initial state (single discovery pass) ───────────
        self.load_initial_state()
        self._refresh_extra(force_repopulate=True)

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

    def _refresh_extra(self, *, force_repopulate: bool = False) -> None:
        model_name = str(self._get("deepfilter.model_name") or "")
        self._sync_combo_to_model(model_name, force_repopulate=force_repopulate)

    def cleanup(self) -> None:
        """Stop any active model download before releasing the card."""
        self._download_ctrl.cleanup()
        super().cleanup()

    def _on_download_layout_changed(self) -> None:
        if self._is_expanded:
            self._sync_parent_container()

    def _on_models_downloaded(self) -> None:
        self._refresh_extra(force_repopulate=True)

    def _sync_combo_to_model(self, model_name: str, *, force_repopulate: bool = False) -> None:
        """Update combo selection to match an externally-changed model name."""
        if self._updating_controls:
            return
        self._updating_controls = True
        try:
            models = discover_models()
            self._download_ctrl.set_download_available(not models)
            self._sync_optional_combo(
                self._model_combo,
                "deepfilter.model_name",
                lambda: models,
                model_name,
                force_repopulate=force_repopulate,
            )
        finally:
            self._updating_controls = False
