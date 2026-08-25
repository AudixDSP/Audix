"""Abstract base class for DSP filter rack cards.

Every concrete filter card (high-pass, compressor, …) inherits from
``BaseFilterCard`` and simply declares its parameter sliders via
``_add_slider``.  The base class handles:

* Header row with title, description, and enable / disable toggle.
* Config path wiring for the toggle and every slider.
* External-change reflection (factory reset, CLI mutations, …).
* A consistent visual card frame for the rack layout.
"""
from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class BaseFilterCard(QFrame):
    """Visual rack-card frame for a single DSP filter.

    Subclasses call ``_add_slider(…)`` in their ``__init__`` for each
    tunable parameter, then finish with ``load_initial_state()``.
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        title: str,
        config_prefix: str,
        description: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._config_prefix = config_prefix
        self._sliders: dict[str, ParamSlider] = {}

        self.setObjectName("FilterCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(16, 12, 16, 12)
        self._main_layout.setSpacing(8)

        # ── header row ────────────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        self._title_label = QLabel(title)
        self._title_label.setObjectName("FilterTitle")
        title_col.addWidget(self._title_label)

        if description:
            desc = QLabel(description)
            desc.setObjectName("FilterDescription")
            title_col.addWidget(desc)

        header.addLayout(title_col)
        header.addStretch()

        self._toggle = ToggleSwitch()
        header.addWidget(self._toggle)

        self._main_layout.addLayout(header)

        # ── separator ─────────────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setObjectName("CardSeparator")
        self._main_layout.addWidget(sep)

        # ── body (parameter sliders are appended here) ────────────────
        self._body = QWidget()
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 4, 0, 0)
        self._body_layout.setSpacing(4)
        self._main_layout.addWidget(self._body)

        # ── wiring ────────────────────────────────────────────────────
        self._toggle.toggled_signal.connect(self._on_toggle)
        bridge.config_changed.connect(self._on_config_changed)

    # -- toggle dispatch ----------------------------------------------------

    def _on_toggle(self, enabled: bool) -> None:
        self._bridge.set(f"{self._config_prefix}.enabled", enabled)

    # -- slider helpers (called by subclass __init__) -----------------------

    def _add_slider(
        self,
        label: str,
        param_name: str,
        min_val: float,
        max_val: float,
        default: float,
        step: float = 0.1,
        suffix: str = "",
        decimals: int = 1,
    ) -> ParamSlider:
        """Create a ``ParamSlider``, add it to the card body, and wire it to
        ``ConfigManager`` via the bridge."""
        slider = ParamSlider(
            label, min_val, max_val, default, step, suffix, decimals, self._body
        )
        self._body_layout.addWidget(slider)
        self._sliders[param_name] = slider

        config_path = f"{self._config_prefix}.{param_name}"
        slider.value_changed.connect(lambda v, p=config_path: self._bridge.set(p, v))
        return slider

    # -- external config change reflection ----------------------------------

    def _on_config_changed(self, path: str, value: Any) -> None:
        # Full reset (factory defaults restored).
        if path == "":
            self._handle_full_reset(value)
            return
        # Toggle state.
        if path == f"{self._config_prefix}.enabled":
            self._toggle.set_checked_no_signal(bool(value))
            return
        # Slider parameter.
        prefix = f"{self._config_prefix}."
        if path.startswith(prefix):
            param = path[len(prefix):]
            if param in self._sliders:
                self._sliders[param].set_value(float(value))

    def _handle_full_reset(self, snapshot: dict) -> None:
        try:
            section = snapshot
            for key in self._config_prefix.split("."):
                section = section[key]
            if "enabled" in section:
                self._toggle.set_checked_no_signal(bool(section["enabled"]))
            for param_name, slider in self._sliders.items():
                if param_name in section:
                    slider.set_value(float(section[param_name]))
        except (KeyError, TypeError):
            pass

    # -- initial state loader -----------------------------------------------

    def load_initial_state(self) -> None:
        """Read current config values into widgets.  Call at the end of
        subclass ``__init__``."""
        try:
            keys = self._config_prefix.split(".")
            self._toggle.set_checked_no_signal(bool(self._bridge.get(*keys, "enabled")))
            for param_name, slider in self._sliders.items():
                slider.set_value(float(self._bridge.get(*keys, param_name)))
        except (KeyError, TypeError):
            pass
