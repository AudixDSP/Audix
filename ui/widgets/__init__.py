"""Reusable presentation widgets and observer abstractions."""

from .animated_stack import AnimatedStackedWidget
from .base_dialog import BaseModalDialog
from .base_filter_card import BaseFilterCard
from .auxiliary import AuxiliaryInputsPanel
from .param_slider import ParamSlider
from .settings import SettingsDialog, SettingsPanel
from .sidebar import RoutingSidebar
from .toggle_switch import ToggleSwitch

__all__ = [
    "AnimatedStackedWidget",
    "AuxiliaryInputsPanel",
    "BaseModalDialog",
    "BaseFilterCard",
    "ParamSlider",
    "RoutingSidebar",
    "SettingsDialog",
    "SettingsPanel",
    "ToggleSwitch",
]
