"""Reusable presentation widgets and observer abstractions."""

from .animated_stack import AnimatedStackedWidget
from .auxiliary import AuxiliaryInputsPanel
from .base_dialog import BaseModalDialog
from .base_filter_card import BaseFilterCard
from .param_slider import ParamSlider
from .settings import SettingsPanel
from .sidebar import Sidebar
from .toggle_switch import ToggleSwitch

__all__ = [
    "AnimatedStackedWidget",
    "AuxiliaryInputsPanel",
    "BaseModalDialog",
    "BaseFilterCard",
    "ParamSlider",
    "Sidebar",
    "SettingsPanel",
    "ToggleSwitch",
]
