"""Reusable presentation widgets and observer abstractions."""

from .animated_stack import AnimatedStackedWidget
from .base_dialog import BaseModalDialog
from .base_filter_card import BaseFilterCard
from .media_player import MediaPlayerPanel
from .param_slider import ParamSlider
from .settings import SettingsDialog, SettingsPanel
from .sidebar import RoutingSidebar
from .toggle_switch import ToggleSwitch
from .vst3_panel import VST3Panel

__all__ = [
    "AnimatedStackedWidget",
    "BaseModalDialog",
    "BaseFilterCard",
    "MediaPlayerPanel",
    "ParamSlider",
    "RoutingSidebar",
    "SettingsDialog",
    "SettingsPanel",
    "ToggleSwitch",
    "VST3Panel",
]
