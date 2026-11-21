"""Dark and Light mode QSS stylesheets and theme manager for the Audix GUI."""

from __future__ import annotations

import qtawesome as qta
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QIcon
from PyQt6.QtWidgets import QApplication, QWidget

THEME_DARK = "dark"
THEME_LIGHT = "light"
THEME_AUTO = "auto"

_CURRENT_THEME: str = THEME_DARK

# ---------------------------------------------------------------------------
# Colour palettes — reference tokens
# ---------------------------------------------------------------------------

DARK_COLORS: dict[str, str] = {
    "bg_darkest": "#0d1117",
    "bg_dark": "#161b22",
    "bg_card": "#1c2333",
    "bg_input": "#0d1117",
    "border": "#30363d",
    "border_hover": "#484f58",
    "text_primary": "#e6edf3",
    "text_secondary": "#8b949e",
    "text_muted": "#484f58",
    "accent": "#e94560",
    "accent_hover": "#ff6b81",
    "toggle_on": "#2ea043",
    "toggle_off": "#484f58",
    "slider_groove": "#30363d",
    "slider_handle": "#e94560",
    "bg_master_bar": "#131921",
    "bg_btn_pressed": "#161b22",
    "bg_btn_disabled": "#161b22",
    "bg_selected": "#1c2333",
    "border_disabled": "#21262d",
    "border_disabled_card_btn": "#21262d",
    "bg_hover": "#21262d",
    "bg_hover_subtle": "#21262d",
    "bg_button": "#21262d",
    "bg_settings_btn": "#21262d",
    "bg_start_btn": "#238636",
    "border_active_card": "#2ea043",
    "bg_button_hover": "#30363d",
    "bg_settings_btn_hover": "#30363d",
    "scrollbar_handle": "#484f58",
    "border_focus": "#58a6ff",
    "scrollbar_hover": "#6e7681",
    "text_emphasis": "#8b949e",
    "text_chain": "#8b949e",
    "border_btn_hover": "#8b949e",
    "text_tab_hover": "#c9d1d9",
    "bg_stop_btn": "#da3633",
    "remove_btn_hover_border": "#e94560",
    "bg_stop_btn_hover": "#f85149",
    "bg_primary_hover": "#ff5270",
    "info_frame_bg": "rgba(233, 69, 96, 0.08)",
    "remove_btn_hover_bg": "rgba(233, 69, 96, 0.15)",
    "hint_frame_bg": "rgba(255, 255, 255, 0.02)",
    "card_header_hover": "rgba(255, 255, 255, 0.04)",
    "card_header_focus": "rgba(255, 255, 255, 0.06)",
    "hint_frame_border": "rgba(255, 255, 255, 0.06)",
    "border_active_glow": "rgba(46, 160, 67, 0.45)",
}

LIGHT_COLORS: dict[str, str] = {
    "bg_darkest": "#f6f8fa",
    "bg_dark": "#ffffff",
    "bg_card": "#ffffff",
    "bg_input": "#ffffff",
    "border": "#d0d7de",
    "border_hover": "#8c959f",
    "text_primary": "#1f2328",
    "text_secondary": "#656d76",
    "text_muted": "#8c959f",
    "accent": "#e94560",
    "accent_hover": "#d73a49",
    "toggle_on": "#1f883d",
    "toggle_off": "#8c959f",
    "slider_groove": "#d0d7de",
    "slider_handle": "#e94560",
    "bg_master_bar": "#f0f2f5",
    "bg_btn_pressed": "#d0d7de",
    "bg_btn_disabled": "#f6f8fa",
    "bg_selected": "#ffebe9",
    "border_disabled": "#d0d7de",
    "border_disabled_card_btn": "#e1e4e8",
    "bg_hover": "#eaeef2",
    "bg_hover_subtle": "#f0f2f5",
    "bg_button": "#f6f8fa",
    "bg_settings_btn": "#ffffff",
    "bg_start_btn": "#1f883d",
    "border_active_card": "#1f883d",
    "bg_button_hover": "#eaeef2",
    "bg_settings_btn_hover": "#f0f2f5",
    "scrollbar_handle": "#d0d7de",
    "border_focus": "#0969da",
    "scrollbar_hover": "#8c959f",
    "text_emphasis": "#1f2328",
    "text_chain": "#57606a",
    "border_btn_hover": "#8c959f",
    "text_tab_hover": "#24292f",
    "bg_stop_btn": "#cf222e",
    "remove_btn_hover_border": "#cf222e",
    "bg_stop_btn_hover": "#a40e26",
    "bg_primary_hover": "#d13650",
    "info_frame_bg": "rgba(233, 69, 96, 0.06)",
    "remove_btn_hover_bg": "rgba(207, 34, 46, 0.12)",
    "hint_frame_bg": "rgba(0, 0, 0, 0.02)",
    "card_header_hover": "rgba(0, 0, 0, 0.03)",
    "card_header_focus": "rgba(0, 0, 0, 0.05)",
    "hint_frame_border": "rgba(0, 0, 0, 0.08)",
    "border_active_glow": "rgba(31, 136, 61, 0.45)",
}


def _render_template(template: str, palette: dict[str, str]) -> str:
    """Render a QSS template string by substituting @token@ placeholders."""
    rendered = template
    for token, value in palette.items():
        rendered = rendered.replace(f"@{token}@", value)
    return rendered


# ---------------------------------------------------------------------------
# Unified Base Stylesheet Template
# ---------------------------------------------------------------------------

_BASE_STYLESHEET_TEMPLATE: str = """
/* ── Base ─────────────────────────────────────────────────────────────── */

QMainWindow, QWidget {
    background-color: @bg_darkest@;
    color: @text_primary@;
    font-family: "Segoe UI", "Inter", "SF Pro Display", sans-serif;
    font-size: 13px;
}

QDialog {
    background-color: @bg_darkest@;
    color: @text_primary@;
}

QStackedWidget {
    background-color: @bg_darkest@;
    border: none;
}

/* ── Top Bar ──────────────────────────────────────────────────────────── */

#TopBar {
    background-color: @bg_dark@;
    border-bottom: 1px solid @border@;
}

#MasterBar {
    background-color: @bg_master_bar@;
    border-bottom: 1px solid @border@;
}

#AppTitle {
    font-size: 22px;
    font-weight: 800;
    color: @accent@;
    letter-spacing: 4px;
}

#StatusLabel {
    color: @text_secondary@;
    font-size: 12px;
}

#DeviceLabel {
    color: @text_secondary@;
    font-size: 11px;
    font-weight: 600;
}

/* ── ComboBox ─────────────────────────────────────────────────────────── */

QComboBox {
    background-color: @bg_input@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 28px;
}

QComboBox:hover { border-color: @accent@; }

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid @text_secondary@;
    margin-right: 8px;
}

QComboBox QAbstractItemView {
    background-color: @bg_dark@;
    color: @text_primary@;
    border: 1px solid @border@;
    selection-background-color: @accent@;
    selection-color: #ffffff;
    padding: 4px;
}

/* ── Buttons ──────────────────────────────────────────────────────────── */

QPushButton {
    background-color: @bg_button@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: @bg_button_hover@;
    border-color: @border_btn_hover@;
}

QPushButton:pressed {
    background-color: @bg_btn_pressed@;
}

QPushButton#StartButton {
    background-color: @bg_start_btn@;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 700;
    font-size: 13px;
}

QPushButton#StartButton:hover {
    background-color: #2ea043;
}

QPushButton#StopButton {
    background-color: @bg_stop_btn@;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 700;
    font-size: 13px;
}

QPushButton#StopButton:hover {
    background-color: @bg_stop_btn_hover@;
}

QPushButton#RestartButton {
    background-color: @bg_button@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 8px;
    padding: 6px;
    font-weight: 700;
    font-size: 13px;
}

QPushButton#RestartButton:hover {
    background-color: @bg_button_hover@;
    border-color: @border_focus@;
    color: @border_focus@;
}

QPushButton#SettingsButton, QPushButton#PresetActionButton, QPushButton#PresetEditButton {
    background-color: @bg_settings_btn@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 12px;
}

QPushButton#SettingsButton:hover, QPushButton#PresetActionButton:hover, QPushButton#PresetEditButton:hover {
    background-color: @bg_settings_btn_hover@;
    border-color: @accent@;
}

QPushButton#SettingsPrimaryButton {
    background-color: @accent@;
    color: #ffffff;
    border: 1px solid @accent@;
    border-radius: 6px;
    padding: 5px 14px;
    font-size: 12px;
    font-weight: 700;
}

QPushButton#SettingsPrimaryButton:hover {
    background-color: @bg_primary_hover@;
    border-color: @bg_primary_hover@;
}

QPushButton#SettingsButton:disabled, QPushButton#SettingsPrimaryButton:disabled {
    background-color: @bg_btn_disabled@;
    color: @border_hover@;
    border-color: @border_disabled@;
}

QPushButton#CardHeaderActionBtn, QPushButton#CardHeaderRemoveBtn {
    background-color: @bg_button@;
    border: 1px solid @border@;
    border-radius: 6px;
    padding: 0px;
}

QPushButton#CardHeaderActionBtn:hover {
    background-color: @bg_button_hover@;
    border-color: @border_btn_hover@;
}

QPushButton#CardHeaderActionBtn:disabled {
    background-color: @bg_btn_disabled@;
    border-color: @border_disabled_card_btn@;
}

QPushButton#CardHeaderRemoveBtn:hover {
    background-color: @remove_btn_hover_bg@;
    border-color: @remove_btn_hover_border@;
}

QPushButton#HamburgerButton {
    background-color: transparent;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 6px;
    font-size: 16px;
    font-weight: bold;
    padding: 2px;
}

QPushButton#HamburgerButton:hover {
    background-color: @bg_hover@;
    border-color: @accent@;
}

QToolButton#ChevronButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 0px;
}

QToolButton#ChevronButton:hover {
    background-color: @bg_hover@;
}

/* ── Sidebar ──────────────────────────────────────────────────────────── */

#Sidebar {
    background-color: @bg_dark@;
    border-right: 1px solid @border@;
}

#SidebarHeader {
    color: @text_secondary@;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

#SidebarNavList {
    background-color: transparent;
    border: none;
    color: @text_primary@;
    font-size: 13px;
    outline: none;
}

#SidebarNavList::item {
    padding: 8px 8px;
    border-radius: 6px;
    margin: 2px 0;
}

#SidebarNavList::item:selected {
    background-color: @bg_selected@;
    color: @accent@;
    font-weight: 600;
}

#SidebarNavList::item:hover:!selected {
    background-color: @bg_hover_subtle@;
}

#SidebarStatus {
    color: @border_hover@;
    font-size: 11px;
    font-style: italic;
}

/* ── DSP Core ─────────────────────────────────────────────────────────── */

#DSPCore {
    background-color: @bg_darkest@;
    border: none;
}

#RackContainer {
    background-color: @bg_darkest@;
}

/* ── Filter Cards (Windows 11 Accordion Style) ────────────────────────── */

#FilterCard {
    background-color: @bg_dark@;
    border: 1px solid @border@;
    border-radius: 10px;
}

#FilterCard:hover {
    border-color: @border_hover@;
}

#FilterCard[active="true"] {
    border-left: 3px solid @border_active_card@;
    border-color: @border_active_glow@;
}

#VST3Card {
    background-color: @bg_dark@;
    border: 1px solid @border@;
    border-radius: 8px;
}

#VST3Card:hover {
    border-color: @border_hover@;
}

#VST3Card[active="true"] {
    border-left: 3px solid @accent@;
    border-color: rgba(233, 69, 96, 0.45);
}

#CardHeader {
    background-color: transparent;
    border: 2px solid transparent;
    border-radius: 6px;
}

#CardHeader:hover {
    background-color: @card_header_hover@;
}

#CardHeader:focus {
    background-color: @card_header_focus@;
}

#ChevronIcon {
    color: @text_secondary@;
    font-size: 11px;
    font-weight: bold;
}

#FilterTitle {
    font-size: 15px;
    font-weight: 700;
    color: @text_primary@;
}

#FilterDescription {
    font-size: 11px;
    color: @text_secondary@;
}

#CardSeparator {
    color: @border@;
    margin: 2px 0px;
}

#CardBody {
    background-color: transparent;
}

/* ── Playlist & Tables ────────────────────────────────────────────────── */

QTableWidget,
#PlaylistScrollArea {
    background-color: @bg_dark@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-top: none;
    border-top-left-radius: 0px;
    border-top-right-radius: 0px;
    border-bottom-left-radius: 8px;
    border-bottom-right-radius: 8px;
    gridline-color: transparent;
    selection-background-color: @bg_selected@;
    selection-color: @accent@;
    outline: none;
}

#PlaylistTable {
    background-color: @bg_dark@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 8px;
    gridline-color: transparent;
    selection-background-color: @bg_selected@;
    selection-color: @accent@;
    outline: none;
}

#PlaylistContainer {
    background-color: @bg_dark@;
}

#PlaylistEmptyLabel {
    color: @text_secondary@;
    font-size: 13px;
    font-style: italic;
    padding: 16px;
}

#PlaylistHeader {
    background-color: @bg_master_bar@;
    border: 1px solid @border@;
    border-bottom: 1px solid @border@;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}

#PlaylistHeaderLabel {
    color: @text_secondary@;
    font-weight: 700;
    font-size: 11px;
}

QTableWidget::item,
#PlaylistTable::item {
    padding: 6px 8px;
    border-bottom: 1px solid @bg_hover_subtle@;
}

QTableWidget::item:selected,
#PlaylistTable::item:selected {
    background-color: @bg_selected@;
    color: @accent@;
    font-weight: 600;
}

QTableWidget::item:hover:!selected,
#PlaylistTable::item:hover:!selected {
    background-color: @bg_button@;
}

#PlaylistItemCard {
    background-color: transparent;
    border-bottom: 1px solid @bg_hover_subtle@;
}

#PlaylistItemCard[active="true"] {
    background-color: @bg_selected@;
}

QPushButton#PlaylistTrackButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    text-align: left;
    padding: 0px;
}

QPushButton#PlaylistTrackButton:hover {
    background-color: @bg_button@;
}

QPushButton#PlaylistTrackButton:focus {
    background-color: @bg_selected@;
    border: 1px solid @border_focus@;
}

#PlaylistItemCard QLabel#PlaylistTitleLabel {
    color: @text_primary@;
    font-weight: 500;
}

#PlaylistItemCard QLabel#PlaylistNumLabel,
#PlaylistItemCard QLabel#PlaylistDurLabel {
    color: @text_secondary@;
}

QPushButton#PlaylistRowButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 2px;
}

QPushButton#PlaylistRowButton:hover {
    background-color: @bg_button@;
    border: 1px solid @border@;
}

QPushButton#PlaylistRowButton:pressed {
    background-color: @bg_selected@;
}

QPushButton#PlaylistRowButton:focus {
    border: 1px solid @border_focus@;
}

QHeaderView::section {
    background-color: @bg_master_bar@;
    color: @text_secondary@;
    font-weight: 700;
    font-size: 11px;
    border: none;
    border-bottom: 1px solid @border@;
    padding: 6px 8px;
}

/* ── App Audio Table & Rows ────────────────────────────────────────────── */

#AppAudioTable {
    background-color: @bg_dark@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 8px;
    gridline-color: transparent;
    selection-background-color: @bg_selected@;
    selection-color: @accent@;
    outline: none;
}

#AppAudioTable:focus {
    border: 1px solid @border_focus@;
}

#AppAudioTable::item {
    padding: 0px;
    border-bottom: 1px solid @bg_hover_subtle@;
}

#AppAudioTable::item:selected {
    background-color: @bg_selected@;
    border-left: 3px solid @accent@;
}

#AppAudioTable::item:hover:!selected {
    background-color: @bg_button@;
}

#AppAudioRow {
    background-color: transparent;
}

#AppAudioTitle {
    color: @text_primary@;
    font-weight: 600;
    font-size: 13px;
}

#AppAudioTitle[running="false"] {
    color: @text_muted@;
}

#AppAudioSubtitle {
    color: @text_secondary@;
    font-size: 11px;
}

#AppAudioSubtitle[running="false"] {
    color: @text_muted@;
}

#AuxiliaryStatusBar {
    background-color: @bg_master_bar@;
    border: 1px solid @border@;
    border-radius: 6px;
}

#StatusSummaryLabel {
    color: @text_secondary@;
    font-size: 12px;
    font-weight: 500;
}

/* ── Sliders (44 px minimum touch target) ─────────────────────────────── */

QSlider::groove:horizontal {
    background: @border@;
    height: 6px;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: @accent@;
    width: 18px;
    height: 18px;
    margin: -7px 0;
    border-radius: 9px;
    border: 2px solid @bg_input@;
}

QSlider::handle:horizontal:hover {
    background: @accent_hover@;
    width: 20px;
    height: 20px;
    margin: -8px 0;
    border-radius: 10px;
}

QSlider::sub-page:horizontal {
    background: @accent@;
    border-radius: 3px;
}

/* ── Param Slider Components ─────────────────────────────────────────── */

QLabel#ParamLabel {
    color: @text_emphasis@;
    font-size: 12px;
    font-weight: 500;
}

QLabel#ParamLabel:disabled {
    color: @border_hover@;
}

QLabel#ParamValueReadout, QLineEdit#ParamValueReadout {
    background-color: @bg_dark@;
    color: @text_primary@;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid @border@;
    border-radius: 4px;
    padding: 1px 4px;
}

QLabel#ParamValueReadout:hover, QLineEdit#ParamValueReadout:hover {
    border-color: @border_hover@;
}

QLineEdit#ParamValueReadout:focus {
    border-color: @accent@;
}

QLabel#ParamValueReadout:disabled, QLineEdit#ParamValueReadout:disabled {
    background-color: @bg_darkest@;
    color: @border_hover@;
    border-color: @border_disabled@;
}

QLabel#ParamUnit {
    color: @text_secondary@;
    font-size: 11px;
    font-weight: 500;
}

QLabel#ParamUnit:disabled {
    color: @border_hover@;
}

QSlider::groove:horizontal:disabled {
    background: @bg_hover@;
}

QSlider::handle:horizontal:disabled {
    background: @border_hover@;
    border: 2px solid @bg_hover@;
}

QSlider::sub-page:horizontal:disabled {
    background: @border_hover@;
}

/* ── Scrollbar ────────────────────────────────────────────────────────── */

QScrollBar:vertical {
    background: @bg_darkest@;
    width: 10px;
    border: none;
}

QScrollBar::handle:vertical {
    background: @scrollbar_handle@;
    border-radius: 5px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover { background: @scrollbar_hover@; }

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical { height: 0; }

QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical { background: none; }

/* ── Tooltips & Menus ─────────────────────────────────────────────────── */

QToolTip {
    background-color: @bg_card@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 4px;
    padding: 6px;
    font-size: 12px;
}

QMenu {
    background-color: @bg_dark@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 6px;
    padding: 4px 0px;
}

QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
    margin: 2px 4px;
}

QMenu::item:selected {
    background-color: @accent@;
    color: #ffffff;
}

QMenu::separator {
    height: 1px;
    background-color: @border@;
    margin: 4px 8px;
}

/* ── Dialogs & Form Inputs ────────────────────────────────────────────── */

QGroupBox {
    font-weight: 600;
    border: 1px solid @border@;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 14px;
    color: @text_primary@;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 4px;
    color: @text_secondary@;
}

QLineEdit {
    background-color: @bg_input@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 24px;
}

QLineEdit:focus {
    border-color: @accent@;
}

QCheckBox {
    color: @text_primary@;
    spacing: 8px;
}

QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border: 1px solid @border@;
    border-radius: 4px;
    background-color: @bg_input@;
}

QCheckBox::indicator:hover {
    border-color: @accent@;
}

QCheckBox::indicator:checked {
    background-color: @accent@;
    border-color: @accent@;
}

/* ── QTabWidget & QTabBar ─────────────────────────────────────────────── */

QTabWidget::pane {
    border: 1px solid @border@;
    border-radius: 8px;
    background-color: @bg_dark@;
    top: -1px;
}

QTabBar::tab {
    background-color: @bg_darkest@;
    color: @text_secondary@;
    border: 1px solid @border@;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 16px;
    margin-right: 4px;
    font-weight: 600;
    font-size: 12px;
}

QTabBar::tab:selected {
    background-color: @bg_dark@;
    color: @text_primary@;
    border-color: @border@;
    border-top: 2px solid @accent@;
}

QTabBar::tab:hover:!selected {
    background-color: @bg_hover@;
    color: @text_tab_hover@;
}

/* ── QSpinBox ─────────────────────────────────────────────────────────── */

QSpinBox {
    background-color: @bg_input@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 24px;
}

QSpinBox:focus {
    border-color: @accent@;
}

QSpinBox::up-button, QSpinBox::down-button {
    background-color: @bg_btn_disabled@;
    border: none;
    width: 18px;
}

QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: @bg_button_hover@;
}

/* ── UI Typography & Cards Additional ─────────────────────────────────── */

#PageTitle {
    font-size: 18px;
    font-weight: 800;
    color: @text_primary@;
}

#PageSubtitle {
    color: @text_secondary@;
    font-size: 12px;
}

#DeviceSubLabel {
    color: @text_secondary@;
    font-size: 11px;
}

#CardSubSectionTitle {
    color: @text_emphasis@;
    font-size: 12px;
    font-weight: bold;
}

#CardFieldLabel {
    color: @text_emphasis@;
    font-size: 12px;
    font-weight: 600;
}

#CardStatusLabel {
    color: @text_secondary@;
    font-size: 11px;
}

#TrackTitleLabel {
    font-size: 14px;
    font-weight: 700;
    color: @text_primary@;
}

#TrackMetaLabel {
    color: @text_secondary@;
    font-size: 11px;
}

#TrackCountLabel {
    color: @text_secondary@;
    font-size: 12px;
    font-weight: 600;
}

#TimeLabel {
    color: @text_secondary@;
    font-size: 11px;
    font-weight: 600;
    min-width: 36px;
}

#SectionHeaderLabel {
    color: @text_secondary@;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

#SectionDivider {
    background-color: @border_disabled@;
    border: none;
    max-height: 1px;
    min-height: 1px;
}

#SignalChainTitle {
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.5px;
    color: @text_chain@;
}

#SignalChainCount {
    font-size: 11px;
    font-weight: 600;
    color: @text_chain@;
    background-color: @bg_button@;
    border: 1px solid @border@;
    border-radius: 4px;
    padding: 2px 6px;
}

#VST3IndexBadge {
    background-color: @bg_button@;
    color: @text_secondary@;
    font-weight: bold;
    font-size: 11px;
    padding: 3px 6px;
    border-radius: 4px;
    border: 1px solid @border@;
}

#VST3PluginTitle {
    font-size: 14px;
    font-weight: 700;
    color: @text_primary@;
}

#VST3PluginSubtitle {
    font-size: 11px;
    color: @text_secondary@;
}

#VST3EmptyFrame {
    background-color: @bg_dark@;
    border: 1px dashed @border@;
    border-radius: 8px;
    padding: 36px;
}

#VST3EmptyText {
    font-size: 14px;
    font-weight: 700;
    color: @text_secondary@;
}

#VST3EmptyDesc {
    font-size: 12px;
    color: @border_hover@;
}

#SettingsInfoFrame {
    background-color: @info_frame_bg@;
    border: 1px solid rgba(233, 69, 96, 0.25);
    border-radius: 6px;
    padding: 8px;
}

#SettingsInfoText {
    color: @text_primary@;
    font-size: 12px;
}

#SettingsHintFrame {
    background-color: @hint_frame_bg@;
    border: 1px solid @hint_frame_border@;
    border-radius: 6px;
    padding: 10px;
}

#SettingsHintText {
    color: @text_secondary@;
    font-size: 11px;
}

#SettingDesc {
    color: @text_secondary@;
    font-size: 11px;
    margin-left: 24px;
}

QListWidget, #PresetListWidget {
    background-color: @bg_dark@;
    color: @text_primary@;
    border: 1px solid @border@;
    border-radius: 6px;
    padding: 4px;
    outline: none;
}

QListWidget::item, #PresetListWidget::item {
    padding: 6px 8px;
    border-radius: 4px;
    margin: 1px 0;
}

QListWidget::item:selected, #PresetListWidget::item:selected {
    background-color: @bg_selected@;
    color: @accent@;
    font-weight: 600;
}

QListWidget::item:hover:!selected, #PresetListWidget::item:hover:!selected {
    background-color: @bg_button@;
}

QScrollArea {
    background-color: transparent;
    border: none;
}

QMessageBox {
    background-color: @bg_darkest@;
    color: @text_primary@;
}

QMessageBox QLabel {
    color: @text_primary@;
}
"""

# ---------------------------------------------------------------------------
# Unified Focus Indicator Template
# ---------------------------------------------------------------------------

_FOCUS_INDICATOR_TEMPLATE: str = """
QPushButton:focus,
QPushButton#StartButton:focus,
QPushButton#StopButton:focus,
QPushButton#RestartButton:focus,
QPushButton#HamburgerButton:focus,
QPushButton#SettingsButton:focus,
QPushButton#SettingsPrimaryButton:focus,
QPushButton#PresetActionButton:focus,
QPushButton#PresetEditButton:focus {
    border: 2px solid @border_focus@;
}

QToolButton#ChevronButton:focus {
    border: 2px solid @border_focus@;
}

#CardHeader:focus {
    border: 2px solid @border_focus@;
}

QSlider::handle:horizontal:focus {
    border: 2px solid @border_focus@;
}

QComboBox:focus {
    border: 2px solid @border_focus@;
}

QCheckBox:focus {
    outline: none;
}

QCheckBox::indicator:focus {
    border: 2px solid @border_focus@;
}

QLineEdit:focus,
QSpinBox:focus {
    border: 2px solid @border_focus@;
}

QTabBar::tab:focus {
    border: 2px solid @border_focus@;
}

QTableWidget:focus,
QTableView:focus,
QListWidget:focus,
#SidebarNavList:focus {
    border: 1px solid @border_focus@;
}
"""

# ---------------------------------------------------------------------------
# Rendered Stylesheets & Aliases
# ---------------------------------------------------------------------------

DARK_STYLESHEET: str = _render_template(_BASE_STYLESHEET_TEMPLATE, DARK_COLORS)
LIGHT_STYLESHEET: str = _render_template(_BASE_STYLESHEET_TEMPLATE, LIGHT_COLORS)
AUDIX_STYLESHEET: str = DARK_STYLESHEET

_FOCUS_INDICATOR_DARK_QSS: str = _render_template(_FOCUS_INDICATOR_TEMPLATE, DARK_COLORS)
_FOCUS_INDICATOR_LIGHT_QSS: str = _render_template(_FOCUS_INDICATOR_TEMPLATE, LIGHT_COLORS)


# ---------------------------------------------------------------------------
# Theme Helper Functions
# ---------------------------------------------------------------------------


def is_system_dark() -> bool:
    """Detect whether the host operating system is in Dark mode."""
    app = QGuiApplication.instance()
    if app is not None:
        hints = app.styleHints()
        if hasattr(hints, "colorScheme"):
            return hints.colorScheme() == Qt.ColorScheme.Dark
    return True


def resolve_theme(theme_mode: str = THEME_AUTO) -> str:
    """Resolve 'auto' to 'dark' or 'light' based on the system color scheme."""
    mode = str(theme_mode).lower().strip()
    if mode == THEME_LIGHT:
        return THEME_LIGHT
    elif mode == THEME_DARK:
        return THEME_DARK
    else:
        return THEME_DARK if is_system_dark() else THEME_LIGHT


def get_current_theme() -> str:
    """Return the currently applied theme ('dark' or 'light')."""
    return _CURRENT_THEME


def get_theme_color(token: str, theme_mode: str | None = None) -> str:
    """Return a hex color string for the requested token in the active or requested theme."""
    mode = resolve_theme(theme_mode) if theme_mode else _CURRENT_THEME
    palette = DARK_COLORS if mode == THEME_DARK else LIGHT_COLORS
    return palette.get(token, DARK_COLORS.get(token, "#ffffff"))


def get_icon(name: str, color: str | None = None, theme_mode: str | None = None) -> QIcon:
    """Return a QIcon from QtAwesome styled with the appropriate theme color.

    If color is None, uses text_primary for the resolved theme.
    """
    if color is None:
        color = get_theme_color("text_primary", theme_mode=theme_mode)
    return qta.icon(name, color=color)


def get_theme_stylesheet(theme_mode: str = THEME_AUTO) -> str:
    """Return the QSS stylesheet for the requested theme mode ('dark', 'light', or 'auto')."""
    return DARK_STYLESHEET if resolve_theme(theme_mode) == THEME_DARK else LIGHT_STYLESHEET


def apply_theme(
    target: QWidget | QApplication | None = None,
    theme_mode: str = THEME_AUTO,
    show_focus_indicator: bool = False,
) -> str:
    """Apply the selected theme stylesheet to the target widget or application."""
    global _CURRENT_THEME
    active_theme = resolve_theme(theme_mode)
    _CURRENT_THEME = active_theme

    from ui.widgets.sidebar import NavItemDelegate
    from ui.widgets.toggle_switch import ToggleSwitch

    focus_col = QColor(DARK_COLORS["border_focus"] if active_theme == THEME_DARK else LIGHT_COLORS["border_focus"])

    ToggleSwitch.show_focus_indicator = bool(show_focus_indicator)
    ToggleSwitch.focus_indicator_color = focus_col

    NavItemDelegate.show_focus_indicator = bool(show_focus_indicator)
    NavItemDelegate.focus_indicator_color = focus_col

    colors = DARK_COLORS if active_theme == THEME_DARK else LIGHT_COLORS
    ToggleSwitch._COLOR_ON = QColor(colors["toggle_on"])
    ToggleSwitch._COLOR_OFF = QColor(colors["toggle_off"])
    ToggleSwitch._COLOR_HANDLE = QColor("#ffffff")

    stylesheet = DARK_STYLESHEET if active_theme == THEME_DARK else LIGHT_STYLESHEET
    if show_focus_indicator:
        stylesheet += _FOCUS_INDICATOR_DARK_QSS if active_theme == THEME_DARK else _FOCUS_INDICATOR_LIGHT_QSS

    app = QApplication.instance()
    if app is not None:
        if app.font().pointSize() <= 0:
            app.setFont(QFont("Segoe UI", 10))
        app.setStyleSheet(stylesheet)
    elif target is not None:
        target.setStyleSheet(stylesheet)
    return active_theme
