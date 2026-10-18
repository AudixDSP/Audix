"""Dark and Light mode QSS stylesheets and theme manager for the Audix GUI."""
from __future__ import annotations

from typing import Any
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

DARK_COLORS = {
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
}

LIGHT_COLORS = {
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
}


# ---------------------------------------------------------------------------
# Dark Stylesheet
# ---------------------------------------------------------------------------

DARK_STYLESHEET = """
/* ── Base ─────────────────────────────────────────────────────────────── */

QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", "SF Pro Display", sans-serif;
    font-size: 13px;
}

QDialog {
    background-color: #0d1117;
    color: #e6edf3;
}

QStackedWidget {
    background-color: #0d1117;
    border: none;
}

/* ── Top Bar ──────────────────────────────────────────────────────────── */

#TopBar {
    background-color: #161b22;
    border-bottom: 1px solid #30363d;
}

#MasterBar {
    background-color: #131921;
    border-bottom: 1px solid #30363d;
}

#AppTitle {
    font-size: 22px;
    font-weight: 800;
    color: #e94560;
    letter-spacing: 4px;
}

#StatusLabel {
    color: #8b949e;
    font-size: 12px;
}

#DeviceLabel {
    color: #8b949e;
    font-size: 11px;
    font-weight: 600;
}

/* ── ComboBox ─────────────────────────────────────────────────────────── */

QComboBox {
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 28px;
}

QComboBox:hover { border-color: #e94560; }

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #8b949e;
    margin-right: 8px;
}

QComboBox QAbstractItemView {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    selection-background-color: #e94560;
    selection-color: #ffffff;
    padding: 4px;
}

/* ── Buttons ──────────────────────────────────────────────────────────── */

QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #30363d;
    border-color: #8b949e;
}

QPushButton:pressed {
    background-color: #161b22;
}

QPushButton#StartButton {
    background-color: #238636;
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
    background-color: #da3633;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 700;
    font-size: 13px;
}

QPushButton#StopButton:hover {
    background-color: #f85149;
}

QPushButton#RestartButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 6px;
    font-weight: 700;
    font-size: 13px;
}

QPushButton#RestartButton:hover {
    background-color: #30363d;
    border-color: #58a6ff;
    color: #58a6ff;
}

QPushButton#SettingsButton, QPushButton#PresetActionButton, QPushButton#PresetEditButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 12px;
}

QPushButton#SettingsButton:hover, QPushButton#PresetActionButton:hover, QPushButton#PresetEditButton:hover {
    background-color: #30363d;
    border-color: #e94560;
}

QPushButton#SettingsPrimaryButton {
    background-color: #e94560;
    color: #ffffff;
    border: 1px solid #e94560;
    border-radius: 6px;
    padding: 5px 14px;
    font-size: 12px;
    font-weight: 700;
}

QPushButton#SettingsPrimaryButton:hover {
    background-color: #ff5270;
    border-color: #ff5270;
}

QPushButton#SettingsButton:disabled, QPushButton#SettingsPrimaryButton:disabled {
    background-color: #161b22;
    color: #484f58;
    border-color: #21262d;
}

QPushButton#CardHeaderActionBtn, QPushButton#CardHeaderRemoveBtn {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 0px;
}

QPushButton#CardHeaderActionBtn:hover {
    background-color: #30363d;
    border-color: #8b949e;
}

QPushButton#CardHeaderActionBtn:disabled {
    background-color: #161b22;
    border-color: #21262d;
}

QPushButton#CardHeaderRemoveBtn:hover {
    background-color: rgba(233, 69, 96, 0.15);
    border-color: #e94560;
}

QPushButton#HamburgerButton {
    background-color: transparent;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    font-size: 16px;
    font-weight: bold;
    padding: 2px;
}

QPushButton#HamburgerButton:hover {
    background-color: #21262d;
    border-color: #e94560;
}

QToolButton#ChevronButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 0px;
}

QToolButton#ChevronButton:hover {
    background-color: #21262d;
}

/* ── Sidebar ──────────────────────────────────────────────────────────── */

#Sidebar {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}

#SidebarHeader {
    color: #8b949e;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

#BusList {
    background-color: transparent;
    border: none;
    color: #e6edf3;
    font-size: 13px;
    outline: none;
}

#BusList::item {
    padding: 8px 8px;
    border-radius: 6px;
    margin: 2px 0;
}

#BusList::item:selected {
    background-color: #1c2333;
    color: #e94560;
    font-weight: 600;
}

#BusList::item:hover:!selected {
    background-color: #21262d;
}

#SidebarStatus {
    color: #484f58;
    font-size: 11px;
    font-style: italic;
}

/* ── DSP Core ─────────────────────────────────────────────────────────── */

#DSPCore {
    background-color: #0d1117;
    border: none;
}

#RackContainer {
    background-color: #0d1117;
}

/* ── Filter Cards (Windows 11 Accordion Style) ────────────────────────── */

#FilterCard {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
}

#FilterCard:hover {
    border-color: #484f58;
}

#FilterCard[active="true"] {
    border-left: 3px solid #2ea043;
    border-color: rgba(46, 160, 67, 0.45);
}

#VST3Card {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
}

#VST3Card:hover {
    border-color: #484f58;
}

#VST3Card[active="true"] {
    border-left: 3px solid #e94560;
    border-color: rgba(233, 69, 96, 0.45);
}

#CardHeader {
    background-color: transparent;
    border: 2px solid transparent;
    border-radius: 6px;
}

#CardHeader:hover {
    background-color: rgba(255, 255, 255, 0.04);
}

#CardHeader:focus {
    background-color: rgba(255, 255, 255, 0.06);
}

#ChevronIcon {
    color: #8b949e;
    font-size: 11px;
    font-weight: bold;
}

#FilterTitle {
    font-size: 15px;
    font-weight: 700;
    color: #e6edf3;
}

#FilterDescription {
    font-size: 11px;
    color: #8b949e;
}

#CardSeparator {
    color: #30363d;
    margin: 2px 0px;
}

#CardBody {
    background-color: transparent;
}

/* ── Playlist & Tables ────────────────────────────────────────────────── */

QTableWidget,
#PlaylistScrollArea {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-top: none;
    border-top-left-radius: 0px;
    border-top-right-radius: 0px;
    border-bottom-left-radius: 8px;
    border-bottom-right-radius: 8px;
    gridline-color: transparent;
    selection-background-color: #1c2333;
    selection-color: #e94560;
    outline: none;
}

#PlaylistTable {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 8px;
    gridline-color: transparent;
    selection-background-color: #1c2333;
    selection-color: #e94560;
    outline: none;
}

#PlaylistContainer {
    background-color: #161b22;
}

#PlaylistEmptyLabel {
    color: #8b949e;
    font-size: 13px;
    font-style: italic;
    padding: 16px;
}

#PlaylistHeader {
    background-color: #131921;
    border: 1px solid #30363d;
    border-bottom: 1px solid #30363d;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}

#PlaylistHeaderLabel {
    color: #8b949e;
    font-weight: 700;
    font-size: 11px;
}

QTableWidget::item,
#PlaylistTable::item {
    padding: 6px 8px;
    border-bottom: 1px solid #21262d;
}

QTableWidget::item:selected,
#PlaylistTable::item:selected {
    background-color: #1c2333;
    color: #e94560;
    font-weight: 600;
}

QTableWidget::item:hover:!selected,
#PlaylistTable::item:hover:!selected {
    background-color: #21262d;
}

#PlaylistItemCard {
    background-color: transparent;
    border-bottom: 1px solid #21262d;
}

#PlaylistItemCard[active="true"] {
    background-color: #1c2333;
}

QPushButton#PlaylistTrackButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    text-align: left;
    padding: 0px;
}

QPushButton#PlaylistTrackButton:hover {
    background-color: #21262d;
}

QPushButton#PlaylistTrackButton:focus {
    background-color: #1c2333;
    border: 1px solid #58a6ff;
}

#PlaylistItemCard QLabel#PlaylistTitleLabel {
    color: #e6edf3;
    font-weight: 500;
}

#PlaylistItemCard QLabel#PlaylistNumLabel,
#PlaylistItemCard QLabel#PlaylistDurLabel {
    color: #8b949e;
}

QPushButton#PlaylistRowButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 2px;
}

QPushButton#PlaylistRowButton:hover {
    background-color: #21262d;
    border: 1px solid #30363d;
}

QPushButton#PlaylistRowButton:pressed {
    background-color: #1c2333;
}

QPushButton#PlaylistRowButton:focus {
    border: 1px solid #58a6ff;
}

QHeaderView::section {
    background-color: #131921;
    color: #8b949e;
    font-weight: 700;
    font-size: 11px;
    border: none;
    border-bottom: 1px solid #30363d;
    padding: 6px 8px;
}

/* ── Sliders (44 px minimum touch target) ─────────────────────────────── */

QSlider::groove:horizontal {
    background: #30363d;
    height: 6px;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #e94560;
    width: 18px;
    height: 18px;
    margin: -7px 0;
    border-radius: 9px;
    border: 2px solid #0d1117;
}

QSlider::handle:horizontal:hover {
    background: #ff6b81;
    width: 20px;
    height: 20px;
    margin: -8px 0;
    border-radius: 10px;
}

QSlider::sub-page:horizontal {
    background: #e94560;
    border-radius: 3px;
}

/* ── Param Slider Components ─────────────────────────────────────────── */

QLabel#ParamLabel {
    color: #8b949e;
    font-size: 12px;
    font-weight: 500;
}

QLabel#ParamLabel:disabled {
    color: #484f58;
}

QLabel#ParamValueReadout, QLineEdit#ParamValueReadout {
    background-color: #161b22;
    color: #e6edf3;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 1px 4px;
}

QLabel#ParamValueReadout:hover, QLineEdit#ParamValueReadout:hover {
    border-color: #484f58;
}

QLineEdit#ParamValueReadout:focus {
    border-color: #e94560;
}

QLabel#ParamValueReadout:disabled, QLineEdit#ParamValueReadout:disabled {
    background-color: #0d1117;
    color: #484f58;
    border-color: #21262d;
}

QLabel#ParamUnit {
    color: #8b949e;
    font-size: 11px;
    font-weight: 500;
}

QLabel#ParamUnit:disabled {
    color: #484f58;
}

QSlider::groove:horizontal:disabled {
    background: #21262d;
}

QSlider::handle:horizontal:disabled {
    background: #484f58;
    border: 2px solid #21262d;
}

QSlider::sub-page:horizontal:disabled {
    background: #484f58;
}

/* ── Scrollbar ────────────────────────────────────────────────────────── */

QScrollBar:vertical {
    background: #0d1117;
    width: 10px;
    border: none;
}

QScrollBar::handle:vertical {
    background: #484f58;
    border-radius: 5px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover { background: #6e7681; }

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical { height: 0; }

QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical { background: none; }

/* ── Tooltips & Menus ─────────────────────────────────────────────────── */

QToolTip {
    background-color: #1c2333;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 6px;
    font-size: 12px;
}

QMenu {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 0px;
}

QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
    margin: 2px 4px;
}

QMenu::item:selected {
    background-color: #e94560;
    color: #ffffff;
}

QMenu::separator {
    height: 1px;
    background-color: #30363d;
    margin: 4px 8px;
}

/* ── Dialogs & Form Inputs ────────────────────────────────────────────── */

QGroupBox {
    font-weight: 600;
    border: 1px solid #30363d;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 14px;
    color: #e6edf3;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 4px;
    color: #8b949e;
}

QLineEdit {
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 24px;
}

QLineEdit:focus {
    border-color: #e94560;
}

QCheckBox {
    color: #e6edf3;
    spacing: 8px;
}

QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border: 1px solid #30363d;
    border-radius: 4px;
    background-color: #0d1117;
}

QCheckBox::indicator:hover {
    border-color: #e94560;
}

QCheckBox::indicator:checked {
    background-color: #e94560;
    border-color: #e94560;
}

/* ── QTabWidget & QTabBar ─────────────────────────────────────────────── */

QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 8px;
    background-color: #161b22;
    top: -1px;
}

QTabBar::tab {
    background-color: #0d1117;
    color: #8b949e;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 16px;
    margin-right: 4px;
    font-weight: 600;
    font-size: 12px;
}

QTabBar::tab:selected {
    background-color: #161b22;
    color: #e6edf3;
    border-color: #30363d;
    border-top: 2px solid #e94560;
}

QTabBar::tab:hover:!selected {
    background-color: #21262d;
    color: #c9d1d9;
}

/* ── QSpinBox ─────────────────────────────────────────────────────────── */

QSpinBox {
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 24px;
}

QSpinBox:focus {
    border-color: #e94560;
}

QSpinBox::up-button, QSpinBox::down-button {
    background-color: #161b22;
    border: none;
    width: 18px;
}

QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #30363d;
}

/* ── UI Typography & Cards Additional ─────────────────────────────────── */

#PageTitle {
    font-size: 18px;
    font-weight: 800;
    color: #e6edf3;
}

#PageSubtitle {
    color: #8b949e;
    font-size: 12px;
}

#DeviceSubLabel {
    color: #8b949e;
    font-size: 11px;
}

#CardSubSectionTitle {
    color: #8b949e;
    font-size: 12px;
    font-weight: bold;
}

#CardFieldLabel {
    color: #8b949e;
    font-size: 12px;
    font-weight: 600;
}

#CardStatusLabel {
    color: #8b949e;
    font-size: 11px;
}

#TrackTitleLabel {
    font-size: 14px;
    font-weight: 700;
    color: #e6edf3;
}

#TrackMetaLabel {
    color: #8b949e;
    font-size: 11px;
}

#TrackCountLabel {
    color: #8b949e;
    font-size: 12px;
    font-weight: 600;
}

#TimeLabel {
    color: #8b949e;
    font-size: 11px;
    font-weight: 600;
    min-width: 36px;
}

#SectionHeaderLabel {
    color: #8b949e;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

#SectionDivider {
    background-color: #21262d;
    border: none;
    max-height: 1px;
    min-height: 1px;
}

#SignalChainTitle {
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.5px;
    color: #8b949e;
}

#SignalChainCount {
    font-size: 11px;
    font-weight: 600;
    color: #8b949e;
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 2px 6px;
}

#VST3IndexBadge {
    background-color: #21262d;
    color: #8b949e;
    font-weight: bold;
    font-size: 11px;
    padding: 3px 6px;
    border-radius: 4px;
    border: 1px solid #30363d;
}

#VST3PluginTitle {
    font-size: 14px;
    font-weight: 700;
    color: #e6edf3;
}

#VST3PluginSubtitle {
    font-size: 11px;
    color: #8b949e;
}

#VST3EmptyFrame {
    background-color: #161b22;
    border: 1px dashed #30363d;
    border-radius: 8px;
    padding: 36px;
}

#VST3EmptyText {
    font-size: 14px;
    font-weight: 700;
    color: #8b949e;
}

#VST3EmptyDesc {
    font-size: 12px;
    color: #484f58;
}

#SettingsInfoFrame {
    background-color: rgba(233, 69, 96, 0.08);
    border: 1px solid rgba(233, 69, 96, 0.25);
    border-radius: 6px;
    padding: 8px;
}

#SettingsInfoText {
    color: #e6edf3;
    font-size: 12px;
}

#SettingsHintFrame {
    background-color: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 6px;
    padding: 10px;
}

#SettingsHintText {
    color: #8b949e;
    font-size: 11px;
}

#SettingDesc {
    color: #8b949e;
    font-size: 11px;
    margin-left: 24px;
}

QListWidget, #PresetListWidget {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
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
    background-color: #1c2333;
    color: #e94560;
    font-weight: 600;
}

QListWidget::item:hover:!selected, #PresetListWidget::item:hover:!selected {
    background-color: #21262d;
}

QScrollArea {
    background-color: transparent;
    border: none;
}

QMessageBox {
    background-color: #0d1117;
    color: #e6edf3;
}

QMessageBox QLabel {
    color: #e6edf3;
}
"""


# ---------------------------------------------------------------------------
# Light Stylesheet
# ---------------------------------------------------------------------------

LIGHT_STYLESHEET = """
/* ── Base ─────────────────────────────────────────────────────────────── */

QMainWindow, QWidget {
    background-color: #f6f8fa;
    color: #1f2328;
    font-family: "Segoe UI", "Inter", "SF Pro Display", sans-serif;
    font-size: 13px;
}

QDialog {
    background-color: #f6f8fa;
    color: #1f2328;
}

QStackedWidget {
    background-color: #f6f8fa;
    border: none;
}

/* ── Top Bar ──────────────────────────────────────────────────────────── */

#TopBar {
    background-color: #ffffff;
    border-bottom: 1px solid #d0d7de;
}

#MasterBar {
    background-color: #f0f2f5;
    border-bottom: 1px solid #d0d7de;
}

#AppTitle {
    font-size: 22px;
    font-weight: 800;
    color: #e94560;
    letter-spacing: 4px;
}

#StatusLabel {
    color: #656d76;
    font-size: 12px;
}

#DeviceLabel {
    color: #656d76;
    font-size: 11px;
    font-weight: 600;
}

/* ── ComboBox ─────────────────────────────────────────────────────────── */

QComboBox {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 28px;
}

QComboBox:hover { border-color: #e94560; }

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #656d76;
    margin-right: 8px;
}

QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    selection-background-color: #e94560;
    selection-color: #ffffff;
    padding: 4px;
}

/* ── Buttons ──────────────────────────────────────────────────────────── */

QPushButton {
    background-color: #f6f8fa;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #eaeef2;
    border-color: #8c959f;
}

QPushButton:pressed {
    background-color: #d0d7de;
}

QPushButton#StartButton {
    background-color: #1f883d;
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
    background-color: #cf222e;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 700;
    font-size: 13px;
}

QPushButton#StopButton:hover {
    background-color: #a40e26;
}

QPushButton#RestartButton {
    background-color: #f6f8fa;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 8px;
    padding: 6px;
    font-weight: 700;
    font-size: 13px;
}

QPushButton#RestartButton:hover {
    background-color: #eaeef2;
    border-color: #0969da;
    color: #0969da;
}

QPushButton#SettingsButton, QPushButton#PresetActionButton, QPushButton#PresetEditButton {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 12px;
}

QPushButton#SettingsButton:hover, QPushButton#PresetActionButton:hover, QPushButton#PresetEditButton:hover {
    background-color: #f0f2f5;
    border-color: #e94560;
}

QPushButton#SettingsPrimaryButton {
    background-color: #e94560;
    color: #ffffff;
    border: 1px solid #e94560;
    border-radius: 6px;
    padding: 5px 14px;
    font-size: 12px;
    font-weight: 700;
}

QPushButton#SettingsPrimaryButton:hover {
    background-color: #d13650;
    border-color: #d13650;
}

QPushButton#SettingsButton:disabled, QPushButton#SettingsPrimaryButton:disabled {
    background-color: #f6f8fa;
    color: #8c959f;
    border-color: #d0d7de;
}

QPushButton#CardHeaderActionBtn, QPushButton#CardHeaderRemoveBtn {
    background-color: #f6f8fa;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 0px;
}

QPushButton#CardHeaderActionBtn:hover {
    background-color: #eaeef2;
    border-color: #8c959f;
}

QPushButton#CardHeaderActionBtn:disabled {
    background-color: #f6f8fa;
    border-color: #e1e4e8;
}

QPushButton#CardHeaderRemoveBtn:hover {
    background-color: rgba(207, 34, 46, 0.12);
    border-color: #cf222e;
}

QPushButton#HamburgerButton {
    background-color: transparent;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    font-size: 16px;
    font-weight: bold;
    padding: 2px;
}

QPushButton#HamburgerButton:hover {
    background-color: #eaeef2;
    border-color: #e94560;
}

QToolButton#ChevronButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 0px;
}

QToolButton#ChevronButton:hover {
    background-color: #eaeef2;
}

/* ── Sidebar ──────────────────────────────────────────────────────────── */

#Sidebar {
    background-color: #ffffff;
    border-right: 1px solid #d0d7de;
}

#SidebarHeader {
    color: #656d76;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

#BusList {
    background-color: transparent;
    border: none;
    color: #1f2328;
    font-size: 13px;
    outline: none;
}

#BusList::item {
    padding: 8px 8px;
    border-radius: 6px;
    margin: 2px 0;
}

#BusList::item:selected {
    background-color: #ffebe9;
    color: #e94560;
    font-weight: 600;
}

#BusList::item:hover:!selected {
    background-color: #f0f2f5;
}

#SidebarStatus {
    color: #8c959f;
    font-size: 11px;
    font-style: italic;
}

/* ── DSP Core ─────────────────────────────────────────────────────────── */

#DSPCore {
    background-color: #f6f8fa;
    border: none;
}

#RackContainer {
    background-color: #f6f8fa;
}

/* ── Filter Cards (Windows 11 Accordion Style) ────────────────────────── */

#FilterCard {
    background-color: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 10px;
}

#FilterCard:hover {
    border-color: #8c959f;
}

#FilterCard[active="true"] {
    border-left: 3px solid #1f883d;
    border-color: rgba(31, 136, 61, 0.45);
}

#VST3Card {
    background-color: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 8px;
}

#VST3Card:hover {
    border-color: #8c959f;
}

#VST3Card[active="true"] {
    border-left: 3px solid #e94560;
    border-color: rgba(233, 69, 96, 0.45);
}

#CardHeader {
    background-color: transparent;
    border: 2px solid transparent;
    border-radius: 6px;
}

#CardHeader:hover {
    background-color: rgba(0, 0, 0, 0.03);
}

#CardHeader:focus {
    background-color: rgba(0, 0, 0, 0.05);
}

#ChevronIcon {
    color: #656d76;
    font-size: 11px;
    font-weight: bold;
}

#FilterTitle {
    font-size: 15px;
    font-weight: 700;
    color: #1f2328;
}

#FilterDescription {
    font-size: 11px;
    color: #656d76;
}

#CardSeparator {
    color: #d0d7de;
    margin: 2px 0px;
}

#CardBody {
    background-color: transparent;
}

/* ── Playlist & Tables ────────────────────────────────────────────────── */

QTableWidget,
#PlaylistScrollArea {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-top: none;
    border-top-left-radius: 0px;
    border-top-right-radius: 0px;
    border-bottom-left-radius: 8px;
    border-bottom-right-radius: 8px;
    gridline-color: transparent;
    selection-background-color: #ffebe9;
    selection-color: #e94560;
    outline: none;
}

#PlaylistTable {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 8px;
    gridline-color: transparent;
    selection-background-color: #ffebe9;
    selection-color: #e94560;
    outline: none;
}

#PlaylistContainer {
    background-color: #ffffff;
}

#PlaylistEmptyLabel {
    color: #656d76;
    font-size: 13px;
    font-style: italic;
    padding: 16px;
}

#PlaylistHeader {
    background-color: #f0f2f5;
    border: 1px solid #d0d7de;
    border-bottom: 1px solid #d0d7de;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}

#PlaylistHeaderLabel {
    color: #656d76;
    font-weight: 700;
    font-size: 11px;
}

QTableWidget::item,
#PlaylistTable::item {
    padding: 6px 8px;
    border-bottom: 1px solid #f0f2f5;
}

QTableWidget::item:selected,
#PlaylistTable::item:selected {
    background-color: #ffebe9;
    color: #e94560;
    font-weight: 600;
}

QTableWidget::item:hover:!selected,
#PlaylistTable::item:hover:!selected {
    background-color: #f6f8fa;
}

#PlaylistItemCard {
    background-color: transparent;
    border-bottom: 1px solid #f0f2f5;
}

#PlaylistItemCard[active="true"] {
    background-color: #ffebe9;
}

QPushButton#PlaylistTrackButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    text-align: left;
    padding: 0px;
}

QPushButton#PlaylistTrackButton:hover {
    background-color: #f6f8fa;
}

QPushButton#PlaylistTrackButton:focus {
    background-color: #ffebe9;
    border: 1px solid #0969da;
}

#PlaylistItemCard QLabel#PlaylistTitleLabel {
    color: #1f2328;
    font-weight: 500;
}

#PlaylistItemCard QLabel#PlaylistNumLabel,
#PlaylistItemCard QLabel#PlaylistDurLabel {
    color: #656d76;
}

QPushButton#PlaylistRowButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 2px;
}

QPushButton#PlaylistRowButton:hover {
    background-color: #f6f8fa;
    border: 1px solid #d0d7de;
}

QPushButton#PlaylistRowButton:pressed {
    background-color: #ffebe9;
}

QPushButton#PlaylistRowButton:focus {
    border: 1px solid #0969da;
}

QHeaderView::section {
    background-color: #f0f2f5;
    color: #656d76;
    font-weight: 700;
    font-size: 11px;
    border: none;
    border-bottom: 1px solid #d0d7de;
    padding: 6px 8px;
}

/* ── Sliders (44 px minimum touch target) ─────────────────────────────── */

QSlider::groove:horizontal {
    background: #d0d7de;
    height: 6px;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #e94560;
    width: 18px;
    height: 18px;
    margin: -7px 0;
    border-radius: 9px;
    border: 2px solid #ffffff;
}

QSlider::handle:horizontal:hover {
    background: #d73a49;
    width: 20px;
    height: 20px;
    margin: -8px 0;
    border-radius: 10px;
}

QSlider::sub-page:horizontal {
    background: #e94560;
    border-radius: 3px;
}

/* ── Param Slider Components ─────────────────────────────────────────── */

QLabel#ParamLabel {
    color: #1f2328;
    font-size: 12px;
    font-weight: 500;
}

QLabel#ParamLabel:disabled {
    color: #8c959f;
}

QLabel#ParamValueReadout, QLineEdit#ParamValueReadout {
    background-color: #ffffff;
    color: #1f2328;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #d0d7de;
    border-radius: 4px;
    padding: 1px 4px;
}

QLabel#ParamValueReadout:hover, QLineEdit#ParamValueReadout:hover {
    border-color: #8c959f;
}

QLineEdit#ParamValueReadout:focus {
    border-color: #e94560;
}

QLabel#ParamValueReadout:disabled, QLineEdit#ParamValueReadout:disabled {
    background-color: #f6f8fa;
    color: #8c959f;
    border-color: #d0d7de;
}

QLabel#ParamUnit {
    color: #656d76;
    font-size: 11px;
    font-weight: 500;
}

QLabel#ParamUnit:disabled {
    color: #8c959f;
}

QSlider::groove:horizontal:disabled {
    background: #eaeef2;
}

QSlider::handle:horizontal:disabled {
    background: #8c959f;
    border: 2px solid #eaeef2;
}

QSlider::sub-page:horizontal:disabled {
    background: #8c959f;
}

/* ── Scrollbar ────────────────────────────────────────────────────────── */

QScrollBar:vertical {
    background: #f6f8fa;
    width: 10px;
    border: none;
}

QScrollBar::handle:vertical {
    background: #d0d7de;
    border-radius: 5px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover { background: #8c959f; }

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical { height: 0; }

QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical { background: none; }

/* ── Tooltips & Menus ─────────────────────────────────────────────────── */

QToolTip {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 4px;
    padding: 6px;
    font-size: 12px;
}

QMenu {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 4px 0px;
}

QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
    margin: 2px 4px;
}

QMenu::item:selected {
    background-color: #e94560;
    color: #ffffff;
}

QMenu::separator {
    height: 1px;
    background-color: #d0d7de;
    margin: 4px 8px;
}

/* ── Dialogs & Form Inputs ────────────────────────────────────────────── */

QGroupBox {
    font-weight: 600;
    border: 1px solid #d0d7de;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 14px;
    color: #1f2328;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 4px;
    color: #656d76;
}

QLineEdit {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 24px;
}

QLineEdit:focus {
    border-color: #e94560;
}

QCheckBox {
    color: #1f2328;
    spacing: 8px;
}

QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border: 1px solid #d0d7de;
    border-radius: 4px;
    background-color: #ffffff;
}

QCheckBox::indicator:hover {
    border-color: #e94560;
}

QCheckBox::indicator:checked {
    background-color: #e94560;
    border-color: #e94560;
}

/* ── QTabWidget & QTabBar ─────────────────────────────────────────────── */

QTabWidget::pane {
    border: 1px solid #d0d7de;
    border-radius: 8px;
    background-color: #ffffff;
    top: -1px;
}

QTabBar::tab {
    background-color: #f6f8fa;
    color: #656d76;
    border: 1px solid #d0d7de;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 16px;
    margin-right: 4px;
    font-weight: 600;
    font-size: 12px;
}

QTabBar::tab:selected {
    background-color: #ffffff;
    color: #1f2328;
    border-color: #d0d7de;
    border-top: 2px solid #e94560;
}

QTabBar::tab:hover:!selected {
    background-color: #eaeef2;
    color: #24292f;
}

/* ── QSpinBox ─────────────────────────────────────────────────────────── */

QSpinBox {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 24px;
}

QSpinBox:focus {
    border-color: #e94560;
}

QSpinBox::up-button, QSpinBox::down-button {
    background-color: #f6f8fa;
    border: none;
    width: 18px;
}

QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #eaeef2;
}

/* ── UI Typography & Cards Additional ─────────────────────────────────── */

#PageTitle {
    font-size: 18px;
    font-weight: 800;
    color: #1f2328;
}

#PageSubtitle {
    color: #656d76;
    font-size: 12px;
}

#DeviceSubLabel {
    color: #656d76;
    font-size: 11px;
}

#CardSubSectionTitle {
    color: #1f2328;
    font-size: 12px;
    font-weight: bold;
}

#CardFieldLabel {
    color: #1f2328;
    font-size: 12px;
    font-weight: 600;
}

#CardStatusLabel {
    color: #656d76;
    font-size: 11px;
}

#TrackTitleLabel {
    font-size: 14px;
    font-weight: 700;
    color: #1f2328;
}

#TrackMetaLabel {
    color: #656d76;
    font-size: 11px;
}

#TrackCountLabel {
    color: #656d76;
    font-size: 12px;
    font-weight: 600;
}

#TimeLabel {
    color: #656d76;
    font-size: 11px;
    font-weight: 600;
    min-width: 36px;
}

#SectionHeaderLabel {
    color: #656d76;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

#SectionDivider {
    background-color: #d0d7de;
    border: none;
    max-height: 1px;
    min-height: 1px;
}

#SignalChainTitle {
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.5px;
    color: #57606a;
}

#SignalChainCount {
    font-size: 11px;
    font-weight: 600;
    color: #57606a;
    background-color: #f6f8fa;
    border: 1px solid #d0d7de;
    border-radius: 4px;
    padding: 2px 6px;
}

#VST3IndexBadge {
    background-color: #f6f8fa;
    color: #656d76;
    font-weight: bold;
    font-size: 11px;
    padding: 3px 6px;
    border-radius: 4px;
    border: 1px solid #d0d7de;
}

#VST3PluginTitle {
    font-size: 14px;
    font-weight: 700;
    color: #1f2328;
}

#VST3PluginSubtitle {
    font-size: 11px;
    color: #656d76;
}

#VST3EmptyFrame {
    background-color: #ffffff;
    border: 1px dashed #d0d7de;
    border-radius: 8px;
    padding: 36px;
}

#VST3EmptyText {
    font-size: 14px;
    font-weight: 700;
    color: #656d76;
}

#VST3EmptyDesc {
    font-size: 12px;
    color: #8c959f;
}

#SettingsInfoFrame {
    background-color: rgba(233, 69, 96, 0.06);
    border: 1px solid rgba(233, 69, 96, 0.25);
    border-radius: 6px;
    padding: 8px;
}

#SettingsInfoText {
    color: #1f2328;
    font-size: 12px;
}

#SettingsHintFrame {
    background-color: rgba(0, 0, 0, 0.02);
    border: 1px solid rgba(0, 0, 0, 0.08);
    border-radius: 6px;
    padding: 10px;
}

#SettingsHintText {
    color: #656d76;
    font-size: 11px;
}

#SettingDesc {
    color: #656d76;
    font-size: 11px;
    margin-left: 24px;
}

QListWidget, #PresetListWidget {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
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
    background-color: #ffebe9;
    color: #e94560;
    font-weight: 600;
}

QListWidget::item:hover:!selected, #PresetListWidget::item:hover:!selected {
    background-color: #f6f8fa;
}

QScrollArea {
    background-color: transparent;
    border: none;
}

QMessageBox {
    background-color: #f6f8fa;
    color: #1f2328;
}

QMessageBox QLabel {
    color: #1f2328;
}
"""

AUDIX_STYLESHEET = DARK_STYLESHEET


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


# Appended to stylesheet when show_focus_indicator is True — adds prominent focus borders.
_FOCUS_INDICATOR_DARK_QSS = """
QPushButton:focus,
QPushButton#StartButton:focus,
QPushButton#StopButton:focus,
QPushButton#RestartButton:focus,
QPushButton#HamburgerButton:focus,
QPushButton#SettingsButton:focus,
QPushButton#SettingsPrimaryButton:focus,
QPushButton#PresetActionButton:focus,
QPushButton#PresetEditButton:focus {
    border: 2px solid #58a6ff;
}

QToolButton#ChevronButton:focus {
    border: 2px solid #58a6ff;
}

#CardHeader:focus {
    border: 2px solid #58a6ff;
}

QSlider::handle:horizontal:focus {
    border: 2px solid #58a6ff;
}

QComboBox:focus {
    border: 2px solid #58a6ff;
}

QCheckBox:focus {
    outline: none;
}

QCheckBox::indicator:focus {
    border: 2px solid #58a6ff;
}

QLineEdit:focus,
QSpinBox:focus {
    border: 2px solid #58a6ff;
}

QTabBar::tab:focus {
    border: 2px solid #58a6ff;
}

QTableWidget:focus,
QTableView:focus,
QListWidget:focus,
#BusList:focus {
    border: 1px solid #58a6ff;
}
"""

_FOCUS_INDICATOR_LIGHT_QSS = """
QPushButton:focus,
QPushButton#StartButton:focus,
QPushButton#StopButton:focus,
QPushButton#RestartButton:focus,
QPushButton#HamburgerButton:focus,
QPushButton#SettingsButton:focus,
QPushButton#SettingsPrimaryButton:focus,
QPushButton#PresetActionButton:focus,
QPushButton#PresetEditButton:focus {
    border: 2px solid #0969da;
}

QToolButton#ChevronButton:focus {
    border: 2px solid #0969da;
}

#CardHeader:focus {
    border: 2px solid #0969da;
}

QSlider::handle:horizontal:focus {
    border: 2px solid #0969da;
}

QComboBox:focus {
    border: 2px solid #0969da;
}

QCheckBox:focus {
    outline: none;
}

QCheckBox::indicator:focus {
    border: 2px solid #0969da;
}

QLineEdit:focus,
QSpinBox:focus {
    border: 2px solid #0969da;
}

QTabBar::tab:focus {
    border: 2px solid #0969da;
}

QTableWidget:focus,
QTableView:focus,
QListWidget:focus,
#BusList:focus {
    border: 1px solid #0969da;
}
"""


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

    focus_col = QColor("#58a6ff" if active_theme == THEME_DARK else "#0969da")

    ToggleSwitch.show_focus_indicator = bool(show_focus_indicator)
    ToggleSwitch.focus_indicator_color = focus_col

    NavItemDelegate.show_focus_indicator = bool(show_focus_indicator)
    NavItemDelegate.focus_indicator_color = focus_col

    if active_theme == THEME_DARK:
        ToggleSwitch._COLOR_ON = QColor("#2ea043")
        ToggleSwitch._COLOR_OFF = QColor("#484f58")
        ToggleSwitch._COLOR_HANDLE = QColor("#ffffff")
    else:
        ToggleSwitch._COLOR_ON = QColor("#1f883d")
        ToggleSwitch._COLOR_OFF = QColor("#8c959f")
        ToggleSwitch._COLOR_HANDLE = QColor("#ffffff")

    stylesheet = DARK_STYLESHEET if active_theme == THEME_DARK else LIGHT_STYLESHEET
    if show_focus_indicator:
        stylesheet += _FOCUS_INDICATOR_DARK_QSS if active_theme == THEME_DARK else _FOCUS_INDICATOR_LIGHT_QSS

    app = QApplication.instance()
    if app is not None:
        if app.font().pointSize() <= 0:
            app.setFont(QFont("Segoe UI", 10))
        app.setStyleSheet(stylesheet)
    if target is not None and target is not app:
        target.setStyleSheet(stylesheet)
    return active_theme
