"""Dark-mode QSS stylesheet and colour constants for the Audix GUI."""

# ---------------------------------------------------------------------------
# Colour palette — reference tokens used by QSS and custom-painted widgets.
# ---------------------------------------------------------------------------

COLORS = {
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

# ---------------------------------------------------------------------------
# Global application stylesheet.
# ---------------------------------------------------------------------------

AUDIX_STYLESHEET = """
/* ── Base ─────────────────────────────────────────────────────────────── */

QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", "SF Pro Display", sans-serif;
    font-size: 13px;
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

QPushButton#StartButton, QPushButton#RestartButton {
    background-color: #238636;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 8px 20px;
    font-weight: 700;
    font-size: 13px;
}

QPushButton#StartButton:hover  { background-color: #2ea043; }
QPushButton#RestartButton      { background-color: #1f6feb; }
QPushButton#RestartButton:hover { background-color: #388bfd; }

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
    padding: 10px 8px;
    border-radius: 6px;
    margin: 2px 0;
}

#BusList::item:selected {
    background-color: #1c2333;
    color: #e94560;
    font-weight: 600;
}

#BusList::item:hover:!selected {
    background-color: #0d1117;
}

#SidebarStatus {
    color: #484f58;
    font-size: 11px;
    font-style: italic;
}

/* ── DSP Rack ─────────────────────────────────────────────────────────── */

#DSPRack {
    background-color: #0d1117;
    border: none;
}

#RackContainer {
    background-color: #0d1117;
}

/* ── Filter Cards ─────────────────────────────────────────────────────── */

#FilterCard {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
}

#FilterCard:hover {
    border-color: #484f58;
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
    margin: 4px 0px;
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

/* ── Tooltips ─────────────────────────────────────────────────────────── */

QToolTip {
    background-color: #1c2333;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 6px;
    font-size: 12px;
}
"""
