"""Unified Auxiliary Inputs panel for Audix (Media Player & App Audio)."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QRectF, QSize, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QHideEvent, QKeyEvent, QPainter, QPen, QShowEvent
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from core.background_audio import BackgroundAudioController
from ui.accessibility import FocusContainerMixin
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.auxiliary.app_audio_tab import AppAudioTab
from ui.widgets.auxiliary.media_tab import MediaPlayerTab
from ui.widgets.auxiliary.shared_footer import AuxiliaryFooter


class TabItemDelegate(QStyledItemDelegate):
    """Custom delegate rendering tab items with active indicator, hover, and focus outlines."""

    def __init__(self, panel: AuxiliaryInputsPanel | None = None) -> None:
        super().__init__(panel)
        self._panel = panel

    def paint(self, painter: QPainter | None, option, index) -> None:  # noqa: N802
        if painter is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = option.rect.toRectF()
        is_hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        is_active = self._panel is not None and index.row() == self._panel.active_tab_index

        # Dynamic theme colors
        accent = QColor(get_theme_color("accent") or "#e94560")
        bg_dark = QColor(get_theme_color("bg_dark") or "#161b22")
        bg_darkest = QColor(get_theme_color("bg_darkest") or "#0d1117")
        bg_hover = QColor(get_theme_color("bg_hover") or "#30363d")
        border = QColor(get_theme_color("border") or "#30363d")

        inner_rect = rect.adjusted(2.0, 1.0, -2.0, -1.0)
        bg = bg_dark if is_active else (bg_hover if is_hover else bg_darkest)

        painter.setPen(QPen(border, 1))
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(inner_rect, 6.0, 6.0)

        if is_active:
            # Top accent bar matching Audix accent
            top_bar = QRectF(inner_rect.left() + 4.0, inner_rect.top(), inner_rect.width() - 8.0, 2.5)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(accent))
            painter.drawRoundedRect(top_bar, 1.0, 1.0)

        super().paint(painter, option, index)

        # High-contrast focus outline
        has_focus = bool(option.state & QStyle.StateFlag.State_HasFocus)
        if has_focus:
            focus_col = QColor(get_theme_color("border_focus"))
            painter.setPen(QPen(focus_col, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(inner_rect, 6.0, 6.0)

        painter.restore()


class AuxiliaryTabNavList(QListWidget):
    """Accessible horizontal tab list that activates on Enter, Return, or Space."""

    def focusInEvent(self, event) -> None:  # noqa: N802
        super().focusInEvent(event)
        if self.currentRow() < 0 and self.count() > 0:
            self.setCurrentRow(0)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:  # noqa: N802
        if event is None:
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            item = self.currentItem()
            if item is not None:
                self.itemActivated.emit(item)
            event.accept()
            return
        super().keyPressEvent(event)


class AuxiliaryInputsPanel(QWidget, FocusContainerMixin):
    """Unified Auxiliary Inputs panel for media player and application audio capture.

    Hosts two independent audio source tabs:
      1. Media Player (playlist, playback, seek, transport)
      2. App Audio (live WASAPI process loopback capture)
    with a persistent shared footer for per-source levels, mix volume, local monitoring,
    bus routing matrix, and auto-ducking.
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        controller: BackgroundAudioController,
        parent: QWidget | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._controller = controller
        self._watch_bridge = watch_bridge or bridge.watch_bridge
        self._active_tab_index = 0

        self.setObjectName("AuxiliaryInputsPanel")
        self.setAccessibleName("Auxiliary Inputs")
        self.setAccessibleDescription("")

        self._setup_ui()

        # Periodic UI update timer for transport and live status displays (~12 fps)
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._on_tick)
        if self.isVisible():
            self._timer.start()

    @property
    def active_tab_index(self) -> int:
        """Currently active tab index."""
        return self._active_tab_index

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(12)

        # ── 1. Header Section ─────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel("Auxiliary Inputs")
        title_lbl.setObjectName("PageTitle")
        title_col.addWidget(title_lbl)

        desc_lbl = QLabel("Route media file and application audio into mix buses")
        desc_lbl.setObjectName("PageSubtitle")
        title_col.addWidget(desc_lbl)
        header_row.addLayout(title_col)
        header_row.addStretch()

        main_layout.addLayout(header_row)

        # ── 2. Two-Tab Section (Media Player & App Audio) ──────────────
        self._tab_nav = AuxiliaryTabNavList()
        self._tab_nav.setObjectName("AuxiliaryTabNav")
        self._tab_nav.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._tab_nav.setIconSize(QSize(14, 14))
        self._tab_nav.setAccessibleName("Auxiliary Tabs")
        self._tab_nav.setViewMode(QListView.ViewMode.ListMode)
        self._tab_nav.setFlow(QListView.Flow.LeftToRight)
        self._tab_nav.setMovement(QListView.Movement.Static)
        self._tab_nav.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._tab_nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._tab_nav.setFixedHeight(40)
        self._tab_nav.setItemDelegate(TabItemDelegate(self))

        self._tab_items = [
            ("fa5s.music", "Media Player"),
            ("fa5s.desktop", "App Audio"),
        ]

        for icon_name, title in self._tab_items:
            item = QListWidgetItem(get_icon(icon_name), f"   {title}")
            item.setSizeHint(QSize(130, 36))
            item.setData(Qt.ItemDataRole.AccessibleTextRole, title)
            self._tab_nav.addItem(item)

        self._tab_nav.setCurrentRow(0)
        self._tab_nav.itemClicked.connect(self._on_tab_item_activated)
        self._tab_nav.itemActivated.connect(self._on_tab_item_activated)
        main_layout.addWidget(self._tab_nav)

        # Content Pane with QStackedWidget
        self._content_pane = QFrame()
        self._content_pane.setObjectName("AuxiliaryContentPane")
        pane_layout = QVBoxLayout(self._content_pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)
        pane_layout.setSpacing(0)

        self._media_tab = MediaPlayerTab(self._bridge, self._controller, parent=self)
        self._app_tab = AppAudioTab(self._bridge, self._controller, parent=self, watch_bridge=self._watch_bridge)

        self._stack = QStackedWidget()
        self._stack.addWidget(self._media_tab)
        self._stack.addWidget(self._app_tab)
        self._stack.setCurrentIndex(0)

        pane_layout.addWidget(self._stack)
        main_layout.addWidget(self._content_pane, stretch=1)
        self._update_pane_style()

        # ── 3. Shared Section (Always Visible Below Tabs) ─────────────
        self._footer = AuxiliaryFooter(self._bridge, self._controller, parent=self)
        main_layout.addWidget(self._footer)

        self.set_focus_root_layout(main_layout)
        self._sync_panel_focus()

    def _update_pane_style(self, theme_mode: str | None = None) -> None:
        border = get_theme_color("border", theme_mode=theme_mode) or "#30363d"
        bg_dark = get_theme_color("bg_dark", theme_mode=theme_mode) or "#161b22"
        self._content_pane.setStyleSheet(f"""
            QFrame#AuxiliaryContentPane {{
                background-color: {bg_dark};
                border: 1px solid {border};
                border-radius: 8px;
            }}
        """)

    def _sync_panel_focus(self) -> None:
        """Chain Tab order across tab navigation list, active tab page, and shared footer."""
        active_page = self._media_tab if self._active_tab_index == 0 else self._app_tab
        self.sync_dynamic_focus_chain(
            self._tab_nav,
            active_page,
            self._footer,
        )

    def _on_tab_item_activated(self, item: QListWidgetItem) -> None:
        row = self._tab_nav.row(item)
        if row in (0, 1):
            self._active_tab_index = row
            self._tab_nav.setCurrentRow(row)
            if (vp := self._tab_nav.viewport()) is not None:
                vp.update()
            self._stack.setCurrentIndex(row)
            self._sync_panel_focus()

    def showEvent(self, event: QShowEvent | None) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, event: QHideEvent | None) -> None:  # noqa: N802
        if self._timer.isActive():
            self._timer.stop()
        super().hideEvent(event)

    def set_active(self, active: bool) -> None:
        """Start or stop the periodic update timer when navigating to/from this page."""
        if active:
            if not self._timer.isActive():
                self._timer.start()
        elif self._timer.isActive():
            self._timer.stop()

    def cleanup(self) -> None:
        """Stop periodic UI timer and release background audio subscriptions."""
        if self._timer.isActive():
            self._timer.stop()
        self._media_tab.cleanup()

    def _on_tick(self) -> None:
        """Periodic tick driving media transport and app audio status updates."""
        self._media_tab.on_tick()
        self._app_tab.on_tick()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme updates across tabs, icons, pane, and footer."""
        for i, (icon_name, _) in enumerate(self._tab_items):
            item = self._tab_nav.item(i)
            if item is not None:
                item.setIcon(get_icon(icon_name, theme_mode=theme_mode))
        self._update_pane_style(theme_mode)
        if (vp := self._tab_nav.viewport()) is not None:
            vp.update()
        self._media_tab.update_theme(theme_mode)
        self._app_tab.update_theme(theme_mode)
        self._footer.update_theme(theme_mode)
