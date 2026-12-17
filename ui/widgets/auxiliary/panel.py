"""Unified Auxiliary Inputs panel for Audix (Media Player & App Audio)."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QHideEvent, QShowEvent
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.auxiliary import BackgroundAudioController
from ui.accessibility import FocusContainerMixin, sync_tab_order
from ui.config_bridge import ConfigBridge
from ui.widgets.auxiliary.app_audio_tab import AppAudioTab
from ui.widgets.auxiliary.media_tab import MediaPlayerTab
from ui.widgets.auxiliary.shared_footer import AuxiliaryFooter
from ui.widgets.tab_nav_bar import TabNavBar


class AuxiliaryInputsPanel(QWidget, FocusContainerMixin):
    """Unified Auxiliary Inputs panel for media player and application audio capture.

    Hosts two independent audio source tabs:
      1. Media Player (playlist, playback, seek, transport)
      2. App Audio (live WASAPI process loopback capture)
    with a persistent shared Auto-Ducking footer.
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
        return self._tab_nav.active_index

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
        self._tab_nav = TabNavBar(accessible_name="Auxiliary Tabs", parent=self)
        self._tab_nav.add_tab("fa5s.music", "Media Player")
        self._tab_nav.add_tab("fa5s.desktop", "App Audio")
        self._tab_nav.set_active_index(0)
        self._tab_nav.tab_activated.connect(self._on_tab_activated)
        main_layout.addWidget(self._tab_nav)

        # Content Pane with QStackedWidget
        self._content_pane = QFrame()
        self._content_pane.setObjectName("TabContentPane")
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

        # ── 3. Shared Section (Always Visible Below Tabs) ─────────────
        self._footer = AuxiliaryFooter(self._bridge, parent=self)
        main_layout.addWidget(self._footer)

        self._sync_panel_focus()

    def _sync_panel_focus(self) -> None:
        """Chain Tab order across tab navigation list, active tab page, and shared footer."""
        active_page = self._media_tab if self._tab_nav.active_index == 0 else self._app_tab
        sync_tab_order(
            self._tab_nav,
            active_page,
            self._footer,
        )

    def _on_tab_activated(self, row: int) -> None:
        if row in (0, 1):
            self._stack.setCurrentIndex(row)
            self._sync_panel_focus()

    def showEvent(self, a0: QShowEvent | None) -> None:  # noqa: N802
        super().showEvent(a0)
        if not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, a0: QHideEvent | None) -> None:  # noqa: N802
        if self._timer.isActive():
            self._timer.stop()
        super().hideEvent(a0)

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
        self._app_tab.cleanup()
        self._footer.cleanup()

    def _on_tick(self) -> None:
        """Periodic tick driving media transport and app audio status updates."""
        self._media_tab.on_tick()
        self._app_tab.on_tick()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme updates across tabs, icons, and footer."""
        self._tab_nav.update_theme(theme_mode)
        self._media_tab.update_theme(theme_mode)
        self._app_tab.update_theme(theme_mode)
