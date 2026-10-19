"""DSP Core: scrollable container for the device/preset settings and dynamic signal chain."""
from __future__ import annotations

from typing import Any, Callable

from PyQt6.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from core.vst3_manager import VST3Manager
from dsp.registry import (
    CANONICAL_FILTER_SPECS,
    get_filter_spec,
    get_specs_by_category,
    is_canonical_order,
    sanitize_chain,
    sort_chain_canonical,
)
from ui.accessibility import DynamicFocusChainMixin, DynamicFocusManager, announce
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.device_panel import DeviceSettingsPanel
from ui.widgets.filter_cards import VST3HostCard
from ui.widgets.filter_cards.registry import get_card_class

FILTER_DISPLAY_NAMES: dict[str, str] = {
    "highpass": "High-Pass Filter",
    "webrtc_aec": "WebRTC Echo Cancellation",
    "transient_removal": "Transient Removal",
    "webrtc_transient": "WebRTC Transient Suppressor",
    "noise_gate": "Smart Noise Gate",
    "webrtc_ns": "WebRTC Noise Suppression",
    "deepfilter": "DeepFilterNet",
    "rnnoise": "RNNoise",
    "ir_convolution": "IR Convolution",
    "vst3": "VST3 Effects Rack",
    "deesser": "De-Esser",
    "agc": "Auto Gain Control",
    "webrtc_agc": "WebRTC Auto Gain Control",
    "compressor": "Compressor",
    "limiter": "Soft Limiter",
}


class DSPCore(QScrollArea, DynamicFocusChainMixin):
    """Vertically scrollable DSP Core view containing:
    0. Bus Tab Bar (Top) for creating, switching, and deleting multi-buses.
    1. Audio Devices (Left) & Controls/Presets (Right) 2-column header panel.
    2. Signal Chain Toolbar with '+ Add Filter' categorized menu and 'Auto-Sort Order'.
    3. Empty-state placeholder when chain is empty.
    4. Dynamically reorderable filter cards matching ``dsp.chain`` 1:1.
    """

    device_changed = pyqtSignal(int)

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
        vst3_manager: VST3Manager | None = None,
        on_open_vst3: Callable[[], None] | None = None,
        get_vst3_manager: Callable[[str], VST3Manager] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DSPCore")
        self.setAccessibleName("")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self._bridge = bridge
        self._bus_id = bridge.get_active_bus()
        self._dsp_prefix = f"buses.{self._bus_id}.dsp"
        self._get_vst3_manager = get_vst3_manager
        self._vst3_manager = vst3_manager
        self._on_open_vst3 = on_open_vst3

        container = QWidget()
        container.setObjectName("RackContainer")
        container.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # ── 1. Device Settings Cards Row (Input & Output Settings) ─────
        if device_manager is not None:
            self._device_settings = DeviceSettingsPanel(device_manager, bridge, self, bus_id=self._bus_id)
            self._device_settings.device_changed.connect(self.device_changed)
            layout.addWidget(self._device_settings)
        else:
            self._device_settings = None

        # ── 2. Signal Chain Toolbar Row ───────────────────────────────
        toolbar = QWidget()
        toolbar.setObjectName("SignalChainToolbar")
        tool_lay = QHBoxLayout(toolbar)
        tool_lay.setContentsMargins(0, 4, 0, 4)
        tool_lay.setSpacing(10)

        title_box = QHBoxLayout()
        title_box.setSpacing(8)

        chain_title = QLabel("SIGNAL CHAIN")
        chain_title.setObjectName("SignalChainTitle")
        title_box.addWidget(chain_title)

        self._count_label = QLabel("0 Filters")
        self._count_label.setObjectName("SignalChainCount")
        title_box.addWidget(self._count_label)
        tool_lay.addLayout(title_box)

        tool_lay.addStretch(1)

        # Auto-Sort Button
        self._sort_btn = QPushButton(" Auto-Sort Order")
        self._sort_btn.setObjectName("SettingsButton")
        self._sort_btn.setIcon(get_icon("fa5s.sort-amount-down"))
        self._sort_btn.setIconSize(QSize(13, 13))
        self._sort_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._sort_btn.setAccessibleName("Auto-sort filters")
        self._sort_btn.clicked.connect(self._auto_sort_chain)
        tool_lay.addWidget(self._sort_btn)

        # + Add Filter Button
        self._add_btn = QPushButton(" + Add Filter")
        self._add_btn.setObjectName("SettingsPrimaryButton")
        self._add_btn.setIcon(get_icon("fa5s.plus", color="#ffffff"))
        self._add_btn.setIconSize(QSize(12, 12))
        self._add_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._add_btn.setAccessibleName("Add Filter")
        self._add_btn.clicked.connect(self._show_add_menu)
        tool_lay.addWidget(self._add_btn)

        layout.addWidget(toolbar)

        # ── 3. Empty State Frame (Shown when chain is empty) ──────────
        self._empty_frame = QFrame()
        self._empty_frame.setObjectName("VST3EmptyFrame")
        self._empty_frame.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._empty_frame.setAccessibleName("")
        empty_lay = QVBoxLayout(self._empty_frame)
        empty_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_lay.setSpacing(8)

        self._empty_icon = QLabel()
        self._empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_icon.setPixmap(get_icon("fa5s.stream", color=get_theme_color("text_muted")).pixmap(32, 32))
        empty_lay.addWidget(self._empty_icon)

        empty_title = QLabel("Signal Chain is Empty")
        empty_title.setObjectName("VST3EmptyText")
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_lay.addWidget(empty_title)

        empty_desc = QLabel("Click '+ Add Filter' to add cleanup, noise suppression, or dynamics processing.")
        empty_desc.setObjectName("VST3EmptyDesc")
        empty_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_lay.addWidget(empty_desc)

        layout.addWidget(self._empty_frame)

        # ── 4. Dynamic Filter Cards Container ─────────────────────────
        self._theme_mode: str | None = None
        self._cards_container = QWidget(container)
        self._cards_container.setObjectName("FilterCardsContainer")
        self._cards_container.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._cards_layout = QVBoxLayout(self._cards_container)
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        self._cards_layout.setSpacing(12)

        self._cards_by_id: dict[str, BaseFilterCard] = {}

        layout.addWidget(self._cards_container)
        layout.addStretch()
        self.setWidget(container)

        # ── Initial Layout Synchronization & Config Subscription ─────
        bridge.config_changed.connect(self._on_config_changed)
        self._sync_chain_layout()

    # -- Card Factory & Lifecycle ------------------------------------------

    def _resolve_vst3_manager(self) -> VST3Manager | None:
        if self._get_vst3_manager is not None:
            return self._get_vst3_manager(self._bus_id)
        return self._vst3_manager

    def _create_card(self, filter_id: str) -> BaseFilterCard | None:
        """Instantiate a UI filter card on-demand for the given filter_id."""
        cls = get_card_class(filter_id)
        if not cls:
            return None
        if cls is VST3HostCard:
            card = cls(
                self._bridge,
                dsp_prefix=self._dsp_prefix,
                vst3_manager=self._resolve_vst3_manager(),
                on_open_vst3=self._on_open_vst3,
            )
        else:
            card = cls(self._bridge, dsp_prefix=self._dsp_prefix)

        if self._theme_mode is not None and hasattr(card, "update_theme"):
            card.update_theme(self._theme_mode)

        # Wire reordering, removal, and expansion signals
        card.move_up_requested.connect(lambda fid=filter_id: self._move_card(fid, -1))
        card.move_down_requested.connect(lambda fid=filter_id: self._move_card(fid, 1))
        card.remove_requested.connect(lambda fid=filter_id: self._remove_filter(fid))
        if hasattr(card, "expansion_changed"):
            card.expansion_changed.connect(lambda _: self.sync_focus_chain())
        return card

    # -- Signal Chain Accessors & Mutators ---------------------------------

    def _get_chain(self) -> list[str]:
        """Fetch current chain list from config for the configured dsp_prefix."""
        chain_val = self._bridge.get(self._dsp_prefix, "chain")
        if isinstance(chain_val, list):
            return sanitize_chain(list(chain_val))
        return []

    def switch_bus(self, bus_id: str) -> None:
        """Switch active DSP bus and rebind all panels to the new bus prefix."""
        if self._bus_id == bus_id and self._dsp_prefix == f"buses.{bus_id}.dsp":
            return
        self._bus_id = bus_id
        self._dsp_prefix = f"buses.{bus_id}.dsp"
        if self._bridge.get_active_bus() != bus_id:
            self._bridge.set_active_bus(bus_id)
        if self._device_settings is not None:
            self._device_settings.set_bus_id(bus_id)
        for fid, card in list(self._cards_by_id.items()):
            DynamicFocusManager.safe_remove_widget(self._cards_layout, card)
        self._cards_by_id.clear()
        self._sync_chain_layout()
        card = self._cards_by_id.get("vst3")
        if isinstance(card, VST3HostCard):
            card.set_vst3_manager(self._resolve_vst3_manager(), self._on_open_vst3)

    def _on_config_changed(self, path: str, value: Any) -> None:
        """Sync layout on dsp.chain mutation, bus switch, or full preset reset."""
        chain_key = f"{self._dsp_prefix}.chain"
        if path == "active_bus":
            if str(value) != self._bus_id:
                self.switch_bus(str(value))
        elif path == "":
            active = self._bridge.get_active_bus()
            if self._bus_id != active or self._bus_id not in self._bridge.get_buses():
                self.switch_bus(active)
            else:
                self._sync_chain_layout()
        elif path == chain_key or path == self._dsp_prefix:
            self._sync_chain_layout()

    def _sync_chain_layout(self) -> None:
        """Synchronize UI cards with dsp.chain on-demand.

        Instantiates cards for newly added filters, destroys cards for removed filters,
        and reorders existing cards without re-creating them.
        """
        current_chain = self._get_chain()
        total = len(current_chain)

        # 1. Update toolbar count label
        word = "Filter" if total == 1 else "Filters"
        self._count_label.setText(f"{total} {word}")

        # 2. Update Auto-Sort button state (disabled when already in canonical order)
        can_sort = (total > 1) and not is_canonical_order(current_chain)
        self._sort_btn.setEnabled(can_sort)

        # 3. Toggle empty state visibility
        self._empty_frame.setVisible(total == 0)
        self._cards_container.setVisible(total > 0)

        # 4. Remove and destroy cards that are no longer in current_chain
        active_set = set(current_chain)
        to_delete = [fid for fid in self._cards_by_id if fid not in active_set]
        for fid in to_delete:
            card = self._cards_by_id.pop(fid)
            DynamicFocusManager.safe_remove_widget(self._cards_layout, card)

        # 5. Position, instantiate on demand, and show active cards in exact chain order
        for idx, fid in enumerate(current_chain):
            card = self._cards_by_id.get(fid)
            if card is None:
                card = self._create_card(fid)
                if card is None:
                    continue
                self._cards_by_id[fid] = card

            card.set_chain_position(idx, total)
            card.setVisible(True)
            self._cards_layout.removeWidget(card)
            self._cards_layout.insertWidget(idx, card)

        # 6. Dynamically rebuild sequential Tab focus chain in exact visual order
        self.sync_focus_chain()

    def sync_focus_chain(self) -> None:
        """Dynamically link keyboard Tab navigation order across all focusable controls
        in exact visual reading order:
        Bus Tab Bar -> Device Settings -> Toolbar -> Active Signal Chain Cards.
        """
        chain = self._get_chain()
        active_cards = [
            self._cards_by_id[fid]
            for fid in chain
            if fid in self._cards_by_id and not self._cards_by_id[fid].isHidden()
        ]

        self.sync_dynamic_focus_chain(
            self._device_settings,
            [self._sort_btn, self._add_btn],
            active_cards,
        )

    def _show_add_menu(self) -> None:
        """Construct and display categorized QMenu for adding filters."""
        menu = QMenu(self)
        current_chain = self._get_chain()
        grouped = get_specs_by_category()

        for category, specs in grouped.items():
            sub_menu = menu.addMenu(category)
            for spec in specs:
                title = FILTER_DISPLAY_NAMES.get(spec.filter_id, spec.filter_id)
                action = sub_menu.addAction(title)
                if spec.filter_id in current_chain:
                    action.setEnabled(False)
                    action.setCheckable(True)
                    action.setChecked(True)
                else:
                    action.triggered.connect(lambda checked=False, fid=spec.filter_id: self._add_filter(fid))

        menu.addSeparator()
        add_all_action = menu.addAction("Add All Filters")
        all_present = all(s.filter_id in current_chain for s in CANONICAL_FILTER_SPECS)
        if all_present:
            add_all_action.setEnabled(False)
        else:
            add_all_action.triggered.connect(self._add_all_filters)

        menu.exec(self._add_btn.mapToGlobal(QPoint(0, self._add_btn.height())))

    def _add_filter(self, filter_id: str) -> None:
        """Append filter to end of chain, preserve default config enabled state, focus it, and announce."""
        current_chain = self._get_chain()
        if filter_id in current_chain:
            return
        spec = get_filter_spec(filter_id)
        if not spec:
            return

        # 1. Append to end of chain in config (preserves filter's default enabled state)
        new_chain = current_chain + [filter_id]
        self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
        self._sync_chain_layout()

        # 2. Focus newly added card header and announce
        card = self._cards_by_id.get(filter_id)
        if card is not None:
            card._header.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Added {card.short_title}", card._header)

    def _add_all_filters(self) -> None:
        """Append all remaining registered filters to the chain without forcing them enabled."""
        current_chain = self._get_chain()
        to_add = [s.filter_id for s in CANONICAL_FILTER_SPECS if s.filter_id not in current_chain]
        if not to_add:
            return

        new_chain = current_chain + to_add
        self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
        self._sync_chain_layout()
        announce("Added all filters", self._add_btn)

    def _auto_sort_chain(self) -> None:
        """Sort active filters to canonical engineering order, save to config, and announce."""
        current_chain = self._get_chain()
        if is_canonical_order(current_chain):
            return
        sorted_chain = sort_chain_canonical(current_chain)
        self._bridge.set(f"{self._dsp_prefix}.chain", sorted_chain)
        self._sync_chain_layout()
        announce("Sorted filters to standard audio order", self._sort_btn)

    def _move_card(self, filter_id: str, delta: int) -> None:
        """Move card up or down in chain, preserve focus on card header, and announce."""
        current_chain = list(self._get_chain())
        if filter_id not in current_chain:
            return
        idx = current_chain.index(filter_id)
        new_idx = idx + delta
        if not (0 <= new_idx < len(current_chain)):
            return

        current_chain[idx], current_chain[new_idx] = current_chain[new_idx], current_chain[idx]
        self._bridge.set(f"{self._dsp_prefix}.chain", current_chain)
        self._sync_chain_layout()

        card = self._cards_by_id.get(filter_id)
        if card is not None:
            card._header.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Moved {card.short_title} to position {new_idx + 1}", card._header)

    def _remove_filter(self, filter_id: str) -> None:
        """Remove filter from chain, disable it, move focus to adjacent card or Add button, and announce."""
        current_chain = list(self._get_chain())
        if filter_id not in current_chain:
            return
        idx = current_chain.index(filter_id)
        spec = get_filter_spec(filter_id)
        card = self._cards_by_id.get(filter_id)
        title = card.short_title if card else filter_id

        # Determine adjacent target for focus
        target_focus_widget = None
        if len(current_chain) > 1:
            if idx + 1 < len(current_chain):
                adj_id = current_chain[idx + 1]
            else:
                adj_id = current_chain[idx - 1]
            adj_card = self._cards_by_id.get(adj_id)
            if adj_card is not None:
                target_focus_widget = adj_card._header
        else:
            target_focus_widget = self._add_btn

        # 1. Disable filter in config
        if spec:
            self._bridge.set(f"{self._dsp_prefix}.{spec.enable_key_rel}", False)

        # 2. Remove filter ID from chain in config
        new_chain = [fid for fid in current_chain if fid != filter_id]
        self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
        self._sync_chain_layout()

        # 3. Focus target and announce
        if target_focus_widget is not None:
            target_focus_widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Removed {title}", target_focus_widget)
        else:
            announce(f"Removed {title}")

    # -- Device and VST3 Integrations --------------------------------------

    def set_vst3_manager(self, vst3_manager, on_open_vst3=None) -> None:
        """Inject or update VST3Manager reference on the embedded VST3HostCard."""
        self._vst3_manager = vst3_manager
        self._get_vst3_manager = None
        if on_open_vst3 is not None:
            self._on_open_vst3 = on_open_vst3
        card = self._cards_by_id.get("vst3")
        if isinstance(card, VST3HostCard):
            card.set_vst3_manager(vst3_manager, on_open_vst3)

    @property
    def cards(self) -> list[BaseFilterCard]:
        return list(self._cards_by_id.values())

    @property
    def cards_by_id(self) -> dict[str, BaseFilterCard]:
        return self._cards_by_id

    @property
    def active_bus_id(self) -> str:
        return self._bus_id

    @property
    def device_settings(self) -> DeviceSettingsPanel | None:
        return self._device_settings

    def selected_input(self) -> int | None:
        if self._device_settings is not None:
            return self._device_settings.selected_input()
        return None

    def selected_output(self) -> int | None:
        if self._device_settings is not None:
            return self._device_settings.selected_output()
        return None

    def refresh_devices(self) -> None:
        if self._device_settings is not None:
            self._device_settings.refresh_devices()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme update to device settings, toolbar, and child cards."""
        self._theme_mode = theme_mode
        if self._device_settings is not None:
            self._device_settings.update_theme(theme_mode)
        self._sort_btn.setIcon(
            get_icon("fa5s.sort-amount-down", color=get_theme_color("text_secondary", theme_mode=theme_mode), theme_mode=theme_mode)
        )
        self._empty_icon.setPixmap(
            get_icon("fa5s.stream", color=get_theme_color("text_muted", theme_mode=theme_mode), theme_mode=theme_mode).pixmap(32, 32)
        )
        for card in self._cards_by_id.values():
            if hasattr(card, "update_theme"):
                card.update_theme(theme_mode)
