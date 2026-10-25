"""DSP Core: scrollable container for the device/preset settings and dynamic signal chain."""
from __future__ import annotations

from typing import Any, Callable

import qtawesome as qta
from PyQt6.QtCore import QPoint, QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QCursor, QDesktopServices
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from core.vst3_manager import (
    VST3Item,
    VST3Manager,
    get_user_vst3_dir,
    import_vst3,
    is_bundled_vst3,
    is_user_vst3,
)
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
from ui.widgets.filter_cards import IRConvolutionCard, VST3HostCard, VST3PluginCard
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
    0. Audio Devices (Left) & Controls/Presets (Right) 2-column header panel.
    1. Signal Chain Toolbar with '+ Add Filter' and 'Auto-Sort Order'.
    2. Empty-state placeholder when chain is empty.
    3. Dynamically reorderable filter cards matching the active signal chain 1:1,
       including standalone cards for each loaded VST3 plugin.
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

        empty_desc = QLabel("Click '+ Add Filter' to add cleanup, noise suppression, dynamics, or VST3 effects.")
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

        # ── Initial Layout Synchronization & Config/Manager Subscription ──
        bridge.config_changed.connect(self._on_config_changed)
        init_mgr = self._resolve_vst3_manager()
        if init_mgr is not None:
            init_mgr.subscribe_changes(self._on_vst3_manager_changed)
        self._sync_chain_layout()

    # -- Card Factory & Lifecycle ------------------------------------------

    def _resolve_vst3_manager(self) -> VST3Manager | None:
        if self._get_vst3_manager is not None:
            return self._get_vst3_manager(self._bus_id)
        return self._vst3_manager

    def _on_vst3_manager_changed(self) -> None:
        """Handle background VST3Manager mutations by scheduling UI layout sync on Qt thread."""
        QTimer.singleShot(0, self._sync_chain_layout)

    def _create_card(self, filter_id: str) -> BaseFilterCard | None:
        """Instantiate a UI filter card on-demand for the given standard filter_id."""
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

        return card

    # -- Signal Chain Accessors & Mutators ---------------------------------

    def _get_chain(self) -> list[str]:
        """Fetch current chain list from config for the configured dsp_prefix."""
        chain_val = self._bridge.get(self._dsp_prefix, "chain")
        if isinstance(chain_val, list):
            return sanitize_chain(list(chain_val))
        return []

    def _get_ir_slots(self) -> list[dict[str, Any]]:
        """Fetch current IR slots from config, falling back to legacy single IR configuration if present."""
        from pathlib import Path
        slots_val = self._bridge.get(self._dsp_prefix, "ir_convolution", "slots")
        if isinstance(slots_val, list) and slots_val:
            return [dict(s) for s in slots_val if isinstance(s, dict)]
        ir_file = str(self._bridge.get(self._dsp_prefix, "ir_convolution", "ir_file") or "")
        if ir_file:
            return [{
                "id": "ir_default",
                "name": Path(ir_file).stem,
                "file": ir_file,
                "enabled": bool(self._bridge.get(self._dsp_prefix, "ir_convolution", "enabled")),
                "mix": float(self._bridge.get(self._dsp_prefix, "ir_convolution", "mix")),
                "gain_db": float(self._bridge.get(self._dsp_prefix, "ir_convolution", "gain_db")),
            }]
        return []

    def _save_ir_slots(self, slots: list[dict[str, Any]]) -> None:
        """Persist IR slots list to config, keeping primary slot synced with legacy fields."""
        self._bridge.set(f"{self._dsp_prefix}.ir_convolution.slots", slots)
        if slots:
            def_mix = self._bridge.get(self._dsp_prefix, "ir_convolution", "mix")
            def_gain = self._bridge.get(self._dsp_prefix, "ir_convolution", "gain_db")
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.ir_file", slots[0].get("file", ""))
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.mix", slots[0].get("mix", def_mix))
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.gain_db", slots[0].get("gain_db", def_gain))
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.enabled", any(s.get("enabled", True) for s in slots))
        else:
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.ir_file", "")
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.enabled", False)

    def _get_chain_items(self) -> list[tuple[str, str, Any]]:
        """Return list of (card_id, card_type, data) representing the full active chain.

        Expands 'vst3' into individual cards for each loaded plugin, and 'ir_convolution'
        into individual cards for each active IR filter slot.
        """
        chain = self._get_chain()
        mgr = self._resolve_vst3_manager()
        vst_items = mgr.items if mgr is not None else []

        # Auto-ensure 'vst3' slot is in the pipeline chain when plugins are present
        if vst_items and "vst3" not in chain:
            chain = chain + ["vst3"]
            self._bridge.set(f"{self._dsp_prefix}.chain", chain)
            self._bridge.set(f"{self._dsp_prefix}.vst3.enabled", True)

        ir_slots = self._get_ir_slots()
        if ir_slots and "ir_convolution" not in chain:
            chain = chain + ["ir_convolution"]
            self._bridge.set(f"{self._dsp_prefix}.chain", chain)
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.enabled", True)

        chain_items: list[tuple[str, str, Any]] = []
        for fid in chain:
            if fid == "vst3":
                for it in vst_items:
                    chain_items.append((f"vst3_{it.item_id}", "vst3", it))
            elif fid == "ir_convolution":
                if ir_slots:
                    for slot in ir_slots:
                        chain_items.append((f"ir_{slot['id']}", "ir", slot))
                else:
                    chain_items.append(("std_ir_convolution", "filter", "ir_convolution"))
            else:
                chain_items.append((f"std_{fid}", "filter", fid))
        return chain_items

    def switch_bus(self, bus_id: str) -> None:
        """Switch active DSP bus and rebind all panels to the new bus prefix."""
        if self._bus_id == bus_id and self._dsp_prefix == f"buses.{bus_id}.dsp":
            return
        old_mgr = self._resolve_vst3_manager()
        if old_mgr is not None:
            old_mgr.unsubscribe_changes(self._on_vst3_manager_changed)

        self._bus_id = bus_id
        self._dsp_prefix = f"buses.{bus_id}.dsp"
        if self._bridge.get_active_bus() != bus_id:
            self._bridge.set_active_bus(bus_id)
        if self._device_settings is not None:
            self._device_settings.set_bus_id(bus_id)

        new_mgr = self._resolve_vst3_manager()
        if new_mgr is not None:
            new_mgr.subscribe_changes(self._on_vst3_manager_changed)

        for fid, card in list(self._cards_by_id.items()):
            DynamicFocusManager.safe_remove_widget(self._cards_layout, card)
        self._cards_by_id.clear()
        self._sync_chain_layout()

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
        """Synchronize UI cards with the signal chain on-demand."""
        chain_items = self._get_chain_items()
        total = len(chain_items)

        # 1. Update toolbar count label
        word = "Filter" if total == 1 else "Filters"
        self._count_label.setText(f"{total} {word}")

        # 2. Update Auto-Sort button state (disabled when already in canonical order)
        raw_chain = self._get_chain()
        can_sort = (len(raw_chain) > 1) and not is_canonical_order(raw_chain)
        self._sort_btn.setEnabled(can_sort)

        # 3. Toggle empty state visibility
        self._empty_frame.setVisible(total == 0)
        self._cards_container.setVisible(total > 0)

        # 4. Remove and destroy cards that are no longer in chain_items
        active_set = {cid for cid, _, _ in chain_items}
        to_delete = [cid for cid in self._cards_by_id if cid not in active_set]
        for cid in to_delete:
            card = self._cards_by_id.pop(cid)
            DynamicFocusManager.safe_remove_widget(self._cards_layout, card)

        # 5. Position, instantiate on demand, and show active cards in exact chain order
        mgr = self._resolve_vst3_manager()
        for idx, (cid, ctype, cdata) in enumerate(chain_items):
            card = self._cards_by_id.get(cid)
            if card is None:
                if ctype == "vst3":
                    if mgr is None:
                        continue
                    card = VST3PluginCard(
                        self._bridge,
                        cdata,
                        mgr,
                        self._dsp_prefix,
                        parent=self._cards_container,
                    )
                elif ctype == "ir":
                    card = IRConvolutionCard(
                        self._bridge,
                        self._dsp_prefix,
                        slot_data=cdata,
                        parent=self._cards_container,
                    )
                else:
                    card = self._create_card(cdata)
                    if card is None:
                        continue

                if self._theme_mode is not None and hasattr(card, "update_theme"):
                    card.update_theme(self._theme_mode)

                # Standard reordering, removal, and expansion signals
                card.move_up_requested.connect(lambda target_id=cid: self._move_card(target_id, -1))
                card.move_down_requested.connect(lambda target_id=cid: self._move_card(target_id, 1))
                card.remove_requested.connect(lambda target_id=cid: self._remove_card(target_id))
                if hasattr(card, "expansion_changed"):
                    card.expansion_changed.connect(lambda _: self.sync_focus_chain())
                self._cards_by_id[cid] = card
            else:
                if ctype == "vst3" and hasattr(card, "update_from_item"):
                    card.update_from_item(cdata)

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
        chain_items = self._get_chain_items()
        active_cards = [
            self._cards_by_id[cid]
            for cid, _, _ in chain_items
            if cid in self._cards_by_id and not self._cards_by_id[cid].isHidden()
        ]

        self.sync_dynamic_focus_chain(
            self._device_settings,
            [self._sort_btn, self._add_btn],
            active_cards,
        )

    def _show_add_menu(self) -> None:
        """Construct and display categorized QMenu for adding standard filters, VST3 plugins, and IR filters."""
        menu = QMenu(self)
        current_chain = self._get_chain()
        grouped = get_specs_by_category()

        for category, specs in grouped.items():
            sub_menu = menu.addMenu(category)
            for spec in specs:
                if spec.filter_id in ("vst3", "ir_convolution"):
                    continue  # VST3 plugins and IR filters are loaded via dedicated items below
                title = FILTER_DISPLAY_NAMES.get(spec.filter_id, spec.filter_id)
                action = sub_menu.addAction(title)
                if spec.filter_id in current_chain:
                    action.setEnabled(False)
                    action.setCheckable(True)
                    action.setChecked(True)
                else:
                    action.triggered.connect(lambda checked=False, fid=spec.filter_id: self._add_filter(fid))

            if category == "Effects & Plugins":
                sub_menu.addSeparator()
                vst_act = sub_menu.addAction(get_icon("fa5s.plug"), "VST3 Plugin...")
                vst_act.triggered.connect(self._browse_vst3_file)
                ir_act = sub_menu.addAction(get_icon("fa5s.wave-square"), "IR Filter...")
                ir_act.triggered.connect(self._browse_ir_file)

        menu.addSeparator()
        add_all_action = menu.addAction("Add All Standard Filters")
        all_present = all(s.filter_id in current_chain for s in CANONICAL_FILTER_SPECS if s.filter_id not in ("vst3", "ir_convolution"))
        if all_present:
            add_all_action.setEnabled(False)
        else:
            add_all_action.triggered.connect(self._add_all_filters)

        menu.exec(self._add_btn.mapToGlobal(QPoint(0, self._add_btn.height())))

    def _browse_ir_file(self) -> None:
        """Open file dialog allowing user to select an Impulse Response audio file."""
        dialog = QFileDialog(self.window(), "Select Impulse Response (IR) File")
        dialog.setNameFilters([
            "Audio Files (*.wav *.flac *.aiff *.aif *.mp3)",
            "WAV Files (*.wav)",
            "All Files (*.*)",
        ])
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            files = dialog.selectedFiles()
            if files and files[0]:
                self._add_ir_filter_file(files[0])

    def _add_ir_filter_file(self, file_path: str) -> None:
        """Process chosen IR file: validate and append a new IR card to the active chain."""
        from pathlib import Path
        import uuid
        from dsp.filters.ir_convolution import validate_ir_file

        p = Path(file_path)
        if not p.is_file():
            return

        valid, err = validate_ir_file(p)
        if not valid:
            QMessageBox.critical(self.window(), "Invalid IR File", f"Cannot load IR file:\n{err}")
            return

        slot_id = uuid.uuid4().hex[:8]
        slot_name = p.stem
        def_mix = float(self._bridge.get(self._dsp_prefix, "ir_convolution", "mix"))
        def_gain = float(self._bridge.get(self._dsp_prefix, "ir_convolution", "gain_db"))
        new_slot = {
            "id": slot_id,
            "name": slot_name,
            "file": str(p.resolve()),
            "enabled": True,
            "mix": def_mix,
            "gain_db": def_gain,
        }

        slots = list(self._get_ir_slots())
        slots.append(new_slot)
        self._save_ir_slots(slots)

        chain = self._get_chain()
        if "ir_convolution" not in chain:
            new_chain = chain + ["ir_convolution"]
            self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
        self._bridge.set(f"{self._dsp_prefix}.ir_convolution.enabled", True)

        self._sync_chain_layout()
        card = self._cards_by_id.get(f"ir_{slot_id}")
        if card is not None:
            card._header.setFocus(Qt.FocusReason.ShortcutFocusReason)
        announce(f"Added IR filter {slot_name}")

    def _browse_vst3_file(self) -> None:
        """Open dialog allowing user to select a .vst3 file or a folder to scan."""
        dialog = QFileDialog(self.window(), "Select VST3 Plugin or Folder")
        dialog.setNameFilters(["VST3 Plugins (*.vst3)", "All Files (*.*)"])
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

        folder_btn = QPushButton("Scan Current Folder", dialog)
        folder_btn.setObjectName("SettingsButton")
        folder_btn.setIcon(get_icon("fa5s.folder-open"))
        selected_folder: list[str] = []

        def on_folder_selected() -> None:
            selected_folder.append(dialog.directory().absolutePath())
            dialog.accept()

        folder_btn.clicked.connect(on_folder_selected)

        lay = dialog.layout()
        if lay is not None:
            lay.addWidget(folder_btn)

        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            if selected_folder:
                chosen_path = selected_folder[0]
            else:
                files = dialog.selectedFiles()
                chosen_path = files[0] if files else ""

            if chosen_path:
                self._handle_vst3_path(chosen_path)

    def _handle_vst3_path(self, chosen_path: str) -> None:
        """Process chosen path: if folder, scan and load all .vst3 plugins; if file, load it directly."""
        from pathlib import Path
        p = Path(chosen_path)
        if not p.exists():
            return

        if p.is_dir() and p.suffix.lower() != ".vst3":
            found = list(p.glob("**/*.vst3"))
            if not found:
                QMessageBox.information(
                    self.window(),
                    "No Plugins Found",
                    f"No .vst3 plugins were found in folder:\n{p}",
                )
                return
            for vst_item in found:
                self._load_vst3_path(str(vst_item))
        else:
            self._load_vst3_path(str(p))

    def _load_vst3_path(self, source_path: str) -> None:
        """Asynchronously load a VST3 plugin file into the active bus manager."""
        mgr = self._resolve_vst3_manager()
        if not mgr:
            return
        path = source_path
        if not is_user_vst3(source_path) and not is_bundled_vst3(source_path):
            try:
                imported = import_vst3(source_path, overwrite=True)
                path = str(imported)
            except Exception:
                pass

        def on_complete(success: bool, msg: str, item: VST3Item | None) -> None:
            QTimer.singleShot(0, lambda: self._on_vst3_loaded_result(success, msg, item))

        mgr.load_plugin_async(path, on_complete=on_complete)

    def _on_vst3_loaded_result(self, success: bool, msg: str, item: VST3Item | None) -> None:
        """Handle asynchronous load completion result on the Qt thread."""
        if success and item:
            chain = self._get_chain()
            if "vst3" not in chain:
                new_chain = chain + ["vst3"]
                self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
            self._bridge.set(f"{self._dsp_prefix}.vst3.enabled", True)
            self._sync_chain_layout()
            card = self._cards_by_id.get(f"vst3_{item.item_id}")
            if card is not None:
                card._header.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Loaded {item.name}")
        else:
            QMessageBox.critical(self.window(), "Plugin Load Error", msg)
            announce("Failed to load plugin")

    def _add_filter(self, filter_id: str) -> None:
        """Append filter to end of chain, preserve default config enabled state, focus it, and announce."""
        current_chain = self._get_chain()
        if filter_id in current_chain:
            return
        spec = get_filter_spec(filter_id)
        if not spec:
            return

        new_chain = current_chain + [filter_id]
        self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
        self._sync_chain_layout()

        card = self._cards_by_id.get(f"std_{filter_id}")
        if card is not None:
            card._header.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Added {card.short_title}", card._header)

    def _add_all_filters(self) -> None:
        """Append all remaining registered standard filters to the chain."""
        current_chain = self._get_chain()
        to_add = [
            s.filter_id for s in CANONICAL_FILTER_SPECS
            if s.filter_id not in ("vst3", "ir_convolution") and s.filter_id not in current_chain
        ]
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

    def _move_card(self, card_id: str, delta: int) -> None:
        """Move filter card up or down in the chain."""
        chain_items = self._get_chain_items()
        cids = [item[0] for item in chain_items]
        if card_id not in cids:
            return
        idx = cids.index(card_id)
        new_idx = idx + delta
        if not (0 <= new_idx < len(chain_items)):
            return

        cur_cid, cur_type, cur_data = chain_items[idx]
        adj_cid, adj_type, adj_data = chain_items[new_idx]
        mgr = self._resolve_vst3_manager()

        if cur_type == "vst3" and adj_type == "vst3" and mgr is not None:
            # Reorder within the VST3 host rack
            items = mgr.items
            from_vst = next((i for i, it in enumerate(items) if it.item_id == cur_data.item_id), None)
            to_vst = next((i for i, it in enumerate(items) if it.item_id == adj_data.item_id), None)
            if from_vst is not None and to_vst is not None:
                mgr.reorder_plugin(from_vst, to_vst)
        elif cur_type == "ir" and adj_type == "ir":
            # Reorder within the IR filter slots
            slots = self._get_ir_slots()
            from_ir = next((i for i, s in enumerate(slots) if s.get("id") == cur_data.get("id")), None)
            to_ir = next((i for i, s in enumerate(slots) if s.get("id") == adj_data.get("id")), None)
            if from_ir is not None and to_ir is not None:
                slots[from_ir], slots[to_ir] = slots[to_ir], slots[from_ir]
                self._save_ir_slots(slots)
        else:
            # Reorder across the global dsp.chain
            raw_chain = list(self._get_chain())
            cur_chain_id = "vst3" if cur_type == "vst3" else ("ir_convolution" if cur_type == "ir" else cur_data)
            adj_chain_id = "vst3" if adj_type == "vst3" else ("ir_convolution" if adj_type == "ir" else adj_data)
            if cur_chain_id in raw_chain and adj_chain_id in raw_chain and cur_chain_id != adj_chain_id:
                idx1 = raw_chain.index(cur_chain_id)
                idx2 = raw_chain.index(adj_chain_id)
                raw_chain[idx1], raw_chain[idx2] = raw_chain[idx2], raw_chain[idx1]
                self._bridge.set(f"{self._dsp_prefix}.chain", raw_chain)

        self._sync_chain_layout()
        card = self._cards_by_id.get(card_id)
        if card is not None:
            card._header.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Moved {card.short_title} to position {new_idx + 1}", card._header)

    def _remove_card(self, card_id: str) -> None:
        """Remove a filter card (standard filter, VST3 plugin, or IR filter) from the chain."""
        chain_items = self._get_chain_items()
        cids = [item[0] for item in chain_items]
        if card_id not in cids:
            return
        idx = cids.index(card_id)
        target_item = chain_items[idx]

        # Determine adjacent target for focus before removing
        adj_cid: str | None = None
        if len(chain_items) > 1:
            if idx + 1 < len(chain_items):
                adj_cid = chain_items[idx + 1][0]
            else:
                adj_cid = chain_items[idx - 1][0]

        _, ctype, cdata = target_item
        mgr = self._resolve_vst3_manager()
        card = self._cards_by_id.get(card_id)
        title = card.short_title if card else card_id

        if ctype == "vst3" and mgr is not None:
            mgr.remove_plugin(cdata.item_id)
            if not mgr.items:
                new_chain = [fid for fid in self._get_chain() if fid != "vst3"]
                self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
                self._bridge.set(f"{self._dsp_prefix}.vst3.enabled", False)
        elif ctype == "ir":
            slots = [s for s in self._get_ir_slots() if s.get("id") != cdata.get("id")]
            self._save_ir_slots(slots)
            if not slots:
                new_chain = [fid for fid in self._get_chain() if fid != "ir_convolution"]
                self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
                self._bridge.set(f"{self._dsp_prefix}.ir_convolution.enabled", False)
        elif ctype == "filter":
            spec = get_filter_spec(cdata)
            if spec:
                self._bridge.set(f"{self._dsp_prefix}.{spec.enable_key_rel}", False)
            new_chain = [fid for fid in self._get_chain() if fid != cdata]
            self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)

        self._sync_chain_layout()

        # Restore focus to adjacent card header in the chain, or Add Filter button if chain is empty
        adj_card = self._cards_by_id.get(adj_cid) if adj_cid else None
        if adj_card is not None and not adj_card.isHidden():
            adj_card._header.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Removed {title}", adj_card._header)
        else:
            self._add_btn.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Removed {title}", self._add_btn)

    # -- Device and VST3 Integrations --------------------------------------

    def set_vst3_manager(self, vst3_manager: VST3Manager | None, on_open_vst3: Callable[[], None] | None = None) -> None:
        """Inject or update VST3Manager reference on DSPCore."""
        if self._vst3_manager and self._vst3_manager is not vst3_manager:
            self._vst3_manager.unsubscribe_changes(self._on_vst3_manager_changed)
        self._vst3_manager = vst3_manager
        self._get_vst3_manager = None
        if on_open_vst3 is not None:
            self._on_open_vst3 = on_open_vst3
        if vst3_manager is not None:
            vst3_manager.subscribe_changes(self._on_vst3_manager_changed)
        self._sync_chain_layout()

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
        self._add_btn.setIcon(
            get_icon("fa5s.plus", color="#ffffff", theme_mode=theme_mode)
        )
        self._empty_icon.setPixmap(
            get_icon("fa5s.stream", color=get_theme_color("text_muted", theme_mode=theme_mode), theme_mode=theme_mode).pixmap(32, 32)
        )
        for card in self._cards_by_id.values():
            if hasattr(card, "update_theme"):
                card.update_theme(theme_mode)
