"""DSP Rack: scrollable container for the device/preset settings and dynamic signal chain."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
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

from core.device_manager import AudioDeviceManager
from dsp.filters.ir_convolution import validate_ir_file
from dsp.filters.vst3 import (
    VST3Manager,
    import_vst3,
    is_bundled_vst3,
    is_user_vst3,
    resolve_vst3_path,
    validate_vst3_path,
)
from dsp.registry import (
    CANONICAL_FILTER_SPECS,
    get_filter_spec,
    get_filter_type,
    get_specs_by_category,
    is_canonical_order,
    is_instance_id,
    make_instance_id,
    sanitize_chain,
    sort_chain_canonical,
)
from ui.accessibility import announce, safe_remove_widget, sync_tab_order
from ui.config_bridge import ConfigBridge
from ui.protocols import Themable
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.device_panel import DeviceSettingsPanel
from ui.widgets.filter_cards.registry import get_card_class
from utils.logger import get_logger

_logger = get_logger(__name__)

FILTER_DISPLAY_NAMES: dict[str, str] = {
    "highpass": "High-Pass Filter",
    "webrtc_aec": "WebRTC Echo Cancellation",
    "transient_removal": "Transient Removal",
    "noise_gate": "Smart Noise Gate",
    "webrtc_ns": "WebRTC Noise Suppression",
    "deepfilter": "DeepFilterNet",
    "rnnoise": "RNNoise",
    "voice_isolation_tse": "Voice Isolation — TSE",
    "ir_convolution": "IR Convolution",
    "vst3": "VST3 Plugin",
    "deesser": "De-Esser",
    "agc": "Auto Gain Control",
    "webrtc_agc": "WebRTC Auto Gain Control",
    "compressor": "Compressor",
    "limiter": "Soft Limiter",
}


class DSPRack(QScrollArea):
    """Vertically scrollable DSP Rack view containing:
    0. Audio Devices (Left) & Controls/Presets (Right) 2-column header panel.
    1. Signal Chain Toolbar with 'Auto-Calibrate', 'Auto-Sort Order', and '+ Add Filter'.
    2. Empty-state placeholder when chain is empty.
    3. Dynamically reorderable filter cards matching the active signal chain 1:1,
       including standalone cards for each loaded VST3 plugin and IR file.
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
        on_open_calibration: Callable[[str], None] | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DSPCore")
        self.setAccessibleName("")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self._bridge = bridge
        self._watch_bridge = watch_bridge or bridge.watch_bridge
        self._bus_id = bridge.get_active_bus()
        self._dsp_prefix = f"buses.{self._bus_id}.dsp"
        self._get_vst3_manager = get_vst3_manager
        self._vst3_manager = vst3_manager
        self._on_open_vst3 = on_open_vst3
        self._on_open_calibration = on_open_calibration
        self._device_manager = device_manager

        container = QWidget()
        container.setObjectName("RackContainer")
        container.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # ── 1. Device Settings Cards Row ─────
        self._device_settings: DeviceSettingsPanel | None
        if device_manager is not None:
            self._device_settings = DeviceSettingsPanel(device_manager, bridge, self, bus_id=self._bus_id, watch_bridge=self._watch_bridge)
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

        # Auto-Calibrate Button
        self._calibrate_btn = QPushButton(" Auto-Calibrate")
        self._calibrate_btn.setObjectName("SettingsButton")
        self._calibrate_btn.setIcon(get_icon("fa5s.magic"))
        self._calibrate_btn.setIconSize(QSize(13, 13))
        self._calibrate_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._calibrate_btn.setAccessibleName("Auto-Calibrate")
        self._calibrate_btn.setEnabled(self._on_open_calibration is not None)
        self._calibrate_btn.clicked.connect(self._open_calibration_wizard)
        tool_lay.addWidget(self._calibrate_btn)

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

        empty_desc = QLabel("Click '+ Add Filter' to add cleanup, noise suppression, dynamics, IR, or VST3 effects.")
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

        # ── Initial Layout Synchronization & Config Subscription ──
        bridge.config_changed.connect(self._on_config_changed)
        self._sync_chain_layout()

    # -- Card Factory & Lifecycle ------------------------------------------

    def _resolve_vst3_manager(self) -> VST3Manager | None:
        if self._get_vst3_manager is not None:
            return self._get_vst3_manager(self._bus_id)
        return self._vst3_manager

    def _create_card(self, filter_id: str) -> BaseFilterCard | None:
        """Instantiate a UI filter card on-demand for the given filter_id or instance_id."""
        cls: Any = get_card_class(filter_id)
        if not cls:
            return None

        card: BaseFilterCard
        if is_instance_id(filter_id):
            ftype = get_filter_type(filter_id)
            if ftype == "vst3":
                card = cls(
                    self._bridge,
                    instance_id=filter_id,
                    dsp_prefix=self._dsp_prefix,
                    vst3_manager=self._resolve_vst3_manager(),
                    parent=self._cards_container,
                )
            elif ftype == "ir_convolution":
                card = cls(
                    self._bridge,
                    instance_id=filter_id,
                    dsp_prefix=self._dsp_prefix,
                    parent=self._cards_container,
                )
            else:
                card = cls(
                    self._bridge,
                    instance_id=filter_id,
                    dsp_prefix=self._dsp_prefix,
                    parent=self._cards_container,
                )
        elif filter_id == "webrtc_aec":
            card = cls(
                self._bridge,
                dsp_prefix=self._dsp_prefix,
                parent=self._cards_container,
                device_manager=self._device_manager,
                watch_bridge=self._watch_bridge,
            )
        else:
            card = cls(self._bridge, dsp_prefix=self._dsp_prefix, parent=self._cards_container)

        if self._theme_mode is not None and isinstance(card, Themable):
            card.update_theme(self._theme_mode)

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
        self._bus_id = bus_id
        self._dsp_prefix = f"buses.{bus_id}.dsp"
        if self._bridge.get_active_bus() != bus_id:
            self._bridge.set_active_bus(bus_id)
        if self._device_settings is not None:
            self._device_settings.set_bus_id(bus_id)

        for _fid, card in list(self._cards_by_id.items()):
            card.cleanup()
            safe_remove_widget(self._cards_layout, card)
        self._cards_by_id.clear()
        self._sync_chain_layout()

    def _on_config_changed(self, path: str, value: Any) -> None:
        """Sync layout on dsp.chain mutation, bus switch, or full preset reset."""
        chain_key = f"{self._dsp_prefix}.chain"
        if path == "active_bus":
            active = self._bridge.get_active_bus()
            if self._bus_id != active or self._bus_id not in self._bridge.get_buses():
                self.switch_bus(active)
            else:
                self._sync_chain_layout()
        elif path == "":
            active = self._bridge.get_active_bus()
            if self._bus_id != active:
                self.switch_bus(active)
            else:
                self._sync_chain_layout()
        elif path in (chain_key, self._dsp_prefix):
            self._sync_chain_layout()

    def _sync_chain_layout(self) -> None:
        """Synchronize UI cards with the signal chain on-demand."""
        chain = self._get_chain()
        total = len(chain)

        # 1. Update toolbar count label
        word = "Filter" if total == 1 else "Filters"
        self._count_label.setText(f"{total} {word}")

        # 2. Update Auto-Sort button state
        can_sort = (total > 1) and not is_canonical_order(chain)
        self._sort_btn.setEnabled(can_sort)

        # 3. Toggle empty state visibility
        self._empty_frame.setVisible(total == 0)
        self._cards_container.setVisible(total > 0)

        # 4. Remove and destroy cards that are no longer in chain
        active_set = set(chain)
        to_delete = [cid for cid in self._cards_by_id if cid not in active_set]
        for cid in to_delete:
            card = self._cards_by_id.pop(cid)
            card.cleanup()
            safe_remove_widget(self._cards_layout, card)

        # 5. Position, instantiate on demand, and show active cards in exact chain order
        for idx, fid in enumerate(chain):
            active_card = self._cards_by_id.get(fid)
            if active_card is None:
                active_card = self._create_card(fid)
                if active_card is None:
                    continue

                active_card.move_up_requested.connect(lambda target_id=fid: self._move_card(target_id, -1))
                active_card.move_down_requested.connect(lambda target_id=fid: self._move_card(target_id, 1))
                active_card.remove_requested.connect(lambda target_id=fid: self._remove_card(target_id))
                active_card.expansion_changed.connect(lambda _: self.sync_focus_chain())
                active_card.set_rack(self)
                self._cards_by_id[fid] = active_card

            active_card.set_chain_position(idx, total)
            active_card.setVisible(True)
            if self._cards_layout.indexOf(active_card) != idx:
                self._cards_layout.removeWidget(active_card)
                self._cards_layout.insertWidget(idx, active_card)

        # 6. Dynamically rebuild sequential Tab focus chain in exact visual order
        self.sync_focus_chain()

    def sync_focus_chain(self) -> None:
        """Dynamically link keyboard Tab navigation order across all focusable controls."""
        chain = self._get_chain()
        active_cards = [self._cards_by_id[cid] for cid in chain if cid in self._cards_by_id and not self._cards_by_id[cid].isHidden()]

        sync_tab_order(
            self._device_settings,
            [self._calibrate_btn, self._sort_btn, self._add_btn],
            active_cards,
        )

    def _show_add_menu(self) -> None:
        """Construct and display categorized QMenu for adding standard filters, VST3 plugins, and IR filters."""
        menu = QMenu(self)
        current_chain = self._get_chain()
        grouped = get_specs_by_category()

        for category, specs in grouped.items():
            sub_menu = menu.addMenu(category)
            if sub_menu is None:
                continue
            for spec in specs:
                if spec.is_multi_instance:
                    continue
                title = FILTER_DISPLAY_NAMES.get(spec.filter_id, spec.filter_id)
                action = sub_menu.addAction(title)
                if action is None:
                    continue
                if spec.filter_id in current_chain:
                    action.setEnabled(False)
                    action.setCheckable(True)
                    action.setChecked(True)
                else:
                    action.triggered.connect(lambda checked=False, fid=spec.filter_id: self._add_filter(fid))

            if category == "Effects & Plugins":
                sub_menu.addSeparator()
                vst_act = sub_menu.addAction(get_icon("fa5s.plug"), "VST3 Plugin...")
                if vst_act is not None:
                    vst_act.triggered.connect(self._browse_vst3_file)
                ir_act = sub_menu.addAction(get_icon("fa5s.wave-square"), "IR Filter...")
                if ir_act is not None:
                    ir_act.triggered.connect(self._browse_ir_file)

        menu.addSeparator()
        add_all_action = menu.addAction("Add All Standard Filters")
        if add_all_action is not None:
            all_present = all(s.filter_id in current_chain for s in CANONICAL_FILTER_SPECS if not s.is_multi_instance)
            if all_present:
                add_all_action.setEnabled(False)
            else:
                add_all_action.triggered.connect(self._add_all_filters)

        menu.exec(self._add_btn.mapToGlobal(QPoint(0, self._add_btn.height() + 4)))

    def _browse_ir_file(self) -> None:
        """Open file dialog for selecting an impulse response file (.wav)."""
        dialog = QFileDialog(self.window(), "Select Impulse Response (IR) File")
        dialog.setNameFilters(
            [
                "Audio Files (*.wav *.flac *.aiff *.aif *.mp3)",
                "WAV Files (*.wav)",
                "All Files (*.*)",
            ]
        )
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            files = dialog.selectedFiles()
            if files and files[0]:
                self._add_ir_filter_file(files[0])

    def _add_ir_filter_file(self, file_path: str) -> None:
        """Process chosen IR file: validate, create instance config, and append to active chain."""
        p = Path(file_path)
        if not p.is_file():
            return

        valid, err = validate_ir_file(p)
        if not valid:
            QMessageBox.critical(self.window(), "Invalid IR File", f"Cannot load IR file:\n{err}")
            return

        inst_id = make_instance_id("ir_convolution")

        # 1. Write instance config first (§3.5)
        instances = dict(self._bridge.get(self._dsp_prefix, "instances"))
        instances[inst_id] = {
            "type": "ir_convolution",
            "ir_file": str(p.resolve()),
            "enabled": False,
            "mix": 0.25,
            "gain_db": 0.0,
        }
        self._bridge.set(f"{self._dsp_prefix}.instances", instances)

        # 2. Append id to chain
        chain = list(self._get_chain())
        chain.append(inst_id)
        self._bridge.set(f"{self._dsp_prefix}.chain", chain)

        self._sync_chain_layout()
        card = self._cards_by_id.get(inst_id)
        if card is not None:
            card.header_widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
        announce(f"Added IR filter {p.stem}")

    def _browse_vst3_file(self) -> None:
        """Open dialog allowing user to select a .vst3 file or a folder to scan."""
        dialog = QFileDialog(self.window(), "Select VST3 Plugin or Folder")
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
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
        """Import (if necessary), validate, create instance config, and append VST3 plugin to chain."""
        path = source_path
        if not is_user_vst3(source_path) and not is_bundled_vst3(source_path):
            try:
                imported = import_vst3(source_path, overwrite=True)
                path = str(imported)
            except Exception as exc:
                _logger.warning("Failed importing VST3 plugin into user directory, using original path: %s", exc)

        valid, err = validate_vst3_path(path)
        if not valid:
            QMessageBox.critical(self.window(), "Plugin Load Error", f"Cannot load VST3 plugin:\n{err}")
            return

        resolved = resolve_vst3_path(path)
        if resolved is None:
            return

        inst_id = make_instance_id("vst3")

        # 1. Write instance config first (§3.5)
        instances = dict(self._bridge.get(self._dsp_prefix, "instances"))
        instances[inst_id] = {
            "type": "vst3",
            "path": str(resolved),
            "enabled": False,
            "dry_wet": 1.0,
            "parameters": {},
        }
        self._bridge.set(f"{self._dsp_prefix}.instances", instances)

        # 2. Append id to chain
        chain = list(self._get_chain())
        chain.append(inst_id)
        self._bridge.set(f"{self._dsp_prefix}.chain", chain)

        self._sync_chain_layout()
        card = self._cards_by_id.get(inst_id)
        if card is not None:
            card.header_widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
        announce(f"Loaded {resolved.stem}")

    def _add_filter(self, filter_id: str) -> None:
        """Append static filter to end of chain, focus it, and announce."""
        current_chain = self._get_chain()
        if filter_id in current_chain:
            return
        spec = get_filter_spec(filter_id)
        if not spec:
            return

        new_chain = current_chain + [filter_id]
        self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
        self._sync_chain_layout()

        card = self._cards_by_id.get(filter_id)
        if card is not None:
            card.header_widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Added {card.short_title}", card.header_widget)

    def _add_all_filters(self) -> None:
        """Append all remaining registered standard filters to the chain."""
        current_chain = self._get_chain()
        to_add = [s.filter_id for s in CANONICAL_FILTER_SPECS if not s.is_multi_instance and s.filter_id not in current_chain]
        if not to_add:
            return

        new_chain = current_chain + to_add
        self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)
        self._sync_chain_layout()
        announce("Added all filters", self._add_btn)

    def _open_calibration_wizard(self) -> None:
        """Launch the Auto-Calibrate wizard callback for the active bus."""
        if self._on_open_calibration is not None:
            self._on_open_calibration(self._bus_id)

    def _auto_sort_chain(self) -> None:
        """Sort active filters to canonical engineering order, save to config, and announce."""
        current_chain = self._get_chain()
        if is_canonical_order(current_chain):
            return
        had_focus = self._sort_btn.hasFocus()
        sorted_chain = sort_chain_canonical(current_chain)
        self._bridge.set(f"{self._dsp_prefix}.chain", sorted_chain)
        self._sync_chain_layout()
        if had_focus:
            self._add_btn.setFocus(Qt.FocusReason.TabFocusReason)
        announce("Sorted filters to standard audio order", self._add_btn if had_focus else self._sort_btn)

    def _move_card(self, card_id: str, delta: int) -> None:
        """Move filter card up or down in the chain."""
        raw_chain = list(self._get_chain())
        if card_id not in raw_chain:
            return
        idx = raw_chain.index(card_id)
        new_idx = idx + delta
        if not (0 <= new_idx < len(raw_chain)):
            return

        raw_chain[idx], raw_chain[new_idx] = raw_chain[new_idx], raw_chain[idx]
        self._bridge.set(f"{self._dsp_prefix}.chain", raw_chain)
        self._sync_chain_layout()
        card = self._cards_by_id.get(card_id)
        if card is not None:
            card.header_widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Moved {card.short_title} to position {new_idx + 1}", card.header_widget)

    def _remove_card(self, card_id: str) -> None:
        """Remove a filter card from the chain."""
        raw_chain = list(self._get_chain())
        if card_id not in raw_chain:
            return
        idx = raw_chain.index(card_id)

        adj_cid: str | None = None
        if len(raw_chain) > 1:
            adj_cid = raw_chain[idx + 1] if idx + 1 < len(raw_chain) else raw_chain[idx - 1]

        card = self._cards_by_id.get(card_id)
        title = card.short_title if card else card_id

        # 1. Remove from chain first (§3.5)
        new_chain = [fid for fid in raw_chain if fid != card_id]
        self._bridge.set(f"{self._dsp_prefix}.chain", new_chain)

        # 2. Clean up instance config or disable static filter
        if is_instance_id(card_id):
            instances = dict(self._bridge.get(self._dsp_prefix, "instances"))
            if card_id in instances:
                del instances[card_id]
                self._bridge.set(f"{self._dsp_prefix}.instances", instances)
            if get_filter_type(card_id) == "vst3":
                mgr = self._resolve_vst3_manager()
                if mgr:
                    mgr.release_instance(card_id)
        else:
            spec = get_filter_spec(card_id)
            if spec:
                self._bridge.set(f"{self._dsp_prefix}.{spec.enable_key_rel}", False)

        self._sync_chain_layout()

        adj_card = self._cards_by_id.get(adj_cid) if adj_cid else None
        if adj_card is not None and not adj_card.isHidden():
            adj_card.header_widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Removed {title}", adj_card.header_widget)
        else:
            self._add_btn.setFocus(Qt.FocusReason.ShortcutFocusReason)
            announce(f"Removed {title}", self._add_btn)

    # -- Device and VST3 Integrations --------------------------------------

    def set_vst3_manager(self, vst3_manager: VST3Manager | None, on_open_vst3: Callable[[], None] | None = None) -> None:
        """Inject or update VST3Manager reference on DSPRack."""
        self._vst3_manager = vst3_manager
        self._get_vst3_manager = None
        if on_open_vst3 is not None:
            self._on_open_vst3 = on_open_vst3
        self._sync_chain_layout()

    def get_ordered_cards(self) -> list[BaseFilterCard]:
        """Return ordered list of visible filter cards in the current chain."""
        chain = self._get_chain()
        return [self._cards_by_id[cid] for cid in chain if cid in self._cards_by_id and not self._cards_by_id[cid].isHidden()]

    @property
    def cards(self) -> list[BaseFilterCard]:
        return list(self._cards_by_id.values())

    @property
    def cards_by_id(self) -> dict[str, BaseFilterCard]:
        return dict(self._cards_by_id)

    def get_card(self, filter_id: str) -> BaseFilterCard | None:
        """Retrieve a filter card by filter_id."""
        return self._cards_by_id.get(filter_id)

    @property
    def vst3_manager(self) -> VST3Manager | None:
        """Return the current VST3Manager instance."""
        return self._vst3_manager

    @property
    def bridge(self) -> ConfigBridge:
        return self._bridge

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
        self._calibrate_btn.setIcon(get_icon("fa5s.magic", color=get_theme_color("text_secondary", theme_mode=theme_mode), theme_mode=theme_mode))
        self._sort_btn.setIcon(get_icon("fa5s.sort-amount-down", color=get_theme_color("text_secondary", theme_mode=theme_mode), theme_mode=theme_mode))
        self._add_btn.setIcon(get_icon("fa5s.plus", color="#ffffff", theme_mode=theme_mode))
        self._empty_icon.setPixmap(get_icon("fa5s.stream", color=get_theme_color("text_muted", theme_mode=theme_mode), theme_mode=theme_mode).pixmap(32, 32))
        for card in self._cards_by_id.values():
            if isinstance(card, Themable):
                card.update_theme(theme_mode)
