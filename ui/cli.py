"""Terminal presentation and control dispatch."""
from __future__ import annotations

import os

from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine


def select_devices(device_manager: AudioDeviceManager) -> tuple[int, int]:
    inputs, outputs = device_manager.get_clean_device_list()
    print("\n--- Devices ---\nINPUTS:")
    for index, name in inputs.items():
        print(f" [{index}] {name}")
    input_device = int(input("\nSelect Input ID: "))
    print("\nOUTPUTS:")
    for index, name in outputs.items():
        print(f" [{index}] {name}")
    output_device = int(input("Select Output ID: "))
    return input_device, output_device


def render_menu(engine: AudioEngine, config) -> None:
    if config.get("ui", "clear_screen"):
        os.system("cls" if os.name == "nt" else "clear")
    print("================================\n AUDIO DSP CORE\n================================")
    print(f" Channels: In {engine.input_channels}, Out {engine.output_channels}")
    print(f" Input Rate: {engine.input_rate:.0f}Hz, Output Rate: {engine.output_rate:.0f}Hz")
    print(f" [1] RNNoise: {'ON' if engine.rnnoise_enabled else 'OFF'}")
    print(f" [2] Noise Gate (VAD): {'ON' if engine.vad_gate_enabled else 'OFF'}")
    print(f" [3] Force Mono Mix: {'ON' if engine.force_mono else 'OFF'}")
    print(" [+] Volume Up   [-] Volume Down")
    print(f"     Volume: {engine.volume:.1f}x\n [q] Quit\n================================")


def run_cli(engine: AudioEngine, config) -> None:
    while True:
        render_menu(engine, config)
        choice = input("> ").strip().lower()
        if choice == "q":
            return
        if choice == "1":
            engine.toggle_rnnoise()
        elif choice == "2":
            engine.toggle_vad_gate()
        elif choice == "3":
            engine.toggle_mono()
        elif choice == "+":
            engine.adjust_volume(engine.volume_step)
        elif choice == "-":
            engine.adjust_volume(-engine.volume_step)
