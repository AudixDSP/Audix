"""Terminal presentation and control dispatch."""
from __future__ import annotations

import os

from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine


MENU_FEATURES = (
    ("0", "Force Mono Mix (Mixer)", "engine.force_mono"),
    ("1", "High-Pass Filter", "dsp.highpass.enabled"),
    ("2", "Transient Removal", "dsp.transient_removal.enabled"),
    ("3", "Smart Noise Gate (Volume Threshold)", "dsp.noise_gate.enabled"),
    ("4", "RNNoise (AI Suppressor)", "dsp.rnnoise_enabled"),
    ("5", "RNNoise VAD Gate (AI Voice Gate)", "dsp.vad_gate_enabled"),
    ("6", "De-Esser", "dsp.deesser.enabled"),
    ("7", "Compressor", "dsp.compressor.enabled"),
    ("8", "AGC", "dsp.agc.enabled"),
    ("9", "Soft Limiter", "dsp.limiter.enabled"),
)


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
    for shortcut, label, path in MENU_FEATURES:
        print(f" [{shortcut}] {label}: {'ON' if config.get(*path.split('.')) else 'OFF'}")
    print(" [+] Volume Up   [-] Volume Down")
    print(f"     Volume: {engine.volume:.1f}x")
    print(" [r] Factory Reset Config\n [q] Quit\n================================")


def run_cli(engine: AudioEngine, config) -> None:
    while True:
        render_menu(engine, config)
        choice = input("> ").strip().lower()
        if choice == "q":
            return
        feature = next((item for item in MENU_FEATURES if item[0] == choice), None)
        if feature:
            engine.toggle_feature(feature[2])
        elif choice == "+":
            engine.adjust_volume(engine.volume_step)
        elif choice == "-":
            engine.adjust_volume(-engine.volume_step)
        elif choice == "r":
            config.factory_reset()
            engine.reset_state()
