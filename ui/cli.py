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
    ("7", "AGC", "dsp.agc.enabled"),
    ("8", "Compressor", "dsp.compressor.enabled"),
    ("9", "Soft Limiter", "dsp.limiter.enabled"),
)


def select_devices(device_manager: AudioDeviceManager, config) -> tuple[int, int]:
    host_apis = device_manager.list_host_apis()
    if not host_apis:
        raise RuntimeError("No audio host APIs found.")

    default_host_api = device_manager.default_host_api_index()
    valid_host_apis = {api["index"]: api for api in host_apis}
    print("\n--- Host APIs ---")
    for api in host_apis:
        suffix = " (default)" if default_host_api is not None and api["index"] == default_host_api else ""
        print(f" [{api['index']}] {api['name']}{suffix}")
    while True:
        try:
            prompt = "\nSelect Host API ID"
            if default_host_api is not None:
                prompt += f" [{default_host_api}]"
            raw_choice = input(f"{prompt}: ").strip()
            if raw_choice == "" and default_host_api is not None:
                chosen_host_api_index = default_host_api
            else:
                chosen_host_api_index = int(raw_choice)
            if chosen_host_api_index in valid_host_apis:
                break
            print(f"Invalid selection. Please choose an ID from the list: {list(valid_host_apis.keys())}")
        except ValueError:
            print("Please enter a valid numeric host API ID.")

    config.set("device.host_api_name", valid_host_apis[chosen_host_api_index]["name"])

    inputs, outputs = device_manager.get_clean_device_list(chosen_host_api_index)
    if not inputs:
        raise RuntimeError("No suitable audio input devices found.")
    if not outputs:
        raise RuntimeError("No suitable audio output devices found.")

    print("\n--- Devices ---\nINPUTS:")
    for index, name in inputs.items():
        print(f" [{index}] {name}")
    while True:
        try:
            input_device = int(input("\nSelect Input ID: ").strip())
            if input_device in inputs:
                break
            print(f"Invalid selection. Please choose an ID from the list: {list(inputs.keys())}")
        except ValueError:
            print("Please enter a valid numeric device ID.")

    print("\nOUTPUTS:")
    for index, name in outputs.items():
        print(f" [{index}] {name}")
    while True:
        try:
            output_device = int(input("Select Output ID: ").strip())
            if output_device in outputs:
                break
            print(f"Invalid selection. Please choose an ID from the list: {list(outputs.keys())}")
        except ValueError:
            print("Please enter a valid numeric device ID.")

    return input_device, output_device


def render_menu(engine: AudioEngine, config) -> None:
    if config.get("ui", "clear_screen"):
        print("\033[H\033[2J", end="")
    print("================================\n AUDIO DSP CORE\n================================")
    print(f" Channels: In {engine.input_channels}, Out {engine.output_channels}")
    print(f" Input Rate: {engine.input_rate:.0f}Hz, Output Rate: {engine.output_rate:.0f}Hz")
    for shortcut, label, path in MENU_FEATURES:
        print(f" [{shortcut}] {label}: {'ON' if config.get(*path.split('.')) else 'OFF'}")
    print(" [+] Volume Up   [-] Volume Down")
    print(f"     Mic Volume: {engine.input_gain:.1f}x")
    print(' [/lm "path"] Load & Play Background Audio   [/lms] Stop Background Audio')
    print(f"     Background Audio: {engine.background_audio_status}")
    print(" [r] Factory Reset Config\n [q] Quit\n================================")


def run_cli(engine: AudioEngine, config) -> None:
    while True:
        render_menu(engine, config)
        raw_choice = input("> ").strip()
        choice = raw_choice.lower()
        if choice == "q":
            return
        feature = next((item for item in MENU_FEATURES if item[0] == choice), None)
        if feature:
            engine.toggle_feature(feature[2])
        elif choice == "+":
            engine.adjust_input_gain(engine.input_gain_step)
        elif choice == "-":
            engine.adjust_input_gain(-engine.input_gain_step)
        elif choice == "r":
            config.factory_reset()
            engine.reset_state()
        elif choice.startswith("/lm "):
            raw_path = raw_choice[len("/lm "):].strip()
            if len(raw_path) >= 2 and raw_path[0] == raw_path[-1] and raw_path[0] in ('"', "'"):
                raw_path = raw_path[1:-1]
            if raw_path:
                try:
                    engine.load_background_audio(raw_path)
                    print(f"Queued background audio: {raw_path}")
                except Exception as exc:
                    print(f"Failed to queue background audio: {exc}")
            else:
                print('Usage: /lm "<path-to-audio-file>"')
        elif choice == "/lms":
            engine.stop_background_audio()
            print("Background audio stopped.")
