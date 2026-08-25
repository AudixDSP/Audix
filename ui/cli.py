"""Terminal presentation and control dispatch."""
from __future__ import annotations

import os

from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine


COMMANDS = (
    ("/mono", "Force Mono Mix (Mixer)", "engine.force_mono"),
    ("/highpass", "High-Pass Filter", "dsp.highpass.enabled"),
    ("/transient", "Transient Removal", "dsp.transient_removal.enabled"),
    ("/noisegate", "Smart Noise Gate (Volume Threshold)", "dsp.noise_gate.enabled"),
    ("/rnnoise", "RNNoise (AI Suppressor)", "dsp.rnnoise_enabled"),
    ("/vad", "RNNoise VAD Gate (AI Voice Gate)", "dsp.vad_gate_enabled"),
    ("/deesser", "De-Esser", "dsp.deesser.enabled"),
    ("/agc", "AGC", "dsp.agc.enabled"),
    ("/compressor", "Compressor", "dsp.compressor.enabled"),
    ("/limiter", "Soft Limiter", "dsp.limiter.enabled"),
    ("/sidetone", "Sidetone Monitor", "sidetone.enabled"),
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


def render_menu(engine: AudioEngine, config, help_visible: bool = False, monitor=None) -> None:
    if config.get("ui", "clear_screen"):
        print("\033[H\033[2J", end="")
    print("================================\n AUDIO DSP CORE\n================================")
    if monitor is not None:
        backup_suffix = " (Backup Device)" if getattr(monitor, "is_using_backup_device", False) else ""
        device_name = getattr(monitor, "active_device_name", "Unknown")
        print(f" Input Device: {device_name}{backup_suffix}")
    print(f" Channels: In {engine.input_channels}, Out {engine.output_channels}")
    print(f" Input Rate: {engine.input_rate:.0f}Hz, Output Rate: {engine.output_rate:.0f}Hz")
    for _slash, label, path in COMMANDS:
        print(f" {label}: {'ON' if config.get(*path.split('.')) else 'OFF'}")
    print(f" Mic Volume: {engine.input_gain:.1f}x")
    print(f" Background Audio: {engine.background_audio_status}")
    print("--------------------------------")
    print(" Type /help to see available commands.")
    if help_visible:
        print("\n--- Command Reference ---")
        for cmd, label, _path in COMMANDS:
            print(f"  {cmd:<12} Toggle {label}")
        print(f"  {'+':<12} Mic Volume Up (+{engine.input_gain_step:.1f})")
        print(f"  {'-':<12} Mic Volume Down (-{engine.input_gain_step:.1f})")
        print(f"  {'/lm \"path\"':<12} Load & Play Background Audio")
        print(f"  {'/lms':<12} Stop Background Audio")
        print(f"  {'/reset':<12} Factory Reset Config")
        print(f"  {'/help':<12} Toggle Command Reference")
        print(f"  {'/quit':<12} Quit Application")
        print("-------------------------")
    print("================================")


def run_cli(engine: AudioEngine, config, monitor=None) -> None:
    help_visible = False
    message: str | None = None
    while True:
        render_menu(engine, config, help_visible=help_visible, monitor=monitor)
        if message:
            print(message)
            message = None
        try:
            raw_choice = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            return
        if not raw_choice:
            continue
        choice = raw_choice.lower()

        if choice == "/help":
            help_visible = not help_visible
            continue

        if choice == "/quit":
            return

        if choice == "/reset":
            config.factory_reset()
            engine.reset_state()
            message = "Config reset to factory defaults."
            continue

        if choice == "+":
            engine.adjust_input_gain(engine.input_gain_step)
            continue
        elif choice == "-":
            engine.adjust_input_gain(-engine.input_gain_step)
            continue

        feature = next((item for item in COMMANDS if item[0].lower() == choice), None)
        if feature:
            engine.toggle_feature(feature[2])
            continue

        if choice.startswith("/lm "):
            raw_path = raw_choice[len("/lm "):].strip()
            if len(raw_path) >= 2 and raw_path[0] == raw_path[-1] and raw_path[0] in ('"', "'"):
                raw_path = raw_path[1:-1]
            if raw_path:
                try:
                    engine.load_background_audio(raw_path)
                    message = f"Queued background audio: {raw_path}"
                except Exception as exc:
                    message = f"Failed to queue background audio: {exc}"
            else:
                message = 'Usage: /lm "<path-to-audio-file>"'
            continue
        elif choice == "/lms":
            engine.stop_background_audio()
            message = "Background audio stopped."
            continue

        message = "Unknown command. Type /help for the list of commands."
