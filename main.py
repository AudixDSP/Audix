"""Application bootstrap: assemble the device manager, engine, and CLI."""
import sys

from core.device_mgr import AudioDeviceManager
from core.engine import AudioController, AudioEngine
from ui.cli import run_cli, select_devices
from utils.resampler import FRAME_MS


def main() -> None:
    device_manager = AudioDeviceManager()
    try:
        input_device, output_device = select_devices(device_manager)
        config = device_manager.get_stream_config(input_device, output_device, FRAME_MS)
        engine = AudioEngine(**config)
    except Exception as exc:
        print(f"Init Error: {exc}")
        sys.exit(1)

    try:
        input_stream, output_stream = device_manager.create_streams(
            input_device, output_device, config, engine.input_callback, engine.output_callback
        )
    except Exception as exc:
        print(f"Stream Error: {exc}")
        engine.stop()
        sys.exit(1)

    try:
        with input_stream, output_stream:
            run_cli(engine)
    finally:
        engine.stop()

    print("Exited.")


if __name__ == "__main__":
    main()
