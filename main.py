"""Application bootstrap: assemble the device manager, engine, and CLI."""
import sys

from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine
from ui.cli import run_cli, select_devices
from utils.config import ConfigManager


def main() -> None:
    try:
        config = ConfigManager.load()
    except Exception as exc:
        print(f"Configuration Error: {exc}")
        sys.exit(1)

    device_manager = AudioDeviceManager(config)
    engine = None
    try:
        input_device, output_device = select_devices(device_manager, config)
        stream_config = device_manager.get_stream_config(input_device, output_device, config.get("audio", "frame_ms"))
        engine = AudioEngine(stream_config, config)
        input_stream, output_stream = device_manager.create_streams(
            input_device, output_device, stream_config, engine.input_callback, engine.output_callback
        )
        with input_stream, output_stream:
            run_cli(engine, config)
    except (KeyboardInterrupt, EOFError):
        print("\nTermination requested.")
    except Exception as exc:
        print(f"Error: {exc}")
    finally:
        if engine:
            engine.stop()
        config.close()

    print("Exited.")


if __name__ == "__main__":
    main()
