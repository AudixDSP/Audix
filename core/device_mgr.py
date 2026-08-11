"""Audio endpoint discovery and sounddevice stream construction."""
from __future__ import annotations

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements.txt.") from exc


class AudioDeviceManager:
    def __init__(self, config) -> None:
        self._config = config

    def get_clean_device_list(self) -> tuple[dict[int, str], dict[int, str]]:
        devices, hostapis = sd.query_devices(), sd.query_hostapis()
        host_api_name = self._config.get("device", "host_api_name")
        target_api_index = next(
            (i for i, api in enumerate(hostapis) if host_api_name.lower() in api["name"].lower()),
            None
        )
        inputs, outputs = {}, {}
        for index, device in enumerate(devices):
            if target_api_index is not None and device["hostapi"] != target_api_index:
                continue
            if device["max_input_channels"] > 0:
                inputs[index] = device["name"]
            if device["max_output_channels"] > 0:
                outputs[index] = device["name"]
        return inputs, outputs

    def get_stream_config(self, input_device: int, output_device: int, frame_ms: int) -> dict:
        try:
            input_info, output_info = sd.query_devices(input_device), sd.query_devices(output_device)
        except Exception as exc:
            raise ValueError(f"Failed to query selected audio devices ({input_device}, {output_device}): {exc}") from exc
        input_channels, output_channels = int(input_info["max_input_channels"]), int(output_info["max_output_channels"])
        if not input_channels or not output_channels:
            raise ValueError("Selected devices must have at least one channel.")
        input_rate, output_rate = float(input_info["default_samplerate"]), float(output_info["default_samplerate"])
        return dict(
            in_channels=input_channels, out_channels=output_channels,
            input_rate=input_rate, output_rate=output_rate,
            input_block=int(round(input_rate * frame_ms / 1000)),
            output_block=int(round(output_rate * frame_ms / 1000)),
        )

    def create_streams(self, input_device, output_device, config, input_callback, output_callback):
        dtype = self._config.get("audio", "stream_dtype")
        latency = self._config.get("audio", "stream_latency")
        input_stream = sd.InputStream(
            device=input_device, samplerate=config["input_rate"], blocksize=config["input_block"],
            dtype=dtype, channels=config["in_channels"], callback=input_callback, latency=latency
        )
        try:
            output_stream = sd.OutputStream(
                device=output_device, samplerate=config["output_rate"], blocksize=config["output_block"],
                dtype=dtype, channels=config["out_channels"], callback=output_callback, latency=latency
            )
        except Exception:
            input_stream.close()
            raise
        return input_stream, output_stream
