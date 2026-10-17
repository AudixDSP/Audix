"""Audio endpoint discovery and sounddevice stream construction."""
from __future__ import annotations

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements.txt.") from exc


class AudioDeviceManager:
    def __init__(self, config) -> None:
        self._config = config

    def list_host_apis(self) -> list[dict]:
        return [
            {
                "index": index,
                "name": api["name"],
                "default_input_device": api["default_input_device"],
                "default_output_device": api["default_output_device"],
            }
            for index, api in enumerate(sd.query_hostapis())
        ]

    def default_host_api_index(self) -> int | None:
        host_api_name = self._config.get("device", "host_api_name")
        if not host_api_name:
            return None
        needle = str(host_api_name).lower()
        host_apis = self.list_host_apis()
        exact = next((api["index"] for api in host_apis if api["name"].lower() == needle), None)
        if exact is not None:
            return exact
        return next((api["index"] for api in host_apis if needle in api["name"].lower()), None)

    def default_input_device_index(self) -> int | None:
        host_api_index = self.default_host_api_index()
        if host_api_index is not None:
            try:
                for api in self.list_host_apis():
                    if api["index"] == host_api_index:
                        dev = api.get("default_input_device")
                        if dev is not None and dev >= 0:
                            return int(dev)
            except Exception:
                pass

        default_name = ""
        try:
            device_info = sd.query_devices(kind="input")
            if device_info:
                default_name = device_info.get("name", "")
        except Exception:
            pass

        if not default_name:
            try:
                default_dev = sd.default.device
                if isinstance(default_dev, (list, tuple)) and len(default_dev) > 0:
                    dev_idx = default_dev[0]
                    if dev_idx is not None and dev_idx >= 0:
                        default_name = sd.query_devices(dev_idx).get("name", "")
            except Exception:
                pass

        if default_name:
            norm_target = default_name.strip().lower()
            try:
                all_devices = list(sd.query_devices())
                if host_api_index is not None:
                    for idx, dev in enumerate(all_devices):
                        if dev.get("hostapi") == host_api_index and dev.get("max_input_channels", 0) > 0:
                            dname = dev.get("name", "").strip().lower()
                            if norm_target in dname or dname in norm_target:
                                return idx
                for idx, dev in enumerate(all_devices):
                    if dev.get("max_input_channels", 0) > 0:
                        dname = dev.get("name", "").strip().lower()
                        if norm_target in dname or dname in norm_target:
                            return idx
            except Exception:
                pass

        try:
            default_dev = sd.default.device
            if isinstance(default_dev, (list, tuple)) and len(default_dev) > 0:
                dev = default_dev[0]
                if dev is not None and dev >= 0:
                    return int(dev)
        except Exception:
            pass
        return None

    def default_output_device_index(self) -> int | None:
        host_api_index = self.default_host_api_index()
        if host_api_index is not None:
            try:
                for api in self.list_host_apis():
                    if api["index"] == host_api_index:
                        dev = api.get("default_output_device")
                        if dev is not None and dev >= 0:
                            return int(dev)
            except Exception:
                pass

        default_name = ""
        try:
            device_info = sd.query_devices(kind="output")
            if device_info:
                default_name = device_info.get("name", "")
        except Exception:
            pass

        if not default_name:
            try:
                default_dev = sd.default.device
                if isinstance(default_dev, (list, tuple)) and len(default_dev) > 1:
                    dev_idx = default_dev[1]
                    if dev_idx is not None and dev_idx >= 0:
                        default_name = sd.query_devices(dev_idx).get("name", "")
            except Exception:
                pass

        if default_name:
            norm_target = default_name.strip().lower()
            try:
                all_devices = list(sd.query_devices())
                if host_api_index is not None:
                    for idx, dev in enumerate(all_devices):
                        if dev.get("hostapi") == host_api_index and dev.get("max_output_channels", 0) > 0:
                            dname = dev.get("name", "").strip().lower()
                            if norm_target in dname or dname in norm_target:
                                return idx
                for idx, dev in enumerate(all_devices):
                    if dev.get("max_output_channels", 0) > 0:
                        dname = dev.get("name", "").strip().lower()
                        if norm_target in dname or dname in norm_target:
                            return idx
            except Exception:
                pass

        try:
            default_dev = sd.default.device
            if isinstance(default_dev, (list, tuple)) and len(default_dev) > 1:
                dev = default_dev[1]
                if dev is not None and dev >= 0:
                    return int(dev)
        except Exception:
            pass
        return None

    def get_clean_device_list(self, host_api_index: int | None = None) -> tuple[dict[int, str], dict[int, str]]:
        inputs, outputs = {}, {}
        for index, device in enumerate(sd.query_devices()):
            if host_api_index is not None and device["hostapi"] != host_api_index:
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

    def create_input_stream(self, device, config, callback, finished_callback=None):
        dtype = self._config.get("audio", "stream_dtype")
        latency = self._config.get("audio", "stream_latency")
        return sd.InputStream(
            device=device,
            samplerate=config["input_rate"],
            blocksize=config["input_block"],
            dtype=dtype,
            channels=config["in_channels"],
            callback=callback,
            latency=latency,
            finished_callback=finished_callback,
        )

    def create_output_stream(self, device, config, callback, finished_callback=None):
        dtype = self._config.get("audio", "stream_dtype")
        latency = self._config.get("audio", "stream_latency")
        return sd.OutputStream(
            device=device,
            samplerate=config["output_rate"],
            blocksize=config["output_block"],
            dtype=dtype,
            channels=config["out_channels"],
            callback=callback,
            latency=latency,
            finished_callback=finished_callback,
        )

    def create_streams(self, input_device, output_device, config, input_callback, output_callback, input_finished_callback=None, output_finished_callback=None):
        input_stream = self.create_input_stream(input_device, config, input_callback, finished_callback=input_finished_callback)
        try:
            output_stream = self.create_output_stream(output_device, config, output_callback, finished_callback=output_finished_callback)
        except Exception:
            input_stream.close()
            raise
        return input_stream, output_stream

    def get_loopback_devices(self) -> dict[int, str]:
        """Discover candidate WASAPI and loopback audio output devices."""
        loopback_devices = {}
        try:
            devices = list(sd.query_devices())
            hostapis = list(sd.query_hostapis())
            for index, device in enumerate(devices):
                api_idx = device.get("hostapi", 0)
                host_api = hostapis[api_idx]["name"].lower() if api_idx < len(hostapis) else ""
                name = device.get("name", "").lower()
                is_loopback = (
                    device.get("is_loopback", False)
                    or "loopback" in name
                    or "stereo mix" in name
                    or "what u hear" in name
                )
                is_wasapi_output = "wasapi" in host_api and device.get("max_output_channels", 0) > 0
                is_input_loopback = device.get("max_input_channels", 0) > 0 and is_loopback
                if is_loopback or is_wasapi_output or is_input_loopback:
                    loopback_devices[index] = device.get("name", "")
        except Exception:
            pass
        return loopback_devices

    def default_loopback_device_index(self) -> int | None:
        """Find the default speaker loopback device index for AEC reference."""
        cfg_idx = self._config.get("device", "loopback_device_index", default=None)
        if cfg_idx is not None and int(cfg_idx) >= 0:
            return int(cfg_idx)

        try:
            devices = list(sd.query_devices())
            hostapis = list(sd.query_hostapis())

            # 1. Search for dedicated loopback/stereo mix capture devices
            for index, device in enumerate(devices):
                name = device.get("name", "").lower()
                if device.get("max_input_channels", 0) > 0 and (
                    "loopback" in name or "stereo mix" in name or "what u hear" in name
                ):
                    return index

            # 2. Match default WASAPI output device (physical speaker endpoint)
            out_idx = self.default_output_device_index()
            if out_idx is not None and out_idx < len(devices):
                dev = devices[out_idx]
                api_idx = dev.get("hostapi", 0)
                host_api = hostapis[api_idx]["name"].lower() if api_idx < len(hostapis) else ""
                if "wasapi" in host_api:
                    return out_idx

            # 3. Fallback to first WASAPI output device
            for index, device in enumerate(devices):
                api_idx = device.get("hostapi", 0)
                host_api = hostapis[api_idx]["name"].lower() if api_idx < len(hostapis) else ""
                if "wasapi" in host_api and device.get("max_output_channels", 0) > 0:
                    return index
        except Exception:
            pass
        return None

    def create_loopback_stream(self, device_index: int | None, callback, finished_callback=None):
        """Open a non-blocking loopback input stream capturing speaker playback."""
        if device_index is None:
            device_index = self.default_loopback_device_index()
        if device_index is None:
            return None

        try:
            dev_info = sd.query_devices(device_index)
        except Exception:
            return None

        channels = max(1, min(2, dev_info.get("max_output_channels", 0) or dev_info.get("max_input_channels", 0) or 2))
        rate = float(dev_info.get("default_samplerate", 48000.0))
        frame_ms = self._config.get("audio", "frame_ms", default=10)
        blocksize = int(round(rate * frame_ms / 1000))
        dtype = self._config.get("audio", "stream_dtype", default="float32")

        extra_settings = None
        try:
            hostapis = list(sd.query_hostapis())
            api_idx = dev_info.get("hostapi", 0)
            host_api = hostapis[api_idx]["name"].lower() if api_idx < len(hostapis) else ""
            if "wasapi" in host_api and hasattr(sd, "WasapiSettings"):
                extra_settings = sd.WasapiSettings(auto_convert=True)
        except Exception:
            extra_settings = None

        try:
            return sd.InputStream(
                device=device_index,
                samplerate=rate,
                blocksize=blocksize,
                dtype=dtype,
                channels=channels,
                callback=callback,
                extra_settings=extra_settings,
                finished_callback=finished_callback,
            )
        except Exception:
            try:
                return sd.InputStream(
                    device=device_index,
                    samplerate=rate,
                    blocksize=blocksize,
                    dtype=dtype,
                    channels=channels,
                    callback=callback,
                    finished_callback=finished_callback,
                )
            except Exception:
                return None


