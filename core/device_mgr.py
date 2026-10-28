
"""Audio endpoint discovery and sounddevice stream construction."""
from __future__ import annotations

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements.txt.") from exc


class PyAudioWASAPILoopbackStream:
    """Wrapper around pyaudiowpatch WASAPI loopback input stream conforming to sounddevice Stream interface."""

    def __init__(self, pa, stream, samplerate: float, channels: int, blocksize: int) -> None:
        self._pa = pa
        self._stream = stream
        self.samplerate = float(samplerate)
        self.channels = int(channels)
        self.blocksize = int(blocksize)
        self._closed = False

    def start(self) -> None:
        if not self._closed and self._stream:
            try:
                self._stream.start_stream()
            except Exception:
                pass

    def stop(self) -> None:
        if not self._closed and self._stream:
            try:
                self._stream.stop_stream()
            except Exception:
                pass

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._stream:
                try:
                    self._stream.stop_stream()
                except Exception:
                    pass
                try:
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            if self._pa:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None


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
            input_device=input_device,
            output_device=output_device,
            in_channels=input_channels,
            out_channels=output_channels,
            input_rate=input_rate,
            output_rate=output_rate,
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
            import pyaudiowpatch as pyaudio
            p = pyaudio.PyAudio()
            try:
                for dev in p.get_loopback_device_info_generator():
                    loopback_devices[int(dev["index"])] = str(dev["name"])
            finally:
                p.terminate()
            if loopback_devices:
                return loopback_devices
        except Exception:
            pass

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
        cfg_idx = self._config.get("device", "loopback_device_index")
        if cfg_idx is not None and int(cfg_idx) >= 0:
            return int(cfg_idx)

        # 1. Match default WASAPI output via pyaudiowpatch
        try:
            import pyaudiowpatch as pyaudio
            p = pyaudio.PyAudio()
            try:
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
                def_out_idx = wasapi_info.get("defaultOutputDevice")
                if def_out_idx is not None:
                    def_out = p.get_device_info_by_index(def_out_idx)
                    def_name = def_out.get("name", "").strip().lower()
                    for lb in p.get_loopback_device_info_generator():
                        if def_name in lb.get("name", "").strip().lower():
                            return int(lb["index"])
                for lb in p.get_loopback_device_info_generator():
                    return int(lb["index"])
            finally:
                p.terminate()
        except Exception:
            pass

        # 2. Fallback to sounddevice discovery
        try:
            devices = list(sd.query_devices())
            hostapis = list(sd.query_hostapis())

            for index, device in enumerate(devices):
                name = device.get("name", "").lower()
                if device.get("max_input_channels", 0) > 0 and (
                    "loopback" in name or "stereo mix" in name or "what u hear" in name
                ):
                    return index

            out_idx = self.default_output_device_index()
            if out_idx is not None and out_idx < len(devices):
                dev = devices[out_idx]
                api_idx = dev.get("hostapi", 0)
                host_api = hostapis[api_idx]["name"].lower() if api_idx < len(hostapis) else ""
                if "wasapi" in host_api:
                    return out_idx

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
        # 1. Try pyaudiowpatch for native Windows WASAPI loopback capture
        try:
            import pyaudiowpatch as pyaudio
            import numpy as np

            p = pyaudio.PyAudio()
            try:
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            except Exception:
                wasapi_info = None

            loopback_devices = [dev for dev in p.get_loopback_device_info_generator()]
            target_lb = None

            if device_index is not None:
                for lb in loopback_devices:
                    if lb["index"] == device_index:
                        target_lb = lb
                        break

            if target_lb is None:
                target_name = None
                if device_index is not None:
                    if isinstance(device_index, str):
                        target_name = device_index.strip().lower()
                    else:
                        try:
                            dev_info = sd.query_devices(device_index)
                            target_name = dev_info.get("name", "").strip().lower()
                        except Exception:
                            pass

                if not target_name:
                    out_idx = self.default_output_device_index()
                    if out_idx is not None:
                        try:
                            dev_info = sd.query_devices(out_idx)
                            target_name = dev_info.get("name", "").strip().lower()
                        except Exception:
                            pass

                if target_name:
                    for lb in loopback_devices:
                        lb_name = lb.get("name", "").strip().lower()
                        if target_name in lb_name or lb_name.startswith(target_name) or lb_name in target_name:
                            target_lb = lb
                            break

            if target_lb is None and wasapi_info is not None:
                def_out_idx = wasapi_info.get("defaultOutputDevice")
                if def_out_idx is not None:
                    try:
                        def_out = p.get_device_info_by_index(def_out_idx)
                        def_name = def_out.get("name", "").strip().lower()
                        for lb in loopback_devices:
                            if def_name in lb.get("name", "").strip().lower():
                                target_lb = lb
                                break
                    except Exception:
                        pass

            if target_lb is None and loopback_devices:
                target_lb = loopback_devices[0]

            if target_lb is not None:
                rate = int(target_lb["defaultSampleRate"])
                channels = max(1, min(2, target_lb["maxInputChannels"]))
                blocksize = int(round(rate * 0.01))

                def _pa_callback(in_data, frame_count, time_info, status):
                    if in_data:
                        arr = np.frombuffer(in_data, dtype=np.float32)
                        if arr.size == frame_count * channels:
                            callback(arr.reshape(frame_count, channels), frame_count, time_info, status)
                    return (None, pyaudio.paContinue)

                pa_stream = p.open(
                    format=pyaudio.paFloat32,
                    channels=channels,
                    rate=rate,
                    input=True,
                    input_device_index=target_lb["index"],
                    frames_per_buffer=blocksize,
                    stream_callback=_pa_callback,
                )
                return PyAudioWASAPILoopbackStream(p, pa_stream, rate, channels, blocksize)
            else:
                p.terminate()
        except ImportError:
            pass
        except Exception:
            pass

        # 2. Fallback to sounddevice InputStream (only valid for actual input devices)
        if device_index is None:
            device_index = self.default_loopback_device_index()
        if device_index is None:
            return None

        if isinstance(device_index, str):
            target_str = device_index.strip().lower()
            found_idx = None
            try:
                for idx, dev in enumerate(sd.query_devices()):
                    if target_str in dev.get("name", "").lower():
                        found_idx = idx
                        break
            except Exception:
                pass
            if found_idx is not None:
                device_index = found_idx

        try:
            dev_info = sd.query_devices(device_index)
        except Exception:
            return None

        if dev_info.get("max_input_channels", 0) <= 0:
            return None

        channels = max(1, min(2, dev_info.get("max_input_channels", 0) or 2))
        rate = float(dev_info.get("default_samplerate", 48000.0))
        frame_ms = self._config.get("audio", "frame_ms")
        blocksize = int(round(rate * frame_ms / 1000))
        dtype = self._config.get("audio", "stream_dtype")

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
