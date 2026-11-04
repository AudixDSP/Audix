
"""Audio endpoint discovery and sounddevice stream construction."""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Callable

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements.txt.") from exc

from utils.audio_streams import stop_and_close
from utils.logger import get_logger

_logger = get_logger(__name__)


class PyAudioWASAPILoopbackStream:
    """Wrapper around pyaudiowpatch WASAPI loopback input stream conforming to sounddevice Stream interface."""

    def __init__(self, pa, stream, samplerate: float, channels: int, blocksize: int) -> None:
        self._pa = pa
        self._stream = stream
        self.samplerate = float(samplerate)
        self.channels = int(channels)
        self.blocksize = int(blocksize)
        self._closed = False

    @property
    def active(self) -> bool:
        return not self._closed and self._stream is not None and getattr(self._stream, "is_active", lambda: True)()

    @property
    def closed(self) -> bool:
        return self._closed

    def start(self) -> None:
        if not self._closed and self._stream:
            try:
                self._stream.start_stream()
            except Exception as exc:
                _logger.warning("Error starting WASAPI loopback stream: %s", exc)

    def stop(self) -> None:
        if not self._closed and self._stream:
            try:
                self._stream.stop_stream()
            except Exception as exc:
                _logger.warning("Error stopping WASAPI loopback stream: %s", exc)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._stream:
                stop_and_close(self._stream, name="WASAPI loopback stream")
                self._stream = None
            if self._pa:
                try:
                    self._pa.terminate()
                except Exception as exc:
                    _logger.warning("Error terminating PyAudio WASAPI loopback: %s", exc)
                self._pa = None


class AudioDeviceManager:
    """Application-wide singleton and dependency-injected audio device discovery and streaming manager."""

    _instance: AudioDeviceManager | None = None

    @classmethod
    def get_instance(cls, config=None) -> AudioDeviceManager:
        """Resolve the shared application-wide AudioDeviceManager instance."""
        if cls._instance is None:
            if config is None:
                from utils.config import ConfigManager
                config = ConfigManager.load()
            cls._instance = cls(config)
        elif config is not None:
            cls._instance._config = config
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance (for testing environments)."""
        if cls._instance is not None:
            cls._instance.close()
            cls._instance = None

    def __init__(self, config) -> None:
        self._config = config
        self._logger = get_logger(__name__)
        self._pa_lock = threading.RLock()
        self._active_streams: set[Any] = set()
        self._device_listeners: list[Callable[[], None]] = []
        self._monitor_thread: threading.Thread | None = None
        self._monitor_stop = threading.Event()
        self._monitor_interval_s = 1.0
        self._last_device_snapshot: tuple | None = None
        try:
            self._last_device_snapshot = self._take_device_snapshot()
        except Exception as exc:
            self._logger.debug("Failed initial device snapshot: %s", exc)
            self._last_device_snapshot = ()

        if AudioDeviceManager._instance is None:
            AudioDeviceManager._instance = self

    def register_stream(self, stream: Any) -> None:
        """Track an active audio stream for hotplug re-enumeration safety."""
        with self._pa_lock:
            if stream is not None:
                self._active_streams.add(stream)

    def unregister_stream(self, stream: Any) -> None:
        """Unregister a stream from active tracking."""
        with self._pa_lock:
            self._active_streams.discard(stream)

    @property
    def has_active_streams(self) -> bool:
        """Check if any sounddevice streams are actively streaming."""
        with self._pa_lock:
            active: set[Any] = set()
            for s in self._active_streams:
                if getattr(s, "closed", None) is True:
                    continue
                try:
                    if hasattr(s, "active") and (getattr(s, "active", False) is not False):
                        active.add(s)
                except Exception as exc:
                    self._logger.debug("Failed querying stream active state: %s", exc)
            self._active_streams = active
            return len(self._active_streams) > 0

    def _take_device_snapshot(self) -> tuple:
        """Return a hashable snapshot of available devices."""
        with self._pa_lock:
            try:
                devices = list(sd.query_devices())
                return tuple(
                    (
                        int(d.get("index", idx)),
                        str(d.get("name", "")),
                        int(d.get("max_input_channels", 0)),
                        int(d.get("max_output_channels", 0)),
                        int(d.get("hostapi", 0)),
                    )
                    for idx, d in enumerate(devices)
                )
            except Exception as exc:
                self._logger.warning("Failed to query devices for snapshot: %s", exc)
                return ()

    def refresh_devices(self, force: bool = False) -> bool:
        """Check for device list changes. Re-enumerates PortAudio if no active streams.

        Returns True if a device topology change was detected.
        """
        with self._pa_lock:
            if not self.has_active_streams:
                try:
                    sd._terminate()
                    sd._initialize()
                except Exception as exc:
                    self._logger.warning("Error re-initializing sounddevice: %s", exc)

            new_snapshot = self._take_device_snapshot()
            if force or new_snapshot != self._last_device_snapshot:
                self._last_device_snapshot = new_snapshot
                self._notify_device_listeners()
                return True
            return False

    def subscribe_device_changes(self, callback: Callable[[], None]) -> None:
        """Register a callback to be invoked when audio devices are plugged or unplugged."""
        if callback not in self._device_listeners:
            self._device_listeners.append(callback)

    def unsubscribe_device_changes(self, callback: Callable[[], None]) -> None:
        """Unregister a device change listener callback."""
        if callback in self._device_listeners:
            self._device_listeners.remove(callback)

    def _notify_device_listeners(self) -> None:
        for cb in list(self._device_listeners):
            try:
                cb()
            except Exception as exc:
                self._logger.warning("Error in device change listener: %s", exc)

    def start_monitoring(self, interval_s: float = 1.0) -> None:
        """Start background device hotplug polling."""
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        self._monitor_interval_s = max(0.1, float(interval_s))
        self._monitor_stop.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="audio-device-monitor",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop_monitoring(self, timeout: float = 2.0) -> None:
        """Stop background device hotplug polling."""
        self._monitor_stop.set()
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=timeout)
            self._monitor_thread = None

    def close(self) -> None:
        """Tear down device monitoring and stop tracking active streams."""
        self.stop_monitoring()
        self._device_listeners.clear()
        self._active_streams.clear()

    def _monitor_loop(self) -> None:
        while not self._monitor_stop.is_set():
            if self._monitor_stop.wait(timeout=self._monitor_interval_s):
                break
            self.refresh_devices()

    def list_host_apis(self) -> list[dict]:
        with self._pa_lock:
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

    def _default_device_index(self, kind: str) -> int | None:
        """Unified device resolution for default input and output audio endpoints."""
        if kind not in ("input", "output"):
            raise ValueError(f"Invalid device kind: {kind}")

        ch_key = "max_input_channels" if kind == "input" else "max_output_channels"
        host_api_def_key = "default_input_device" if kind == "input" else "default_output_device"
        default_dev_slot = 0 if kind == "input" else 1

        # 1. Prefer default device for configured host API
        host_api_index = self.default_host_api_index()
        if host_api_index is not None:
            try:
                for api in self.list_host_apis():
                    if api.get("index") == host_api_index:
                        dev = api.get(host_api_def_key)
                        if dev is not None and int(dev) >= 0:
                            return int(dev)
            except Exception as exc:
                self._logger.warning("Failed querying default %s device from host API %s: %s", kind, host_api_index, exc)

        # 2. Query default device info from sounddevice
        default_name = ""
        try:
            device_info = sd.query_devices(kind=kind)
            if device_info and isinstance(device_info, dict):
                default_name = device_info.get("name", "")
        except Exception as exc:
            self._logger.warning("Failed querying sounddevice default %s: %s", kind, exc)

        # 3. Fallback to sd.default.device index to resolve device name
        if not default_name:
            try:
                default_dev = sd.default.device
                if isinstance(default_dev, (list, tuple)) and len(default_dev) > default_dev_slot:
                    dev_idx = default_dev[default_dev_slot]
                    if dev_idx is not None and dev_idx >= 0:
                        info = sd.query_devices(dev_idx)
                        if info and isinstance(info, dict):
                            default_name = info.get("name", "")
            except Exception as exc:
                self._logger.warning("Failed resolving device name from sd.default.device: %s", exc)

        # 4. If default device name found, match against devices with available channels
        if default_name:
            norm_target = default_name.strip().lower()
            try:
                all_devices = list(sd.query_devices())
                # First attempt: match within configured host API
                if host_api_index is not None:
                    for idx, dev in enumerate(all_devices):
                        if dev.get("hostapi") == host_api_index and dev.get(ch_key, 0) > 0:
                            dname = dev.get("name", "").strip().lower()
                            if norm_target in dname or dname in norm_target:
                                return idx
                # Second attempt: match across all host APIs
                for idx, dev in enumerate(all_devices):
                    if dev.get(ch_key, 0) > 0:
                        dname = dev.get("name", "").strip().lower()
                        if norm_target in dname or dname in norm_target:
                            return idx
            except Exception as exc:
                self._logger.warning("Failed matching device name '%s': %s", default_name, exc)

        # 5. Direct index fallback from sd.default.device
        try:
            default_dev = sd.default.device
            if isinstance(default_dev, (list, tuple)) and len(default_dev) > default_dev_slot:
                dev = default_dev[default_dev_slot]
                if dev is not None and dev >= 0:
                    return int(dev)
        except Exception as exc:
            self._logger.warning("Failed falling back to sd.default.device[%d]: %s", default_dev_slot, exc)

        # 6. Fallback to first available device with channels > 0
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if host_api_index is not None and dev.get("hostapi") != host_api_index:
                    continue
                if dev.get(ch_key, 0) > 0:
                    return idx
        except Exception as exc:
            self._logger.warning("Failed scanning available %s devices: %s", kind, exc)

        return None

    def default_input_device_index(self) -> int | None:
        return self._default_device_index("input")

    def default_output_device_index(self) -> int | None:
        return self._default_device_index("output")

    def get_clean_device_list(self, host_api_index: int | None = None) -> tuple[dict[int, str], dict[int, str]]:
        with self._pa_lock:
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
        with self._pa_lock:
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
        with self._pa_lock:
            dtype = self._config.get("audio", "stream_dtype")
            latency = self._config.get("audio", "stream_latency")
            stream = sd.InputStream(
                device=device,
                samplerate=config["input_rate"],
                blocksize=config["input_block"],
                dtype=dtype,
                channels=config["in_channels"],
                callback=callback,
                latency=latency,
                finished_callback=finished_callback,
            )
            self.register_stream(stream)
            return stream

    def create_output_stream(self, device, config, callback, finished_callback=None):
        with self._pa_lock:
            dtype = self._config.get("audio", "stream_dtype")
            latency = self._config.get("audio", "stream_latency")
            stream = sd.OutputStream(
                device=device,
                samplerate=config["output_rate"],
                blocksize=config["output_block"],
                dtype=dtype,
                channels=config["out_channels"],
                callback=callback,
                latency=latency,
                finished_callback=finished_callback,
            )
            self.register_stream(stream)
            return stream

    def create_streams(self, input_device, output_device, config, input_callback, output_callback, input_finished_callback=None, output_finished_callback=None):
        with self._pa_lock:
            input_stream = self.create_input_stream(input_device, config, input_callback, finished_callback=input_finished_callback)
            try:
                output_stream = self.create_output_stream(output_device, config, output_callback, finished_callback=output_finished_callback)
            except Exception:
                stop_and_close(input_stream, name="input stream on output stream creation failure")
                self.unregister_stream(input_stream)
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
        except Exception as exc:
            self._logger.debug("pyaudiowpatch loopback discovery failed: %s", exc)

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
        except Exception as exc:
            self._logger.debug("sounddevice loopback discovery failed: %s", exc)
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
        except Exception as exc:
            self._logger.debug("pyaudiowpatch default loopback matching failed: %s", exc)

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
        except Exception as exc:
            self._logger.debug("sounddevice default loopback discovery failed: %s", exc)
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
            except Exception as exc:
                self._logger.debug("Could not query paWASAPI info: %s", exc)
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
                        except Exception as exc:
                            self._logger.debug("Failed querying device info for %s: %s", device_index, exc)

                if not target_name:
                    out_idx = self.default_output_device_index()
                    if out_idx is not None:
                        try:
                            dev_info = sd.query_devices(out_idx)
                            target_name = dev_info.get("name", "").strip().lower()
                        except Exception as exc:
                            self._logger.debug("Failed querying device info for default out %s: %s", out_idx, exc)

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
                    except Exception as exc:
                        self._logger.debug("Failed getting device info for def_out_idx %s: %s", def_out_idx, exc)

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
                loopback_s = PyAudioWASAPILoopbackStream(p, pa_stream, rate, channels, blocksize)
                self.register_stream(loopback_s)
                return loopback_s
            else:
                p.terminate()
        except ImportError:
            # Boundary: pyaudiowpatch is optional on non-Windows platforms
            pass
        except Exception as exc:
            self._logger.debug("pyaudiowpatch loopback stream creation failed: %s", exc)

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
            except Exception as exc:
                self._logger.debug("Failed querying devices for name match %s: %s", target_str, exc)
            if found_idx is not None:
                device_index = found_idx

        try:
            dev_info = sd.query_devices(device_index)
        except Exception as exc:
            self._logger.debug("Failed querying device %s: %s", device_index, exc)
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
        except Exception as exc:
            self._logger.debug("Failed creating WasapiSettings: %s", exc)
            extra_settings = None

        try:
            stream = sd.InputStream(
                device=device_index,
                samplerate=rate,
                blocksize=blocksize,
                dtype=dtype,
                channels=channels,
                callback=callback,
                extra_settings=extra_settings,
                finished_callback=finished_callback,
            )
            self.register_stream(stream)
            return stream
        except Exception as exc:
            self._logger.debug("Failed opening loopback InputStream with extra_settings: %s", exc)
            try:
                stream = sd.InputStream(
                    device=device_index,
                    samplerate=rate,
                    blocksize=blocksize,
                    dtype=dtype,
                    channels=channels,
                    callback=callback,
                    finished_callback=finished_callback,
                )
                self.register_stream(stream)
                return stream
            except Exception as exc_fallback:
                self._logger.warning("Failed opening loopback InputStream: %s", exc_fallback)
                return None
