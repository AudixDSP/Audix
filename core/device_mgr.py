"""Audio endpoint discovery and sounddevice stream construction."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

try:
    import sounddevice as sd
except ImportError as exc:
    raise RuntimeError("sounddevice module missing. Please install requirements.txt.") from exc

from utils.audio_streams import stop_and_close
from utils.logger import get_logger

_logger = get_logger(__name__)


class PortAudioGate:
    """Lightweight compatibility gate for PortAudio operations."""

    def __init__(self, lock: threading.RLock | None = None) -> None:
        self._lock = lock or threading.RLock()

    @contextlib.contextmanager
    def shared_access(self):
        yield

    @contextlib.contextmanager
    def exclusive_access(self):
        with self._lock:
            yield


@dataclass(frozen=True)
class DeviceCatalog:
    """Immutable snapshot of PortAudio host APIs, audio devices, and default indices."""

    host_apis: tuple[dict[str, Any], ...] = ()
    devices: tuple[dict[str, Any], ...] = ()
    inputs: dict[int, str] = field(default_factory=dict)
    outputs: dict[int, str] = field(default_factory=dict)
    default_input_index: int | None = None
    default_output_index: int | None = None
    default_host_api_index: int | None = None
    name_to_input_index: dict[str, int] = field(default_factory=dict)
    name_to_output_index: dict[str, int] = field(default_factory=dict)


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
        self._lock = threading.RLock()
        self._pa_gate = PortAudioGate(self._lock)
        self._pa_lock = self._lock  # Backwards compatibility
        self._open_streams: set[Any] = set()
        self._streams_lock = threading.Lock()
        self._cached_catalog: DeviceCatalog = DeviceCatalog()

        if AudioDeviceManager._instance is None:
            AudioDeviceManager._instance = self

        # Initial background population of device catalog
        try:
            self.refresh_device_catalog()
        except Exception as exc:
            self._logger.debug("Initial device catalog refresh deferred: %s", exc)

    @property
    def _active_streams(self) -> set[Any]:
        """Backwards compatibility for tests inspecting _active_streams directly."""
        with self._streams_lock:
            return set(self._open_streams)

    @_active_streams.setter
    def _active_streams(self, val: set[Any]) -> None:
        with self._streams_lock:
            self._open_streams = set(val)

    # ── Reader / Writer PortAudio Gates ───────────────────────────────

    def shared_gate(self):
        """Acquire shared PortAudio access for queries, stream creation, and operations."""
        return self._pa_gate.shared_access()

    def exclusive_gate(self):
        """Acquire exclusive PortAudio access for library re-initialization."""
        return self._pa_gate.exclusive_access()

    def query_devices_safe(self, *args, **kwargs) -> Any:
        """Query sounddevice devices under the shared PortAudio gate."""
        with self._pa_gate.shared_access():
            return sd.query_devices(*args, **kwargs)

    def query_hostapis_safe(self, *args, **kwargs) -> Any:
        """Query sounddevice host APIs under the shared PortAudio gate."""
        with self._pa_gate.shared_access():
            return sd.query_hostapis(*args, **kwargs)

    # ── Stream Ownership Invariants ───────────────────────────────────

    def register_stream(self, stream: Any) -> None:
        """Track an open audio stream for re-initialization safety.

        Invariants:
        - Registered upon creation BEFORE start().
        - Remains registered while open (never pruned by active == False).
        """
        if stream is not None:
            with self._streams_lock:
                self._open_streams.add(stream)

    def unregister_stream(self, stream: Any) -> None:
        """Unregister a stream from tracking ONLY after stop and close complete."""
        if stream is not None:
            with self._streams_lock:
                self._open_streams.discard(stream)

    @property
    def has_active_streams(self) -> bool:
        """Check if any sounddevice streams are currently open."""
        with self._streams_lock:
            return len(self._open_streams) > 0

    @property
    def open_streams_count(self) -> int:
        with self._streams_lock:
            return len(self._open_streams)

    # ── Device Catalog & Lock-Free UI Caching ─────────────────────────

    def refresh_device_catalog(self) -> DeviceCatalog:
        """Query sounddevice under the shared gate and atomically publish an immutable DeviceCatalog."""
        with self._pa_gate.shared_access():
            return self._build_catalog_under_gate()

    def _build_catalog_under_gate(self) -> DeviceCatalog:
        """Build DeviceCatalog assumes caller holds shared or exclusive gate."""
        host_apis_list: list[dict[str, Any]] = []
        try:
            for idx, api in enumerate(sd.query_hostapis()):
                host_apis_list.append({
                    "index": idx,
                    "name": api.get("name", f"API {idx}"),
                    "default_input_device": api.get("default_input_device"),
                    "default_output_device": api.get("default_output_device"),
                })
        except Exception as exc:
            self._logger.debug("Failed querying host APIs: %s", exc)

        devices_list: list[dict[str, Any]] = []
        inputs: dict[int, str] = {}
        outputs: dict[int, str] = {}
        name_to_in: dict[str, int] = {}
        name_to_out: dict[str, int] = {}

        try:
            for idx, dev in enumerate(sd.query_devices()):
                d_copy = dict(dev)
                d_copy["index"] = idx
                devices_list.append(d_copy)

                dname = str(dev.get("name", "")).strip()
                norm_name = dname.lower()
                in_ch = int(dev.get("max_input_channels", 0))
                out_ch = int(dev.get("max_output_channels", 0))

                if in_ch > 0:
                    inputs[idx] = dname
                    if norm_name not in name_to_in:
                        name_to_in[norm_name] = idx
                if out_ch > 0:
                    outputs[idx] = dname
                    if norm_name not in name_to_out:
                        name_to_out[norm_name] = idx
        except Exception as exc:
            self._logger.debug("Failed querying devices: %s", exc)

        # Configured host api index
        def_host_api_idx: int | None = None
        host_api_name = self._config.get("device", "host_api_name") if self._config is not None else None
        if host_api_name:
            needle = str(host_api_name).lower()
            exact = next((a["index"] for a in host_apis_list if a["name"].lower() == needle), None)
            if exact is not None:
                def_host_api_idx = exact
            else:
                def_host_api_idx = next((a["index"] for a in host_apis_list if needle in a["name"].lower()), None)

        # Default indices
        def_in_idx: int | None = None
        def_out_idx: int | None = None

        if def_host_api_idx is not None:
            for api in host_apis_list:
                if api.get("index") == def_host_api_idx:
                    dev_in = api.get("default_input_device")
                    if dev_in is not None and int(dev_in) >= 0:
                        def_in_idx = int(dev_in)
                    dev_out = api.get("default_output_device")
                    if dev_out is not None and int(dev_out) >= 0:
                        def_out_idx = int(dev_out)
                    break

        if def_in_idx is None or def_out_idx is None:
            try:
                def_dev = sd.default.device
                if isinstance(def_dev, (list, tuple)) and len(def_dev) >= 2:
                    if def_in_idx is None and def_dev[0] is not None and def_dev[0] >= 0:
                        def_in_idx = int(def_dev[0])
                    if def_out_idx is None and def_dev[1] is not None and def_dev[1] >= 0:
                        def_out_idx = int(def_dev[1])
            except Exception:
                pass

        if def_in_idx is None and inputs:
            def_in_idx = next(iter(inputs.keys()))
        if def_out_idx is None and outputs:
            def_out_idx = next(iter(outputs.keys()))

        new_catalog = DeviceCatalog(
            host_apis=tuple(host_apis_list),
            devices=tuple(devices_list),
            inputs=inputs,
            outputs=outputs,
            default_input_index=def_in_idx,
            default_output_index=def_out_idx,
            default_host_api_index=def_host_api_idx,
            name_to_input_index=name_to_in,
            name_to_output_index=name_to_out,
        )
        self._cached_catalog = new_catalog
        return new_catalog

    def get_cached_catalog(self) -> DeviceCatalog:
        """Lock-free accessor for UI thread and real-time callers."""
        return self._cached_catalog

    def list_host_apis(self) -> list[dict]:
        """Return host APIs from the cached catalog without blocking on audio locks."""
        if self._cached_catalog.host_apis:
            return [dict(a) for a in self._cached_catalog.host_apis]
        # Fallback if catalog not yet populated
        with self._pa_gate.shared_access():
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
        """Return the configured default host API index from cached catalog."""
        return self._cached_catalog.default_host_api_index

    def default_input_device_index(self) -> int | None:
        """Return default input device index from cached catalog without blocking."""
        return self._cached_catalog.default_input_index

    def default_output_device_index(self) -> int | None:
        """Return default output device index from cached catalog without blocking."""
        return self._cached_catalog.default_output_index

    def get_clean_device_list(self, host_api_index: int | None = None) -> tuple[dict[int, str], dict[int, str]]:
        """Return inputs and outputs dictionaries from cached catalog lock-free."""
        cat = self._cached_catalog
        if not cat.devices:
            # Fallback if unpopulated
            with self._pa_gate.shared_access():
                inputs, outputs = {}, {}
                for index, device in enumerate(sd.query_devices()):
                    if host_api_index is not None and device.get("hostapi") != host_api_index:
                        continue
                    if device.get("max_input_channels", 0) > 0:
                        inputs[index] = device.get("name", "")
                    if device.get("max_output_channels", 0) > 0:
                        outputs[index] = device.get("name", "")
                return inputs, outputs

        if host_api_index is None:
            return dict(cat.inputs), dict(cat.outputs)

        filtered_in: dict[int, str] = {}
        filtered_out: dict[int, str] = {}
        for dev in cat.devices:
            if dev.get("hostapi") == host_api_index:
                idx = dev["index"]
                if idx in cat.inputs:
                    filtered_in[idx] = cat.inputs[idx]
                if idx in cat.outputs:
                    filtered_out[idx] = cat.outputs[idx]
        return filtered_in, filtered_out

    # ── Safe PortAudio Re-initialization ──────────────────────────────

    def reinitialize_portaudio_if_idle(self) -> bool:
        """Safely re-enumerate PortAudio hardware endpoints if zero streams are open."""
        if self.has_active_streams:
            return False

        with self._lock:
            if self.has_active_streams:
                return False
            try:
                sd._terminate()
                sd._initialize()
                self._build_catalog_under_gate()
                return True
            except Exception as exc:
                self._logger.warning("Error re-initializing PortAudio: %s", exc)
                return False

    def resolve_portaudio_index(
        self,
        device_name_or_id: str | int,
        kind: str = "input",
        allow_reinit: bool = False,
    ) -> int | None:
        """Resolve a friendly device name or index to the current PortAudio index.

        Checks the cached catalog first (lock-free).
        Re-initialization is strictly gated: only allowed if allow_reinit=True (engine-lifecycle at Start time).
        Never falls back to arbitrary devices.
        """
        if kind not in ("input", "output"):
            raise ValueError(f"Invalid device kind: {kind}")

        ch_key = "max_input_channels" if kind == "input" else "max_output_channels"
        cat = self._cached_catalog

        # 1. Direct index check
        if isinstance(device_name_or_id, int):
            idx = int(device_name_or_id)
            if idx >= 0:
                if cat.devices and idx < len(cat.devices):
                    dev = cat.devices[idx]
                    if int(dev.get(ch_key, 0)) > 0:
                        return idx
                else:
                    try:
                        with self._pa_gate.shared_access():
                            info = sd.query_devices(idx)
                            if info and int(info.get(ch_key, 0)) > 0:
                                return idx
                    except Exception:
                        pass
            return None

        # 2. String name matching
        target = str(device_name_or_id).strip().lower()
        if not target:
            return None

        def _find_in_catalog(catalog: DeviceCatalog) -> int | None:
            host_api_idx = catalog.default_host_api_index
            all_devs = catalog.devices

            # Pass 1: match within configured host API
            if host_api_idx is not None:
                for dev in all_devs:
                    if dev.get("hostapi") == host_api_idx and dev.get(ch_key, 0) > 0:
                        dname = str(dev.get("name", "")).strip().lower()
                        if target in dname or dname in target:
                            return dev["index"]

            # Pass 2: match across all host APIs
            for dev in all_devs:
                if dev.get(ch_key, 0) > 0:
                    dname = str(dev.get("name", "")).strip().lower()
                    if target in dname or dname in target:
                        return dev["index"]
            return None

        found = _find_in_catalog(cat)
        if found is not None:
            return found

        # If catalog is unpopulated or missed, try under shared gate
        def _find_live() -> int | None:
            try:
                with self._pa_gate.shared_access():
                    all_devs = list(sd.query_devices())
                    host_api_idx = self.default_host_api_index()
                    if host_api_idx is not None:
                        for idx, dev in enumerate(all_devs):
                            if dev.get("hostapi") == host_api_idx and dev.get(ch_key, 0) > 0:
                                dname = str(dev.get("name", "")).strip().lower()
                                if target in dname or dname in target:
                                    return idx
                    for idx, dev in enumerate(all_devs):
                        if dev.get(ch_key, 0) > 0:
                            dname = str(dev.get("name", "")).strip().lower()
                            if target in dname or dname in target:
                                return idx
            except Exception as exc:
                self._logger.debug("Failed querying live devices: %s", exc)
            return None

        live_found = _find_live()
        if live_found is not None:
            return live_found

        # 3. Gated re-initialization (only if explicitly allowed on lifecycle thread)
        if allow_reinit and not self.has_active_streams:
            if self.reinitialize_portaudio_if_idle():
                return _find_in_catalog(self._cached_catalog) or _find_live()

        return None

    def close(self) -> None:
        """Tear down active stream tracking."""
        with self._streams_lock:
            self._open_streams.clear()

    # ── Stream Configuration & Factory ────────────────────────────────

    def get_stream_config(self, input_device: int, output_device: int, frame_ms: int) -> dict:
        with self._pa_gate.shared_access():
            try:
                input_info = sd.query_devices(input_device)
                output_info = sd.query_devices(output_device)
            except Exception as exc:
                raise ValueError(
                    f"Failed to query selected audio devices ({input_device}, {output_device}): {exc}"
                ) from exc
            input_channels = int(input_info["max_input_channels"])
            output_channels = int(output_info["max_output_channels"])
            if not input_channels or not output_channels:
                raise ValueError("Selected devices must have at least one channel.")
            input_rate = float(input_info["default_samplerate"])
            output_rate = float(output_info["default_samplerate"])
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
        with self._pa_gate.shared_access():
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
        with self._pa_gate.shared_access():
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

    def create_streams(
        self,
        input_device,
        output_device,
        config,
        input_callback,
        output_callback,
        input_finished_callback=None,
        output_finished_callback=None,
    ):
        with self._pa_gate.shared_access():
            input_stream = self.create_input_stream(
                input_device, config, input_callback, finished_callback=input_finished_callback
            )
            try:
                output_stream = self.create_output_stream(
                    output_device, config, output_callback, finished_callback=output_finished_callback
                )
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

        with self._pa_gate.shared_access():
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

        # 2. Fallback to sounddevice discovery under shared gate
        with self._pa_gate.shared_access():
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
        with self._pa_gate.shared_access():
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
