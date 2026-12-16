# Audix - Low-Latency Real-Time Audio DSP Middleware & Studio Suite

Audix is a high-performance, real-time audio processing engine and studio control panel built with Python and PyQt6. Designed for low-latency voice enhancement and audio stream manipulation, Audix bridges physical/virtual audio input interfaces with multi-destination processing, VST3 plugin hosting, IR convolution, and background media playback.

---

## Key Features

- **Multi-Bus Audio Routing:** Independent audio routes per bus—each bus owns its input device, full DSP chain, level controls, and output destination.
- **Fixed Canonical Processing:** Operates strictly on 48.0 kHz, 32-bit floating-point, 10 ms audio frames (480 samples per frame).
- **Studio DSP Pipeline & First-Class VST3/IR Nodes:** Extensible filter chain per bus including High-Pass Filter, WebRTC AEC (Acoustic Echo Cancellation with WASAPI loopback reference), Transient Removal, Smart Noise Gate, RNNoise AI Noise Suppression, DeepFilterNet, De-Esser, RMS Compressor, Auto Gain Control (AGC), Soft Limiter, and fully independent, first-class Impulse Response (IR) Convolution and VST3 Plugin Instances.
- **Modern PyQt6 Graphical Interface:** Clean Dark and Light themes generated from tokenized QSS, collapsible navigation sidebar, accessible parameter cards, and high-DPI scaling support.
- **Precision Parameter Sliders:** Precision controls with click-to-edit or Enter-key numeric entry, linear volume scaling, and keyboard arrow micro-navigation (unwanted double-click reset removed).
- **Clocked Auxiliary Inputs & Multi-Source Mixer:** Unified Auxiliary Inputs panel combining independent file-based **Media Player** (playlist, seeking, repeat/shuffle) and live **App Audio** (multi-application WASAPI process loopback capture via `proc-tap`, root PID process-tree capture for Chromium/Electron apps, per-app volume and toggles, Copy-On-Write channel registry, and lock-free summation). Dedicated real-time mixer thread (`bg-audio-mixer`), per-channel and per-source linear volume ramping, monotonic multi-clock broadcast ring (`BroadcastRing`), per-bus lock-free queues, and independent Auto-Ducking envelope followers sidechained per bus.
- **Native OS Global Hotkeys:** Zero-latency system-level shortcut triggers (Windows `RegisterHotKey` API) for microphone master mute and volume controls without third-party keyboard hooks.
- **Centralized System Watch Service & Deterministic Reconnection:** Dedicated background monitoring service (`core/system_watch/`) combines authoritative Core Audio hardware endpoint observation (`IMMNotificationClient`), live WASAPI audio session detection (`IAudioSessionManager2`), and polling safety nets. Dispatches immutable snapshot diffs (`ChangeSet`) to consumers without disrupting active audio streams. Input device monitor actively reconnects to configured hardware upon return without fallback hopping or backup device claims.
- **AEC Reference Device Loopback Wiring:** WebRTC AEC captures render endpoint audio directly via WASAPI loopback streams for real-time acoustic echo cancellation.
- **Single Sidetone Monitoring Bus:** Lazy sidetone output stream tapped from a designated source bus (`sidetone.source_bus`), running on an isolated background worker thread.
- **Delta Configuration & Presets:** Save and switch custom DSP presets per bus seamlessly while storing only user overrides (Delta Overrides) in `config.json`.
- **Zero-Allocation Callbacks:** Audio callbacks operate lock-free without heap allocations to prevent buffer underruns and crackling.
- **Strict Platform Policy:** Optimized implementation for Windows 10/11 64-bit (MMCSS Pro Audio scheduling, 1 ms multimedia timer period, power throttling opt-out) encapsulated cleanly behind modular abstractions ready for future cross-platform expansion.
- **Testing Invariant:** Automated tests strictly verify backend, DSP, audio routing, mathematical filters, thread concurrency, data integrity, UI controllers, signal bridges, theme tokens, and parameter transformations; volatile UI widget layouts and cosmetic pixel testing are excluded by policy.

---

## Architecture Overview

```
Audix System Topology
├── main.py                # Sole Composition Root & Application Bootstrap
├── core/                  # Audio Hardware Callbacks & Transport Engine
│   ├── app_context.py     # Central AppContext Dataclass & Dependency Injection
│   ├── audio_source.py    # Runtime-Checkable AudioSource Protocol
│   ├── app_audio.py       # Multi-App WASAPI Process Loopback Capture & Session Enumeration
│   ├── file_audio.py      # Background Media File Playback & Playlist Source
│   ├── engine.py          # One AudioEngine per Bus, Processing Loop & Routing
│   ├── engine_lifecycle.py# Async Lifecycle Serializer & State Machine
│   ├── buffer.py          # Bounded Lock-Free SPSC Frame Queues
│   ├── device_mgr.py      # Audio Hardware Driver Interface & PortAudio Index Resolution
│   ├── device_monitor.py  # Runtime Device Reconnection & Hotplug Detection
│   ├── background_audio.py# Real-Time Mixer Thread, Per-Bus Queues & Duckers
│   ├── system_watch/      # Centralized System Monitoring, Diffing & OS Event Hints
│   │   ├── service.py     # SystemWatchService Demand-Driven Scheduler & Coalescing
│   │   ├── types.py       # Frozen Records (AudioDeviceItem, AudioSessionItem, ChangeSet)
│   │   ├── diff.py        # Generic Snapshot Diffing Engine
│   │   ├── watchers/      # Authoritative Audio Devices & Running Audio Sessions Watchers
│   │   └── platform/      # Dedicated MTA Thread OS Wake Hints (IMMNotificationClient, IAudioSessionManager2)
│   ├── broadcast_ring.py  # Zero-Allocation Monotonic Multi-Clock Ring Buffer
│   ├── media_monitor.py   # Local Media Monitor Stream
│   ├── rt_sched.py        # Windows MMCSS, Timer Period, & Power Throttling API
│   └── sidetone.py        # Dedicated Single-Source Sidetone Output Stream
├── dsp/                   # Signal Processing Pipeline
│   ├── base_filter.py     # Base Contracts & Unified Lifecycle for DSP Nodes
│   ├── pipeline.py        # Sequential Filter Execution & Dynamic Chain Order
│   ├── native_lib.py      # Modular C/C++ Shared Library Discovery & Loader
│   ├── audix_dsp_bindings.py # Ctypes ABI Bindings for Native C99 DSP Kernels
│   ├── native_kernel_filter.py # Native C99 Real-Time Signal Filter Foundation
│   ├── spare_runtime.py   # Multi-Generation Runtime Swapper & Graveyard
│   └── filters/           # Audio Nodes (RNNoise, DeepFilterNet, VST3, IRC, AEC, etc.)
├── ui/                    # Presentation Layer (PyQt6)
│   ├── main_window.py     # Central Application Window & Header Controls
│   ├── config_bridge.py   # Qt Signals & Scoped Config Event Bridge
│   ├── system_watch_bridge.py # Queued Qt Signal Adapter for Background System Watch Events
│   ├── protocols.py       # Explicit Protocols for Theming & Keyboard Navigation
│   ├── accessibility.py   # Screen-Reader Announcements & Focus Management
│   ├── hotkey_manager.py  # Native Windows RegisterHotKey Event Filter
│   ├── tray_manager.py    # System Tray Integration
│   ├── theme.py           # Canonical Tokenized Dark & Light Theme QSS Engine
│   ├── vst3_bridge.py     # Main-Thread Marshaled VST3 Parameter/UI Bridge
│   └── widgets/           # Filter Cards, Device Panel, Auxiliary Inputs, Bus Switcher
└── utils/                 # Subsystem Infrastructure
    ├── config.py          # Multi-Bus Delta Config Manager & Persistence Worker
    ├── preset_mgr.py      # Per-Bus Preset Management System
    ├── paths.py           # Unified Application Directory & Asset Resolution
    ├── frame_accumulator.py # Ring-Buffer Accumulator for Canonical Framing
    ├── audio_loader.py    # Chunked Streaming & Ring Buffer Audio Loader
    ├── audio_streams.py   # Defensive Stream Stop & Close Primitives
    ├── resampler.py       # Sample Rate Converter
    └── logger.py          # Non-Blocking Logger
```

For detailed architectural invariants, concurrency models, and extension contracts, see [ARCHITECTURE.md](./docs/architecture/ARCHITECTURE.md).

---

## Multi-Bus Architecture & Configuration Schema

Audix supports multiple independent audio buses running concurrently.

### Per-Bus Schema (`buses.<bus_id>.*`)
Every bus-specific parameter is scoped strictly under `buses.<bus_id>.*`:
- `buses.<bus_id>.name`: Human-readable bus name (e.g., "Primary Bus", "Discord Aux").
- `buses.<bus_id>.active_preset`: Name of the active DSP profile assigned to this bus.
- `buses.<bus_id>.device`: Hardware endpoints `{saved_input_name, saved_output_name}`.
- `buses.<bus_id>.dsp`: Pipeline configuration `{chain, <filter_sections>, vad_gate_enabled, vad_threshold}`.
  - **Canonical Filter Enablers & Multi-Instance Filters:** Every filter conforms strictly to `dsp.<filter_name>.enabled` for static filters (e.g. `dsp.highpass.enabled`, `dsp.rnnoise.enabled`, `dsp.deepfilter.enabled`, `dsp.webrtc_aec.enabled`). Multi-instance nodes (VST3 and IR Convolution) are first-class filters identified by `<type>:<uuid>` instances in `dsp.chain` and configured uniformly under `dsp.instances.<instance_id>` (`{type, enabled, ...}`).
  - **First-Class Independent IR & VST3 Nodes:** Each loaded IR profile and VST3 plugin is an independent `BaseFilter` node with standard 1-frame crossfaded bypass, lifecycle states, and position in `dsp.chain`.
  - **AEC Loopback Reference Wiring:** `dsp.webrtc_aec.reference_device` binds to a physical render endpoint, capturing far-end echo reference directly through WASAPI loopback streams.
- `buses.<bus_id>.engine`: Transport parameters `{raw_input_gain, input_gain, output_gain, force_mono}`.

### Dynamic Audio Device Hotplug & Deterministic Reconnection
Audix implements a strict, deterministic device binding policy:
- **No Backup Device Fallback Hopping:** If an active microphone or output device disconnects, Audix will **not** silently hop to an arbitrary fallback or backup device.
- **Explicit Lifecycle State Machine:** The monitor daemon (`core/device_monitor.py`) transitions the stream from `Connected` to `Lost` and actively retries reconnection to the user-configured hardware endpoint (`Reconnecting`).
- **Dynamic Hotplug & Session Events:** Hardware endpoint arrivals, removals, default device switches, and application audio session creation automatically trigger system watch notifications (`devices_changed`, `sessions_changed`), instantly updating device dropdowns and application audio capture channels across the UI and background workers without application restarts.

### AEC Reference Loopback Wiring
The WebRTC Acoustic Echo Cancellation (AEC) module captures the far-end playback reference directly from Windows WASAPI loopback capture streams (`AudioDeviceManager.create_loopback_stream`). The loopback audio stream is buffered into a dedicated lock-free SPSC queue, aligned via fractional clock-drift compensation, and fed into WebRTC APM, eliminating speaker bleed into the microphone without requiring external virtual audio cables.

### Global Configuration Parameters
Global settings remain strictly system-wide:
- `engine.mic_muted`: Global master mute affecting microphone capture across all buses simultaneously.
- `engine.*_min/*_max/*_step`: Universal slider limits.
- `background_audio.*`: Auxiliary inputs mixer (`media_player` and `app_audio` master enables and volumes, `app_audio.apps.<app_id>` per-application capture configurations `{process_name, enabled, volume}`, master mix volume, monitor stream, ducking envelope parameters, and target bus selection).
- `sidetone.source_bus`: Bus ID tapped to feed the sidetone monitoring stream (default: `"bus_1"`).
- `device.host_api_name`, `device.loopback_device_index`: Global driver interfaces.
- `active_bus`: UI presentation focus selection only (never alters audio processing or copies audio).

### Scoped Notification Protocol
- **Path `""` (Full Snapshot):** Emitted strictly and exclusively by `ConfigManager.factory_reset()`.
- **Narrowest Path Publication:** Runtime mutations emit the narrowest key path (e.g., `buses.bus_2.dsp.chain`).
- **Structural Lifecycle Events:** Topology changes emit `bus.added`, `bus.deleted`, and `active_bus`.

### One AudioEngine Per Bus
Each bus runs an independent `AudioEngine` instance with its own Tier-2 processing thread (`audio-core-<bus_id>`). Engines react only to their own namespace (`buses.<bus_id>.*`) and relevant global keys. Deleting a bus stops only that bus's engine, leaving all other active buses running without interruption.

---

## Configuration & Factory Reset

Audix maintains configuration through `utils/config.py` (`ConfigManager`).

### Writable Configuration Locations
- **Windows:** `%APPDATA%/Audix/config.json`
- **macOS:** `~/Library/Application Support/Audix/config.json`
- **Linux:** `$XDG_CONFIG_HOME/Audix/config.json` (or `~/.config/Audix/config.json`)

### Thread-Safe Factory Reset
The `ConfigManager.factory_reset()` API performs a complete system reset:
1. **In-Memory Restore:** Instantly restores all settings in memory back to `config-default.json` defaults under a mutex lock.
2. **Synchronous Observer Notification:** Emits the empty path `""` to notify all registered subscribers (such as `AudioEngine` instances and `DSPPipeline` filters) across all buses so live audio parameters update immediately without latency. (Only `factory_reset()` emits `""`).
3. **Asynchronous File Unlink:** Places a `("reset", None)` command onto the persistence queue. The dedicated `config-persist` background thread removes `config.json` and any transient `config.tmp` files without blocking audio callbacks or UI event loops.

## Performance & Scheduling

Audix provides low-level configuration for real-time Windows scheduling, worker concurrency, and adaptive jitter buffering under the `performance.*` and `audio.*` configuration namespaces:

### `performance.*` Configuration Keys

| Key | Default | Allowed Range | Effect |
| --- | --- | --- | --- |
| `performance.prepare_workers` | `2` | `1` – `4` | Number of worker threads in `PrepareExecutor` for parallel background filter asset and native library loading. |
| `performance.timer_resolution_ms` | `1` | `0` – `15` | Requests Windows multimedia timer period (`timeBeginPeriod`) in milliseconds (1 ms enables sub-ms sleep precision; 0 disables). |
| `performance.disable_power_throttling` | `true` | `boolean` | Disables Windows EcoQoS / power throttling on process and real-time threads to prevent frequency scaling during background execution. |
| `performance.process_priority` | `"above_normal"` | `"normal"`, `"above_normal"`, `"high"` | Sets Windows process priority class via `SetPriorityClass` (`REALTIME` is strictly forbidden). |
| `performance.mmcss_enabled` | `true` | `boolean` | Enables Multimedia Class Scheduler Service (MMCSS) thread characteristic registration on Tier-2 audio threads. |
| `performance.mmcss_task` | `"Pro Audio"` | non-empty `string` | MMCSS task category name passed to `AvSetMmThreadCharacteristicsW`. |
| `performance.mmcss_priority` | `"high"` | `"normal"`, `"high"`, `"critical"` | MMCSS thread priority level passed to `AvSetMmThreadPriority`. |
| `performance.gil_switch_interval_ms` | `1.0` | `0.1` – `10.0` | CPython thread switch interval in milliseconds via `sys.setswitchinterval`, reducing GIL handover latency. |
| `performance.persist_debounce_ms` | `400` | `0` – `5000` | Trailing debounce delay in milliseconds for coalescing configuration persistence writes to disk. |
| `performance.persist_max_delay_ms` | `2000` | `persist_debounce_ms` – `30000` | Maximum deadline in milliseconds before pending configuration writes are forced to disk under continuous updates. |

### `audio.*` Adaptive Buffering & Resilience Keys

| Key | Default | Allowed Range | Effect |
| --- | --- | --- | --- |
| `audio.adaptive_buffering` | `true` | `boolean` | Enables adaptive output jitter buffering that dynamically adjusts prefill targets upon underrun. |
| `audio.input_backlog_max_frames` | `8` | `2` – `32` | Maximum input boundary queue backlog in frames (~10 ms each) before shedding stale frames down to half capacity. |
| `audio.output_prefill_min_frames` | `2` | `>= 1` | Minimum prefill threshold in frames before the output callback starts emitting audio (nominal low latency target). |
| `audio.output_prefill_max_frames` | `8` | `output_prefill_min_frames` – `32` | Maximum ceiling in frames for the adaptive output prefill target during repeated underruns. |
| `audio.output_trim_headroom_frames` | `4` | `1` – `16` | Allowable queue headroom beyond target prefill before the output callback trims stale frames to prevent latency drift. |
| `audio.adapt_down_after_s` | `30` | `5` – `600` | Duration in seconds of consecutive clean callbacks required before stepping output prefill down by 1 frame. |


---

## Getting Started

### Prerequisites
- Python 3.11+ (3.13 targeted; `time.sleep` uses high-resolution timers on Windows from 3.11)
- Virtual environment with required dependencies installed (`requirements/base.txt` or `requirements/dev.txt` for development).

```powershell
# Core runtime dependencies
pip install -r requirements/base.txt

# Or for development and testing
pip install -r requirements/dev.txt

# Download prebuilt native DSP libraries and AI models
python scripts/fetch_deps.py
```

### Running the Application
```powershell
.\.venv\Scripts\python main.py
```

