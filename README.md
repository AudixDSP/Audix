# Audix - Low-Latency Real-Time Audio DSP Middleware & Studio Suite

Audix is a high-performance, real-time audio processing engine and studio control panel built with Python and PyQt6. Designed for low-latency voice enhancement and audio stream manipulation, Audix bridges physical/virtual audio input interfaces with multi-destination processing, VST3 plugin hosting, IR convolution, and background media playback.

---

## Key Features

- **Multi-Bus Audio Routing:** Independent audio routes per bus—each bus owns its input device, full DSP chain, level controls, and output destination.
- **Fixed Canonical Processing:** Operates strictly on 48.0 kHz, 32-bit floating-point, 10 ms audio frames (480 samples per frame).
- **Studio DSP Pipeline & Per-Bus VST3 Rack:** Extensible filter chain per bus including High-Pass Filter, Transient Removal, Smart Noise Gate, RNNoise AI Noise Suppression, DeepFilterNet, De-Esser, RMS Compressor, Auto Gain Control (AGC), Soft Limiter, Impulse Response (IR) Convolution, and isolated VST3 Plugin Hosting.
- **Modern PyQt6 Graphical Interface:** Clean Dark and Light themes, collapsible navigation sidebar, accessible parameter cards, and high-DPI scaling support.
- **Interactive Dual-Mode Parameter Sliders:** Precision sliders with double-click or Enter-key numeric entry, linear volume scaling, and accessible keyboard navigation.
- **Clocked Background Media Mixer:** Integrated media player with Playlist management, dedicated real-time mixer thread (`bg-audio-mixer`), per-bus lock-free queues, and independent Auto-Ducking envelope followers sidechained per bus.
- **Native OS Global Hotkeys:** Zero-latency system-level shortcut triggers (RegisterHotKey API) for microphone master mute and volume controls without third-party keyboard hooks.
- **Runtime Input Device Reconnection:** Dedicated monitor daemon detects disconnects and stream errors, automatically restoring the audio stream and recovering engine state upon device reconnection.
- **Single Sidetone Monitoring Bus:** Lazy sidetone output stream tapped from a designated source bus (`sidetone.source_bus`), running on an isolated background worker thread.
- **Delta Configuration & Presets:** Save and switch custom DSP presets per bus seamlessly while storing only user overrides (Delta Overrides) in `config.json`.
- **Zero-Allocation Callbacks:** Audio callbacks operate lock-free without heap allocations to prevent buffer underruns and crackling.

---

## Architecture Overview

```
Audix System Topology
├── main.py                # Application Bootstrap & Lifecycle Assembly
├── core/                  # Audio Hardware Callbacks & Transport Engine
│   ├── engine.py          # One AudioEngine per Bus, Processing Loop & Routing
│   ├── buffer.py          # Bounded Lock-Free SPSC Frame Queues
│   ├── device_mgr.py      # sounddevice Driver Interface
│   ├── device_monitor.py  # Runtime Input Device Reconnection Monitor
│   ├── background_audio.py# Real-Time Mixer Thread, Per-Bus Queues & Duckers
│   ├── media_monitor.py   # Local Media Monitor Stream
│   └── sidetone.py        # Dedicated Single-Source Sidetone Output Stream
├── dsp/                   # Signal Processing Pipeline
│   ├── base_filter.py     # Base Contracts & Unified Lifecycle for DSP Nodes
│   ├── pipeline.py        # Sequential Filter Execution & Dynamic Chain Order
│   └── filters/           # Audio Nodes (RNNoise, DeepFilterNet, VST3, IRC, etc.)
├── ui/                    # Presentation Layer (PyQt6)
│   ├── main_window.py     # Central Application Window & Header Controls
│   ├── config_bridge.py   # Qt Signals & Scoped Config Event Bridge
│   ├── hotkey_manager.py  # Native Windows RegisterHotKey Event Filter
│   ├── tray_manager.py    # System Tray Integration
│   ├── theme.py           # Dark & Light Theme QSS Engine
│   └── widgets/           # Filter Cards, Device Panel, Media Player, Bus Switcher
└── utils/                 # Subsystem Infrastructure
    ├── config.py          # Multi-Bus Delta Config Manager & Persistence Worker
    ├── preset_mgr.py      # Per-Bus Preset Management System
    ├── audio_loader.py    # Chunked Streaming & Ring Buffer Audio Loader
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
- `buses.<bus_id>.engine`: Transport parameters `{raw_input_gain, input_gain, output_gain, force_mono}`.

### Global Configuration Parameters
Global settings remain strictly system-wide:
- `engine.mic_muted`: Global master mute affecting microphone capture across all buses simultaneously.
- `engine.*_min/*_max/*_step`: Universal slider limits.
- `background_audio.target_buses`: List of bus IDs receiving background media playback.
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
3. **Asynchronous File Unlink:** Places a `("reset", None)` command onto the persistence queue. The dedicated `config-persist` background thread removes `config.json` and any transient `config.json.tmp` files without blocking audio callbacks or UI event loops.

## Performance & Scheduling

Audix provides low-level configuration for real-time Windows scheduling, worker concurrency, and adaptive jitter buffering under the `performance.*` and `audio.*` configuration namespaces:

### `performance.*` Configuration Keys

| Key | Default | Allowed Range | Effect |
| --- | --- | --- | --- |
| `performance.prepare_workers` | `2` | `1` – `4` | Number of worker threads in `PrepareExecutor` for parallel background filter asset loading and JIT compilation. |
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
- Python 3.11+ (time.sleep uses high-resolution timers on Windows from 3.11)
- Virtual environment with required dependencies installed (`requirements.txt`).

### Running the Application
```powershell
.\.venv\Scripts\python main.py
```

