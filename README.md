# Audix - Low-Latency Real-Time Audio DSP Middleware & Studio Suite

Audix is a high-performance, real-time audio processing engine and studio control panel built with Python and PyQt6. Designed for low-latency voice enhancement and audio stream manipulation, Audix bridges physical/virtual audio input interfaces with multi-destination processing, VST3 plugin hosting, IR convolution, and background media playback.

---

## Key Features

- **Fixed Canonical Processing:** Operates strictly on 48.0 kHz, 32-bit floating-point, 10 ms audio frames (480 samples per frame).
- **Studio DSP Pipeline:** Extensible filter chain including High-Pass Filter, Transient Removal, Smart Noise Gate, RNNoise AI Noise Suppression, DeepFilterNet, De-Esser, RMS Compressor, Auto Gain Control (AGC), Soft Limiter, Impulse Response (IR) Convolution, and VST3 Plugin Hosting.
- **Modern PyQt6 Graphical Interface:** Clean Dark and Light themes, collapsible navigation sidebar, accessible parameter cards, and high-DPI scaling support.
- **Interactive Dual-Mode Parameter Sliders:** Precision sliders with double-click or Enter-key numeric entry, linear volume scaling, and accessible keyboard navigation.
- **Chunked Background Media Player:** Integrated media player with Playlist management, Auto-Ducking sidechain detector, local media monitor, and low-RAM chunked streaming via ring buffer.
- **Native OS Global Hotkeys:** Zero-latency system-level shortcut triggers (RegisterHotKey API) for microphone mute and volume controls without third-party keyboard hooks.
- **Runtime Input Device Failover:** Dedicated monitor daemon detects disconnects and stream errors, automatically failing over to backup devices and restoring primary hardware upon recovery.
- **Delta Configuration & Presets:** Save and switch custom DSP presets seamlessly while storing only user overrides (Delta Overrides) in `config.json`.
- **Zero-Allocation Callbacks:** Audio callbacks operate lock-free without heap allocations to prevent buffer underruns and crackling.

---

## Architecture Overview

```
Audix System Topology
├── main.py                # Application Bootstrap & Lifecycle Assembly
├── core/                  # Audio Hardware Callbacks & Transport Engine
│   ├── engine.py          # Processing Loop, Resampling & Bus Routing
│   ├── buffer.py          # Bounded Lock-Free Frame Queues
│   ├── device_mgr.py      # sounddevice Driver Interface
│   ├── device_monitor.py  # Runtime Input Device Failover Monitor
│   ├── background_audio.py# Background Music Loader, Streaming & Tier-2 Mixer
│   ├── media_monitor.py   # Local Media Monitor Stream
│   └── sidetone.py        # Lazy Sidetone Monitoring Output Stream
├── dsp/                   # Signal Processing Pipeline
│   ├── base_filter.py     # Base Contracts for DSP Nodes
│   ├── pipeline.py        # Sequential Filter Execution
│   └── filters/           # Audio Nodes (RNNoise, DeepFilterNet, VST3, IRC, etc.)
├── ui/                    # Presentation Layer (PyQt6)
│   ├── main_window.py     # Central Application Window & Header Controls
│   ├── hotkey_manager.py  # Native Windows RegisterHotKey Event Filter
│   ├── tray_manager.py    # System Tray Integration
│   ├── theme.py           # Dark & Light Theme QSS Engine
│   └── widgets/           # Filter Cards, Device Panel, Media Player, Settings
└── utils/                 # Subsystem Infrastructure
    ├── config.py          # Delta-Saving Config Manager & Persistence Worker
    ├── preset_mgr.py      # Preset Management System
    ├── audio_loader.py    # Chunked Streaming & Ring Buffer Audio Loader
    ├── resampler.py       # Sample Rate Converter
    └── logger.py          # Non-Blocking Logger
```

For detailed architectural invariants, data flow diagrams, and extension contracts, see [ARCHITECTURE.md](./docs/architecture/ARCHITECTURE.md).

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
2. **Synchronous Observer Notification:** Notifies all registered subscribers (such as `AudioEngine` and `DSPPipeline` filters) across all setting paths so live audio parameters update immediately without latency.
3. **Asynchronous File Unlink:** Places a `("reset", None)` command onto the persistence queue. The dedicated `config-persist` background thread removes `config.json` and any transient `config.json.tmp` files without blocking audio callbacks or UI event loops.

---

## Getting Started

### Prerequisites
- Python 3.10+
- Virtual environment with required dependencies installed (`requirements.txt`).

### Running the Application
```powershell
.\.venv\Scripts\python main.py
```

