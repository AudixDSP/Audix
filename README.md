# Audix - Low-Latency Real-Time Audio DSP Middleware

Audix is a high-performance, real-time audio processing engine built in Python. Designed for low-latency voice and audio stream manipulation, Audix bridges physical/virtual audio input interfaces with multi-destination processing and output buses.

---

## Key Features

- **Fixed Canonical Processing:** Operates strictly on 48.0 kHz, 32-bit floating-point, 10 ms audio frames (480 samples per frame).
- **Modular DSP Pipeline:** Extensible filter chain including High-Pass Filter, Transient Removal, Smart Noise Gate, RNNoise AI Noise Suppression, De-Esser, RMS Compressor, Auto Gain Control (AGC), and Soft Limiter.
- **Background Audio Mixing:** Load an audio file (`/lm "<path>"` in the CLI) and mix it directly into the processed microphone signal before it reaches the output device; `/lms` stops playback.
- **Two-Layer Configuration:** Immutable baseline (`config-default.json`) combined with platform-specific user overrides (`config.json`).
- **Thread-Safe Factory Reset:** Synchronously restores in-memory settings to bundled defaults while asynchronously clearing user overrides via a dedicated persistence worker thread.
- **Zero-Allocation Callbacks:** Audio callbacks operate lock-free without heap allocations to prevent buffer underruns and crackling.

---

## Architecture Overview

```
Audix System Topology
├── main.py                # Application Bootstrap & Lifecycle Assembly
├── core/                  # Audio Hardware Callbacks & Transport Engine
│   ├── engine.py          # Processing Loop, Resampling & Bus Routing
│   ├── buffer.py          # Bounded Lock-Free Frame Queues
│   └── device_mgr.py      # sounddevice Driver Interface
├── dsp/                   # Signal Processing Pipeline
│   ├── base_filter.py     # Base Contracts for DSP Nodes
│   ├── pipeline.py        # Sequential Filter Execution
│   └── filters/           # Audio Nodes (RNNoise, Compressor, Gate, AGC, etc.)
├── ui/                    # Presentation Layer
│   └── cli.py             # Asynchronous Terminal User Interface
└── utils/                 # Subsystem Infrastructure
    ├── config.py          # Thread-Safe Config Manager & Persistence Worker
    ├── resampler.py       # Sample Rate Converter
    └── logger.py          # Non-Blocking Logger
```

For detailed architectural invariants, data flow diagrams, and extension contracts, see [ARCHITECTURE.md](file:///c:/Users/saeed/Projects/Audix/ARCHITECTURE.md).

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
- Python 3.8+
- Virtual environment with required dependencies installed (`requirements.txt`).

### Running the Application
```powershell
.\venv\Scripts\python main.py
```
