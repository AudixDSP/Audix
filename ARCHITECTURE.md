# Real-Time Audio DSP Middleware - Architectural Blueprint & System Specification

## 1. Core Architectural Constraints & System Invariants

This system is a low-latency, real-time audio middleware engine bridging physical/virtual audio input interfaces with multi-destination processing and output buses[cite: 10].

All components within this codebase must strictly observe four non-negotiable architectural invariants[cite: 10]:

* **Real-Time Callback Isolation (Zero Dynamic Allocation):** Audio driver callbacks execute on real-time hardware threads (`sounddevice`/WASAPI)[cite: 10]. Callbacks must **NEVER** allocate heap memory (no dynamic array instantiation, string creation, or object spawning), execute blocking I/O, or acquire non-atomic locks[cite: 10].
* **Fixed Canonical Frame Specification:** The internal processing pipeline operates exclusively on **48.0 kHz, 32-bit floating-point, 10ms frames (480 samples per frame)**[cite: 10]. All rate/size variations are absorbed at the boundary layers[cite: 10].
* **Strict Unidirectional Thread Decoupling:** Hardware I/O, DSP Execution, and External Presentation (GUI/CLI) operate on isolated threads, communicating solely via lock-free ring buffers, thread-safe message queues, and atomic variables[cite: 10].
* **Interface-Driven Extensibility:** The DSP pipeline knows nothing about concrete algorithms[cite: 10]. Every effect or filter interacts with the stream strictly through defined abstract interface contracts[cite: 10].

---

## 2. System Topology & Subsystem Boundaries

    project_root/
    ├── ARCHITECTURE.md          # Canonical structural specification
    ├── config-default.json      # Immutable baseline configuration
    ├── main.py                  # Entry point (Bootstrap & Assembly only)
    ├── core/                    # Physical I/O, Buffering & Bus Routing
    │   ├── engine.py            # Audio loop lifecycle, far-end reference, aux mixing & multi-bus distribution
    │   ├── buffer.py            # Lock-free circular frame-normalizing buffer
    │   └── device_mgr.py        # Audio endpoint discovery & driver abstraction
    ├── dsp/                     # Signal Processing Pipeline & Abstract Contracts
    │   ├── pipeline.py          # Dynamic, thread-safe Filter Chain execution
    │   ├── base_filter.py       # Abstract Base Contract for audio nodes (supports dual-input/reference)
    │   └── filters/             # Concrete DSP Filter Nodes (Denoise, AEC, EQ, VST3, etc.)
    ├── ui/                      # Presentation Layer (Decoupled Observers)
    │   ├── cli.py               # Asynchronous Terminal User Interface
    │   └── widgets/             # Presentation visualizers and control abstractions
    └── utils/                   # Cross-cutting Infrastructure
        ├── config.py            # Two-layer configuration and async persistence
        ├── resampler.py         # Boundary Sample Rate Conversion
        └── logger.py            # Non-blocking logging infrastructure

### Subsystem Boundaries & Ownership Rules

| Subsystem | Thread Ownership | Primary Responsibility | Prohibited Actions |
| :--- | :--- | :--- | :--- |
| **`core/`** | Hardware Audio Callbacks / Core Thread | Stream lifecycle, WASAPI I/O, loopback capture (AEC reference), aux PCM mixing, frame normalization, multi-bus distribution. | Executing complex DSP algorithms, direct UI rendering, blocking locks[cite: 10]. |
| **`dsp/`** | DSP Processing Thread | Sequential frame transformation, dual-stream evaluation (Mic + Reference), dynamic filter chain orchestration. | Direct driver calls, hardware device access, file I/O operations[cite: 10]. |
| **`ui/`** | Main UI Event Loop (PyQt/CLI) | Asynchronous rendering of telemetry data, dispatching control parameter mutations. | Direct buffer manipulation, running code inside callback threads[cite: 10]. |
| **`utils/`** | Utility / Helper Scope | Signal resampling at hardware boundaries, thread-safe log formatting. | Maintaining global state, instantiating engine contexts[cite: 10]. |

---

## 3. Data Flow Architecture & Telemetry Taps

       ┌──────────────────────────────┐        ┌──────────────────────────────────────┐
       │ Primary Hardware Input (Mic) │        │ Far-End Reference (System Loopback) │
       └──────────────┬───────────────┘        └──────────────────┬───────────────────┘
                      │ Driver Callback                           │ Driver Callback
                      ▼                                           ▼
       ┌──────────────────────────────┐        ┌──────────────────────────────────────┐
       │ core/engine :: input_cb      │        │ core/engine :: loopback_cb           │
       └──────────────┬───────────────┘        └──────────────────┬───────────────────┘
                      │ Raw Mic Chunks                            │ Raw Ref Chunks
                      ▼                                           ▼
    ┌─────────────────────────────────────────────────────────────────────────────────┐
    │ Core Processing Thread                                                          │
    │                                                                                 │
    │  ┌────────────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐  │
    │  │ Aux PCM Playback Stream│  │ RingBuffer (Mic)     │  │ RingBuffer (Ref)    │  │
    │  │ (Soundboard/Music)     │  │ (Fixed 480 Samples)  │  │ (Fixed 480 Samples) │  │
    │  └───────────┬────────────┘  └──────────┬───────────┘  └──────────┬──────────┘  │
    │              │                          │                         │             │
    │              ▼                          │                         │             │
    │  ┌────────────────────────┐             │                         │             │
    │  │ Pre-DSP Engine Mixer   ├─────────────┤                         │             │
    │  └────────────────────────┘             │                         │             │
    │                                         ▼                         ▼             │
    │                              ┌──────────────────────────────────────────────┐   │
    │                              │ dsp/pipeline :: Process Execution            │   │
    │                              │ (Executes ordered chain; passes Ref to AEC)  │   │
    │                              └──────────────────────┬───────────────────────┘   │
    │                                                     │ Processed 480 Frame       │
    │                                                     ▼                           │
    │                              ┌──────────────────────────────────────────────┐   │
    │                              │ core/engine :: Multi-Bus Router              │   │
    │                              └──────┬────────────────────────────────┬──────┘   │
    └─────────────────────────────────────┼────────────────────────────────┼──────────┘
                                          │                                │
                ┌─────────────────────────┘                                └────────────────────────┐
                │ Processed Audio Frames                                    │ Non-blocking Level Tap │
                ▼                                                           ▼
   ┌──────────────────────────┐                                  ┌────────────────────────────────┐
   │ Output Bus Queues        │                                  │ Telemetry Queue (Overwrite)    │
   └────────────┬─────────────┘                                  └───────────────┬────────────────┘
                │ Driver Callbacks                                               │ Async Poll (60 FPS)
                ▼                                                                ▼
   ┌──────────────────────────┐                                  ┌────────────────────────────────┐
   │ Hardware Outputs / Virtual│                                 │ Presentation Layer (ui/)       │
   │ Audio Cables             │                                 │ Visualizers & Control Panel    │
   └──────────────────────────┘                                  └────────────────────────────────┘

---

## 4. Architectural Contracts & Extension Patterns

To introduce new capabilities without breaking the system layout, all extensions must implement one of the three standard system integration patterns[cite: 10]:

### Pattern A: Signal Processing Extension Contract (`dsp/`)
Any algorithm modifying audio must inherit from `BaseFilter` and obey its contract[cite: 10]:

1. **Input Guarantee:** Receives pre-allocated contiguous 480-sample `float32` primary arrays, alongside an optional pre-allocated 480-sample `far_end_ref` array (for Echo Cancellation/AEC)[cite: 10].
2. **Output Contract:** Returns processed 480-sample frames in-place or via pre-allocated scratchpad buffers[cite: 10].
3. **Internal Window Accumulation:** If an algorithm requires a frame size `N != 480` (e.g., FFT windows of 1024 or 2048 samples), the filter **must maintain internal state buffers** to consume 480-sample blocks and emit 480-sample blocks seamlessly without altering the core pipeline stride[cite: 10].
4. **Parameter Synchronization:** Mutating parameters (e.g., gain, threshold) must use atomic assignments or lock-free state swaps[cite: 10].

#### Standard Voice Processing Chain

The standard chain is assembled by `DSPPipeline.create_standard()` in this order:

`Input → optional core mixer/downmix → High-Pass → Transient Removal → Smart Noise Gate → RNNoise → De-Esser → Compressor → AGC → Soft Limiter → optional core mixer/upmix → Output`

The mixer remains a routing concern in `core/engine.py`; every DSP node accepts configured mono or N-channel canonical frames and owns independent state for every configured channel. Filter configuration lives under `dsp` in `config-default.json`. Runtime changes are delivered through `ConfigManager` to `DSPPipeline.on_config_changed()`, where coefficients and envelope constants are recalculated before subsequent frame processing.

### Pattern B: Audio Bus, Routing & Multi-Input Contract (`core/`)
Adding multi-channel monitoring, auxiliary sends, sidetone outputs, or soundboard/background playback requires extending `core/engine.py` using the Bus & Mixer Matrix model:

1. **Far-End Loopback Capture:** When Acoustic Echo Cancellation (AEC) is enabled, `core/engine.py` captures system speaker output via a dedicated WASAPI loopback callback, normalizes it to 480 samples, and feeds it as a secondary reference stream to `dsp/pipeline.py`.
2. **Auxiliary Audio Stream Mixing:** Soundboard clips or background music streams are streamed into a thread-safe ring buffer. The `core/engine.py` pre-DSP mixer performs zero-allocation linear summation into the primary mic stream prior to pipeline execution.
3. **Bus Isolation:** Each output target is assigned an independent queue (`output_buses['bus_id']`)[cite: 10].
4. **Consumer Decoupling:** Slow or non-responsive output devices must drop frames on their local queue rather than stalling the primary processing loop[cite: 10].

### Pattern C: Visualizer & Observer Telemetry Pattern (`ui/`)
UI controls or real-time meters must never read directly from the live audio buffer[cite: 10]:

1. **Telemetry Taps:** The processing thread posts RMS, peak levels, or FFT data to a bounded, lock-free `telemetry_queue` using non-blocking writes (`put_nowait` with overwrite)[cite: 10].
2. **Polling Observer:** The UI layer polls this queue on a UI thread timer (e.g., 60 Hz) to refresh meters, guaranteeing zero UI impact on real-time audio threads[cite: 10].

---

## 5. Threading & Memory Invariants

                                      THREAD BOUNDARIES
    ───────────────────────────────────────────────────────────────────────────────────────
     [Audio Hardware Thread]   ──(Lock-Free RingBuffers)──►  [Core Engine Thread]
       - input_callback                                       - Frame normalization
       - loopback_callback (AEC Ref)                         - Pre-DSP Aux PCM Mixing
       - output_callback                                      - DSP Pipeline execution
       (Zero Allocations)                                     - Bus distribution
                                                                     │
                                                           (Telemetry Tap Queue)
                                                                     │
                                                                     ▼
                                                            [UI / Event Thread]
                                                              - Rendering at 60Hz
                                                              - Parameter Mutation
    ───────────────────────────────────────────────────────────────────────────────────────

### Critical Enforcement Rules
* **No Heap Allocations in Callbacks:** Pre-allocate all scratchpad matrices during application bootstrapping[cite: 10].
* **Bounded Queue Execution:** Queues passing audio between threads must have fixed maximum capacities to prevent uncontrolled memory inflation under load[cite: 10].
* **Fail-Safe Processing Window:** The total processing time across all filters in `dsp/pipeline` must strictly execute within the 10ms frame budget to prevent underruns[cite: 10].

---

## 6. Structural Failure Modes & Diagnostics

| Structural Symptom | Root Architectural Cause | Verification / Diagnostic Method |
| :--- | :--- | :--- |
| **Buffer Underruns / Crackling** | Dynamic memory allocation or blocking thread lock inside an audio callback[cite: 10]. | Inspect callbacks for dynamic object creations (`np.array()`, string concat, `logger` calls)[cite: 10]. |
| **Drifting Frame Latency** | Ring buffer size mismatch or resampler instance re-creation[cite: 10]. | Verify resampler reuse in `utils/resampler.py` and confirm `RingBuffer` chunk size is locked to 480 samples[cite: 10]. |
| **Pipeline Processing Dropouts** | Cumulative DSP filter execution time exceeding the 10ms budget[cite: 10]. | Measure per-filter execution time within `dsp/pipeline.py` using high-resolution performance counters[cite: 10]. |
| **UI Stutter / System Hangs** | UI thread acquiring mutexes shared with the processing thread[cite: 10]. | Audit parameter mutators; ensure UI communicates state updates asynchronously via lock-free atomic setters[cite: 10]. |
| **AEC Reference Desynchronization** | Loopback ring buffer overrun/underrun due to clock drift between input and output hardware. | Verify buffer alignment between primary mic buffer and loopback buffer in `core/buffer.py`. |

---

## 7. Two-Layer Configuration Architecture

Configuration is owned by `utils/config.py` and has exactly two layers:

1. `config-default.json` is the immutable baseline shipped beside the application (or unpacked by PyInstaller).
2. The writable platform-specific `config.json` is an optional user override. Its location is `%APPDATA%/Audix/config.json` on Windows, `~/Library/Application Support/Audix/config.json` on macOS, and `$XDG_CONFIG_HOME/Audix/config.json` (defaulting to `~/.config`) on Linux.

`ConfigManager.load()` resolves the bundled location, reads and deep-merges both layers, and validates the non-negotiable canonical format (48 kHz, 10 ms) **once in `main.py` before endpoint discovery or stream construction**. The resulting manager is then injected into the device manager, engine, DSP pipeline, and CLI. Components must not introduce local configuration defaults; `config-default.json` is the only default-value source.

### Runtime Mutation, Persistence, and Factory Reset

The UI calls engine control methods, which update `ConfigManager` using dotted setting paths. `ConfigManager` synchronously notifies its in-memory subscribers under lock protection, so the engine and pipeline receive scalar/atomic parameter changes immediately. The same operation places a snapshot on the bounded configuration persistence queue (`_writes` queue with `maxsize=1`). A dedicated `config-persist` worker thread processes commands asynchronously:

- **Write Command (`("write", snapshot)`):** Writes the user configuration to a `.tmp` file and atomically replaces `config.json`.
- **Reset Command (`("reset", None)`):** Deletes (`unlink`) both `config.json` and any transient `config.json.tmp` files from the filesystem.

#### Thread-Safe Factory Reset (`ConfigManager.factory_reset()`)

The `factory_reset()` method restores system configuration to factory defaults across all layers without blocking audio execution:
1. **Thread-Safe Memory Reset:** Under `self._lock`, `self._settings` is replaced with a deep copy of `self._defaults`. Concurrent reads via `ConfigManager.get()` acquire `self._lock` and return thread-safe deep copies.
2. **Comprehensive Observer Broadcast:** `factory_reset()` iterates over subscriber callbacks, emitting both a root snapshot update (`path=""`) and individual flattened key notifications (e.g. `path="engine.volume"`, `path="dsp.compressor.threshold_db"`). Subscribers (`AudioEngine`, `DSPPipeline`, and concrete DSP filters) update their running parameters instantly.
3. **Async Persistent File Deletion:** Enqueues `("reset", None)` to the `config-persist` queue. The persistence worker deletes user overrides on disk. File operations are wrapped in exception handling to ensure worker thread resilience against transient file locks.

Audio callbacks and the DSP/core worker threads never read configuration files, write configuration files, or call `ConfigManager.get()` as part of frame processing. They consume only the state copied into their pre-existing fields during startup or an immediate runtime mutation. The application flushes the persistence worker during normal shutdown after streams have stopped.
