# Audix Real-Time Audio DSP Middleware: Architecture Specification & Blueprint

Audix is a low-latency, real-time audio middleware engine engineered to bridge physical and virtual audio input interfaces with a digital signal processing (DSP) pipeline and multi-destination output buses.

This document serves as the definitive, language-agnostic architectural blueprint and system roadmap. It establishes non-negotiable invariants, systemic boundaries, concurrency contracts, memory safety models, and performance targets required across all current and future implementations.

---

## 1. Core Architectural Invariants

System stability and low-latency audio processing rely on strict adherence to four foundational architectural invariants.

### 1.1 Two-Tier Real-Time Threading Model

The architecture enforces absolute isolation between hardware I/O and core signal processing through a strict two-tier threading model:

* **Tier-1 (Hardware Audio Callback Context):** Invoked directly by system audio drivers or host audio APIs to handle hardware input, output, and loopback audio streams. 
  * **Invariants:** Tier-1 threads are strictly forbidden from performing dynamic heap memory allocation, blocking file or network I/O, acquiring thread locks, or executing signal processing chains. 
  * **Exclusive Responsibility:** Zero-copy or minimal-overhead data transfer into and out of pre-allocated thread-safe boundary buffer slots.
* **Tier-2 (Core Processing Thread Context):** Owns sample-rate conversion, canonical buffer framing, and DSP pipeline execution under a strict per-frame time budget (~10 ms for canonical frames).
  * **Invariants:** Tier-2 operates under strict lock-free guarantees. It must not acquire blocking mutexes, perform steady-state dynamic memory allocation, execute unbounded loops, or trigger blocking I/O.
  * **Execution Safety:** Signal processing compute routines executed on Tier-2 must execute in compiled/optimized native execution contexts, avoiding runtime interpreter contention or execution stalls. Configuration and parameter mutations are consumed exclusively through lock-free mechanisms (e.g., atomic reference swaps / Copy-On-Write).

On Windows, the Tier-2 processing thread (`audio-core-<bus_id>`) registers with the Multimedia Class Scheduler Service (MMCSS) under the "Pro Audio" task category (`performance.mmcss_task`, default `"Pro Audio"`, and `performance.mmcss_priority`, default `"high"`), with fallback to elevated thread priority (`THREAD_PRIORITY_HIGHEST`), managed by `core/rt_sched.py`. Importantly, PortAudio-owned callback threads (Tier-1) are never modified by Audix scheduling code; their OS priority and characteristics remain under PortAudio's exclusive control.

### 1.2 Canonical Processing Frame Specification

To decouple processing routines from hardware-specific chunk sizes, the internal DSP pipeline operates on a standardized, canonical audio frame format:

* **Format Standards:** 48.0 kHz sample rate, 32-bit floating-point (IEEE 754), mono or multi-channel discrete PCM, fixed 10 ms frame length (480 samples per channel at 48 kHz).
* **Hardware Interoperability:** The system must accept input/output streams at arbitrary native hardware sample rates and block sizes.
* **Resampling & Framing Abstraction:** Rate and block size discrepancies between physical hardware and the canonical format are handled transparently within the Tier-2 processing thread context via dynamic resamplers and accumulator buffers prior to entering the filter chain.

### 1.3 Thread Decoupling & Synchronization Framework

Communication between Tier-1 audio callbacks, Tier-2 audio processing, and external application/UI layers relies strictly on lock-free primitives:

* **Bounded Frame Queues:** Lock-free, Single-Producer Single-Consumer (SPSC) non-blocking queues (Try-Enqueue / Try-Dequeue) for high-priority audio frame traversal across thread boundaries.
* **Low-Latency Signaling & Synchronization:** Tier-2 frame arrival is coordinated via an event-driven signal: a threading Lock utilized as a binary semaphore (`BoundedFrameQueue._wake`). The Lock is acquired (locked) by the consumer and released by the producer immediately after publishing data into the boundary queue. The consumer wakes and re-checks queue state after every wake up, bounded by a 100 ms timeout (`audio.worker_poll_timeout_ms`). Because CPython audio callbacks run inside the Python host and must acquire the GIL to execute, "lock-free" across this boundary means no contended or blocking locks are held during steady-state processing.
* **Event Flags:** Atomic unidirectional flags used to command threads to re-initialize or reset their exclusively owned state objects safely.
* **Atomic Reference Swaps (Copy-On-Write):** Configuration and runtime parameter updates are prepared in external contexts and published via atomic reference updates, allowing Tier-2 to acquire updated configurations in $O(1)$ wait-free time.

### 1.4 Production Code Independence from Tests

**Production code must NEVER adapt itself to tests.**

* **Zero Test-Compatibility Pollution:** Test-compatibility shims, private forwarding properties, legacy aliases, or test-only hooks are strictly prohibited in production modules (`core/`, `dsp/`, `ui/`, `utils/`, `main.py`).
* **Unidirectional Adaptation:** Automated tests must always adapt to the production public API. Any test that cannot function without adding shims, aliases, or private hooks to production code must be rewritten against the public contract or deleted.

---

## 2. System Topology & Domain Boundaries

The engine is partitioned into logical domains with strict rules governing state ownership, execution context, and cross-boundary interactions.

### 2.1 Subsystem Responsibilities & Domain Rules

| Domain / Layer | Core Responsibilities | Explicit Architectural Constraints |
| --- | --- | --- |
| **Core Architecture (`core/`)** | Manages Tier-1 audio context bindings, Tier-2 processing lifecycle, hardware stream synchronization, runtime device recovery and reconnection (`core/device_monitor.py`), resampler object management, input gain scaling, post-DSP auxiliary mixing (`core/auxiliary/`), sidetone monitoring (`core/sidetone.py`), per-channel filter dispatch, and multi-bus routing. | Resampling and buffer framing logic managed by `core/` must execute strictly within the Tier-2 processing thread context. `core/` must not perform unbounded work in Tier-1, acquire blocking locks on Tier-2, couple directly to UI frameworks, or hardcode specific filter algorithms. |
| **DSP Framework (`dsp/`)** | Implements signal transformations conforming to the abstract filter contract on 480-sample canonical frames within Tier-2. | Forbidden from directly accessing audio hardware drivers, performing file system operations, acquiring thread locks, or maintaining GUI/application UI state. |
| **Presentation / Control (`ui/` / `api`)** | Handles user interface rendering, system telemetry visualization, and dispatches configuration updates via Copy-On-Write mutations. | Strictly prohibited from directly touching audio frame queues or executing code within audio thread contexts. |
| **Utilities & Persistence (`utils/`)** | Provides background configuration persistence, structured logging, resampler resource wrappers, and system diagnostics. | Must not retain cross-request state outside designated configuration management systems or mutate active audio buffers. |

### 2.2 Key Modular Components & System Structure

To maintain clean separation of concerns and eliminate circular dependencies or ad-hoc fallbacks, the system establishes explicit modular abstractions across domains:

* **Composition Root & Application Context (`core/app_context.py`):**
  Defines the typed `AppContext` dataclass holding core domain dependencies (`config`, `device_manager`, `background_audio`, `sidetone_monitor`). `main.py` serves as the sole composition root where `AppContext` is assembled once and injected into `MainWindow` and controllers, guaranteeing single lifecycle ownership and zero internal fallback constructions.
* **Native Library Discovery & Loader (`dsp/native_lib.py`):**
  Provides a centralized, architecture-validated discovery mechanism for compiled native shared libraries (such as RNNoise and DeepFilterNet). Handles cross-platform binary paths, symbol resolution, and graceful fault isolation off the audio thread.
* **Canonical Frame Accumulator (`utils/frame_accumulator.py`):**
  Decouples native hardware stream buffer chunk sizes from the canonical 480-sample (10 ms @ 48 kHz) processing pipeline. Provides high-performance, zero-allocation ring-buffer accumulation and slicing, ensuring predictable canonical frames without dynamic memory allocations on Tier-2.
* **Unified Application Paths (`utils/paths.py`):**
  Serves as the single authority for application directory resolution across platforms (`%APPDATA%/Audix` on Windows, standard XDG/Library paths on POSIX), managing user configuration, presets, logs, and bundled PyInstaller assets (`sys._MEIPASS`).
* **Configuration Schema & Preset Management (`utils/config_schema.py`, `utils/preset_manager.py`):**
  Separates configuration schema definitions, validation helpers, and default merging (`utils/config_schema.py`) from runtime persistence (`utils/config.py`) and named profile storage/sanitization (`utils/preset_manager.py`).
* **DSP Shared Types, Executor & WebRTC Bindings (`dsp/types.py`, `dsp/prepare_executor.py`, `dsp/filters/webrtc/bindings.py`):**
  Isolates `FilterState` and runtime protocols (`dsp/types.py`), the shared off-thread preparation pool (`PrepareExecutor` / `shutdown_prepare_executor` in `dsp/prepare_executor.py`), and native WebRTC ctypes bindings (`dsp/filters/webrtc/bindings.py`) from filter orchestration logic.
* **Explicit Protocols, Theming & Presentation Components (`ui/protocols.py`, `ui/theme/template.qss`, `ui/widgets/dsp_rack.py`, `ui/widgets/filter_cards/standard_cards.py`):**
  Declares runtime-checkable `typing.Protocol` interfaces (`Themable`, `KeyboardNavigable`, `CompositeSlider`, `SlideNavigable`, `TabWidgetProvider`, `FocusableCollector`, `DSPRackProtocol`), replacing ad-hoc duck typing and widget hierarchy crawling with strict, typed structural contracts. Centralizes QSS styling tokens in `ui/theme/template.qss`, hosts the dynamic filter chain in `DSPRack` (`ui/widgets/dsp_rack.py`), and consolidates standard filter UI cards in `ui/widgets/filter_cards/standard_cards.py`.

---

## 3. Data Flow Architecture

Audio data propagates sequentially through a unidirectional processing pipeline:

```
[Hardware/Driver Input] 
        │ (Tier-1 Callback)
        ▼
[SPSC Boundary Queue]
        │
        ▼
[Resampling & Canonical Framing (48kHz / 480 Samples)] ── (Tier-2 Context / utils/frame_accumulator.py)
        │
        ▼
[Sequential DSP Filter Pipeline]
  ├── High-Pass Filter
  ├── AEC Drift Compensation ◄─── [WASAPI Loopback Far-End Reference Stream]
  ├── Acoustic Echo Cancellation (AEC)
  ├── Transient Removal
  ├── Voice Activity Detection & Smart Noise Gate
  ├── Deep Noise Suppression (DeepFilterNet)
  ├── Recurrent Noise Suppression (RNNoise)
  ├── Multi-Slot Impulse Response (IR) Convolution
  ├── VST3 Plugin Host Rack
  ├── De-Esser / Equalization
  ├── Automatic Gain Control (AGC)
  ├── Dynamic Range Compressor
  └── Peak Limiter
        │
        ▼
[Microphone Input Gain] (Linear ramp across canonical frame)
        │
        ▼
[Post-DSP Auxiliary Audio Summation] (core/auxiliary/ - zero-allocation mix)
        │
        ├───► [Sidetone Monitoring Tap] ──► [SPSC Sidetone Queue] ──► [Tier-1 Sidetone Output]
        │     (core/sidetone.py, non-blocking push before output resampler)
        ▼
[Main Output Resampling] (if output device rate != 48kHz)
        │
        ▼
[Multi-Bus Router & Downmixing]
        │
        ▼
[SPSC Output Boundary Queues]
        │ (Tier-1 Callbacks)
        ▼
[Hardware / Output Drivers]
```

Microphone input gain is applied directly to processed microphone frames via a linear ramp across the canonical frame immediately before post-DSP auxiliary audio summation. Background audio mixing (`core/auxiliary/controller.py`) additively sums decoded audio into the frame in place, maintaining complete volume independence between microphone gain and background audio level. Sidetone monitoring (`core/sidetone.py`) taps this fully mixed canonical frame prior to main-output resampling. File decoding runs on a dedicated non-real-time worker thread; the Tier-2 processing thread owns the playback cursor and performs the zero-allocation additive mix, consuming newly loaded tracks via the same Event-based handoff used for state resets (§4.1).

Data transfer between Tier-1 and Tier-2 is event-driven: the input callback pushes raw frames to the SPSC boundary queue and releases the binary semaphore lock, waking the Tier-2 processing loop with median wake latencies under 0.05 ms. A 100 ms upper bound ensures timely handling of shutdown and resets. Within the CPython runtime, callbacks require the GIL, so "lock-free" in this pipeline signifies the absence of blocking or contended locks.

---

## 4. Concurrency, Memory & State Mutation Model

### 4.1 Cross-Thread Reset & Re-initialization Coordination

State memory owned by a specific thread (e.g., resampler buffers, filter history, delay lines) must only be mutated or cleared by its owning thread context. When a system re-initialization or reset is requested:
1. The triggering context updates configuration flags or posts an atomic event signal.
2. The owning thread context consumes the event signal at frame boundary transitions and safely resets its internal arrays and state registers idempotently.

### 4.2 Parameter Mutation Contracts & Memory Lifecycle

Filter parameters are strictly immutable during processing within Tier-2. Dynamic parameter adjustments follow the **Copy-On-Write (COW)** and **Epoch-Based Lifecycle** pattern:

1. **Mutation Preparation:** The control or UI context clones the active parameter state, applies changes, and validates boundaries off the real-time thread.
2. **Atomic Publication:** The new parameter state is published using an atomic reference swap with release-acquire semantics.
3. **Local Thread Epoch Update:** At the start of each 10 ms frame, Tier-2 fetches the active parameter reference and updates its local epoch marker in $O(1)$ wait-free time.
4. **Lock-Free Deferred Memory Reclamation:** Superseded parameter state objects are tagged with the active global epoch and pushed to a fixed-capacity, lock-free cleanup queue (SPSC Ring Buffer). A background cleanup worker dequeues superseded instances and reclaims memory safely after all processing contexts have advanced past the retirement epoch, guaranteeing zero allocations and zero locks on Tier-2 during parameter adoption or cleanup offloading.

### 4.3 Queue Semantics & Flow Control

Boundary data transfers between threads rely on fixed-capacity SPSC ring buffers configured for deterministic memory usage:
* Operations use non-blocking push and pop attempts (`Try-Enqueue` / `Try-Dequeue`).
* Underflow or overflow conditions are handled deterministically to prevent pipeline stalls and unbounded latency accumulation:
  * **Input Backlog & Catch-Up Processing:** To preserve low end-to-end latency without dropping audio on transient scheduler spikes, Tier-2 implements catch-up processing. It drains and processes queued frames continuously until the queue is empty. However, to prevent runaway latency under sustained host overloads, an absolute hard input cap is enforced (`audio.input_backlog_max_frames`, default 8 frames / 80 ms). If the input backlog exceeds this threshold, stale frames are discarded down to half the cap (`target_size = backlog // 2`), and drops are tracked in engine telemetry.
  * **Adaptive Output Jitter Buffer & Priming:** The output callback employs an adaptive jitter buffer to absorb timing jitter between the processing thread and DAC hardware callbacks. Before emitting audio, the buffer requires priming: playback remains muted (emitting silence) until the output queue accumulates at least `output_prefill_frames` (default range `audio.output_prefill_min_frames` = 2 to `audio.output_prefill_max_frames` = 8).
  * **Adaptation Rules & Latency Trade-Off:** The target prefill starts at `output_prefill_min_frames` (20 ms nominal buffer). On any output underrun, the buffer drops its primed state and steps target prefill up by +1 frame (clamped to `output_prefill_max_frames`), trading higher latency for underrun immunity. Conversely, after sustained glitch-free operation without underruns for a quiet observation window (`audio.adapt_down_after_s`, default 30 seconds, corresponding to ~3,000 clean callback cycles at 10 ms blocks), target prefill adapts down by -1 frame towards `output_prefill_min_frames`.
  * **Trim Headroom:** If the processing thread bursts ahead and the output queue exceeds `output_prefill_frames + output_trim_headroom_frames` (default headroom = 4 frames / 40 ms), the output callback trims stale frames down to `target + 1` to prevent latency drift, recording drops in `output_trim_drops`.
* Real-time audio threads must never block on locks or conditionally wait on system primitives that trigger thread context switches.

---

## 5. Deterministic Execution & Performance Roadmap

To guarantee glitch-free real-time operation, system implementation must meet the following performance parameters:

* **Hard Frame Budget:** Total processing duration for a 10 ms canonical frame across all active pipelines must never exceed 10 ms wall-clock time.
* **Deterministic Execution Path (No Automatic Bypassing / Load-Shedding):** The middleware engine must enforce deterministic pipeline execution. Under no circumstances may the system automatically drop, skip, or disable active DSP filters (e.g., turning off noise suppression or AEC due to CPU spikes or heavy system load). Pipeline execution behavior must remain strictly predictable and under explicit user/developer control.
* **Explicit Filter Bypass Execution:** When a filter is explicitly set to a bypassed state by user configuration or control parameters, the node must perform a deterministic $O(1)$ identity pass-through (e.g., direct buffer pointer swap or memory copy) without dynamically reconstructing or mutating the processing graph topology during streaming.
* **Audio-Clock-Driven Execution:** Processing cadence is strictly governed by incoming hardware audio samples. Software timers or arbitrary execution delays (`sleep`) must never drive the processing loop.
* **Target Utilization Reserve:** Steady-state Tier-2 execution should operate under 50% CPU capacity limit per core to accommodate system scheduler jitter, multi-channel overhead, and transient background tasks without buffer underflows.
* **OS Timer Resolution & Scheduling Policies:**
  * **High-Resolution Timer:** On Windows, the system requests a 1 ms multimedia timer period via `timeBeginPeriod(1)` (`performance.timer_resolution_ms`, default 1 ms), matched with `timeEndPeriod` on clean shutdown, ensuring sub-millisecond sleep precision across all Python and OS primitives.
  * **Power Throttling Opt-Out:** Background efficiency modes and thread execution speed caps are explicitly disabled on Windows 10/11 using `SetProcessInformation` and `SetThreadInformation` (`PROCESS_POWER_THROTTLING_EXECUTION_SPEED` | `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION`), preventing CPU frequency drops and QoS demotion during minimized background operation (`performance.disable_power_throttling`, default `true`).
  * **Process Priority Class Policy:** The host process executes under `ABOVE_NORMAL_PRIORITY_CLASS` (or `HIGH_PRIORITY_CLASS` if explicitly configured via `performance.process_priority`). The system strictly forbids setting `REALTIME_PRIORITY_CLASS`, as real-time priority preempts essential Windows kernel threads, disk drivers, mouse/keyboard input devices, and system interrupt dispatchers.
  * **CPython GIL Switch Interval:** To minimize lock handover contention between Tier-2 processing threads and auxiliary background workers, the CPython GIL switch interval is tuned to 1.0 ms via `sys.setswitchinterval(0.001)` (`performance.gil_switch_interval_ms`, default 1.0 ms), down from Python's 5.0 ms default.

### 5.1 Strict Platform Policy: Windows 10/11 Focus with Modular Abstraction

* **Primary Platform Focus:** Audix is engineered and tested primarily for 64-bit Windows 10 and Windows 11 environments, utilizing direct Win32 APIs for multimedia timer resolution, MMCSS Pro Audio scheduling, power throttling execution speed opt-out, native `RegisterHotKey` global shortcuts, and WASAPI loopback audio stream capture.
* **Modular Encapsulation for Cross-Platform Portability:** All platform-specific system calls are strictly isolated behind modular abstraction boundaries:
  * `core/rt_sched.py`: Win32 MMCSS and timer period scheduling with graceful no-op fallbacks on non-Windows platforms.
  * `core/device_manager.py` & `core/loopback.py`: PortAudio/WASAPI device catalog management (`AudioDeviceManager`) and WASAPI loopback capture (`LoopbackController`, `LoopbackReference`) with sounddevice fallbacks.
  * `dsp/native_lib.py`: Cross-platform shared library discovery (`.dll`, `.dylib`, `.so`) and architecture validation.
  * `utils/paths.py`: OS-specific application directory resolution (`%APPDATA%`, `~/Library`, `$XDG_CONFIG_HOME`).
  This architecture ensures future POSIX/macOS ports can supply alternative platform backends without modifying core DSP filters or the Tier-2 audio processing loop.

### 5.2 Performance & Adaptive Buffering Configuration Keys

Audix exposes low-level configuration for real-time Windows scheduling, worker concurrency, persistence coalescing, and adaptive jitter buffering under the `performance.*` and `audio.*` namespaces in `config-default.json`:

#### `performance.*` Configuration Keys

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

#### `audio.*` Adaptive Buffering & Resilience Keys

| Key | Default | Allowed Range | Effect |
| --- | --- | --- | --- |
| `audio.adaptive_buffering` | `true` | `boolean` | Enables adaptive output jitter buffering that dynamically adjusts prefill targets upon underrun. |
| `audio.input_backlog_max_frames` | `8` | `2` – `32` | Maximum input boundary queue backlog in frames (~10 ms each) before shedding stale frames down to half capacity. |
| `audio.output_prefill_min_frames` | `2` | `>= 1` | Minimum prefill threshold in frames before the output callback starts emitting audio (nominal low latency target). |
| `audio.output_prefill_max_frames` | `8` | `output_prefill_min_frames` – `32` | Maximum ceiling in frames for the adaptive output prefill target during repeated underruns. |
| `audio.output_trim_headroom_frames` | `4` | `1` – `16` | Allowable queue headroom beyond target prefill before the output callback trims stale frames to prevent latency drift. |
| `audio.adapt_down_after_s` | `30` | `5` – `600` | Duration in seconds of consecutive clean callbacks required before stepping output prefill down by 1 frame. |

---

## 6. Configuration Architecture

* **Layered Merging Strategy:** System initialization merges immutable default settings with persistent user configurations.
* **Runtime Syncing & Debounced Persistence:** Parameter modifications are atomically applied in memory and dispatched to runtime listeners immediately with zero latency. To prevent excessive disk I/O and UI stalls during rapid slider interactions, disk persistence is handled asynchronously on a dedicated `config-persist` background thread with debounced write coalescing:
  * **Debounce Window:** Successive configuration updates reset a trailing debounce timer (`performance.persist_debounce_ms`, default 400 ms, range 0–5000 ms).
  * **Max Delay Cap:** To prevent starvation under continuous input streams (such as automated parameter sweeps), an absolute maximum delay deadline enforces persistence within a fixed window (`performance.persist_max_delay_ms`, default 2000 ms, range debounce–30000 ms).
  * **Lazy Snapshotting:** The configuration snapshot is cloned lazily only when the persistence worker fires rather than on every individual parameter mutation, keeping mutation latency under 2 microseconds.
  * **Flush on Close & Reset Semantics:** Invoking `ConfigManager.close()` immediately flushes any pending debounced configuration changes to disk and cleanly joins the persistence worker. Factory reset commands (`factory_reset()`) bypass the debounce timer, executing immediate asynchronous deletion of `config.json` and any transient temporary files.
* **Factory Resets:** Triggering a factory reset replaces active parameters with default state, resets filter memory arrays, and asynchronously purges persistent configuration stores.
* **Named Configuration Profiles (Presets):** Beyond the single 
  default/override layering above, the configuration layer supports 
  multiple named, persisted profiles (e.g., a "Gaming" profile, a 
  "Broadcasting" profile, a "Work Meetings" profile). Exactly one profile is 
  active at a time. Switching the active profile applies the same 
  Copy-On-Write publication and reset flow described in §4.1–§4.2 as a 
  Factory Reset, but restores the selected profile's values instead of 
  bundled defaults.

### 6.1 Thread-Safe Factory Reset (`ConfigManager.factory_reset()`)

The `ConfigManager.factory_reset()` API in `utils/config.py` performs a complete, non-blocking system reset:
1. **In-Memory Restore:** Instantly restores all settings in memory back to `config-default.json` defaults under `self._lock`.
2. **Asynchronous File Unlink:** Places a `("reset", None)` command onto the persistence queue. The dedicated `config-persist` background thread removes `config.json` and any transient `config.tmp` files without blocking audio callbacks or UI event loops.
3. **Synchronous Observer Notification:** Emits the empty path `""` to notify all registered subscribers (such as `AudioEngine` instances and `DSPPipeline` filters) across all buses so live audio parameters update immediately without latency (only `factory_reset()` emits `""`).
  
---

## 7. DSP Pipeline Extensibility & Filter Specification

### 7.1 Pipeline Topology Rules

The filter sequence is strictly ordered based on signal dependency requirements:
1. **High-Pass Filtering:** Removes sub-audible DC and rumble components prior to adaptive filtering.
2. **Transient Removal & Smart Noise Gate:** Attenuates impulsive transients and gated floor noise on raw capture.
3. **DeepFilterNet (High-Fidelity Complex Spectral Suppression):** Deep complex spectrogram filtering applied prior to recurrent band masking to preserve natural voice harmonics and eliminate non-stationary noise.
4. **RNNoise (Lightweight Recurrent Suppression & VAD):** Auxiliary/lightweight recurrent suppression and robust voice activity detection (VAD).
5. **Impulse Response (IR) Convolution:** Cabinet/room acoustic coloration and spatial shaping.
6. **VST3 Host Filter:** Downstream user VST3 plugin processing.
7. **Dynamics & Shaping:** DeEsser, AGC, Compression, and Limiting apply to the finalized, suppressed audio stream.

### 7.2 AEC Clock Drift Correction Architecture

To resolve clock drift caused by independent capture (ADC) and render (DAC) physical clocks:
* **Asynchronous Estimation Task:** Clock skew estimation is computed periodically in a background worker context over a rolling history buffer of reference and input audio.
* **Real-Time Resampling:** The computed drift ratio is made available to Tier-2 via atomic value updates. Tier-2 applies fractional resampling to the far-end reference buffer in deterministic $O(1)$ time immediately prior to AEC processing.

### 7.3 Abstract Filter Contract & Unified Lifecycle

All DSP nodes must inherit from `BaseFilter` and conform to a standardized interface providing a unified lifecycle state machine and four core operations:

#### 7.3.1 Filter Lifecycle State Machine
Every filter operates under an explicit five-state machine:
* `UNPREPARED`: Initial state before compilation or resource loading.
* `PREPARING`: Background asset loading or JIT kernel compilation in progress on `PrepareExecutor`. The `PrepareExecutor` operates a dedicated background worker pool (`performance.prepare_workers`, default 2, range 1–4) ensuring multi-core compilation of independent filters. Heavy filters are queued with primary-first priority (DeepFilterNet and RNNoise load ahead of secondary filters), and per-filter mutual exclusion guarantees that rapid parameter reconfigurations coalesce into a single in-flight build per filter node rather than spawning redundant duplicate background jobs.
* `READY`: Runtime assets compiled/loaded and published for real-time Tier-2 consumption.
* `FAILED`: Preparation encountered an error. The failure reason is retained in `filter.last_error` and logged; retry requests coalesce with exponential backoff.
* `RELEASED`: Filter and its resources have been permanently torn down.

#### 7.3.2 Concurrency & Single-Writer Ownership Rules
To eliminate locks and race conditions on the Tier-2 audio thread:
* **Single-Writer Variables:** Every cross-thread variable has exactly one writer. The control thread writes `_pending_rt` and increments generation counters (`_cfg_gen`, `_reset_gen`). The Tier-2 audio thread exclusively writes `_rt` and `_reset_seen` lock-free at safe frame boundaries.
* **Generation-Token Preparation:** Reconfiguration increments `_cfg_gen`. Background jobs check generation tokens upon completion, preventing stale in-flight results from overwriting newer configurations.
* **Make-Before-Break Runtime Swapping:** When changing models or parameters requiring new runtimes, the prior runtime continues processing frames until the new runtime is ready, avoiding audio dropouts.
* **Graveyard Destruction Queue:** Native handles and retired runtimes are never freed on the Tier-2 audio thread. The audio thread retires old runtimes to `_graveyard`, which is drained and freed by `PrepareExecutor` or teardown routines off the audio thread.
* **Active Status:** `is_active` evaluates as `enabled and runtime is not None`. DSP pipelines and VAD evaluations strictly query `is_active` rather than raw `enabled` flags.

#### 7.3.3 Core Operations
1. **Process (`process`):** Accepts input frame buffers (and optional reference buffers) and produces processed canonical outputs along with telemetry metrics. When transitioning between bypass and active states mid-stream, executes a 1-frame linear crossfade (§7.4).
2. **Reset (`reset`):** Cross-thread reset coordination using generation counters (`request_reset()` / `_reset_gen`). The audio thread consumes the reset at the next frame boundary, idempotently clearing delay lines, filter taps, history states, and spare native runtimes without allocating memory on Tier-2.
3. **Configure (`configure`):** Template declarative parameter parsing and enabled-edge handling in `BaseFilter`. Consumes updates in $O(1)$ lock-free time outside the audio thread.
4. **Release (`release`):** Releases allocated resources during pipeline teardown, setting state to `RELEASED` and draining retired runtimes.

### 7.3.4 Non-Canonical Window Handling

Some DSP nodes require an internal processing window larger than the 
canonical 480-sample frame (e.g., FFT-based noise suppression, AEC 
frequency-domain processing, pitch-shifting phase vocoders, or IR 
convolution blocks). Such nodes MUST NOT alter the external pipeline 
stride. Instead, they must maintain an internal accumulation/overlap 
buffer that:
* Consumes exactly one canonical 480-sample frame per `process()` call.
* Emits exactly one canonical 480-sample frame per `process()` call, 
  using internally buffered look-ahead/overlap-add as needed.
* Owns and reports any additional latency introduced by internal 
  windowing via a `filter.latency_samples` property, so the engine can 
  account for total pipeline delay.

### 7.4 DSP Node Certification Requirements

A DSP module is approved for integration into the Audix framework only if it satisfies the following criteria:
* Zero dynamic memory allocations during steady-state processing inside `process()`.
* Fully lock-free operation during parameter updates and state updates.
* Execution within optimized/compiled native execution contexts free of runtime interpreter blocking.
* **Bit-Exact Pass-Through Verification in Bypass State:** When disabled or in steady-state bypass (`not is_active`), the filter node must perform a bit-exact identity pass-through of IEEE 754 floating-point samples (via direct buffer pointer swap or zero-copy buffer transfer) without applying numerical arithmetic transformations that could introduce floating-point noise or FMA drift.
* **Bypass <-> Active One-Frame Crossfade:** When transitioning between bypass and active states (either Bypass → Active upon becoming ready/enabled, or Active → Bypass upon disable), `BaseFilter` performs a 1-frame (canonical 480-sample) linear crossfade between dry and wet buffers using pre-allocated scratch memory. This guarantees zero audio clicks or phase discontinuities while preserving zero memory allocations on Tier-2.
* **Chain transitions:** Removal behaves like disable: departing filters stay in the chain for exactly one processed frame, marked as retiring, so they undergo the standard one-frame linear crossfade to bit-exact bypass. The control thread publishes an immutable per-engine plan via lock-free reference swap. The Tier-2 audio thread commits transitional chains at the top of a processing iteration so that all channel pipelines switch together synchronously without skew. After exactly one canonical frame is processed by all channels, the Tier-2 thread commits the final chain.
* **Native Kernel Pre-loading & Warm-up Semantics:** Any native processing kernels (compiled C/C++ routines such as `audix_dsp.dll`) provide an idempotent preparation routine (`warm_up()`). `warm_up()` verifies/loads native library bindings off the real-time thread and immediately marks the filter `READY`, ensuring synchronous determinism in test suites and offline validation. Post warm-up, all filter internal state variables remain clean and pristine.
* **Lazy Prepare Strategy (`is_prewarm = False`):** All filter nodes default to `is_prewarm = False`. During pipeline assembly (§11 step 3), `DSPPipeline.prepare()` prepares only currently enabled filters in the active chain. Both lightweight filters (native C99 kernels in `audix_dsp.dll`) and heavy filters (neural models such as DeepFilterNet and RNNoise, IR convolution assets, and VST3 plugins) prepare lazily upon feature enablement (`enabled = True`) off the real-time audio thread via `PrepareExecutor`.
* **Third-Party Plugin Nodes (VST3, etc.):** External plugin formats are integrated as ordinary filter nodes conforming to the same contract (§7.3) — Audix calls them synchronously within the pipeline like any other node. Loader routines prime third-party plugins with silent blocks prior to publication to eliminate first-frame allocation latency.

### 7.5 Impulse Response (IR) Convolution Architecture & Lifecycle Contract

IR convolution (`dsp/filters/ir_convolution.py`) provides cabinet/room acoustic emulation using JUCE-backed convolution via `pedalboard`. Every loaded IR file is its own independent, first-class `IRConvolutionFilter` instance with its own instance ID (`ir_convolution:<uuid>`), its own lifecycle state (`UNPREPARED → PREPARING → READY/FAILED → RELEASED`), its own enabled/bypass state, its own UI card, and its own position in `dsp.chain`. To ensure deterministic behaviour in the real-time pipeline, it obeys strict calibration, thread ownership, storage, and observability rules:

* **Wet-Path Unit-Energy Normalisation & Gain Calibration:**
  JUCE normalises loaded impulse responses to arbitrary internal bounds, discarding input amplitude and attenuating unit Dirac impulses by exactly −18.06 dB (gain 0.125). To deliver industry-standard behaviour (where `mix=1.0` preserves nominal acoustic level without unintended 18 dB attenuation):
  * **Multi-Channel Calibration Probe:** Upon loading an IR off the audio thread, a separate temporary probe instance feeds a unit impulse across all pipeline channels (`self.channels`) in an optimized single-block evaluation (`reset=False`). The root-mean-square energy across channels is computed in `float64`: $E_{\text{rms}} = \sqrt{\frac{1}{C} \sum_{c=1}^C \|y_c\|_2^2}$. The wet compensation gain is $g_{\text{wet}} = 1.0 / \max(E_{\text{rms}}, 10^{-8})$. This preserves the natural stereo imaging balance (e.g. asymmetrical acoustic panning) while normalizing total multi-channel energy to unity. Gains are cached across identical audio channels and mtimes to eliminate redundant calibration when configuring multi-channel pipeline instances.
  * **Linear Dry/Wet Blend:** Blending follows standard linear law: for $mix \ge 1.0$, $y = g_{\text{wet}} \cdot y_{\text{conv}}$; for $0 < mix < 1.0$, $y = (1 - mix) \cdot x_{\text{dry}} + (mix \cdot g_{\text{wet}}) \cdot y_{\text{conv}}$.
  * **Bit-Exact Bypass Endpoints:** When disabled, when no IR is loaded, or when $mix \le 0.0$, the filter executes a bit-exact pass-through copy of the input buffer without invoking the plugin or floating-point arithmetic. Standard 1-frame crossfade is executed on enable/disable transitions.
  * **Dynamic Range Protection:** Convolved wet signals may exhibit peak excursions higher than the dry signal. To preserve architectural modularity, `IRConvolutionFilter` does not embed an internal limiter; peak protection is provided by the downstream `SoftLimiter` at the pipeline terminus.

* **Thread Ownership & State Publication:**
  * **Audio Thread Exclusivity:** The real-time audio thread exclusively owns mutable scratch and output arrays (`_dry_buffer`, `_plugin_input`, `_blend_scratch`, `_conv_output`).
  * **Non-Real-Time Load & Calibration:** File reading, audio validation, probe calibration, and pedalboard wrapper instantiation occur entirely off the audio thread in `_build_runtime()` on `PrepareExecutor`.
  * **RT-Safe Scalar Updates:** Changing `mix` or `gain_db` does NOT rebuild the runtime; they are scalar parameters updated atomically on the filter instance and picked up lock-free by Tier-2. Only changing `ir_file` initiates a make-before-break runtime preparation.
  * **Audio-Thread Reset Consumption:** The audio thread checks `_reset_gen != _reset_seen` at the top of `process()`. If set, it updates `_reset_seen`, invokes pedalboard plugin reset, and zeroes internal buffers locally on the audio thread before processing the frame. `reset()` on the control thread only signals `request_reset()` to prevent race conditions with background publications. When transitioning from `mix <= 0.0` (bypassed) to `mix > 0.0`, a reset is automatically requested to purge any stale convolution history.
  * **Real-Time Memory Profile:** Audix code allocates zero heap memory during steady-state `process()` calls. (Pedalboard's internal C++ wrapper allocates per-block output arrays; this is isolated to the library boundary).

* **Storage Architecture & Path Resolution:**
  * **Bundled Profiles Directory:** `<repo>/assets/ir_profiles` (development) or `<sys._MEIPASS>/assets/ir_profiles` (frozen bundle). Strictly read-only and side-effect free; directory querying never creates files or directories.
  * **User Profiles Directory:** `%APPDATA%/Audix/ir_profiles` (Windows) or `~/.config/Audix/ir_profiles` (POSIX). Dedicated user storage that persists custom IR files across application runs and installer upgrades.
  * **Resolution Precedence:** Given an IR identifier or path, resolution evaluates:
    1. Direct absolute filesystem path if the file exists.
    2. Exact filename in the user profiles directory.
    3. Exact filename in the bundled profiles directory (or relative path to `<repo>`).
    4. Case-insensitive stem matching (user directory prioritized over bundled directory).
  * Bare filenames are never resolved relative to the process CWD. Built-in profiles cannot be renamed or deleted from the UI.

* **Observable Failure Reporting & Fault Isolation:**
  * **Standard Lifecycle States:** Failures during IR file validation or loading transition the filter to `FilterState.FAILED` with diagnostic information recorded in `filter.last_error`.
  * **Pre-Load Validation & Deduplication:** Files are validated off the audio thread against corrupt headers, zero audio frames, NaN/Inf samples, zero energy ($L_2 < 10^{-8}$), or excessive duration ($> 10.0$ s). Invalid files transition the filter to `FilterState.FAILED` with bit-exact dry bypass.
  * **Audio-Thread Fault Isolation:** If an internal JUCE or pedalboard error occurs during real-time processing, the audio thread catches the exception, engages bit-exact dry fallback, and triggers rate-limited warning logs (at most once every 5.0 seconds) to prevent console flooding or audio dropout. Transient errors automatically clear upon the next successful frame.


---

## 8. Multi-Bus Routing & Endpoint Architecture

The Audix multi-bus architecture partitions audio capture, digital signal processing, and render endpoints into independent, fully isolated audio routes.

### 8.1 Per-Bus Configuration Schema & Domain Isolation

All bus-specific configuration lives strictly and exclusively under the `buses.<bus_id>.*` namespace:
* `buses.<bus_id>.name`: Human-readable bus identifier (e.g., "Primary Bus", "Discord Route").
* `buses.<bus_id>.active_preset`: Name of the persisted profile currently active for this bus.
* `buses.<bus_id>.device`: Hardware bindings `{saved_input_name, saved_output_name}`.
* `buses.<bus_id>.dsp`: Signal processing pipeline configuration, including:
  * `chain`: Ordered list of filter IDs executed sequentially within Tier-2. Contains static filter IDs (e.g., `highpass`, `rnnoise`) and dynamic multi-instance IDs (e.g., `vst3:<uuid>`, `ir_convolution:<uuid>`).
  * **Canonical Nested Filter Enablers:** All filter bypass states are governed by `dsp.<filter_id>.enabled` for static filters (e.g. `dsp.highpass.enabled`, `dsp.rnnoise.enabled`, `dsp.deepfilter.enabled`, `dsp.webrtc_aec.enabled`).
  * **Multi-Instance Filters Container (`instances`):** Dynamic multi-instance filters store typed instance configs uniformly under `dsp.instances.<instance_id>` (e.g. `{"type": "vst3", "path": ..., "enabled": bool, "dry_wet": float, "parameters": dict}` or `{"type": "ir_convolution", "ir_file": ..., "enabled": bool, "mix": float, "gain_db": float}`).
  * **AEC Loopback Reference Device:** `dsp.webrtc_aec.reference_device` specifies the physical or virtual render endpoint for WASAPI loopback capture.
  * VAD settings: `vad_gate_enabled`, `vad_threshold`.
* `buses.<bus_id>.engine`: Audio transport parameters `{raw_input_gain, input_gain, output_gain, force_mono}`.

**Global Key Boundaries:**
* **Removed Legacy Sections:** The legacy top-level `dsp` configuration block, `device.saved_input_name`, `device.saved_output_name`, and global `engine.raw_input_gain`/`input_gain`/`output_gain`/`force_mono` values have been removed.
* **Global Parameters:** The global namespace retains only system-wide parameters:
  * `engine.mic_muted`: Global master mute affecting all buses simultaneously.
  * `engine.*_min/*_max/*_step`: Universal slider and gain boundary constraints.
  * `device.host_api_name`, `device.loopback_device_index`: Global driver interfaces.
  * `sidetone.*`: Sidetone configuration and device binding.
  * `background_audio.*`: Auxiliary inputs mixer (`media_player` and `app_audio` source enables and volumes, master mix volume, monitor stream, ducking envelope parameters, and target bus selection).
  * `audio.*`: System audio engine constraints (`target_rate`, `frame_ms`, queue capacities).
  * `active_bus`: UI presentation focus selection only; it never alters audio processing, downmixing, or copies data between buses.

### 8.2 One AudioEngine Per Bus

* **Strict 1:1 Mapping:** Exactly one `AudioEngine` instance is created per active bus. Each engine operates an independent Tier-2 processing loop (`audio-core-<bus_id>`) driven by its dedicated hardware/virtual input callback.
* **Pipeline Ownership:** An engine builds and owns exclusively its own channel pipelines (`buses.<bus_id>.dsp`), accumulators, and resamplers. It responds strictly to configuration paths matching `buses.<bus_id>.*` and the minimal set of global keys (`engine.mic_muted`, `device.loopback_device_index`, `sidetone.source_bus`).
* **Lifecycle Isolation:** Creating (`config.add_bus`) or deleting (`config.delete_bus` followed by `engine.stop()`) a bus never terminates or interrupts Tier-2 processing workers on other running buses.

### 8.3 Scoped Notification Protocol

To preserve real-time predictability and prevent inter-bus cross-talk, configuration observers adhere to a strict notification protocol:
* **Empty Path (`""`):** The full snapshot path `""` is emitted exclusively by `factory_reset()`.
* **Narrowest Path Publication:** All individual parameter mutations emit the narrowest possible key path (for example, `buses.bus_2.dsp.chain` or `buses.bus_1.engine.input_gain`).
* **Structural Bus Events:** Adding or removing buses emits explicit structural events: `bus.added`, `bus.deleted`, and `active_bus`.
* **Zero Cross-Talk:** Engines ignore updates targeting foreign buses in $O(1)$ time, eliminating redundant pipeline invalidations or lock-free resets.

### 8.4 Master Mute & Independent Gain Ramping

* **Master Mute (`engine.mic_muted`):** Toggling master mute atomically zeroes microphone gain across all active buses simultaneously, without pausing background audio playback or interfering with sidetone pipelines.
* **Bus-Local Gain Ramping:** Modifying `raw_input_gain`, `input_gain`, or `output_gain` on a bus applies a smooth linear ramp across canonical frames strictly within that bus's engine, leaving all other active buses untouched.

### 8.5 Auxiliary Audio Mixer, Broadcast Ring with Multi-Clock Fractional Readers & Duckers

* **Multi-Source Mixer Unit:** The auxiliary background audio package (`core/auxiliary/`, orchestrated by `BackgroundAudioController` in `core/auxiliary/controller.py` with ducking in `core/auxiliary/ducking.py` and monitor output in `core/auxiliary/media_monitor.py`) manages independent audio sources adhering to the `AudioSource` protocol (`core/auxiliary/audio_source.py`):
  * **File Audio Source (`core/auxiliary/file_source.py`):** File-based media player (`FileAudioSource`, `PlaylistItem`, `LoadedTrackAudio`, `RepeatMode`) managing playlist items, chunked audio loading, seeking, repeat modes (`OFF`, `ALL`, `ONE`), and shuffle.
  * **Multi-Application App Audio Source (`core/auxiliary/app_source.py`, `core/auxiliary/process_discovery.py`):** Windows 10 (2004+) / Windows 11 WASAPI process loopback capture powered by `proc-tap`, capturing multiple applications simultaneously with independent per-app volume and enable toggles under a group master. Uses COM-safe `pycaw` and `psutil` off-thread in `core/auxiliary/process_discovery.py` (`AudioProcessInfo`, `enumerate_audio_processes`, `find_root_process`) for session enumeration, resolves root PIDs (topmost ancestor sharing the executable name) to capture the entire process tree across Chromium/Electron child processes, and guards against system-wide loopback fallback. Internally manages one `AppCaptureChannel` per application, each equipped with its own bounded SPSC queue, frame accumulator, `GainRamp`, and lifecycle state. Channels are registered in a Copy-On-Write dictionary allowing lock-free summation on Tier-2 without steady-state allocations or per-frame OS queries (`psutil.pid_exists` eliminated from pull path). One channel's underrun is fully isolated and does not affect other active streams. Dedicated background lifecycle worker manages start/stop/reconnect off both the UI and mixer threads.
* **Zero-Allocation Summation & Linear Volume Ramping:** The mixer thread (`bg-audio-mixer`) pulls one canonical 480-sample frame from each enabled source, applies per-source linear volume ramping across the frame (`GainRamp`) to eliminate zipper artifacts, cleanses non-finite samples (`np.nan_to_num`), sums them into a pre-allocated scratch buffer, and pushes the mixed frame into `BroadcastRing`. Disabled sources cost zero CPU and release hardware capture streams lazily.
* **Shared Broadcast Ring Buffer:** A single shared `BroadcastRing` (`core/broadcast_ring.py`) holds unscaled, raw decoded audio on a contiguous timeline addressed by monotonic absolute frame indices (`write_pos`). Only the producer thread (`bg-audio-mixer`) writes into the ring.
* **Consumption-Paced Producer with Wall-Clock Fallback:** When targeted bus consumers are active (DEMAND mode), the producer keeps a fixed lead (`_TARGET_LAG_FRAMES + 1`) ahead of the fastest reader. When no bus is consuming (IDLE mode), the producer falls back to wall-clock pacing to advance the playlist playhead in real time.
* **Atomic Epoch Swapping:** Track transitions and seek requests atomically swap an immutable `RingEpoch(generation, base_pos, track_origin)` reference on the ring. Readers detecting an epoch mismatch resynchronize their fractional read heads to the new epoch origin without gap or artifact.
* **Independent Fractional Readers & Proportional Drift Control:** Each bus voice acts as an independent reader owning its own fractional cursor (`read_pos`) and pre-allocated scratch buffers. Voices execute 4-point Catmull-Rom cubic interpolation with proportional drift control (adjusting step within +/-0.2%), locking across hardware clock drift without skips, dropouts, or high-frequency attenuation.
* **Isolated Auto-Duckers & Per-Voice Volume Ramping:** Global volume and auto-ducking ramps are applied per-voice on the Tier-2 audio thread inside `mix_into()`. The shared ring buffer strictly retains unscaled audio; monitor listeners receive scaled copies. Each bus voice owns an independent `AutoDucker` sidechained to its own microphone frame.

### 8.6 Single Sidetone Source Bus

* **Dedicated Sidetone Tap:** Sidetone monitoring (`core/sidetone.py`) taps canonical post-mix audio frames from exactly one user-configured bus (`sidetone.source_bus`, default `"bus_1"`).
* **Isolated Monitoring Worker:** Captured frames are pushed non-blocking via SPSC queue to a dedicated sidetone output worker thread, ensuring downstream output buffer underruns, latency spikes, or device disconnects cannot stall the primary Tier-2 processing loop.

### 8.7 Per-Bus Independent VST3 & Multi-Instance DSP Nodes

* **Independent Plugin Instances:** Every loaded VST3 plugin and IR profile is an independent `BaseFilter` node with its own instance ID (`vst3:<uuid>`, `ir_convolution:<uuid>`), lifecycle state, position in `dsp.chain`, and UI card.
* **Service-Based VST3 Manager:** `VST3Manager` acts as a service providing plugin path discovery/validation, off-thread instantiation with JUCE main-thread runner constraints, channel cloning, parameter snapshotting, and native editor GUI lifecycle. It does not own an ordered rack, master bypass, or mutate chains.
* **Isolated Channel Pipelines:** Multi-channel buses instantiate independent plugin instances per channel, cloned from canonical instance state (via parameter snapshot or `raw_state`), preventing cross-channel or cross-bus memory contention.

### 8.8 Channel Downmixing & Output Backpressure

* **Channel Downmixing:** Non-matching physical channel counts are converted to canonical formats using standardized downmix matrices prior to pipeline ingestion.
* **Isolated Multi-Channel Processing:** Multi-channel layouts maintain independent filter state instances per channel to preserve adaptive filter parameters and gain tracking.
* **Output Bus Backpressure Isolation:** Each destination output queue manages localized backpressure. Overflow on a stalled output device drops frames locally, isolating other active output destinations and the core audio pipeline from blocking stalls.

---

## 9. Telemetry & Presentation Observer Architecture

* **Decoupled Telemetry Metrics:** Tier-2 computes basic per-frame instantaneous metrics (e.g., peak amplitude and RMS energy) and posts them to lock-free single-slot mailboxes upon frame completion.
* **Offloaded Signal Processing for UI:** Continuous temporal envelope processing, decay ballistics (e.g., peak-hold decay curves), and clipping hold timers are strictly computed within presentation/UI polling loops on the UI thread.
* **Zero Backpressure:** Telemetry mechanisms are non-blocking; an unresponsive or minimized UI exerts zero performance impact on audio processing.

---

## 10. Dependency Management & Execution Environment

* **Runtime Self-Containment:** All required external computational libraries, compiled binary kernels, or specialized DSP modules must be bundled or linked statically/managed cleanly within the deployment environment to ensure deterministic execution without relying on unmanaged host system dependencies.
* **Isolated Processing Handles:** Multi-channel or multi-stream contexts must maintain isolated instances of signal processing state objects to prevent cross-channel memory contamination.
* **Deterministic Fail-Fast Initialization:** Dependencies required by 
  a feature the user has explicitly enabled must be resolved and 
  validated before that feature becomes active; if resolution fails, 
  the application must abort with a structured error rather than 
  silently entering an unverified fallback mode. Dependencies for 
  optional, disabled-by-default features (e.g., AI noise-suppression 
  models, VST3 hosting, IR convolution assets, sidetone monitoring streams)
  must be resolved lazily, only at the moment the user enables the
  corresponding feature — their absence must never prevent application
  startup or affect unrelated pipeline stages.

---

## 11. Application Lifecycle Roadmap

1. **Initialization:** Load default and user configuration layers; validate formatting constraints.
2. **Hardware Discovery:** Query system audio driver capabilities and available channels.
3. **Pipeline Construction & Lazy Preparation:** Allocate SPSC boundary queues, resamplers, and canonical processing buffers. Construct DSP pipelines via `DSPPipeline.create_standard()` outside the real-time audio thread prior to stream activation. With `is_prewarm = False` across all filter nodes, filter compilation and asset loading are deferred until feature enablement, maintaining minimal startup overhead.
4. **Engine Launch:** Spawn Tier-2 processing worker, background estimation tasks, and memory cleanup tasks. Audio engine start and stop lifecycles are decoupled from the presentation layer and managed asynchronously off the UI thread via `EngineLifecycle` on a dedicated `engine-lifecycle` thread, serializing transitions and preventing GUI stalls during hardware stream initialization.
5. **Stream Activation:** Connect Tier-1 driver callbacks to boundary queues.
6. **Active Processing Loop:** Tier-2 processes frames driven by audio clock availability while UI polls engine status asynchronously.
7. **Graceful Shutdown:** Deactivate Tier-1 audio streams, drain and join Tier-2 processing loops, flush background workers, execute component teardown routines, and commit configuration states.

### 11.1 Runtime Device Recovery (Reconnection)

Beyond the linear startup/shutdown lifecycle above, an active input or 
output device may become unavailable during Stream Activation (step 5) 
or the Active Processing Loop (step 6). Device connectivity is governed 
by an explicit per-endpoint state machine, independent of the Tier-2 
processing loop:

`Connected → Lost (stream error/disconnect detected) → Reconnecting 
(periodic retry against the configured device) → Connected 
(resumed) | Failed (retries exhausted, user notified)`

* **Input Device Recovery (`core/device_monitor.py`):** Runs on a dedicated daemon monitor thread. Failure detection combines PortAudio's public `finished_callback` registration with secondary `stream.active`/`stream.closed` polling and immediate wake-ups triggered by `AudioDeviceManager` hotplug detection. Upon failure, the monitor enters `Lost` followed by `Reconnecting`, retrying the configured hardware endpoint without blocking Tier-1 callbacks or the Tier-2 processing loop. On reconnection, `engine.replace_input_stream()` activates the replacement stream and executes a coordinated accumulator and filter reset per §4.1, recovering engine state cleanly.
* **Deterministic Reconnection (No Backup Device Claims):** Automatic device hopping or fallback claims to secondary devices have been strictly and completely eliminated from the architecture. If a configured audio interface is unplugged or enters an error state, the system preserves the user's explicit endpoint configuration and attempts clean reconnection exclusively to that endpoint, preventing unintended audio rerouting.
* **Dynamic System Watch Hotplug & Session Signals:** Hardware device arrivals, removals, default endpoint switches, and application audio session creations detected by `core/system_watch/` notify registered subscribers via immutable `ChangeSet` diffs. In the presentation layer, `SystemWatchBridge` translates background updates into queued Qt signals (`devices_changed`, `sessions_changed`) to dynamically repopulate UI dropdowns and reconcile capture channels without requiring application restarts or blocking real-time threads.
* **AEC Reference Loopback Wiring:** For Acoustic Echo Cancellation (`webrtc_aec`), the far-end reference is captured directly from the designated render hardware via `LoopbackController` and `LoopbackReference` in `core/loopback.py` using Windows WASAPI loopback capture, avoiding virtual cable latency or routing contention.

---

## 12. Testing Invariant & Policy

* **Scope of Automated Tests:** Automated tests strictly verify backend, DSP, audio routing, mathematical signal filters, gain ramping, thread concurrency invariants, data integrity, as well as UI controllers (EngineController), thread bridges (VST3Bridge, ConfigBridge), theme token integrity, and parameter input transformations.
* **Exclusion of Volatile UI Layout & Pixel Tests:** Testing presentation widgets, PyQt layouts, static text, or cosmetic pixel states with unit tests is excluded by architectural policy to prevent brittle tests on frequently evolving UI designs. Presentation appearance is verified through manual inspection, while all underlying controllers, bridges, data bindings, and protocols are verified by automated tests.
* **Production Code Independence (§1.4):** Production modules must never introduce test-compatibility shims, private forwarding properties, legacy aliases, or test-only hooks; tests must adapt to the production public API or be rewritten/deleted.

---

## 13. Configuration Invariants & Single Source of Truth

* **Single Source of Truth for Defaults:** Default configuration values are owned strictly and exclusively by `config-default.json`. Ad-hoc fallback defaults scattered across presentation (UI) modules or signal processing callers are strictly prohibited.
* **Deterministic Configuration Resolution:** `ConfigManager.get()` and `ConfigBridge.get()` resolve configuration parameters from active runtime state, backed deterministically by `config-default.json`. Callers query keys directly without specifying local default fallbacks.
* **Fail-Fast / Strict Schema Contract:** Querying undefined configuration keys that do not exist in `config-default.json` or active settings triggers a diagnostic warning to rapidly expose typos or schema discrepancies during development, preventing silent bug masking.

---

## 14. Centralized System Watch Architecture (`core/system_watch`)

### 14.1 Architectural Design & Guarantees
Audix consolidates all hardware endpoint and application audio session monitoring into a unified, Qt-free package (`core/system_watch/`). The service replaces fragmented per-feature polling threads with a single demand-driven monitoring engine:

* **Observable Snapshot + Generic Diff:** Watchers implement `Watcher[T]` with a unique key and `snapshot() -> Mapping[str, T]` returning immutable mappings of stable string IDs to frozen dataclass items. A pure diffing engine computes `ChangeSet[T]` (added, removed, updated, current) on each snapshot.
* **OS Wake Hints as Accelerators, Polling as Safety Net:** Platform-specific listeners capture OS events (Windows Core Audio `IMMNotificationClient` for hardware endpoints and `IAudioSessionNotification` for application sessions) on a dedicated Multi-Threaded Apartment (MTA) COM thread (`system-watch-windows-hints`). Wake hints call `service.request_refresh(key)` to trigger accelerated re-snapshots; system correctness never relies on hints alone, as demand-driven background polling serves as the resilient safety net.
* **Burst Coalescing & Debouncing:** High-frequency OS notification bursts (e.g. multiple endpoint notifications when a USB headset is connected or default device is switched) are debounced and coalesced into a single scheduled refresh.
* **Demand-Driven Polling:** A watcher is scheduled and polled if and only if it has at least one active subscriber. When the subscriber count drops to zero, polling pauses automatically.
* **Fault Isolation & Exponential Backoff:** Watchers execute in isolation on the scheduler thread. If a watcher encounters an OS or hardware error, it backs off exponentially (doubling each failure up to 30.0s) with rate-limited warning logs, preventing CPU saturation while keeping other watchers unaffected.
* **Subscriber Exception Isolation:** Exceptions thrown by individual subscriber callbacks are caught, logged, and isolated so they never prevent delivery to subsequent subscribers or disrupt the scheduler.
* **Replay Support:** Calling `subscribe(key, callback, replay=True)` delivers the current cached snapshot immediately via a synthesised `ChangeSet`, allowing newly mounted UI widgets or domain controllers to sync immediately upon binding.

### 14.2 PortAudio Caching & Device List Synchronization Policy
PortAudio caches hardware endpoint configurations upon library initialization (`Pa_Initialize`). Calling `sd._terminate()` and `sd._initialize()` while audio streams are open crashes active streams. Furthermore, acquiring audio locks on the UI thread causes application freezes. Audix enforces a clean, decoupled synchronization policy:

1. **Strict Stream Ownership Model:**
   - `AudioDeviceManager` maintains a registry of all open streams (`_open_streams`).
   - Streams are registered upon creation before `start()`, and are unregistered strictly after `stop_and_close()` finishes.
   - Re-initialization is refused whenever any stream is open (`open_streams_count > 0`).

2. **Re-Initialization Policy:**
   - Watcher snapshot polls **never** re-initialize PortAudio. Snapshot polls query Windows Core Audio directly via COM without touching PortAudio re-init, and skip resolving PortAudio indices for endpoints whose state != "active".
   - Re-initialization is only allowed when zero streams are open and device re-scan is requested.

3. **Immutable Device Catalog & Lock-Free UI:**
   - `AudioDeviceManager` maintains an atomic, immutable `DeviceCatalog` (host APIs, device list, clean inputs/outputs, and default indices) refreshed in the background (`refresh_device_catalog()`).
   - UI widgets read device metadata lock-free from `get_cached_catalog()` and never acquire audio locks or call `sd.*` directly on the UI thread.

4. **COM Lifetime & Multi-Threaded Apartment (MTA):**
   - COM is initialized once per thread as MTA (`comtypes.CoInitializeEx(COINIT_MULTITHREADED)`) via `core.system_watch.platform.com.init_mta_com()`.
   - Idempotent and tolerates `RPC_E_CHANGED_MODE` without error.
   - Never calls `CoUninitialize()` per poll, avoiding dangling pointer releases. `Pa_Initialize` is never executed on STA threads.

5. **Process Loopback App Audio Lifecycle:**
   - Single clean closure: never uses `stop_and_close()` on `proctap.ProcessAudioCapture` objects because `close()` already invokes `stop()`.
   - Desired-state reconciliation per app: coalesces rapid toggles and serializes state transitions on a dedicated per-channel worker thread.
   - SPSC Generation Counter: the lifecycle thread only advances `_generation`; the mixer thread consumer in `pull_and_mix()` alone resets the accumulator and drops stale generation frames, strictly preserving zero-allocation Tier-1 guarantees.

### 14.3 How to Add a New Watcher in 4 Steps
The system watch architecture is designed for trivial extensibility without modifying existing watchers:

1. **Define the Frozen Dataclass Item:**
   In `core/system_watch/models.py`, declare a frozen dataclass representing an observed entity:
   ```python
   @dataclass(frozen=True)
   class NetworkInterfaceItem:
       id: str
       name: str
       is_up: bool
   ```

2. **Implement the `Watcher` Subclass:**
   Create a new module in `core/system_watch/watchers/` subclassing `Watcher[T]`:
   ```python
   class NetworkInterfacesWatcher(Watcher[NetworkInterfaceItem]):
       @property
       def key(self) -> str:
           return "network_interfaces"

       @property
       def base_poll_interval(self) -> float:
           return 5.0

       def snapshot(self) -> Mapping[str, NetworkInterfaceItem]:
           # Blocking OS queries permitted; runs off UI/audio threads
           return {iface.id: iface for iface in query_interfaces()}
   ```

3. **Register in Composition Root (`main.py`):**
   ```python
   system_watch.register_watcher(NetworkInterfacesWatcher())
   ```

4. **(Optional) Add OS Wake Hints & UI Signals:**
   If the OS provides event notifications for this domain, register a listener in `core/system_watch/platform/` calling `service.request_refresh("network_interfaces")`. In `ui/system_watch_bridge.py`, add a Qt signal and query helper if UI binding is needed:
   ```python
   # In SystemWatchBridge
   interfaces_changed = pyqtSignal(object)
   ```







---

## 15. Extended Subsystems: Routing Matrix, Auto-Calibrate & Voiceprint Isolation

### 15.1 Per-Source × Per-Bus Routing Matrix (`core/routing.py`, `ui/widgets/routing_matrix.py`)

Audix replaces legacy shared-mix `target_buses` broadcasting with a unified, session-only **Per-Source × Per-Bus Routing Matrix** (`AudioRoutingMatrix`) owned by `AppContext`:

* **Per-Source `BroadcastRing` Isolation:** Every auxiliary source (`media_player`, each active `app:<app_id>`) publishes unscaled canonical frames to its own `BroadcastRing`. Microphone sources (`mic:<bus_id>`) remain direct zero-copy in-place on their own bus (`get_self_mic_cell`) with zero added latency, and publish post-DSP / pre-aux-mix frames to their `BroadcastRing` only when `has_external_routes()` is true — preventing digital feedback loops mathematically.
* **Lock-Free COW Tier-2 Mixing:** Each destination maintains an immutable `_DestPlan` tuple of `_RouteTap` readers (`RingReader` with 4-point Catmull-Rom interpolation + proportional drift control, per-cell `GainRamp`, and optional bus-local `DuckingProcessor`). `mix_into_bus()` and `render_monitor_frame()` execute with zero steady-state allocations and zero blocking locks.
* **Lazy Capture & Clean Config:** Unrouted application channels remain lazily idle (`is_source_routed_anywhere`). Dynamic per-session routes live strictly in memory (never written to `config.json`), while cell defaults and volume bounds live exclusively in `config-default.json` under `routing_matrix.*`.

### 15.2 Auto-Calibrate Wizard (`dsp/calibration.py`, `core/calibration_session.py`, `ui/widgets/calibration_wizard.py`)

* **Pure-NumPy Acoustic Analysis (`dsp/calibration.py`):** Profiles room silence (RMS, 90th-percentile noise floor, 50/60 Hz mains hum, low-end rumble, transient clicks), active speech (RMS, peak, clipping, SNR, 5–8 kHz sibilance, crest factor), and optional room decay (Schroeder EDT/RT60 proxy) to emit a clamped, canonically ordered `CalibrationPlan`.
* **Zero-Overhead Live Tap & Standalone Capture (`core/calibration_session.py`):** When the target bus engine is running, `AudioEngine.attach_calibration_tap()` feeds a pre-allocated lock-free SPSC `CalibrationTap` immediately prior to raw input gain and DSP; when stopped, a temporary `InputStream` is registered with `AudioDeviceManager` per §14.2. All durations are configured in `config-default.json` under `calibration.*` (`silence_duration_s`, `speech_duration_s`, `room_duration_s`).

### 15.3 Voice Isolation (`dsp/filters/voice_isolation/`, `ui/widgets/filter_cards/voice_isolation_card.py`)

* **Single-Pass Voiceprint Enrollment:** A single recording (`enrollment_duration_s: 3.0` s) stored atomically in `%APPDATA%/Audix/voiceprints/<name>/` (`utils.paths.user_voiceprints_dir()`) saves the 3.0 s 16 kHz reference clip.
* **Filter Node (`is_prewarm = False`):**
  * **`VoiceIsolationTSEFilter` (`voice_isolation_tse`, `Voice Isolation — TSE`, `assets/models/voice_isolation/`):** Runs stateful streaming Target Speaker Extraction (`enroll/enroll*.onnx` + `chunk_*.onnx`) with non-canonical 48 kHz ↔ 16 kHz chunk accumulation per §7.3.4, reporting `latency_samples`.
* **Lazy & Fail-Fast:** `onnxruntime` is imported lazily; missing profiles, models, or runtime dependencies transition strictly to `FilterState.FAILED` with bit-exact bypass and off-thread `_graveyard` cleanup.
