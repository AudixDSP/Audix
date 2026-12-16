# Audix

Low-latency, real-time audio DSP middleware and studio control panel for **Windows 10/11 (64-bit)**, built with Python 3.13, PyQt6, and native C/C++ audio libraries.

Audix routes physical and virtual microphones through independent per-bus DSP chains, hosts VST3 plugins and Impulse Response (IR) convolutions, mixes application audio and local media playback, and runs WebRTC echo cancellation with direct WASAPI loopback capture.

---

## Key Features

- **Multi-Bus Real-Time Engine:** Independent audio buses (`buses.<bus_id>.*`), each running its own Tier-2 processing thread (`audio-core-<bus_id>`) on canonical **48.0 kHz / 32-bit float / 480-sample (10 ms)** frames with zero-allocation audio callbacks and lock-free SPSC queues.
- **Native & Neural DSP Pipeline:** Modular per-bus chain featuring High-Pass Filter, WebRTC AEC (with WASAPI loopback far-end reference and clock-drift compensation), WebRTC NS & AGC, Transient Removal, Smart Noise Gate, RNNoise, DeepFilterNet3, Voice Isolation (Target Speaker Extraction / VoxLock with single-pass voiceprint enrollment), De-Esser, RMS Compressor, Auto Gain Control (AGC), Soft Limiter, plus multi-instance IR Convolution and VST3 plugin nodes. Core scalar/dynamics kernels execute in native C99 via `audix_dsp.dll`.
- **On-Demand AI Model & Storage Manager:** Heavy AI model packs (`DeepFilterNet3`, `Voice Isolation (VoxLock)`) are not bundled inside the Windows installer. Download, cancel, verify (SHA-256), and manage models and user data (`%APPDATA%\Audix\models\`, `vst3\`, `ir_profiles\`, `voiceprints\`, `logs\`) directly from **Settings → Resources** or inline on filter cards, with in-use bus deletion guards.
- **Auxiliary Mixer & Per-Source × Per-Bus Routing Matrix:** Combines a multi-format Media Player (playlist, seeking, repeat/shuffle) and live multi-application WASAPI process loopback capture (`proc-tap` with Chromium/Electron process-tree resolution), routed independently per bus via `BroadcastRing`, per-bus ducking, and dedicated sidetone monitoring.
- **Deterministic Hardware Recovery & System Watch:** Monitors Core Audio endpoints (`IMMNotificationClient`) and WASAPI audio sessions (`IAudioSessionNotification`) via `core/system_watch/` without blocking audio streams, reconnecting strictly to configured devices without silent fallback hopping.
- **Windows Integration & Accessibility:** MMCSS Pro Audio thread scheduling, 1 ms multimedia timer resolution, power-throttling opt-out, native Win32 global hotkeys (`RegisterHotKey`), Auto-Calibrate wizard, Dark/Light tokenized QSS themes, keyboard navigation, NVDA screen-reader announcements, presets, and delta `config.json` persistence in `%APPDATA%\Audix\`.

---

## Installation

1. Download **`Audix-Setup.exe`** and **`SHA256SUMS.txt`** from [GitHub Releases](https://github.com/AudixDSP/Audix/releases).
2. Verify the installer checksum in PowerShell before running it:
   ```powershell
   Get-FileHash .\Audix-Setup.exe -Algorithm SHA256
   Get-Content .\SHA256SUMS.txt
   ```
3. Run `Audix-Setup.exe`:
   - Installs per-user by default (`PrivilegesRequired=lowest`) with an optional prompt to install for all users.
   - Creates a Start Menu shortcut and an optional Desktop shortcut.
   - User configuration, presets, voiceprints, and downloaded AI models are stored in `%APPDATA%\Audix\` and preserved across upgrades.
4. Launch Audix and download optional AI models when needed via **Settings → Resources** or the inline **Download** control on the DeepFilterNet / Voice Isolation cards.

---

## Building & Packaging

To reproduce the release bundle and installer locally:

1. Fetch only the 4 prebuilt native DLLs (`rnnoise.dll`, `df.dll`, `webrtc_audio_processing.dll`, `audix_dsp.dll`) from `deps-manifest.json`, skipping heavy AI model archives:
   ```powershell
   python scripts/fetch_deps.py --libs-only
   python scripts/fetch_deps.py --check --libs-only
   ```
2. Install build dependencies in a clean virtual environment:
   ```powershell
   pip install -r requirements/build.txt
   ```
3. Build the PyInstaller `onedir` bundle (`audix.spec` → `dist\Audix\Audix.exe`):
   ```powershell
   python scripts/build.py
   ```
4. Build both the PyInstaller bundle and the Inno Setup 6 installer (`installer\audix.iss` → `dist\installer\Audix-Setup.exe`, requires `ISCC.exe` on `PATH` or standard Inno Setup 6 install paths):
   ```powershell
   python scripts/build.py --installer
   # Or specify an explicit version:
   python scripts/build.py --installer --version 1.0.0
   ```

### Automated Release Workflow

[`.github/workflows/release.yml`](./.github/workflows/release.yml) runs on `v*` tag pushes and manual `workflow_dispatch` triggers on `windows-latest`:
- Fetches and verifies native DLLs with `scripts/fetch_deps.py --libs-only`.
- Runs the quality gate (`ruff`, `basedpyright`, `lint-imports`, `vulture`, `pytest`) inside an isolated `.venv-test`.
- Builds `Audix-Setup.exe` inside a clean `.venv-build` (`requirements/base.txt` + `requirements/build.txt` only).
- Performs a silent install, 5-second launch smoke test, and clean uninstall in a temporary directory.
- Generates `SHA256SUMS.txt`, uploads workflow artifacts, and publishes a GitHub Release on `v*` tags.

---

## Development & Quality Checks

### Prerequisites

- **Python 3.13 (x64)** on Windows 10/11

### Local Setup & Run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/dev.txt

# Download prebuilt native DLLs and AI model packs listed in deps-manifest.json
.\.venv\Scripts\python.exe scripts/fetch_deps.py
.\.venv\Scripts\python.exe scripts/fetch_deps.py --check

# Launch Audix
.\.venv\Scripts\python.exe main.py
```

### Quality Gate & Tests

Run all static checks, architectural boundary checks, dead-code checks, and unit/integration tests:

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\basedpyright.exe
.\.venv\Scripts\lint-imports.exe
.\.venv\Scripts\vulture.exe
.\.venv\Scripts\pytest.exe
```

---

## Repository Structure

```text
Audix/
├── .github/workflows/release.yml    # Automated CI gate, installer build & GitHub Release
├── assets/icons/                    # App icon & SVG brand logo
├── bin/win_x64/                     # Prebuilt native DLLs (via scripts/fetch_deps.py)
├── core/                            # Audio engines, routing matrix, auxiliary mixer, system_watch & resource manager
├── docs/
│   ├── architecture/ARCHITECTURE.md # System invariants, concurrency contracts & config tables
│   └── c_api/                       # C headers for audix_dsp, DeepFilterNet, RNNoise & WebRTC APM
├── dsp/                             # 48 kHz / 480-sample DSP pipeline, C99 bindings & filter nodes
├── installer/audix.iss              # Inno Setup 6 installer script
├── requirements/                    # base.txt, build.txt, dev.txt
├── scripts/                         # fetch_deps.py (dependency fetcher) & build.py (PyInstaller/Inno runner)
├── tests/                           # Backend, DSP, routing, concurrency & bridge tests
├── ui/                              # PyQt6 presentation layer, bridges, QSS themes & filter cards
├── utils/                           # Config, delta persistence, presets, paths, resamplers & logging
├── audix.spec                       # PyInstaller onedir specification
├── config-default.json              # Single source of truth for default configuration
├── deps-manifest.json               # Pinned URLs & checksums for native DLLs & AI models
├── LICENSE                          # GNU General Public License v3.0
├── main.py                          # Application composition root
├── pyproject.toml                   # Ruff, basedpyright, import-linter, vulture & pytest config
└── THIRD_PARTY_NOTICES.md           # Third-party dependency & model notices
```

---

## Architecture Documentation

For architectural invariants, two-tier threading contracts, lock-free memory reclamation, `BroadcastRing` / `SystemWatch` (`ChangeSet`) internals, `ConfigManager.factory_reset()` behavior, `performance.*` / `audio.*` configuration tables, and the testing policy, see [ARCHITECTURE.md](./docs/architecture/ARCHITECTURE.md).

---

## License

Audix is licensed under the **GNU General Public License v3.0 (GNU GPLv3)** — see [LICENSE](./LICENSE).  
Third-party runtime dependencies, native libraries, and AI model notices are documented in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
