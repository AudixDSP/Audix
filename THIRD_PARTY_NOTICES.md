# Third-Party Notices

Audix is licensed under the **GNU General Public License v3.0** ([LICENSE](./LICENSE)).  
Below are the main native DSP libraries, AI models, and core frameworks bundled with or fetched by Audix that carry separate license or attribution notices.

## Native DSP Libraries & AI Models

| Component | Upstream | License |
| --- | --- | --- |
| **RNNoise** (`rnnoise.dll`) | [xiph/rnnoise](https://github.com/xiph/rnnoise) | `BSD-3-Clause` |
| **DeepFilterNet** (`df.dll`, `DeepFilterNet3*.tar.gz`) | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | `MIT OR Apache-2.0` |
| **WebRTC APM** (`webrtc_audio_processing.dll`) | [sonora](https://github.com/dignifiedquire/sonora) / WebRTC APM | `BSD-3-Clause` |
| **VoxLock Voice Isolation Models** (`*.onnx`) | [arbazsiddiqui/voxlock](https://huggingface.co/arbazsiddiqui/voxlock) | `Apache-2.0` |
| **Audix DSP Kernels** (`audix_dsp.dll`) | [AudixDSP/dsp-kernels-builder](https://github.com/AudixDSP/dsp-kernels-builder) | `MIT` |

## Core Application & Inference Frameworks

| Component | License | Role |
| --- | --- | --- |
| **PyQt6** (`Qt6`) | `GPL-3.0-only` (`LGPL-3.0`) | Desktop GUI framework |
| **Pedalboard** (`JUCE`) | `GPL-3.0` | VST3 hosting & IR convolution engine |
| **ONNX Runtime** | `MIT` | Neural network inference runtime (VoxLock) |

## Required Upstream Notice — VoxLock (`Apache-2.0`)

```text
VoxLock
Copyright 2026 Arbaz Siddiqui

The VoxLock model weights are fine-tuned from the REAL-TSE tfmap_context_causal_100 baseline checkpoint, trained by
Ke Zhang and released through the REAL-TSE WeSep project (https://github.com/REAL-TSE/wesep-real-tse). Ke Zhang has
confirmed that the inference code he wrote and the parameters he trained are available under Apache-2.0. This
notice is attribution only and does not imply endorsement by the REAL-TSE organizers.
```
