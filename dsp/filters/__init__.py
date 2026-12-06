"""Concrete DSP filter implementations."""

from .agc import AutoGainControl
from .compressor import Compressor
from .deepfilter import DeepFilterNet
from .deesser import DeEsser
from .highpass import HighPassFilter
from .ir_convolution import IRConvolutionFilter
from .limiter import SoftLimiter
from .noise_gate import SmartNoiseGate
from .rnnoise import RNNoiseFilter
from .transient_removal import TransientRemoval
from .voice_isolation import VoiceIsolationTSEFilter
from .vst3 import VST3Filter, VST3Manager
from .webrtc import WebRTCAECFilter, WebRTCAGCFilter, WebRTCNoiseSuppressionFilter

__all__ = [
    "RNNoiseFilter",
    "VoiceIsolationTSEFilter",
    "DeepFilterNet",
    "HighPassFilter",
    "TransientRemoval",
    "SmartNoiseGate",
    "IRConvolutionFilter",
    "DeEsser",
    "Compressor",
    "AutoGainControl",
    "SoftLimiter",
    "VST3Filter",
    "VST3Manager",
    "WebRTCAECFilter",
    "WebRTCNoiseSuppressionFilter",
    "WebRTCAGCFilter",
]
