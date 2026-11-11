"""Concrete DSP filter implementations."""

from .rnnoise import RNNoiseFilter, discover_models as discover_rnnoise_models
from .agc import AutoGainControl
from .compressor import Compressor
from .deepfilter import DeepFilterNet, discover_models as discover_deepfilter_models
from .deesser import DeEsser
from .highpass import HighPassFilter
from .limiter import SoftLimiter
from .noise_gate import SmartNoiseGate
from .transient_removal import TransientRemoval
from .vst3 import VST3Filter, VST3Manager
from .ir_convolution import IRConvolutionFilter
from .webrtc_aec import WebRTCAECFilter
from .webrtc_ns import WebRTCNoiseSuppressionFilter
from .webrtc_agc import WebRTCAGCFilter

__all__ = [
    "RNNoiseFilter",
    "discover_rnnoise_models",
    "DeepFilterNet",
    "discover_deepfilter_models",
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

