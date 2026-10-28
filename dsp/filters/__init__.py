"""Concrete DSP filter implementations."""

from .rnnoise import RNNoiseFilter
from .agc import AutoGainControl
from .compressor import Compressor
from .deepfilter import DeepFilterNet, discover_models as discover_deepfilter_models
from .deesser import DeEsser
from .highpass import HighPassFilter
from .limiter import SoftLimiter
from .noise_gate import SmartNoiseGate
from .transient_removal import TransientRemoval
from .vst3_host import VST3HostFilter, VST3PluginInstance
from .ir_convolution import IRConvolutionFilter
from .webrtc_aec import WebRTCAECFilter
from .webrtc_ns import WebRTCNoiseSuppressionFilter
from .webrtc_agc import WebRTCAGCFilter
from .webrtc_transient import WebRTCTransientFilter

__all__ = [
    "RNNoiseFilter",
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
    "VST3HostFilter",
    "VST3PluginInstance",
    "WebRTCAECFilter",
    "WebRTCNoiseSuppressionFilter",
    "WebRTCAGCFilter",
    "WebRTCTransientFilter",
]

