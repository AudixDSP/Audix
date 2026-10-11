"""Concrete DSP filter implementations."""

from .rnnoise import RNNoiseFilter
from .agc import AutoGainControl
from .compressor import Compressor
from .deesser import DeEsser
from .highpass import HighPassFilter
from .limiter import SoftLimiter
from .noise_gate import SmartNoiseGate
from .transient_removal import TransientRemoval
from .vst3_host import VST3HostFilter, VST3PluginInstance
from .ir_convolution import IRConvolutionFilter

__all__ = [
    "RNNoiseFilter",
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
]
