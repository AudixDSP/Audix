"""Concrete DSP filter card widgets for the rack UI."""

from .agc_card import AGCCard
from .compressor_card import CompressorCard
from .deepfilter_card import DeepFilterCard
from .deesser_card import DeEsserCard
from .highpass_card import HighPassCard
from .ir_convolution_card import IRConvolutionCard
from .limiter_card import LimiterCard
from .noise_gate_card import NoiseGateCard
from .rnnoise_card import RNNoiseCard
from .transient_removal_card import TransientRemovalCard
from .vst3_card import VST3Card
from .webrtc_aec_card import WebRTCAECCard
from .webrtc_agc_card import WebRTCAGCCard
from .webrtc_ns_card import WebRTCNSCard

__all__ = [
    "HighPassCard",
    "WebRTCAECCard",
    "TransientRemovalCard",
    "NoiseGateCard",
    "WebRTCNSCard",
    "DeepFilterCard",
    "RNNoiseCard",
    "IRConvolutionCard",
    "VST3Card",
    "DeEsserCard",
    "AGCCard",
    "WebRTCAGCCard",
    "CompressorCard",
    "LimiterCard",
]
