"""Concrete DSP filter card widgets for the rack UI."""

from __future__ import annotations

from ui.widgets.filter_cards.deepfilter_card import DeepFilterCard
from ui.widgets.filter_cards.deesser_card import DeEsserCard
from ui.widgets.filter_cards.ir_convolution_card import IRConvolutionCard
from ui.widgets.filter_cards.rnnoise_card import RNNoiseCard
from ui.widgets.filter_cards.standard_cards import (
    AGCCard,
    CompressorCard,
    HighPassCard,
    LimiterCard,
    NoiseGateCard,
    TransientRemovalCard,
)
from ui.widgets.filter_cards.voice_isolation_card import VoiceIsolationTSECard
from ui.widgets.filter_cards.vst3_card import VST3Card
from ui.widgets.filter_cards.webrtc_aec_card import WebRTCAECCard
from ui.widgets.filter_cards.webrtc_agc_card import WebRTCAGCCard
from ui.widgets.filter_cards.webrtc_ns_card import WebRTCNSCard

__all__ = [
    "AGCCard",
    "CompressorCard",
    "DeepFilterCard",
    "DeEsserCard",
    "HighPassCard",
    "IRConvolutionCard",
    "LimiterCard",
    "NoiseGateCard",
    "RNNoiseCard",
    "TransientRemovalCard",
    "VoiceIsolationTSECard",
    "VST3Card",
    "WebRTCAECCard",
    "WebRTCAGCCard",
    "WebRTCNSCard",
]
