"""UI Filter Card Registry.

Maps canonical filter IDs to their concrete UI card widgets.
"""

from __future__ import annotations

from ui.widgets.base_filter_card import BaseFilterCard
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

CARD_CLASSES: dict[str, type[BaseFilterCard]] = {
    "highpass": HighPassCard,
    "webrtc_aec": WebRTCAECCard,
    "transient_removal": TransientRemovalCard,
    "noise_gate": NoiseGateCard,
    "webrtc_ns": WebRTCNSCard,
    "deepfilter": DeepFilterCard,
    "rnnoise": RNNoiseCard,
    "voice_isolation_tse": VoiceIsolationTSECard,
    "ir_convolution": IRConvolutionCard,
    "vst3": VST3Card,
    "deesser": DeEsserCard,
    "agc": AGCCard,
    "webrtc_agc": WebRTCAGCCard,
    "compressor": CompressorCard,
    "limiter": LimiterCard,
}


def get_card_class(filter_id: str) -> type[BaseFilterCard] | None:
    """Retrieve UI card class for a given static filter_id or instance ID, or None if unknown."""
    filter_type = filter_id.partition(":")[0]
    return CARD_CLASSES.get(filter_type)
