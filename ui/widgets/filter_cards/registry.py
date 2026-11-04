"""UI Filter Card Registry.

Maps canonical filter IDs to their concrete UI card widgets.
"""
from __future__ import annotations

from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.filter_cards.agc_card import AGCCard
from ui.widgets.filter_cards.compressor_card import CompressorCard
from ui.widgets.filter_cards.deesser_card import DeEsserCard
from ui.widgets.filter_cards.deepfilter_card import DeepFilterCard
from ui.widgets.filter_cards.highpass_card import HighPassCard
from ui.widgets.filter_cards.ir_convolution_card import IRConvolutionCard
from ui.widgets.filter_cards.limiter_card import LimiterCard
from ui.widgets.filter_cards.noise_gate_card import NoiseGateCard
from ui.widgets.filter_cards.rnnoise_card import RNNoiseCard
from ui.widgets.filter_cards.transient_removal_card import TransientRemovalCard
from ui.widgets.filter_cards.vst3_card import VST3Card
from ui.widgets.filter_cards.webrtc_aec_card import WebRTCAECCard
from ui.widgets.filter_cards.webrtc_agc_card import WebRTCAGCCard
from ui.widgets.filter_cards.webrtc_ns_card import WebRTCNSCard
from ui.widgets.filter_cards.webrtc_transient_card import WebRTCTransientCard

CARD_CLASSES: dict[str, type[BaseFilterCard]] = {
    "highpass": HighPassCard,
    "webrtc_aec": WebRTCAECCard,
    "transient_removal": TransientRemovalCard,
    "webrtc_transient": WebRTCTransientCard,
    "noise_gate": NoiseGateCard,
    "webrtc_ns": WebRTCNSCard,
    "deepfilter": DeepFilterCard,
    "rnnoise": RNNoiseCard,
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
