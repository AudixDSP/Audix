"""Centralized Canonical DSP Filter Registry and Acoustic Ordering.

Defines the single source of truth for the complete collection of DSP filters,
their canonical acoustic engineering ranks, metadata, categories, configuration keys,
and UI/backend class associations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dsp.filters import (
    AGCFilter,
    CompressorFilter,
    DeEsserFilter,
    DeepFilterNetFilter,
    HighPassFilter,
    IRConvolutionFilter,
    LimiterFilter,
    NoiseGateFilter,
    RNNoiseFilter,
    TransientRemovalFilter,
    VST3HostFilter,
    WebRTCAECFilter,
    WebRTCAGCFilter,
    WebRTCNSFilter,
    WebRTCTransientFilter,
)
from ui.widgets.filter_cards import (
    AGCCard,
    CompressorCard,
    DeEsserCard,
    DeepFilterCard,
    HighPassCard,
    IRConvolutionCard,
    LimiterCard,
    NoiseGateCard,
    RNNoiseCard,
    TransientRemovalCard,
    VST3HostCard,
    WebRTCAECCard,
    WebRTCAGCCard,
    WebRTCNSCard,
    WebRTCTransientCard,
)


@dataclass(frozen=True)
class FilterSpec:
    """Canonical specification for an Audix DSP filter node and its UI card."""

    filter_id: str
    category: str
    enable_key_rel: str
    filter_cls: type
    card_cls: type
    canonical_rank: int = 0


# Canonical audio engineering sequence (from rank 0 to N).
# Inserting a new filter anywhere in this sequence automatically updates canonical
# ranks and sorting across the entire application via enumerate.
_RAW_SPECS: tuple[tuple[str, str, str, type, type], ...] = (
    ("highpass", "Cleanup & EQ", "highpass.enabled", HighPassFilter, HighPassCard),
    ("webrtc_aec", "Cleanup & EQ", "webrtc_aec.enabled", WebRTCAECFilter, WebRTCAECCard),
    ("transient_removal", "Clicks & Transients", "transient_removal.enabled", TransientRemovalFilter, TransientRemovalCard),
    ("webrtc_transient", "Clicks & Transients", "webrtc_transient.enabled", WebRTCTransientFilter, WebRTCTransientCard),
    ("noise_gate", "Noise Suppression", "noise_gate.enabled", NoiseGateFilter, NoiseGateCard),
    ("webrtc_ns", "Noise Suppression", "webrtc_ns.enabled", WebRTCNSFilter, WebRTCNSCard),
    ("deepfilter", "Noise Suppression", "deepfilter_enabled", DeepFilterNetFilter, DeepFilterCard),
    ("rnnoise", "Noise Suppression", "rnnoise_enabled", RNNoiseFilter, RNNoiseCard),
    ("ir_convolution", "Effects & Plugins", "ir_convolution.enabled", IRConvolutionFilter, IRConvolutionCard),
    ("vst3", "Effects & Plugins", "vst3.enabled", VST3HostFilter, VST3HostCard),
    ("deesser", "Dynamics & Leveling", "deesser.enabled", DeEsserFilter, DeEsserCard),
    ("agc", "Dynamics & Leveling", "agc.enabled", AGCFilter, AGCCard),
    ("webrtc_agc", "Dynamics & Leveling", "webrtc_agc.enabled", WebRTCAGCFilter, WebRTCAGCCard),
    ("compressor", "Dynamics & Leveling", "compressor.enabled", CompressorFilter, CompressorCard),
    ("limiter", "Dynamics & Leveling", "limiter.enabled", LimiterFilter, LimiterCard),
)

CANONICAL_FILTER_SPECS: tuple[FilterSpec, ...] = tuple(
    FilterSpec(
        filter_id=fid,
        category=cat,
        enable_key_rel=ek,
        filter_cls=fcls,
        card_cls=ccls,
        canonical_rank=idx,
    )
    for idx, (fid, cat, ek, fcls, ccls) in enumerate(_RAW_SPECS)
)

FILTER_REGISTRY: dict[str, FilterSpec] = {s.filter_id: s for s in CANONICAL_FILTER_SPECS}
CANONICAL_RANKS: dict[str, int] = {s.filter_id: s.canonical_rank for s in CANONICAL_FILTER_SPECS}
CANONICAL_ORDER: list[str] = [s.filter_id for s in CANONICAL_FILTER_SPECS]


def get_filter_spec(filter_id: str) -> FilterSpec | None:
    """Retrieve the FilterSpec for a given filter_id, or None if unknown."""
    return FILTER_REGISTRY.get(filter_id)


def sort_chain_canonical(chain: list[str]) -> list[str]:
    """Sort a list of filter IDs according to their canonical rank.

    Filters not recognized by the registry are preserved stably at the end of the chain.
    """
    return sorted(chain, key=lambda fid: CANONICAL_RANKS.get(fid, 9999))


def is_canonical_order(chain: list[str]) -> bool:
    """Check if the given list of filter IDs is already in canonical rank order."""
    return chain == sort_chain_canonical(chain)


def get_specs_by_category() -> dict[str, list[FilterSpec]]:
    """Group registered FilterSpecs by category preserving canonical order."""
    grouped: dict[str, list[FilterSpec]] = {}
    for spec in CANONICAL_FILTER_SPECS:
        grouped.setdefault(spec.category, []).append(spec)
    return grouped
