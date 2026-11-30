"""Centralized Canonical DSP Filter Registry and Acoustic Ordering.

Defines the single source of truth for the complete collection of DSP filters,
their canonical acoustic engineering ranks, metadata, categories, configuration keys,
and filter class associations.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dsp.base_filter import BaseFilter
from dsp.filters import (
    AutoGainControl,
    Compressor,
    DeepFilterNet,
    DeEsser,
    HighPassFilter,
    IRConvolutionFilter,
    RNNoiseFilter,
    SmartNoiseGate,
    SoftLimiter,
    TransientRemoval,
    VoiceIsolationTSEFilter,
    VST3Filter,
    WebRTCAECFilter,
    WebRTCAGCFilter,
    WebRTCNoiseSuppressionFilter,
)


@dataclass(frozen=True)
class FilterSpec:
    """Canonical specification for an Audix DSP filter node."""

    filter_id: str
    category: str
    enable_key_rel: str
    filter_cls: type
    canonical_rank: int = 0
    is_multi_instance: bool = False
    factory: Callable[..., BaseFilter] | None = None

    def create(
        self,
        frame_samples: int,
        channels: int,
        sample_rate: int,
        settings: dict[str, Any],
        filter_key: str | None = None,
        channel_idx: int = 0,
        vst3_manager: Any | None = None,
    ) -> BaseFilter:
        """Instantiate the filter dynamically using the uniform factory specification."""
        if self.factory is not None:
            return self.factory(
                frame_samples=frame_samples,
                channels=channels,
                sample_rate=sample_rate,
                settings=settings,
                filter_key=filter_key,
                channel_idx=channel_idx,
                vst3_manager=vst3_manager,
            )
        fid = filter_key or self.filter_id
        if self.filter_id == "vst3":
            return self.filter_cls(
                frame_samples=frame_samples,
                channels=channels,
                sample_rate=sample_rate,
                settings=settings,
                filter_key=fid,
                channel=channel_idx,
                vst3_manager=vst3_manager,
            )
        elif self.filter_id == "ir_convolution":
            return self.filter_cls(
                frame_samples=frame_samples,
                channels=channels,
                sample_rate=sample_rate,
                settings=settings,
                filter_key=fid,
            )
        else:
            return self.filter_cls(
                frame_samples=frame_samples,
                channels=channels,
                sample_rate=sample_rate,
                settings=settings,
            )

    create_filter = create


def _build_filter_factory(filter_id: str, filter_cls: type) -> Callable[..., BaseFilter]:
    """Build a uniform factory callable matching the canonical factory specification."""
    if filter_id == "vst3":
        return lambda frame_samples, channels, sample_rate, settings, filter_key=None, channel_idx=0, vst3_manager=None, **_kw: filter_cls(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings=settings,
            filter_key=filter_key or "vst3",
            channel=channel_idx,
            vst3_manager=vst3_manager,
        )
    elif filter_id == "ir_convolution":
        return lambda frame_samples, channels, sample_rate, settings, filter_key=None, channel_idx=0, vst3_manager=None, **_kw: filter_cls(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings=settings,
            filter_key=filter_key or "ir_convolution",
        )
    else:
        return lambda frame_samples, channels, sample_rate, settings, filter_key=None, channel_idx=0, vst3_manager=None, **_kw: filter_cls(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings=settings,
        )


# Canonical audio engineering sequence (from rank 0 to N).
# Inserting a new filter anywhere in this sequence automatically updates canonical
# ranks and sorting across the entire application via enumerate.
_RAW_SPECS: tuple[tuple[str, str, type, bool], ...] = (
    ("highpass", "Cleanup & EQ", HighPassFilter, False),
    ("webrtc_aec", "Cleanup & EQ", WebRTCAECFilter, False),
    ("transient_removal", "Clicks & Transients", TransientRemoval, False),
    ("noise_gate", "Noise Suppression", SmartNoiseGate, False),
    ("webrtc_ns", "Noise Suppression", WebRTCNoiseSuppressionFilter, False),
    ("deepfilter", "Noise Suppression", DeepFilterNet, False),
    ("rnnoise", "Noise Suppression", RNNoiseFilter, False),
    ("voice_isolation_tse", "Noise Suppression", VoiceIsolationTSEFilter, False),
    ("ir_convolution", "Effects & Plugins", IRConvolutionFilter, True),
    ("vst3", "Effects & Plugins", VST3Filter, True),
    ("deesser", "Dynamics & Leveling", DeEsser, False),
    ("agc", "Dynamics & Leveling", AutoGainControl, False),
    ("webrtc_agc", "Dynamics & Leveling", WebRTCAGCFilter, False),
    ("compressor", "Dynamics & Leveling", Compressor, False),
    ("limiter", "Dynamics & Leveling", SoftLimiter, False),
)

CANONICAL_FILTER_SPECS: tuple[FilterSpec, ...] = tuple(
    FilterSpec(
        filter_id=fid,
        category=cat,
        enable_key_rel=f"{fid}.enabled",
        filter_cls=fcls,
        canonical_rank=idx,
        is_multi_instance=multi,
        factory=_build_filter_factory(fid, fcls),
    )
    for idx, (fid, cat, fcls, multi) in enumerate(_RAW_SPECS)
)

FILTER_REGISTRY: dict[str, FilterSpec] = {s.filter_id: s for s in CANONICAL_FILTER_SPECS}
CANONICAL_RANKS: dict[str, int] = {s.filter_id: s.canonical_rank for s in CANONICAL_FILTER_SPECS}
CANONICAL_ORDER: list[str] = [s.filter_id for s in CANONICAL_FILTER_SPECS if not s.is_multi_instance]


def make_instance_id(filter_type: str, instance_uuid: str | None = None) -> str:
    """Generate a unique multi-instance filter ID: <type>:<uuid>."""
    uid = instance_uuid if instance_uuid is not None else uuid.uuid4().hex[:8]
    return f"{filter_type}:{uid}"


def parse_instance_id(filter_id: str) -> tuple[str, str | None]:
    """Parse a filter ID into (filter_type, instance_uuid). Returns (filter_id, None) for static IDs."""
    if ":" in filter_id:
        ftype, _, uid = filter_id.partition(":")
        return ftype, uid
    return filter_id, None


def is_instance_id(filter_id: str) -> bool:
    """Return True if filter_id is a multi-instance identifier of the form <type>:<uuid>."""
    return ":" in filter_id


def get_filter_type(filter_id: str) -> str:
    """Extract the filter type from either a static ID or an instance ID."""
    return filter_id.partition(":")[0]


def get_filter_spec(filter_id: str) -> FilterSpec | None:
    """Retrieve the FilterSpec for a given static ID or instance ID, or None if unknown."""
    ftype = get_filter_type(filter_id)
    return FILTER_REGISTRY.get(ftype)


def sanitize_chain(chain: list[str]) -> list[str]:
    """Sanitize filter chain:
    - Dedupe by full id, preserving order.
    - Validate type part against FILTER_REGISTRY.
    - Ensure multi-instance types are instance ids (<type>:<uuid>).
    - Ensure static types match the canonical singleton id exactly.
    - Disallow legacy singleton ids ('vst3', 'ir_convolution').
    """
    seen: set[str] = set()
    result: list[str] = []
    for fid in chain:
        if not isinstance(fid, str) or not fid:
            continue
        ftype = get_filter_type(fid)
        spec = FILTER_REGISTRY.get(ftype)
        if spec is None or fid in seen:
            continue
        if spec.is_multi_instance:
            if not is_instance_id(fid):
                continue
        else:
            if fid != spec.filter_id:
                continue
        seen.add(fid)
        result.append(fid)
    return result


def sort_chain_canonical(chain: list[str]) -> list[str]:
    """Sort a list of filter IDs according to their canonical rank.

    Filters of the same type maintain their relative order stably.
    Filters not recognized by the registry are preserved stably at the end.
    """
    return sorted(chain, key=lambda fid: CANONICAL_RANKS.get(get_filter_type(fid), 9999))


def is_canonical_order(chain: list[str]) -> bool:
    """Check if the given list of filter IDs is already in canonical rank order."""
    return chain == sort_chain_canonical(chain)


def get_specs_by_category() -> dict[str, list[FilterSpec]]:
    """Group registered FilterSpecs by category preserving canonical order."""
    grouped: dict[str, list[FilterSpec]] = {}
    for spec in CANONICAL_FILTER_SPECS:
        grouped.setdefault(spec.category, []).append(spec)
    return grouped
