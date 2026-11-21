"""Canonical audio processing constants shared across core, dsp, and utils."""

from __future__ import annotations

CANONICAL_SAMPLE_RATE: int = 48_000
CANONICAL_FRAME_MS: int = 10
CANONICAL_FRAME_SAMPLES: int = CANONICAL_SAMPLE_RATE * CANONICAL_FRAME_MS // 1000
DB_EPSILON: float = 1e-12
