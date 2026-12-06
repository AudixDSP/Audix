"""DSP contracts, filters, and processing pipeline."""

from __future__ import annotations

import os
import sys

# Ensure Numba JIT cache directory is in a user-writable location when running in frozen/bundled mode
if getattr(sys, "frozen", False) and "NUMBA_CACHE_DIR" not in os.environ:
    from utils.paths import ensure_dir, numba_cache_dir

    try:
        cache_dir = ensure_dir(numba_cache_dir())
        os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)
    except OSError:
        # Boundary: If numba cache dir setup fails, numba falls back to its internal temp cache location
        pass
