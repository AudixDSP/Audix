"""DSP contracts, filters, and processing pipeline."""
import os
import sys

# Ensure Numba JIT cache directory is in a user-writable location when running in frozen/bundled mode
if getattr(sys, "frozen", False) and "NUMBA_CACHE_DIR" not in os.environ:
    from utils.config import user_config_path
    cache_dir = user_config_path("Audix").parent / "numba_cache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)
    except Exception:
        pass
