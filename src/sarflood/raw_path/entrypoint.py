"""Helpers shared by the Raw path scripts (run_raw_path.py, run_inference_products.py)."""

import resource
import sys
from pathlib import Path


def find_safe_dir(root: Path, product_id: str) -> Path:
    """The download names a SAFE folder by product ID plus a unique suffix."""
    matches = sorted(root.glob(f"{product_id}*.SAFE"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {product_id}*.SAFE in {root}, found {len(matches)}")
    return matches[0]


def peak_memory_gib() -> float:
    """ru_maxrss is KiB on Linux and bytes on macOS."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**30 if sys.platform == "darwin" else 2**20)
