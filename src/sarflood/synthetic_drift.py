"""A Scene with its backscatter shifted by a fixed dB offset: input drift made on purpose.

Used once to fire the drift alert end to end. The shift is named in the Scene's
`processing_chain_version`, so its rows can be told apart from real Scenes.
"""

from pathlib import Path

import numpy as np
import rasterio

from sarflood.scene import GEE_PROCESSING_CHAIN, PROCESSING_CHAIN_TAG


def write_shifted_scene(source: Path, target: Path, offset_db: float) -> Path:
    """Copy `source` to `target` with `offset_db` added to every band; no data stays NaN."""
    with rasterio.open(source) as dataset:
        db = dataset.read(masked=True).astype(np.float32).filled(np.nan)
        profile = {**dataset.profile, "dtype": "float32", "nodata": np.nan}
        chain = dataset.tags().get(PROCESSING_CHAIN_TAG, GEE_PROCESSING_CHAIN)
    with rasterio.open(target, "w", **profile) as dataset:
        dataset.write(db + np.float32(offset_db))
        dataset.update_tags(**{PROCESSING_CHAIN_TAG: f"{chain}+shift{offset_db}dB"})
    return target
