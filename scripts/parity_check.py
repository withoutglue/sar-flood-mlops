"""Parity check: each parity Chip's Raw path Scene against the GEE Chip, on the Chip's grid.

    python scripts/parity_check.py --scene-dir "$SARFLOOD_SCENE_DIR/parity" \
        --out-dir "$SARFLOOD_SCENE_DIR/parity/check"

Scenes are the files scripts/run_raw_path.py --chip writes (`<chip>_<product>.tif`). Chips are
read from the public Sen1Floods11 bucket unless --chip-root points at a local copy. Writes
`parity.json`, a difference GeoTIFF (Scene − Chip, dB) per Chip and a PNG quicklook per Chip and
polarisation. Prints one row per Chip and polarisation; exits 1 if any Chip fails.
"""

import argparse
import json
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import rasterio
import yaml
from affine import Affine
from rasterio.errors import NotGeoreferencedWarning

from sarflood.data.chip_catalog import HAND_LABELED_DIR, S1_SUFFIX
from sarflood.ingest.sen1floods11 import PUBLIC_BASE, VERSION_PREFIX
from sarflood.preprocess.chips import CHANNELS
from sarflood.raw_path.parity import (
    MAX_MEDIAN_ABS_DIFF_DB,
    ChipParity,
    DbRaster,
    compare_on_chip_grid,
)
from sarflood.scene import EXPECTED_EPSG, read_scene

PARITY_CONFIG = Path("configs/parity_products.yaml")
CHIP_URL_ROOT = f"{PUBLIC_BASE}{VERSION_PREFIX}"
QUICKLOOK_RANGE_DB = 3.0  # colour scale of the difference PNGs: −3 dB blue … +3 dB red


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = [check_chip(chip, args) for chip in parity_chips(args.parity)]
    (args.out_dir / "parity.json").write_text(json.dumps(results, indent=2))
    print_table(results)
    passed = all(result["passed"] for result in results)
    print(f"Parity check {'PASSED' if passed else 'FAILED'}: "
          f"median |Δ| < {MAX_MEDIAN_ABS_DIFF_DB} dB per polarisation on every Chip")  # fmt: skip
    return 0 if passed else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parity", type=Path, default=PARITY_CONFIG)
    parser.add_argument("--chip-root", help="Sen1Floods11 root (default: the public bucket)")
    return parser.parse_args()


def parity_chips(config: Path) -> list[dict]:
    return yaml.safe_load(config.read_text())["chips"]


def check_chip(chip: dict, args: argparse.Namespace) -> dict:
    chip_id = chip["chip_id"]
    product_id = chip["products"][0]["product_id"]
    scene = read_scene(args.scene_dir / f"{chip_id}_{product_id}.tif")
    gee_chip = read_gee_chip(chip_id, args.chip_root or CHIP_URL_ROOT)
    parity = compare_on_chip_grid(DbRaster(scene.read(), scene.transform), gee_chip)
    write_difference_maps(parity.difference_db, gee_chip.transform, args.out_dir / chip_id)
    return result_row(chip, parity, scene.processing_chain_version)


def read_gee_chip(chip_id: str, root: str) -> DbRaster:
    location = f"{root.rstrip('/')}/{HAND_LABELED_DIR}/S1Hand/{chip_id}{S1_SUFFIX}"
    with rasterio.open(location) as dataset:
        db = dataset.read(masked=True).astype(np.float32).filled(np.nan)
        return DbRaster(db, dataset.transform)


def result_row(chip: dict, parity: ChipParity, processing_chain: str) -> dict:
    return {
        "chip_id": chip["chip_id"],
        "product_id": chip["products"][0]["product_id"],
        "orbit_state": chip["orbit_state"],
        "processing_chain_version": processing_chain,
        "passed": parity.passed,
        "polarisations": [asdict(pol) | {"passed": pol.passed} for pol in parity.polarisations],
    }


def write_difference_maps(difference: np.ndarray, transform: Affine, prefix: Path) -> None:
    """`<prefix>_diff.tif` (both polarisations) and `<prefix>_diff_<pol>.png`."""
    profile = {"driver": "GTiff", "count": len(CHANNELS), "height": difference.shape[1],
               "width": difference.shape[2], "dtype": "float32", "crs": f"EPSG:{EXPECTED_EPSG}",
               "transform": transform, "nodata": np.nan, "compress": "deflate"}  # fmt: skip
    with rasterio.open(f"{prefix}_diff.tif", "w", **profile) as dataset:
        dataset.write(difference.astype(np.float32))
        dataset.descriptions = tuple(f"{pol.upper()} Scene - Chip (dB)" for pol in CHANNELS)
    for pol, band in zip(CHANNELS, difference, strict=True):
        write_quicklook(band, Path(f"{prefix}_diff_{pol}.png"))


def write_quicklook(difference_db: np.ndarray, path: Path) -> None:
    """Paletted PNG: index 0 = no data (black), 1…255 = −3 … +3 dB, blue-white-red."""
    scaled = (np.clip(difference_db, -QUICKLOOK_RANGE_DB, QUICKLOOK_RANGE_DB)
              / QUICKLOOK_RANGE_DB + 1) / 2  # fmt: skip
    indices = np.where(np.isfinite(difference_db), 1 + np.rint(scaled * 254), 0).astype(np.uint8)
    rows, cols = indices.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)  # a picture, not a raster
        with rasterio.open(path, "w", driver="PNG", height=rows, width=cols, count=1,
                           dtype="uint8") as dataset:  # fmt: skip
            dataset.write(indices, 1)
            dataset.write_colormap(1, diverging_palette())


def diverging_palette() -> dict[int, tuple[int, int, int, int]]:
    palette = {0: (0, 0, 0, 255)}
    for index in range(1, 256):
        t = (index - 1) / 254  # 0 blue, 0.5 white, 1 red
        fade = round(255 * (1 - abs(2 * t - 1)))
        palette[index] = (255, fade, fade, 255) if t > 0.5 else (fade, fade, 255, 255)
    return palette


TABLE_HEADER = (
    "| Chip | Orbit | Pol | Pixels | median abs Δ dB | bias dB | 5×5 median abs Δ dB "
    "| Scene floor % | Chip ≤ floor % | Chip min dB | Pass |\n" + "|---" * 11 + "|"
)


def print_table(results: list[dict]) -> None:
    print(TABLE_HEADER)
    for result in results:
        for pol in result["polarisations"]:
            print(table_row(result, pol))


def table_row(result: dict, pol: dict) -> str:
    cells = [
        result["chip_id"],
        result["orbit_state"],
        pol["polarisation"].upper(),
        str(pol["valid_pixels"]),
        f"{pol['median_abs_diff_db']:.2f}",
        f"{pol['bias_db']:+.2f}",
        f"{pol['block_median_abs_diff_db']:.2f}",
        f"{100 * pol['scene_floor_fraction']:.2f}",
        f"{100 * pol['chip_below_floor_fraction']:.2f}",
        f"{pol['chip_min_db']:.1f}",
        "✅" if pol["passed"] else "❌",
    ]
    return "| " + " | ".join(cells) + " |"


if __name__ == "__main__":
    sys.exit(main())
