"""Run the Raw path on one Product and write one Scene (sigma0 dB, VV/VH, EPSG:4326, 10 m).

Two ways to say what to process:

    # a parity Chip: its Product from configs/parity_products.yaml, its footprint plus a margin
    python scripts/run_raw_path.py --chip Ghana_141910 --grd-dir "$SARFLOOD_GRD_DIR" \
        --out-dir "$SARFLOOD_SCENE_DIR/parity"

    # any SAFE folder and lon/lat box
    python scripts/run_raw_path.py --safe <dir>.SAFE --bbox W S E N --out <scene>.tif

Same entrypoint on Roihu (slurm/raw_path.sh) and on a laptop with the Roihu packages installed.
Prints the Scene's size, processing chain version, runtime and peak memory.
"""

import argparse
import resource
import sys
import time
from pathlib import Path

import yaml

from sarflood.raw_path.chain import run_raw_path
from sarflood.raw_path.grid import BoundingBox, footprint_box

PARITY_CONFIG = Path("configs/parity_products.yaml")
PARITY_GROUP = "parity"  # scripts/download_grd.py puts parity Products here
CHIP_MARGIN_DEG = 0.05  # room for the Parity check to resample onto the Chip's grid


def main() -> int:
    args = parse_args()
    safe_dir, box, output = (
        parity_job(args) if args.chip else (args.safe, BoundingBox(*args.bbox), args.out)
    )
    started = time.monotonic()
    scene = run_raw_path(safe_dir, box, output)
    print(f"Scene {scene.path}: {scene.shape[0]}×{scene.shape[1]} px, {scene.crs}")
    print(f"processing chain: {scene.processing_chain_version}")
    print(f"runtime {time.monotonic() - started:.0f} s, peak memory {peak_memory_gib():.1f} GiB")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    chip = parser.add_argument_group("parity Chip")
    chip.add_argument("--chip", help="chip_id in the parity config")
    chip.add_argument("--grd-dir", type=Path, help="download root (scripts/download_grd.py)")
    chip.add_argument("--out-dir", type=Path)
    chip.add_argument("--parity", type=Path, default=PARITY_CONFIG)
    chip.add_argument("--margin-deg", type=float, default=CHIP_MARGIN_DEG)
    explicit = parser.add_argument_group("SAFE folder and box")
    explicit.add_argument("--safe", type=Path)
    explicit.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"))
    explicit.add_argument("--out", type=Path)
    args = parser.parse_args()
    chip_mode = [args.chip, args.grd_dir, args.out_dir]
    explicit_mode = [args.safe, args.bbox, args.out]
    if not (all(chip_mode) and not any(explicit_mode)) and not (
        all(explicit_mode) and not any(chip_mode)
    ):
        parser.error("give either --chip, --grd-dir, --out-dir or --safe, --bbox, --out")
    return args


def parity_job(args: argparse.Namespace) -> tuple[Path, BoundingBox, Path]:
    chips = {chip["chip_id"]: chip for chip in yaml.safe_load(args.parity.read_text())["chips"]}
    if args.chip not in chips:
        raise SystemExit(f"{args.chip} is not in {args.parity}: {', '.join(chips)}")
    chip = chips[args.chip]
    if len(chip["products"]) != 1:
        raise SystemExit(f"{args.chip} has {len(chip['products'])} Products; expected one")
    product_id = chip["products"][0]["product_id"]
    safe_dir = find_safe_dir(args.grd_dir / PARITY_GROUP, product_id)
    box = footprint_box(chip["footprint_wkt"]).buffered(args.margin_deg)
    return safe_dir, box, args.out_dir / f"{args.chip}_{product_id}.tif"


def find_safe_dir(root: Path, product_id: str) -> Path:
    """The download names a SAFE folder by product ID plus a unique suffix."""
    matches = sorted(root.glob(f"{product_id}*.SAFE"))
    if len(matches) != 1:
        raise SystemExit(f"expected one {product_id}*.SAFE in {root}, found {len(matches)}")
    return matches[0]


def peak_memory_gib() -> float:
    """ru_maxrss is KiB on Linux and bytes on macOS."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**30 if sys.platform == "darwin" else 2**20)


if __name__ == "__main__":
    sys.exit(main())
