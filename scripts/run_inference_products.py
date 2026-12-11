"""Run the Raw path on the inference Products (configs/inference_products.yaml), then report.

    # one Product, by its position in the config (a Slurm array task)
    python scripts/run_inference_products.py run --index 3 \
        --grd-dir "$SARFLOOD_GRD_DIR" --scene-dir "$SARFLOOD_SCENE_DIR/inference"

    # every Product's outcome; exits 1 if any failed or has none
    python scripts/run_inference_products.py report --scene-dir "$SARFLOOD_SCENE_DIR/inference"

Each Product becomes `<scene-dir>/<activation>_AOI<nn>_<product ID>.tif`, covering its EMS AOI
cut to the Product's footprint. Every run writes `<scene-dir>/outcomes/<scene name>.json`, also
when it fails, so the report lists failures with reasons. A Product with a successful outcome
and its Scene on disk is skipped, so rerunning the array only redoes what failed.
"""

import argparse
import sys
import time
from pathlib import Path

import yaml

from sarflood.raw_path.entrypoint import find_safe_dir, peak_memory_gib
from sarflood.raw_path.inference_products import (
    InferenceProduct,
    ProductOutcome,
    inference_products,
    outcome_path,
    read_run_report,
)

INFERENCE_CONFIG = Path("configs/inference_products.yaml")
INFERENCE_GROUP = "inference"  # scripts/download_grd.py puts inference Products here


def main() -> int:
    args = parse_args()
    products = inference_products(yaml.safe_load(args.config.read_text()))
    if args.command == "report":
        return report(products, args.scene_dir)
    return run_one(products[args.index], args.grd_dir, args.scene_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=INFERENCE_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Raw path on one Product")
    run.add_argument("--index", type=int, required=True, help="0-based position in the config")
    run.add_argument("--grd-dir", type=Path, required=True, help="download root")
    run.add_argument("--scene-dir", type=Path, required=True)
    summary = commands.add_parser("report", help="list every Product's outcome")
    summary.add_argument("--scene-dir", type=Path, required=True)
    return parser.parse_args()


def run_one(product: InferenceProduct, grd_dir: Path, scene_dir: Path) -> int:
    outcome_file = outcome_path(scene_dir, product)
    scene_path = scene_dir / f"{product.scene_id}.tif"
    if already_done(outcome_file, scene_path):
        print(f"SKIPPED {product.scene_id}: Scene and successful outcome already there")
        return 0
    print(f"== {product.scene_id} ({product.timeliness}, AOI {product.aoi_name})")
    outcome = run_raw_path_outcome(product, grd_dir / INFERENCE_GROUP, scene_path)
    outcome_file.parent.mkdir(parents=True, exist_ok=True)
    outcome_file.write_text(outcome.to_json())
    print(outcome.line())
    return 0 if outcome.ok else 1


def already_done(outcome_file: Path, scene_path: Path) -> bool:
    if not (outcome_file.exists() and scene_path.exists()):
        return False
    return ProductOutcome.from_json(outcome_file.read_text()).ok


def run_raw_path_outcome(
    product: InferenceProduct, grd_dir: Path, scene_path: Path
) -> ProductOutcome:
    """One Raw path run; any error becomes a failed outcome instead of a lost traceback."""
    import rasterio  # local imports: `report` runs on a login node without the container

    from sarflood.raw_path.chain import run_raw_path

    started = time.monotonic()
    try:
        scene = run_raw_path(find_safe_dir(grd_dir, product.product_id), product.box, scene_path)
    except Exception as error:  # every failure is reported with its reason
        return ProductOutcome.failed(product, error)
    with rasterio.open(scene.path) as dataset:
        precise_orbit = dataset.tags()["PRECISE_ORBIT"]
    return ProductOutcome.succeeded(
        product, precise_orbit=precise_orbit, shape=scene.shape,
        runtime_s=time.monotonic() - started, peak_memory_gib=peak_memory_gib(),
    )  # fmt: skip


def report(products: list[InferenceProduct], scene_dir: Path) -> int:
    summary = read_run_report(products, scene_dir)
    print("\n".join(summary.lines()))
    print(
        f"{len(summary.processed)} processed, {len(summary.failed)} failed, "
        f"{len(summary.missing)} missing of {len(products)}"
    )
    return 0 if summary.complete else 1


if __name__ == "__main__":
    sys.exit(main())
