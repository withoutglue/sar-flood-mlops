"""Download parity and inference GRD products as SAFE folders and check them with xarray-sentinel.

Each product is opened with xarray-sentinel afterwards, to prove the ESA tooling reads it.

Usage (inside the Roihu container, from a Slurm job):
    python scripts/download_grd.py --dest /scratch/<project>/sarflood/grd

Writes <dest>/parity/<product>.SAFE and <dest>/inference/<product>.SAFE. Safe to rerun:
complete files are skipped. `--dry-run` prints the product IDs of each group and exits.

Any other Product, by ID, e.g. on a laptop (`uv sync --group raw`). It lands in
<dest>/<product>_<suffix>.SAFE, Planetary Computer's folder name, which the script prints:
    python scripts/download_grd.py --dest ~/sarflood/grd --product <product ID> [--product ...]
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml

from sarflood.ingest.grd_download import (
    GrdArchive,
    ProductReport,
    SignedBlobStore,
    fetch_planetary_computer_item,
    inference_product_ids,
    parity_product_ids,
)

PARITY_CONFIG = Path("configs/parity_products.yaml")
INFERENCE_CONFIG = Path("configs/inference_products.yaml")
PRODUCT_WORKERS = 3
CHECK_GROUP = "IW/VV"


def main() -> int:
    args = parse_args()
    groups = product_groups(args)
    if args.dry_run:
        for group, product_ids in groups.items():
            print(f"{group or '--product'}: {len(product_ids)} products")
            print("\n".join(f"  {product_id}" for product_id in product_ids))
        return 0
    archive = GrdArchive(store=SignedBlobStore(), fetch_item=fetch_planetary_computer_item)
    reports = [
        report
        for group, product_ids in groups.items()
        for report in download_all(archive, product_ids, args.dest / group)  # "" = dest itself
    ]
    checks = [
        opens_with_xarray_sentinel(report) for report in reports
    ]  # every product, no short-circuit
    return 0 if all(checks) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--parity", type=Path, default=PARITY_CONFIG)
    parser.add_argument("--inference", type=Path, default=INFERENCE_CONFIG)
    parser.add_argument(
        "--product",
        action="append",
        help="a Product ID to download instead of the configs' Products; repeatable",
    )
    return parser.parse_args()


def product_groups(args: argparse.Namespace) -> dict[str, list[str]]:
    """Subfolder of --dest -> Product IDs to download into it."""
    if args.product:
        return {"": args.product}
    return {
        "parity": parity_product_ids(load_yaml(args.parity)),
        "inference": inference_product_ids(load_yaml(args.inference)),
    }


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def download_all(archive: GrdArchive, product_ids: list[str], dest: Path) -> list[ProductReport]:
    with ThreadPoolExecutor(max_workers=PRODUCT_WORKERS) as pool:
        reports = list(pool.map(partial(archive.download, dest_root=dest), product_ids))
    for report in reports:
        print(f"{report.safe_dir.name}: downloaded={report.downloaded} skipped={report.skipped}")
    return reports


def opens_with_xarray_sentinel(report: ProductReport) -> bool:
    import xarray_sentinel  # local import: only the Roihu container and the raw group have it

    try:
        measurement = xarray_sentinel.open_sentinel1_dataset(
            str(report.safe_dir), group=CHECK_GROUP
        )
    except Exception as error:  # report every product, then fail the job once at the end
        print(f"FAIL {report.safe_dir.name}: {type(error).__name__}: {error}")
        return False
    print(f"OK   {report.safe_dir.name}: {CHECK_GROUP} {dict(measurement.sizes)}")
    return True


if __name__ == "__main__":
    sys.exit(main())
