"""Upload the finished inference Scenes to the `landing` Volume; rerunnable.

    python scripts/upload_scenes.py --scene-dir "$SARFLOOD_SCENE_DIR/inference" \
        --catalog workspace --schema sarflood_dev [--dry-run]

Only Scenes with a successful outcome (scripts/run_inference_products.py) are uploaded: a file
left by a killed or failed run would break the inference input contract and fail every
scheduled batch inference run.

Auth from the environment (DATABRICKS_HOST + DATABRICKS_TOKEN), as for MLflow from Roihu.
Scenes already in `landing/` with the same size are skipped. A Scene there with another size
is a conflict: it is not overwritten, and the script exits 1 after uploading the rest.
"""

import argparse
import sys
from pathlib import Path

import yaml

from sarflood.ingest.landing_upload import LandingVolume, local_scenes, plan_uploads
from sarflood.raw_path.inference_products import inference_products, read_run_report
from sarflood.storage import UcSchema, Volume


def main() -> int:
    args = parse_args()
    from databricks.sdk import WorkspaceClient  # local import: only needed for real uploads

    landing_path = UcSchema(args.catalog, args.schema).volume_path(Volume.LANDING)
    landing = LandingVolume(WorkspaceClient(), str(landing_path))
    plan = plan_uploads(finished_scenes(args.scene_dir, args.config), landing.sizes())
    for name in plan.skip:
        print(f"SKIPPED  {name}: already in {landing_path}")
    for name in plan.conflicts:
        print(f"CONFLICT {name}: in {landing_path} with another size; not overwritten")
    for name in plan.upload:
        print(f"{'WOULD UPLOAD' if args.dry_run else 'UPLOADING'} {name}", flush=True)
        if not args.dry_run:
            landing.upload(args.scene_dir / name)
    verb = "to upload" if args.dry_run else "uploaded"
    print(f"{len(plan.upload)} {verb}, {len(plan.skip)} skipped, {len(plan.conflicts)} conflicts")
    return 1 if plan.conflicts else 0


def finished_scenes(scene_dir: Path, config: Path) -> dict[str, int]:
    """Local Scenes (name -> bytes) whose Raw path run succeeded."""
    report = read_run_report(inference_products(yaml.safe_load(config.read_text())), scene_dir)
    finished = {f"{outcome.scene_id}.tif" for outcome in report.processed}
    local = local_scenes(scene_dir)
    for name in sorted(set(local) - finished):
        print(f"NOT READY {name}: no successful outcome; not uploaded")
    return {name: size for name, size in local.items() if name in finished}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/inference_products.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="list, upload nothing")
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(main())
