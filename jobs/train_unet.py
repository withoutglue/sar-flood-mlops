"""Train a U-Net Challenger on a Dataset version and register it as `@challenger`.

    train_unet.py CATALOG SCHEMA MODEL_NAME DATASET_VERSION_NAME CONFIG [--patches-root DIR]
        [--warm-start VERSION [--retrain-requests ID,ID,...]]
    train_unet.py CATALOG SCHEMA MODEL_NAME --sweep SWEEP_CONFIG --variant INDEX
        [--patches-root DIR]

Runs the same on Databricks, the laptop and Roihu: no Spark. It reads the Dataset version
folder (`manifests/<name>.json` and the Patch files) under the patches root, by default the
patches Volume. Off Databricks, copy the folder first and pass --patches-root; MLflow logs to
the Databricks workspace of the default auth profile (or DATABRICKS_CONFIG_PROFILE /
DATABRICKS_HOST + DATABRICKS_TOKEN), to the same experiment as the bundle jobs. The model is
registered as CATALOG.SCHEMA.MODEL_NAME. Run the Evaluation gate next.

With --sweep, it trains variant INDEX of the ablation sweep (its Dataset version and config
come from SWEEP_CONFIG) and logs it tagged with the sweep, without registering it. Once every
variant has run, select_sweep_challenger.py registers the best on val as `@challenger`.

With --warm-start it fine-tunes registered version VERSION of MODEL_NAME (a U-Net) instead
of training from ImageNet weights: CONFIG has no `unet` section, the network is the warm
start's (the retraining job, `configs/fine_tune.yaml`). --retrain-requests tags the new
version with the retrain requests it answers, so `close_retrain_requests` can close them.
Without it (a one-off fine-tuning run) the version tags no request.
"""

import argparse
from pathlib import Path

from sarflood.challenger import (
    fine_tune_spec,
    load_warm_start,
    train_challenger,
    train_sweep_variant,
)
from sarflood.data.dataset_folder import DatasetFolder
from sarflood.retraining import retrain_request_tags
from sarflood.run_logging import use_databricks_experiment
from sarflood.storage import UcSchema, Volume
from sarflood.sweep import load_sweep_config
from sarflood.train import load_train_config


def main() -> None:
    args = parse_args()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    patches_root = args.patches_root or uc_schema.volume_path(Volume.PATCHES)
    if args.sweep:
        sweep = load_sweep_config(args.sweep)
        variant = sweep.variant(args.variant)
        folder = open_folder(patches_root, variant.dataset_version_name)
        print(f"sweep {sweep.name} variant {variant.index}: {variant.config.unet}")
        use_databricks_experiment()
        train_sweep_variant(folder, variant, sweep.name)
    else:
        folder = open_folder(patches_root, args.dataset_version_name)
        use_databricks_experiment()
        model_name = uc_schema.table_full_name(args.model_name)
        if args.warm_start:
            warm_start = load_warm_start(model_name, args.warm_start)
            print(f"fine-tuning {model_name} v{warm_start.version}: {warm_start.segmenter.spec}")
            config = load_train_config(args.config, unet=fine_tune_spec(warm_start))
            tags = retrain_request_tags(args.retrain_requests)
            train_challenger(folder, config, model_name, warm_start, version_tags=tags)
        else:
            train_challenger(folder, load_train_config(args.config), model_name)


def open_folder(patches_root: Path, dataset_version_name: str) -> DatasetFolder:
    folder = DatasetFolder.open(patches_root, dataset_version_name)
    print(
        f"Dataset version {folder.manifest.name} ({folder.manifest.dataset_version}) at "
        f"{patches_root}: {len(folder.manifest.patches)} Patches"
    )
    return folder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("dataset_version_name", nargs="?", help="e.g. v1; not with --sweep")
    parser.add_argument("config", nargs="?", type=Path, help="not with --sweep")
    parser.add_argument("--patches-root", type=Path, help="default: the patches Volume")
    parser.add_argument("--sweep", type=Path, help="sweep config; train one variant of it")
    parser.add_argument("--variant", type=int, help="variant index, with --sweep")
    parser.add_argument("--warm-start", help="registered U-Net version to fine-tune")
    parser.add_argument("--retrain-requests", help="comma-separated request IDs, with --warm-start")
    args = parser.parse_args()
    if args.retrain_requests and not args.warm_start:
        parser.error("--retrain-requests needs --warm-start")
    if args.warm_start and args.sweep:
        parser.error("--warm-start is not for a sweep variant")
    given = [
        v is not None for v in (args.dataset_version_name, args.config, args.sweep, args.variant)
    ]
    if given not in ([True, True, False, False], [False, False, True, True]):
        parser.error("give DATASET_VERSION_NAME CONFIG, or --sweep SWEEP_CONFIG --variant INDEX")
    return args


if __name__ == "__main__":
    main()
