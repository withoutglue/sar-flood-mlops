"""Bundle job: register the best-on-val variant of an ablation sweep as `@challenger`.

    select_sweep_challenger.py CATALOG SCHEMA MODEL_NAME SWEEP_CONFIG

Reads the sweep's runs from the shared experiment (each variant's latest finished run),
refuses while any variant has none, registers the one with the highest val pooled IoU as
CATALOG.SCHEMA.MODEL_NAME and sets `@challenger`. Run the Evaluation gate next.
"""

import argparse
from pathlib import Path

from sarflood.challenger import select_sweep_challenger
from sarflood.run_logging import use_databricks_experiment
from sarflood.storage import UcSchema
from sarflood.sweep import load_sweep_config


def main() -> None:
    args = parse_args()
    uc_schema = UcSchema(catalog=args.catalog, name=args.schema)
    experiment_id = use_databricks_experiment()
    sweep = load_sweep_config(args.sweep_config)
    select_sweep_challenger(experiment_id, sweep, uc_schema.table_full_name(args.model_name))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("sweep_config", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    main()
