"""Bundle job task: make the Previous champion the Champion again.

    rollback.py CATALOG SCHEMA MODEL_NAME

Points @champion at @previous_champion, deletes @previous_champion and tags the version taken
off with `rolled_back_to` and `rolled_back_at`. Refuses if there is no @previous_champion.
The next task (`batch_inference.py --rerun-rolled-back`) re-predicts that version's Scenes.
"""

import argparse

import mlflow
from mlflow import MlflowClient

from sarflood.registry import CHAMPION, PREVIOUS_CHAMPION, roll_back_champion
from sarflood.storage import UcSchema


def main() -> None:
    args = parse_args()
    model_name = UcSchema(catalog=args.catalog, name=args.schema).table_full_name(args.model_name)
    mlflow.set_registry_uri("databricks-uc")
    rollback = roll_back_champion(MlflowClient(), model_name)
    print(
        f"ROLLED BACK {model_name}: @{CHAMPION} v{rollback.rolled_back} -> v{rollback.restored}; "
        f"@{PREVIOUS_CHAMPION} deleted"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    return parser.parse_args()


if __name__ == "__main__":
    main()
