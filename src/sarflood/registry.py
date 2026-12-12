"""What batch inference and monitoring read from a registered model version in UC."""

import mlflow
from mlflow import MlflowClient

from sarflood.drift_reference import ARTIFACT_NAME as DRIFT_REFERENCE_ARTIFACT
from sarflood.drift_reference import BackscatterHistogram
from sarflood.infer import ChampionLineage
from sarflood.preprocess.chips import ChipPathConfig

CHAMPION = "champion"


def champion_lineage(model_name: str) -> ChampionLineage:
    """The version @champion points to now, and the Dataset version its run was trained on."""
    version = MlflowClient().get_model_version_by_alias(model_name, CHAMPION)
    return version_lineage(model_name, str(version.version))


def version_lineage(model_name: str, version: str) -> ChampionLineage:
    """One registered version and the Dataset version its run was trained on."""
    client = MlflowClient()
    run_id = client.get_model_version(model_name, version).run_id
    tags = client.get_run(run_id).data.tags
    if "dataset_version" not in tags:
        raise RuntimeError(f"{model_name} v{version}: run has no dataset_version tag")
    return ChampionLineage(model_name, version, tags["dataset_version"])


def drift_inputs(model_name: str, version: str) -> tuple[BackscatterHistogram, ChipPathConfig]:
    """The Drift reference and the Chip path of one registered model version."""
    run_id = MlflowClient().get_model_version(model_name, version).run_id
    reference = mlflow.artifacts.load_dict(f"runs:/{run_id}/{DRIFT_REFERENCE_ARTIFACT}")
    model = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")
    return BackscatterHistogram.from_dict(reference), model.unwrap_python_model().chip_path
