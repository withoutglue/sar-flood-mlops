"""Day-1 check: laptop -> Databricks MLflow tracking -> UC registry -> alias -> load by alias.

Kept as the Day 1 record (docs/day1-findings.md). Its model and experiment were deleted on
2026-12-17; running it again recreates both.
"""

import mlflow
import numpy as np
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient
from mlflow.models import infer_signature
from mlflow.models.model import ModelInfo

DATABRICKS_PROFILE = "free"
EXPERIMENT_NAME = "sarflood-day1"
MODEL_NAME = "workspace.sarflood_dev.day1_dummy"
CHAMPION_ALIAS = "champion"

VH_WATER_THRESHOLD_DB = -20.0
VH_CHANNEL = 1
PATCH_SIZE = 256
SAMPLE_BATCH_SIZE = 2


class MlflowRoundTripError(RuntimeError):
    """The model loaded from the registry does not behave like the model that was logged."""


class VhThresholdWaterModel(mlflow.pyfunc.PythonModel):
    """Marks a pixel as water when its VH backscatter is below a dB threshold.

    Input (N, 2, H, W) float32 with channels [VV, VH]; output (N, H, W) uint8 mask.
    """

    def __init__(self, threshold_db: float) -> None:
        self.threshold_db = threshold_db

    def predict(self, context, model_input, params=None):
        patches = np.asarray(model_input, dtype=np.float32)
        return (patches[:, VH_CHANNEL] < self.threshold_db).astype(np.uint8)


def main() -> None:
    connect_mlflow_to_databricks()
    model = VhThresholdWaterModel(VH_WATER_THRESHOLD_DB)
    patches = make_sample_patches()

    model_info = log_and_register(model, patches)
    set_champion_alias(model_info.registered_model_version)
    verify_champion_matches(model, patches)


def connect_mlflow_to_databricks() -> None:
    mlflow.set_tracking_uri(f"databricks://{DATABRICKS_PROFILE}")
    mlflow.set_registry_uri(f"databricks-uc://{DATABRICKS_PROFILE}")
    mlflow.set_experiment(experiment_path_for_current_user())


def experiment_path_for_current_user() -> str:
    user_name = WorkspaceClient(profile=DATABRICKS_PROFILE).current_user.me().user_name
    return f"/Users/{user_name}/{EXPERIMENT_NAME}"


def make_sample_patches() -> np.ndarray:
    rng = np.random.default_rng(seed=0)
    shape = (SAMPLE_BATCH_SIZE, 2, PATCH_SIZE, PATCH_SIZE)
    return rng.normal(loc=-15, scale=5, size=shape).astype(np.float32)


def log_and_register(model: VhThresholdWaterModel, patches: np.ndarray) -> ModelInfo:
    masks = model.predict(None, patches)
    with mlflow.start_run(run_name="day1-check") as run:
        mlflow.log_params({"threshold_db": model.threshold_db, "dataset_version": "dummy"})
        mlflow.log_metric("water_fraction", float(masks.mean()))
        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=model,
            signature=infer_signature(patches, masks),
            input_example=patches[:1],
            registered_model_name=MODEL_NAME,
        )
    print(f"run_id={run.info.run_id}")
    return model_info


def set_champion_alias(version: int) -> None:
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version)
    print(f"registered {MODEL_NAME} v{version} @{CHAMPION_ALIAS}")


def verify_champion_matches(model: VhThresholdWaterModel, patches: np.ndarray) -> None:
    champion = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    expected = model.predict(None, patches)
    actual = champion.predict(patches)
    if not np.array_equal(actual, expected):
        raise MlflowRoundTripError(
            f"@{CHAMPION_ALIAS} predictions differ from the logged model "
            f"(shapes {actual.shape} vs {expected.shape})"
        )
    print(f"loaded @{CHAMPION_ALIAS} OK, shape={actual.shape}, water_fraction={actual.mean():.3f}")


if __name__ == "__main__":
    main()
