"""What batch inference and monitoring read from a registered model version in UC."""

from dataclasses import dataclass
from datetime import UTC, datetime

import mlflow
from mlflow import MlflowClient

from sarflood.drift_reference import ARTIFACT_NAME as DRIFT_REFERENCE_ARTIFACT
from sarflood.drift_reference import BackscatterHistogram
from sarflood.infer import ChampionLineage
from sarflood.preprocess.chips import ChipPathConfig

CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS_CHAMPION = "previous_champion"
ROLLED_BACK_TO_TAG = "rolled_back_to"  # on a version taken off @champion: the version restored
ROLLED_BACK_AT_TAG = "rolled_back_at"
GATE_DECISION_TAG = "gate_decision"  # on a gated version: promoted or not_promoted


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


def run_metric(model_name: str, version: str, metric: str) -> float:
    """A metric of the run that logged one registered version, e.g. `val_iou`."""
    client = MlflowClient()
    run_id = client.get_model_version(model_name, version).run_id
    metrics = client.get_run(run_id).data.metrics
    if metric not in metrics:
        raise RuntimeError(f"{model_name} v{version}: run has no {metric} metric")
    return float(metrics[metric])


def run_param(model_name: str, version: str, param: str) -> str:
    """A param of the run that logged one registered version, e.g. `model_type`."""
    client = MlflowClient()
    run_id = client.get_model_version(model_name, version).run_id
    params = client.get_run(run_id).data.params
    if param not in params:
        raise RuntimeError(f"{model_name} v{version}: run has no {param} param")
    return params[param]


def drift_inputs(model_name: str, version: str) -> tuple[BackscatterHistogram, ChipPathConfig]:
    """The Drift reference and the Chip path of one registered model version."""
    run_id = MlflowClient().get_model_version(model_name, version).run_id
    reference = mlflow.artifacts.load_dict(f"runs:/{run_id}/{DRIFT_REFERENCE_ARTIFACT}")
    model = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")
    return BackscatterHistogram.from_dict(reference), model.unwrap_python_model().chip_path


def promote_challenger(
    client: MlflowClient, model_name: str, version: str, scored_champion: str
) -> None:
    """Make `version` the Champion and keep the old Champion as the Previous champion.

    `scored_champion` is the Champion version the gate compared against. Refuses when there
    is no Champion, when `@champion` has moved since the gate scored it, or when `version`
    already is the Champion, so a rerun cannot wipe the rollback target.
    """
    aliases = client.get_registered_model(model_name).aliases
    if CHAMPION not in aliases:
        raise ValueError(f"{model_name} has no @{CHAMPION}; the gate needs one to compare with")
    current_champion = str(aliases[CHAMPION])
    if current_champion == version:
        raise ValueError(f"{model_name} v{version} is already @{CHAMPION}")
    if current_champion != scored_champion:
        raise ValueError(
            f"{model_name} @{CHAMPION} is v{current_champion}, but the gate scored "
            f"v{scored_champion}; rerun the gate"
        )
    client.set_registered_model_alias(model_name, PREVIOUS_CHAMPION, current_champion)
    client.set_registered_model_alias(model_name, CHAMPION, version)


@dataclass(frozen=True)
class Rollback:
    rolled_back: str  # the version taken off @champion
    restored: str  # the Previous champion, @champion again


def roll_back_champion(client: MlflowClient, model_name: str) -> Rollback:
    """Make the Previous champion the Champion again and delete @previous_champion.

    The rolled-back version is tagged first, so the re-run of its Scenes can find it even if
    this stops halfway. Deleting @previous_champion makes a second run refuse rather than
    roll forward to the version just taken off. A run that stopped after moving @champion is
    finished on rerun, so a job repair can go on to the re-run task.
    """
    aliases = client.get_registered_model(model_name).aliases
    for alias in (CHAMPION, PREVIOUS_CHAMPION):
        if alias not in aliases:
            raise ValueError(f"{model_name} has no @{alias}; nothing to roll back")
    current, restored = str(aliases[CHAMPION]), str(aliases[PREVIOUS_CHAMPION])
    if current == restored:
        return _finish_stopped_rollback(client, model_name, restored)
    client.set_model_version_tag(model_name, current, ROLLED_BACK_TO_TAG, restored)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_model_version_tag(model_name, current, ROLLED_BACK_AT_TAG, now)
    client.set_registered_model_alias(model_name, CHAMPION, restored)
    client.delete_registered_model_alias(model_name, PREVIOUS_CHAMPION)
    return Rollback(rolled_back=current, restored=restored)


def _finish_stopped_rollback(client: MlflowClient, model_name: str, restored: str) -> Rollback:
    """@champion already is @previous_champion: delete the alias if a version was tagged as
    rolled back to it, else refuse, as the registry is in a state no rollback leaves."""
    tagged = [
        version
        for version in rolled_back_versions(client, model_name)
        if client.get_model_version(model_name, version).tags[ROLLED_BACK_TO_TAG] == restored
    ]
    if not tagged:
        raise ValueError(
            f"{model_name} v{restored} already is @{CHAMPION} and @{PREVIOUS_CHAMPION}, and no "
            f"version is tagged {ROLLED_BACK_TO_TAG}={restored}; fix the aliases by hand"
        )
    client.delete_registered_model_alias(model_name, PREVIOUS_CHAMPION)
    return Rollback(rolled_back=max(tagged, key=int), restored=restored)


def rolled_back_versions(client: MlflowClient, model_name: str) -> set[str]:
    """Every version a rollback has taken off @champion."""
    return {
        v for v, tags in _version_tags(client, model_name).items() if ROLLED_BACK_TO_TAG in tags
    }


def versions_tagged(client: MlflowClient, model_name: str, key: str, value: str) -> set[str]:
    """Every version with tag `key` = `value`."""
    return {v for v, tags in _version_tags(client, model_name).items() if tags.get(key) == value}


def _version_tags(client: MlflowClient, model_name: str) -> dict[str, dict[str, str]]:
    """Tags per version. UC search results carry no tags, so each version is read."""
    versions = client.search_model_versions(f"name='{model_name}'")
    return {
        str(v.version): client.get_model_version(model_name, str(v.version)).tags for v in versions
    }
