"""Bundle job: run the Evaluation gate on `@challenger` and promote it if it passes.

    evaluation_gate.py CATALOG SCHEMA MODEL_NAME GATE_CONFIG

Scores the Challenger, the Champion and the Baseline (the version pinned in GATE_CONFIG) per
Chip on the gated splits of the Challenger's Dataset version. Refuses when the Champion's
Dataset version puts different Chips in those splits. Each Chip is cut into the Patch windows
of the Challenger's Dataset version, in sigma0 dB, and every Patch goes through each model's
pyfunc: the models see the Patch size they trained on. Patch counts are pooled per Chip, as in
`score_chips`. Pixels without backscatter are ignored. Logs the inputs, the per-Chip scores,
each split's CI and the decision to one MLflow run, and tags the Challenger version with the
decision. On promotion `@previous_champion` becomes the old Champion and `@champion` the
Challenger. `@challenger` is left where it is, so the outcome can be read either way.
"""

import argparse
from dataclasses import asdict
from itertools import groupby
from operator import attrgetter
from pathlib import Path

import mlflow
import numpy as np
import rasterio
from mlflow import MlflowClient
from pyspark.sql import Row, SparkSession

from sarflood.data.patch_tables import PATCHES
from sarflood.evaluate import (
    ChipScore,
    PatchPrediction,
    ignore_pixels_without_backscatter,
    score_chips,
)
from sarflood.gate import (
    GateConfig,
    GateDecision,
    GateScores,
    SplitVerdict,
    decide_gate,
    load_gate_config,
    require_same_gated_chips,
)
from sarflood.preprocess.chips import Window
from sarflood.registry import (
    CHALLENGER,
    CHAMPION,
    PREVIOUS_CHAMPION,
    promote_challenger,
    version_lineage,
)
from sarflood.storage import UcSchema

CHIPS_TABLE = "chips"
EXPERIMENT_NAME = "sarflood"
BASELINE = "baseline"
DECISION_TAG = "gate_decision"


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    config = load_gate_config(args.gate_config)
    tables = GateTables(spark, UcSchema(catalog=args.catalog, name=args.schema))
    use_databricks_mlflow(spark)
    model_name = tables.uc_schema.table_full_name(args.model_name)
    client = MlflowClient()
    versions = gate_versions(client, model_name, config)
    dataset_versions = model_dataset_versions(model_name, versions)
    tables.require_same_gated_chips(dataset_versions, config)

    patches = tables.gated_patches(dataset_versions[CHALLENGER], config)
    print(f"{model_name} {versions}: {len(patches)} Patch(es) on {list(config.splits)}")
    scores = score_versions(model_name, versions, patches)
    decision = decide_gate(gate_scores(scores), config)
    print_decision(decision)
    with mlflow.start_run(run_name=f"gate-v{versions[CHALLENGER]}"):
        log_gate_inputs(config, versions, dataset_versions, scores)
        log_decision(decision)
        if decision.promote:
            promote(client, model_name, versions)
    client.set_model_version_tag(model_name, versions[CHALLENGER], DECISION_TAG, outcome(decision))
    if not decision.promote:
        print(f"NOT PROMOTED: v{versions[CHALLENGER]} shows no evidence of improvement")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("schema")
    parser.add_argument("model_name", help="UC model name inside CATALOG.SCHEMA")
    parser.add_argument("gate_config", type=Path)
    return parser.parse_args()


def use_databricks_mlflow(spark: SparkSession) -> None:
    user = spark.sql("SELECT current_user()").first()[0]
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(f"/Users/{user}/{EXPERIMENT_NAME}")


def gate_versions(client: MlflowClient, model_name: str, config: GateConfig) -> dict[str, str]:
    """Model version per role. Refuses a Challenger that already is the Champion."""
    aliases = client.get_registered_model(model_name).aliases
    for alias in (CHALLENGER, CHAMPION):
        if alias not in aliases:
            raise RuntimeError(f"{model_name} has no @{alias}")
    versions = {
        CHALLENGER: str(aliases[CHALLENGER]),
        CHAMPION: str(aliases[CHAMPION]),
        BASELINE: config.baseline_version,
    }
    if versions[CHALLENGER] == versions[CHAMPION]:
        raise RuntimeError(f"@{CHALLENGER} is @{CHAMPION} (v{versions[CHAMPION]}); nothing to gate")
    return versions


def model_dataset_versions(model_name: str, versions: dict[str, str]) -> dict[str, str]:
    """The Dataset version each of the Challenger and the Champion was trained on."""
    return {
        role: version_lineage(model_name, versions[role]).dataset_version
        for role in (CHALLENGER, CHAMPION)
    }


class GateTables:
    """Reads the Patch windows and Chip splits of Dataset versions from UC tables."""

    def __init__(self, spark: SparkSession, uc_schema: UcSchema) -> None:
        self._spark = spark
        self.uc_schema = uc_schema

    def require_same_gated_chips(
        self, dataset_versions: dict[str, str], config: GateConfig
    ) -> None:
        """Refuse when the Challenger's and Champion's Dataset versions gate different Chips."""
        challenger, champion = dataset_versions[CHALLENGER], dataset_versions[CHAMPION]
        if challenger != champion:
            require_same_gated_chips(
                self.chip_splits(challenger), self.chip_splits(champion), config.splits
            )

    def chip_splits(self, dataset_version: str) -> dict[str, str]:
        patches = self.uc_schema.table_full_name(PATCHES.name)
        query = f"SELECT DISTINCT chip_id, split FROM {patches} WHERE dataset_version = :version"
        rows = self._spark.sql(query, args={"version": dataset_version}).collect()
        return {row.chip_id: row.split for row in rows}

    def gated_patches(self, dataset_version: str, config: GateConfig) -> list[Row]:
        """One row per Patch of the gated splits, with its Chip's GeoTIFF paths (`patches`
        holds Chip-path arrays, the pyfunc takes dB), grouped by Chip."""
        patches = self.uc_schema.table_full_name(PATCHES.name)
        chips = self.uc_schema.table_full_name(CHIPS_TABLE)
        split_params = {f"split{i}": split for i, split in enumerate(config.splits)}
        query = (
            f"SELECT p.chip_id, p.split, p.row_off, p.col_off, p.patch_size, c.s1_path, "
            f"c.label_path FROM {patches} p JOIN {chips} c USING (chip_id) "
            "WHERE p.dataset_version = :dataset_version "
            f"AND p.split IN ({', '.join(':' + name for name in split_params)}) "
            "ORDER BY p.chip_id, p.row_off, p.col_off"
        )
        params = {"dataset_version": dataset_version, **split_params}
        return self._spark.sql(query, args=params).collect()


def score_versions(
    model_name: str, versions: dict[str, str], patches: list[Row]
) -> dict[str, list[ChipScore]]:
    """Per-Chip scores per role. A version in two roles (Champion = Baseline) is scored once."""
    models = {
        version: mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")
        for version in set(versions.values())
    }
    by_version: dict[str, list[ChipScore]] = {version: [] for version in models}
    for _, chip_rows in groupby(patches, key=attrgetter("chip_id")):
        backscatter, labels, chip = chip_patches(list(chip_rows))
        for version, model in models.items():
            water_masks = np.asarray(model.predict(backscatter))
            predictions = (
                PatchPrediction(chip.chip_id, chip.split, water_mask, label)
                for water_mask, label in zip(water_masks, labels, strict=True)
            )
            by_version[version].extend(score_chips(predictions))
    return {role: by_version[version] for role, version in versions.items()}


def chip_patches(rows: list[Row]) -> tuple[np.ndarray, list[np.ndarray], Row]:
    """One Chip's Patches: (patches, 2, size, size) float32 dB, their labels and the Chip row."""
    chip = rows[0]
    db, label = read_chip(chip)
    windows = [Window(row.row_off, row.col_off, row.patch_size) for row in rows]
    backscatter = np.stack([db[(slice(None), *window.slices)] for window in windows])
    return backscatter, [label[window.slices] for window in windows], chip


def read_chip(chip: Row) -> tuple[np.ndarray, np.ndarray]:
    """(2, rows, cols) float32 sigma0 dB and the (rows, cols) int16 hand label, with
    pixels without backscatter ignored as in the Patches."""
    with rasterio.open(chip.s1_path) as dataset:
        db = dataset.read().astype(np.float32)
    with rasterio.open(chip.label_path) as dataset:
        label = dataset.read(1).astype(np.int16)
    if label.shape != db.shape[1:]:
        raise ValueError(f"{chip.chip_id}: label {label.shape} != Chip {db.shape[1:]}")
    return db, ignore_pixels_without_backscatter(label, db)


def print_decision(decision: GateDecision) -> None:
    print(f"{'split':>8} {'Chips':>6} {'Chal.':>6} {'Champ.':>7} {'Base.':>6} {'diff CI':>17}")
    for verdict in decision.verdicts:
        print(
            f"{verdict.split:>8} {verdict.n_chips:>6} {verdict.challenger_iou:>6.3f} "
            f"{verdict.champion_iou:>7.3f} {verdict.baseline_iou:>6.3f} "
            f"[{verdict.diff_ci_low:+.3f}, {verdict.diff_ci_high:+.3f}] "
            f"{'pass' if verdict.passed else 'fail'}, "
            f"{verdict.undefined_resamples} undefined resample(s)"
        )


def gate_scores(scores: dict[str, list[ChipScore]]) -> GateScores:
    return GateScores(
        challenger=scores[CHALLENGER], champion=scores[CHAMPION], baseline=scores[BASELINE]
    )


def log_gate_inputs(
    config: GateConfig,
    versions: dict[str, str],
    dataset_versions: dict[str, str],
    scores: dict[str, list[ChipScore]],
) -> None:
    """The versions, the config, the Dataset versions and every per-Chip score."""
    mlflow.set_tag("dataset_version", dataset_versions[CHALLENGER])
    mlflow.log_params({f"{role}_dataset_version": v for role, v in dataset_versions.items()})
    mlflow.log_params({f"{role}_version": version for role, version in versions.items()})
    mlflow.log_params({f"gate_{key}": value for key, value in asdict(config).items()})
    mlflow.log_dict(asdict(config), "gate/config.json")
    mlflow.log_table(chip_score_columns(scores), "gate/chip_scores.json")


def log_decision(decision: GateDecision) -> None:
    """Each split's IoUs and CI, and the decision."""
    mlflow.set_tag(DECISION_TAG, outcome(decision))
    for verdict in decision.verdicts:
        mlflow.log_metrics(verdict_metrics(verdict))
    mlflow.log_dict(
        {"promote": decision.promote, "verdicts": [asdict(v) for v in decision.verdicts]},
        "gate/decision.json",
    )


def promote(client: MlflowClient, model_name: str, versions: dict[str, str]) -> None:
    """Swap the aliases and record in the gate run which version became the rollback target."""
    promote_challenger(client, model_name, versions[CHALLENGER], versions[CHAMPION])
    mlflow.log_param(f"{PREVIOUS_CHAMPION}_version", versions[CHAMPION])
    print(
        f"PROMOTED v{versions[CHALLENGER]} to @{CHAMPION}; "
        f"v{versions[CHAMPION]} is @{PREVIOUS_CHAMPION}"
    )


def outcome(decision: GateDecision) -> str:
    return "promoted" if decision.promote else "not_promoted"


def chip_score_columns(scores: dict[str, list[ChipScore]]) -> dict[str, list]:
    rows = [{"role": role, **score.row()} for role, chips in scores.items() for score in chips]
    return {column: [row[column] for row in rows] for column in rows[0]}


def verdict_metrics(verdict: SplitVerdict) -> dict[str, float]:
    prefix = f"gate_{verdict.split}"
    return {
        f"{prefix}_n_chips": verdict.n_chips,
        f"{prefix}_challenger_iou": verdict.challenger_iou,
        f"{prefix}_champion_iou": verdict.champion_iou,
        f"{prefix}_baseline_iou": verdict.baseline_iou,
        f"{prefix}_diff_ci_low": verdict.diff_ci_low,
        f"{prefix}_diff_ci_high": verdict.diff_ci_high,
        f"{prefix}_undefined_resamples": verdict.undefined_resamples,
        f"{prefix}_passed": float(verdict.passed),
    }


if __name__ == "__main__":
    main()
