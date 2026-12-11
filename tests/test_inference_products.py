"""The inference Products as Raw path runs: Scene names, per-Product outcomes, the run report."""

import pytest

from sarflood.raw_path.grid import BoundingBox
from sarflood.raw_path.inference_products import (
    InferenceProduct,
    ProductOutcome,
    inference_products,
    run_report,
)

CONFIG = {
    "products": [
        {
            "activation": "EMSR861",
            "aoi": {"number": 5, "name": "Coimbra", "bbox": [-9.43, 39.12, -7.89, 40.54]},
            "product": {
                "product_id": "S1C_IW_GRDH_1SDV_20260201T183434_20260201T183459_006166_00C601",
                "timeliness": "NRT-3h",
            },
        },
        {
            "activation": "EMSR870",
            "aoi": {"number": 11, "name": "Machala", "bbox": [-80.03, -3.41, -79.71, -3.19]},
            "product": {
                "product_id": "S1A_IW_GRDH_1SDV_20260303T110139_20260303T110204_063462_07F917",
                "timeliness": "Fast-24h",
            },
        },
    ]
}


def products() -> list[InferenceProduct]:
    return inference_products(CONFIG)


def ok(product: InferenceProduct) -> ProductOutcome:
    return ProductOutcome.succeeded(
        product, precise_orbit="S1C_OPER_AUX_POEORB.EOF", shape=(10, 20), runtime_s=60.0,
        peak_memory_gib=4.0,
    )  # fmt: skip


class TestInferenceProducts:
    def test_scene_id_carries_activation_aoi_and_product_id(self):
        coimbra, _ = products()
        assert coimbra.scene_id == (
            "EMSR861_AOI05_S1C_IW_GRDH_1SDV_20260201T183434_20260201T183459_006166_00C601"
        )

    def test_box_is_the_aoi_bbox(self):
        coimbra, _ = products()
        assert coimbra.box == BoundingBox(-9.43, 39.12, -7.89, 40.54)

    def test_scene_ids_must_be_unique(self):
        doubled = {"products": CONFIG["products"] + CONFIG["products"][:1]}
        with pytest.raises(ValueError, match="EMSR861_AOI05"):
            inference_products(doubled)


class TestProductOutcome:
    def test_round_trips_through_json(self):
        coimbra, _ = products()
        outcome = ProductOutcome.failed(coimbra, RuntimeError("no POEORB covers it"))
        assert ProductOutcome.from_json(outcome.to_json()) == outcome

    def test_failure_keeps_the_error_type_and_message(self):
        coimbra, _ = products()
        outcome = ProductOutcome.failed(coimbra, MemoryError("out of memory"))
        assert not outcome.ok and outcome.reason == "MemoryError: out of memory"


class TestRunReport:
    def test_all_products_processed(self):
        report = run_report(products(), [ok(product) for product in products()])
        assert report.complete
        assert [outcome.scene_id for outcome in report.processed] == [
            product.scene_id for product in products()
        ]

    def test_failures_are_listed_with_their_reasons(self):
        coimbra, machala = products()
        failure = ProductOutcome.failed(coimbra, RuntimeError("no POEORB covers it"))
        report = run_report(products(), [failure, ok(machala)])
        assert not report.complete
        assert [(o.scene_id, o.reason) for o in report.failed] == [
            (coimbra.scene_id, "RuntimeError: no POEORB covers it")
        ]

    def test_a_product_without_an_outcome_is_missing(self):
        coimbra, machala = products()
        report = run_report(products(), [ok(machala)])
        assert not report.complete
        assert report.missing == [coimbra.scene_id]

    def test_lines_name_every_product_once(self):
        coimbra, machala = products()
        failure = ProductOutcome.failed(coimbra, RuntimeError("boom"))
        lines = run_report(products(), [failure, ok(machala)]).lines()
        assert len(lines) == 2
        assert lines[0].startswith("FAILED") and "boom" in lines[0]
        assert lines[1].startswith("OK") and "NRT" not in lines[1]
