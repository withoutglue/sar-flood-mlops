"""The inference Products (configs/inference_products.yaml) as Raw path runs.

Each Product becomes one Scene over its EMS AOI box, named `<activation>_AOI<nn>_<product ID>`,
so the Scene ID shows where it came from and which platform took it. Every run writes a
`ProductOutcome` as JSON next to the Scenes; the run report reads them back and lists the
Products that failed, with reasons, and those that never ran.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sarflood.raw_path.grid import BoundingBox

OUTCOME_DIR = "outcomes"  # inside the Scene folder
NO_OUTCOME = "no outcome written (never ran, or killed: see sacct)"


@dataclass(frozen=True)
class InferenceProduct:
    activation: str
    aoi_number: int
    aoi_name: str
    product_id: str
    timeliness: str
    bbox: tuple[float, float, float, float]  # W, S, E, N

    @property
    def scene_id(self) -> str:
        return f"{self.activation}_AOI{self.aoi_number:02d}_{self.product_id}"

    @property
    def box(self) -> BoundingBox:
        return BoundingBox(*self.bbox)


def inference_products(config: dict) -> list[InferenceProduct]:
    """The Products in config order; Scene IDs must be unique, as batch inference keys on them."""
    products = [_product(entry) for entry in config["products"]]
    names = [product.scene_id for product in products]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"inference Products with the same Scene ID: {duplicates}")
    return products


def _product(entry: dict) -> InferenceProduct:
    aoi, product = entry["aoi"], entry["product"]
    return InferenceProduct(
        activation=entry["activation"],
        aoi_number=int(aoi["number"]),
        aoi_name=aoi["name"],
        product_id=product["product_id"],
        timeliness=product["timeliness"],
        bbox=tuple(float(value) for value in aoi["bbox"]),
    )


@dataclass(frozen=True)
class ProductOutcome:
    """What one Raw path run on one inference Product did. Failures carry no Scene facts."""

    scene_id: str
    product_id: str
    timeliness: str
    ok: bool
    reason: str | None = None
    precise_orbit: str | None = None
    shape: tuple[int, int] | None = None
    runtime_s: float | None = None
    peak_memory_gib: float | None = None

    @classmethod
    def succeeded(
        cls,
        product: InferenceProduct,
        precise_orbit: str,
        shape: tuple[int, int],
        runtime_s: float,
        peak_memory_gib: float,
    ) -> "ProductOutcome":
        return cls(
            product.scene_id, product.product_id, product.timeliness, ok=True,
            precise_orbit=precise_orbit, shape=tuple(shape), runtime_s=runtime_s,
            peak_memory_gib=peak_memory_gib,
        )  # fmt: skip

    @classmethod
    def failed(cls, product: InferenceProduct, error: BaseException) -> "ProductOutcome":
        reason = f"{type(error).__name__}: {error}"
        return cls(product.scene_id, product.product_id, product.timeliness, ok=False,
                   reason=reason)  # fmt: skip

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "ProductOutcome":
        fields = json.loads(text)
        if fields["shape"] is not None:
            fields["shape"] = tuple(fields["shape"])
        return cls(**fields)

    def line(self) -> str:
        if not self.ok:
            return f"FAILED  {self.scene_id} ({self.timeliness}): {self.reason}"
        rows, cols = self.shape
        return (
            f"OK      {self.scene_id} ({self.timeliness}): {rows}×{cols} px, "
            f"orbit {self.precise_orbit}, {self.runtime_s:.0f} s, {self.peak_memory_gib:.1f} GiB"
        )


def outcome_path(scene_dir: Path, product: InferenceProduct) -> Path:
    return scene_dir / OUTCOME_DIR / f"{product.scene_id}.json"


@dataclass(frozen=True)
class RunReport:
    """Every inference Product's outcome, in config order; None where none was written."""

    outcomes: dict[str, ProductOutcome | None]  # by Scene name

    @property
    def processed(self) -> list[ProductOutcome]:
        return [outcome for outcome in self.outcomes.values() if outcome and outcome.ok]

    @property
    def failed(self) -> list[ProductOutcome]:
        return [outcome for outcome in self.outcomes.values() if outcome and not outcome.ok]

    @property
    def missing(self) -> list[str]:
        return [name for name, outcome in self.outcomes.items() if outcome is None]

    @property
    def complete(self) -> bool:
        return not self.failed and not self.missing

    def lines(self) -> list[str]:
        return [
            outcome.line() if outcome else f"MISSING {name}: {NO_OUTCOME}"
            for name, outcome in self.outcomes.items()
        ]


def run_report(products: list[InferenceProduct], outcomes: list[ProductOutcome]) -> RunReport:
    by_name = {outcome.scene_id: outcome for outcome in outcomes}
    return RunReport({product.scene_id: by_name.get(product.scene_id) for product in products})


def read_run_report(products: list[InferenceProduct], scene_dir: Path) -> RunReport:
    """The run report from the outcome files written next to the Scenes."""
    outcomes = [
        ProductOutcome.from_json(path.read_text())
        for product in products
        if (path := outcome_path(scene_dir, product)).exists()
    ]
    return run_report(products, outcomes)
