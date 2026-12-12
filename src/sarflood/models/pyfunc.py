"""The logged model: sigma0 dB in, Water mask out, with the Chip path inside.

Bundling the Chip path and its config means inference cannot preprocess differently from
training. The Pyfunc consistency test checks the bundled Chip path against the standalone one.
"""

from pathlib import Path
from typing import Protocol

import mlflow
import numpy as np
from mlflow.models import ModelSignature, infer_signature
from mlflow.types import Schema, TensorSpec

import sarflood
from sarflood.preprocess.chips import ChipPathConfig, apply_chip_path

WATER, DRY, NO_DATA = 1, 0, 255


class WaterSegmenter(Protocol):
    def predict_water(self, images: np.ndarray) -> np.ndarray:
        """(N, channels, rows, cols) Chip-path images to (N, rows, cols) bool, True = water."""
        ...


class WaterMaskModel(mlflow.pyfunc.PythonModel):
    """Input (N, 2, rows, cols) float32 sigma0 dB [VV, VH], NaN = no data. The signature
    rejects float64: cast before calling the loaded model.

    Output (N, rows, cols) uint8 Water mask: 1 water, 0 not water, 255 no data.
    """

    def __init__(self, segmenter: WaterSegmenter, chip_path: ChipPathConfig) -> None:
        self.segmenter = segmenter
        self.chip_path = chip_path

    def predict(self, context, model_input, params=None) -> np.ndarray:
        images, valid = self.chip_path_tensors(np.asarray(model_input, dtype=np.float32))
        water = self.segmenter.predict_water(images)
        return np.where(valid, np.where(water, WATER, DRY), NO_DATA).astype(np.uint8)

    def chip_path_tensors(self, db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The model input the segmenter sees: Chip-path images and the valid-pixel masks."""
        pairs = [apply_chip_path(sample, self.chip_path) for sample in db]
        return np.stack([image for image, _ in pairs]), np.stack([valid for _, valid in pairs])


def pyfunc_spec(model: WaterMaskModel, sample_db: np.ndarray) -> dict:
    """Keyword arguments for `mlflow.pyfunc.log_model` / `save_model`.

    The `sarflood` package travels with the model as code, so loading needs no wheel. A
    segmenter with a `pip_requirements` property (the U-Net) adds its own.
    """
    requirements = [f"mlflow=={mlflow.__version__}", f"numpy=={np.__version__}"]
    return {
        "python_model": model,
        "signature": _any_size(infer_signature(sample_db, model.predict(None, sample_db))),
        "code_paths": [str(Path(sarflood.__file__).parent)],
        "pip_requirements": requirements + getattr(model.segmenter, "pip_requirements", []),
    }


def _any_size(signature: ModelSignature) -> ModelSignature:
    """Keep dtypes and channel count; accept any batch size, Tile size or Chip size."""
    (inputs,), (outputs,) = signature.inputs.inputs, signature.outputs.inputs
    return ModelSignature(
        inputs=Schema([TensorSpec(inputs.type, (-1, inputs.shape[1], -1, -1))]),
        outputs=Schema([TensorSpec(outputs.type, (-1, -1, -1))]),
    )
