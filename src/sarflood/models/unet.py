"""The U-Net Challenger: a ResNet18-encoder U-Net on the 2 Chip-path channels (VV, VH).

Pickled as its spec plus a state dict, not as a torch module: loading rebuilds the network
with no pretrained weights (the trained ones replace them), so it never downloads anything,
and an unpickle does not depend on smp's internal class layout.
"""

import io
from dataclasses import dataclass, replace

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torchvision

from sarflood.preprocess.chips import CHANNELS

SIZE_MULTIPLE = 32  # the encoder halves the size five times
PREDICT_BATCH = 8


@dataclass(frozen=True)
class UNetSpec:
    encoder: str = "resnet18"
    encoder_weights: str | None = "imagenet"  # None = random init

    def build_module(self) -> torch.nn.Module:
        """One logit per pixel; downloads the encoder weights when they are set."""
        return smp.Unet(
            encoder_name=self.encoder,
            encoder_weights=self.encoder_weights,
            in_channels=len(CHANNELS),
            classes=1,
        )


class UNetSegmenter:
    def __init__(self, module: torch.nn.Module, spec: UNetSpec) -> None:
        self.module = module
        self.spec = spec

    @property
    def pip_requirements(self) -> list[str]:
        return [
            f"torch=={torch.__version__.split('+')[0]}",
            f"torchvision=={torchvision.__version__.split('+')[0]}",
            f"segmentation-models-pytorch=={smp.__version__}",
        ]

    def logits(self, images: torch.Tensor) -> torch.Tensor:
        """(N, channels, rows, cols) to (N, rows, cols) water logits, for any size."""
        rows, cols = images.shape[-2:]
        padded = torch.nn.functional.pad(
            images, (0, _pad_to_multiple(cols), 0, _pad_to_multiple(rows)), mode="replicate"
        )
        return self.module(padded)[:, 0, :rows, :cols]

    @torch.no_grad()
    def predict_water(self, images: np.ndarray) -> np.ndarray:
        """(N, channels, rows, cols) Chip-path images to (N, rows, cols) bool, True = water."""
        self.module.eval()
        tensor = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))
        batches = [self.logits(batch) > 0 for batch in tensor.split(PREDICT_BATCH)]
        return torch.cat(batches).numpy()

    def __getstate__(self) -> dict:
        buffer = io.BytesIO()
        torch.save(self.module.state_dict(), buffer)
        return {"spec": self.spec, "state_dict": buffer.getvalue()}

    def __setstate__(self, state: dict) -> None:
        self.spec = state["spec"]
        self.module = replace(self.spec, encoder_weights=None).build_module()
        weights = torch.load(io.BytesIO(state["state_dict"]), weights_only=True)
        self.module.load_state_dict(weights)
        self.module.eval()


def _pad_to_multiple(size: int) -> int:
    return -size % SIZE_MULTIPLE
