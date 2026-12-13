"""Check that the Roihu container has every package and CLI the raw-GRD and training jobs need.

Run inside a Slurm job: `python -m sarflood.env_check`. Exits non-zero if anything is missing.
"""

import importlib
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

REQUIRED_MODULES = (
    "numpy",
    "osgeo.gdal",
    "rasterio",
    "xarray",
    "rioxarray",
    "dask",
    "xarray_sentinel",
    "sarsen",
    "pystac_client",
    "planetary_computer",
    "mlflow",
    "databricks.sdk",
    # U-Net training (train_unet.sh, ablation_sweep.sh): versions must match
    # requirements/torch-cpu.txt, so a model logged on Roihu loads on Databricks.
    "torch",
    "torchvision",
    "segmentation_models_pytorch",
    "sarflood",  # from PYTHONPATH, not the container: code changes need no rebuild
)
REQUIRED_COMMANDS = (("sarsen", "--help"),)
COMMAND_TIMEOUT_S = 120
UNKNOWN_VERSION = "version unknown"


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def main() -> int:
    print(f"python {sys.version.split()[0]} at {sys.executable}")
    results = [
        *(check_module(name) for name in REQUIRED_MODULES),
        *(check_command(argv) for argv in REQUIRED_COMMANDS),
    ]
    for result in results:
        print(f"  {'OK  ' if result.ok else 'FAIL'} {result.name:22s} {result.detail}")
    return 0 if all_passed(results) else 1


def check_module(name: str) -> CheckResult:
    try:
        module = importlib.import_module(name)
    except ImportError as error:
        return CheckResult(name, ok=False, detail=f"{type(error).__name__}: {error}")
    return CheckResult(name, ok=True, detail=getattr(module, "__version__", UNKNOWN_VERSION))


def check_command(argv: Sequence[str]) -> CheckResult:
    name = argv[0]
    try:
        completed = subprocess.run(argv, capture_output=True, timeout=COMMAND_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        return CheckResult(name, ok=False, detail=f"{type(error).__name__}: {error}")
    return CheckResult(name, ok=completed.returncode == 0, detail=f"exit {completed.returncode}")


def all_passed(results: Sequence[CheckResult]) -> bool:
    return all(result.ok for result in results)


if __name__ == "__main__":
    sys.exit(main())
