"""Write a copy of a Scene with every band shifted by a dB offset, to fire the drift alert.

Usage:
    python scripts/make_shifted_scene.py SOURCE.tif TARGET.tif [--offset-db 4]

The copy still meets the inference input contract, so batch inference predicts it and the
drift task measures it. TARGET needs a new file name: the name is the Scene ID, and batch
inference skips Scene IDs it has already predicted. Its `processing_chain_version` names
the shift.
"""

import argparse
from pathlib import Path

from sarflood.scene import read_scene, scene_id
from sarflood.synthetic_drift import write_shifted_scene


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--offset-db", type=float, default=4.0)
    args = parser.parse_args()
    if scene_id(args.target) == scene_id(args.source):
        parser.error("TARGET needs a new file name: batch inference skips Scene IDs it has seen")
    scene = read_scene(write_shifted_scene(args.source, args.target, args.offset_db))
    print(f"{scene.path}: {scene.processing_chain_version}, meets the Scene contract")


if __name__ == "__main__":
    main()
