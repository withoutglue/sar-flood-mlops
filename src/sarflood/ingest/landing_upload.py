"""Upload Scenes to the `landing` Volume, rerunnably.

A Scene already in `landing/` with the same name and size is skipped. One with the same name
but another size is a conflict and is never overwritten: batch inference skips Scene IDs it has
predicted, so a silently replaced file would never be predicted again. Remove the old file by
hand, or give the new Scene a new name.

The Files API makes a file visible only when its upload completes, so the scheduled batch
inference job never sees half a Scene.
"""

from dataclasses import dataclass
from pathlib import Path

from sarflood.scene import SCENE_SUFFIXES


@dataclass(frozen=True)
class UploadPlan:
    upload: list[str]
    skip: list[str]  # already in landing/ with the same size
    conflicts: list[str]  # in landing/ with another size


def plan_uploads(local: dict[str, int], remote: dict[str, int]) -> UploadPlan:
    """Sort local Scenes (name -> bytes) by what `landing/` (name -> bytes) already holds."""
    names = sorted(local)
    return UploadPlan(
        upload=[name for name in names if name not in remote],
        skip=[name for name in names if remote.get(name) == local[name]],
        conflicts=[name for name in names if name in remote and remote[name] != local[name]],
    )


def local_scenes(scene_dir: Path) -> dict[str, int]:
    """GeoTIFFs directly in `scene_dir` (not the `dem/` sidecars), name -> bytes."""
    return {
        path.name: path.stat().st_size
        for path in scene_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SCENE_SUFFIXES
    }


class LandingVolume:
    """The `landing` Volume through the Databricks Files API (works off-platform, e.g. Roihu)."""

    def __init__(self, client, volume_path: str) -> None:
        self._files = client.files  # databricks.sdk.WorkspaceClient().files
        self._root = volume_path.rstrip("/")

    def sizes(self) -> dict[str, int]:
        return {
            entry.name: entry.file_size
            for entry in self._files.list_directory_contents(self._root)
            if not entry.is_directory
        }

    def upload(self, source: Path) -> None:
        self._files.upload_from(f"{self._root}/{source.name}", str(source), overwrite=False)
