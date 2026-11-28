"""Bundle job: sync the Sen1Floods11 hand-labelled subset into the `raw` UC Volume."""

import sys

from sarflood.ingest.sen1floods11 import VOLUME_SUBDIR, sync_subset
from sarflood.storage import UcSchema, Volume


def main(uc_schema: UcSchema) -> None:
    root = uc_schema.volume_path(Volume.RAW) / VOLUME_SUBDIR
    report = sync_subset(root)
    print(f"root={root} downloaded={report.downloaded} skipped={report.skipped}")


if __name__ == "__main__":
    main(UcSchema(catalog=sys.argv[1], name=sys.argv[2]))
