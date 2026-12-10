# Day 3 findings – Dataset version v1

Date: 2026-12-10. Databricks Free Edition (`workspace.sarflood_dev`).

| # | Step | Result | Consequence |
|---|---|---|---|
| 1 | Chip path | ✅ `sarflood.preprocess.chips`: NaN in either channel → pixel invalid (image 0, label −1); clip VV −25…0 dB, VH −30…−5 dB (`configs/dataset.yaml`); scale to [0, 1]. No calibration, no `log10` | Inference must call the same `apply_chip_path`; the Pyfunc consistency test (Day 5) checks it |
| 2 | Patches | ✅ Each Chip → 4 non-overlapping 256×256 Patches. Label −1 kept as the ignore value. Files are `.npy` (`*_s1.npy` float32 (2, 256, 256), `*_label.npy` int16) under `patches/<dataset_version>/` | Training reads `.npy` directly; georeference comes from the Chip row plus `row_off`/`col_off` |
| 3 | Splits by Event | ✅ val = Spain, Sri-Lanka; Label stream = Mekong (Cambodia), Somalia; Test split and Bolivia set as published; `Paraguay_34417` excluded (all NaN) | Official test Chips of Label stream Events stay in test, so test numbers compare with published results |
| 4 | Min valid fraction | ✅ `--measure` run on 1780 Patches. Only clear mode is near-empty Patches (< 0.05: 47 train, 1 label_stream, 0 val). **Chosen: 0.1**, applied to train/val/label_stream; test and Bolivia kept whole. 58 Patches dropped | Recorded in `dataset_versions.min_valid_fraction` and in the version ID |
| 5 | Dataset version v1 | ✅ `build_dataset_version`: files → `patches` rows (one append) → `dataset_versions` row last. Rerun: same ID, "already exists, nothing written" | ID = sha256 of the sorted Patch manifest + config JSON. `patches`/`dataset_versions` were dropped and recreated (STRING `dataset_version`) |

## Patch counts per split (v1, min valid fraction 0.1)

| Split | Before filter | v1 |
|---|---|---|
| train | 960 | 903 |
| val | 228 | 228 |
| label_stream | 176 | 175 |
| test | 356 | 356 |
| bolivia | 60 | 60 |
| **total** | **1780** | **1722** |

Dataset version ID (v1): `a431b72ed54f6999f1402c833f79161e863410b2c5b29e680bc0d8ab0c3df3a0`.

## Decisions
- **Version ID ignores pixel content and the `chips` table version.** Chips rebuilt with corrected rasters under the same IDs give the same ID and the job writes nothing. Accepted for v1; hash source-file checksums if the Chips are ever re-ingested with changed content.
- Version `name` (v1, v2, …) is `count + 1` at write time: fine with one writer.

## Open items
- Day 3 Roihu: `preprocess_grd.py` on the parity Products with precise orbits (not part of this ticket).
