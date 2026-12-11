# Day 4 findings – Baseline as Champion

Date: 2026-12-10. Databricks Free Edition (`workspace.sarflood_dev`), Dataset version v1 (`a431b72e…`).

| # | Step | Result | Consequence |
|---|---|---|---|
| 1 | Baseline | ✅ `sarflood.models.baseline`: one Otsu threshold on Chip-path VH, fit on the pooled histogram of the train Patches. **Threshold 0.44 = −19.0 dB** | A fixed threshold, not per image: per-image Otsu marks land as water on all-land Tiles |
| 2 | Metrics | ✅ `sarflood.evaluate`: IoU, F1, precision, recall; label −1 ignored. A Chip's score pools all its Patches. Per split: pooled metrics, mean Chip IoU (Chips without water skipped), Chip count | Per-Chip scores are what the Evaluation gate resamples |
| 3 | Drift reference | ✅ Per-channel histograms (100 bins over Chip-path [0, 1]) of the train Patches, logged as `drift_reference.json`. No-data pixels excluded | Scenes must go through the Chip path before comparison. Values outside the clip ranges pile into the edge bins |
| 4 | Pyfunc | ✅ `sarflood.models.pyfunc`: sigma0 dB (N, 2, H, W) float32 → uint8 Water mask (1 water, 0 not water, 255 no data). Chip path and config inside; `sarflood` shipped with the model; any H, W in the signature | Batch inference must send float32 (float64 is rejected) |
| 5 | Pyfunc consistency test | ✅ `tests/test_pyfunc.py`: the model is saved and loaded with MLflow; its Chip path gives the same tensors as `apply_chip_path` | Runs in CI |
| 6 | Register + `@champion` | ✅ `train_baseline` job: `workspace.sarflood_dev.water_mask` v1 set as `@champion`. Loaded by alias and predicted on one Bolivia Chip: shape (1, 512, 512), water fraction 0.449. MLflow run `d031a368bb444e309b63da29bf5c0031` | The job sets `@champion` only when no Champion exists, so a rerun never replaces one |

## Baseline scores (v1)

| Split | Pooled IoU | Mean Chip IoU |
|---|---|---|
| val | 0.331 | 0.231 |
| Bolivia set | 0.624 | 0.427 |
| Test split | 0.377 | 0.241 |

## Decisions
- **Global threshold, fit on train.** It's deterministic and stable on Tiles. Every candidate model has to beat it.
- **Otsu works on Chip-path VH, not raw dB.** Scaling keeps the order of the dB values, so the threshold maps back to dB. Clipping only affects the tails.
- **No data is 255 in the Water mask**, so batch inference can tell it apart from dry land.
- **The run's job environment uses `mlflow-skinny==3.18.0`**, so the preinstalled numpy and pandas stay as they are. This worked on the first run.

## Observations
- **Mean Chip IoU is well below pooled IoU.** On Chips with little water, false positives from dark dry surfaces dominate. Ticket 10 must choose which statistic the gate bootstraps: mean Chip IoU (every Chip counts the same, noisier) or pooled IoU (Chips with the most water dominate).
- **Test IoU 0.377 is below the published S1 Otsu result (~0.46).** The published number uses per-image Otsu and may define IoU differently. This is not checked yet: one run of per-image Otsu on the Test split with the same metrics code would show whether the gap comes from the global threshold.

## Open items
- Per-image Otsu comparison on the Test split (see above).
- Not done today from the Day 4 plan: the gate code with bootstrap tests. The Parity check ran on 2026-12-11 and passed (`docs/parity-findings.md`).
