# sar-flood-mlops

## Known limitations

**Fine-tuning does not improve the model.** The retraining job fine-tunes the warm start (the Champion if it is a U-Net, otherwise U-Net v3) on train Patches plus the released Label batches. In every run so far, val IoU at every fine-tuning epoch was lower than the warm start's own: 0.034 to 0.064 lower, from a warm start at 0.66. When no epoch beats the warm start, the job keeps the warm start's weights, so retraining never registers a worse model, but it does not produce a better one either.

- Ruled out: BatchNorm running statistics. Fine-tuning now keeps the warm start's statistics (`freeze_batchnorm` in `configs/fine_tune.yaml`). A controlled rerun on the same inputs ended with the same drop.
- Not tested: the learning rate (AdamW starts with no warmup at 1e-4), and the mismatch between the data and the score. The released Label batches come from Mekong and Somalia, but the epoch is chosen on val, which has only Spain and Sri-Lanka. A model that improves on the new Events can still score lower on val.
