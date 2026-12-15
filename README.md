# sar-flood-mlops

## Known limitations

**Fine-tuning does not improve the model.** The retraining job fine-tunes the warm start (the Champion if it is a U-Net, otherwise U-Net v3) on train Patches plus the released Label batches. In every run so far, val IoU at every fine-tuning epoch was lower than the warm start's own: 0.034 to 0.064 lower, from a warm start at 0.66. When no epoch beats the warm start, the job keeps the warm start's weights, so retraining never registers a worse model, but it does not produce a better one either.

- Ruled out: BatchNorm running statistics. Fine-tuning now keeps the warm start's statistics (`freeze_batchnorm` in `configs/fine_tune.yaml`). A controlled rerun on the same inputs ended with the same drop.
- Not tested: the learning rate (AdamW starts with no warmup at 1e-4), and the mismatch between the data and the score. The released Label batches come from Mekong and Somalia, but the epoch is chosen on val, which has only Spain and Sri-Lanka. A model that improves on the new Events can still score lower on val.

**The U-Net is not shown to generalise to a new Event better than the Otsu Baseline.** On the official Test split, drawn from the same Events as train, U-Net v3 scores pooled IoU 0.663 against the Baseline's 0.377. On the Bolivia set, the one Event held out of all training (15 Chips), it scores 0.618 against 0.624. The 95% bootstrap CI of the difference is [-0.075, +0.079]. The ablation sweep's best variant (v4) gave the same pattern: 0.606 on Bolivia, CI [-0.117, +0.077]. The Evaluation gate requires a gain on both, so the Otsu Baseline stays Champion, and batch inference, which runs on new floods, uses it.

- With 15 Chips from one flood, the Bolivia set cannot tell "no better" from "somewhat better". The result is "not shown to be better", not "shown to be no better".
- The gate thresholds were fixed before the first gate run, and models are not tuned against the Bolivia set: each further attempt would turn the hold-out into a selection set.
