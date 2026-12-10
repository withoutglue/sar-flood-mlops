# The model predicts all water; flood extent is derived

The model is trained on the Sen1Floods11 hand labels as they are, so it predicts a **Water mask** covering both permanent and flood water. **Flood extent** is computed after prediction by subtracting JRC **Permanent water**. In one SAR image, permanent water and flood water have the same backscatter, so the model could only learn which water is permanent by memorising locations. The hand labels and published Sen1Floods11 results are about all water, so keeping that target makes our numbers comparable. The subtraction is also deterministic and can be checked on its own.

## Considered Options

- **Remove permanent water from the labels before training:** rejected. The model would have to learn where water is permanent from the place alone, which does not carry over to new regions. Our metrics would also no longer compare with published results.

## Consequences

- Inference needs a JRC Global Surface Water source that covers every **Scene**, not only the **Chips** (`JRCWaterHand` covers only the Chips).
- Model metrics (IoU, gate, **Label stream** performance) and prediction drift (water fraction per **Scene**) are measured on the **Water mask**. Only the polygon outputs and per-**Scene** summaries use **Flood extent**. Drift is kept off **Flood extent** so that a change in the JRC layer cannot raise a model drift alert.
