# SAR Flood Mapping

Surface-water segmentation from Sentinel-1 SAR backscatter, trained on Sen1Floods11 and run as a monitored, retrainable pipeline.

## Source data

**Event**:
One flood in Sen1Floods11 (e.g. Bolivia, Ghana, Cambodia), named in its metadata. The unit for splitting data and for holding data out.
_Avoid_: flood (as a noun for a dataset entry), activation

**Chip**:
A 512×512 hand-labelled Sen1Floods11 sample from one **Event**, already in sigma0 dB, with its water label.
_Avoid_: tile, image, sample

**Activation**:
A Copernicus EMS Rapid Mapping flood activation (e.g. EMSR857). Used only to choose **Products** for inference.
_Avoid_: event

**Product**:
One Sentinel-1 GRD product as downloaded (a SAFE folder), identified by its product ID. Raw input to the **Raw path**.
_Avoid_: scene, image, granule

**Scene**:
A sigma0-dB GeoTIFF (VV, VH) in EPSG:4326 at 10 m, the only input batch inference accepts. Made from one **Product** by the **Raw path**.
_Avoid_: product, image

## Processing

**Chip path**:
The preprocessing shared by training and inference that turns sigma0-dB backscatter into model input: no-data masking, clipping, scaling.
_Avoid_: preprocessing (unqualified)

**Raw path**:
The processing chain that turns a **Product** into a **Scene**, matching the GEE processing behind the **Chips**.
_Avoid_: GRD pipeline, SNAP chain

**Parity check**:
The gate on the **Raw path**: its output for the source **Products** of selected **Chips** must match those **Chips** within a set dB tolerance.
_Avoid_: parity test

**Pyfunc consistency test**:
The CI test that the **Chip path** inside the logged model gives the same tensors as the standalone **Chip path**.
_Avoid_: parity test, preprocessing parity test

**Patch**:
A labelled 256×256 square cut from a **Chip**. The unit the model trains and is evaluated on.
_Avoid_: tile, chip

**Tile**:
An unlabelled 256×256 window cut from a **Scene** for inference.
_Avoid_: patch, chip

**Dataset version**:
A fixed, named set of **Patches** together with the **Chip path** settings that produced them. Every model run refers to exactly one.
_Avoid_: snapshot, dataset (unqualified)

## Labels and predictions

**Water mask**:
Per-pixel water / not-water, either as a label or as a prediction. It covers all surface water, permanent and flood.
_Avoid_: flood mask (for model output)

**Permanent water**:
Water that is present outside floods (rivers, lakes), taken from JRC Global Surface Water.
_Avoid_: background water

**Flood extent**:
The **Water mask** minus **Permanent water**. Derived after prediction; the model never predicts it directly.
_Avoid_: flood mask, flooded area (for raw model output)

## Data splits

**Bolivia set**:
The 15 **Chips** of the Bolivia **Event**, the only geographic hold-out. Used for the **Evaluation gate**, never for model selection.
_Avoid_: test set, hold-out (unqualified)

**Test split**:
The official Sen1Floods11 hand-labelled test split, reported so results compare with published numbers.
_Avoid_: test set (unqualified)

**Label stream**:
Two **Events** held out of training and released later in **Label batches** to simulate newly arriving labels.
_Avoid_: hold-out events, new data

**Label batch**:
One release of **Chips** from the **Label stream**. Drives performance monitoring and retraining.
_Avoid_: batch (unqualified)

**Retrain request**:
A `retrain_requests` row asking for retraining, written by the threshold check. It names its reasons (performance drop on a **Label batch**, drift breach of a **Drift window**, new **Label batch**, monthly) and every **Label batch** released and scored so far.
_Avoid_: retrain trigger, retraining job (that one carries the request out)

## Models

**Baseline**:
An Otsu threshold on VH backscatter. Every candidate model must beat it to be promoted.
_Avoid_: Otsu model, reference model

**Champion**:
The registered model that batch inference uses.
_Avoid_: production model, best model

**Challenger**:
A registered model waiting for the **Evaluation gate**.
_Avoid_: candidate

**Previous champion**:
The **Champion** before the most recent promotion, kept as the rollback target.
_Avoid_: fallback, last model

**Evaluation gate**:
The decision that promotes a **Challenger** to **Champion** only when it beats both the **Champion** and the **Baseline** with enough statistical evidence.
_Avoid_: promotion check, validation

**Warm start**:
The registered U-Net whose weights retraining fine-tunes: the **Champion** when it is a U-Net, else a pinned U-Net (the **Baseline** has no weights).
_Avoid_: base model, pretrained model (that means the ImageNet encoder)

**Ablation sweep**:
A named grid of U-Net training **Sweep variants** over **Dataset version** (one **Patch** size each), encoder and input channels. Its variant with the best val pooled IoU becomes the **Challenger**.
_Avoid_: hyperparameter search, experiment

**Sweep variant**:
One combination of an **Ablation sweep**'s grid, numbered in grid order so a Slurm array index names it. Logged as an MLflow run but not registered.
_Avoid_: trial, config

**Drift reference**:
The backscatter distribution of a **Champion**'s training **Dataset version**, which incoming **Scenes** are compared against.
_Avoid_: baseline (that means the Otsu model)

**Drift window**:
The last N **Scenes** predicted by one **Champion** version. Input drift alerts on their pooled backscatter histogram, compared with the **Drift reference** (ADR 0002).
_Avoid_: batch (unqualified), rolling window
