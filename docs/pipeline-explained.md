# The SAR flood segmentation MLOps pipeline, explained

Date: 2026-12-17. For the architecture diagram and how to run each part, see the [README](../README.md).

## The main idea

The pipeline finds water in Sentinel-1 radar images and computes the flooded area from it. A small model predicts water for each pixel. The rest of the pipeline keeps that model honest and up to date:

- it keeps track of which data trained the model,
- it promotes a new model only when there is evidence that it is better,
- it runs the model on new images every day,
- it watches for changes in the input data and in the results,
- it retrains the model when labels or monitoring ask for it.

The project is about the pipeline, not about a large model. Everything runs on Databricks Free Edition with serverless CPU. Heavy image processing ran on CSC Roihu, but a laptop can do the same work. A test on 2026-12-17 proved this.

## Why radar

Sentinel-1 is a radar satellite, so it sees through clouds and at night. Calm water reflects the radar signal away from the satellite. Water therefore looks dark in the image. The model learns to recognise this dark signal in two polarisations, VV and VH.

## The words the project uses

The project uses fixed names (see [GLOSSARY.md](../GLOSSARY.md)):

- A **Chip** is a 512×512 hand-labelled sample from the Sen1Floods11 dataset.
- An **Event** is one flood in that dataset, such as Bolivia or Ghana.
- A **Product** is one raw Sentinel-1 download.
- A **Scene** is a processed image that is ready for the model. It is a GeoTIFF with two bands (VV, VH), in decibels, in EPSG:4326, at 10 m pixels.
- A **Water mask** is the model output: water or not water for each pixel.
- **Flood extent** is the Water mask minus Permanent water, such as rivers and lakes.

## Stage 1: Training data

The labels come from Sen1Floods11, a public dataset of 446 hand-labelled Chips. A Databricks job copies them into a Unity Catalog Volume.

The **Chip path** prepares each Chip for the model:

1. It masks pixels with no data.
2. It clips VV to −25…0 dB and VH to −30…−5 dB.
3. It scales both bands to the range 0 to 1.

The job then cuts each Chip into 256×256 **Patches**.

The data is split by Event, so no flood appears in both train and val. Two groups of Events stay out of training:

- The **Bolivia set** (15 Chips) is the only flood that no model ever sees. It tests if a model works on a new place.
- The **Label stream** (Mekong, Somalia) is released later, in **Label batches**. It simulates new labels that arrive after deployment.

Each set of Patches is a **Dataset version**. Its ID is a hash of the Patch list plus the Chip path settings. Rows are only added, never changed. The project does not use Delta time travel, because Databricks deletes old table files after 7 days.

## Stage 2: Models

There are two kinds of model:

- The **Baseline** is an Otsu threshold on VH. It is simple, and every other model must beat it.
- The **U-Net** is a small neural network. It trains on CPU.

Every model is saved in MLflow as a "pyfunc". The pyfunc contains the Chip path and its settings. Inference therefore cannot prepare data differently from training. A CI test, the **Pyfunc consistency test**, checks this.

An **Ablation sweep** on Roihu trained 18 U-Net variants. It changed the Dataset version, the encoder and the input channels.

## Stage 3: The Evaluation gate

The Unity Catalog registry holds three names (aliases):

- **@champion**: the model that inference uses.
- **@challenger**: a new model that waits for the gate.
- **@previous_champion**: the model before the last promotion.

The **Evaluation gate** compares the Challenger with the Champion on each Chip of the Bolivia set and the Test split. It resamples the Chips 1,000 times (a paired bootstrap) to get a 95% interval for the IoU difference. The gate promotes the Challenger only when:

- the lower limit of that interval is above zero on both sets, and
- the Challenger also beats the Baseline.

The rules were fixed before the first gate run.

**Rollback** moves @previous_champion back to @champion. It then predicts again every Scene that the removed model predicted.

## Stage 4: From satellite download to Scene (the Raw path)

New floods need new images. The **Raw path** turns a Product into a Scene. It does these steps:

1. It applies the precise orbit file.
2. It removes thermal noise.
3. It calibrates the signal to backscatter (sigma0).
4. It corrects for terrain with a height model (NASADEM).
5. It converts to decibels.
6. It reprojects to EPSG:4326 at 10 m.

The result must look like the Sen1Floods11 Chips, which were made in Google Earth Engine. The **Parity check** confirmed this. On 4 test Chips, the median difference was below 1 dB in both polarisations ([parity-findings.md](parity-findings.md)).

The Raw path runs outside Databricks, on a laptop or on Roihu. The output Scene goes into the `landing/` folder. Inference accepts any file that meets the Scene rules, wherever it was made. This rule keeps the pipeline independent of Roihu.

## Stage 5: Daily batch inference

At 06:00 UTC every day, the `batch_inference` job runs:

1. It finds the Scenes in `landing/` that the current Champion has not predicted.
2. It checks each file against the Scene rules. It rejects a bad file and names it.
3. It cuts each Scene into 256×256 **Tiles** and predicts each Tile.
4. It joins the Tiles into one Water mask and saves it.
5. It writes one row to `scene_predictions`.

The `flood_extent` task runs next:

1. It removes JRC **Permanent water** from the Water mask.
2. It removes regions smaller than the minimum mapping unit (500 px for the current Champion). This removes speckle.
3. It writes the flood polygons and the flood area in km².

Each output row records the model version, the Dataset version and the processing chain version. After a rollback, these columns show which outputs must be computed again.

The model predicts all water, not only flood water ([ADR 0001](adr/0001-model-predicts-water-not-flood.md)). In one radar image, a river and a flood look the same. The model could only learn the difference by remembering places.

## Stage 6: Monitoring

The `monitor_drift` task measures two kinds of change:

- **Input drift**: is the new backscatter different from the training data? The task compares histograms with PSI. It pools the last 5 Scenes (a **Drift window**) instead of testing one Scene ([ADR 0002](adr/0002-input-drift-alerts-on-pooled-scenes.md)). One Scene mostly shows its own content, such as how much water it has. A real sensor or processing shift appears in all Scenes.
- **Prediction drift**: is the water fraction per Scene unusual? This is measured on the Water mask, so a change in the JRC layer cannot cause a model alert.

**Performance** is measured when a Label batch is released. The job scores the Champion on the new labelled Chips.

A dashboard shows these tables. Two SQL alerts check them at 07:00 UTC.

## Stage 7: Retraining

The `check_retrain` task writes a **Retrain request** when one of these is true:

- a Drift window is above its threshold,
- a new Label batch arrived,
- IoU dropped more than 0.05 against the Champion's val IoU,
- 30 days have passed.

The `retraining` job answers all open requests:

1. It makes a new Dataset version that includes the released Label batches in train.
2. It fine-tunes the **Warm start** model on it.
3. It registers the result as Challenger and runs the gate.
4. It closes the requests.

You start this job by hand. Free Edition stops all compute for the rest of the day when an account goes over its usage limit, and Databricks does not publish the limit. A fine-tune takes up to 2 hours. So it runs on a day that you choose.

## Stage 8: CI and deployment

GitHub Actions runs ruff and pytest on each push. The tests include the Pyfunc consistency test and a small training run. A Databricks Asset Bundle (`databricks.yml`) deploys all jobs, the dashboard and the alerts. The `dev` target holds the data and the Champion, and its daily schedule is active.

## What the results show

- **The pipeline works without Roihu.** On 2026-12-17, a Scene made on a laptop went through the scheduled jobs with no manual step.
- **The U-Net is not proven to be better on a new flood.** It is much better on the Test split (IoU 0.663 against 0.377). On Bolivia it is equal to the Baseline (0.618 against 0.624). With only 15 Chips, the gate cannot show a difference. So the Otsu Baseline stays Champion.
- **Fine-tuning has not improved the model yet.** Val IoU dropped after every fine-tuning epoch. Freezing BatchNorm did not fix it. The next suspects are the learning rate and the mix of training data.
