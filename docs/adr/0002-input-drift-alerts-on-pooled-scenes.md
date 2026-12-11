# Input drift alerts on a Drift window, not on one Scene

The input drift alert compares the pooled backscatter histogram of a **Drift window** (the last N **Scenes** predicted by one **Champion** version) with the **Drift reference**. It does not compare each Scene on its own. One Scene's histogram mostly shows what the Scene contains: its share of water, its land cover, its region. A radiometric or processing shift is small next to that. When the histograms of many Scenes are added up, differences in content partly average out, but a shift that affects every Scene does not.

The calibration on 2026-12-11 (`calibrate_psi`, Champion v1, 205 held-out **Chips**) showed this. Highest channel PSI per Chip: p50 0.47, p95 1.78. The median per split ran from 0.29 (val) to 0.77 (Label stream), so PSI depended on the **Event**. At the q0.95 threshold, a +4 dB shift on both bands was detected on 55% of Chips. For some arid Chips, the shift lowered PSI, because it moved their backscatter towards the reference.

## Considered Options

- **Per-Scene PSI with a fixed threshold (0.2, from the plan):** rejected. 83% of held-out Chips are above it, so the alert would fire on almost every Scene.
- **Per-Scene PSI with a calibrated threshold (~1.8):** rejected as the alert. It warns on 5% of Scenes without drift but misses half of the 4 dB shifts. It can stay as a gross-fault signal on the dashboard.
- **A statistic that knows the direction of a shift (e.g. median dB of not-water pixels):** not tried. It still depends on land cover, and it needs its own calibration. Revisit if the Drift window needs too many Scenes.

## Consequences

- `scene_drift` keeps one row per Scene, with per-Scene PSI, for the dashboard and for finding the Scene behind a breach.
- The window size N and its threshold come from `calibrate_psi`, which samples windows of N held-out Chips and the same windows shifted. They are recorded in `configs/monitoring.yaml`, with the false-warn and detection rates measured at that N.
- The threshold is set from windows of a single Event, not windows mixed across Events. The inference Products come in groups per Activation, and within one Event pooling does not average the content away. On 2026-12-11: N = 5, threshold 0.722, false warn 5%, detection of +4 dB 93.6%. The mixed-window threshold (0.464) would have warned on 17.3% of single-Event windows.
- Detection is measured for a +4 dB shift only. A smaller radiometric shift (around 1 dB, closer to a real calibration change) is not yet known to be detectable.
- The alert needs N Scenes from one Champion version before it can fire. After a promotion, input drift is blind until the new version has predicted N Scenes. Triggering it on purpose needs N shifted Scenes.
- Pooling weights each Scene by its number of valid pixels, so a large Scene counts more than a small one. Full GRD Scenes (ticket 08) are much larger than Chips, so calibrate again once real Scenes exist.
- Prediction drift (water fraction per Scene, ADR 0001) is unchanged.
