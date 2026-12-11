# Parity check findings: Raw path vs. GEE Chips

Date: 2026-12-11. Slurm job 3885013 on Roihu (`slurm/parity_check.sh`, 8 CPUs, 16G requested): `COMPLETED`, elapsed 00:01:40 for 4 Raw path runs + the check, MaxRSS 8.0 GiB. Processing chain `raw-path-1+sarsen-0.9.6+xarray-sentinel-0.9.7`.

**Result: passed.** Median per-pixel |Δ| is below 1 dB in both polarisations for all 4 Chips (2 ascending, 2 descending). Raw path Scenes can be used for inference; no restriction to a validated configuration is needed.

## Method

- Each parity Product (`configs/parity_products.yaml`) goes through the Raw path over its Chip footprint + 0.05°. Then `scripts/parity_check.py` compares the Scene with the GEE Chip (`S1Hand`, public Sen1Floods11 bucket) on the Chip's 512×512 grid.
- The Chip grids sit exactly on the Scene grid's pixel edges (checked on all 4), so the bilinear resampling onto the Chip grid is a copy. No geolocation shift comes from the grids.
- No-data (NaN in either raster) is excluded. The 4 Chips have no NaN, and every Scene covered its whole Chip (262 144 pixels each).
- **Bias** = median of Scene − Chip (dB). **Median |Δ|** = median of |Scene − Chip| (dB). Pass rule: median |Δ| < 1 dB in each polarisation for every Chip.
- **5×5 |Δ|** (diagnostic only): the same median after averaging linear power over 5×5 blocks. It removes most of the speckle and resampling noise, so what remains is a radiometric or geolocation offset.

## Results

| Chip | Orbit | Pol | median abs Δ dB | bias dB | 5×5 median abs Δ dB | Scene at −50 dB floor % | Chip min dB | Pass |
|---|---|---|---|---|---|---|---|---|
| Ghana_141910 | ascending | VV | 0.59 | −0.00 | 0.19 | 0.00 | −47.0 | ✅ |
| Ghana_141910 | ascending | VH | 0.74 | −0.01 | 0.22 | 0.49 | −52.0 | ✅ |
| USA_86502 | ascending | VV | 0.40 | −0.00 | 0.12 | 0.00 | −27.1 | ✅ |
| USA_86502 | ascending | VH | 0.48 | −0.00 | 0.14 | 0.04 | −47.1 | ✅ |
| Spain_3285448 | descending | VV | 0.44 | −0.00 | 0.13 | 0.00 | −46.7 | ✅ |
| Spain_3285448 | descending | VH | 0.51 | −0.01 | 0.14 | 0.68 | −47.1 | ✅ |
| Sri-Lanka_713926 | descending | VV | 0.44 | −0.00 | 0.13 | 0.00 | −48.4 | ✅ |
| Sri-Lanka_713926 | descending | VH | 0.52 | −0.00 | 0.14 | 0.06 | −54.4 | ✅ |

Chip pixels at or below −50 dB: 0.00 % (rounded) on every Chip.

## Difference maps

Scene − Chip, −3 dB blue … +3 dB red, black = no data. Full-precision GeoTIFFs: `$SARFLOOD_SCENE_DIR/parity/check/<chip>_diff.tif` on Roihu.

| Chip | VV | VH |
|---|---|---|
| Ghana_141910 | ![](parity/Ghana_141910_diff_vv.png) | ![](parity/Ghana_141910_diff_vh.png) |
| USA_86502 | ![](parity/USA_86502_diff_vv.png) | ![](parity/USA_86502_diff_vh.png) |
| Spain_3285448 | ![](parity/Spain_3285448_diff_vv.png) | ![](parity/Spain_3285448_diff_vh.png) |
| Sri-Lanka_713926 | ![](parity/Sri-Lanka_713926_diff_vv.png) | ![](parity/Sri-Lanka_713926_diff_vh.png) |

What the maps show:

- **A regular lattice in all 8 maps.** Zones of near-zero Δ alternate periodically with noisy zones: diagonal bands along the flight direction (Ghana, USA, Spain) and a grid of cells (Sri Lanka). The pattern is the same in VV and VH of each Chip. This looks like a beat between the GRD sample grid and the 10 m output grid: where output pixel centres fall on GRD samples, both chains return the same value; between samples, their interpolation kernels (sarsen bilinear vs. GEE's) give different values. DEM differences would follow the relief, not a lattice. Not isolated further: it doesn't bias the result and is below the tolerance.
- **The noise is concentrated on dark surfaces.** Spain's noisy L-shape (bottom and right) is exactly the dark water in the Chip; in Ghana the noise follows the river and flood channels. VH on the Chip's hand-labelled pixels (Δ decoded from the PNGs, ±0.02 dB quantisation):

| Chip | VH water median abs Δ dB | VH water bias dB | VH dry median abs Δ dB | Chip VH water median dB |
|---|---|---|---|---|
| Ghana_141910 | 0.97 | −0.02 | 0.69 | −24.4 |
| USA_86502 | 0.59 | −0.02 | 0.45 | −24.2 |
| Spain_3285448 | 1.04 | −0.07 | 0.45 | −30.6 |
| Sri-Lanka_713926 | 0.64 | +0.00 | 0.47 | −25.8 |

  Low backscatter means low SNR, so noise-removal and interpolation differences weigh more in dB. On water the difference is noise, not offset: bias stays within −0.07 dB. Spain's water (median −30.6 dB) is mostly below the Chip path's VH clip minimum (−30 dB), so much of that difference never reaches the model.

## Observations

- **No radiometric offset.** Bias is within ±0.01 dB everywhere. Calibration, thermal noise removal and the dB conversion match GEE.
- **The per-pixel |Δ| is mostly resampling noise on speckle.** It falls by a factor of 3–4 under 5×5 averaging (0.40–0.74 → 0.12–0.22 dB), so it moves single samples, not the mean.
- **VH is noisier than VV** (by 0.07–0.15 dB on every Chip), probably because its lower backscatter lies closer to the noise floor.
- **Ghana VH (0.74 dB) is the closest to the threshold.** Margin 0.26 dB.
- **Noise floor (question from ticket 06): GEE does not floor at −50 dB.** Chip VH goes down to −52 dB (Ghana) and −54 dB (Sri Lanka). The Raw path clamps sub-noise power at EPSILON (−50 dB): up to 0.68 % of VH pixels (Spain) sit there, where the Chip has its own low value. Too few to move the median, and both values lie far below the Chip path's VH clip minimum (−30 dB), so the model input is the same. The epsilon stays as it is.

## Consequences

- Raw path Scenes from `raw-path-1` pass the Parity check. Ticket 08 (inference Products) can use them.
- Known per-pixel noise against the Chips, not drift: about 1 dB median |Δ| on water in VH (Ghana, Spain), without bias. Pixels close to the Baseline's −19 dB threshold can flip either way. Input drift monitoring compares histograms, and unbiased noise this small barely changes them.
- A change to the Raw path (a bump of `RAW_PATH_VERSION`) means a rerun of `slurm/parity_check.sh`.
