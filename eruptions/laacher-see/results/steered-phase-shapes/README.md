> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/laacher-see/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Laacher See (ca. 13 ka), primary airfall

**Steered Phase Shapes** · 171 accepted observations · 13,006 ± 9 cal yr BP · Lower, middle and upper Laacher See Tephra airfall

**21.3 km³ of bulk fallout** includes 18.12 km³ inside the 0.297 cm isopach and 3.177 km³ (14.9%) in the segmented exponential tail. The extended-perimeter screen retains 41 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 20.89 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 21.3 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 35.89 km³. The pointwise 25th and 75th percentile surfaces integrate to 17.75 and 83.98 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). The 0.5 cm line encloses only 128/171 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#laacher-see) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 90 | 1.526 | 91.4% | 11 | 1.212 | 0.893 |
| Quadrants | 90 | 1.691 | 92.8% | 11 | 1.569 | 1.173 |
| Outer distance band | 17 | 1.218 | 94.1% | 0 | — | 0.678 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 56.1° clockwise from 311.9°. It accounts for **0.717 km³ (3.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 646 km | 60.0° | 18/76 | 0/11 | 1 | 5 |
| 1 | 478 km | 62.0° | 16/56 | 1/11 | 2 | 4 |
| 2 | 373 km | 63.5° | 15/43 | 0/10 | 1 | 1 |
| 4 | 306 km | 64.0° | 2/28 | 0/10 | 0 | 2 |
| 8 | 254 km | 64.0° | 3/21 | 0/9 | 4 | 2 |
| 16 | 209 km | 64.0° | 2/15 | 0/7 | 1 | 1 |
| 32 | 164 km | 63.5° | 2/13 | 0/7 | 1 | 1 |
| 64 | 112 km | 62.0° | 1/10 | 0/3 | 2 | 0 |
| 128 | 22.4 km | 54.0° | 1/8 | 0/3 | 1 | 0 |
| 256 | 9.94 km | 53.5° | 1/6 | 0/2 | 1 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/laacher-see/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/laacher-see/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
