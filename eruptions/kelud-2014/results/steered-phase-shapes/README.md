> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kelud-2014/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Kelud, 2014

**Steered Phase Shapes** · 148 accepted observations · 13–14 February 2014 · Main pumice, early and late ash fall

**0.317 km³ of bulk fallout** includes 0.1738 km³ inside the 0.105 cm isopach and 0.1432 km³ (45.2%) in the segmented exponential tail. The extended-perimeter screen retains 29 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.2666 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.317 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.3257 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.1677 and 0.8857 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). The 0.5 cm line encloses only 99/148 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kelud-2014) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 119 | 1.238 | 97.5% | 4 | 0.487 | 0.649 |
| Quadrants | 119 | 1.741 | 94.6% | 4 | 0.789 | 1.197 |
| Outer distance band | 19 | 1.243 | 100.0% | 1 | 0.594 | 0.817 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 41.7° clockwise from 143.6°. It accounts for **0.000517 km³ (0.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 103 km | 274.5° | 10/102 | 0/3 | 2 | 3 |
| 1 | 51.4 km | 280.0° | 12/87 | 0/3 | 5 | 2 |
| 2 | 30.1 km | 284.0° | 16/63 | 0/3 | 3 | 0 |
| 4 | 15.2 km | 289.0° | 11/34 | 0/2 | 3 | 1 |
| 8 | 6.63 km | 27.0° | 5/9 | 0/2 | 4 | 0 |
| 16 | 2.79 km | 49.5° | 3/3 | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kelud-2014/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kelud-2014/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
