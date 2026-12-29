> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/calbuco-2015/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Calbuco 2015 eruption

**Steered Phase Shapes** · 274 accepted observations · 22–23 April 2015 · April fallout · 274 sites including Cayutué and three Andean lake records

**0.313 km³ of bulk fallout** includes 0.2524 km³ inside the 0.0625 cm isopach and 0.0606 km³ (19.4%) in the segmented exponential tail. The quarter-perimeter screen retains 39 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3084 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.313 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.6335 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.358 and 1.63 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. The 0.5 cm line encloses only 170/274 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#calbuco-2015) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 203 | 1.412 | 93.8% | 8 | 1.869 | 0.737 |
| Quadrants | 203 | 1.691 | 94.9% | 8 | 2.034 | 1.196 |
| Outer distance band | 38 | 1.569 | 89.5% | 2 | 2.129 | 0.898 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 239.0° clockwise from 103.0°. It accounts for **0.0152 km³ (4.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 238 km | 42.0° | 9/139 | 3/5 | 11 | 10 |
| 1 | 93.2 km | 41.5° | 15/123 | 4/5 | 2 | 9 |
| 2 | 58.9 km | 42.0° | 12/108 | 1/2 | 0 | 6 |
| 4 | 41.5 km | 43.5° | 5/92 | 0/1 | 2 | 0 |
| 8 | 29.3 km | 47.0° | 3/70 | — | 7 | 1 |
| 16 | 19.3 km | 50.0° | 1/45 | — | 3 | 0 |
| 32 | 10.8 km | 52.5° | 1/16 | — | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/calbuco-2015/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/calbuco-2015/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
