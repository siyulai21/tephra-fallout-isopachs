> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/santa-maria-1902/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Santa María, 1902

**Steered Phase Shapes** · 73 accepted observations · 1902–1903 · Plinian pumice, alternating sands and late ash

**5.74 km³ of bulk fallout** includes 5.239 km³ inside the 0.125 cm isopach and 0.5009 km³ (8.7%) in the segmented exponential tail. The quarter-perimeter screen retains 40 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 5.652 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 5.74 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 7.942 km³. The pointwise 25th and 75th percentile surfaces integrate to 4.224 and 17.01 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** The 0.5 cm line encloses only 54/73 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#santa-maria-1902) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 35 | 2.163 | 85.0% | 32 | 0.555 | 1.439 |
| Quadrants | 35 | 4.961 | 55.1% | 32 | 1.389 | 3.217 |
| Outer distance band | 17 | 2.034 | 88.2% | 0 | — | 1.566 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 61.8° clockwise from 67.0°. It accounts for **0.0452 km³ (0.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 446 km | 294.0° | 4/24 | 0/32 | 0 | 0 |
| 1 | 357 km | 294.0° | 3/21 | 0/32 | 0 | 0 |
| 2 | 279 km | 294.0° | 2/18 | 0/32 | 0 | 0 |
| 4 | 213 km | 294.0° | 1/15 | 0/32 | 1 | 0 |
| 8 | 162 km | 294.0° | 1/12 | 0/30 | 1 | 0 |
| 16 | 121 km | 294.5° | 2/12 | 0/25 | 0 | 1 |
| 32 | 80.2 km | 294.5° | 2/10 | 1/21 | 0 | 1 |
| 64 | 33.4 km | 293.0° | 1/6 | 2/17 | 0 | 0 |
| 128 | 2.66 km | 290.5° | 3/3 | 1/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/santa-maria-1902/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/santa-maria-1902/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
