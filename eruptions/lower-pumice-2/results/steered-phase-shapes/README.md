> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/lower-pumice-2/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Lower Pumice 2, Santorini

**Steered Phase Shapes** · 21 accepted observations · 176.7 ± 0.6 ka · LP2-A precursor and Plinian falls, with marine V-1 ash

**3.054 km³ of bulk fallout** includes 1.618 km³ inside the 45.3 cm isopach and 1.436 km³ (47.0%) in the segmented exponential tail. The quarter-perimeter screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 2.947 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.054 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 32.41 km³. The pointwise 25th and 75th percentile surfaces integrate to 10.95 and 159.3 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#lower-pumice-2) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 19 | 1.611 | 95.0% | 1 | 3.108 | 0.989 |
| Quadrants | 19 | 1.919 | 87.5% | 1 | 3.065 | 0.998 |
| Outer distance band | 5 | 2.028 | 100.0% | 0 | — | 2.039 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 140.8° clockwise from 206.3°. It accounts for **0.0382 km³ (1.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 61.5 km | 86.5° | 0/17 | 0/1 | 0 | 0 |
| 64 | 39.3 km | 85.0° | 2/12 | 0/1 | 1 | 0 |
| 128 | 23.8 km | 83.5° | 0/8 | 0/1 | 1 | 0 |
| 256 | 14.4 km | 82.0° | 0/6 | 0/1 | 0 | 0 |
| 512 | 8.15 km | 81.5° | 0/4 | 0/1 | 1 | 0 |
| 1024 | 3.87 km | 81.0° | 0/2 | 0/1 | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/lower-pumice-2/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/lower-pumice-2/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
