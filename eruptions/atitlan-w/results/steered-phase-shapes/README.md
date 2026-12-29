> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/atitlan-w/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Atitlán W

**Steered Phase Shapes** · 25 accepted observations · 160 ± 9 ka · W primary airfall from basal scoria through mixed and silicic pumice, including distal ash

**232.2 km³ of bulk fallout** includes 115.2 km³ inside the 5.66 cm isopach and 117 km³ (50.4%) in the segmented exponential tail. The extended-perimeter screen retains 27 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 217.2 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 232.2 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 410.9 km³. The pointwise 25th and 75th percentile surfaces integrate to 175.5 and 1173 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#atitlan-w) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 1.471 | 95.8% | 1 | 1.943 | 1.014 |
| Quadrants | 24 | 1.896 | 100.0% | 1 | 1.819 | 1.769 |
| Outer distance band | 7 | 2.222 | 100.0% | 0 | — | 1.931 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 134.6° clockwise from 167.6°. It accounts for **35.7 km³ (15.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.07e+03 km | 346.5° | 2/23 | 0/1 | 1 | 0 |
| 8 | 678 km | 347.5° | 0/19 | 0/1 | 0 | 0 |
| 16 | 380 km | 349.5° | 0/17 | 0/1 | 2 | 0 |
| 32 | 222 km | 353.5° | 0/17 | 0/1 | 0 | 0 |
| 64 | 138 km | 358.5° | 0/17 | 0/1 | 0 | 0 |
| 128 | 82.2 km | 3.0° | 0/15 | 0/1 | 1 | 0 |
| 256 | 42.7 km | 7.0° | 1/14 | — | 0 | 0 |
| 512 | 16 km | 10.0° | 3/6 | — | 3 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/atitlan-w/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/atitlan-w/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
