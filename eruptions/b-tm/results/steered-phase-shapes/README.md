> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/b-tm/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# B-Tm

**Steered Phase Shapes** · 161 accepted observations · 946 CE · Preserved Millennium fallout including the Shimokita Peninsula and Daisetsuzan

**31.75 km³ of bulk fallout** includes 24.66 km³ inside the 0.5 cm isopach and 7.096 km³ (22.3%) in the segmented exponential tail. The quarter-perimeter screen retains 40 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 30.33 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 31.75 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 32.93 km³. The pointwise 25th and 75th percentile surfaces integrate to 22.08 and 57.05 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#b-tm) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 79 | 1.560 | 91.1% | 34 | 1.712 | 0.759 |
| Quadrants | 79 | 1.995 | 86.7% | 34 | 1.786 | 0.842 |
| Outer distance band | 22 | 1.321 | 90.9% | 0 | — | 0.652 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 113.4° clockwise from 171.5°. It accounts for **0.291 km³ (0.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.64e+03 km | 89.5° | 4/75 | 0/34 | 3 | 1 |
| 2 | 1.26e+03 km | 90.0° | 8/55 | 0/33 | 4 | 3 |
| 4 | 812 km | 92.5° | 19/39 | 1/33 | 2 | 1 |
| 8 | 285 km | 99.5° | 9/21 | 1/27 | 0 | 1 |
| 16 | 137 km | 100.0° | 1/10 | 1/24 | 0 | 3 |
| 32 | 75.6 km | 100.0° | 0/9 | 0/16 | 0 | 1 |
| 64 | 40.7 km | 100.0° | 4/6 | 9/13 | 1 | 1 |
| 128 | 20.3 km | 100.0° | 2/3 | 1/4 | 0 | 1 |
| 256 | 10.9 km | 100.0° | — | 0/3 | 1 | 0 |
| 512 | 5.19 km | 100.0° | — | 0/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/b-tm/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/b-tm/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
