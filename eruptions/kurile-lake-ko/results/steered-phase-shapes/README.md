> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kurile-lake-ko/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Kurile Lake KO

**Steered Phase Shapes** · 67 accepted observations · 8.40 ± 0.02 cal ka BP · Kurile Lake airfall including the northern Kurils, Magadan and the Sea of Okhotsk

**79.22 km³ of bulk fallout** includes 52.66 km³ inside the 0.841 cm isopach and 26.56 km³ (33.5%) in the segmented exponential tail. The extended-perimeter screen retains 26 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 72.95 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 79.22 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 91.55 km³. The pointwise 25th and 75th percentile surfaces integrate to 44.93 and 218.5 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#kurile-lake-ko) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 50 | 1.930 | 86.7% | 6 | 1.043 | 1.242 |
| Quadrants | 50 | 2.134 | 93.8% | 6 | 1.335 | 2.247 |
| Outer distance band | 14 | 1.629 | 71.4% | 0 | — | 0.970 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **8.11 km³ (10.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.31e+03 km | 352.5° | 2/44 | 0/5 | 3 | 0 |
| 2 | 907 km | 351.5° | 13/32 | 0/5 | 0 | 1 |
| 4 | 522 km | 348.5° | 5/24 | 0/3 | 0 | 2 |
| 8 | 275 km | 345.5° | 2/19 | 1/3 | 2 | 0 |
| 16 | 131 km | 343.5° | 0/9 | 0/2 | 0 | 0 |
| 32 | 45 km | 342.0° | 1/5 | 0/2 | 2 | 0 |
| 64 | 15.3 km | 341.5° | 1/2 | 0/2 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kurile-lake-ko/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/kurile-lake-ko/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
