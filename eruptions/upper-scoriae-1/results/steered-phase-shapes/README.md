> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/upper-scoriae-1/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Upper Scoriae 1, Santorini

**Steered Phase Shapes** · 43 accepted observations · 80.8 ± 2.9 ka · Both US1-A pumice falls and undifferentiated marine ash

**9.125 km³ of bulk fallout** includes 2.074 km³ inside the 13.5 cm isopach and 7.052 km³ (77.3%) in the segmented exponential tail. The extended-perimeter screen retains 16 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 10.21 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 9.125 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 120.1 km³. The pointwise 25th and 75th percentile surfaces integrate to 36.87 and 550.9 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#upper-scoriae-1) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 6 | 2.540 | 100.0% | 36 | 0.829 | 3.207 |
| Quadrants | 6 | 1.894 | 100.0% | 36 | 1.181 | 1.865 |
| Outer distance band | 6 | 3.706 | 100.0% | 4 | 1.341 | 7.574 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 87.6° clockwise from 274.2°. It accounts for **0.555 km³ (6.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 341 km | 206.0° | 1/6 | 0/36 | 0 | 0 |
| 4 | 256 km | 206.5° | 5/6 | 0/35 | 0 | 0 |
| 8 | 188 km | 207.0° | 4/4 | 0/35 | 1 | 1 |
| 16 | 90.5 km | 209.5° | 2/2 | 0/35 | 0 | 0 |
| 32 | 27.6 km | 210.0° | — | 1/34 | 0 | 0 |
| 64 | 14 km | 209.0° | — | 1/31 | 0 | 0 |
| 128 | 7.69 km | 208.0° | — | 2/16 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/upper-scoriae-1/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/upper-scoriae-1/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
