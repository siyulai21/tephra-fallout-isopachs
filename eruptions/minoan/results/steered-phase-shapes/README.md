> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/minoan/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Minoan

**Steered Phase Shapes** · 168 accepted observations · 17th–16th century BCE · Precursory, Plinian and co-ignimbrite airfall · 168 sites

**35.74 km³ of bulk fallout** includes 29.17 km³ inside the 0.21 cm isopach and 6.566 km³ (18.4%) in the segmented exponential tail. The extended-perimeter screen retains 44 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 34.81 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 35.74 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 45.58 km³. The pointwise 25th and 75th percentile surfaces integrate to 24.18 and 123.9 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#minoan) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 86 | 1.534 | 95.8% | 66 | 1.573 | 0.872 |
| Quadrants | 86 | 1.588 | 99.3% | 66 | 1.783 | 0.998 |
| Outer distance band | 31 | 1.662 | 96.8% | 0 | — | 1.003 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 26.3° clockwise from 248.2°. It accounts for **0.678 km³ (1.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 592 km | 94.0° | 4/73 | 0/66 | 5 | 0 |
| 4 | 451 km | 91.0° | 10/60 | 0/63 | 10 | 2 |
| 8 | 321 km | 88.5° | 10/45 | 1/57 | 8 | 1 |
| 16 | 144 km | 94.0° | 17/22 | 3/55 | 4 | 1 |
| 32 | 46.8 km | 108.0° | 10/10 | 4/45 | 0 | 1 |
| 64 | 25 km | 107.0° | 1/1 | 2/35 | 0 | 0 |
| 128 | 13.7 km | 105.0° | — | 3/26 | 0 | 0 |
| 256 | 6.66 km | 103.0° | — | 5/14 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/minoan/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/minoan/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
