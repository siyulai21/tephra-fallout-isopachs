> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-bunmei/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Sakurajima Bunmei (1471–1476), P3 airfall

**Steered Phase Shapes** · 121 accepted observations · 1471–1476 CE · P3 fallout including the seven Futamata falls and Sakamoto-A · 121 sites

**0.7153 km³ of bulk fallout** includes 0.5257 km³ inside the 3.36 cm isopach and 0.1896 km³ (26.5%) in the segmented exponential tail. The extended-perimeter screen retains 28 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.687 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.7153 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1.542 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.6675 and 4.622 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-bunmei) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 106 | 1.748 | 86.3% | 3 | 1.186 | 1.284 |
| Quadrants | 106 | 1.966 | 88.5% | 3 | 0.620 | 1.493 |
| Outer distance band | 25 | 1.219 | 100.0% | 0 | — | 0.609 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 182.1° clockwise from 117.9°. It accounts for **0.0476 km³ (6.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 64.2 km | 82.0° | 1/102 | 0/2 | 1 | 0 |
| 8 | 42.2 km | 76.5° | 8/92 | 0/2 | 8 | 1 |
| 16 | 28.5 km | 68.5° | 9/68 | 0/2 | 8 | 1 |
| 32 | 19.7 km | 61.5° | 13/43 | 0/2 | 6 | 2 |
| 64 | 13.2 km | 52.5° | 2/23 | 0/2 | 2 | 0 |
| 128 | 8.23 km | 36.0° | 1/18 | 0/1 | 5 | 0 |
| 256 | 4.81 km | 13.0° | 3/13 | — | 5 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-bunmei/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-bunmei/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
